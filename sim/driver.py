"""The robot system of this repository in closed loop with the simulation.

The robot's own code runs unchanged: TrialOwner (runtime, image capture, DINOv3-L features, object localization
networks, table clearance check), V21TransactionBridge (10 Hz command stream, tracking, holds) and AlignmentCEMAdapter
(Actor proposal, predictions of the LeWM, CEM, grasp latch). Only the layers below TrialOwner are replaced: the servo
bus and the cameras (SimIO over sim.robot.SimRobot), the hardware lease, the two bus-register proofs of the hold rules,
which are emulated with the same decisions, and the time (sim/clock.py).

control = the full system; shadow = the Actor alone commands arm and gripper (CEM and latch only record).
System(world_model=False): the planner assumes perfect tracking of all commands instead of using the prediction of the
LeWM.
System(stored_camera=True): the external camera is assumed at the pose of our robot's camera (sim/realcams.py), instead
of planning in the coordinates of its image (fcpg/v21_hand_forecast.py); System(one_finder=True): the objects in this
image are localized by the network of the wrist camera instead of the one fine-tuned for the external camera.
System(dark_from_mm=60): loss of the wrist camera near the object (sim/blackout.py); with kept_still=True, the last
object position in the wrist image is not propagated by proprioception.
System(cover=...): occlusion of one or both cameras during a trial (sim/cover.py); System(camera_moves_every=5.): the
external camera is displaced to a new viewpoint every 5 seconds (sim/moving_camera.py).
System(random_motion=60.): the task is interrupted after the first action segment by 60 seconds of random joint motion;
with cover=..., the occlusion lasts one minute longer than the task (sim/prolonged_occlusion.py).
use_references() selects another object and container (sim/demonstrations.py).
The weights and calibration files are not part of this repository, see fcpg/model_files.py.
"""
from __future__ import annotations

import dataclasses
import json
import os
import random
import sys
import threading
import warnings
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from .clock import SECONDS, Clock, run_on

ROOT = Path(__file__).resolve().parents[1]
TASK = "Pick up the red fish toy and place it in the cardboard box"
MAX_BLOCKS = 32
SERVICE = dict(clearance_floor_mm=-10.0, normal_follow_budget_s=0.4, maximum_lateness_s=0.2)  # as on the robot
MAX_ROLL_OFFSET = 40.                           # units; the robot service uses 20


def import_release():
    """Environment and imports as in the robot service (before any fcpg import)."""
    os.environ.setdefault("V21_ENCODER", "dinov3_vitl16")
    os.environ.setdefault("V21_DINOV2", "off")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import scripts.canary_so101_v21_research as canary
    import scripts.serve_so101_prod_v17_7 as established
    from fcpg import model_files, v21_alignment_cem as cem
    from fcpg.letterbox_geometry import letterbox_rgb_image
    from fcpg.v21_hardware_bridge import V21TransactionBridge
    from fcpg.v21_live_encoder import ModelTokens, forbid_dinov2
    from fcpg.v21_live_service import V21LiveService, WRIST_REFERENCE
    from fcpg.v21_target_token import TargetToken, target_reference
    return SimpleNamespace(**locals())


def repeatable():
    """Deterministic results: deterministic kernels and a single attention implementation. On a GPU a cumulative sum has
    no deterministic kernel, so its last digits may still differ between runs."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.mha.set_fastpath_enabled(False)
    for name in ("flash", "mem_efficient", "cudnn"):
        getattr(torch.backends.cuda, f"enable_{name}_sdp")(False)
    torch.use_deterministic_algorithms(True, warn_only=True)
    warnings.filterwarnings("ignore", message=".*does not have a deterministic implementation.*")


def seed_everything(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class SimIO:
    """The interface of V177HardwareSO101IO that TrialOwner uses, on top of a SimRobot."""
    settle_position_tolerance, settle_step_tolerance, settle_samples = 3.0, 0.25, 3
    follower = None

    def __init__(self, robot, clock, letterbox, lower, upper):
        self.robot, self.clock, self.letterbox = robot, clock, letterbox
        self.lower, self.upper = lower, upper
        self.camera_lock = threading.Lock()
        self._last_raw_frames = {}
        self.noise = None                    # (k, rng): sensor noise on the external image (sim/noise.py)
        self.blackout = None                 # sim/blackout.py
        self.cover = None                    # sim/cover.py
        self.moving_camera = None            # sim/moving_camera.py

    def _read_state_only(self):
        self.clock.advance(SECONDS["read"])
        return self.robot.read_q()

    def _write_position_command(self, command, previous):
        import numpy as np
        c = np.asarray(command, dtype=np.float32)
        if c.shape != (6,) or not np.isfinite(c).all() or (c < self.lower).any() or (c > self.upper).any():
            raise ValueError(f"position command outside the joint bounds: {c.tolist()}")
        self.clock.advance(SECONDS["write"])
        self.robot.set_goal(c)
        return c.copy()

    def _read_camera(self, view):
        self.clock.advance(SECONDS["camera"])
        if view == "wrist" and self.blackout is not None and self.blackout.dark:
            raise TimeoutError("the wrist camera is dark")
        raw = self.robot.render(view)
        if self.cover is not None and self.cover.hides(view):
            raw = self.cover.picture(raw)
        elif self.noise is not None and view == "column":
            from .noise import apply
            raw = apply(raw, *self.noise)
        self._last_raw_frames[view] = raw.copy()
        return self.letterbox(raw, 224)

    def _append_command_journal(self, path, event):
        with open(path, "a") as f:
            f.write(json.dumps(event, default=str) + "\n")

    def close(self):
        pass


def make_owner_class(R):
    import numpy as np
    import torch
    from . import so101

    class SimOwner(R.canary.TrialOwner):
        shim = target = None                 # the localization results and the target input of the Actor (System)

        def __init__(self, root, output, task, device, robot, clock):
            super().__init__(root, output, task, device, open_hardware=False, **SERVICE)
            self.dino = None
            self.model_tokens = R.ModelTokens(self.device, dinov2=None)
            self.lease = SimpleNamespace(acquired=True, close=lambda: None)
            self.io = SimIO(robot, clock, R.letterbox_rgb_image, R.established.SO101_POSITION_LOWER,
                            R.established.SO101_POSITION_UPPER)
            self.runtime.configure_source_update_tolerance(self.io.settle_step_tolerance)
            self.runtime.configure_pre_execution_recompute("always")
            run_on(self, R.canary, clock)
            self.bridge = R.V21TransactionBridge(
                self.runtime, read_q=self.read_checked, write_q=self._write_q, capture_endpoint=self.capture,
                physical_check=self._physical_check, halt=self._halt, completion_hold=self._completion_hold,
                request_stop=self.stop_event.set, cancelled=self.stop_event.is_set, clock=clock,
                wait=lambda seconds: clock.wait(self.stop_event, seconds),
                write_metrics=lambda: getattr(self, "last_motor_io_timing", None),
                read_metrics=lambda: getattr(self, "last_motor_read_timing", None),
                read_pre_dispatch_state=None, verify_policy_goal=None, finish_position=None,
                normal_follow_budget_s=SERVICE["normal_follow_budget_s"],
                follow_position_tolerance=self.io.settle_position_tolerance,
                follow_step_tolerance=self.io.settle_step_tolerance, follow_quiet_samples=self.io.settle_samples,
                maximum_lateness_s=SERVICE["maximum_lateness_s"])

        def capture(self):
            """The image capture of the robot, with the target input of the Actor from the localization results of these
            images."""
            blackout = self.io.blackout
            for change in (blackout, self.io.cover, self.io.moving_camera):
                if change is not None:
                    change.before_capture()
            endpoint = super().capture()
            self.shim.refresh_targets()
            vector = self.target.read(self.shim.c4, self.shim.targets, endpoint.q[0].detach().cpu().numpy())
            self.last_place_goal = vector.tolist()
            goal = torch.as_tensor(vector, device=endpoint.q.device)[None]
            self.last_endpoint = self.shim.exposure = dataclasses.replace(
                endpoint, observation=dataclasses.replace(endpoint.observation, place_goal=goal))
            if blackout is not None:
                blackout.after_capture()
            return self.last_endpoint

        def _halt(self):
            """verified_hold: the servos hold the measured pose, and the arm comes to rest."""
            robot = self.io.robot
            frozen = np.asarray(robot.freeze(), np.float32)
            self.bridge.wait(so101.COMMAND_DELAY_S)
            before = np.asarray(robot.read_q(), np.float64)
            for _ in range(4):
                self.bridge.wait(0.05)
                now = np.asarray(robot.read_q(), np.float64)
                still, before = np.abs(now - before).max() <= self.io.settle_step_tolerance, now
                if still:
                    break
            self.last_hold_record = dict(event="safe_hold_verified", reason="sim_freeze", reused_existing_hold=False,
                                         retained_existing_goal=False, motor_register_writes=6,
                                         monotonic_s=robot.clock(),
                                         actual_readback=dict(present_position=now.astype(np.float32).tolist()),
                                         attempts=[dict(held_state=frozen, mismatched_joints={})])
            return self.last_hold_record

        def _completion_hold(self, goal, follow, q5):
            """The decision of completed_command_hold (fcpg/v21_hardware_state.py) without the bus registers: keep the
            fifth goal if the tracking was quiet and close to it, otherwise hold the present pose."""
            io = self.io
            goal = np.asarray(goal, np.float64)
            try:
                if follow.get("hold_eligible", follow.get("goal_reached")) is not True:
                    raise RuntimeError("normal follow did not establish quiet hold eligibility")
                positions = np.asarray(follow["positions"], np.float64)
                count = io.settle_samples
                if positions.ndim != 2 or positions.shape[1] != 6 or len(positions) < count:
                    raise RuntimeError("normal follow lacks the existing quiet sample quorum")
                path = np.concatenate((np.asarray(q5, np.float64)[None], positions))
                if (np.abs(positions[-count:] - goal).max() > io.settle_position_tolerance
                        or np.abs(np.diff(path, axis=0)[-count:]).max() > io.settle_step_tolerance):
                    raise RuntimeError("normal follow is outside existing position or quiet tolerances")
                present = np.asarray(io.robot.read_q(), np.float64)
                if (np.abs(present - goal).max() > io.settle_position_tolerance
                        or np.abs(present - positions[-1]).max() > io.settle_step_tolerance):
                    raise RuntimeError("normal completion position moved after follow")
                record = dict(event="safe_hold_verified", reason="normal_completion_retained_fifth_goal",
                              reused_existing_hold=True, retained_existing_goal=True, motor_register_writes=0,
                              monotonic_s=io.robot.clock(),
                              attempts=[dict(held_state=goal.astype(np.float32), mismatched_joints={})])
            except RuntimeError as exc:
                record = self._halt()
                record["reason"] = "v21_normal_completion_fallback"
                record["normal_validation_error"] = str(exc)
            self.last_hold_record = record
            return record

    return SimOwner


def make_shim_class(R):
    class ServiceShim:
        """The attributes of V21LiveService that the localization networks and the CEM adapter read."""
        _install_object_finder = R.V21LiveService._install_object_finder
        _learned_targets = R.V21LiveService._learned_targets
        _holding_now = R.V21LiveService._holding_now

        def __init__(self, root, output, task, owner, clock, wrist_reference, forbidden):
            self.root, self.output, self.task, self.owner, self.clock = Path(root), Path(output), task, owner, clock
            self.wrist_reference, self.wrist_drop_zone = Path(wrist_reference), None
            self.dinov2_forbidden, self.c4 = forbidden, None
            self.targets = dict(display_only=True, control_input=False, targets={}, available=False)
            self.exposure = None                              # the capture the targets belong to

        def refresh_targets(self):
            """The target half of V21LiveService._publish (fcpg/v21_live_service.py), once per capture."""
            if self.exposure is not None and self.exposure is self.owner.last_endpoint:
                return
            obs = self.owner.last_endpoint.observation
            avail = obs.measurement_available[0].tolist()
            times = obs.image_times[0].tolist()
            sources = {v: "current_observation" if a else "unavailable" for v, a in zip(("wrist", "column"), avail)}
            with self.clock.operation("targets"):
                t = self._learned_targets(sources)
            consumer = ("alignment_cem_wrist_drop_zone" if self.c4 is not None and self.c4.mode == "control"
                        and getattr(self.c4, "place_source", None) == "service_targets" else None)
            t.update(display_only=consumer is None, control_input=consumer is not None, available=True,
                     control_consumer=consumer)
            for views in t["targets"].values():
                for view, rec in views.items():
                    rec.update(image_time_s=times[("wrist", "column").index(view)], view_source=sources[view])
            self.targets, self.exposure = t, self.owner.last_endpoint

    return ServiceShim


def _forget(thing):
    """Clears the records an object keeps of its last actions (its last_... attributes)."""
    for name, value in list(vars(thing).items()):
        if name.startswith("last_"):
            setattr(thing, name, type(value)() if isinstance(value, (dict, list)) else None)


class System:
    """Loaded once (models, localization networks); one SimRobot per trial."""

    def __init__(self, output, device="cuda:0", *, world_model=True, dark_from_mm=None, kept_still=False,
                 cover=None, camera_moves_every=None, stored_camera=False, one_finder=False, random_motion=None,
                 committed_grasp=True):
        import numpy as np
        self.np = np
        repeatable()
        R = self.R = import_release()
        files = R.model_files
        reference = R.target_reference(files.CHECKPOINT)
        if reference is None:
            raise ValueError(f"{files.CHECKPOINT} is not a model with the second target layout (fcpg/v21_target_token.py)")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        for view in ("wrist", "column"):                     # capture() checks only that the device path exists
            path = self.output / f"sim-{view}.device"
            path.touch()
        R.established.DEFAULT_WRIST_DEVICE = str(self.output / "sim-wrist.device")
        R.established.DEFAULT_COLUMN_DEVICE = str(self.output / "sim-column.device")
        from sim import tasks
        from sim.wrist_camera import measure_as_encoders
        self.tasks, self.clock, self.task = tasks, Clock(), TASK
        self.dynamics, self.kept_still = "lewm" if world_model else "commands", kept_still
        self.planner_options = dict(committed_grasp=committed_grasp)
        forbidden = R.forbid_dinov2()
        Owner, Shim = make_owner_class(R), make_shim_class(R)
        robot = self._robot(tasks.fish_scene(tasks.DEMO_PLACEMENT, column=self._column()))
        self.owner = Owner(files.CHECKPOINT, self.output, TASK, device, robot, self.clock)
        measure_as_encoders(self.owner.kinematics)
        self.owner.clearance = self._table_gate(self.owner.clearance)
        self.external_finder = None if one_finder else files.EXTERNAL_FINDER
        self.hand_forecast, self.arm_and_table = None, files.ARM_AND_TABLE
        if stored_camera:
            from sim.realcams import COLUMN_CALIBRATION
            self.arm_and_table = self.output / "column-camera.json"
            self.arm_and_table.write_text(json.dumps(dict(json.loads(files.ARM_AND_TABLE.read_text()),
                                                          params=COLUMN_CALIBRATION["params"])))
        else:
            from fcpg.v21_hand_forecast import load_hand_forecast
            self.hand_forecast = load_hand_forecast(files.HAND_FORECAST, self.owner.device)
        self.shim = Shim(files.CHECKPOINT, self.output, TASK, self.owner, self.clock, R.WRIST_REFERENCE, forbidden)
        self.use_references(files.FINDER_REFERENCES)
        self.owner.shim, self.owner.target = self.shim, R.TargetToken(self.arm_and_table, reference)
        if dark_from_mm is not None:
            from .blackout import Blackout
            self.owner.io.blackout = Blackout(self.owner, dark_from_mm)
        if cover is not None:
            from .cover import Cover
            self.owner.io.cover = Cover(self.owner, **cover)
        if camera_moves_every is not None:
            from .moving_camera import MovingCamera
            self.owner.io.moving_camera = MovingCamera(self.owner, camera_moves_every)
        self.random_motion = None
        if random_motion is not None:
            from .prolonged_occlusion import RandomMotion
            self.random_motion = RandomMotion(self.owner, random_motion)

    def use_references(self, path):
        """Target object and container of the following trials: the reference file of two demonstrations
        (models/object-finder-references.npz, or one of sim/demonstrations.py)."""
        files = self.R.model_files
        with self.np.load(path, allow_pickle=False) as z:
            hold = path if "report" in z.files else files.HOLD_REFERENCE       # grasped object in the wrist image
        self.shim.object_finder = self.shim._install_object_finder(dict(
            kind="learned", model=files.FINDER, column_model=files.FINDER, box_model=files.FINDER,
            external_model=self.external_finder,
            references=Path(path), hold_reference=hold,
            require_geometry=True, require_closing_band=True, require_wall_height=True))

    def _table_gate(self, gate):
        """The table clearance check of the robot with the joints as measured by its encoders, and the table at the
        height at which the fingertips touch it in that frame."""
        np, R = self.np, self.R
        camera = R.cem.load_column_camera(R.model_files.ARM_AND_TABLE)
        kinematics = R.established.SO101MuJoCoKinematics(R.established.DEFAULT_KINEMATICS_MODEL)

        def forward_anchors(states):
            states = np.asarray(states, np.float64)
            anchors = kinematics.forward_anchors_qpos(camera.to_hinges(states.reshape(-1, 6)))
            return np.asarray(anchors).reshape(*states.shape[:-1], 3, 3)
        kinematics.forward_anchors, kinematics._to_hinges = forward_anchors, camera.to_hinges
        return dataclasses.replace(gate, kinematics=kinematics, table_z_mm=round(camera.table_z * 1000., 3))

    def external_cameras(self, pictures, states):
        """The image functions of the planner for recorded external images (letterbox224), each with the joint reading
        at capture time."""
        from fcpg.v21_hand_forecast import in_picture
        arm = self.R.cem.load_column_camera(self.arm_and_table)
        if self.hand_forecast is None:
            return [arm] * len(pictures)
        return [in_picture(arm, self.hand_forecast,
                           SimpleNamespace(last_model_tokens=(None, tokens), last_token_joints=(None, q)))
                for tokens, q in zip(self.owner.model_tokens.encode(pictures), states)]

    def set_task(self, text):
        """The instruction of the following trials (the language category): the token ids of the runtime (the robot
        service refuses words outside the vocabulary of the package: the check of TrialOwner). The localization
        networks identify the fish and the box by the demonstrations, not by the instruction."""
        if text == self.task:
            return
        from fcpg.v21_data import TaskVocabulary
        config = json.loads((self.R.model_files.CHECKPOINT / "config.json").read_text())
        ids = TaskVocabulary(tuple(config["vocabulary"])).encode([text], device=self.owner.device)
        if (ids == 1).any():
            raise ValueError(f"trial instruction has untrained vocabulary: {text!r}")
        self.owner.runtime.text_ids = ids
        self.owner.task = self.shim.task = self.task = text

    @staticmethod
    def _column():
        from sim.realcams import column_from_calibration
        return column_from_calibration()

    def _home(self):
        """HOME, with the gripper opened as far as the target object requires (the fish: unchanged)."""
        q = self.tasks.HOME.copy()
        q[5] = max(q[5], self.R.cem.opens_to((self.shim.task_geometry or {}).get("grasp_jaw_reading")))
        return q

    def _robot(self, scene, start=None):
        from sim.robot import SimRobot
        return SimRobot(scene, self.tasks.HOME if start is None else start, clock=self.clock)

    def new_adapter(self, mode, seed, save_inputs=False):
        from sim.wrist_camera import WristCamera, wrist_response
        R, owner, env = self.R, self.owner, self.owner.io.robot.env
        a = R.cem.AlignmentCEMAdapter(
            mode, wrist_response(env, owner.kinematics), bf16=False, save_inputs=save_inputs, dynamics=self.dynamics,
            grip_latch=True, steer_approach=True, align_roll=True, wrist_token_memory=True,
            require_task_geometry=True, require_wall_height=True, final_admission=True,
            box_solid_camera=self.arm_and_table, unclipped_jaw=True, wrist_camera=WristCamera(env),
            max_roll_offset=MAX_ROLL_OFFSET, hand_forecast=self.hand_forecast,
            **self.planner_options,
            encoder_resolution=R.cem.gripper_encoder_resolution(kinematics=owner.kinematics)[0])
        a.attach(self.shim)
        if self.kept_still:
            from .blackout import keep_still
            keep_still(a.wrist_memory)
        a.planner.rng = self.np.random.default_rng(seed)
        self.shim.c4 = a
        return a

    def _start_fresh(self):
        """Reset between trials: images, readings and records are cleared, and the clock restarts."""
        R, owner, runtime = self.R, self.owner, self.owner.runtime
        self.clock.restart()
        finders = [self.shim.object_finder[name] for name in ("encoder", "column", "box")]
        for thing in (owner, owner.bridge, runtime, owner.model_tokens, *finders):
            _forget(thing)
        for finder in finders:
            if hasattr(finder, "clear_observation"):
                finder.clear_observation()
        owner.lens_cover, owner.lens_cover_status = R.canary.PaperCoverHold(), {}
        owner.source_evidence_store, owner._actuator_context_history = R.canary.SourceEvidenceStore(), None
        owner.frames, owner.io._last_raw_frames = {}, {}
        owner.acquisitions.clear()
        owner.last_object_relative = [0.0] * 8
        self.shim.exposure = None
        self.shim.targets = dict(display_only=True, control_input=False, targets={}, available=False)
        owner.target.reset()
        owner.stop_event.clear()
        runtime.stop()
        runtime.requires_home_after_incomplete_execution, runtime.state = False, None
        runtime.core.reader._projection_cache = None

    def _go_back_up(self, robot, blocks, camera):
        """After the release the arm retreats along its path of descent to the highest point, one segment's path per
        second, with the gripper opening unchanged: a placement is successful only if the object stays in the
        container without finger contact. (Opening the gripper displaces the fingertip midpoint by a few millimetres:
        less than 10 mm does not count as a descent.)"""
        np = self.np
        ways = [np.asarray(b["truth"]["q"], float) for b in blocks]
        height = 1000.0 * np.asarray(camera.jaw(np.stack(ways)))[:, 2]
        now, top = np.asarray(robot.goal, float), len(ways) - 1
        for k in reversed(range(len(ways) - 1)):
            if height[k] < height[top] - 10.0:
                break
            top = k if height[k] > height[top] else top
        for k in reversed(range(top, len(ways) - 1)):
            to = np.append(ways[k][:5], now[5])
            for part in np.arange(1, 31) / 30.0:
                robot.set_goal(now + part * (to - now))
                self.clock.sleep(1.0 / 30.0)
            now = to

    def run_trial(self, mode, scene, seed, log=print, save_inputs=False, start=None, noise=None, max_blocks=None):
        """One trial from HOME (or `start`, units): up to 32 action segments, ends with released_over_box or when the
        budget is exhausted. noise: corruption number of LIBERO-plus (1-50) for the external image. -> result dict.
        The record of every segment contains that of the adapter (`cem`, without the costs of the CEM iterations)."""
        import torch
        np, owner, shim, blackout, cover = self.np, self.owner, self.shim, self.owner.io.blackout, self.owner.io.cover
        self._start_fresh()
        start = self._home() if start is None else np.asarray(start, float)
        owner.io.robot.close()
        robot = owner.io.robot = self._robot(scene, start)
        seed_everything(seed)
        owner.io.noise = None if noise is None else (int(noise), np.random.default_rng([int(noise), int(seed)]))
        adapter = self.new_adapter(mode, seed, save_inputs)
        for hidden in (blackout, cover):
            if hidden is not None:
                hidden.reset()
        if owner.io.moving_camera is not None:
            owner.io.moving_camera.reset(seed)

        def builder(state, command_offsets):
            return adapter.builder(state if blackout is None else blackout.state(state), command_offsets)
        builder.wants_command_offsets = True
        with torch.inference_mode():                        # as the service observes, plans and executes
            owner.runtime.observe(owner.capture())
            shim.refresh_targets()
        self.clock.sleep(2.0)                                # as the robot's trial script waits before a trial
        q = np.asarray(robot.read_q())
        if np.abs(q - start).max() > 3.0:
            raise RuntimeError(f"not at the start pose before the trial: {q.tolist()}")
        from .prolonged_occlusion import prediction_error
        blocks, outcome, error, started, motion = [], "budget_exhausted", None, self.clock(), None
        for block in range(1, (MAX_BLOCKS if max_blocks is None else max_blocks) + 1):
            if block == 2 and self.random_motion is not None:
                motion = self.random_motion.run(seed)
            look_again = blackout is not None and blackout.begin(block)
            owner.stop_event.clear()
            plan = (owner.bridge.plan if block == 1 or look_again else owner.bridge.plan_from_completed_observation)
            try:
                with torch.inference_mode():
                    plan(command_builder=builder, action_source=adapter.source)
                    owner.target.note(adapter.record)
                    if getattr(owner.bridge, "last_plan_observation_source", None) == "fresh_capture":
                        shim.refresh_targets()
                    result = owner.bridge.execute()
            except Exception as exc:                          # the service records execution_error and stops
                outcome, error = f"execution_error:{type(exc).__name__}", f"{type(exc).__name__}: {exc}"
                log(dict(block=block, error=error))
                break
            record = deepcopy(adapter.record)
            record.pop("rounds", None)
            with torch.inference_mode():
                shim.refresh_targets()
            latch = record.get("grip_latch") if isinstance(record.get("grip_latch"), dict) else {}
            row = dict(block=block, t=round(self.clock() - started, 2),
                       dispatch_age_s=result.get("source_q_age_at_dispatch_epoch_s"),
                       planning_timing=result.get("planning_timing"),
                       commands=np.asarray(result.get("commands_position", []), float).round(2).tolist(),
                       action_source=result.get("action_source"), released_over_box=bool(record.get("released_over_box")),
                       latch=latch.get("event"), holding=latch.get("holding"), truth=robot.truth(),
                       wrist_camera_dark=blackout is not None and blackout.dark,
                       covered=[] if cover is None else [v for v in cover.cameras if cover.hides(v)],
                       camera_moves=0 if owner.io.moving_camera is None else owner.io.moving_camera.moves,
                       prediction=prediction_error(result, owner.kinematics), cem=record)
            blocks.append(row)
            log(row)
            if record.get("released_over_box"):
                outcome = "released_over_box"
                break
        owner.bridge.stop()
        occluded_s = None if cover is None or cover.since is None else round(self.clock() - cover.since, 1)
        if outcome == "released_over_box":
            self._go_back_up(robot, blocks, adapter.column_camera)
        self.clock.sleep(2.0)                                # until the object is at rest
        truth = robot.truth()
        return dict(mode=mode, seed=seed, outcome=outcome, error=error, blocks=len(blocks),
                    fish_in_box=truth["fish_in_box"], truth=truth, rows=blocks, motion=motion, occluded_s=occluded_s)
