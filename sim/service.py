"""The robot service (fcpg/v21_live_service.V21LiveService) with the simulated arm in place of the hardware: the same
planning, execution, trial loop, HOME and safety checks as on the robot, on the virtual clock (sim/clock.py). The wrist
camera is given to the service as on the robot, by its mounting on the gripper (GeometricResponse).

    service = SimulatedService(output, scene)
    service.trial_result()          # one trial, started from HOME
    service.handle("home")          # HOME, as with the button of the dashboard
"""
from __future__ import annotations

import functools
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .clock import Clock, _Time
from .driver import TASK, import_release, make_owner_class, repeatable, seed_everything


class SimulatedService:
    def __init__(self, output, scene, *, mode="control", device="cuda:0", start=None, response=None, references=None,
                 dynamics="lewm", **changes):
        """response: the geometry of the wrist camera; None: that of the simulated camera. changes: arguments of
        V21LiveService that differ from the released configuration, e.g. clearance_floor_mm."""
        import numpy as np
        repeatable()
        R = self.R = import_release()
        from fcpg import v21_live_service as live
        from scripts.serve_so101_realtime_fcpg_lewm import HardwareSO101IO
        from . import tasks
        from .robot import SimRobot
        from .wrist_camera import wrist_response
        files, released, clock = R.model_files, R.released, Clock()
        self.np, self.tasks, self.clock, self.output = np, tasks, clock, Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        for view in ("wrist", "column"):                     # capture() checks only that the device path exists
            (self.output / f"sim-{view}.device").touch()
        R.established.DEFAULT_WRIST_DEVICE = str(self.output / "sim-wrist.device")
        R.established.DEFAULT_COLUMN_DEVICE = str(self.output / "sim-column.device")
        self.graphics = ThreadPoolExecutor(1)                # a rendering context belongs to one thread; trials have their own

        class Robot(SimRobot):
            def render(robot, view):
                return self.graphics.submit(SimRobot.render, robot, view).result()

            def close(robot):
                self.graphics.submit(SimRobot.close, robot).result()
        self.new_robot = lambda scene, start=None: self.graphics.submit(
            Robot, scene, tasks.HOME if start is None else start, clock=clock).result()
        robot = self.new_robot(scene, start)
        Owner = make_owner_class(R)

        class Wait(threading.Event):
            """The waits of the robot code advance the virtual clock."""
            def wait(self, timeout=None):
                return clock.wait(self, 0. if timeout is None else timeout)

        def owner_factory(root, output, task, device, open_hardware=True, **options):
            owner = Owner(root, output, task, device, robot, clock)
            owner.stop_event = Wait()
            owner.bridge.request_stop, owner.bridge.cancelled = owner.stop_event.set, owner.stop_event.is_set
            owner.bridge.wait = lambda seconds: clock.wait(owner.stop_event, seconds)
            owner.io.command_journal_root = self.output / "command_journal"
            owner.io.command_journal_root.mkdir(exist_ok=True)
            owner.io._start_command_journal = types.MethodType(HardwareSO101IO._start_command_journal, owner.io)
            owner.io._append_command_journal = HardwareSO101IO._append_command_journal
            owner.io._settle_commanded_endpoint = functools.partial(settle, owner)
            return owner

        def settle(owner, goal, *, period_s, stop_event, journal_path=None):
            """HOME: until the arm is at rest."""
            before = np.asarray(owner.io.robot.read_q(), np.float64)
            for _ in range(100):
                clock.wait(stop_event, .05)
                now = np.asarray(owner.io.robot.read_q(), np.float64)
                if np.abs(now - before).max() <= owner.io.settle_step_tolerance / 4.:
                    break
                before = now
            return types.SimpleNamespace(outcome="settled")

        live.execute_home_readback_chunk = functools.partial(R.home.execute_home_readback_chunk, clock=clock)
        R.home.time = _Time(clock)

        class Service(R.V21LiveService):
            def _monitor_q(self):
                """The background readback has no place on a virtual clock."""

            def _learned_targets(self, view_sources):
                with clock.operation("targets"):
                    return super()._learned_targets(view_sources)
        kinematics = R.established.SO101MuJoCoKinematics(R.established.DEFAULT_KINEMATICS_MODEL)
        if response is None:
            released.measure_as_encoders(kinematics, *released.joint_ranges(R.cem.load_column_camera(files.ARM_AND_TABLE)))
            response = wrist_response(robot.env, kinematics)
        options = released.service_options(mode, response, device=device, references=references, dynamics=dynamics,
                                           owner_factory=owner_factory)
        self.service = Service(files.CHECKPOINT, self.output, device=device, task=TASK, clock=clock,
                               target_diagnostics=True, **{**options, **changes})

    def handle(self, action, payload=None):
        return self.service.handle(action, payload)

    def use_references(self, path):
        """Target object and container of the following trials (a reference file of sim/demonstrations.py)."""
        service = self.service
        service.object_finder = service._install_object_finder(self.R.released.finder_options(Path(path)))
        service.c4 = service._new_planner()
        service.c4.attach(service)

    def replace_scene(self, scene, start=None):
        """The next scene, with the arm at `start` (the objects have been put back by the operator)."""
        owner = self.service.owner
        owner.io.robot.close()
        owner.io.robot = self.new_robot(scene, start)

    def trial_result(self, seed=0):
        """One trial from HOME, started as from the dashboard -> its record and the true state of the scene."""
        service, robot = self.service, self.service.owner.io.robot
        seed_everything(seed)
        service.c4.planner.rng = self.np.random.default_rng(seed)
        self.clock.sleep(2.0)                                # as in the simulation exam (sim/driver.py)
        service.handle("trial")
        service.trial.join(timeout=None)
        status = service.trial.status()
        self.clock.sleep(2.0)
        return dict(status, truth=robot.truth())
