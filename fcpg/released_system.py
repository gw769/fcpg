"""The configuration of the released system, shared by the simulator (sim/driver.py) and the robot service
(scripts/serve_so101_v21_research.py --released-system), so that both run the same planner, object localization,
kinematics and table check.

TargetInput completes the image capture of the robot (scripts/canary_so101_v21_research.TrialOwner) with the target
input of the Actor (fcpg/v21_target_token.py); robot_owner is this owner on the hardware; service_options are the
arguments of fcpg/v21_live_service.V21LiveService.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch

from . import model_files as files

SERVICE = dict(clearance_floor_mm=-10.0, normal_follow_budget_s=0.4, maximum_lateness_s=0.2)
MAX_BLOCKS = 32                                 # action segments of a trial
MAX_ROLL_OFFSET = 40.                           # units
ARM = 5


def measure_as_encoders(kinematics, low, high):
    """Interprets the units -100..100 of the arm over the calibrated range of each joint (low, high [5], radians)
    instead of that of the model file."""
    kinematics.all_joint_ranges = np.array(kinematics.all_joint_ranges, dtype=np.float64)
    kinematics.all_joint_ranges[:ARM] = np.stack((low, high), axis=1)
    kinematics.joint_ranges = kinematics.all_joint_ranges[:ARM].copy()
    return kinematics


def joint_ranges(camera):
    """The calibrated ranges of the five arm joints (radians) of a camera file with the calibration of the robot."""
    ends = camera.to_hinges(np.array([[-100.] * 6, [100.] * 6]))[:, :ARM]
    return ends[0], ends[1]


def table_gate(gate):
    """The table clearance check of the robot with the joints as measured by its encoders, and the table at the height
    at which the fingertips touch it in that frame."""
    from scripts import serve_so101_prod_v17_7 as established
    from .v21_alignment_cem import load_column_camera
    camera = load_column_camera(files.ARM_AND_TABLE)
    kinematics = established.SO101MuJoCoKinematics(established.DEFAULT_KINEMATICS_MODEL)

    def forward_anchors(states):
        states = np.asarray(states, np.float64)
        anchors = kinematics.forward_anchors_qpos(camera.to_hinges(states.reshape(-1, 6)))
        return np.asarray(anchors).reshape(*states.shape[:-1], 3, 3)
    kinematics.forward_anchors, kinematics._to_hinges = forward_anchors, camera.to_hinges
    return dataclasses.replace(gate, kinematics=kinematics, table_z_mm=round(camera.table_z * 1000., 3))


def finder_options(references=None, external_model=files.EXTERNAL_FINDER):
    """The object localization with the reference file of two demonstrations (models/object-finder-references.npz, or
    one of sim/demonstrations.py)."""
    references = files.FINDER_REFERENCES if references is None else references
    with np.load(references, allow_pickle=False) as z:
        hold = references if 'report' in z.files else files.HOLD_REFERENCE       # grasped object in the wrist image
    return dict(kind='learned', model=files.FINDER, column_model=files.FINDER, box_model=files.FINDER,
                external_model=external_model, references=references, hold_reference=hold,
                require_geometry=True, require_closing_band=True, require_wall_height=True)


def planner_options(kinematics, wrist_camera, hand_forecast, arm_and_table=files.ARM_AND_TABLE, **changes):
    """The options of the CEM planner (fcpg/v21_alignment_cem.AlignmentCEMAdapter)."""
    from .v21_alignment_cem import gripper_encoder_resolution
    return {**dict(bf16=False, grip_latch=True, steer_approach=True, align_roll=True, wrist_token_memory=True,
                   require_task_geometry=True, require_wall_height=True, final_admission=True, unclipped_jaw=True,
                   box_solid_camera=arm_and_table, wrist_camera=wrist_camera, max_roll_offset=MAX_ROLL_OFFSET,
                   hand_forecast=hand_forecast, committed_grasp=True,
                   encoder_resolution=gripper_encoder_resolution(kinematics=kinematics)[0]), **changes}


class TargetInput:
    """TrialOwner whose observations contain the target input of the Actor, from the localization results of the same
    images. localizer: the object with refresh_targets(), targets, exposure and the planner c4 (the robot service)."""
    localizer = target = None

    def prepare_kinematics(self):
        """Before the hardware is opened: joints as measured by the encoders, and the table check in that frame."""
        from .v21_alignment_cem import load_column_camera
        measure_as_encoders(self.kinematics, *joint_ranges(load_column_camera(files.ARM_AND_TABLE)))
        self.clearance = table_gate(self.clearance)

    def capture(self):
        endpoint = super().capture()
        if self.target is None:
            return endpoint
        self.localizer.refresh_targets()
        vector = self.target.read(self.localizer.c4, self.localizer.targets, endpoint.q[0].detach().cpu().numpy())
        self.last_place_goal = vector.tolist()
        goal = torch.as_tensor(vector, device=endpoint.q.device)[None]
        self.last_endpoint = self.localizer.exposure = dataclasses.replace(
            endpoint, observation=dataclasses.replace(endpoint.observation, place_goal=goal))
        return self.last_endpoint


def robot_owner(*args, **options):
    """The owner of the hardware (V21LiveService, owner_factory)."""
    from scripts.canary_so101_v21_research import TrialOwner

    class Owner(TargetInput, TrialOwner):
        pass
    return Owner(*args, **options)


def service_options(mode, response, *, device='cuda:0', references=None, dynamics='lewm', owner_factory=robot_owner):
    """The arguments of V21LiveService with which it runs the released system. mode: 'control', or 'shadow' (the
    planner is computed and recorded, the Actor moves the arm). response: the geometry of the wrist camera on the
    gripper (fcpg/v21_alignment_cem.GeometricResponse). dynamics: 'lewm', or 'commands' (without the prediction of the
    LeWM: the planner assumes perfect tracking of all commands). As in the simulator, every segment is planned once
    (replan_on_execute would plan it again when planning took longer than 0.5 s)."""
    from .v21_alignment_cem import load_column_camera
    from .v21_hand_forecast import load_hand_forecast
    from .wrist_camera import MountedWristCamera
    kinematics = measure_as_encoders(response.kinematics, *joint_ranges(load_column_camera(files.ARM_AND_TABLE)))
    return dict(owner_factory=owner_factory, normal_follow_budget_s=SERVICE['normal_follow_budget_s'],
                hardware_maximum_lateness_s=SERVICE['maximum_lateness_s'],
                clearance_floor_mm=SERVICE['clearance_floor_mm'], trial_max_blocks=MAX_BLOCKS,
                replan_on_execute=False, home_lift_below_floor=True,
                object_finder=finder_options(references), alignment_cem=mode, alignment_response=response,
                alignment_cem_options=planner_options(kinematics, MountedWristCamera(response),
                                                      load_hand_forecast(files.HAND_FORECAST, device),
                                                      dynamics=dynamics))
