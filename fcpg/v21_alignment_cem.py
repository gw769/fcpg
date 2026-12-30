"""The planning step of the paper (ICRA2027 sec. IV-D) with the models of this system.

One action segment: the frozen FCPG reader and the Actor propose five commands; the CEM (32 candidates, 8 elites, 3
iterations) searches around this proposal; the LeWM (the FCPG-conditioned joint-response model,
fcpg/v21_full_patch_lewm.py) predicts the joint trajectory of every candidate; the candidates are ranked by the
alignment of gripper and target at the predicted state after the commands that are executed before the next image (all
five of the segment). The deviation from the Actor's proposal has no weight in the cost, but the proposal is kept
unless a candidate has a lower predicted cost.

Target: with the gripper open the object to be grasped, while an object is held the container. If no position of the
target is available, nothing is planned and the Actor's proposal is executed.

Alignment in the table plane (plane law): the target is a position on the table in the base frame. For the object it
comes from the wrist image, projected with the calibration of the wrist camera, or from the external image: the
position at which the gripper would appear at the pixel of the object, according to the end-effector projection network
(fcpg/v21_hand_forecast.py) or, without it, to a calibrated camera pose. While the images are missing, the last position
is propagated by proprioception. For the container it is the centre of its cuboid (below). A candidate is a desired
displacement of the gripper at the end of the segment (mm: horizontal, and vertical where a height is required) and of
the wrist roll; inverse kinematics converts it to joint displacements, which are applied gradually over the five
commands. The cost (mm) is the horizontal distance of the predicted gripper position from the target, plus the
deviations from the grasp height and the grasp pitch of the demonstrations, from an orientation of the gripper across
the long axis of the object (align_roll) and, during transport, from the commanded height.

Alignment in the wrist image: the variant of the paper ("currently available object-gripper geometry, augmented by the
measured joint-to-image response"), still used for a container that is only visible in the wrist image. The object token
(object centre minus gripper centre, at the planning configuration) is propagated by a linear response fitted on
completed action segments of the robot (WristResponse) or, with GeometricResponse, by geometry: forward kinematics of
the robot, a pinhole wrist camera fixed to the gripper frame and the object on the table plane (error 7.6 px against
10.0 px with the fixed table, on held-out segments). A candidate is a desired image displacement (2 numbers); the
minimum-norm joint displacement for it is bounded by MAX_OFFSET. A free search over all joints would leave the
directions that the cost does not observe to random drift.

Approach: with steer_approach=True (the configuration of this system) the approach to the object is searched in every
segment. Without it, the Actor's proposal is executed unchanged while the Actor itself moves an arm joint by more than
TRAVEL in the segment. In robot trials the approach of the Actor alone rotated too little and descended beside the
fish.

Closing: a closing command at the object is admitted only if the measured gripper centre lies inside the capture
rectangle given by the opening of the gripper, the width of the fingertips, the dimensions of the object and the angle
between them (_close_gate_check), and if the gripper is low enough; the Actor had closed the gripper with the fish at a
distance of 30-120 px. Otherwise the command is deferred and the alignment continues. The number of deferrals is not
limited: if a finger rests on the object, a trial can remain in this state until its segments are exhausted. While the
gripper is closing nothing is searched, so that the arm follows the Actor until the grasp is completed. The gripper
command remains that of the Actor, except for the grasp latch.

Admission: the candidates are checked in the order of their cost. A selection that the safety check of the robot
service would reject is replaced by an admissible one, otherwise by holding the present configuration.

End of a trial: after an object was held, released_over_box is recorded at the first segment that starts with the
gripper open again, the object no longer between the fingers and the container in the wrist image;
fcpg/v21_capped_trial.py then ends the trial. It is a report of the planner, not a verified success. In eleven recorded
robot trials it was triggered in the three in which the fish was placed in the box, at the segment of the release, and
in none of the others. The external image cannot be used instead: its mask of the drop zone covers only part of the box,
so that a fish in the box is never inside it. With the grasp latch in control, the adapter also records it at a segment
that starts with the gripper open after the latch has released, until the next grasp: an object that falls straight down
into the container may still appear between the open fingers in the wrist image.

Grasp latch (GripLatch, adapter option grip_latch): a hand-written control rule for joint 6 only. In 4 of 7 robot trials
the gripper command of the Actor opened slowly during the lift, and the fish slipped; in the 2 successful ones it
remained at the reading until the box was reached. From the grasp on, the gripper is therefore held slightly below its
reading (never opening) until the Actor commands an open gripper above the container, or until nothing is held any more.

Container: with box_solid_camera the adapter measures the container in the external image. A cuboid on the table is
fitted to the cells detected by the container localization network (fit_box_solid), once at the first segment of a
trial; its dimensions are those of the demonstrations if the reference file contains them, otherwise they are fitted
too. While an object is held, the candidates are ranked by the horizontal distance of the predicted gripper position
from the centre of the cuboid. The reason: with the wrist tilted up, the box appears centred in the wrist image while
the gripper is still above its near wall. The search also covers the gripper height, and every mm by which the LeWM
predicts the gripper to end below the last command of the Actor costs SAG_WEIGHT (the loaded arm ended 5-10 mm below its
commands in every segment). An object longer than the container is wide is meanwhile rotated along its longer side.
For the release above the container the gripper is lowered to the release height of the demonstrations.

Modes: 'shadow': the commands of the Actor are executed, the planner is only recorded. 'control': the selection of the
planner is executed. At dispatch the plan is updated as in fcpg/v21_c4_service.py: the Actor at the measured
configuration plus the arm displacement already selected for this segment (rejected if the plan is older than
DISPATCH_MAX_AGE_S).
"""
import json
import math
import time
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from scripts.serve_so101_prod_v17_7 import PATH_INTERPOLATION_STEP_POSITION, is_stationary_block

import numpy as np
import torch

MODES = ('shadow', 'control')
SOURCES = dict(shadow='v21_actor_align_shadow', control='v21_lewm_align_cem')
RECORD_KEY = 'alignment_cem'
# Prediction of the joint trajectory of every candidate: the LeWM or, as an ablation of its contribution, perfect
# tracking of all commands, as assumed by a planner without a world model. Everything else in the search is unchanged.
DYNAMICS = dict(lewm='the system LeWM (fcpg/v21_full_patch_lewm.py)',
                commands='none: the arm reaches every command exactly (ablation of the LeWM)')
POPULATION, ELITES, ITERATIONS = 32, 8, 3      # the paper's live CEM configuration
ADMISSION_SAMPLES = 32                         # nearest-admissible safety repair budget, independent of CEM POPULATION
PREFIX = 5                                     # commands executed before the next image; the state after them is
                                               # scored. The service executes all five commands of a segment
                                               # (--no-replan-on-execute) and captures the next image after it. Scoring
                                               # the state after the third command (60% of the gradually applied
                                               # displacement) underestimated the image displacement by a factor of
                                               # 2.4-2.8, and the arm oscillated from side to side
ARM = 5
SEARCH_JOINTS = (0, 1, 2, 3)                   # pan, lift, elbow, wrist flex; wrist roll and the gripper stay the Actor's
MAX_OFFSET = np.asarray((8., 4., 4., 3.))      # only for the alignment in the wrist image and for the
                                               # replacement of rejected selections (units)
# align_roll: the gripper should close across the long axis of the object. The two demonstrations never rotate the
# wrist, so neither the Actor nor a search over four joints does. While the gripper is open and aimed at the object, the
# search therefore also rotates the wrist roll, and the cost of a candidate contains, besides the offset, the distance
# of the object's ends from lying across the predicted closing line of the gripper, along the arc on which they turn
# (mm, weighted 1:1 with the position error in the table plane).
ROLL = 4                                       # wrist roll (1.69 degrees of the closing line per unit, calibration of
                                               # the robot)
MAX_ROLL_OFFSET = 20.                          # maximum roll deviation from the Actor's last command of the segment
                                               # (the adapter option max_roll_offset sets another)
FISH_LENGTH_AGREE = .25                        # dimensionless ratio: the mask in the external image is complete if its
                                               # length on the table lies in [(1 - FISH_LENGTH_AGREE), (1 +
                                               # FISH_LENGTH_AGREE)] * object_length_mm of the demonstrations; an
                                               # incomplete one is only used as long as there is nothing better
OUTLINE_CELL_M = .015                          # lower bound of this tolerance: one cell of a mask in the external image
                                               # covers 6 to 17 mm of the table, so the length of a small object is not
                                               # measurable to 25% (length_bounds_m)
DROPPED_ABOVE_MM = 40.                         # if the grasp latch finds the gripper empty at more than this height
                                               # above the table, the object was dropped elsewhere: its stored position
                                               # and length on the table are discarded, and the next mask determines
                                               # them again. (In one robot trial the object slipped into the box from a
                                               # height of 132 mm; the stored position remained on the table, and the
                                               # arm searched there until the end of the trial)
TRAVEL = 8.                                    # no search while the Actor itself moves an arm joint by more than this
                                               # in the segment
RAMP = np.asarray((.2, .4, .6, .8, 1.))
IMAGE = 224.
OPEN_GRIP = 15.                                # the gripper counts as open from this reading on (20 was too high: the
                                               # Actor partly closes to 18-20 during the final approach, so that the
                                               # alignment and its closing check were inactive and the gripper closed
                                               # with the fish 30 px off-centre)
OPEN_ABOVE_HOLD = 5.4                          # for an object held wider than the fish (9.6) in the demonstrations:
                                               # this much above its own reading (open_from)
CLOSE_STEP = 3.                                # the proposal closes the gripper if its last gripper command is this far
                                               # below it
SQUEEZE = 3.                                   # GripLatch legacy v1..v4 fallback only (v5 reads grasp_hold_squeeze_units)
# GripLatch locks grasp_reading once settled and holds the demonstrated grasp_hold_squeeze_units below it.
KEPT_APART = .5                                # GripLatch: an object is held if the settled reading is at least this
                                               # far above the reference command (last_sent before the hold;
                                               # latch.command while holding)
STOPPED_SHORT = 2.5                            # GripLatch: or if the fingers stopped this far above their last command.
                                               # If a segment ends before its goal is reached, the arm holds its present
                                               # configuration, and an inelastic object then causes no difference to the
                                               # command; an empty gripper closes to within 2 units of its command
CLOSED_GRIP = 2.                               # GripLatch: below this reading the fingers touch each other and nothing
                                               # is held (those of the robot touch at 1.3 units, which KEPT_APART does
                                               # not exclude at command 0)
LOST_PLANS = 2                                 # GripLatch: nothing is held after this many consecutive plans without
                                               # KEPT_APART
SETTLE_PLANS = 3                               # GripLatch: an object that yields slightly at every planning step counts
                                               # as settled after this many (with 6, a round object slipped out of the
                                               # gripper while the arm waited)
RELEASE_OPEN = 30.                             # GripLatch: a release opens at least this far (HOME opens to about 31)
OPEN_BEYOND_HOLD = 20.4                       # for an object held wider than the fish (9.6) in the demonstrations: this
                                               # much above its own reading, the clearance used for the fish (opens_to)
# committed_grasp: descent and closing as one motion that is carried through, instead of a decision in every planning step
FIXED_FINGER_MM = 8.                            # clearance between the fixed finger and the object when the gripper
                                                # closes: only one finger moves, and it pushes the object over the whole
                                                # clearance of the other one (simulated grasps: 0.77 held up to 12 mm,
                                                # 0.60 beyond 18 mm; round objects in closed loop: 0.76 lifted below 4
                                                # mm, 0.94 above)
CLOSE_BELOW_MM = (2., 8.)                       # clearance of the gripper above the table when it closes, also where the
                                                # demonstrations closed higher (closed loop, objects up to 32 mm high:
                                                # 0.90 lifted below 10 mm, 0.14 above; higher ones 0.80 below 15 mm,
                                                # 0.52 above)
OVERLAP_MM = 8.                                 # the fixed finger beside the object: a measured overlap up to this one still
                                                # counts as aligned (simulated grasps: the finger glides off, 0.70 held)
KEEP_ALIGNED_MM = 10.                           # an alignment once reached is kept within this additional distance: on the
                                                # way down the gripper deviates by up to 10 mm, and rising again to the
                                                # approach height costs two planning steps
CLOSING_STEP = 5.                               # units per command (10 Hz) of a closing that is carried through
CLOSING_PLANS = 4                               # at most this many planning steps
CLOSED_AFTER = 2                                # fingers still apart after this many are kept apart by an object,
                                                # however wide it is
ACROSS_FIRST = np.asarray((.45, .85, 1., 1., 1.))        # a straight descent: share of the horizontal way and of the
DOWN_THEN = np.asarray((.1, .3, .55, .8, 1.))            # turn, and of the height, that each of the five commands covers
STRAIGHT_FROM_MM = 15.                          # for a descent of at least this height
DESCENT_SHARE = .5                              # a descent that covers less than this share of its planned way has been
AT_LIMIT_MM = 2.                                # stopped, as has one that is planned no longer than this. The gripper then
ON_OBJECT_MM = 5.                               # closes where it is, unless it is more than this above the closing band:
                                                # there a finger stands on the object (closings there: 2 of 37 lifted it,
                                                # apart from mugs). It is raised again by
RAISED_MM = 20.                                 # this much, and the next descent leads the fixed finger down
FURTHER_MM = 12.                                # this much further beside the object, as long as the other finger keeps
OTHER_FINGER_MM = 2.                            # this clearance
OVER_OBJECT_MM = 20.                            # within this distance the open gripper is over the object,
WAITING_PLANS = 2                               # and after this many planning steps there without a closing command of the
                                                # Actor the planner closes it (30 trials with at most 2 such steps: 27
                                                # successful; 5 with 7 to 24: none)
PUSHED_BESIDE_MM = 10.                          # an object that the closing fingers have pushed out lies this far
                                                # beside them (development scenes with both cameras occluded: 5 to 16)
SEARCH = (0., 1., -1.)                          # where the next grasp is aimed after 1, 2, 3 (4, ...) failed ones without
                                                # an image: at the stored position again, beside it on the side of the
                                                # base of the arm (7 of 9 displaced objects), beside it on the other side
# No container height is typed in here: without a measured container the release rule is inactive.
WAY_UNKNOWN_PLANS = 6                          # near the object with unknown orientation: for this many planning steps
                                               # the gripper neither descends nor closes, afterwards the object is
                                               # assumed to lie across it. In 733 simulated trials, 22 waited longer; 3
                                               # of these were successful
NEARLY_INSIDE_MM = 5.                          # an object that protrudes by at most this much from the opening of the
NEARLY_PLANS = 2                               # container for more than this many planning steps counts as inside (6
                                               # trials: 3 to 17 steps above the container)
ABOVE_WALLS_MM = 10.                           # the gripper lets go no lower than this above the walls of the container
WITHDRAWN_MM = 80.                             # after a release the open gripper is raised by this much
LOST_INSIDE_MM = 30.                           # an object lost while the gripper is this far inside the container lies in
                                               # it (6 of 7 trials with both cameras occluded)
RELEASE_DEFERRALS = 6                          # GripLatch: maximum number of deferred releases per grasp; then it
                                               # releases
WRIST_BOX_SIDE_PX = 40.                        # a release is deferred while the container extends less than this to
                                               # either side of the grasp point along x in the wrist image. (In one
                                               # robot trial the object was released 19 mm inside a container fitted to
                                               # the only corner visible in the external image and fell beside it: 11
                                               # px; 12 successful releases: at least 78 px)
NEAR_FISH_MM = 100.                            # task-specific (not part of task_geometry): with the gripper open, the
                                               # external image determines the target until the gripper is within this
                                               # distance of it on the table, even if the wrist image reports an object.
                                               # In robot trials the wrist localization reported one in every image (the
                                               # table, a monitor, a red bottle cap) with the fish 150-480 mm away; the
                                               # fish itself was detected from 165 mm, and the gripper closed at 29-39
                                               # mm
NEAR_BOX_MM = 30.                              # within this distance of the footprint of the measured container, a
                                               # wrist image that shows the container to one side guides the gripper
                                               # instead
BETWEEN_PX = 15.                               # non-latch wrist-image check only (released_over_box fallback)
RANKED_CHECKS = 8                              # the safety check is evaluated for at most this many candidates, in the
                                               # order of their cost. (Checking the whole ranking gained only about 3 px
                                               # in replays, and on the robot the additional selections stayed close to
                                               # the table before both safety stops)
DISPATCH_MAX_AGE_S = 2.0
RESPONSE_SCHEMA = 'v21-wrist-response-v1'
GEOMETRIC_SCHEMA = 'v21-wrist-geometric-response-v1'
GEOMETRIC_NAMES = ('focal_px', 'principal_x_px', 'principal_y_px', 'mount_rotvec_x', 'mount_rotvec_y', 'mount_rotvec_z',
                   'mount_x_m', 'mount_y_m', 'mount_z_m', 'table_z_m', 'jaw_midpoint_x_px', 'jaw_midpoint_y_px')
FD_STEP = 1.                                   # joint units for the central differences of the geometric response
COLUMN_SCHEMA = 'v21-column-self-calibration-v1'
ARM_SCHEMA = 'v21-arm-and-table-v1'                        # the same file without a camera
# The object's height above the table is the demonstrations' (object_grasp_height_m, task_geometry).
ARM_JOINT_NAMES = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')
# the same range on both sides of the arm
BOX_SOLID_LOW = np.asarray((.0, -.50, -np.pi / 2, .08, .08, .02))    # section 17.118:
BOX_SOLID_HIGH = np.asarray((.60, .50, np.pi / 2, .45, .45, .30))    # centre x, y, turn, length, width, height (m, rad)
BOX_SOLID_POPULATION, BOX_SOLID_ELITES, BOX_SOLID_ROUNDS, BOX_SOLID_RESTARTS = 64, 8, 40, 3
SAG_WEIGHT = 10.                               # while an object is transported: cost (mm of position error) per mm by
                                               # which the predicted gripper height at the end of the segment is below
                                               # the last command of the Actor. The arm sags under the load (5-10 mm per
                                               # segment, 59 mm over one transport on the robot), and the LeWM predicts
                                               # this (median error 2.3 mm), so the search raises the commands until the
                                               # arm itself ends at the height commanded by the Actor, which still
                                               # determines the height
SAG_SLACK_MM = 1.
LET_GO_SLACK_MM = 10.                          # if the reference contains the release height of the demonstrations
                                               # above the container, the release is deferred until the gripper is
                                               # within this distance of it. The Actor learned from the fish and its box
                                               # to release at 100-130 mm; from this height, objects bounced off a plate
# The gripper closes within the height band of the demonstrations [closing_band_low_mm, closing_band_high_mm]
# (task_geometry of the reference file).
STEP_SUPPORT_SCHEMA = 'v21-plane-law-step-support-v1'
STEP_SUPPORT_PATH = Path(__file__).resolve().with_name('plane-law-step-support-v1.json')
PLANE_LAW_REACH_MM = 100.0                     # task-space trust region (mm): the planned blocks' envelope (p99 end-point
                                               # departure = 98 mm over 3,751 planned blocks, max 122); limits
                                               # ||[dx, dy[, rise]]||_2 from Actor's block end, direction kept
PLANE_LAW_STOP_MM = 0.01                       # bounded exact-FK solver stopping tolerance (mm)
PLANE_LAW_MAX_ITERS = 30                       # bounded exact-FK solver outer LM iteration cap
BOX_SOLID_UNSEEN = .05                         # tie-breaking term of the fit: floor cells of the container outside the
                                               # image (whose border cuts the container; its extent beyond is not
                                               # visible) have this weight relative to the detected cells: the smallest
                                               # floor consistent with the image is preferred; the height follows from
                                               # the visible walls


def load_step_support(path=None):
    """Load and validate the LeWM real-data per-block joint step support JSON (missing or malformed -> hard error)."""
    src = STEP_SUPPORT_PATH if path is None else Path(path)
    if not src.is_file():
        raise FileNotFoundError(f'missing plane-law step support file: {src}')
    try:
        data = json.loads(src.read_text())
    except Exception as exc:
        raise ValueError(f'malformed plane-law step support JSON {src}: {exc}') from exc
    if not isinstance(data, dict) or data.get('schema') != STEP_SUPPORT_SCHEMA:
        raise ValueError(f'{src}: expected schema {STEP_SUPPORT_SCHEMA!r}')
    if data.get('joint_names') != list(ARM_JOINT_NAMES):
        raise ValueError(f'{src}: joint_names must match {list(ARM_JOINT_NAMES)!r}')
    r_j = data.get('r_j')
    if not isinstance(r_j, list) or len(r_j) != ARM:
        raise ValueError(f'{src}: r_j must be a list of {ARM} positive numbers')
    arr = np.asarray(r_j, np.float64)
    if arr.shape != (ARM,) or not np.isfinite(arr).all() or not np.all(arr > 0.):
        raise ValueError(f'{src}: r_j values must be finite and strictly positive')
    prov = data.get('provenance')
    if not isinstance(prov, dict):
        raise ValueError(f'{src}: missing provenance object')
    for key in ('chains', 'blocks', 'episodes'):
        val = prov.get(key)
        if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
            raise ValueError(f'{src}: provenance.{key} must be a positive int')
    if prov.get('boundary_crossings') != 0 or prov.get('nonfinite_blocks') != 0:
        raise ValueError(f'{src}: provenance reports boundary_crossings or nonfinite_blocks')
    if prov.get('exam_1400_rows_used') != 0:
        raise ValueError(f'{src}: provenance must report exam_1400_rows_used == 0')
    return data


STEP_SUPPORT = load_step_support()
STEP_SUPPORT_R_J = np.asarray(STEP_SUPPORT['r_j'], np.float64)
STEP_SUPPORT_R_J.setflags(write=False)


def _validate_planner_task_geometry(task_geometry, *, require=False, require_wall_height=False):
    """Validate task_geometry required by the planner (from a v3/v4 reference file of the object localization)."""
    if task_geometry is None:
        if require or require_wall_height:
            want = 'v4' if require_wall_height else 'v3/v4'
            raise ValueError(f'missing task_geometry: simulation path requires a {want} finder reference file')
        return None
    if not isinstance(task_geometry, dict):
        raise ValueError(f'task_geometry must be a dict, got {type(task_geometry).__name__}')
    req = ('object_length_mm', 'grasp_jaw_gap_mm')
    if require or ('closing_band_low_mm' in task_geometry) or ('closing_band_high_mm' in task_geometry):
        req = req + ('closing_band_low_mm', 'closing_band_high_mm')
    if require_wall_height:
        req = req + ('container_wall_height_mm',)
    out = dict(task_geometry)
    for key in req:
        if key not in task_geometry:
            raise ValueError(f'task_geometry missing required field {key!r}')
        val = float(task_geometry[key])
        if not np.isfinite(val):
            raise ValueError(f'task_geometry field {key!r} must be finite, got {val}')
        if key in ('object_length_mm', 'grasp_jaw_gap_mm', 'container_wall_height_mm') and val <= 0.:
            raise ValueError(f'task_geometry field {key!r} must be > 0, got {val}')
        out[key] = val
    if 'container_wall_height_mm' in task_geometry and 'container_wall_height_mm' not in req:
        wh = float(task_geometry['container_wall_height_mm'])
        if not np.isfinite(wh) or wh <= 0.:
            raise ValueError(f"task_geometry field 'container_wall_height_mm' must be finite > 0, got {wh}")
        out['container_wall_height_mm'] = wh
    for opt_pos in ('grasp_jaw_mid_clearance_mm', 'grasp_hold_squeeze_units', 'approach_jaw_mid_clearance_mm',
                    'outline_middle_height_mm', 'wrist_outline_middle_height_mm', 'let_go_jaw_mid_clearance_mm'):
        if opt_pos in task_geometry and task_geometry[opt_pos] is not None:
            v = float(task_geometry[opt_pos])
            if not np.isfinite(v) or v <= 0.:
                raise ValueError(f'task_geometry field {opt_pos!r} must be finite > 0, got {v}')
            out[opt_pos] = v
    if 'grasp_pitch_rad' in task_geometry and task_geometry['grasp_pitch_rad'] is not None:
        pr = float(task_geometry['grasp_pitch_rad'])
        if not np.isfinite(pr) or abs(pr) > math.pi + 1e-6:
            raise ValueError(f"task_geometry field 'grasp_pitch_rad' must be finite in [-pi, pi], got {pr}")
        out['grasp_pitch_rad'] = pr
    if 'closing_band_height_frame' in task_geometry and task_geometry['closing_band_height_frame'] is not None:
        hf = str(task_geometry['closing_band_height_frame'])
        if hf not in ('jaw_midpoint', 'lowest_anchor'):
            raise ValueError(f"task_geometry closing_band_height_frame must be 'jaw_midpoint' or 'lowest_anchor', got {hf!r}")
        out['closing_band_height_frame'] = hf
    if 'closing_band_low_mm' in out and out['closing_band_low_mm'] > out['closing_band_high_mm']:
        raise ValueError(
            f"task_geometry closing_band_low_mm ({out['closing_band_low_mm']}) > "
            f"closing_band_high_mm ({out['closing_band_high_mm']})"
        )
    return out


def open_from(grasp_jaw_reading):
    """The reading from which the gripper counts as open, for an object that was held at grasp_jaw_reading in the
    demonstrations."""
    return OPEN_GRIP if grasp_jaw_reading is None else max(OPEN_GRIP, float(grasp_jaw_reading) + OPEN_ABOVE_HOLD)


def opens_to(grasp_jaw_reading):
    """The opening of the gripper for an object that was held at grasp_jaw_reading in the demonstrations."""
    return RELEASE_OPEN if grasp_jaw_reading is None else max(RELEASE_OPEN, float(grasp_jaw_reading) + OPEN_BEYOND_HOLD)


def length_bounds_m(task_geometry):
    """(minimum, maximum) length of a mask on the table that agrees with object_length_mm of the demonstrations."""
    length = float(task_geometry['object_length_mm']) / 1000.
    return (min((1. - FISH_LENGTH_AGREE) * length, length - OUTLINE_CELL_M),
            max((1. + FISH_LENGTH_AGREE) * length, length + OUTLINE_CELL_M))


def knows_middle(task_geometry):
    """Whether the reference contains the height of the object's mask centre above the table."""
    return isinstance(task_geometry, dict) and task_geometry.get('outline_middle_height_mm') is not None


def object_grasp_height_m(task_geometry):
    """Height (m) above the table at which the object is projected: that of the demonstrated grasp, from v5
    task_geometry (grasp_jaw_mid_clearance_mm / 1000). Old v1..v4 references without v5 grasp geometry keep the
    previous projection height of 15 mm, with the reason recorded. A reference with the height of the mask centre
    (outline_middle_height_mm: an object that is taller than its grasp height) gives that height."""
    if knows_middle(task_geometry):
        return float(task_geometry['outline_middle_height_mm']) / 1000., 'task_geometry.outline_middle_height_mm'
    if (isinstance(task_geometry, dict)
            and task_geometry.get('closing_band_height_frame') == 'jaw_midpoint'
            and task_geometry.get('grasp_jaw_mid_clearance_mm') is not None):
        val = float(task_geometry['grasp_jaw_mid_clearance_mm'])
        if np.isfinite(val) and val > 0.:
            return val / 1000., 'task_geometry.grasp_jaw_mid_clearance_mm'
    return 0.015, 'legacy_ref_no_v5_grasp_height'


def wrist_object_height_m(task_geometry):
    """Height (m) above the table at which the centre of the object in the wrist image is projected: that camera sees a
    tall object mostly from above, with its centre above half the height (wrist_outline_middle_height_mm of the
    demonstrations). References without it: the height used for the external image."""
    if knows_middle(task_geometry) and task_geometry.get('wrist_outline_middle_height_mm') is not None:
        return (float(task_geometry['wrist_outline_middle_height_mm']) / 1000.,
                'task_geometry.wrist_outline_middle_height_mm')
    return object_grasp_height_m(task_geometry)


def gripper_encoder_resolution(camera=None, *, kinematics=None):
    """One tick of the gripper encoder in [0, 100] units (100 / tick span): the span of the robot's calibration when the
    camera file names one, else 4096 * (hi - lo) / (2 * pi) of the kinematics model's gripper range."""
    cal_span = None if camera is None else getattr(camera, 'gripper_cal_span_ticks', None)
    if cal_span is not None and np.isfinite(float(cal_span)) and float(cal_span) > 0.:
        return 100. / float(cal_span), 'robot_calibration_gripper_ticks'
    kin = kinematics if kinematics is not None else getattr(camera, 'kinematics', None)
    ranges = None if kin is None else getattr(kin, 'all_joint_ranges', None)
    if ranges is not None and len(ranges) >= 6:
        lo_r, hi_r = float(ranges[5][0]), float(ranges[5][1])
        span = 4096. * (hi_r - lo_r) / (2. * math.pi)
        if np.isfinite(span) and span > 0.:
            return 100. / span, 'kinematics_gripper_range_ticks'
    return None, 'encoder_resolution_unavailable'


def _solve_box_qp_4d(H, g, a, b):
    """Exact primal active-set solver for min_{a <= p <= b} 0.5 p^T H p + g^T p, H 4x4 SPD, a <= 0 <= b."""
    p = np.zeros(4, dtype=np.float64)
    act = [0, 0, 0, 0]
    for j in range(4):
        if b[j] - a[j] <= 1e-13:
            act[j] = 2
    for _ in range(16):
        free = [j for j in range(4) if act[j] == 0]
        p_sub = p.copy()
        if free:
            grad = H @ p + g
            if len(free) == 1:
                j0 = free[0]
                p_sub[j0] = p[j0] - grad[j0] / H[j0, j0]
            else:
                H_ff = H[np.ix_(free, free)]
                rhs = -grad[free]
                try:
                    d_f = np.linalg.solve(H_ff, rhs)
                except np.linalg.LinAlgError:
                    d_f = np.linalg.lstsq(H_ff, rhs, rcond=None)[0]
                for idx_k, j in enumerate(free):
                    p_sub[j] = p[j] + d_f[idx_k]
        alpha = 1.0
        blk_j = -1
        blk_side = 0
        for j in free:
            dj = p_sub[j] - p[j]
            if dj > 1e-14 and p_sub[j] > b[j] + 1e-12:
                step = max(0.0, (b[j] - p[j]) / dj)
                if step < alpha:
                    alpha = step
                    blk_j = j
                    blk_side = 1
            elif dj < -1e-14 and p_sub[j] < a[j] - 1e-12:
                step = max(0.0, (a[j] - p[j]) / dj)
                if step < alpha:
                    alpha = step
                    blk_j = j
                    blk_side = -1
        if blk_j < 0:
            p = np.clip(p_sub, a, b)
            mu = H @ p + g
            worst_viol = 1e-11
            rel_j = -1
            for j in range(4):
                if act[j] == -1 and -mu[j] > worst_viol:
                    worst_viol = -mu[j]
                    rel_j = j
                elif act[j] == 1 and mu[j] > worst_viol:
                    worst_viol = mu[j]
                    rel_j = j
            if rel_j < 0:
                return p
            act[rel_j] = 0
        else:
            p = np.clip(p + alpha * (p_sub - p), a, b)
            p[blk_j] = b[blk_j] if blk_side == 1 else a[blk_j]
            act[blk_j] = blk_side
    return np.clip(p, a, b)


@dataclass(frozen=True)
class WristResponse:
    """Measured response of the object's offset in the wrist image to the five arm joints: px per unit, [2, 5]."""
    jacobian: np.ndarray
    pairs: int = 0
    source: str = ''

    def __post_init__(self):
        jacobian = np.asarray(self.jacobian, np.float64)
        if jacobian.shape != (2, ARM) or not np.isfinite(jacobian).all():
            raise ValueError('wrist response must be a finite [2, 5] matrix')
        searched = jacobian[:, list(SEARCH_JOINTS)]
        if np.linalg.matrix_rank(searched, tol=1e-3) < 2:
            raise ValueError('wrist response does not identify both image directions')
        object.__setattr__(self, 'jacobian', jacobian)
        # smallest joint change for an image shift, each joint measured against what it may depart: [4, 2]
        weight = np.diag(MAX_OFFSET ** 2)
        object.__setattr__(self, 'inverse', weight @ searched.T @ np.linalg.inv(searched @ weight @ searched.T))

    def shift(self, joint_change):
        """[..., 5] change of the arm joints -> [..., 2] change of the object's offset in px."""
        return np.asarray(joint_change, np.float64) @ self.jacobian.T

    def offset(self, shift_px):
        """[..., 2] desired change of the object's offset -> [..., 4] minimum-norm change of the searched joints."""
        return np.asarray(shift_px, np.float64) @ self.inverse.T


def fit_response(joint_change, offset_change_px):
    """Least squares over completed block pairs: [n, 5] joint changes, [n, 2] px -> [2, 5]."""
    joint_change = np.asarray(joint_change, np.float64)
    offset_change_px = np.asarray(offset_change_px, np.float64)
    if joint_change.ndim != 2 or joint_change.shape[1] != ARM or offset_change_px.shape != (len(joint_change), 2):
        raise ValueError('response fit needs [n, 5] joint changes and [n, 2] offset changes')
    if len(joint_change) < 20:
        raise ValueError('response fit needs at least 20 completed block pairs')
    return np.linalg.lstsq(joint_change, offset_change_px, rcond=None)[0].T


def _swept(sides):
    """12 x the second moments [2, 2] of the region covered by a point that is moved along each of `sides` [n, 2] (for
    the two sides of a rectangle: its squared length and width)."""
    sides = np.where(sides[:, 1:] < 0., -sides, sides)
    sides = sides[np.argsort(np.arctan2(sides[:, 1], sides[:, 0]))]
    corner = np.cumsum(np.concatenate((-.5 * sides.sum(0)[None], sides, -sides[:-1])), axis=0)
    following = np.roll(corner, -1, axis=0)
    area = corner[:, 0] * following[:, 1] - corner[:, 1] * following[:, 0]
    return sum(np.einsum('i,ij,ik->jk', area, v, v) for v in (corner, following, corner + following)) / area.sum()


def _own_place(along, across, behind=(0., 0.)):
    """Position of an object on the table from its mask in an oblique view -> its own (unit axis [2], length, width).
    along, across [2]: the long and the short axis of the mask, projected onto the table with their lengths. An
    oblique view shortens one direction, so the longest direction on the table is neither of them but that of both
    combined. behind [2]: displacement of the mask due to the height of the object, whose mask then also covers the
    table behind it: the object is the rectangle that, swept along `behind`, covers the same region as the mask."""
    def root(spread):
        values, vectors = np.linalg.eigh(spread)
        return (vectors * np.sqrt(np.maximum(values, 0.))) @ vectors.T

    seen = root(np.outer(along, along) + np.outer(across, across))
    own, least = seen, 1e-3 * np.linalg.norm(along)
    for _ in range(40 if np.any(behind) else 0):
        values, vectors = np.linalg.eigh(own)
        values = np.maximum(values, least)
        own = (vectors * values) @ vectors.T + seen - root(_swept(np.stack((*(vectors * values).T, behind))))
    values, vectors = np.linalg.eigh(own)
    width, length = np.maximum(values, 0.)
    return vectors[:, 1], float(length), float(width)


def with_confirmed(targets):
    """The targets of an observation in which a localization of the external camera that is below the presence threshold,
    but confirmed by the second finder (LearnedColumnFinder), counts as well: for an object not localized before."""
    pickup = ((targets or {}).get('targets') or {}).get('pickup') or {}
    record = (pickup.get('column') or {}).get('confirmed')
    return targets if record is None else dict(targets, targets=dict(targets['targets'], pickup=dict(pickup, column=record)))


def fish_on_table(camera, record, *, min_length_m=None, max_length_m=None, height_m=None, middle=False):
    """align_roll & _column_fish_point: the object on the table from a localization record of the external image
    (fcpg/v21_object_finder.LearnedColumnFinder: centre cog_px, axis_px, length_px and width_px in letterbox224
    pixels): the axes of its mask, the centre +- half its length and half its width, projected at height_m (grasp
    height of the demonstrations above the table) by the external camera -> dict(centre [2], point [3], direction [2]
    (unit), length_m, source='column'), base frame; None if it is not visible, has a missing or non-positive extent,
    is off the table, shorter than min_length_m or longer than max_length_m. middle: height_m is the height of the
    object's centre (knows_middle), and the region covered due to its height is excluded (_own_place)."""
    if not record or not record.get('visible'):
        return None
    try:
        centre = np.asarray(record['cog_px'], np.float64).reshape(2)
        axis = np.asarray(record['axis_px'], np.float64).reshape(2)
        length, width = float(record['length_px']), float(record['width_px'])
    except (KeyError, TypeError, ValueError):
        return None
    if (not np.isfinite(centre).all() or not np.isfinite(axis).all() or not np.linalg.norm(axis) > 1e-9
            or not (np.isfinite(length) and length > 0. and np.isfinite(width) and width >= 0.)):
        return None
    h_m = object_grasp_height_m(None)[0] if height_m is None else float(height_m)
    unit_axis = axis / np.linalg.norm(axis)
    half = .5 * length * unit_axis
    ends = [camera.point_on_plane(centre - half, h_m),
            camera.point_on_plane(centre + half, h_m)]
    if any(end is None or not np.isfinite(end).all() for end in ends):
        return None
    along = (ends[1] - ends[0])[:2]
    span = float(np.linalg.norm(along))
    perp = np.array((-unit_axis[1], unit_axis[0]), np.float64)
    half_w = .5 * max(width, 0.) * perp
    sides = ([camera.point_on_plane(centre - half_w, h_m),
              camera.point_on_plane(centre + half_w, h_m)] if width > 0. else [])
    width_m = (float(np.linalg.norm((sides[1] - sides[0])[:2]))
               if len(sides) == 2 and all(s is not None and np.isfinite(s).all() for s in sides) else None)
    if width_m is not None:
        low, high = (camera.point_on_plane(centre, h) if middle else None for h in (0., 2. * h_m))
        behind = np.zeros(2) if low is None or high is None else (low - high)[:2]
        axis_m, span, width_m = _own_place(along, (sides[1] - sides[0])[:2], behind)
        along = axis_m * span
    if (not span > 0. or (min_length_m is not None and span < float(min_length_m))
            or (max_length_m is not None and span > float(max_length_m))):
        return None
    out = dict(centre=.5 * (ends[0] + ends[1])[:2], point=.5 * (ends[0] + ends[1]), direction=along / span,
               length_m=span, source='column')
    if width_m is not None and width_m > 0.:
        out['width_m'] = width_m
    return out


def wrist_fish_on_table(camera, q, record, *, plane_z=None, wrist_camera=None, response=None,
                        min_length_m=None, max_length_m=None, max_distance_m=None, col_point=None, middle=False):
    """The object's axis on the table from the localization record of the wrist image
    (LearnedObjectRelativeEncoder.last_record: cog_px, theta_image, length_px, width_px, presence, cells), projected
    onto plane_z (the demonstrated grasp height) by the calibration of the wrist camera (wrist_camera) or, without
    one, by the fitted GeometricResponse. Valid if presence >= record.get('presence_threshold', FOUND), cells >=
    MIN_CELLS, the gripper is within max_distance_m of the object on the table (NEAR_FISH_MM; both col_point, if
    known, and the projected point) and the length on the table lies in (min_length_m, max_length_m] (min_length_m =
    grasp_jaw_gap_mm, since a mask shorter than the object's own width does not define its long axis). middle:
    plane_z is the height of the object's centre, as in fish_on_table (with a wrist_camera)."""
    from .v21_object_finder import FOUND, MIN_CELLS
    if not isinstance(record, dict) or not record.get('available', True):
        return None
    presence = record.get('presence')
    pres_thresh = float(record.get('presence_threshold', FOUND))
    if presence is not None and (not np.isfinite(float(presence)) or float(presence) < pres_thresh):
        return None
    cells = record.get('cells')
    if cells is not None and int(cells) < MIN_CELLS:
        return None
    try:
        q = np.asarray(q, np.float64).reshape(6)
        centre = np.asarray(record['cog_px'], np.float64).reshape(2)
        theta = float(record['theta_image'])
        length = float(record['length_px'])
        width = float(record.get('width_px', 0.))
    except (KeyError, TypeError, ValueError):
        return None
    if (not np.isfinite(q).all() or not np.isfinite(centre).all() or not np.isfinite(theta)
            or not (np.isfinite(length) and length > 0. and np.isfinite(width) and width >= 0.)):
        return None
    if plane_z is None:
        if camera is None or not hasattr(camera, 'table_z'):
            return None
        plane_z = float(camera.table_z) + object_grasp_height_m(None)[0]
    if wrist_camera is not None:
        def _cast_px(px):
            return wrist_camera.cast(q, px, plane_z)
    elif isinstance(response, GeometricResponse):
        def _cast_px(px):
            return response.cast_pixel(q, px, plane_z=plane_z)
    else:
        return None
    jaw_xy = None
    if max_distance_m is not None:
        if camera is None:
            return None
        try:
            jaw = np.asarray(camera.jaw(q[None]), np.float64).reshape(-1)[:2]
        except Exception:
            return None
        if not np.isfinite(jaw).all():
            return None
        jaw_xy = jaw
        if col_point is not None:
            cp = np.asarray(col_point, np.float64).reshape(-1)[:2]
            if np.isfinite(cp).all() and float(np.linalg.norm(cp - jaw_xy)) > float(max_distance_m):
                return None
    unit_axis = np.array((math.cos(theta), math.sin(theta)), np.float64)
    half = .5 * length * unit_axis
    ends = [_cast_px(centre - half), _cast_px(centre + half)]
    if any(end is None or not np.isfinite(end).all() for end in ends):
        return None
    along = (ends[1] - ends[0])[:2]
    span = float(np.linalg.norm(along))
    point = .5 * (ends[0] + ends[1])
    if not (np.isfinite(span) and span > 1e-6 and np.isfinite(point).all()):
        return None
    if max_distance_m is not None and float(np.linalg.norm(point[:2] - jaw_xy)) > float(max_distance_m):
        return None
    perp = np.array((-unit_axis[1], unit_axis[0]), np.float64)
    half_w = .5 * width * perp
    sides = ([_cast_px(centre - half_w), _cast_px(centre + half_w)] if width > 0. else [])
    width_m = (float(np.linalg.norm((sides[1] - sides[0])[:2]))
               if len(sides) == 2 and all(s is not None and np.isfinite(s).all() for s in sides) else None)
    if width_m is not None:
        low = high = None
        if middle and wrist_camera is not None:
            table = float(camera.table_z)
            low, high = (wrist_camera.cast(q, centre, z) for z in (table, 2. * plane_z - table))
        behind = np.zeros(2) if low is None or high is None else (low - high)[:2]
        axis_m, span, width_m = _own_place(along, (sides[1] - sides[0])[:2], behind)
        along = axis_m * span
        if not span > 1e-6:
            return None
    if max_length_m is not None and span > float(max_length_m):
        return None
    if min_length_m is not None:
        if span <= float(min_length_m):
            return None
    elif width_m is not None and span <= width_m:
        return None
    out = dict(centre=point[:2], point=point, direction=along / span, length_m=span, source='wrist')
    if width_m is not None and width_m > 0.:
        out['width_m'] = width_m
    return out


def arc_from_across(fish, jaw_lines):
    """align_roll: [n] distance of the object's ends (fish_on_table) from lying across each closing line [n, 2] (unit,
    on the table), along the arc on which they turn, m: half its length times the angle from across (0 for an object
    lying across the gap; for a small angle, its extent along the closing line on either side of its centre)."""
    cosine = np.abs(np.asarray(jaw_lines, np.float64) @ np.asarray(fish['direction'], np.float64))
    return .5 * fish['length_m'] * np.arcsin(np.clip(cosine, 0., 1.))


def across_deg(fish, jaw_lines):
    """[n] the angle (degrees, 0..90) between the object's axis and each closing line on the table; 90: the gripper
    closes across the object."""
    cosine = np.abs(np.asarray(jaw_lines, np.float64) @ np.asarray(fish['direction'], np.float64))
    return np.degrees(np.arccos(np.clip(cosine, 0., 1.)))


def _rotation(rotvec):
    rotvec = np.asarray(rotvec, np.float64)
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        return np.eye(3)
    k = rotvec / angle
    cross = np.array([[0., -k[2], k[1]], [k[2], 0., -k[0]], [-k[1], k[0], 0.]])
    return np.eye(3) + np.sin(angle) * cross + (1. - np.cos(angle)) * cross @ cross


def _cast(theta, pose, pixel):
    """Intersection of the ray of each wrist pixel [n, 2] (image coordinates), with the gripper at pose [n, 4, 4] (base
    frame), with the table plane: the point [n, 3] and its depth along the optical axis [n] (m; not positive if the
    ray misses the table in front of the camera). theta: GEOMETRIC_NAMES."""
    f, cx, cy = theta[:3]
    mount, offset, table = _rotation(theta[3:6]), theta[6:9], theta[9]
    ray = np.stack(((pixel[:, 0] - cx) / f, (pixel[:, 1] - cy) / f, np.ones(len(pixel))), axis=1)
    rotation0 = pose[:, :3, :3] @ mount
    origin0 = pose[:, :3, 3] + np.einsum('nij,j->ni', pose[:, :3, :3], offset)
    direction = np.einsum('nij,nj->ni', rotation0, ray)
    reach = (table - origin0[:, 2]) / np.where(np.abs(direction[:, 2]) < 1e-9, 1e-9, direction[:, 2])
    return origin0 + reach[:, None] * direction, reach


def geometric_shift(theta, pose_before, pose_after, offset_px):
    """Image displacement [n, 2] px of the object whose offset from the gripper centre is offset_px [n, 2] at gripper
    pose pose_before [n, 4, 4] (base frame) when the gripper moves to pose_after: the pixel of the object is
    projected through a pinhole camera fixed to the gripper frame onto the table plane and back into the image. NaN
    if the ray misses the table in front of the camera or the object is behind it afterwards. theta: GEOMETRIC_NAMES."""
    theta = np.asarray(theta, np.float64)
    f, cx, cy = theta[:3]
    mount, offset, jaw = _rotation(theta[3:6]), theta[6:9], theta[10:12]
    pixel = np.asarray(offset_px, np.float64) + jaw
    point, reach = _cast(theta, pose_before, pixel)
    rotation1 = pose_after[:, :3, :3] @ mount
    origin1 = pose_after[:, :3, 3] + np.einsum('nij,j->ni', pose_after[:, :3, :3], offset)
    camera = np.einsum('nji,nj->ni', rotation1, point - origin1)
    valid = (reach > 0) & (camera[:, 2] > 1e-3)
    depth = np.where(valid, camera[:, 2], 1.)
    after = np.stack((f * camera[:, 0] / depth + cx, f * camera[:, 1] / depth + cy), axis=1)
    return np.where(valid[:, None], after - pixel, np.nan)


@dataclass(frozen=True)
class GeometricResponse:
    """Joint-to-image response from geometry. local() provides the interface of the measured response for one planning
    step: central differences of geometric_shift about the planning configuration and the offset of the object; None
    if the geometry cannot localize the object or the local table is not sensitive to both image directions.
    kinematics: any object with forward_gripper_poses(states [n, 6]) -> [n, 4, 4]. jaw: optional q [6] -> pixel [2]
    of the gripper centre from the wrist calibration of the robot; the fitted gripper centre is then zero, and the
    pixel of the object is its offset plus this calibrated centre."""
    theta: np.ndarray
    kinematics: object
    pairs: int = 0
    source: str = ''
    jaw: object = None

    def __post_init__(self):
        theta = np.asarray(self.theta, np.float64)
        if theta.shape != (len(GEOMETRIC_NAMES),) or not np.isfinite(theta).all() or theta[0] <= 0:
            raise ValueError('geometric response needs 12 finite numbers with a positive focal length')
        object.__setattr__(self, 'theta', theta)

    def local(self, q, offset_px):
        q = np.asarray(q, np.float64)
        states = np.repeat(q[None], 1 + 2 * ARM, 0)
        for joint in range(ARM):
            states[1 + 2 * joint, joint] += FD_STEP
            states[2 + 2 * joint, joint] -= FD_STEP
        poses = self.kinematics.forward_gripper_poses(states)
        pixel = np.asarray(offset_px, np.float64) + (0. if self.jaw is None else np.asarray(self.jaw(q), np.float64))
        shift = geometric_shift(self.theta, np.repeat(poses[:1], 2 * ARM, 0), poses[1:], np.repeat(pixel[None], 2 * ARM, 0))
        if not np.isfinite(shift).all():
            return None
        try:
            return WristResponse(((shift[0::2] - shift[1::2]) / (2 * FD_STEP)).T, self.pairs, self.source)
        except ValueError:
            return None

    def table_point(self, q, offset_px, plane_z=None):
        """Project the offset offset_px in the wrist image, relative to the gripper centre, at configuration q onto
        plane_z (default theta[9]) -> (point_m [3], mm_per_px), or (None, None) if the ray misses the plane in front
        of the camera."""
        q = np.asarray(q, np.float64)
        pixel = (np.asarray(offset_px, np.float64) + self.theta[10:12]
                 + (0. if self.jaw is None else np.asarray(self.jaw(q), np.float64)))
        theta = self.theta if plane_z is None else np.r_[self.theta[:9], float(plane_z), self.theta[10:12]]
        point, depth = _cast(theta, self.kinematics.forward_gripper_poses(q[None]), pixel.reshape(1, 2))
        if not (np.isfinite(point[0]).all() and np.isfinite(depth[0]) and depth[0] > 1e-3):
            return None, None
        return point[0], float(depth[0] * 1000. / self.theta[0])

    def cast_pixel(self, q, pixel, plane_z=None):
        """Project a letterbox224 wrist pixel at joints q onto plane_z (default theta[9]) -> point_m [3] or None."""
        q = np.asarray(q, np.float64)
        px = np.asarray(pixel, np.float64).reshape(1, 2)
        if not np.isfinite(px).all():
            return None
        theta = self.theta if plane_z is None else np.r_[self.theta[:9], float(plane_z), self.theta[10:12]]
        point, depth = _cast(theta, self.kinematics.forward_gripper_poses(q[None]), px)
        if not (np.isfinite(point[0]).all() and np.isfinite(depth[0]) and depth[0] > 1e-3):
            return None
        return point[0]


def calibrated_jaw_midpoint(wrist_reference, kinematics):
    """q [6] -> pixel [2] of the gripper centre in the letterbox224 wrist image, from the wrist calibration of the robot
    (the same projection as in the encoder of the object localization (jaw_pair) for the object token of the policy)."""
    from .so101_camera_calibration import ProjectionFit, predict_projection
    fits = json.loads(Path(wrist_reference).read_text())['fits']
    row = fits['wrist'] if isinstance(fits, dict) else next(r for r in fits if r.get('view') == 'wrist')
    fit = ProjectionFit('wrist', tuple(row['feature_names']), np.asarray(row['coefficients'], np.float64), float(row['ridge']))

    def jaw(q):
        q = np.asarray(q, np.float64).reshape(-1, 6)
        world, local = kinematics.forward_anchor_frames(q)
        pixels = predict_projection(fit, world, local, q[:, 5])
        midpoint = pixels[:, 1:3].mean(1)
        return midpoint[0] if len(midpoint) == 1 else midpoint
    return jaw


@dataclass(frozen=True)
class ColumnCamera:
    """The external camera, located in the robot base frame from the robot's own motion
    (analysis/v21/column_self_calibration.py): a pinhole camera (params: rotation vector, translation, log focal
    length at working_size; principal point at the image centre) fitted so that the mesh of the robot, placed by
    forward kinematics, covers the moving regions of the external images. kinematics: any object with
    forward_anchors(states [n, 6]) -> [n, 3, 3] (gripper centre first); to_model_units: [n, 6] measured positions ->
    the positions expected by forward_anchors (the joint conversion with which the camera was fitted). to_hinges
    (closing line for align_roll, with kinematics that have forward_anchors_qpos): [n, 6] measured positions ->
    MuJoCo hinge positions by the same conversion, not clipped to the joint ranges of the model. unclipped_jaw: the
    gripper centre by to_hinges as well. The wrist of the robot rotates further than the ranges of the official
    model; with clipping, the computed gripper position had an error of up to 28 mm."""
    params: np.ndarray
    working_size: tuple
    raw_size: tuple
    table_z: float
    kinematics: object
    to_model_units: object = None
    source: str = ''
    conversion: str = ''
    to_hinges: object = None
    gripper_cal_span_ticks: float = None
    unclipped_jaw: bool = False

    def __post_init__(self):
        if self.params is None:                                 # arm and table only: no image functions
            return
        params = np.asarray(self.params, np.float64)
        if params.shape != (7,) or not np.isfinite(params).all() or not np.isfinite(self.table_z):
            raise ValueError('column camera needs 7 finite numbers and a finite table height')
        object.__setattr__(self, 'params', params)
        rotation = _rotation(params[:3])
        object.__setattr__(self, 'rotation', rotation)
        object.__setattr__(self, 'center', -rotation.T @ params[3:6])

    def fish_point(self, pixel_lb224, height_m=None):
        """Letterbox224 pixel of the object in the external image -> its centre on the table at height_m, base frame
        [3]; None if there is no intersection."""
        h_m = object_grasp_height_m(None)[0] if height_m is None else float(height_m)
        return self.point_on_plane(pixel_lb224, h_m)

    def point_on_plane(self, pixel_lb224, height_m):
        """Letterbox224 pixel of the external image -> intersection of its ray with the plane height_m above the table,
        base frame [3]; None if there is none."""
        pixel = np.asarray(pixel_lb224, np.float64).reshape(-1)
        if pixel.shape != (2,) or not np.isfinite(pixel).all():
            return None
        (raw_w, raw_h), (w, h) = self.raw_size, self.working_size
        scale = IMAGE / raw_w
        raw = np.array((pixel[0] / scale, (pixel[1] - (IMAGE - raw_h * scale) / 2.) / scale))
        work = raw * w / raw_w
        focal = float(np.exp(self.params[6]))
        direction = self.rotation.T @ np.array(((work[0] - w / 2.) / focal, (work[1] - h / 2.) / focal, 1.))
        if abs(direction[2]) < 1e-9:
            return None
        reach = (self.table_z + height_m - self.center[2]) / direction[2]
        return self.center + reach * direction if reach > 0 else None

    def project(self, points):
        """Base-frame points [n, 3] -> letterbox224 pixels [n, 2] of the external image, NaN behind the camera (inverse
        of point_on_plane)."""
        points = np.asarray(points, np.float64).reshape(-1, 3)
        camera = points @ self.rotation.T + self.params[3:6]
        (raw_w, raw_h), (w, h) = self.raw_size, self.working_size
        focal = float(np.exp(self.params[6]))
        depth = np.where(camera[:, 2] > 1e-6, camera[:, 2], np.nan)
        raw = np.stack((focal * camera[:, 0] / depth + w / 2., focal * camera[:, 1] / depth + h / 2.), 1) * raw_w / w
        scale = IMAGE / raw_w
        return np.stack((raw[:, 0] * scale, raw[:, 1] * scale + (IMAGE - raw_h * scale) / 2.), 1)

    def jaw(self, states):
        """[n, 6] measured positions -> gripper centres (fingertip midpoints) [n, 3], base frame."""
        states = np.asarray(states, np.float64).reshape(-1, 6)
        if self.unclipped_jaw and self.to_hinges is not None:
            return np.asarray(self.kinematics.forward_anchors_qpos(self.to_hinges(states)), np.float64)[:, 0]
        if self.to_model_units is not None:
            states = self.to_model_units(states)
        return np.asarray(self.kinematics.forward_anchors(states), np.float64)[:, 0]

    def jaw_line(self, states):
        """align_roll: [n, 6] measured positions -> the closing line of the gripper on the table [n, 2] (unit, base
        frame; NaN if it is vertical): the fixed fingertip minus the moving one, evaluated for an open gripper
        (RELEASE_OPEN)."""
        states = np.array(states, np.float64).reshape(-1, 6)
        states[:, 5] = RELEASE_OPEN
        if self.to_hinges is not None:          # the robot's roll beyond the model's range still turns the line
            anchors = np.asarray(self.kinematics.forward_anchors_qpos(self.to_hinges(states)), np.float64)
        else:
            if self.to_model_units is not None:
                states = self.to_model_units(states)
            anchors = np.asarray(self.kinematics.forward_anchors(states), np.float64)
        line = anchors[:, 1, :2] - anchors[:, 2, :2]
        size = np.linalg.norm(line, axis=1, keepdims=True)
        return np.where(size > 1e-3, line / np.maximum(size, 1e-12), np.nan)

    def jaw_gap_mm(self, q):
        """Distance between the fingertips (mm) at state q [6], from the forward kinematics of the SO-101."""
        states = np.asarray(q, np.float64).reshape(-1, 6)
        if self.to_hinges is not None:
            anchors = np.asarray(self.kinematics.forward_anchors_qpos(self.to_hinges(states)), np.float64)
        else:
            if self.to_model_units is not None:
                states = self.to_model_units(states)
            anchors = np.asarray(self.kinematics.forward_anchors(states), np.float64)
        gap = np.linalg.norm(anchors[:, 1] - anchors[:, 2], axis=1) * 1000.
        return float(gap[0]) if len(gap) == 1 else gap

    def jaw_length_mm(self):
        """Moving jaw finger length (mm) from pivot to distal tip in the loaded kinematics model."""
        tip = getattr(self.kinematics, 'moving_tip_local', None)
        return float(np.linalg.norm(tip) * 1000.) if tip is not None else 85.

    def jaw_pad_width_mm(self):
        """Distal jaw pad width across the closing plane (mm), from the loaded SO-101 moving_jaw mesh."""
        cached = getattr(self.kinematics, '_jaw_pad_width_mm', None)
        if cached is not None:
            return float(cached)
        kin = self.kinematics
        model = getattr(kin, 'model', None)
        if model is not None and hasattr(kin, '_mujoco') and hasattr(kin, 'gripperframe_site_id'):
            mj = kin._mujoco
            mid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_MESH, 'moving_jaw_so101_v1')
            if mid >= 0:
                with kin._forward_lock:
                    d = mj.MjData(model)
                    mj.mj_forward(model, d)
                    r_site = np.asarray(d.site_xmat[kin.gripperframe_site_id], np.float64).reshape(3, 3)
                    p_site = np.asarray(d.site_xpos[kin.gripperframe_site_id], np.float64)
                    gids = np.flatnonzero((model.geom_dataid == mid) & (model.geom_bodyid == kin.moving_jaw_body_id))
                    if len(gids):
                        gid = int(gids[0])
                        vs = int(model.mesh_vertadr[mid])
                        ve = vs + int(model.mesh_vertnum[mid])
                        vw = (np.asarray(model.mesh_vert[vs:ve], np.float64)
                              @ np.asarray(d.geom_xmat[gid], np.float64).reshape(3, 3).T
                              + np.asarray(d.geom_xpos[gid], np.float64))
                        v_site = (vw - p_site) @ r_site
                        distal = v_site[v_site[:, 0] > v_site[:, 0].max() - 0.04]
                        if len(distal):
                            w_mm = float((distal[:, 1].max() - distal[:, 1].min()) * 1000.)
                            try:
                                kin._jaw_pad_width_mm = w_mm
                            except Exception:
                                pass
                            return w_mm
        return 16.2

    def gripper_pitch(self, states):
        """plane_law: [n, 6] measured positions -> signed elevation of gripperframe +X in the vertical arm
        plane [n] (rad), by the same forward kinematics and joint conversion as jaw / jaw_line."""
        states = np.asarray(states, np.float64).reshape(-1, 6)
        if hasattr(self.kinematics, 'gripper_pitch'):
            return np.asarray(self.kinematics.gripper_pitch(states), np.float64).reshape(-1)
        if self.to_hinges is not None:
            hinges = self.to_hinges(states)
        else:
            from .so101_kinematics import normalized_positions_to_mujoco_qpos
            model_states = self.to_model_units(states) if self.to_model_units is not None else states
            hinges = normalized_positions_to_mujoco_qpos(model_states, self.kinematics.all_joint_ranges)
        kin = self.kinematics
        out = np.empty(len(states), np.float64)
        with kin._forward_lock:
            for i, qpos in enumerate(hinges):
                kin._set_kinematic_state(qpos)
                r_base = np.asarray(kin.data.site_xmat[kin.baseframe_site_id], np.float64).reshape(3, 3)
                r_tool = np.asarray(kin.data.site_xmat[kin.gripperframe_site_id], np.float64).reshape(3, 3)
                x_tool = (r_base.T @ r_tool)[:, 0]
                ax1 = r_base.T @ np.asarray(kin.data.xaxis[kin.all_joint_ids[1]], np.float64)
                ax1_xy = np.array((ax1[0], ax1[1], 0.), np.float64)
                norm = float(np.linalg.norm(ax1_xy))
                if norm <= 1e-9:
                    out[i] = np.nan
                    continue
                rad = np.cross(ax1_xy / norm, np.array((0., 0., 1.), np.float64))
                out[i] = float(np.arctan2(x_tool[2], float(x_tool[0] * rad[0] + x_tool[1] * rad[1])))
        return out

    def _can_fast_fk(self):
        """jaw_pitch_and_jac_mm's exact pass reads the unclipped joints: it stands for jaw() only when jaw() does too."""
        kin = self.kinematics
        return (kin is not None and not hasattr(kin, 'gripper_pitch')
                and hasattr(kin, '_forward_lock') and hasattr(kin, '_mujoco')
                and hasattr(kin, 'all_joint_ids') and hasattr(kin, 'fixed_tip_local')
                and hasattr(kin, 'moving_tip_local') and hasattr(kin, 'baseframe_site_id')
                and hasattr(kin, 'gripperframe_site_id')
                and (self.to_model_units is None or (self.unclipped_jaw and self.to_hinges is not None)))

    def jaw_pitch_and_jac_mm(self, states, jaw_len_mm, need_jac=True):
        """Exact FK [jaw_x, jaw_y, jaw_z] (mm), gripper_pitch (rad), and optional [N, 4, 4] Jacobian wrt SEARCH_JOINTS
        in mm/unit. Uses a single MuJoCo mj_kinematics pass + analytic revolute Jacobian when available, and falls back
        to (self.jaw, self.gripper_pitch) + batched central differences for mock or custom kinematics."""
        if not self._can_fast_fk():
            return _camera_jaw_pitch_and_jac_fd_mm(self, states, jaw_len_mm, need_jac=need_jac)
        states = np.asarray(states, np.float64).reshape(-1, 6)
        n = len(states)

        kin = self.kinematics
        if self.to_hinges is not None:
            hinges = self.to_hinges(states)
            dh_du = getattr(self, '_cached_dh_du', None)
            if dh_du is None:
                z0 = np.zeros((2, 6), np.float64)
                z0[0, :4] = -1.0
                z0[1, :4] = 1.0
                dh_du = tuple(float(v) for v in (0.5 * (self.to_hinges(z0)[1, :4] - self.to_hinges(z0)[0, :4])))
                object.__setattr__(self, '_cached_dh_du', dh_du)
        else:
            from .so101_kinematics import normalized_positions_to_mujoco_qpos
            hinges = normalized_positions_to_mujoco_qpos(states, kin.all_joint_ranges)
            dh_du = tuple(float(v) for v in ((kin.all_joint_ranges[:4, 1] - kin.all_joint_ranges[:4, 0]) / 200.0))

        jaw_mm = np.empty((n, 3), np.float64)
        pitch = np.empty(n, np.float64)
        jac = np.empty((n, 4, 4), np.float64) if need_jac else None
        j0, j1, j2, j3 = (int(kin.all_joint_ids[k]) for k in range(4))
        jids = (j0, j1, j2, j3)
        g_bid, m_bid = int(kin.gripper_body_id), int(kin.moving_jaw_body_id)
        fl0, fl1, fl2 = float(kin.fixed_tip_local[0]), float(kin.fixed_tip_local[1]), float(kin.fixed_tip_local[2])
        ml0, ml1, ml2 = float(kin.moving_tip_local[0]), float(kin.moving_tip_local[1]), float(kin.moving_tip_local[2])
        b_sid, t_sid = int(kin.baseframe_site_id), int(kin.gripperframe_site_id)
        qpos_addr = kin.all_qpos_addresses
        mj_kin = kin._mujoco.mj_kinematics
        model, d = kin.model, kin.data
        d_qpos, d_xpos, d_xmat, d_sxm, d_xax, d_xan = d.qpos, d.xpos, d.xmat, d.site_xmat, d.xaxis, d.xanchor

        with kin._forward_lock:
            for i in range(n):
                d_qpos[qpos_addr] = hinges[i]
                mj_kin(model, d)
                gp, gm = d_xpos[g_bid], d_xmat[g_bid]
                mp, mm = d_xpos[m_bid], d_xmat[m_bid]
                jx = 0.5 * ((gp[0] + gm[0] * fl0 + gm[1] * fl1 + gm[2] * fl2)
                            + (mp[0] + mm[0] * ml0 + mm[1] * ml1 + mm[2] * ml2))
                jy = 0.5 * ((gp[1] + gm[3] * fl0 + gm[4] * fl1 + gm[5] * fl2)
                            + (mp[1] + mm[3] * ml0 + mm[4] * ml1 + mm[5] * ml2))
                jz = 0.5 * ((gp[2] + gm[6] * fl0 + gm[7] * fl1 + gm[8] * fl2)
                            + (mp[2] + mm[6] * ml0 + mm[7] * ml1 + mm[8] * ml2))
                jaw_mm[i, 0], jaw_mm[i, 1], jaw_mm[i, 2] = jx * 1000., jy * 1000., jz * 1000.

                bm, tm = d_sxm[b_sid], d_sxm[t_sid]
                xw0, xw1, xw2 = tm[0], tm[3], tm[6]
                b00, b10, b20 = bm[0], bm[3], bm[6]
                b01, b11, b21 = bm[1], bm[4], bm[7]
                b02, b12, b22 = bm[2], bm[5], bm[8]
                xt0 = b00 * xw0 + b10 * xw1 + b20 * xw2
                xt1 = b01 * xw0 + b11 * xw1 + b21 * xw2
                xt2 = b02 * xw0 + b12 * xw1 + b22 * xw2

                ax1w = d_xax[j1]
                aw0, aw1, aw2 = ax1w[0], ax1w[1], ax1w[2]
                ax0 = b00 * aw0 + b10 * aw1 + b20 * aw2
                ax1 = b01 * aw0 + b11 * aw1 + b21 * aw2
                norm = math.hypot(ax0, ax1)
                if norm <= 1e-9:
                    pitch[i] = math.nan
                    if need_jac:
                        jac[i] = math.nan
                    continue
                inv_n = 1.0 / norm
                u1x, u1y = ax0 * inv_n, ax1 * inv_n
                rad0, rad1 = u1y, -u1x
                s_val = xt2
                c_val = xt0 * rad0 + xt1 * rad1
                pitch[i] = math.atan2(s_val, c_val)

                if need_jac:
                    denom = c_val * c_val + s_val * s_val
                    inv_den = (1.0 / denom) if denom > 1e-18 else 0.0
                    st_i = states[i]
                    for j in range(4):
                        sv = st_i[j]
                        if sv < -100.0 or sv > 100.0:
                            jac[i, 0, j] = jac[i, 1, j] = jac[i, 2, j] = jac[i, 3, j] = 0.0
                            continue
                        sl = dh_du[j]
                        jid = jids[j]
                        w, a = d_xax[jid], d_xan[jid]
                        w0, w1, w2 = w[0], w[1], w[2]
                        rx, ry, rz = jx - a[0], jy - a[1], jz - a[2]
                        k_mm = 1000.0 * sl
                        jac[i, 0, j] = (w1 * rz - w2 * ry) * k_mm
                        jac[i, 1, j] = (w2 * rx - w0 * rz) * k_mm
                        jac[i, 2, j] = (w0 * ry - w1 * rx) * k_mm
                        dxw0 = w1 * xw2 - w2 * xw1
                        dxw1 = w2 * xw0 - w0 * xw2
                        dxw2 = w0 * xw1 - w1 * xw0
                        dxt0 = b00 * dxw0 + b10 * dxw1 + b20 * dxw2
                        dxt1 = b01 * dxw0 + b11 * dxw1 + b21 * dxw2
                        dxt2 = b02 * dxw0 + b12 * dxw1 + b22 * dxw2
                        ds = dxt2
                        dc = dxt0 * rad0 + dxt1 * rad1
                        if j == 0:
                            daw0 = w1 * aw2 - w2 * aw1
                            daw1 = w2 * aw0 - w0 * aw2
                            daw2 = w0 * aw1 - w1 * aw0
                            da0 = b00 * daw0 + b10 * daw1 + b20 * daw2
                            da1 = b01 * daw0 + b11 * daw1 + b21 * daw2
                            dot_u = u1x * da0 + u1y * da1
                            du1x = (da0 - u1x * dot_u) * inv_n
                            du1y = (da1 - u1y * dot_u) * inv_n
                            dc += xt0 * du1y - xt1 * du1x
                        jac[i, 3, j] = ((c_val * ds - s_val * dc) * inv_den) * (jaw_len_mm * sl)
        return jaw_mm, pitch, jac


def _camera_can_fast_fk(camera):
    return isinstance(camera, ColumnCamera) and camera._can_fast_fk()


def _camera_jaw_pitch_and_jac_fd_mm(camera, states, jaw_len_mm, need_jac=True):
    states = np.asarray(states, np.float64).reshape(-1, 6)
    n = len(states)
    jaw_mm = np.asarray(camera.jaw(states), np.float64).reshape(n, 3) * 1000.
    pitch = np.asarray(camera.gripper_pitch(states), np.float64).reshape(n)
    if not need_jac:
        return jaw_mm, pitch, None
    eps = 1e-4
    pert = np.repeat(states, 8, axis=0)
    for j in range(4):
        pert[2 * j::8, j] += eps
        pert[2 * j + 1::8, j] -= eps
    jw_p = np.asarray(camera.jaw(pert), np.float64).reshape(n, 8, 3) * 1000.
    pt_p = np.asarray(camera.gripper_pitch(pert), np.float64).reshape(n, 8)
    jac = np.empty((n, 4, 4), np.float64)
    inv2e = 0.5 / eps
    for j in range(4):
        jac[:, :3, j] = (jw_p[:, 2 * j] - jw_p[:, 2 * j + 1]) * inv2e
        dp = pt_p[:, 2 * j] - pt_p[:, 2 * j + 1]
        jac[:, 3, j] = jaw_len_mm * np.arctan2(np.sin(dp), np.cos(dp)) * inv2e
    return jaw_mm, pitch, jac


def _camera_jaw_pitch_and_jac_mm(camera, states, jaw_len_mm, need_jac=True):
    if _camera_can_fast_fk(camera):
        return camera.jaw_pitch_and_jac_mm(states, jaw_len_mm, need_jac=need_jac)
    return _camera_jaw_pitch_and_jac_fd_mm(camera, states, jaw_len_mm, need_jac=need_jac)


def load_column_camera(path, *, unclipped_jaw=False):
    """The arm, the table height and, if contained in the file (params), the pose of the external camera.
    joint_zero_offsets_deg (optional, five numbers): the angles of the arm joints at the zero of their encoders. The
    zeros are set by hand when an arm is assembled and calibrated, and an error of a few degrees displaces the computed
    position of the gripper by centimetres."""
    data = json.loads(Path(path).read_text())
    if data.get('schema') not in (COLUMN_SCHEMA, ARM_SCHEMA):
        raise ValueError(f'{path} is not a {COLUMN_SCHEMA} or {ARM_SCHEMA} file')
    from .model_files import named_in
    from .so101_kinematics import (SO101MuJoCoKinematics, normalized_positions_to_mujoco_qpos,
                                   radians_to_normalized_arm_positions)
    kinematics = SO101MuJoCoKinematics(named_in(path, data['model']))
    to_model_units = None
    zeros = np.deg2rad(np.asarray(data.get('joint_zero_offsets_deg', [0.] * ARM), np.float64))
    if zeros.shape != (ARM,) or not np.isfinite(zeros).all():
        raise ValueError(f'{path}: joint_zero_offsets_deg needs {ARM} finite numbers')
    if zeros.any() and data['conversion'] != 'robot_calibration':
        raise ValueError(f'{path}: joint zero offsets need the conversion robot_calibration')

    def to_hinges(states):
        """[n, 6] measured positions -> MuJoCo hinge positions [n, 6], the arm's not clipped to the model's ranges
        (align_roll: the robot's wrist roll turns up to 12 degrees further than the model's; 11/03 trial 1 went there)"""
        states = np.asarray(states, np.float64).reshape(-1, 6)
        hinges = normalized_positions_to_mujoco_qpos(states, kinematics.all_joint_ranges)
        if to_model_units is not None:
            raw = low + (np.clip(states[:, :ARM], -100, 100) + 100.) / 200. * (high - low)
            hinges[:, :ARM] = np.deg2rad((raw - 2047.) * 360. / 4096.) + zeros
        return hinges
    gripper_span = None
    if data['conversion'] == 'robot_calibration':
        calibration = json.loads(named_in(path, data['robot_calibration']).read_text())
        low = np.array([calibration[n]['range_min'] for n in ARM_JOINT_NAMES], np.float64)
        high = np.array([calibration[n]['range_max'] for n in ARM_JOINT_NAMES], np.float64)
        if 'gripper' in calibration and 'range_max' in calibration['gripper'] and 'range_min' in calibration['gripper']:
            gspan = float(calibration['gripper']['range_max']) - float(calibration['gripper']['range_min'])
            if np.isfinite(gspan) and gspan > 0.:
                gripper_span = gspan
        ranges = np.asarray(kinematics.all_joint_ranges, np.float64)[:ARM]

        def to_model_units(states):
            states = np.array(states, np.float64)
            raw = low + (np.clip(states[:, :ARM], -100, 100) + 100.) / 200. * (high - low)
            states[:, :ARM] = radians_to_normalized_arm_positions(np.deg2rad((raw - 2047.) * 360. / 4096.) + zeros, ranges)
            return states
    elif data['conversion'] != 'model_ranges':
        raise ValueError(f'{path}: unknown joint conversion {data["conversion"]!r}')
    return ColumnCamera(data.get('params'), tuple(data['working_size']), tuple(data['raw_size']), float(data['table_z_m']),
                        kinematics, to_model_units, str(path), data['conversion'], to_hinges, gripper_span,
                        bool(unclipped_jaw))


@dataclass(frozen=True)
class BoxSolid:
    """The container as a cuboid standing on the table, measured from the external image: centre (x, y), length, width
    and height in metres in the base frame of the external camera file, yaw in radians; overlap is the intersection
    over union of its projection with the cells of the container localization network inside the image, cells the
    number of these cells."""
    centre: tuple
    turn: float
    length: float
    width: float
    height: float
    overlap: float
    cells: int
    source: str = 'free_6dof'

    def describe(self):
        return dict(centre_mm=[round(float(v) * 1000., 1) for v in self.centre],
                    turn_deg=round(float(np.degrees(self.turn)), 1), length_mm=round(self.length * 1000., 1),
                    width_mm=round(self.width * 1000., 1), height_mm=round(self.height * 1000., 1),
                    overlap=round(self.overlap, 3), cells=self.cells, source=self.source)


def footprint_margin_mm(solid, point):
    """Distance (mm) of a point on the table (base frame, m; x, y) inside the footprint of the container to the nearer
    of its two sides, negative outside."""
    dx, dy = np.asarray(point, np.float64).reshape(-1)[:2] - np.asarray(solid.centre, np.float64)
    c, s = np.cos(solid.turn), np.sin(solid.turn)
    return float(min(solid.length / 2. - abs(dx * c + dy * s), solid.width / 2. - abs(dy * c - dx * s)) * 1000.)


def cuboid_corners(params, table_z):
    """Centre x, y, yaw, length, width, height (m, rad) of a cuboid on the table -> its eight corners [8, 3] (the four
    on the table first)."""
    x, y, turn, length, width, height = (float(v) for v in params)
    c, s = np.cos(turn), np.sin(turn)
    local = np.asarray([[sx * length / 2., sy * width / 2.] for sx in (-1., 1.) for sy in (-1., 1.)])
    xy = local @ np.asarray([[c, s], [-s, c]]) + (x, y)
    return np.r_[np.c_[xy, np.full(4, table_z)], np.c_[xy, np.full(4, table_z + height)]]


def _hull(points):
    """Convex hull of a few 2-D points (Andrew's monotone chain), in order around it."""
    points = sorted(map(tuple, np.asarray(points, np.float64)))

    def chain(sequence):
        out = []
        for p in sequence:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out
    return chain(points)[:-1] + chain(reversed(points))[:-1]


def corner_pixels(camera, rows):
    """The pixels [n, 8, 2] of the corners of n cuboids (parameters of cuboid_corners), computed in one call."""
    return camera.project(np.concatenate([cuboid_corners(r, camera.table_z) for r in rows])).reshape(-1, 8, 2)


def box_outline(camera, params, grid, margin=0, floor=False, pixels=None):
    """[grid + 2 margin, grid + 2 margin] bool: the cells of the letterbox224 grid of the external image, extended by
    margin cells on every side, inside the projection of the cuboid params (floor: of its floor only); None if a
    corner is behind the camera. pixels: its corner_pixels [8, 2], if known.

    A cell belongs to the projection if its CENTRE ((j + .5) cell, (i + .5) cell) lies inside the projected hull: the
    convention with which the mask of the localization network is made (the projection of the true container reproduces
    the mask of the demonstrations cell by cell). The polygon fill used previously was displaced by half a cell and
    included border cells (about 40 cells too many for a container of 500 cells), which biased dimensions, centre and
    yaw of the fit."""
    pixels = (corner_pixels(camera, [params])[0] if pixels is None else pixels)[:4 if floor else 8]
    if not np.isfinite(pixels).all():
        return None
    side = grid + 2 * margin
    out = np.zeros((side, side), bool)
    poly = np.asarray(_hull(pixels), np.float64)
    if len(poly) < 3:
        return out
    if float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])) < 0.:
        poly = poly[::-1]                                            # one sense of rotation for the side test
    step = np.roll(poly, -1, axis=0) - poly
    cell = IMAGE / grid
    j0, j1 = (int(np.clip(v, 0, side)) for v in (np.floor(poly[:, 0].min() / cell + margin),
                                                 np.ceil(poly[:, 0].max() / cell + margin) + 1))
    i0, i1 = (int(np.clip(v, 0, side)) for v in (np.floor(poly[:, 1].min() / cell + margin),
                                                 np.ceil(poly[:, 1].max() / cell + margin) + 1))
    if j0 >= j1 or i0 >= i1:
        return out
    us = (np.arange(j0, j1) - margin + .5) * cell
    vs = (np.arange(i0, i1) - margin + .5) * cell
    side_of = (step[:, 0, None, None] * (vs[None, :, None] - poly[:, 1, None, None])
               - step[:, 1, None, None] * (us[None, None, :] - poly[:, 0, None, None]))
    out[i0:i1, j0:j1] = np.all(side_of >= 0., axis=0)
    return out


def fit_box_solid(camera, prob, *, found=.5, min_cells=2, seed=0,
                  length_m=None, width_m=None, height_m=None):
    """The cuboid standing on the table whose projection into the external image best covers the cells of the container
    localization network (prob [grid, grid], probability >= found; fcpg/v21_object_finder.LearnedBoxFinder).

    If the container dimensions of the demonstrations (length_m, width_m, height_m) are given by the task reference
    file, only the pose (centre x, y and yaw; 3 free parameters) is fitted, and BOX_SOLID_UNSEEN is omitted since the
    opening is fixed. Otherwise (old reference file or other task) the previous search over 6 parameters is used, with
    source='free_6dof' in the record. None if no container was detected."""
    prob = np.asarray(prob, np.float64)
    grid = prob.shape[0]
    if prob.shape != (grid, grid):
        raise ValueError('the box finder map must be square')
    raw_w, raw_h = camera.raw_size
    band = (IMAGE - raw_h * IMAGE / raw_w) / 2.
    rows = (np.arange(grid) + .5) * IMAGE / grid
    inside = np.broadcast_to(((rows > band) & (rows < IMAGE - band))[:, None], prob.shape)
    target = (prob >= found) & inside
    if target.sum() < min_cells:
        return None
    rng = np.random.default_rng(seed)

    if length_m is None and width_m is None and height_m is None:
        def score_free(params, pixels):
            full = box_outline(camera, params, grid, margin=grid, pixels=pixels)
            floor = box_outline(camera, params, grid, margin=grid, floor=True, pixels=pixels)
            if full is None or floor is None:
                return -1.
            outline = full[grid:2 * grid, grid:2 * grid] & inside
            unseen = int(floor.sum() - (floor[grid:2 * grid, grid:2 * grid] & inside).sum())
            union = (outline | target).sum()
            return float((outline & target).sum() / union if union else 0.) - BOX_SOLID_UNSEEN * unseen / target.sum()

        best, best_score = None, -1.
        for _ in range(BOX_SOLID_RESTARTS):
            mean, spread = (BOX_SOLID_LOW + BOX_SOLID_HIGH) / 2., (BOX_SOLID_HIGH - BOX_SOLID_LOW) / 3.
            for _ in range(BOX_SOLID_ROUNDS):
                samples = np.clip(rng.normal(mean, spread, (BOX_SOLID_POPULATION, 6)), BOX_SOLID_LOW, BOX_SOLID_HIGH)
                if best is not None:
                    samples[0] = best
                scores = np.asarray([score_free(*v) for v in zip(samples, corner_pixels(camera, samples))])
                elite = samples[np.argsort(scores, kind='stable')[-BOX_SOLID_ELITES:]]
                mean, spread = elite.mean(0), elite.std(0) + 1e-3 * (BOX_SOLID_HIGH - BOX_SOLID_LOW)
                if scores.max() > best_score:
                    best_score, best = float(scores.max()), samples[int(np.argmax(scores))].copy()
        x, y, turn, length, width, height = (float(v) for v in best)
        return BoxSolid((x, y), turn, length, width, height, best_score, int(target.sum()), source='free_6dof')

    fixed = [None, None, None,
             None if length_m is None else float(length_m),
             None if width_m is None else float(width_m),
             None if height_m is None else float(height_m)]
    for val in fixed[3:]:
        if val is not None and (not math.isfinite(val) or val <= 0.):
            raise ValueError(f'fixed container dimension must be finite > 0, got {val}')
    free_idx = [i for i, v in enumerate(fixed) if v is None]
    lo = BOX_SOLID_LOW[free_idx].copy()
    hi = BOX_SOLID_HIGH[free_idx].copy()
    turn_pos = free_idx.index(2)
    fixed_floor = (fixed[3] is not None and fixed[4] is not None)
    fit_source = 'reference_dims_3dof' if len(free_idx) == 3 else 'reference_partial'

    def full_params(vec):
        p = np.empty(6, np.float64)
        for i, v in enumerate(fixed):
            if v is not None:
                p[i] = v
        for k, i in enumerate(free_idx):
            p[i] = vec[k]
        return p

    def score_known(params, pixels):
        full = box_outline(camera, params, grid, margin=grid, pixels=pixels)
        if full is None:
            return -1.
        outline = full[grid:2 * grid, grid:2 * grid] & inside
        union = (outline | target).sum()
        iou = float((outline & target).sum() / union if union else 0.)
        if fixed_floor:
            return iou
        floor = box_outline(camera, params, grid, margin=grid, floor=True, pixels=pixels)
        if floor is None:
            return -1.
        unseen = int(floor.sum() - (floor[grid:2 * grid, grid:2 * grid] & inside).sum())
        return iou - BOX_SOLID_UNSEEN * unseen / target.sum()

    def search(turn_centre=None):
        """The search of the fit; turn_centre: only yaw angles within pi / 4 of it."""
        best, best_score = None, -1.
        for _ in range(BOX_SOLID_RESTARTS):
            mean, spread = (lo + hi) / 2., (hi - lo) / 3.
            if turn_centre is not None:
                mean[turn_pos] = turn_centre
            for _ in range(BOX_SOLID_ROUNDS):
                samples = rng.normal(mean, spread, (BOX_SOLID_POPULATION, len(free_idx)))
                if turn_centre is not None:
                    off = ((samples[:, turn_pos] - turn_centre + np.pi / 2.) % np.pi) - np.pi / 2.
                    samples[:, turn_pos] = turn_centre + np.clip(off, -np.pi / 4., np.pi / 4.)
                samples[:, turn_pos] = ((samples[:, turn_pos] + np.pi / 2.) % np.pi) - np.pi / 2.
                samples = np.clip(samples, lo, hi)
                if best is not None:
                    samples[0] = best
                rows = [full_params(s) for s in samples]
                scores = np.asarray([score_known(*v) for v in zip(rows, corner_pixels(camera, rows))])
                elite = samples[np.argsort(scores, kind='stable')[-BOX_SOLID_ELITES:]]
                ang2 = 2. * elite[:, turn_pos]
                t_mean = 0.5 * math.atan2(float(np.mean(np.sin(ang2))), float(np.mean(np.cos(ang2))))
                t_diff = ((elite[:, turn_pos] - t_mean + np.pi / 2.) % np.pi) - np.pi / 2.
                mean = elite.mean(0)
                spread = elite.std(0) + 1e-3 * (hi - lo)
                mean[turn_pos] = t_mean
                spread[turn_pos] = float(np.std(t_diff)) + 1e-3 * np.pi
                if scores.max() > best_score:
                    best_score, best = float(scores.max()), samples[int(np.argmax(scores))].copy()
        return best, best_score

    best, best_score = search()
    if fixed_floor and fixed[3] != fixed[4]:
        # A nearly square footprint has almost the same overlap after a rotation by 90 degrees, and the search converges
        # to either solution. Both are searched; the better overlap is used.
        other, other_score = search(float(best[turn_pos]) + np.pi / 2.)
        if other_score > best_score:
            best, best_score = other, other_score
    x, y, turn, length, width, height = (float(v) for v in full_params(best))
    return BoxSolid((x, y), turn, length, width, height, best_score, int(target.sum()), source=fit_source)


def load_response(path):
    data = json.loads(Path(path).read_text())
    if data.get('schema') == GEOMETRIC_SCHEMA:
        from .model_files import named_in
        from .so101_kinematics import SO101MuJoCoKinematics
        if list(data.get('theta_names', [])) != list(GEOMETRIC_NAMES):
            raise ValueError(f'{path}: unexpected geometric response parameters')
        kinematics = SO101MuJoCoKinematics(named_in(path, data['kinematics_model']))
        jaw = None
        if data.get('wrist_reference'):
            jaw = calibrated_jaw_midpoint(named_in(path, data['wrist_reference']), kinematics)
            if not np.allclose(np.asarray(data['theta'])[10:12], 0.):
                raise ValueError(f'{path}: a calibrated jaw midpoint needs the fitted one at zero')
        return GeometricResponse(np.asarray(data['theta'], np.float64), kinematics, int(data['pairs']), str(path), jaw)
    if data.get('schema') != RESPONSE_SCHEMA:
        raise ValueError(f'{path} is not a {RESPONSE_SCHEMA} or {GEOMETRIC_SCHEMA} file')
    return WristResponse(np.asarray(data['jacobian_px_per_unit'], np.float64), int(data['pairs']), str(path))


from fcpg.v21_grasp_family import select_grasp_family


class AlignmentCEM:
    """The search itself, independent of the service. forecast(commands [n, 5, 6]) -> joints [n, 6, 6]."""

    def __init__(self, response, *, target_px=(0., 0.), seed=0,
                 lower=None, upper=None, clock=time.monotonic, steer_approach=False,
                 column_camera=None, align_roll=False, jaw_term=False,
                 task_geometry=None, require_task_geometry=False, require_wall_height=False,
                 clearance_gate=None, wrist_camera=None, max_roll_offset=MAX_ROLL_OFFSET, committed_grasp=False):
        if not isinstance(response, (WristResponse, GeometricResponse)):
            raise TypeError('alignment CEM needs a measured WristResponse or a GeometricResponse')
        if column_camera is not None and not isinstance(column_camera, ColumnCamera):
            raise TypeError('the box solid needs a ColumnCamera')
        if not isinstance(align_roll, bool) or (align_roll and not (isinstance(response, GeometricResponse)
                                                                     and column_camera is not None)):
            raise ValueError('align_roll is a bool and needs a GeometricResponse and '
                             'the column camera (the fish\'s axis and the jaw line on the table)')
        self.align_roll = align_roll            # also rotate the wrist roll so that the gripper closes across the
                                                # object
        # with an external camera: the container measured from the external image (fit_box_solid, set by the adapter at
        # the first segment of a trial), above which the closed gripper is positioned by forward kinematics
        self.camera = column_camera
        self.box_solid = None
        # a calibrated wrist camera: cast(q [6], letterbox224 pixel, plane height) -> base-frame point [3] or None and
        # mm_per_px(q, point); with it, the object in the wrist image is projected onto the table exactly instead of by
        # the fitted response
        self.wrist_camera = wrist_camera
        self._wrist_pixel = None                # pixel of the object in the wrist image of this planning step
                                                # (wrist_pixel of plan)
        self.max_roll_offset = float(max_roll_offset)
        if not np.isfinite(self.max_roll_offset) or self.max_roll_offset <= 0.:
            raise ValueError('max_roll_offset is a positive number of units')
        if not isinstance(steer_approach, bool):
            raise ValueError('steer_approach is a bool')
        if not isinstance(jaw_term, bool):
            raise ValueError('jaw_term is a bool')
        self.jaw_term = jaw_term
        self.response = response
        self.steer_approach = steer_approach    # section 17.101: search the fish approach while the Actor travels
        self.target = np.asarray(target_px, np.float64)
        if self.target.shape != (2,):
            raise ValueError('invalid alignment target')
        self.lower = None if lower is None else np.asarray(lower, np.float64)
        self.upper = None if upper is None else np.asarray(upper, np.float64)
        self.rng = np.random.default_rng(seed)
        self.clock = clock
        self.task_geometry = _validate_planner_task_geometry(
            task_geometry, require=bool(require_task_geometry), require_wall_height=bool(require_wall_height)
        )
        self.clearance_gate = clearance_gate
        self._solid_path_step_units = float(PATH_INTERPOLATION_STEP_POSITION)
        self._last_plane_context = None
        self.plane_law_attempts = 0
        self.plane_law_fallbacks = 0
        self.grasped = False
        self.way_unknown = 0                    # plans in a row near the object without knowing which way it lies
        self.committed_grasp = bool(committed_grasp)            # the constants from FIXED_FINGER_MM on
        self.aligned = False                    # whether the last planning step found the gripper aligned with the object
        self.descent = None                     # (height, planned height) of the last deferred closing (mm)
        self.further, self.raise_to = 0., None  # after a descent onto the object: additional distance of the fixed finger,
                                                # and the height (mm) up to which the gripper is raised first
        self.shutting, self.shut_plans = None, 0                # last command of an admitted closing, and its number of
                                                # planning steps
        self.waiting = 0                        # planning steps over the object without a closing command of the Actor

    def reset(self):
        self.plane_law_attempts = 0
        self.plane_law_fallbacks = 0
        self.grasped = False
        self.way_unknown = 0
        self.aligned, self.descent = False, None
        self.further, self.raise_to = 0., None
        self.shutting, self.shut_plans = None, 0
        self.waiting = 0
        self.box_solid = None
        self._last_plane_context = None

    @property
    def open_grip(self):
        return open_from((self.task_geometry or {}).get('grasp_jaw_reading'))

    def _object_height_m(self):                 # in the wrist image
        return wrist_object_height_m(self.task_geometry)

    def _uses_jaw_mid_band(self):
        return bool(isinstance(self.task_geometry, dict)
                    and self.task_geometry.get('closing_band_height_frame') == 'jaw_midpoint')

    def _grasp_pitch_rad(self):
        if isinstance(self.task_geometry, dict) and self.task_geometry.get('grasp_pitch_rad') is not None:
            return float(self.task_geometry['grasp_pitch_rad'])
        return None

    @staticmethod
    def _is_near_fish(record, *, dist_mm=None):
        """True if the target is the object and the gripper is within NEAR_FISH_MM of it on the table (same quantity as
        the distance check of plan())."""
        if record.get('object') != 'fish':
            return False
        apart = record.get('column_fish_from_jaws_mm')
        d = apart if apart is not None else dist_mm
        return bool(d is not None and np.isfinite(d) and float(d) <= NEAR_FISH_MM)

    @staticmethod
    def _admit_check(admissible, commands5, expected_path=None):
        """Invoke admissible(commands5, expected_path=...) when supported; backwards-compatible with 1-arg doubles."""
        if expected_path is None:
            return bool(admissible(commands5))
        try:
            return bool(admissible(commands5, expected_path=expected_path))
        except TypeError as exc:
            if 'expected_path' not in str(exc):
                raise
            return bool(admissible(commands5))

    def candidates(self, proposal, offsets):
        """The proposal plus each displacement of the searched joints, applied gradually over the five commands: [n, 4]
        -> [n, 5, 6]; a fifth column (align_roll) is that of the wrist roll."""
        out = np.repeat(proposal[None], len(offsets), 0)
        out[:, :, list(SEARCH_JOINTS)] += RAMP[None, :, None] * offsets[:, None, :len(SEARCH_JOINTS)]
        if offsets.shape[1] > len(SEARCH_JOINTS):
            out[:, :, ROLL] += RAMP[None, :] * offsets[:, None, len(SEARCH_JOINTS)]
        if self.lower is not None:
            out = np.clip(out, self.lower, self.upper)
        return out

    def predicted_offset(self, q, token_px, forecast_q, response=None, state=PREFIX):
        """Offset of the object (px) at the predicted state `state` (PREFIX, the end of the segment) of each candidate:
        [n, 6, 6] -> [n, 2]. response: the table of this planning step (the local table of a GeometricResponse);
        default: the measured WristResponse."""
        response = self.response if response is None else response
        if isinstance(response, GeometricResponse):
            raise ValueError('a geometric response is linearized per plan: pass its local table')
        forecast_q = np.asarray(forecast_q, np.float64)
        if forecast_q.ndim != 3 or forecast_q.shape[1:] != (6, 6) or not np.isfinite(forecast_q).all():
            raise ValueError('LeWM forecast must be finite [n, 6, 6] (source and five read-backs)')
        out = token_px + response.shift(forecast_q[:, state, :ARM] - q[:ARM])
        if (self.jaw_term and len(forecast_q) and isinstance(response, WristResponse)
                and isinstance(self.response, GeometricResponse) and self.response.jaw is not None):
            both = np.asarray(self.response.jaw(np.vstack((np.asarray(q, np.float64).reshape(1, 6),
                                                           forecast_q[:, state]))), np.float64)
            both = both.reshape(len(forecast_q) + 1, 2)
            delta = both[1:] - both[:1]
            out = np.where(np.isfinite(delta).all(axis=1, keepdims=True), out - delta, out)
        return out

    def plan(self, q, proposal, token, forecast, admissible, *, commit=True, box_token=None, fish_point=None,
             jaw_height=None, box_from_wrist=False, fish_axis=None, last_sent=None, latch_event=None,
             wrist_pixel=None, lower_to_mm=None):
        """-> (commands [5, 6], record). token: the wrist token of the object, box_token that of the container in the
        same layout (fcpg/v21_object_relative.py), None if not visible. fish_point: the object on the table from the
        external image (base frame, m), None if it is not detected there. commit=False (shadow) leaves the deferral
        count unchanged. jaw_height: joint states [n, 6] -> gripper heights above the table (mm); with it, a closing
        command at the object is deferred until the gripper is low enough, and the search lowers it meanwhile.
        fish_axis (align_roll): the object on the table (fish_on_table, from the external image); with it, the search
        also rotates the wrist roll while the gripper is open and aimed at the object. wrist_pixel: pixel of the
        object's centre in the wrist image (letterbox224), used only with a wrist_camera. lower_to_mm: above the
        container, the height above the table (mm) to which the gripper is lowered before the release; None: the
        height is determined by the Actor."""
        started = self.clock()
        self._wrist_pixel = None if wrist_pixel is None else np.asarray(wrist_pixel, np.float64).reshape(2)
        self._last_plane_context = None
        q = np.asarray(q, np.float64)
        proposal = np.asarray(proposal, np.float64)
        if q.shape != (6,) or proposal.shape != (5, 6) or not np.isfinite(q).all() or not np.isfinite(proposal).all():
            raise ValueError('alignment CEM needs finite q [6] and a proposal [5, 6]')
        # One mechanical held statement for both GripLatch and what the planner aims at.
        # When a GripLatch is attached, not held -> object ('fish'), held (or releasing over box) -> container ('box');
        # one test for both.
        latch = getattr(self, 'grip_latch', None)
        latch_holding = bool(latch is not None and latch.holding)
        latch_settled = bool(latch is None or getattr(latch, 'encoder_resolution', None) is None
                             or getattr(latch, 'settled', True))
        latch_settling = bool(latch_holding and not latch_settled and latch_event != 'release')
        aim_box_latch = bool((latch_holding and latch_settled) or latch_event == 'release')
        # The closing check applies to the START of a closing motion (gripper open, q[5] >= open_grip); once the reading
        # is below open_grip without a latch, the closing command of the Actor passes, so that GripLatch detects
        # kept_apart. The command of the Actor is interpreted on its own scale (OPEN_GRIP), independent of the width of
        # the object.
        closing = bool(not aim_box_latch and q[5] >= self.open_grip and (
            proposal[-1, 5] < q[5] - CLOSE_STEP or proposal[-1, 5] < OPEN_GRIP))
        # An admitted closing is carried through until the latch detects the object or the fingers have closed on
        # nothing. The Actor alone often stopped half way and opened again: its command lies between open and closed as
        # long as it is not certain, and the half-closed gripper then no longer counted as aligned and was raised.
        shut_on_nothing = False
        if self.shutting is not None and (latch_holding or aim_box_latch or latch_event not in (None, 'free')
                                          or self.shut_plans >= CLOSING_PLANS or q[5] < CLOSED_GRIP):
            shut_on_nothing = bool(not latch_holding and not aim_box_latch and latch_event in (None, 'free'))
            if commit:
                self.shutting, self.shut_plans = None, 0
        shutting = bool(self.shutting is not None and not shut_on_nothing and not latch_holding and not aim_box_latch)
        # Neither open nor closing, with nothing held: the Actor alone could keep the gripper half closed until the end of
        # the trial, and a new grasp starts from the open gripper.
        half_closed = bool(self.committed_grasp and not shutting and not shut_on_nothing and not latch_holding
                           and not aim_box_latch and latch_event in (None, 'free') and q[5] < self.open_grip)
        reopen = shut_on_nothing or half_closed
        if commit and (shut_on_nothing or latch_event not in (None, 'free')):
            self.further, self.raise_to = 0., None
        # The Actor can also hesitate over an object unlike the fish without closing the gripper at all.
        waited = bool(self.committed_grasp and self.waiting >= WAITING_PLANS and not latch_holding and not aim_box_latch
                      and q[5] >= self.open_grip)
        closing = bool(closing or shutting or waited) and not reopen
        if reopen:                              # as after an object that was lost
            proposal = proposal.copy()
            proposal[:, 5] = q[5] + max(opens_to((self.task_geometry or {}).get('grasp_jaw_reading')) - q[5], 0.) * RAMP
        record = dict(population=POPULATION, elites=ELITES, iterations=ITERATIONS, prefix=PREFIX, searched=False,
                      closing=closing, latch_held=latch_holding, latch_settled=latch_settled,
                      close_deferred=False, selected_is_actor=True, closing_continued=shutting, closing_waited=waited,
                      closing_commands=proposal[:, 5].tolist() if reopen else None,
                      closed_on_nothing=shut_on_nothing, half_closed=half_closed,
                      lewm_calls=0, response_source=self.response.source, target_px=self.target.tolist())
        fish, box = _seen(token), _seen(box_token)
        opened = bool(q[5] >= self.open_grip and not latch_holding)
        between = bool(fish is not None and np.linalg.norm(fish[2:4] * IMAGE - self.target) <= BETWEEN_PX)
        if self.grasped and opened and not between and box is not None:
            record.update(released_over_box=True)
        if latch is not None:
            held_source = 'grip_latch'
            self.grasped = bool(latch_holding and latch_settled)
            grasp_seen = bool(latch_holding and latch_settled)
            name, item = ('box', box) if aim_box_latch else ('fish', fish)
            solid = bool(name == 'box' and aim_box_latch and self.box_solid is not None and self.camera is not None
                         and not box_from_wrist)
        else:
            # Standalone no-latch legacy path (unit tests without a GripLatch).
            held_source = 'legacy_no_latch'
            sent = None if last_sent is None else float(last_sent)
            mech_apart = bool(sent is not None and (float(q[5]) - float(sent)) >= KEPT_APART)
            sent_shut = bool(sent is not None and sent < self.open_grip)
            grasp_seen = bool(sent_shut and not opened and float(q[5]) >= CLOSED_GRIP and mech_apart)
            if grasp_seen:
                self.grasped = True
            name, item = ('fish', fish) if opened else ('box', box)
            solid = bool(name == 'box' and self.grasped and self.box_solid is not None and self.camera is not None
                         and not box_from_wrist)
        record['held_source'] = held_source
        # The container is the target only after a grasp (a gripper closed on nothing transports nothing). With the
        # gripper open and the object not visible in the wrist image, its position in the external image guides the
        # gripper until the wrist camera detects it; likewise while the gripper is further than NEAR_FISH_MM from it on
        # the table, whatever the wrist image reports (the external image shows the whole table; far from the object,
        # the wrist localization reported other objects).
        apart_mm = None
        if name == 'fish' and fish_point is not None and self.camera is not None:
            try:
                jaws = np.asarray(self.camera.jaw(q[None]), np.float64).reshape(-1)[:2]
                apart_mm = float(np.linalg.norm(np.asarray(fish_point, np.float64).reshape(-1)[:2] - jaws) * 1000.)
            except Exception:
                apart_mm = None
            apart_mm = apart_mm if apart_mm is not None and np.isfinite(apart_mm) else None
        far = apart_mm is not None and apart_mm > NEAR_FISH_MM
        guided = (name == 'fish' and fish_point is not None and self.camera is not None and (fish is None or far))
        column_target = (np.asarray(self.box_solid.centre, np.float64) if solid else
                         np.asarray(fish_point, np.float64).reshape(-1)[:2] if guided else None)
        jaw_mm = None
        if column_target is not None:
            try:
                j0 = np.asarray(self.camera.jaw(q[None]), np.float64)[0] * 1000.
                jaw_mm = j0 if j0.shape == (3,) and np.isfinite(j0).all() else None
            except Exception:
                jaw_mm = None
        travelling = bool(np.abs(proposal[:, :ARM] - q[:ARM]).max() > TRAVEL)
        record.update(object=name, box_seen=box is not None, grasped=self.grasped,
                      grasp_seen=bool(grasp_seen),                      # mechanical condition of a grasp (KEPT_APART)
                      travelling=travelling,
                      box_solid=None if self.box_solid is None else self.box_solid.describe(),
                      column_fish_mm=None if fish_point is None else
                      [round(float(v) * 1000., 1) for v in np.asarray(fish_point, np.float64).reshape(-1)],
                      aimed_by='box_solid' if solid else 'column_fish' if guided else 'wrist',
                      column_fish_from_jaws_mm=apart_mm, column_leads_far=bool(guided and fish is not None),
                      box_from_wrist=bool(box_from_wrist))
        if latch_settling:
            reason = 'grip_settling'
        elif item is None and column_target is None:
            reason = name + '_not_seen'
        elif name == 'box' and closing:
            reason = 'actor_closing'
        elif travelling and not (self.steer_approach and (name == 'fish' or solid)):
            reason = 'actor_travelling'
        elif column_target is not None and jaw_mm is None:
            reason = 'jaws_not_placed'
        else:
            reason = None
        if reason is None and column_target is not None:
            offset_mm = column_target * 1000. - jaw_mm[:2]
            record.update(jaw_mm=jaw_mm.round(1).tolist())
            selected = self._align(q, proposal, offset_mm, forecast, admissible, record, closing and guided, commit,
                                   target=np.zeros(2), units='mm', target_xy_mm=column_target * 1000., lift=solid,
                                   jaw_height=jaw_height if guided else None, lower_to_mm=lower_to_mm if solid else None,
                                   fish_axis=(self._roll_axis(fish_axis, record) if guided else
                                              self._along_container(record) if solid else None))
        elif reason is None:
            fish_size_px = (None if name != 'fish' or len(item) < 6 or not np.isfinite(item[4:6]).all()
                            or item[4] <= 0. or item[5] <= 0. else (float(item[4] * IMAGE), float(item[5] * IMAGE)))
            selected = self._align(q, proposal, item[2:4] * IMAGE, forecast, admissible, record,
                                   closing and name == 'fish', commit,
                                   units='mm' if name == 'fish' else 'px',
                                   jaw_height=jaw_height if name == 'fish' else None,
                                   fish_axis=self._roll_axis(fish_axis, record) if name == 'fish' else None,
                                   fish_size_px=fish_size_px)
        elif reason == 'grip_settling':
            selected = np.repeat(q[None], PREFIX, axis=0)
            record.update(reason=reason, selected_is_actor=False)
        else:
            selected = (self._shut(q, proposal, record, commit) if shutting and name == 'fish' else proposal).copy()
            record.update(reason=reason)
        selected = self._admit(q, proposal, selected, admissible, record, forecast=forecast)
        record.update(planning_s=self.clock() - started)
        return selected, record

    def _roll_axis(self, fish_axis, record):
        """align_roll: the object on the table used for the roll in this planning step, or None (with the reason
        recorded)."""
        if not self.align_roll:
            return None
        try:
            direction = np.asarray(fish_axis['direction'], np.float64).reshape(2)
            length = float(fish_axis['length_m'])
        except (KeyError, TypeError, ValueError):
            record.update(roll=dict(reason='no_fish_axis'))
            return None
        if not np.isfinite(direction).all() or abs(np.linalg.norm(direction) - 1.) > 1e-6 or not length > 0.:
            record.update(roll=dict(reason='no_fish_axis'))
            return None
        out = dict(direction=direction, length_m=length, source=str(fish_axis.get('source') or 'column'))
        width = fish_axis.get('width_m')
        if width is not None:
            width = float(width)
            if np.isfinite(width) and width > 0.:
                out['width_m'] = width
        return out

    def _along_container(self, record):
        """align_roll during the transport: an object that is longer than the container is wide fits into it only along
        its longer side. The gripper holds the object across its long axis, hence it is rotated as for grasping an
        object that lies in this direction. None if the object fits in any orientation."""
        length, solid = (self.task_geometry or {}).get('object_length_mm'), self.box_solid
        if (length is None or solid.length <= solid.width
                or float(length) <= 1000. * solid.width - 2. * NEARLY_INSIDE_MM):
            return None
        return self._roll_axis(dict(direction=(np.cos(solid.turn), np.sin(solid.turn)), length_m=float(length) / 1000.,
                                    source='container'), record)

    def _plane_law_box(self, q, proposal, roll):
        """Per-joint 5-DOF offset box [lo5, hi5] = physical limits (all five RAMP steps) intersect LeWM Archive step
        support r_j (|proposal[-1, j] + offset[j] - q[j]| <= r_j; when Actor proposal already exceeds r_j, offset may
        only reduce that step so 0 is always inside the box). Roll offset bounded by +-max_roll_offset in _align."""
        prop = np.asarray(proposal, np.float64)[:, :ARM]
        lo_p = np.full(ARM, -np.inf, np.float64)
        hi_p = np.full(ARM, np.inf, np.float64)
        if self.lower is not None and self.upper is not None:
            lo_p[:4] = np.max((self.lower[:4][None] - prop[:, :4]) / RAMP[:, None], axis=0)
            hi_p[:4] = np.min((self.upper[:4][None] - prop[:, :4]) / RAMP[:, None], axis=0)
        if self.lower is not None and self.upper is not None:
            low_r, high_r = float(self.lower[ROLL]), float(self.upper[ROLL])
        else:
            low_r = high_r = None
        if low_r is not None:
            lo_p[ROLL] = float(np.max((low_r - prop[:, ROLL]) / RAMP))
            hi_p[ROLL] = float(np.min((high_r - prop[:, ROLL]) / RAMP))
        lo_p = np.minimum(lo_p, 0.)
        hi_p = np.maximum(hi_p, 0.)

        d0 = prop[-1] - np.asarray(q, np.float64)[:ARM]
        lo_s = np.minimum(-STEP_SUPPORT_R_J - d0, 0.)
        hi_s = np.maximum(STEP_SUPPORT_R_J - d0, 0.)

        lo5 = np.maximum(lo_p, lo_s)
        hi5 = np.minimum(hi_p, hi_s)
        lo_kind = ['both' if abs(lo_p[j] - lo_s[j]) <= 1e-9 else ('phys' if lo_p[j] > lo_s[j] else 'support')
                   for j in range(ARM)]
        hi_kind = ['both' if abs(hi_p[j] - hi_s[j]) <= 1e-9 else ('phys' if hi_p[j] < hi_s[j] else 'support')
                   for j in range(ARM)]
        return lo5, hi5, lo_kind, hi_kind

    @staticmethod
    def _plane_law_active_bounds(off4, grad4, raw_roll, lo5, hi5, lo_kind, hi_kind, lo_fk, hi_fk):
        """Active bounds dict {joint_name: 'phys'|'support'|'both'} for one solved candidate."""
        ab = {}
        for j in range(4):
            v, g = float(off4[j]), float(grad4[j])
            if np.isfinite(lo5[j]) and v <= lo5[j] + 1e-3 and (lo5[j] < -1e-3 or g > 1e-4):
                ab[ARM_JOINT_NAMES[j]] = lo_kind[j]
            elif np.isfinite(hi5[j]) and v >= hi5[j] - 1e-3 and (hi5[j] > 1e-3 or g < -1e-4):
                ab[ARM_JOINT_NAMES[j]] = hi_kind[j]
            elif lo_fk[j] > lo5[j] + 1e-6 and v <= lo_fk[j] + 1e-3 and g > 1e-4:
                ab[ARM_JOINT_NAMES[j]] = 'phys'
            elif hi_fk[j] < hi5[j] - 1e-6 and v >= hi_fk[j] - 1e-3 and g < -1e-4:
                ab[ARM_JOINT_NAMES[j]] = 'phys'
        if raw_roll is not None:
            if np.isfinite(lo5[ROLL]) and raw_roll < lo5[ROLL] - 1e-6:
                ab[ARM_JOINT_NAMES[ROLL]] = lo_kind[ROLL]
            elif np.isfinite(hi5[ROLL]) and raw_roll > hi5[ROLL] + 1e-6:
                ab[ARM_JOINT_NAMES[ROLL]] = hi_kind[ROLL]
        return ab

    @staticmethod
    def _summarize_bound_by(active_bounds):
        if not active_bounds:
            return 'none'
        kinds = set(active_bounds.values())
        if 'both' in kinds or ('phys' in kinds and 'support' in kinds):
            return 'both'
        return 'phys' if 'phys' in kinds else 'support'

    def _plane_law_solve(self, plane, wanted_xyz, roll_cand, lo4, hi4, *, pitch_target_rad=None,
                         priority_on_bound=False):
        """Bounded exact-FK nonlinear least squares per candidate inside physical limits ∩ step support:
            argmin_{lo4 <= dq <= hi4} || r(q_hat0 + [dq, droll, 0]) - r* ||_2^2
        with r = [x, y, z, L_jaw * wrap(pitch - pitch_target)] in mm (1:1 weighted, zero new weights).
        When priority_on_bound=True and the full 4-coordinate pose hits a bound (||r|| > PLANE_LAW_STOP_MM),
        solves lexicographically in order position (XY) -> [turn on roll joint] -> height (Z) -> pitch."""
        wanted_xyz = np.atleast_2d(np.asarray(wanted_xyz, np.float64))
        n = len(wanted_xyz)
        r_cand = (np.zeros(n, np.float64) if roll_cand is None
                  else np.broadcast_to(np.asarray(roll_cand, np.float64), (n,)).copy())
        lo4 = np.asarray(lo4, np.float64).reshape(4)
        hi4 = np.asarray(hi4, np.float64).reshape(4)
        q_hat0 = plane['q_hat0']
        jaw0_mm = plane['jaw0_mm']
        pitch0_rad = float(plane['pitch0_rad']) if pitch_target_rad is None else float(pitch_target_rad)
        jaw_len = float(plane['jaw_length_mm'])
        target_xyz = jaw0_mm[None, :] + wanted_xyz

        # On real SO-101 kinematics, to_hinges clips arm joints to [-100, 100]; solve over the non-flat FK sub-box
        # [lo_fk, hi_fk] <= [lo4, hi4] so iterates never stall on the constant plateau |q_hat0 + dq| > 100.
        if _camera_can_fast_fk(self.camera):
            q4 = q_hat0[:4]
            lo_fk = np.maximum(lo4, np.minimum(-100.0 - q4, hi4))
            hi_fk = np.minimum(hi4, np.maximum(100.0 - q4, lo4))
            lo_fk = np.minimum(lo_fk, hi_fk)
        else:
            lo_fk, hi_fk = lo4.copy(), hi4.copy()
        x_init = np.clip(np.zeros(4, np.float64), lo_fk, hi_fk)

        x = np.repeat(x_init[None, :], n, axis=0)
        lam = np.full(n, 1e-3, np.float64)
        iters = np.zeros(n, np.int32)
        fk_calls = 0

        def eval_states(idx, x_sub, need_jac=True):
            nonlocal fk_calls
            q6 = np.repeat(q_hat0[None, :], len(idx), axis=0)
            q6[:, :4] += x_sub
            q6[:, ROLL] += r_cand[idx]
            jw, pt, jac = _camera_jaw_pitch_and_jac_mm(self.camera, q6, jaw_len, need_jac=need_jac)
            fk_calls += len(idx)
            res = np.empty((len(idx), 4), np.float64)
            res[:, :3] = jw - target_xyz[idx]
            dp = pt - pitch0_rad
            res[:, 3] = jaw_len * np.arctan2(np.sin(dp), np.cos(dp))
            return res, jac

        if np.all(r_cand == r_cand[0]):
            q0_6 = q_hat0.copy()
            q0_6[:4] += x_init
            q0_6[ROLL] += r_cand[0]
            jw0, pt0, jac0 = _camera_jaw_pitch_and_jac_mm(self.camera, q0_6[None, :], jaw_len, need_jac=True)
            fk_calls += 1
            r = np.empty((n, 4), np.float64)
            r[:, :3] = jw0[0][None, :] - target_xyz
            dp0 = float(pt0[0]) - pitch0_rad
            r[:, 3] = jaw_len * math.atan2(math.sin(dp0), math.cos(dp0))
            J = np.repeat(jac0, n, axis=0)
        else:
            r, J = eval_states(np.arange(n), x, need_jac=True)

        r0_norm = np.linalg.norm(r, axis=1)
        active = np.isfinite(r).all(axis=1) & np.isfinite(J).all(axis=(1, 2)) & (r0_norm > PLANE_LAW_STOP_MM)
        diag_idx = np.arange(4)

        for _ in range(PLANE_LAW_MAX_ITERS):
            idx = np.flatnonzero(active)
            if len(idx) == 0:
                break
            iters[idx] += 1
            r_a, J_a, x_a, lam_a = r[idx], J[idx], x[idx], lam[idx]
            JtJ = np.einsum('nji,njk->nik', J_a, J_a)
            g = np.einsum('nji,nj->ni', J_a, r_a)
            col_norm2 = np.maximum(np.sum(J_a * J_a, axis=1), 1e-6)
            H = JtJ.copy()
            H[:, diag_idx, diag_idx] += lam_a[:, None] * col_norm2
            a = lo_fk[None, :] - x_a
            b = hi_fk[None, :] - x_a
            try:
                p = np.linalg.solve(H, -g[..., None])[..., 0]
                unc_ok = np.isfinite(p).all(axis=1) & np.all(p >= a - 1e-12, axis=1) & np.all(p <= b + 1e-12, axis=1)
            except np.linalg.LinAlgError:
                p = np.zeros_like(x_a)
                unc_ok = np.zeros(len(idx), dtype=bool)
            for k in np.flatnonzero(~unc_ok):
                p[k] = _solve_box_qp_4d(H[k], g[k], a[k], b[k])
            p = np.clip(p, a, b)

            Jp = np.einsum('nij,nj->ni', J_a, p)
            Jp_norm = np.linalg.norm(Jp, axis=1)
            cur_cost = 0.5 * np.sum(r_a * r_a, axis=1)
            lin_r = r_a + Jp
            pred_cost = 0.5 * np.sum(lin_r * lin_r, axis=1)
            pred_red = cur_cost - pred_cost
            d_rn_model = np.sqrt(2.0 * cur_cost) - np.sqrt(2.0 * np.maximum(pred_cost, 0.0))

            done_local = (lam_a <= 1e-1) & (Jp_norm <= PLANE_LAW_STOP_MM) & (d_rn_model <= 0.1 * PLANE_LAW_STOP_MM)
            done_local |= (pred_red <= 1e-14) & (lam_a >= 1e5)
            if done_local.any():
                active[idx[done_local]] = False
                keep = ~done_local
                if not keep.any():
                    break
                idx, p, x_a, cur_cost, pred_red = idx[keep], p[keep], x_a[keep], cur_cost[keep], pred_red[keep]

            x_trial = np.clip(x_a + p, lo_fk[None, :], hi_fk[None, :])
            r_trial, J_trial = eval_states(idx, x_trial, need_jac=True)
            trial_ok = np.isfinite(r_trial).all(axis=1) & np.isfinite(J_trial).all(axis=(1, 2))
            trial_cost = np.where(trial_ok, 0.5 * np.sum(r_trial * r_trial, axis=1), np.inf)
            act_red = cur_cost - trial_cost
            rho = np.where(pred_red > 1e-18, act_red / np.maximum(pred_red, 1e-18), -1.0)
            acc = trial_ok & (act_red > 0.0) & (rho > 1e-4)
            for k, gi in enumerate(idx):
                if acc[k]:
                    x[gi], r[gi], J[gi] = x_trial[k], r_trial[k], J_trial[k]
                    if rho[k] > 0.75:
                        lam[gi] = max(lam[gi] / 3.0, 1e-7)
                    elif rho[k] > 0.25:
                        lam[gi] = max(lam[gi] / 1.5, 1e-7)
                    else:
                        lam[gi] = min(lam[gi] * 2.0, 1e8)
                    if float(np.linalg.norm(r_trial[k])) <= PLANE_LAW_STOP_MM:
                        active[gi] = False
                else:
                    lam[gi] = min(lam[gi] * 5.0, 1e8)
                    if lam[gi] >= 1e8:
                        active[gi] = False

        if np.any(x_init != 0.0):
            no_imp = np.linalg.norm(r, axis=1) >= r0_norm - 1e-9
            if no_imp.any():
                x[no_imp] = 0.0
        if priority_on_bound:
            # Where the full 5-DOF pose hits a bound (||r|| > PLANE_LAW_STOP_MM),
            # enforce priority position (XY) -> turn (independent roll joint) -> height (Z) -> pitch
            # with zero new weights by relaxing pitch first, then height if XY still unbound.
            def _refine_subset(sub_idx, rows_slice):
                if len(sub_idx) == 0:
                    return
                xs = x[sub_idx].copy()
                rs, Js = r[sub_idx].copy(), J[sub_idx].copy()
                ls = np.full(len(sub_idx), 1e-3, np.float64)
                act_s = np.linalg.norm(rs[:, rows_slice], axis=1) > PLANE_LAW_STOP_MM
                for _ in range(PLANE_LAW_MAX_ITERS):
                    loc = np.flatnonzero(act_s)
                    if len(loc) == 0:
                        break
                    g_idx = sub_idx[loc]
                    iters[g_idx] += 1
                    ra = rs[loc][:, rows_slice]
                    Ja = Js[loc][:, rows_slice, :]
                    xa = xs[loc]
                    la = ls[loc]
                    JtJ_s = np.einsum('nji,njk->nik', Ja, Ja)
                    g_s = np.einsum('nji,nj->ni', Ja, ra)
                    cn2 = np.maximum(np.sum(Ja * Ja, axis=1), 1e-6)
                    Hs = JtJ_s.copy()
                    Hs[:, diag_idx, diag_idx] += la[:, None] * cn2
                    a_s = lo_fk[None, :] - xa
                    b_s = hi_fk[None, :] - xa
                    try:
                        ps = np.linalg.solve(Hs, -g_s[..., None])[..., 0]
                        uok = np.isfinite(ps).all(axis=1) & np.all(ps >= a_s - 1e-12, axis=1) & np.all(ps <= b_s + 1e-12, axis=1)
                    except np.linalg.LinAlgError:
                        ps = np.zeros_like(xa)
                        uok = np.zeros(len(loc), dtype=bool)
                    for kk in np.flatnonzero(~uok):
                        ps[kk] = _solve_box_qp_4d(Hs[kk], g_s[kk], a_s[kk], b_s[kk])
                    ps = np.clip(ps, a_s, b_s)
                    Jp_s = np.einsum('nij,nj->ni', Ja, ps)
                    cc_s = 0.5 * np.sum(ra * ra, axis=1)
                    pc_s = 0.5 * np.sum((ra + Jp_s) ** 2, axis=1)
                    pr_s = cc_s - pc_s
                    dr_s = np.sqrt(2.0 * cc_s) - np.sqrt(2.0 * np.maximum(pc_s, 0.0))
                    dn_s = (la <= 1e-1) & (np.linalg.norm(Jp_s, axis=1) <= PLANE_LAW_STOP_MM) & (dr_s <= 0.1 * PLANE_LAW_STOP_MM)
                    dn_s |= (pr_s <= 1e-14) & (la >= 1e5)
                    if dn_s.any():
                        act_s[loc[dn_s]] = False
                        kp = ~dn_s
                        if not kp.any():
                            break
                        loc, g_idx, ps, xa, cc_s, pr_s = loc[kp], g_idx[kp], ps[kp], xa[kp], cc_s[kp], pr_s[kp]
                    xt = np.clip(xa + ps, lo_fk[None, :], hi_fk[None, :])
                    rt, Jt = eval_states(g_idx, xt, need_jac=True)
                    rt_sub = rt[:, rows_slice]
                    tok = np.isfinite(rt).all(axis=1) & np.isfinite(Jt).all(axis=(1, 2))
                    tc = np.where(tok, 0.5 * np.sum(rt_sub * rt_sub, axis=1), np.inf)
                    ar = cc_s - tc
                    rh = np.where(pr_s > 1e-18, ar / np.maximum(pr_s, 1e-18), -1.0)
                    ac_s = tok & (ar > 0.0) & (rh > 1e-4)
                    for kk, li in enumerate(loc):
                        if ac_s[kk]:
                            xs[li], rs[li], Js[li] = xt[kk], rt[kk], Jt[kk]
                            ls[li] = max(ls[li] / 3.0, 1e-7) if rh[kk] > 0.75 else (max(ls[li] / 1.5, 1e-7) if rh[kk] > 0.25 else min(ls[li] * 2.0, 1e8))
                            if float(np.linalg.norm(rt_sub[kk])) <= PLANE_LAW_STOP_MM:
                                act_s[li] = False
                        else:
                            ls[li] = min(ls[li] * 5.0, 1e8)
                            if ls[li] >= 1e8:
                                act_s[li] = False
                x[sub_idx], r[sub_idx], J[sub_idx] = xs, rs, Js

            need_xyz = np.flatnonzero(np.linalg.norm(r, axis=1) > PLANE_LAW_STOP_MM)
            if len(need_xyz):
                _refine_subset(need_xyz, slice(0, 3))
                need_xy = need_xyz[np.linalg.norm(r[need_xyz, :2], axis=1) > PLANE_LAW_STOP_MM]
                if len(need_xy):
                    _refine_subset(need_xy, slice(0, 2))
        grads = np.einsum('nji,nj->ni', J, r)
        return x, r, iters, fk_calls, grads, lo_fk, hi_fk

    def _close_gate_check(self, q, target_xy_mm, mm_per_px, fish_size_px, fish_token_cs, fish_axis, *, pose=None):
        """Physical closing check in the table plane (without free constants): the measured gripper centre at `q` (or
        the optional override `pose`) must lie inside the 2D capture rectangle given by the open gap G(q), the pad
        width P, the object (L, W) and the misalignment angle alpha."""
        q_use = np.asarray(q if pose is None else pose, np.float64)
        jaw_xy = np.asarray(self.camera.jaw(q_use[None]), np.float64)[0, :2] * 1000.
        d = np.asarray(target_xy_mm, np.float64) - jaw_xy
        dist_mm = float(np.linalg.norm(d))
        u_close = np.asarray(self.camera.jaw_line(q_use[None]), np.float64)[0]
        gap_mm = float(self.camera.jaw_gap_mm(q))
        pad_mm = float(self.camera.jaw_pad_width_mm())
        obj_l_mm = obj_w_mm = None
        size_source = 'unavailable'
        if self.task_geometry is not None:
            obj_l_mm = float(self.task_geometry['object_length_mm'])
            obj_w_mm = float(self.task_geometry['grasp_jaw_gap_mm'])
            if fish_axis is not None and fish_axis.get('source') == 'any':      # not only as the demonstrations took it
                obj_w_mm = max(obj_w_mm, 1000. * fish_axis['width_m'])
            size_source = 'task_geometry'
        elif fish_size_px is not None and mm_per_px is not None and np.isfinite(mm_per_px) and mm_per_px > 0.:
            obj_l_mm = float(fish_size_px[0] * mm_per_px)
            obj_w_mm = float(fish_size_px[1] * mm_per_px)
            size_source = 'wrist_finder'
        elif fish_axis is not None and fish_axis.get('length_m', 0.) > 0. and fish_axis.get('width_m', 0.) > 0.:
            obj_l_mm = float(fish_axis['length_m'] * 1000.)
            obj_w_mm = float(fish_axis['width_m'] * 1000.)
            size_source = 'column_finder'
        # One object axis, shared with the roll law (wrist, then column, then none).
        if fish_axis is not None and np.isfinite(u_close).all():
            cos_c = float(np.clip(abs(float(u_close @ np.asarray(fish_axis['direction'], np.float64))), 0., 1.))
            alpha = float(np.arcsin(cos_c))
            axis_source = str(fish_axis.get('source') or 'column')
        elif self.align_roll and self.way_unknown < WAY_UNKNOWN_PLANS:
            alpha = None
            axis_source = 'none'
        else:                                   # not requested, or not observable any more: assumed to lie across the
                                                # gripper
            alpha = 0.
            axis_source = 'unknown' if self.align_roll else 'disabled'
        d_close = d_across = tol_close = tol_across = w_eff = None
        aimed = False
        if (alpha is not None and np.isfinite(u_close).all() and np.isfinite(gap_mm) and gap_mm > 0.
                and obj_l_mm is not None and obj_w_mm is not None and obj_l_mm > 0. and obj_w_mm > 0.):
            u_across = np.array((-u_close[1], u_close[0]), np.float64)
            d_close = float(abs(d @ u_close))
            d_across = float(abs(d @ u_across))
            ca, sa = math.cos(alpha), math.sin(alpha)
            w_whole = obj_w_mm * ca + obj_l_mm * sa
            w_strip = (obj_w_mm / ca + pad_mm * math.tan(alpha)) if ca > 1e-6 else float('inf')
            w_eff = float(min(w_whole, w_strip))
            tol_close = float(.5 * (gap_mm - w_eff))
            tol_across = float(.5 * (obj_l_mm * ca + obj_w_mm * sa))
            aimed = bool(tol_close > 0. and tol_across > 0. and d_close <= tol_close and d_across <= tol_across)
            if self.committed_grasp and pose is None and tol_close > 0. and tol_across > 0.:
                kept = KEEP_ALIGNED_MM if self.aligned else 0.
                beyond = float(d @ u_close) - tol_close + self.further  # overlap of the object and the fixed finger
                aimed = bool(beyond <= (kept if self.further else max(OVERLAP_MM, kept))
                             and -float(d @ u_close) <= tol_close + kept and d_across <= tol_across + kept)
        info = dict(units='mm', pose='measured' if pose is None else 'override', aimed=aimed, size_source=size_source,
                    axis_source=axis_source,
                    open_gap_mm=gap_mm, pad_width_mm=pad_mm,
                    obj_length_mm=obj_l_mm, obj_width_mm=obj_w_mm,
                    angle_deg=None if alpha is None else float(math.degrees(alpha)), w_eff_mm=w_eff,
                    d_mm=dist_mm, d_close_mm=d_close, d_across_mm=d_across,
                    tol_close_mm=tol_close, tol_across_mm=tol_across)
        if alpha is None:
            info['reason'] = 'no_fish_axis'
        return aimed, d, dist_mm, info

    def _plane_law_target(self, q, token_px, target_xy_mm, gate_close, jaw_height, record, response):
        """Resolve table-plane target_xy_mm and mm_per_px from measured q (before any prediction)."""
        aimed = record.get('aimed_by')
        obj = record.get('object')
        mm_per_px = None
        if aimed == 'box_solid' and target_xy_mm is not None:
            phase, target_source = 'box_solid', 'box_solid'
            target_xy = np.asarray(target_xy_mm, np.float64).reshape(2)
        elif aimed == 'column_fish' and target_xy_mm is not None:
            phase, target_source = 'column_fish', 'column_fish'
            target_xy = np.asarray(target_xy_mm, np.float64).reshape(2)
        elif aimed == 'wrist' and obj == 'fish':
            phase = ('wrist_fish_closing' if (gate_close and jaw_height is not None and not self.grasped)
                     else 'wrist_fish_approach')
            exact = None
            if self.wrist_camera is not None and self._wrist_pixel is not None and self.camera is not None:
                exact = self.wrist_camera.cast(q, self._wrist_pixel,
                                               float(self.camera.table_z) + self._object_height_m()[0])
            if exact is not None:
                target_xy = np.asarray(exact[:2], np.float64) * 1000.
                target_source = 'wrist_camera'
                mm_per_px = self.wrist_camera.mm_per_px(q, exact)
            elif isinstance(response, GeometricResponse):
                plane_z = None if self.camera is None else float(self.camera.table_z) + self._object_height_m()[0]
                pt, mm_per_px = response.table_point(q, token_px, plane_z=plane_z)
                if pt is not None and np.isfinite(pt[:2]).all():
                    target_xy = np.asarray(pt[:2], np.float64) * 1000.
                    target_source = 'wrist_geometric'
                else:
                    target_xy, target_source = None, None
            else:
                target_xy, target_source = None, None
        else:
            return None
        return phase, target_source, target_xy, mm_per_px

    def _straight_down(self, q, commands, plane, end_mm=np.zeros(3)):
        """Commands [5, 6] with the same end (+ end_mm) that first move across and then vertically down. With the joints
        interpolated linearly, the gripper was still 9 mm (median; up to 17 mm) beside its goal when it passed the top of
        the object, and in every third descent a finger came down on the object. None: no straight way, or already low."""
        q, end = np.asarray(q, np.float64), np.asarray(commands[-1], np.float64)
        states = np.stack((np.r_[q[:ARM], end[ARM]], end))
        jaws = np.asarray(self.camera.jaw(states), np.float64) * 1000.
        pitch = np.asarray(self.camera.gripper_pitch(states), np.float64)
        if not np.isfinite(jaws).all() or not np.isfinite(pitch).all():
            return None
        goal = jaws[1] + end_mm
        if jaws[0, 2] - goal[2] < STRAIGHT_FROM_MM:
            return None
        turn = np.arctan2(np.sin(pitch[1] - pitch[0]), np.cos(pitch[1] - pitch[0]))
        out = np.asarray(commands, np.float64).copy()
        low = np.full(ARM, -100.) if self.lower is None else np.asarray(self.lower, np.float64)[:ARM]
        high = np.full(ARM, 100.) if self.upper is None else np.asarray(self.upper, np.float64)[:ARM]
        for k, (across, down) in enumerate(zip(ACROSS_FIRST, DOWN_THEN)):
            near = np.r_[q[:ARM] + across * (end - q)[:ARM], end[ARM]]
            here = np.asarray(self.camera.jaw(near[None]), np.float64)[0] * 1000.
            point = np.r_[jaws[0, :2] + across * (goal - jaws[0])[:2], jaws[0, 2] + down * (goal - jaws[0])[2]]
            offset, residual, *_ = self._plane_law_solve(
                dict(plane, q_hat0=near, jaw0_mm=here, pitch0_rad=float(pitch[0])), (point - here)[None], None,
                (low - near[:ARM])[:4], (high - near[:ARM])[:4], pitch_target_rad=float(pitch[0] + across * turn))
            if not np.isfinite(offset).all() or np.linalg.norm(residual[0][:3]) > 3.:
                return None
            out[k, :4], out[k, ROLL] = near[:4] + offset[0][:4], near[ROLL]
        return out

    def withdrawal(self, q):
        """Commands [5, 6] that raise the open gripper vertically by WITHDRAWN_MM, with its pitch unchanged; None if
        there is no such way."""
        q = np.asarray(q, np.float64)
        low = np.full(ARM, -100.) if self.lower is None else np.asarray(self.lower, np.float64)[:ARM]
        high = np.full(ARM, 100.) if self.upper is None else np.asarray(self.upper, np.float64)[:ARM]
        start = np.asarray(self.camera.jaw(q[None]), np.float64)[0] * 1000.
        pitch = float(np.asarray(self.camera.gripper_pitch(q[None]), np.float64).reshape(-1)[0])
        plane = dict(jaw_length_mm=float(self.camera.jaw_length_mm()), pitch0_rad=pitch)
        out, near = np.repeat(q[None], PREFIX, 0), q.copy()
        for k in range(PREFIX):
            here = np.asarray(self.camera.jaw(near[None]), np.float64)[0] * 1000.
            point = start + (0., 0., WITHDRAWN_MM * (k + 1) / PREFIX)
            offset, residual, *_ = self._plane_law_solve(dict(plane, q_hat0=near, jaw0_mm=here), (point - here)[None], None,
                                                         (low - near[:ARM])[:4], (high - near[:ARM])[:4],
                                                         pitch_target_rad=pitch)
            if not np.isfinite(offset).all() or np.linalg.norm(residual[0][:3]) > 3.:
                return None
            near[:4] += offset[0][:4]
            out[k] = near
        return out

    def _shut(self, q, proposal, record, commit):
        """The proposal with the next gripper commands of a closing that is carried through"""
        start = min(float(q[5]), self.shutting) if record.get('closing_continued') else float(q[5])
        floor = 0. if self.lower is None else float(self.lower[5])
        proposal = proposal.copy()
        proposal[:, 5] = np.maximum(start - CLOSING_STEP * np.arange(1, len(proposal) + 1), floor)
        record.update(closing_commands=proposal[:, 5].tolist())
        if commit:
            self.shutting, self.shut_plans = float(proposal[-1, 5]), self.shut_plans + 1
        return proposal

    def _stopped(self, height_mm, above_band_mm, clearance_mm, commit):
        """(whether the last deferred descent was stopped, whether a finger stands on the object) at the present height
        of the gripper, above_band_mm above the closing band; clearance_mm: of each finger, with the object in the
        middle. In the second case the gripper is raised, and the next descent leads the fixed finger down further beside
        the object (DESCENT_SHARE)."""
        if self.descent is None:
            return False, False
        start, planned = self.descent[0], self.descent[0] - self.descent[1]
        stopped = bool(planned <= AT_LIMIT_MM or start - height_mm < DESCENT_SHARE * planned)
        on_object = bool(stopped and planned > AT_LIMIT_MM and above_band_mm > ON_OBJECT_MM
                         and 2. * float(clearance_mm or 0.) - FIXED_FINGER_MM - self.further - FURTHER_MM >= OTHER_FINGER_MM)
        if commit and on_object:
            self.further, self.raise_to, self.aligned = self.further + FURTHER_MM, height_mm + RAISED_MM, False
        return stopped, on_object

    def beside_fixed_finger_mm(self, q, fish_axis, line=None):
        """From the centre of the object to that of the open gripper on the table (mm [2]), when the fixed finger stands
        FIXED_FINGER_MM (and what a descent onto the object has added) beside the object: only the other finger moves,
        and it pushes the object over the whole clearance on the side of the fixed finger. Zero once the gripper is
        hardly wider than the object. line: the
        closing line (unit, from the moving to the fixed finger); by default the one across the axis of the object, in
        the nearer of its two directions at the joint state q [6]."""
        geometry = self.task_geometry or {}
        if geometry.get('grasp_jaw_gap_mm') is None:
            return np.zeros(2)
        # the whole outline: an L- or T-shaped object is wider beside the place where the demonstrations held it
        width = max(float(geometry['grasp_jaw_gap_mm']), float(geometry.get('object_width_mm') or 0.))
        if fish_axis is not None and fish_axis.get('source') == 'any':      # not only as the demonstrations took it
            width = max(width, 1000. * fish_axis['width_m'])
        if line is None:
            line = np.asarray(self.camera.jaw_line(np.asarray(q, np.float64)[None]), np.float64)[0]
            if fish_axis is not None and np.isfinite(line).all():
                across = np.array((-fish_axis['direction'][1], fish_axis['direction'][0]), np.float64)
                line = across if across @ line >= 0. else -across
        if not np.isfinite(line).all():
            return np.zeros(2)
        clearance = .5 * (float(self.camera.jaw_gap_mm(q)) - width)         # of each finger, with the object in the middle
        return -np.asarray(line, np.float64) * (max(0., clearance - FIXED_FINGER_MM) - self.further)

    def _plane_law_setup(self, q, token_px, paths0, target_xy_mm, gate_close, jaw_height, record, response,
                         *, target_info=None, fish_axis=None):
        """Prepare the table-plane law for box_solid, column_fish, and wrist/fish; returns None for wrist/box."""
        if target_info is None:
            target_info = self._plane_law_target(q, token_px, target_xy_mm, gate_close, jaw_height, record, response)
        if target_info is None:
            return None
        phase, target_source, target_xy, mm_per_px = target_info
        self.plane_law_attempts += 1
        if target_xy is None or not np.isfinite(target_xy).all():
            self.plane_law_fallbacks += 1
            return dict(active=False, fallback=True, phase=phase, target_source=target_source,
                        target_xy_mm=None, mm_per_px=mm_per_px, reason='target_point_unavailable',
                        attempts=self.plane_law_attempts, fallbacks=self.plane_law_fallbacks)
        if self.camera is None:
            self.plane_law_fallbacks += 1
            return dict(active=False, fallback=True, phase=phase, target_source=target_source,
                        target_xy_mm=target_xy.tolist(), mm_per_px=mm_per_px, reason='camera_unavailable',
                        attempts=self.plane_law_attempts, fallbacks=self.plane_law_fallbacks)
        q_hat0 = np.asarray(paths0[0, PREFIX], np.float64).reshape(6)
        if not np.isfinite(q_hat0).all():
            self.plane_law_fallbacks += 1
            return dict(active=False, fallback=True, phase=phase, target_source=target_source,
                        target_xy_mm=target_xy.tolist(), mm_per_px=mm_per_px, reason='non_finite',
                        attempts=self.plane_law_attempts, fallbacks=self.plane_law_fallbacks)
        try:
            jaw_len = float(self.camera.jaw_length_mm())
            jw0, pt0, _ = _camera_jaw_pitch_and_jac_mm(self.camera, q_hat0[None], jaw_len, need_jac=False)
            jaw0 = np.asarray(jw0[0], np.float64)
            pit0 = float(pt0[0])
        except Exception:
            jaw0, pit0, jaw_len = None, np.nan, np.nan
        if jaw0 is None or not (np.isfinite(jaw0).all() and np.isfinite(pit0) and np.isfinite(jaw_len) and jaw_len > 0.):
            self.plane_law_fallbacks += 1
            return dict(active=False, fallback=True, phase=phase, target_source=target_source,
                        target_xy_mm=target_xy.tolist(), mm_per_px=mm_per_px, reason='kinematics_unavailable',
                        attempts=self.plane_law_attempts, fallbacks=self.plane_law_fallbacks)
        if self.committed_grasp and phase != 'box_solid':
            target_xy = target_xy + self.beside_fixed_finger_mm(q_hat0, fish_axis)
        return dict(active=True, fallback=False, phase=phase, target_source=target_source,
                    target_xy_mm=target_xy, mm_per_px=mm_per_px, q_hat0=q_hat0,
                    jaw0_mm=jaw0, pitch0_rad=pit0, jaw_length_mm=jaw_len,
                    attempts=self.plane_law_attempts, fallbacks=self.plane_law_fallbacks)

    def _plane_law_solid_avoid(self, q, proposal, plane, roll, plane_lo5, plane_hi5,
                               plane_lo_kind, plane_hi_kind, forecast, admissible,
                               plane_err, sagged, descended, arc, *, wanted_rise_prop=0.0,
                               pitch_target_rad=None, priority_on_bound=False, pitched=None):
        """One-parameter solid-avoidance family (no move table, no hand-set numbers):
        wanted shift from q is (need_xy, wanted_rise + r) for r >= 0, limited to the same
        PLANE_LAW_REACH_MM (100 mm) reach by the existing scaling (direction kept: larger r makes
        the block steeper and shorter; r -> inf is a pure vertical lift from q), solved inside
        physical_limits intersect STEP_SUPPORT_R_J. Takes the SMALLEST r whose block the gate
        admits via bisection between r = 0 and r_max (vertical to within the gate's own path
        resolution). If no r is admitted, returns best_idx=None so nothing new happens."""
        jaw_q = np.asarray(self.camera.jaw(np.asarray(q, np.float64)[None])[0], np.float64) * 1000.
        jaw0 = np.asarray(plane['jaw0_mm'], np.float64)
        delta_prop = jaw0 - jaw_q
        need_xy = np.asarray(plane['target_xy_mm'], np.float64) - jaw_q[:2]
        wanted_rise = float(delta_prop[2]) + float(wanted_rise_prop)
        rmax = float(PLANE_LAW_REACH_MM)

        # Gate's own path resolution in XY mm at the current pose: interpolation_step_position * ||J_xy||.
        step_u = float(getattr(self, '_solid_path_step_units', PATH_INTERPOLATION_STEP_POSITION))
        base_q = np.asarray(proposal[-1], np.float64)
        fd_pts = np.repeat(base_q[None], 5, 0)
        for ji in range(4):
            fd_pts[ji + 1, ji] += 1.0
        fd_jaws = np.asarray(self.camera.jaw(fd_pts), np.float64) * 1000.0
        jac_xy = (fd_jaws[1:, :2] - fd_jaws[0:1, :2]).T
        eps_mm = max(step_u * float(np.max(np.linalg.norm(jac_xy, axis=0))), step_u)

        raw_roll = None if roll is None else np.array([float(roll['guess'])], np.float64)
        roll_cand = (
            np.clip(raw_roll, plane_lo5[ROLL], plane_hi5[ROLL])
            if raw_roll is not None else None
        )

        def move_q_of_r(r_val):
            v = np.array([need_xy[0], need_xy[1], wanted_rise + float(r_val)], np.float64)
            nv = float(np.linalg.norm(v))
            return v * (rmax / nv) if nv > rmax else v

        checks = 0
        fk_total = 0
        lewm_calls = 0

        def eval_r(r_val):
            nonlocal checks, fk_total, lewm_calls
            mq = move_q_of_r(r_val)
            w_xyz = mq - delta_prop
            offset, cand_res, cand_it, fkc, cand_grad, lo_fk, hi_fk = self._plane_law_solve(
                plane, w_xyz[None], roll_cand, plane_lo5[:4], plane_hi5[:4],
                pitch_target_rad=pitch_target_rad, priority_on_bound=priority_on_bound,
            )
            fk_total += int(fkc)
            full_off = np.c_[offset, roll_cand] if roll_cand is not None else offset
            cand = self.candidates(proposal, full_off)
            checks += 1
            if not self._admit_check(admissible, cand[0]):
                return False, cand, full_off, offset, cand_res, cand_it, cand_grad, lo_fk, hi_fk, mq, w_xyz, None
            cand_path = np.asarray(forecast(cand), np.float64)
            lewm_calls += 1
            ok = self._admit_check(admissible, cand[0], cand_path[0, 1:])
            return ok, cand, full_off, offset, cand_res, cand_it, cand_grad, lo_fk, hi_fk, mq, w_xyz, cand_path

        dxy = float(np.linalg.norm(need_xy))
        alpha_max = math.acos(min(0.999999, eps_mm / rmax))
        if dxy <= eps_mm or math.atan2(wanted_rise, dxy) >= alpha_max:
            r_max = max(0.0, rmax - wanted_rise)
            hi_res = eval_r(r_max)
            if not hi_res[0]:
                return dict(best_idx=None, checks=checks, fk_calls=fk_total, lewm_calls=lewm_calls, candidates=checks,
                            r_star_mm=None, r_max_mm=float(r_max), eps_mm=float(eps_mm))
            lo_r, hi_r, best_res = 0.0, r_max, hi_res
            n_steps = 0 if hi_r <= eps_mm else int(math.ceil(math.log2(hi_r / eps_mm)))
            for _ in range(n_steps):
                mid_r = 0.5 * (lo_r + hi_r)
                m_res = eval_r(mid_r)
                if m_res[0]:
                    hi_r, best_res = mid_r, m_res
                else:
                    lo_r = mid_r
            r_star = hi_r
        else:
            alpha_0 = math.atan2(wanted_rise, dxy)
            r_max = max(0.0, dxy * math.tan(alpha_max) - wanted_rise)
            hi_res = eval_r(r_max)
            if not hi_res[0]:
                return dict(best_idx=None, checks=checks, fk_calls=fk_total, lewm_calls=lewm_calls, candidates=checks,
                            r_star_mm=None, r_max_mm=float(r_max), eps_mm=float(eps_mm))
            lo_a, hi_a, best_res = alpha_0, alpha_max, hi_res
            n_steps = max(1, int(math.ceil(math.log2(max(1.0, rmax * (hi_a - lo_a) / eps_mm)))))
            for _ in range(n_steps):
                mid_a = 0.5 * (lo_a + hi_a)
                r_mid = max(0.0, dxy * math.tan(mid_a) - wanted_rise)
                m_res = eval_r(r_mid)
                if m_res[0]:
                    hi_a, best_res = mid_a, m_res
                else:
                    lo_a = mid_a
            r_star = max(0.0, dxy * math.tan(hi_a) - wanted_rise)

        _, cand, full_off, offset, cand_res, cand_it, cand_grad, lo_fk, hi_fk, mq_win, w_win, path = best_res
        if path is None:
            path = np.asarray(forecast(cand), np.float64)
            lewm_calls += 1
        guess = plane_err(path)
        p_cost = np.zeros(len(path)) if pitched is None else pitched(path)
        costs = np.linalg.norm(guess, axis=1) + sagged(path) + descended(path) + arc(path) + p_cost
        ab = self._plane_law_active_bounds(
            offset[0], cand_grad[0],
            None if raw_roll is None else float(raw_roll[0]),
            plane_lo5, plane_hi5, plane_lo_kind, plane_hi_kind, lo_fk, hi_fk,
        )
        return dict(
            best_idx=0,
            checks=checks,
            fk_calls=fk_total,
            lewm_calls=lewm_calls,
            candidates=checks,
            batch=cand,
            path=path,
            guess=guess,
            costs=costs,
            offset=full_off,
            wanted_from_q=mq_win[None],
            wanted_xyz=w_win[None],
            reach_lim=np.array([float(np.linalg.norm(mq_win)) >= rmax - 1e-6]),
            res_mm=cand_res,
            iters=cand_it,
            ab=ab,
            roll_clipped=np.array([bool(raw_roll is not None and abs(float(roll_cand[0]) - float(raw_roll[0])) > 1e-6)]),
            r_star_mm=float(r_star),
            r_max_mm=float(r_max),
            eps_mm=float(eps_mm),
        )

    def _align(self, q, proposal, token_px, forecast, admissible, record, gate_close, commit, response=None,
               target=None, units='px', target_xy_mm=None, lift=False, jaw_height=None, fish_axis=None,
               fish_size_px=None, fish_token_cs=None, lower_to_mm=None):
        """Table-plane CEM search (box_solid, column_fish, wrist/fish in mm via bounded exact-FK NLS inside
        physical_limits intersect LeWM step support r_j) and non-law pixel search for wrist/box (px, MAX_OFFSET)."""
        token_px = np.asarray(token_px, np.float64)
        target = self.target if target is None else np.asarray(target, np.float64)
        record.update(units=units)
        response = self.response if response is None else response
        is_plane_phase = bool(record.get('object') == 'fish' or record.get('aimed_by') == 'box_solid')
        if not is_plane_phase and isinstance(response, GeometricResponse):
            response = response.local(q, token_px)
            if response is None:
                record.update(reason='geometry_unavailable')
                return proposal.copy()
            record.update(local_jacobian_px_per_unit=response.jacobian.tolist())
        roll = None
        if fish_axis is not None:
            scale = 1000.
            around = np.repeat(q[None], 3, 0)
            around[1, ROLL] += FD_STEP
            around[2, ROLL] -= FD_STEP
            lines = self.camera.jaw_line(around)
            if not np.isfinite(lines).all():
                record.update(roll=dict(reason='jaw_line_upright'))
            else:
                axis = fish_axis['direction']
                normal = np.asarray((-axis[1], axis[0]))           # the closing line is across the object along a
                                                                   # normal
                normal = normal if normal @ lines[0] >= 0 else -normal
                turn = float(np.arctan2(lines[0, 0] * normal[1] - lines[0, 1] * normal[0], lines[0] @ normal))
                yaw = np.arctan2(lines[1:, 1], lines[1:, 0])
                rate = float(np.angle(np.exp(1j * (yaw[0] - yaw[1])))) / (2 * FD_STEP)  # rotation of the closing line,
                                                                                        # rad per unit
                guess = (float(np.clip(turn / rate, -self.max_roll_offset, self.max_roll_offset))
                         if abs(rate) > 1e-4 else 0.)
                roll = dict(scale=scale, rate=rate, turn=turn, guess=guess, line=lines[0])

        def close_symmetric_arc(path, state=PREFIX):
            if roll is None:
                return np.zeros(len(path))
            distance = arc_from_across(fish_axis, self.camera.jaw_line(np.asarray(path)[:, state]))
            # a vertical predicted closing line cannot grasp the object: the maximum arc
            return roll['scale'] * np.where(np.isfinite(distance), distance, .25 * np.pi * fish_axis['length_m'])

        def arc(path, state=PREFIX):
            if roll is None:
                return np.zeros(len(path))
            if 'target_units' in roll:
                remaining = (roll['target_units'] - np.asarray(path)[:, state, ROLL]) * roll['rate']
                distance = .5 * fish_axis['length_m'] * np.abs(remaining)
                return roll['scale'] * np.where(np.isfinite(distance), distance, math.pi * fish_axis['length_m'])
            return close_symmetric_arc(path, state)

        def jaw_z_mm(states):
            s = np.asarray(states, np.float64)
            return np.asarray(self.camera.jaw(s.reshape(-1, 6)), np.float64)[:, 2].reshape(s.shape[:-1]) * 1000.

        band_low =(None if (self.task_geometry is None or self.task_geometry.get('closing_band_low_mm') is None)
                    else float(self.task_geometry['closing_band_low_mm']))
        band_high = (None if (self.task_geometry is None or self.task_geometry.get('closing_band_high_mm') is None)
                     else float(self.task_geometry['closing_band_high_mm']))
        has_closing_band = bool(band_low is not None and band_high is not None)
        use_mid_band = bool(self._uses_jaw_mid_band() and self.camera is not None)
        height_mode = 'jaw_midpoint' if use_mid_band else 'legacy_lowest_anchor_no_v5_band'
        has_height_source = bool(use_mid_band or jaw_height is not None)
        # The closing band and the grasp height were measured in the demonstrations with the fingers in contact with the
        # object. The same quantity is evaluated here for the same gripper state: the height of the gripper centre in
        # this arm configuration at the reading of the demonstrated grasp. The fixed finger determines the grasp height,
        # not the present opening (an open gripper is 3.4-6.1 mm higher in the same arm configuration, which placed the
        # upper end of the band below the table for a completely open gripper). The position in the table plane refers
        # to the present opening (the object lies in the open gap).
        held_reading = (float(self.task_geometry['grasp_jaw_reading'])
                        if use_mid_band and self.task_geometry.get('grasp_jaw_reading') is not None else None)
        height_jaw_state = 'held_reading' if held_reading is not None else 'present_opening'
        # Whether the gripper has reached the grasp height is decided with the quantity used by the table constraint:
        # the smallest clearance of the gripper above the table in its present state, compared with the largest such
        # clearance at which the demonstrations closed (same function, same present state). The grasp height above
        # remains the target of the descent; it cannot serve as the criterion: with the moving finger below, the open
        # fingertip reaches the table before the grasp point reaches its height.
        if use_mid_band and jaw_height is not None:
            if self.task_geometry.get('v4_closing_band_high_mm') is None:
                raise ValueError('task_geometry lacks v4_closing_band_high_mm (highest lowest-clearance of the '
                                 'demonstrated closing frames)')
            clearance_high = float(self.task_geometry['v4_closing_band_high_mm'])
        else:
            clearance_high = None

        def grasp_z_mm(states):
            s = np.array(states, np.float64)
            if held_reading is not None:
                s[..., 5] = held_reading
            return jaw_z_mm(s)

        def measured_close_height_mm(q_vec):
            if use_mid_band:
                return float(grasp_z_mm(q_vec) - float(self.camera.table_z) * 1000.)
            return float(np.asarray(jaw_height(np.asarray(q_vec, np.float64)[None]), np.float64).reshape(-1)[0])

        # The deferral of closing is decided from the measured q BEFORE prediction and search, so that every scored
        # candidate (paths[0], plane_err, close_heights, descended, h0_close, selector) uses the gripper command that is
        # sent.
        pre_target = (self._plane_law_target(q, token_px, target_xy_mm, gate_close, jaw_height, record, response)
                      if is_plane_phase else None)
        pre_plane_ok = bool(pre_target is not None and pre_target[2] is not None
                            and np.isfinite(pre_target[2]).all() and self.camera is not None)
        close_gate_info = None
        if pre_plane_ok:
            aimed, close_px, close_cost, close_gate_info = self._close_gate_check(
                q, pre_target[2], pre_target[3], fish_size_px, fish_token_cs, fish_axis)
        elif pre_target is not None:
            close_px = np.zeros(2, np.float64)
            close_cost = float('inf')
            aimed = False
            close_gate_info = dict(units='mm', aimed=False,
                                   reason='camera_unavailable' if pre_target[2] is not None else 'target_point_unavailable')
        else:
            close_px = None
            close_cost = None
            aimed = True
        near_fish = self._is_near_fish(record, dist_mm=close_cost)
        shutting = bool(record.get('closing_continued') and record.get('object') == 'fish')
        aimed = bool(aimed or shutting)         # the closing gripper has no clearance left around the object
        if self.raise_to is not None and pre_plane_ok and has_height_source and record.get('object') == 'fish':
            raised = measured_close_height_mm(q) >= self.raise_to
            aimed = bool(aimed and raised)
            if commit and raised:
                self.raise_to = None
        if commit:
            over = bool(pre_plane_ok and record.get('object') == 'fish' and close_cost <= OVER_OBJECT_MM
                        and record.get('closing_commands') is None)
            self.waiting = self.waiting + int(not gate_close) if over else 0
            self.aligned = bool(pre_plane_ok and aimed and record.get('object') == 'fish')
            self.way_unknown = self.way_unknown + 1 if near_fish and pre_plane_ok and fish_axis is None else 0
        pre_aimed_over_fish = bool(pre_plane_ok and aimed and has_height_source
                                   and not lift and not self.grasped and near_fish)
        pre_use_descend = bool(pre_aimed_over_fish and has_closing_band)
        measured_close_height = None if not pre_use_descend else measured_close_height_mm(q)
        if pre_use_descend and clearance_high is not None:
            gate_quantity, gate_high = 'table_clearance_present', clearance_high
            gate_height = float(np.asarray(jaw_height(np.asarray(q, np.float64)[None]), np.float64).reshape(-1)[0])
            if self.committed_grasp:
                on_table = measured_close_height - gate_height      # height of the grasp point when the gripper touches it
                gate_high = min(gate_high, CLOSE_BELOW_MM[1])
                band_low, band_high = (min(v, on_table + limit) for v, limit in zip((band_low, band_high), CLOSE_BELOW_MM))
        else:
            gate_quantity, gate_high, gate_height = 'close_height', band_high, measured_close_height
        high = bool(aimed and gate_height is not None and gate_high is not None and gate_height > gate_high)
        stalled = on_object = False
        if self.committed_grasp and high and gate_close and not shutting:
            stalled, on_object = self._stopped(measured_close_height, gate_height - gate_high,
                                               (close_gate_info or {}).get('tol_close_mm'), commit)
        high, aimed = high and not stalled and not shutting, aimed and not on_object
        if commit:
            self.descent = None
        deferred = bool(gate_close and (not aimed or high))
        record.update(descent_onto_object=on_object, fixed_finger_further_mm=self.further)
        if deferred:
            proposal = proposal.copy()
            proposal[:, 5] = float(q[5])
        elif gate_close and self.committed_grasp and record.get('object') == 'fish':
            proposal = self._shut(q, proposal, record, commit)
        commands = [proposal[None].copy()]
        paths = [np.asarray(forecast(commands[0]), np.float64)]
        plane = (self._plane_law_setup(q, token_px, paths[0], target_xy_mm, gate_close, jaw_height, record, response,
                                       target_info=pre_target, fish_axis=fish_axis)
                 if is_plane_phase else None)
        plane_active = bool(plane is not None and plane['active'])
        plane_fallback = bool(plane is not None and plane['fallback'])
        if plane_fallback and pre_plane_ok:
            close_px = np.zeros(2, np.float64)
            close_cost = float('inf')
            aimed = False
            close_gate_info = dict(units='mm', aimed=False, reason=plane['reason'])
            measured_close_height = None
            high = False
            if gate_close and not deferred:
                deferred = True
                proposal = proposal.copy()
                proposal[:, 5] = float(q[5])
                commands = [proposal[None].copy()]
                paths = [np.asarray(forecast(commands[0]), np.float64)]

        def plane_err(path, state=PREFIX):
            jaws = np.asarray(self.camera.jaw(np.asarray(path)[:, state]), np.float64)[:, :2] * 1000.
            return plane['target_xy_mm'][None] - jaws

        predicted = ([plane_err(paths[0])] if plane_active else
                     [np.zeros((1, 2), np.float64)] if plane_fallback else
                     [self.predicted_offset(q, token_px, paths[0], response)])
        offsets = [np.zeros((1, len(SEARCH_JOINTS) + (roll is not None)))]
        carry_height_source = None
        if lift and plane_active:
            actor_z_mm = float(jaw_z_mm(proposal[PREFIX - 1]))
            ov_cl = (None if self.task_geometry is None
                     else self.task_geometry.get('container_over_opening_min_clearance_mm'))
            if lower_to_mm is not None:
                commanded = float(self.camera.table_z) * 1000. + float(lower_to_mm)
                carry_height_source = 'task_geometry.let_go_jaw_mid_clearance_mm'
            elif (ov_cl is not None and np.isfinite(float(ov_cl)) and float(ov_cl) > 0.
                    and self.camera is not None):
                carry_z_mm = float(self.camera.table_z) * 1000. + float(ov_cl)
                commanded = max(actor_z_mm, carry_z_mm)
                carry_height_source = 'task_geometry.container_over_opening_min_clearance_mm'
            else:
                commanded = actor_z_mm
                carry_height_source = 'legacy_actor_height_no_over_opening'
        else:
            commanded = None
        obj_h_m, obj_h_source = self._object_height_m()
        # Over an aimed open object, 5 joints solve 5 demonstrated coordinates:
        # position (XY), turn (roll), grasp-point height (jaw_mid), and grasp pitch (grasp_pitch_rad).
        aimed_over_fish = bool(plane_active and aimed and has_height_source
                               and not lift and not self.grasped and near_fish)
        use_descend = bool(aimed_over_fish and has_closing_band)
        # Before the gripper is aligned above the object it must not touch it. The Actor learned this height from the
        # fish; a reference with the approach height of the demonstrations sets it for the whole approach.
        came_down_from = ((self.task_geometry or {}).get('approach_jaw_mid_clearance_mm')
                          if use_mid_band and record.get('object') == 'fish' else None)
        use_approach_floor = bool(plane_active and not aimed_over_fish and has_height_source and has_closing_band
                                  and not lift and not self.grasped and (near_fish or came_down_from is not None))
        approach_floor_mm = band_low if came_down_from is None else float(came_down_from)
        if use_approach_floor and self.raise_to is not None:
            approach_floor_mm = max(approach_floor_mm, self.raise_to)
        grasp_family_rec = None
        gf_pitch_rad = None
        open_fish_aim = bool(plane_active and not lift and not self.grasped
                             and record.get('object') == 'fish' and fish_axis is not None
                             and self.camera is not None)
        if open_fish_aim and self.clearance_gate is not None:
            gf_q5_open = (float(proposal[-1, 5]) if float(proposal[-1, 5]) >= self.open_grip else
                          (float(q[5]) if float(q[5]) >= self.open_grip else
                           opens_to((self.task_geometry or {}).get('grasp_jaw_reading'))))
            gf_q, _, gf_pr, grasp_family_rec = select_grasp_family(
                object_xy_mm=plane['target_xy_mm'],
                object_axis=fish_axis['direction'],
                box_solid=self.box_solid,
                gate=self.clearance_gate,
                camera=self.camera,
                q_measured=q,
                task_geometry=self.task_geometry,
                lower=self.lower,
                upper=self.upper,
                q5_open=gf_q5_open,
            )
            if gf_q is not None:
                gf_pitch_rad = float(gf_pr)
                if roll is not None:
                    target_roll_u = float(gf_q[ROLL])
                    roll = dict(
                        roll,
                        target_units=target_roll_u,
                        turn=float((target_roll_u - q[ROLL]) * roll['rate']),
                        guess=float(np.clip(target_roll_u - proposal[-1, ROLL],
                                            -self.max_roll_offset, self.max_roll_offset)),
                    )
        elif open_fish_aim:
            grasp_family_rec = dict(
                grasp_family='legacy', branch=None, pitch_deg=None, d_pitch_deg=None,
                travel=None, near_admitted=False, flip_admitted=False,
                reason='no clearance gate',
            )
        grasp_pitch_rad = self._grasp_pitch_rad()
        if gf_pitch_rad is not None:
            use_grasp_pitch = True
            pitch_target_rad = gf_pitch_rad
            pitch_mode = 'admitted_grasp_family'
        else:
            use_grasp_pitch = bool(use_descend and grasp_pitch_rad is not None and self.camera is not None)
            pitch_target_rad = grasp_pitch_rad if use_grasp_pitch else None
            pitch_mode = 'demonstrated_grasp_pitch' if use_grasp_pitch else 'legacy_hold_actor_pitch_no_v5_pitch'

        def close_heights(path):
            if use_mid_band:
                return (grasp_z_mm(np.asarray(path)[:, PREFIX]) - float(self.camera.table_z) * 1000.).reshape(-1)
            return np.asarray(jaw_height(np.asarray(path)[:, PREFIX]), np.float64).reshape(-1)

        def descended(path):
            if use_descend:
                height = close_heights(path)
                return np.maximum(height - band_high, 0.) + np.maximum(band_low - height, 0.)
            if use_approach_floor:
                height = close_heights(path)
                return np.maximum(approach_floor_mm - height, 0.)
            return np.zeros(len(path))

        def pitched(path):
            if not use_grasp_pitch:
                return np.zeros(len(path))
            pt = np.asarray(self.camera.gripper_pitch(np.asarray(path)[:, PREFIX]), np.float64)
            dp = pt - pitch_target_rad
            return float(plane['jaw_length_mm']) * np.abs(np.arctan2(np.sin(dp), np.cos(dp)))

        def sagged(path):
            if commanded is None:
                return np.zeros(len(path))
            ends = jaw_z_mm(path[:, PREFIX])
            short = SAG_WEIGHT * np.maximum(commanded - SAG_SLACK_MM - ends, 0.)
            return short if lower_to_mm is None else short + np.maximum(ends - commanded, 0.)

        need = (plane['target_xy_mm'] - plane['jaw0_mm'][:2] if plane_active else
                np.zeros(2, np.float64) if plane_fallback else target - predicted[0][0])
        mean, spread = need.copy(), np.maximum(np.abs(need) / 2., 4.)
        if commanded is not None:
            rise = commanded - float(jaw_z_mm(paths[0][0, PREFIX]))         # the sag predicted by the LeWM
            mean, spread = np.r_[mean, rise], np.r_[spread, max(abs(rise) / 2., 2.)]
        approach_floor_rise = 0.
        target_height_mm = None
        if use_descend:
            if use_mid_band and self.task_geometry.get('grasp_jaw_mid_clearance_mm') is not None:
                t_h = float(self.task_geometry['grasp_jaw_mid_clearance_mm'])
                target_height_mm = t_h if band_low <= t_h <= band_high else .5 * (band_low + band_high)
            else:
                target_height_mm = .5 * (band_low + band_high)
            h0_close = float(close_heights(paths[0])[0])
            rise = 0. if band_low <= h0_close <= band_high else target_height_mm - h0_close
            mean, spread = np.r_[mean, rise], np.r_[spread, max(abs(rise) / 2., 2.)]
        elif use_approach_floor:
            h0_approach = float(close_heights(paths[0])[0])
            approach_floor_rise = max(approach_floor_mm - h0_approach, 0.)
        if roll is not None:                                                    # the roll itself, last
            mean, spread = np.r_[mean, roll['guess']], np.r_[spread, max(abs(roll['guess']) / 2., 2.)]
        if plane_active:
            plane_lo5, plane_hi5, plane_lo_kind, plane_hi_kind = self._plane_law_box(q, proposal, roll)
            if roll is not None:
                roll = dict(roll, guess=float(np.clip(roll['guess'], plane_lo5[ROLL], plane_hi5[ROLL])))
                mean[-1] = roll['guess']
                spread[-1] = max(abs(roll['guess']) / 2., 2.)
        plane_need_rhs = (mean[:-1] if roll is not None else mean).copy() if plane_active else None
        plane_wanted = [np.zeros((1, len(plane_need_rhs)))] if plane_active else None
        plane_reach_lim = [np.zeros(1, np.bool_)] if plane_active else None
        plane_res_mm = [np.zeros((1, 4), np.float64)] if plane_active else None
        plane_iters = [np.zeros(1, np.int32)] if plane_active else None
        plane_active_bounds = [{}] if plane_active else None
        plane_roll_clipped = [np.zeros(1, np.bool_)] if plane_active else None
        plane_fk_calls = 0
        plane_cand_total = 0
        plane_cand_any_bound = 0
        plane_cand_by_joint = [[0, 0, 0] for _ in range(ARM)]
        rounds = []
        for _ in range(0 if plane_fallback else ITERATIONS):
            wanted = np.concatenate((mean[None], mean + spread * self.rng.standard_normal((POPULATION - 1, len(mean)))))
            main = wanted[:, :-1] if roll is not None else wanted
            if plane_active:
                norm_m = np.linalg.norm(main, axis=1)
                over_m = norm_m > PLANE_LAW_REACH_MM
                if over_m.any():
                    main = main.copy()
                    main[over_m] *= (PLANE_LAW_REACH_MM / norm_m[over_m])[:, None]
                    if roll is not None:
                        wanted = wanted.copy()
                        wanted[:, :-1] = main
                    else:
                        wanted = main
                plane_reach_lim.append(over_m)
                raw_roll = (np.clip(wanted[:, -1], -self.max_roll_offset, self.max_roll_offset)
                            if roll is not None else None)
                roll_cand = (np.clip(raw_roll, plane_lo5[ROLL], plane_hi5[ROLL])
                             if raw_roll is not None else None)
                if main.shape[1] == 3:
                    rise_vec = main[:, 2]
                elif use_approach_floor and approach_floor_rise > 0.:
                    rise_vec = np.full(len(main), approach_floor_rise, np.float64)
                else:
                    rise_vec = np.zeros(len(main), np.float64)
                wanted_xyz = np.c_[main[:, :2], rise_vec]
                offset, cand_res, cand_it, fkc, cand_grad, lo_fk, hi_fk = self._plane_law_solve(
                    plane, wanted_xyz, roll_cand, plane_lo5[:4], plane_hi5[:4],
                    pitch_target_rad=pitch_target_rad, priority_on_bound=use_grasp_pitch)
                plane_wanted.append(main)
                plane_res_mm.append(cand_res)
                plane_iters.append(cand_it)
                plane_roll_clipped.append(
                    np.zeros(len(offset), np.bool_) if raw_roll is None
                    else (np.abs(roll_cand - raw_roll) > 1e-6)
                )
                plane_fk_calls += fkc
                plane_cand_total += len(offset)
                for ci in range(len(offset)):
                    ab = self._plane_law_active_bounds(
                        offset[ci], cand_grad[ci], None if raw_roll is None else float(raw_roll[ci]),
                        plane_lo5, plane_hi5, plane_lo_kind, plane_hi_kind, lo_fk, hi_fk)
                    plane_active_bounds.append(ab)
                    if ab:
                        plane_cand_any_bound += 1
                        for jn, jk in ab.items():
                            ji = ARM_JOINT_NAMES.index(jn)
                            plane_cand_by_joint[ji][0 if jk == 'phys' else (1 if jk == 'support' else 2)] += 1
                plane_roll_cand = roll_cand
            else:
                offset = np.clip(response.offset(main), -MAX_OFFSET, MAX_OFFSET)
                plane_roll_cand = None
            if roll is not None:
                offset = np.c_[offset, plane_roll_cand if plane_roll_cand is not None else
                               np.clip(wanted[:, -1], -self.max_roll_offset, self.max_roll_offset)]
            batch = self.candidates(proposal, offset)
            path = np.asarray(forecast(batch), np.float64)
            guess = plane_err(path) if plane_active else self.predicted_offset(q, token_px, path, response)
            aim_cost = np.linalg.norm(guess, axis=1) if plane_active else np.linalg.norm(guess - target, axis=1)
            cost = aim_cost + sagged(path) + descended(path) + arc(path) + pitched(path)
            keep = np.argsort(cost, kind='stable')[:ELITES]
            mean, spread = wanted[keep].mean(0), np.maximum(wanted[keep].std(0), 1.)
            commands.append(batch)
            paths.append(path)
            predicted.append(guess)
            offsets.append(offset)
            finite = np.isfinite(cost)
            rounds.append(dict(best_px=float(cost[finite].min()) if finite.any() else None,
                               elite_mean_px=float(cost[keep][finite[keep]].mean()) if finite[keep].any() else None))
        commands, predicted, offsets = np.concatenate(commands), np.concatenate(predicted), np.concatenate(offsets)
        paths = np.concatenate(paths)
        aim_costs = (np.linalg.norm(predicted, axis=1) if (plane_active or plane_fallback) else
                     np.linalg.norm(predicted - target, axis=1))
        costs = aim_costs + sagged(paths) + descended(paths) + arc(paths) + pitched(paths)
        nominal_rise = (
            float(plane_need_rhs[2]) if (plane_active and len(plane_need_rhs) == 3) else
            (float(approach_floor_rise) if (plane_active and use_approach_floor and approach_floor_rise > 0.) else 0.0)
        )
        if plane_active:
            self._last_plane_context = dict(
                target_xy_mm=np.asarray(plane['target_xy_mm'], np.float64).copy(),
                jaw_length_mm=float(plane['jaw_length_mm']),
                roll=None if roll is None else dict(roll),
                wanted_rise_prop=float(nominal_rise),
                pitch_target_rad=pitch_target_rad,
                priority_on_bound=bool(use_grasp_pitch),
            )
        chosen, checked = 0, 0
        any_refused = False
        for index in np.argsort(costs, kind='stable')[:RANKED_CHECKS]:
            if costs[index] >= costs[0] - 1e-9:
                break
            checked += 1
            if self._admit_check(admissible, commands[index], paths[index, 1:]):
                chosen = int(index)
                break
            any_refused = True
        chosen_admitted = (chosen != 0) or self._admit_check(admissible, commands[0], paths[0, 1:])
        solid_avoid_note = None
        solid_avoid_lewm = 0
        if plane_active and (any_refused or not chosen_admitted):
            sa = self._plane_law_solid_avoid(
                q, proposal, plane, roll, plane_lo5, plane_hi5, plane_lo_kind, plane_hi_kind,
                forecast, admissible, plane_err, sagged, descended, arc,
                wanted_rise_prop=nominal_rise, pitch_target_rad=pitch_target_rad,
                priority_on_bound=use_grasp_pitch, pitched=pitched,
            )
            b_idx = sa['best_idx']
            solid_avoid_lewm = int(sa.get('lewm_calls', 1 if b_idx is not None else 0))
            plane_fk_calls += sa['fk_calls']
            checked += sa['checks']
            took = bool(b_idx is not None and (not chosen_admitted or sa['costs'][b_idx] < costs[chosen] - 1e-9))
            if took:
                new_idx = len(commands)
                commands = np.concatenate((commands, sa['batch'][b_idx:b_idx + 1]))
                paths = np.concatenate((paths, sa['path'][b_idx:b_idx + 1]))
                predicted = np.concatenate((predicted, sa['guess'][b_idx:b_idx + 1]))
                offsets = np.concatenate((offsets, sa['offset'][b_idx:b_idx + 1]))
                costs = np.concatenate((costs, sa['costs'][b_idx:b_idx + 1]))
                w_sel = sa['wanted_from_q'][b_idx]
                w_fit = w_sel[:plane_wanted[0].shape[1]] if plane_wanted[0].shape[1] < 3 else w_sel
                plane_wanted.append(w_fit[None])
                plane_reach_lim.append(sa['reach_lim'][b_idx:b_idx + 1])
                plane_res_mm.append(sa['res_mm'][b_idx:b_idx + 1])
                plane_iters.append(sa['iters'][b_idx:b_idx + 1])
                plane_active_bounds.append(sa['ab'])
                plane_roll_clipped.append(sa['roll_clipped'])
                chosen = new_idx
            solid_avoid_note = dict(
                triggered=True,
                checks=sa['checks'],
                r_star_mm=sa['r_star_mm'],
                r_max_mm=sa['r_max_mm'],
                eps_mm=sa['eps_mm'],
                selected=took,
                wanted_shift_from_q_mm=None if not took else sa['wanted_from_q'][b_idx].tolist(),
                wanted_shift_xyz_mm=None if not took else sa['wanted_xyz'][b_idx].tolist(),
            )
        straight, straight_calls = None, 0
        if self.committed_grasp and use_descend and high:
            straight = self._straight_down(q, commands[chosen], plane)
            if straight is not None:
                # the LeWM predicts by how much the arm lags behind these commands: they are corrected for the same end
                path = np.asarray(forecast(straight[None]), np.float64)
                ends = np.asarray(self.camera.jaw(np.stack((paths[chosen, PREFIX], path[0, PREFIX]))), np.float64) * 1000.
                again = self._straight_down(q, commands[chosen], plane, ends[0] - ends[1])
                straight_calls = 1
                if again is not None:
                    straight, path, straight_calls = again, np.asarray(forecast(again[None]), np.float64), 2
                if self._admit_check(admissible, straight, path[0, 1:]):
                    commands[chosen], paths[chosen] = straight, path[0]
                else:
                    straight = None
        selected = commands[chosen].copy()
        forecast_close_height = None if not use_descend else float(close_heights(paths[chosen:chosen + 1])[0])
        if commit and use_descend and high and gate_close:
            self.descent = (measured_close_height, forecast_close_height)
        close_arc = float(close_symmetric_arc(paths[chosen:chosen + 1], PREFIX)[0])
        if not plane_active and not plane_fallback:
            close_px = self.predicted_offset(q, token_px, paths[chosen:chosen + 1], response, state=PREFIX)[0]
            close_cost = float(np.linalg.norm(close_px - target))
        record.update(
            searched=True, reason=None if chosen else ('no_gain' if checked == 0 else 'not_admitted'),
            selected_is_actor=chosen == 0, close_deferred=deferred,
            lewm_calls=1 + (0 if plane_fallback else ITERATIONS) + solid_avoid_lewm + straight_calls,
            straight_descent=straight is not None, candidates=int(len(costs)), admission_checks=checked,
            token_px=token_px.tolist(), proposal_predicted_px=predicted[0].tolist(), proposal_cost_px=float(costs[0]),
            selected_predicted_px=predicted[chosen].tolist(), selected_cost_px=float(costs[chosen]),
            close_check_px=close_px.tolist(), close_check_cost_px=close_cost,
            best_cost_px=float(costs.min()), offset=offsets[chosen].tolist(), rounds=rounds)
        if gate_close and close_gate_info is not None:
            record['close_gate'] = close_gate_info
        if solid_avoid_note is not None:
            record['solid_avoid'] = solid_avoid_note
        if grasp_family_rec is not None:
            record['grasp_family'] = grasp_family_rec
        if use_descend:
            record.update(descend=dict(section='aimed-closing-band', active=True, aimed=True,
                                       closing=bool(gate_close),
                                       height_mode=height_mode,
                                       height_jaw_state=height_jaw_state,
                                       present_opening_height_mm=(
                                           float(jaw_z_mm(q) - float(self.camera.table_z) * 1000.)
                                           if use_mid_band else None),
                                       pitch_mode=pitch_mode,
                                       target_height_mm=target_height_mm,
                                       closing_band_low_mm=band_low, closing_band_high_mm=band_high,
                                       close_high_mm=gate_high, gate_quantity=gate_quantity,
                                       gate_height_mm=gate_height,
                                       held_back_high=bool(high and deferred), stalled=stalled,
                                       measured_close_height_mm=measured_close_height,
                                       proposal_close_height_mm=float(close_heights(paths[:1])[0]),
                                       selected_close_height_mm=forecast_close_height,
                                       grasp_pitch_target_deg=(None if pitch_target_rad is None else round(math.degrees(pitch_target_rad), 2))))
        elif aimed_over_fish and not has_closing_band:
            record.update(descend=dict(section='aimed-closing-band', active=False,
                                       reason='no_closing_band', aimed=True, closing=bool(gate_close)))
        elif use_approach_floor:
            record.update(approach_height_floor=dict(closing_band_low_mm=band_low,
                                                     proposal_height_mm=float(close_heights(paths[:1])[0]),
                                                     selected_height_mm=float(close_heights(paths[chosen:chosen + 1])[0]),
                                                     floor_rise_mm=float(approach_floor_rise)))
        if roll is not None:
            ahead = self.camera.jaw_line(paths[[0, chosen], PREFIX])
            axis_source = str(fish_axis.get('source') or 'column')
            record.update(roll=dict(
                axis_source=axis_source,
                source=(f'the {axis_source} picture\'s fish and the forward-kinematics jaw line, on the table'),
                fish_direction=np.asarray(fish_axis['direction']).tolist(), fish_length_mm=fish_axis['length_m'] * 1e3,
                jaw_line=roll['line'].tolist(), scale_per_m=roll['scale'], units=units,
                rate_rad_per_unit=roll['rate'], turn_rad=roll['turn'], guess_units=roll['guess'],
                across_deg_now=float(across_deg(fish_axis, roll['line'][None])[0]),
                across_deg_proposal=float(across_deg(fish_axis, ahead[:1])[0]),
                across_deg_selected=float(across_deg(fish_axis, ahead[1:])[0]),
                proposal_arc=float(arc(paths[:1])[0]), selected_arc=float(arc(paths[chosen:chosen + 1])[0]),
                close_arc=close_arc, offset_units=float(offsets[chosen][-1]),
                target_units=roll.get('target_units'),
                max_offset_units=self.max_roll_offset))
        if plane_active and record.get('aimed_by') in ('box_solid', 'column_fish'):
            record.update(proposal_height_mm=float(jaw_z_mm(paths[0][PREFIX])),
                          selected_height_mm=float(jaw_z_mm(paths[chosen][PREFIX])))
        if commanded is not None:
            record.update(commanded_height_mm=commanded, carry_height_source=carry_height_source,
                          sag_weight=SAG_WEIGHT,
                          proposal_shortfall_mm=max(commanded - float(jaw_z_mm(paths[0][PREFIX])), 0.),
                          selected_shortfall_mm=max(commanded - float(jaw_z_mm(paths[chosen][PREFIX])), 0.))
        if plane_fallback:
            record.update(
                searched=False, reason=plane['reason'], lewm_calls=1,
                plane_law=dict(
                    active=False, fallback=True, phase=plane['phase'],
                    target_source=plane['target_source'], target_xy_mm=plane['target_xy_mm'],
                    reason=plane['reason'],
                    attempts=plane['attempts'], fallbacks=plane['fallbacks'],
                    reach_mm=float(PLANE_LAW_REACH_MM), reach_limited=False,
                    wanted_shift=None, roll_offset_units=0.,
                    residuals_mm=None, residual_norm_mm=None,
                    active_bounds={}, bound_by='none',
                    block_step_units=(selected[-1, :ARM] - np.asarray(q, np.float64)[:ARM]).tolist(),
                    step_support_units=STEP_SUPPORT_R_J.tolist(),
                    solver_iters=0, solver_fk_calls=0, cand_active_bounds=None,
                    forecast_delta_height_mm=0., forecast_delta_pitch_deg=0.,
                    forecast_delta_xy_mm=[0., 0.], forecast_delta_horiz_mm=0.,
                ),
            )
        elif plane_active:
            all_wanted = np.concatenate(plane_wanted)
            all_reach_lim = np.concatenate(plane_reach_lim)
            all_res = np.concatenate(plane_res_mm)
            all_iters = np.concatenate(plane_iters)
            all_roll_clipped = np.concatenate(plane_roll_clipped)
            sel_wanted = all_wanted[chosen]
            sel_res = np.asarray(all_res[chosen], np.float64)
            gave_way = []
            if float(np.linalg.norm(sel_res[:2])) > PLANE_LAW_STOP_MM:
                gave_way.append('position')
            if bool(all_roll_clipped[chosen]):
                gave_way.append('turn')
            if abs(float(sel_res[2])) > PLANE_LAW_STOP_MM:
                gave_way.append('height')
            if abs(float(sel_res[3])) > PLANE_LAW_STOP_MM:
                gave_way.append('pitch')
            sel_ab = dict(plane_active_bounds[chosen])
            sel_bound = self._summarize_bound_by(sel_ab)
            sel_roll = float(offsets[chosen, ROLL]) if roll is not None else 0.
            q_hat_sel = paths[chosen, PREFIX]
            jw_sel, pt_sel, _ = _camera_jaw_pitch_and_jac_mm(
                self.camera, q_hat_sel[None], float(plane['jaw_length_mm']), need_jac=False)
            jaw_sel = np.asarray(jw_sel[0], np.float64)
            pit_sel = float(pt_sel[0])
            prop_err_xy = plane['target_xy_mm'] - plane['jaw0_mm'][:2]
            sel_err_xy = plane['target_xy_mm'] - jaw_sel[:2]
            dxy_hat = jaw_sel[:2] - plane['jaw0_mm'][:2]
            dh_hat = float(jaw_sel[2] - plane['jaw0_mm'][2])
            dp_hat_deg = float(np.degrees(math.atan2(math.sin(pit_sel - plane['pitch0_rad']),
                                                     math.cos(pit_sel - plane['pitch0_rad']))))
            cand_ab_summary = dict(
                total=int(plane_cand_total),
                any=int(plane_cand_any_bound),
                by_joint={ARM_JOINT_NAMES[j]: dict(phys=c[0], support=c[1], both=c[2])
                          for j, c in enumerate(plane_cand_by_joint) if sum(c) > 0},
            )
            record.update(plane_law=dict(
                active=True, fallback=False, phase=plane['phase'],
                target_source=plane['target_source'], target_xy_mm=plane['target_xy_mm'].tolist(),
                reason=None, jaw_length_mm=float(plane['jaw_length_mm']),
                attempts=plane['attempts'], fallbacks=plane['fallbacks'],
                proposal_error_xy_mm=prop_err_xy.tolist(),
                proposal_error_mm=float(np.linalg.norm(prop_err_xy)),
                selected_error_xy_mm=sel_err_xy.tolist(),
                selected_error_mm=float(np.linalg.norm(sel_err_xy)),
                reach_mm=float(PLANE_LAW_REACH_MM), reach_limited=bool(all_reach_lim[chosen]),
                wanted_shift=sel_wanted.tolist(), roll_offset_units=sel_roll,
                residuals_mm=sel_res.tolist(),
                residual_norm_mm=float(np.linalg.norm(sel_res)),
                active_bounds=sel_ab, bound_by=sel_bound,
                block_step_units=(selected[-1, :ARM] - np.asarray(q, np.float64)[:ARM]).tolist(),
                step_support_units=STEP_SUPPORT_R_J.tolist(),
                solver_iters=int(all_iters[chosen]),
                solver_fk_calls=int(plane_fk_calls),
                cand_active_bounds=cand_ab_summary,
                forecast_delta_height_mm=dh_hat,
                forecast_delta_pitch_deg=dp_hat_deg,
                forecast_delta_xy_mm=dxy_hat.tolist(),
                forecast_delta_horiz_mm=float(np.linalg.norm(dxy_hat)),
                height_mode=height_mode,
                object_height_mm=round(obj_h_m * 1000., 2),
                object_height_source=obj_h_source,
                pitch_mode=pitch_mode,
                pitch_target_deg=round(math.degrees(plane['pitch0_rad'] if pitch_target_rad is None else pitch_target_rad), 2),
                proposal_pitch_deg=round(math.degrees(plane['pitch0_rad']), 2),
                selected_pitch_deg=round(math.degrees(pit_sel), 2),
                gave_way=gave_way,
                priority_order=['position', 'turn', 'height', 'pitch'],
            ))
        return selected

    def _admit(self, q, proposal, selected, admissible, record, *, forecast=None):
        """The selection if the safety check admits it (commands and prediction), otherwise the admissible candidate
        closest to the Actor's proposal, otherwise holding the measured configuration (all 6 joints if holding with a
        gripper motion is rejected)."""
        def check(cand):
            if not self._admit_check(admissible, cand):
                return False
            if forecast is None or is_stationary_block(q, cand, step_position=self._solid_path_step_units):
                return True
            pred = np.asarray(forecast(cand[None]), np.float64)
            return self._admit_check(admissible, cand, pred[0, 1:])

        if check(selected):
            record.update(admission='selected')
            return selected
        offsets = self.rng.uniform(-1., 1., (ADMISSION_SAMPLES, len(SEARCH_JOINTS))) * MAX_OFFSET
        offsets = offsets[np.argsort(np.linalg.norm(offsets / MAX_OFFSET, axis=1), kind='stable')]
        for index, candidate in enumerate(self.candidates(proposal, offsets)):
            if check(candidate):
                record.update(admission='nearest_admissible', admission_offset=offsets[index].tolist(),
                              admission_tries=index + 1, selected_is_actor=False, close_deferred=False)
                return candidate
        hold = np.repeat(q[None], 5, 0)
        hold[:, 5] = proposal[:, 5]
        if check(hold):
            record.update(admission='hold', admission_tries=len(offsets) + 1, selected_is_actor=False,
                          close_deferred=False)
            return hold
        if self.box_solid is not None:
            pure_hold = np.repeat(q[None], 5, 0)
            if self._admit_check(admissible, pure_hold):
                record.update(admission='hold', admission_tries=len(offsets) + 2, selected_is_actor=False,
                              close_deferred=False)
                return pure_hold
        record.update(admission='none_admissible', admission_tries=len(offsets) + 1)
        return selected


class GripLatch:
    """The grasp latch; joint 6 only.

    A hold begins at the segment whose plan detects the object between the closed fingers (the grasp condition of the
    planner) with a remaining distance between them (reading of at least EMPTY_GRIP). The hold level begins SQUEEZE
    below the reading and follows the reading downwards while the grasp settles, but never by more than SQUEEZE_LIMIT
    below the reading at the grasp (a level that followed the reading without limit had squeezed the fish out of the
    gripper). The gripper commands are those of the Actor, limited to the hold level and to at most SQUEEZE_LIMIT below
    the reading at the grasp; the gripper never opens during the transport.

    The hold ends when the Actor commands an open gripper (its last gripper command at least OPEN_GRIP) with the
    container in the wrist image (this segment opens to at least release_open (opens_to), applied gradually), or when
    nothing is held: the fingers touch (reading below CLOSED_GRIP), or LOST_PLANS consecutive plans do not detect the
    object between them; this segment opens the gripper in the same way, for another grasp. Outside a hold the gripper
    command is that of the Actor (None).

    A release is deferred at most RELEASE_DEFERRALS times per hold if the adapter requests it; the arm remains under the
    control of the Actor and the CEM. The adapter requests it while the gripper is not above the measured container or,
    without a measured container, while it is more than RELEASE_HIGH_MM above the table (demonstration 0 released inside
    the box at 34 mm; robot trials at 125-145 mm, one of them with the fish falling outside the box). Above the measured
    container the height is no longer considered: in five robot trials the Actor commanded the release within 24 mm of
    the box's centre at 80-110 mm, no model lowers the gripper into the box, so the deferrals only delayed the release
    by 7-16 s, and every fish fell into the box from 90-145 mm."""

    def __init__(self, lower=0., *, encoder_resolution=None, hold_squeeze=None, grasp_jaw_reading=None):
        self.lower = float(lower)
        self.encoder_resolution = None if encoder_resolution is None else float(encoder_resolution)
        self.hold_squeeze = None if hold_squeeze is None else float(hold_squeeze)
        self.grasp_jaw_reading = None if grasp_jaw_reading is None else float(grasp_jaw_reading)
        self.open_grip = open_from(self.grasp_jaw_reading)
        self.reset()

    def reset(self):
        self.holding, self.command, self.grasp_reading, self.unseen, self.held_back = False, None, None, 0, 0
        self.settled, self.prev_reading, self.settling = False, None, 0
        self.lowering = False                   # release requested above the container, still too high
        self.release_open = opens_to(self.grasp_jaw_reading)
        self.last_note = {}

    def step(self, reading, actor5, last_sent, box_seen, hold_back=False, *, over_box=None, commanded=None,
             too_high=False, closed=False):
        """Decision whether an object is held:
        - Not holding: a grasp is detected if the gripper was commanded to close (last_sent < open_grip), the reading is
        in [CLOSED_GRIP, open_grip) and differs from last_sent (the present goal of the servo) by >= KEPT_APART, or from
        the last command of the previous segment (commanded) by >= STOPPED_SHORT. After a complete closing (closed) the
        reading has no upper limit: the object is held at a wider side than in the demonstrations.
        - Settled reading: grasp_reading follows the closing gripper until two consecutive readings agree within the
        resolution of the encoder (encoder_resolution), or for SETTLE_PLANS plans, and is then fixed.
        - Hold command (v5): max(lower, grasp_reading - hold_squeeze) from the frames of the demonstrations in which the
        object is held (grasp_hold_squeeze_units). Old v1..v4 references without hold_squeeze keep the previous
        behaviour, with squeeze_source='legacy_no_hold_squeeze' in the record.
        - Empty: the hold is withdrawn at a reading < CLOSED_GRIP or after LOST_PLANS plans with a difference <
        KEPT_APART.
        - Nothing held, an object wider than the fish, and no closing command of the Actor: the gripper opens as far as
        this object requires. The Actor leaves the opening unchanged, which is too narrow after an unsuccessful closing
        motion.
        - Too high (LET_GO_SLACK_MM): once the Actor commands the release above the container, the arm first descends;
        one command is sufficient, since during the descent the gripper is in a region in which the Actor never
        released.
        -> (five gripper commands, or None for those of the Actor; event: free / grasp / hold / release_held / release /
        empty)"""
        if isinstance(last_sent, (bool, np.bool_)):
            raise TypeError('GripLatch.step takes last_sent gripper command (float or None), not boolean grasp_seen')
        reading, actor5 = float(reading), np.asarray(actor5, np.float64).reshape(-1)
        if actor5.shape != (5,) or not np.isfinite(reading) or not np.isfinite(actor5).all():
            raise ValueError('gripper rule needs a finite read-back and five finite Actor commands')
        sent = None if last_sent is None else float(last_sent)
        if sent is not None and not np.isfinite(sent):
            raise ValueError('gripper rule needs a finite last_sent command or None')
        was_holding = self.holding
        reference = self.command if was_holding else sent
        gap = None if reference is None else reading - reference
        short = None if commanded is None or was_holding else reading - float(commanded)
        apart = bool((gap is not None and gap >= KEPT_APART) or (short is not None and short >= STOPPED_SHORT))
        over_flag = None if over_box is None else bool(over_box)
        use_v5_sq = self.hold_squeeze is not None
        sq_source = 'task_geometry.grasp_hold_squeeze_units' if use_v5_sq else 'legacy_no_hold_squeeze'
        note = dict(kept_apart=apart, kept_apart_units=gap, kept_apart_threshold=KEPT_APART, stopped_short_units=short,
                    gap_reference='latch_command' if was_holding else 'last_sent_command',
                    reference_command=reference, started_by=None,
                    release_over_box_rule=True, release_held_outside=False, release_over_box=over_flag,
                    settled=self.settled, grasp_reading=self.grasp_reading,
                    encoder_resolution=self.encoder_resolution,
                    hold_squeeze=self.hold_squeeze, squeeze_source=sq_source,
                    demo_grasp_jaw_reading=self.grasp_jaw_reading,
                    reading_vs_demo_units=(None if self.grasp_jaw_reading is None else reading - self.grasp_jaw_reading))
        if not was_holding:
            # the goal of the servo stays near a wide reading (last_sent): there the last command counts
            wide = bool(closed and reading >= self.open_grip and short is not None and short >= STOPPED_SHORT)
            sent_shut = bool(sent is not None and sent < self.open_grip or wide)
            if sent_shut and CLOSED_GRIP <= reading and (reading < self.open_grip or wide) and apart:
                if wide:
                    self.release_open = opens_to(reading)
                self.holding, self.grasp_reading, self.prev_reading = True, reading, reading
                self.settled = (self.encoder_resolution is None)
                self.unseen, self.held_back, self.settling = 0, 0, 0
                if use_v5_sq:
                    self.command = max(self.lower, self.grasp_reading - self.hold_squeeze)
                    cmd_out = np.full(5, self.command, np.float64)
                else:
                    self.command = max(self.lower, reading - SQUEEZE)
                    cmd_out = np.clip(actor5, self._legacy_squeeze_floor(), self.command)
                note.update(started_by='kept_apart', settled=self.settled, grasp_reading=self.grasp_reading)
                self.last_note = note
                return cmd_out, 'grasp'
            self.last_note = note
            if (self.release_open > RELEASE_OPEN and self.open_grip <= reading < self.release_open
                    and actor5[-1] >= max(OPEN_GRIP, reading - CLOSE_STEP)):
                return reading + (self.release_open - reading) * RAMP, 'free'
            return None, 'free'
        if not self.settled:
            if self.encoder_resolution is None:
                self.settled = True
            else:
                tol = float(self.encoder_resolution) * 1.01
                self.settling += 1
                if (self.prev_reading is not None and abs(reading - self.prev_reading) <= tol
                        or self.settling >= SETTLE_PLANS):
                    self.settled = True
                    self.grasp_reading = reading
                else:
                    self.grasp_reading = min(self.grasp_reading, reading)
                self.prev_reading = reading
        self.unseen = 0 if apart else self.unseen + 1
        if reading < CLOSED_GRIP or self.unseen >= LOST_PLANS:
            self.reset()
            self.last_note = note
            return reading + (max(self.release_open, reading) - reading) * RAMP, 'empty'
        event = 'hold'
        if (over_flag is True or box_seen) and (actor5[-1] >= OPEN_GRIP or (self.lowering and over_flag is True)):
            self.lowering = bool(too_high and over_flag is True)
            if not ((hold_back or self.lowering) and (over_flag is False or self.held_back < RELEASE_DEFERRALS)):
                opening = max(float(actor5[-1]), self.release_open)
                self.reset()
                self.last_note = note
                return reading + (opening - reading) * RAMP, 'release'
            self.held_back += 1
            event = 'release_held'
        note.update(release_held_outside=bool(event == 'release_held' and over_flag is False),
                    settled=self.settled, grasp_reading=self.grasp_reading)
        if use_v5_sq:
            self.command = max(self.lower, self.grasp_reading - self.hold_squeeze)
            cmd_out = np.full(5, self.command, np.float64)
        else:
            legacy_cap = SQUEEZE + 1.
            self.command = max(self.lower, self.grasp_reading - legacy_cap, min(self.command, reading - SQUEEZE))
            cmd_out = np.clip(actor5, self._legacy_squeeze_floor(), self.command)
        self.last_note = note
        return cmd_out, event

    def _legacy_squeeze_floor(self):
        """Legacy v1..v4 fallback floor only (when task_geometry lacks grasp_hold_squeeze_units)."""
        legacy_cap = SQUEEZE + 1.
        return min(self.command, max(self.lower, self.grasp_reading - legacy_cap))


def wrist_box_sides_px(box_token):
    """Extent of the container in the wrist image (a token in the layout of the object token, relative to the grasp
    point) to the left and to the right of the grasp point along the x axis of the image, in letterbox224 pixels;
    None if the container is not visible or the token has no extent. Only the lateral extent is used: with the wrist
    tilted up, the container appears centred while the gripper is above its near wall, so the forward direction is
    taken from the external image."""
    box = _seen(box_token)
    if box is None or len(box) < 8 or not np.isfinite(box[4:8]).all() or max(box[4], box[5]) <= 0:
        return None
    theta = .5 * np.arctan2(box[7], box[6])
    half = .5 * (abs(box[4] * np.cos(theta)) + abs(box[5] * np.sin(theta))) * IMAGE
    return float(half - box[2] * IMAGE), float(half + box[2] * IMAGE)


def _seen(token):
    """A wrist object token [8] (fcpg/v21_object_relative.py layout) when it marks a visible object, else None."""
    if token is None:
        return None
    token = np.asarray(token, np.float64).reshape(-1)
    return token if len(token) >= 4 and np.isfinite(token[:4]).all() and token[0] > .5 else None


class AlignmentCEMAdapter:
    """Connection to the service; the same small interface as fcpg/v21_c4_service.C4ServiceAdapter."""
    record_key = RECORD_KEY

    def __init__(self, mode, response, *, bf16=True, save_inputs=True, grip_latch=False, box_solid_camera=None,
                 dynamics='lewm', wrist_token_memory=False, target_px=(0., 0.), seed=0, clock=None,
                 steer_approach=False, align_roll=False, jaw_term=False,
                 task_geometry=None, require_task_geometry=False, require_wall_height=False,
                 wrist_camera=None, max_roll_offset=MAX_ROLL_OFFSET, unclipped_jaw=False, encoder_resolution=None,
                 final_admission=False, hand_forecast=None, committed_grasp=False):
        """wrist_camera, max_roll_offset: those of AlignmentCEM. unclipped_jaw: that of ColumnCamera.
        encoder_resolution: one gripper tick in units, instead of that of the calibration. final_admission: a segment
        that the safety check rejects after all other rules is replaced by holding the measured configuration instead
        of ending the trial. hand_forecast: the end-effector projection network (fcpg/v21_hand_forecast.py), with
        which the planner works in the coordinates of the external image; None: with the camera pose of the
        box_solid_camera file. committed_grasp: the gripper is placed with the fixed finger beside the object instead
        of with the object in the middle of its opening (FIXED_FINGER_MM); it moves across first, then vertically down
        (ACROSS_FIRST); a closing is no longer deferred for the height once the descent makes no progress
        (DESCENT_SHARE), and is carried through until the object is held or missed (CLOSING_STEP)."""
        if mode not in MODES:
            raise ValueError('alignment CEM mode must be shadow or control')
        if not isinstance(grip_latch, bool):
            raise ValueError('grip_latch is a bool')
        if not isinstance(wrist_token_memory, bool):
            raise ValueError('wrist_token_memory is a bool')
        if dynamics not in DYNAMICS:
            raise ValueError(f'alignment CEM dynamics must be one of {sorted(DYNAMICS)}')
        self.dynamics = dynamics
        self.mode, self.source = mode, SOURCES[mode]
        self.response, self.bf16, self.save_inputs = response, bool(bf16), bool(save_inputs)
        self.wrist_token_memory = wrist_token_memory
        self.wrist_memory = self.blank_pictures = None
        self.mirror, self.mirrored, self.actor_mirror = None, None, None
        self.actor_sees = True                  # whether the Actor receives the images of this planning step
        self.actor_cue = False                  # or masked ones with the object mask features
        self.wrist_camera = wrist_camera
        self.encoder_resolution = None if encoder_resolution is None else float(encoder_resolution)
        self.final_admission, self._final_hold = bool(final_admission), False
        self.planner_options = dict(target_px=target_px, seed=seed, steer_approach=steer_approach,
                                    align_roll=align_roll, jaw_term=jaw_term, wrist_camera=wrist_camera,
                                    max_roll_offset=max_roll_offset, committed_grasp=committed_grasp)
        if clock is not None:
            self.planner_options['clock'] = clock
        # section 17.118: the column camera that measures the box solid (a v21-column-self-calibration-v1 file)
        self.box_solid_camera = None if box_solid_camera is None else Path(box_solid_camera)
        self.column_camera = (None if box_solid_camera is None else
                              load_column_camera(box_solid_camera, unclipped_jaw=unclipped_jaw))
        self.hand_forecast = hand_forecast
        if self.column_camera is not None and self.column_camera.params is None and hand_forecast is None:
            raise ValueError(f'{box_solid_camera} does not say where the external camera stands: a hand_forecast is needed')
        self.box_solid_fit = None
        self.grip_latch = grip_latch       # executed in mode 'control', only recorded in 'shadow'
        self.latch = None
        self.let_go = False                # the latch has released above the container, no grasp since
        self.planner = None
        self.record = None
        self.offset5 = None
        self.grip_hold = None
        self.grip_override = None
        self.planned_at_s = None
        self.input_errors = 0
        self.fish_axis = None              # the stored object on the table from the external image (_fish_axis)
        self.failed = None                 # the grasps that have failed since the last image (_after_failed_grasp)
        self.nearly_inside = 0             # planning steps with the held object almost inside the container
        self.protruding = 0                # planning steps with the gripper inside the container, the object not
        self.held_lower_mm = 0.            # by how much it was grasped lower than in the demonstrations
        self.wrist_axis = None             # its last orientation from the wrist image (_resolve_fish_axis)
        self.grasp_s = None                # time of the last grasp detected by the latch (_fish_in_box)
        self.column_reference_of = None    # reference of the text-conditioned localization (_choose_wrist_reference)
        self._explicit_task_geometry = _validate_planner_task_geometry(task_geometry, require=False)
        self.require_task_geometry = bool(require_task_geometry)
        self.require_wall_height = bool(require_wall_height)
        self.task_geometry = self._explicit_task_geometry
        self._last_sent_grip = None
        self._lewm_calls = 0

    @property
    def open_grip(self):
        return open_from((self.task_geometry or {}).get('grasp_jaw_reading'))

    def attach(self, service):
        self.service, self.clock = service, service.clock
        rt = getattr(getattr(service, 'owner', None), 'runtime', None)
        if rt is not None and hasattr(rt, 'configure_dynamics'):
            rt.configure_dynamics(self.dynamics, owner=self)
        self.column_reference_of = getattr(getattr(service.owner, 'object_relative', None), 'reference_of', None)
        actor = service.owner.runtime.core.actor
        bounds = [None if getattr(actor, name, None) is None else getattr(actor, name).detach().float().cpu().numpy()
                  for name in ('position_lower', 'position_upper')]
        if (bounds[0] is None) != (bounds[1] is None):
            raise ValueError('alignment CEM needs both joint limits or neither')
        options = self.planner_options if self.clock is None else {'clock': self.clock, **self.planner_options}
        geom_src = (self._explicit_task_geometry if self._explicit_task_geometry is not None
                    else getattr(service, 'task_geometry', None))
        self.task_geometry = _validate_planner_task_geometry(
            geom_src,
            require=self.require_task_geometry,
            require_wall_height=self.require_wall_height,
        )
        if self.hand_forecast is not None and self.column_camera is not None:
            from .v21_hand_forecast import in_picture
            self.column_camera = in_picture(self.column_camera, self.hand_forecast, service.owner)
        self.planner = AlignmentCEM(self.response, lower=bounds[0], upper=bounds[1], column_camera=self.column_camera,
                                    task_geometry=self.task_geometry, require_task_geometry=self.require_task_geometry,
                                    require_wall_height=self.require_wall_height,
                                    **options)
        if self.column_camera is not None and (getattr(service, 'object_finder', None) or {}).get('box') is None:
            raise ValueError('the box solid is measured from the learned box finder\'s column map (section 17.57)')
        tg_dict = self.task_geometry or {}
        kin_for_enc = (getattr(self.column_camera, 'kinematics', None)
                       or getattr(self.response, 'kinematics', None)
                       or getattr(service.owner, 'kinematics', None))
        enc_res, enc_src = ((self.encoder_resolution, 'given') if self.encoder_resolution is not None else
                            gripper_encoder_resolution(self.column_camera, kinematics=kin_for_enc))
        self._encoder_resolution, self._encoder_resolution_source = enc_res, enc_src
        if self.grip_latch:
            self.latch = GripLatch(
                lower=0. if bounds[0] is None else float(bounds[0][5]),
                encoder_resolution=enc_res,
                hold_squeeze=tg_dict.get('grasp_hold_squeeze_units'),
                grasp_jaw_reading=tg_dict.get('grasp_jaw_reading'),
            )
            self.planner.grip_latch = self.latch
        if self.wrist_token_memory:
            from .blank_pictures import BlankPictures
            from .wrist_token_memory import WristTokenMemory
            self.wrist_memory, self.blank_pictures = WristTokenMemory(), BlankPictures()
            if self.column_camera is not None:
                from .mirrored_actor import Mirror
                self.mirror = Mirror(self.column_camera.to_hinges)
        # A model with a placement target input (V21Config.place_relative) contains this token in its state; the CEM
        # then aligns to the same token as the Actor. Earlier models: the DINO targets of the service.
        reads_place = bool(getattr(service.owner.runtime.core.config, 'place_relative', False))
        # A model of the 'hold' convention (mask features) has its object and placement features relative to the grasp
        # position of the demonstrations; the CEM uses the gripper centre, for which its grasp test (15 px), the grasp
        # latch and released_over_box were designed: the object feature is converted to it, the container comes from the
        # targets of the service.
        encoder = getattr(service.owner, 'object_relative', None)
        self.hold_px = (np.asarray(encoder.hold_px, np.float64).reshape(2)
                        if getattr(encoder, 'convention', None) == 'hold' else None)
        self.place_source = 'actor_state' if reads_place and self.hold_px is None else 'service_targets'
        registration = getattr(service, 'wrist_drop_zone', None)
        learned_box = (getattr(service, 'object_finder', None) or {}).get('box')
        box_finder = ('the learned box finder on the wrist tokens of the exposure (training overhaul doc section 17.57, '
                      'fcpg/v21_object_finder.LearnedBoxFinder)' if learned_box is not None else
                      'the drop zone matched in the wrist with its wrist-view registration (fcpg/v21_target_tracker.py)'
                      if registration else 'the drop zone matched in the wrist with the column registration role '
                      'prototype (fcpg/v21_target_tracker.py)')
        self.identity = dict(planner='system_lewm_alignment_cem', response=self.response.source,
                             response_pairs=self.response.pairs,
                             **(dict(jacobian_px_per_unit=self.response.jacobian.tolist())
                                if isinstance(self.response, WristResponse) else
                                dict(geometric_theta=dict(zip(GEOMETRIC_NAMES, self.response.theta.tolist())))),
                             lewm=type(service.owner.runtime.core.lewm).__name__, bf16=self.bf16,
                             dynamics=dict(kind=self.dynamics, forecast=DYNAMICS[self.dynamics]),
                             population=POPULATION, elites=ELITES, iterations=ITERATIONS, prefix=PREFIX)
        self.identity.update(
            objects=dict(open='fish: the policy wrist token' + (
                             ' (its hold-convention centre moved back to the jaw midpoint, section 17.117)'
                             if self.hold_px is not None else ''),
                         shut=('place: the policy wrist place token (the drop zone matched in the wrist with the column '
                               'registration role prototype, fish-token layout)' if self.place_source == 'actor_state'
                               else f'box: {box_finder}, fish-token layout')),
            place_source=self.place_source,
            hold_px=None if self.hold_px is None else self.hold_px.tolist(),
            wrist_drop_zone=None if registration is None else {key: registration[key] for key in
                                                               ('path', 'sha256', 'source', 'centre_px', 'radius_px')},
            open_from=self.open_grip, max_offset_wrist_box=MAX_OFFSET.tolist(),
            plane_law=dict(solver='bounded_fk_lm_box_qp', reach_mm=PLANE_LAW_REACH_MM,
                           stop_mm=PLANE_LAW_STOP_MM, max_iters=PLANE_LAW_MAX_ITERS,
                           step_support_schema=STEP_SUPPORT['schema'],
                           step_support_r_j=STEP_SUPPORT_R_J.tolist(),
                           close_gate='table_plane_geometry_measured', close_height_gate='measured'),
            travel=TRAVEL, steer_approach=self.planner.steer_approach,
            task_geometry=None if self.task_geometry is None else {
                **{
                    k: float(self.task_geometry[k])
                    for k in ('object_length_mm', 'grasp_jaw_gap_mm', 'closing_band_low_mm', 'closing_band_high_mm',
                              'container_length_mm', 'container_width_mm', 'container_wall_height_mm',
                              'grasp_jaw_mid_clearance_mm', 'grasp_pitch_rad', 'grasp_hold_squeeze_units',
                              'grasp_jaw_reading')
                    if k in self.task_geometry and self.task_geometry[k] is not None
                },
                **(dict(closing_band_height_frame=str(self.task_geometry['closing_band_height_frame']))
                   if self.task_geometry.get('closing_band_height_frame') is not None else {}),
            },
            align_roll=dict(on=self.planner.align_roll, max_offset=self.planner.max_roll_offset,
                            axis_order=('wrist', 'column', 'none'),
                            min_object_mm=(None if self.task_geometry is None else
                                           round(1000. * length_bounds_m(self.task_geometry)[0], 2)),
                            max_object_mm=(None if self.task_geometry is None else
                                           round(1000. * length_bounds_m(self.task_geometry)[1], 2)),
                            length_agree=FISH_LENGTH_AGREE,
                            fish='one object axis: wrist outline on table when presence >= FOUND, '
                                 'cells >= MIN_CELLS, within NEAR_FISH_MM, length in (grasp_jaw_gap_mm, 1.25*L]; '
                                 'else column outline with table length in [0.75*L, 1.25*L]; else none',
                            jaw_line='forward kinematics in the column camera\'s frame (ColumnCamera.jaw_line)'),
            box_solid=None if self.column_camera is None else dict(
                camera=str(self.box_solid_camera), section='17.118',
                measured='a cuboid on the table fitted to the learned box finder\'s column cells at the trial\'s first '
                         'block (fit_box_solid); the shut jaws aimed over its centre by forward kinematics (table-plane law), '
                         'their height left to the Actor; the wrist box only for released_over_box and the grip latch; '
                         'jaws open with the fish not in the wrist picture, the column finder\'s fish (ColumnCamera.'
                         'fish_point) leads the jaws the same way until the wrist sees it (section 17.118 d), and '
                         f'until they are within {NEAR_FISH_MM:g} mm of it on the table whatever the wrist reports (11/03)',
                search=dict(low=BOX_SOLID_LOW.tolist(), high=BOX_SOLID_HIGH.tolist(), population=BOX_SOLID_POPULATION,
                            elites=BOX_SOLID_ELITES, rounds=BOX_SOLID_ROUNDS, restarts=BOX_SOLID_RESTARTS),
                carry_sag=dict(section='17.120', weight=SAG_WEIGHT, slack_mm=SAG_SLACK_MM,
                               rule='carrying, each mm the LeWM forecasts the jaws below the Actor\'s own last command '
                                    'costs the weight; the search also moves their height')),
            admission='selection, else the admissible candidate nearest the proposal, else hold the arm',
            released_over_box='grasped (fish between shut jaws), then jaws open, fish not between them, box seen in '
                              'the wrist picture; or, the grip latch in control, jaws open after the latch let go '
                              '(released_over_box_by grip_latch; section 17.120 trial 24)',
            gripper=('the Actor\'s' if self.latch is None else
                     dict(rule='GripLatch mechanical settled', executed=self.mode == 'control',
                          hold_squeeze=self.latch.hold_squeeze,
                          squeeze_source=('task_geometry.grasp_hold_squeeze_units' if self.latch.hold_squeeze is not None else 'legacy_no_hold_squeeze'),
                          encoder_resolution=self._encoder_resolution,
                          encoder_resolution_source=self._encoder_resolution_source,
                          grasp_jaw_reading=self.latch.grasp_jaw_reading,
                          kept_apart=KEPT_APART, closed_grip=CLOSED_GRIP,
                          lost_plans=LOST_PLANS, release_open=self.latch.release_open, open_from=self.latch.open_grip,
                          release_held_back=('while the gate held_object_solid is not inside the measured container '
                                             'opening (unlimited when over_box=False; releases on over_box=True)'
                                             if self.column_camera is not None else
                                             'inactive without a measured container solid'),
                          release_deferrals=RELEASE_DEFERRALS,
                          dropped=f'a hold found empty more than {DROPPED_ABOVE_MM:g} mm above the table forgets the kept '
                                  'whole fish; the next column outline sets it again (11/04)',
                          fish_in_box='open jaws holding nothing with the whole fish an outline showed after the last '
                                      'grasp inside the measured box solid\'s footprint: released_over_box by '
                                      'column_fish_in_box (11/04)')),
            **(dict(wrist_token_memory=True) if self.wrist_token_memory else {}),
            **(dict(jaw_term=True) if self.planner.jaw_term else {}))

    def close(self):
        rt = getattr(getattr(getattr(self, 'service', None), 'owner', None), 'runtime', None)
        if rt is not None and hasattr(rt, 'configure_dynamics') and getattr(rt, '_dynamics_owner', None) is self:
            rt.configure_dynamics('lewm', owner=None)

    def _forecast(self, state, command_offsets):
        """-> forecast(commands [n, 5, 6] numpy) -> [n, 6, 6] numpy: the prediction of the LeWM, called as by
        V21ResearchCore.predict, for n candidates at once; with dynamics 'commands', the initial state followed by
        the five commands themselves (perfect tracking: neither sag nor lag)."""
        if self.dynamics == 'commands':
            source = state.q.detach().double().cpu().numpy().reshape(-1)

            def follows(commands):
                commands = np.asarray(commands, np.float64)
                if commands.ndim != 3 or commands.shape[1:] != (5, source.size):
                    raise ValueError(f'commands [n, 5, {source.size}], got {commands.shape}')
                return np.concatenate([np.broadcast_to(source, (len(commands), 1, source.size)), commands], 1)
            return follows
        from .v21_lewm_cem import _repeat_visual_memory, repeat_history
        from .v21_models import CommandTrace
        from .v21_picture_memory import expand_pictures
        lewm = self.service.owner.runtime.core.lewm
        pictures = (self.service.owner.runtime.core.lewm_pictures(state) if hasattr(lewm, 'memory_pictures')
                    else None)
        device, dtype = state.q.device, state.q.dtype
        offsets = command_offsets.to(device=device, dtype=torch.float64)
        autocast = self.bf16 and device.type == 'cuda'

        def forecast(commands):
            n = len(commands)
            trace = CommandTrace(torch.as_tensor(np.asarray(commands), dtype=dtype, device=device), offsets.expand(n, -1),
                                 torch.ones(n, offsets.shape[-1], dtype=torch.bool, device=device), 'planned', True)
            if pictures is not None:     # the last N images per camera in the state, one memory shared by all
                                         # candidates
                shared = expand_pictures(pictures, n)
                visual = dict(patches=shared.features, patch_valid=shared.valid, memory=shared,
                              now_time=state.time.expand(n))
            else:
                visual = dict(patches=state.memory.features.expand(n, -1, -1, -1, -1),
                              patch_valid=state.memory.valid.expand(n, -1, -1))
                if getattr(lewm, 'reads_visual_memory', False):
                    visual.update(memory=_repeat_visual_memory(state.memory, n), now_time=state.time.expand(n))
            if getattr(lewm, 'controller_input', False):     # 17.153: the arm's control setting of this runtime
                visual['controller'] = self.service.owner.runtime.core.lewm_controller(n, state.q)
            self._lewm_calls = getattr(self, '_lewm_calls', 0) + 1
            with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast):
                out = lewm(state.q.expand(n, -1), trace, repeat_history(state.history, n), (offsets + .1).expand(n, -1), **visual)
            return out.predicted_q_path.float().cpu().numpy()
        return forecast

    def _token(self, state):
        if self.wrist_memory is not None:
            active = self.wrist_memory.active_token_for(state)
            if active is not None:
                return active.astype(np.float32)
        token = getattr(state, 'object_relative', None)
        return None if token is None else token.detach().float().cpu().numpy().reshape(-1)

    def _observed_wrist_pixel(self, value, q):
        """The centre of the object token in letterbox224 pixels of the wrist image (None: not visible); the token is
        relative to the grasp position of the demonstrations or to the gripper centre at q."""
        if value is None or len(value) < 4 or not value[0] > .5:
            return None
        if self.hold_px is not None:
            return np.asarray(value)[2:4] * IMAGE + self.hold_px
        encoder = getattr(self.service.owner, 'object_relative', None)
        if encoder is None or not hasattr(encoder, 'jaw_pair'):
            return None
        return np.asarray(value)[2:4] * IMAGE + np.asarray(encoder.jaw_pair(q), np.float64).reshape(2, 2).mean(0)

    def _jaw_layout(self, value, q):
        """The object token used by the CEM, relative to the gripper centre: a feature of the 'hold' convention is
        converted to the gripper centre at q, with the same centre; dimensions and axis unchanged (the CEM reads only
        the centre)."""
        hold = getattr(self, 'hold_px', None)
        if hold is None or value is None or len(value) < 4 or not value[0] > .5:
            return value
        pair = np.asarray(self.service.owner.object_relative.jaw_pair(q), np.float64).reshape(2, 2)
        out = np.asarray(value, np.float64).copy()
        out[2:4] = (out[2:4] * IMAGE + hold - pair.mean(0)) / IMAGE
        return out.astype(np.asarray(value).dtype)

    def _object_height_m(self):                 # in the external image
        return object_grasp_height_m(getattr(self, 'task_geometry', None))

    def wrist_object_height_m(self):
        return wrist_object_height_m(getattr(self, 'task_geometry', None))

    def _column_axis_bounds(self):
        geom = getattr(self, 'task_geometry', None)
        if not isinstance(geom, dict) or 'object_length_mm' not in geom:
            return None, None
        return length_bounds_m(geom)

    def _wrist_fish_axis(self, q, *, col_point=None, record=None):
        """Table-plane axis of the object from the wrist image while it is near and not held (by the latch)."""
        if q is None or self.column_camera is None:
            return None
        q = np.asarray(q, np.float64).reshape(-1)
        if q.shape != (6,) or not np.isfinite(q).all():
            return None
        latch = getattr(self, 'latch', None)
        is_held = bool(latch.holding) if latch is not None else bool(float(q[5]) < self.open_grip)
        if is_held:
            return None
        if record is None:
            encoder = getattr(getattr(self.service, 'owner', None), 'object_relative', None)
            record = getattr(encoder, 'last_record', None)
        if not isinstance(record, dict):
            return None
        _, max_len_m = self._column_axis_bounds()
        geom = getattr(self, 'task_geometry', None)
        min_len_m = (None if not isinstance(geom, dict) or 'grasp_jaw_gap_mm' not in geom
                     else float(geom['grasp_jaw_gap_mm']) / 1000.)
        resp = None if self.planner is None else getattr(self.planner, 'response', None)
        plane_z = float(self.column_camera.table_z) + self.wrist_object_height_m()[0]
        try:
            return wrist_fish_on_table(
                self.column_camera, q, record,
                plane_z=plane_z,
                wrist_camera=self.wrist_camera, response=resp,
                min_length_m=min_len_m, max_length_m=max_len_m,
                max_distance_m=NEAR_FISH_MM / 1000., col_point=col_point, middle=knows_middle(geom),
            )
        except Exception:
            return None

    def _fish_axis(self):
        """-> (the stored complete object from the external image for align_roll, or None; how the mask of this
        observation was used). A mask in the external image is complete iff its length on the table agrees with
        object_length_mm of the demonstrations within +-FISH_LENGTH_AGREE ([0.75*L, 1.25*L]). An incomplete one never
        overwrites a stored complete one, but as long as there is nothing better its position and axis are used, up
        to twice that length: at the edge of the image or beside an object of the same colour the mask of a small
        object is easily too long, one along the direction of view too short, and an arm that waits for a better one
        never sees it from nearer. Likewise a localization below the presence threshold that the second network
        confirms (LearnedColumnFinder). (None, None) without an external camera."""
        if self.column_camera is None:
            return None, None
        targets = getattr(self.service, 'targets', None) or {}
        if self.fish_axis is None:
            targets = with_confirmed(targets)
        record = ((targets.get('targets') or {}).get('pickup') or {}).get('column') or {}
        min_len_m, max_len_m = self._column_axis_bounds()
        limits = [max_len_m] if max_len_m is None or self.fish_axis is not None else [max_len_m, 2. * max_len_m]
        fish = None
        for limit in limits:
            try:
                fish = fish_on_table(self.column_camera, record, max_length_m=limit, height_m=self._object_height_m()[0],
                                     middle=knows_middle(getattr(self, 'task_geometry', None)))
            except Exception:
                fish = None
            if fish is not None:
                break
        whole = bool(fish is not None and (min_len_m is None or min_len_m <= fish['length_m'] <= max_len_m))
        kept_whole = self.fish_axis is not None and bool(self.fish_axis.get('whole', True))
        if fish is None:
            seen = 'no_outline'
        elif whole:
            self.fish_axis = dict(fish, whole=True, source='column', measured_s=float(self.clock()))
            seen = 'whole'
        elif not kept_whole:
            self.fish_axis = dict(fish, whole=False, source='column', measured_s=float(self.clock()))
            seen = 'incomplete'
        else:
            seen = 'short_ignored'
        col_axis = self.fish_axis if self.planner.align_roll else None
        note = dict(outline=seen, length_mm=None if fish is None else fish['length_m'] * 1e3,
                    min_length_mm=None if min_len_m is None else min_len_m * 1e3,
                    max_length_mm=None if max_len_m is None else max_len_m * 1e3,
                    kept_whole=bool(self.fish_axis is not None and self.fish_axis.get('whole', True)),
                    kept_from_s=None if self.fish_axis is None else self.fish_axis['measured_s'],
                    axis_source='none' if col_axis is None else 'column')
        return col_axis, note

    def any_way(self):
        """Whether the gripper may close on the object in any orientation: even with its longest side between the
        fingers, they stop below the reading from which the gripper counts as open (open_grip)."""
        geometry = self.task_geometry
        if self.column_camera is None or not knows_middle(geometry):
            return False
        return bool(float(geometry['object_length_mm'])
                    < float(self.column_camera.jaw_gap_mm(np.r_[np.zeros(5), self.open_grip])))

    def _resolve_fish_axis(self, q):
        """The object's axis (one order of sources for the roll and the closing check): (0) for an object that may be
        grasped in any orientation, the present direction across the gripper, (1) the mask in the wrist image if
        valid, (2) the stored complete mask of the external image, (3) the last valid mask of the wrist image, until
        a grasp moves the object, (4) an incomplete mask of the external image, (5) None."""
        col_axis, note = self._fish_axis()
        if getattr(self.planner, 'align_roll', False) and self.any_way():
            line = self.column_camera.jaw_line(np.asarray(q, np.float64)[None])[0]
            if np.isfinite(line).all():
                if isinstance(note, dict):
                    note['axis_source'] = 'any'
                longest = float(self.task_geometry['object_length_mm']) / 1000.           # it may lie between the jaws
                return dict(direction=np.array((-line[1], line[0])), source='any', length_m=longest, width_m=longest), note
        if not getattr(self.planner, 'align_roll', False):
            return col_axis, note
        wrist_axis = self._wrist_fish_axis(q, col_point=self._column_fish_point())
        chosen = wrist_axis if wrist_axis is not None else col_axis
        if wrist_axis is not None:
            self.wrist_axis = dict(wrist_axis, source='wrist_kept', measured_s=float(self.clock()))
        kept, grasp_s = getattr(self, 'wrist_axis', None), getattr(self, 'grasp_s', None)
        if ((chosen is None or not chosen.get('whole', True)) and kept is not None
                and (grasp_s is None or kept['measured_s'] > grasp_s)):
            chosen = kept
        if isinstance(note, dict):
            note['axis_source'] = 'none' if chosen is None else str(chosen.get('source') or 'column')
            note['wrist_length_mm'] = None if wrist_axis is None else wrist_axis['length_m'] * 1e3
        elif chosen is not None:
            note = dict(outline='no_column_camera', axis_source=str(chosen.get('source') or 'wrist'),
                        wrist_length_mm=chosen['length_m'] * 1e3)
        return chosen, note

    def _place_token(self, state, q):
        """The placement target in the layout of the object token, or None if not visible: the token in the state for a
        model that reads it (self.place_source == 'actor_state'), otherwise from the targets of the service
        (_box_token)."""
        if self.place_source != 'actor_state':
            return self._box_token(q)
        token = getattr(state, 'place_relative', None)
        if token is None:
            return None
        value = token.detach().float().cpu().numpy().reshape(-1)
        return value if len(value) == 8 and np.isfinite(value).all() and value[0] > .5 else None

    def _box_token(self, q):
        """The container in the present wrist image relative to the gripper centre, in the layout of the object token
        [available, score, dx, dy, length, width, cos 2theta, sin 2theta] (fcpg/v21_object_relative.py), or None. The
        drop zone record comes from the DINO targets of this observation in the service (fcpg/v21_target_tracker.py
        matches it in the wrist image with the role prototype of its registration in the external image, or with its
        registration in the wrist image if available); the gripper centre is the one used for the object token."""
        targets = getattr(self.service, 'targets', None) or {}
        record = ((targets.get('targets') or {}).get('drop_zone') or {}).get('wrist') or {}
        encoder = getattr(getattr(self.service, 'owner', None), 'object_relative', None)
        if not record.get('visible') or record.get('view_source') != 'current_observation' or encoder is None:
            return None
        try:
            centre = np.asarray(record.get('cog_px') or record.get('centroid_px'), np.float64).reshape(-1)
            axis = np.asarray(record.get('axis_px'), np.float64).reshape(-1)
            pair = np.asarray(encoder.jaw_pair(q), np.float64).reshape(2, 2)
        except (TypeError, ValueError):
            return None
        middle = pair.mean(0)
        if centre.shape != (2,) or axis.shape != (2,) or not np.isfinite(np.r_[centre, middle, axis]).all():
            return None
        jaw = pair[1] - pair[0]
        theta = np.arctan2(axis[1], axis[0]) - np.arctan2(jaw[1], jaw[0])
        return np.array((1., float(record.get('score') or 0.), *(centre - middle) / IMAGE,
                         float(record.get('length_px') or 0.) / IMAGE, float(record.get('width_px') or 0.) / IMAGE,
                         np.cos(2 * theta), np.sin(2 * theta)))

    def _save_input(self, state, record):
        """The data needed to replay this segment offline (the exact model state); never stops a segment."""
        try:
            from .v21_live_service import cpu_actual_state
            stamp = time.time_ns()
            path = Path(self.service.output) / f'alignment-input-{stamp}.pt'
            with path.open('xb') as stream:
                torch.save(dict(kind='nonexecutable-alignment-input', schema=1, executable=False,
                                state=cpu_actual_state(state), source_time_s=float(state.time[0])), stream)
            record['input_snapshot'] = path.name
        except Exception as error:
            self.input_errors += 1
            record['input_snapshot_error'] = f'{type(error).__name__}: {error}'

    def _act_with_wrist_memory(self, state, command_offsets):
        rt = self.service.owner.runtime
        if self.wrist_memory is None:
            return rt.core.act(state, rt.text_ids, command_offsets).commands_position
        from .blank_pictures import any_picture
        imputed, note = self.wrist_memory.begin(self, state)
        dispatch = bool(getattr(rt, 'recomputing_at_dispatch', False))
        if not dispatch:                        # before the send it is the same as when the plan was made
            holding = self.latch is not None and self.latch.holding
            self.actor_cue = not holding and self._wrist_shows_it(state)
            self.actor_sees = (any_picture(self) and not self.actor_cue and imputed is None
                               and not (holding and knows_middle(self.task_geometry)))
            self.actor_mirror = self._actor_mirror(state)
        mirror = self.actor_mirror
        state = self.blank_pictures.state(rt.core, state, picture=self.actor_sees, cue=self.actor_cue,
                                          dispatch=dispatch, mirror=mirror)
        if imputed is None:
            commands = rt.core.act(state, rt.text_ids, command_offsets).commands_position
        else:
            from .wrist_token_memory import actor_token_scope
            with actor_token_scope(rt.core, imputed if mirror is None else mirror.cue(imputed), note):
                commands = rt.core.act(state, rt.text_ids, command_offsets).commands_position
        return commands if mirror is None else mirror.joints(commands).clamp(-100., 100.)

    @staticmethod
    def _wrist_shows_it(state):
        """Whether the object is detected in the present wrist image: its mask features are in the state."""
        from .wrist_token_memory import as_token, seen
        return seen(as_token(getattr(state, 'object_relative', None)))

    def _actor_mirror(self, state):
        """The Mirror (fcpg/mirrored_actor.py) for a trial with the container to the right of the arm, otherwise None.
        Decided once per trial, at the first planning step after the container was measured."""
        if not state.history.valid.any():
            self.mirrored = None                # a new trial: the planner still has the last one's container
            return None
        solid = getattr(self.planner, 'box_solid', None)
        if self.mirrored is None and solid is not None:
            self.mirrored = bool(solid.centre[1] < 0.)
        return self.mirror if self.mirrored else None

    def _last_grip_command(self, fresh):
        """Last gripper goal held by the servo (from owner.last_hold_record's held_state on both real robot and
        simulator, matching completed_command_hold / verified_hold; fallback to _last_sent_grip in mock-owner tests),
        or None at the first block of a trial (fresh=True)."""
        if fresh:
            return None
        owner = getattr(getattr(self, 'service', None), 'owner', None)
        rec = getattr(owner, 'last_hold_record', None)
        if isinstance(rec, dict):
            attempts = rec.get('attempts')
            if isinstance(attempts, list) and attempts and isinstance(attempts[-1], dict):
                held = attempts[-1].get('held_state')
                if held is not None and len(held) >= 6:
                    val = float(held[5])
                    if np.isfinite(val):
                        return val
        return getattr(self, '_last_sent_grip', None)

    def _lost_into_the_box(self, over_box):
        """The object slipped out of the gripper above the container while no camera delivers an image: this counts as a
        release. No observation can indicate another position, and when the search was continued, the arm removed the
        object from the container again."""
        from .blank_pictures import any_picture
        return bool(over_box and not any_picture(self))

    def _sync_clearance_solid(self, *, holding):
        """Register the measured container (and whether an object is held) with the clearance check (V177ClearanceGate).
        Without a measured container -> solid=None -> the rule is inactive."""
        gate = getattr(getattr(self.service, 'owner', None), 'clearance', None)
        if gate is None or not hasattr(gate, 'set_container_solid'):
            return
        if self.planner is not None:
            self.planner.clearance_gate = gate
            if hasattr(gate, 'interpolation_step_position'):
                self.planner._solid_path_step_units = float(gate.interpolation_step_position)
        if hasattr(gate, 'set_own_body_solid'):
            gate.set_own_body_solid(True)
        solid = getattr(self.planner, 'box_solid', None)
        if solid is None:
            gate.set_container_solid(None)
            return
        geom = self.task_geometry or {}
        gate.set_container_solid(
            solid,
            wall_height_mm=geom.get('container_wall_height_mm'),
            holding=bool(holding),
            object_length_mm=geom.get('object_length_mm'),
            grasp_jaw_gap_mm=geom.get('grasp_jaw_gap_mm'),
            grasp_jaw_reading=geom.get('grasp_jaw_reading'),
        )

    def builder(self, state, command_offsets):
        """Runtime command builder: -> [1, 5, 6]. Sets self.record."""
        if not self.final_admission:
            return self._build(state, command_offsets)
        rt, planner, latch = self.service.owner.runtime, self.planner, self.latch
        if not getattr(rt, 'recomputing_at_dispatch', False):
            self._final_hold = False
        kept = {name: copy(getattr(self, name)) for name in ('let_go', 'grip_override', 'grip_hold', 'grasp_s')}
        kept_latch, kept_grasped = None if latch is None else copy(latch.__dict__), copy(planner.grasped)
        selected = self._build(state, command_offsets)
        try:
            rt._physical(state.q, selected)
        except RuntimeError as error:
            held = selected.detach().clone()
            held[...] = state.q[:, None].to(held)
            try:
                rt._physical(state.q, held)
            except RuntimeError:
                self.record['final_admission'] = dict(action='refused', error=str(error))
                raise error
            if latch is not None:           # the refused block never ran: no grasp or release happened in it
                latch.__dict__.clear()
                latch.__dict__.update(kept_latch)
            for name, value in kept.items():
                setattr(self, name, value)
            planner.grasped = kept_grasped
            self.record['final_admission'] = dict(action='measured_pose_hold', error=str(error),
                                                  refused_commands=selected.detach().double().cpu().tolist())
            self.record['grip_latch'] = dict(event='final_admission_hold', holding=bool(latch is not None and latch.holding),
                                             command=held[0, :, 5].detach().double().cpu().tolist())
            self.record['released_over_box'] = False
            self.grip_override, self.grip_hold = held[0, :, 5].detach().cpu().numpy().copy(), None
            self._final_hold = True         # the dispatch must not bring the refused block back
            return held
        if not self._final_hold:
            self.record['final_admission'] = dict(action='admitted')
        return selected
    builder.wants_command_offsets = True

    def _build(self, state, command_offsets):
        rt = self.service.owner.runtime
        actor5 = self._act_with_wrist_memory(state, command_offsets)
        self._last_command_offsets = command_offsets
        if getattr(rt, 'recomputing_at_dispatch', False):
            return self._at_dispatch(actor5, state)
        self.offset5, self.grip_hold, self.grip_override, self.planned_at_s = None, None, None, float(self.clock())
        fresh = not bool(state.history.valid.any())       # after HOME: no completed block of this run yet
        if fresh:
            self.planner.reset()
            self.let_go = False
            self._last_sent_grip = None
            self.fish_axis, self.wrist_axis, self.grasp_s, self.failed = None, None, None, None
            self.nearly_inside, self.protruding, self.held_lower_mm = 0, 0, 0.
            if self.latch is not None:
                self.latch.reset()
            if self.column_camera is not None:
                self.box_solid_fit = self._measure_box_solid()
                self.planner.box_solid = self.box_solid_fit.get('solid_object')
        record = dict(mode=self.mode, action_source=self.source, identity=self.identity,
                      source_time_s=float(state.time[0]), timeline_cleared=fresh, input_errors=self.input_errors)
        if self.column_camera is not None and fresh:
            record['box_solid_fit'] = {k: v for k, v in self.box_solid_fit.items() if k != 'solid_object'}

        def admissible(commands5, *, expected_path=None):
            candidate = torch.as_tensor(np.asarray(commands5), dtype=actor5.dtype, device=actor5.device)[None]
            exp_cand = (
                None if expected_path is None
                else torch.as_tensor(np.asarray(expected_path), dtype=actor5.dtype, device=actor5.device)[None]
            )
            try:
                if exp_cand is None:
                    rt._physical(state.q, candidate)
                else:
                    try:
                        rt._physical(state.q, candidate, expected_path=exp_cand)
                    except TypeError as exc:
                        if 'expected_path' not in str(exc):
                            raise
                        rt._physical(state.q, candidate)
                return True
            except Exception:
                return False
        q = state.q[0].detach().float().cpu().numpy()
        box_token = self._place_token(state, q)
        box_seen = bool(_seen(box_token) is not None)
        # section 17.148: the wrist's word on the box's sides (None: not seen, or no extent)
        sides = wrist_box_sides_px(box_token)
        beside = sides is not None and min(sides) < WRIST_BOX_SIDE_PX
        margin = self._box_solid_margin_mm(q)
        last_sent = self._last_grip_command(fresh)
        clearance = self._jaw_clearance_mm(q)
        self._sync_clearance_solid(holding=bool(self.latch is not None and self.latch.holding))
        self._last_over_box_info = (None, None)
        over_box = self._over_box_solid(q)
        held_obj_margin_mm, over_box_source = getattr(self, '_last_over_box_info', (None, None))
        over_box = self._over_container(over_box, margin, held_obj_margin_mm)
        hold_back = (not over_box) if over_box is not None else bool(beside)
        let_go_mm = self._let_go_height_mm()
        too_high = bool(over_box and let_go_mm is not None and self._jaw_mid_height_mm(q) > let_go_mm + LET_GO_SLACK_MM)
        # One held decision: step GripLatch BEFORE planner.plan so target, solid gate,
        # wrist axis, and wrist reference all follow the latch only.
        jaw, event = (None, None) if self.latch is None else self.latch.step(
            q[5], actor5[0, :, 5].detach().float().cpu().numpy(), last_sent, box_seen,
            hold_back=hold_back, over_box=over_box, commanded=self._last_sent_grip, too_high=too_high,
            closed=self.planner.shut_plans >= CLOSED_AFTER)
        if event == 'empty' and self._lost_into_the_box(over_box or margin is not None and margin > LOST_INSIDE_MM):
            event = 'release'
            record.update(lost_over_the_box_unseen=True)
        if event == 'grasp':
            self.grasp_s = float(self.clock())
            self.held_lower_mm = self._held_lower_mm(q)
        if self._forget_grasp(event, clearance):
            record.update(fish_forgotten='dropped above the table (11/04)')
        self._sync_clearance_solid(holding=bool(self.latch is not None and self.latch.holding and event != 'release'))
        fish_axis, outline = self._resolve_fish_axis(q)
        self._lewm_calls = 0
        forecast_fn = self._forecast(state, command_offsets)
        plan_proposal = actor5[0].detach().float().cpu().numpy()
        if self.mode != 'shadow' and jaw is not None:
            plan_proposal = plan_proposal.copy()
            plan_proposal[:, 5] = jaw
        token = self._token(state)
        fish_point = self._column_fish_point()
        lower_to_mm = let_go_mm if event == 'release_held' and self.latch.lowering else None
        selected, plan = self.planner.plan(
            q, plan_proposal, self._jaw_layout(token, q),
            forecast_fn, admissible, commit=self.mode == 'control', box_token=box_token,
            fish_point=fish_point, jaw_height=self._jaw_heights(),
            box_from_wrist=bool(beside and over_box is not False and margin is not None and margin > -NEAR_BOX_MM
                                and lower_to_mm is None),       # the wrist image contains no height information
            fish_axis=fish_axis, last_sent=last_sent, latch_event=event, lower_to_mm=lower_to_mm,
            wrist_pixel=None if self.wrist_camera is None else self._observed_wrist_pixel(token, q))
        record.update(plan, available=True, box_token=None if box_token is None else box_token.tolist())
        if jaw is None and plan.get('closing_commands') is not None:
            jaw = np.asarray(plan['closing_commands'], np.float64)          # of the planner (committed_grasp)
        searched = self._after_failed_grasp(
            q, plan.get('closed_on_nothing') or event == 'empty' and not record.get('fish_forgotten'))
        if searched is not None:
            record.update(search_beside_stored_position=searched)
        if self.dynamics == 'commands':
            record['lewm_calls'] = self._lewm_calls
        if outline is not None:
            record.update(fish_axis_outline=outline)
        reference = self._choose_wrist_reference(q)
        if reference is not None:
            record.update(wrist_reference_next=reference)
        if self.let_go and q[5] >= self.open_grip and not plan.get('released_over_box'):
            # an object that fell straight down still appears between the open fingers
            record.update(released_over_box=True, released_over_box_by='grip_latch')
        # the object may have slipped out of the gripper above the container and lie in it
        in_box = self._fish_in_box()
        if in_box is not None:
            record.update(fish_in_box_margin_mm=in_box)
        in_box_wrist = self._fish_in_box_by_wrist(plan)
        for seen_by, inside in (('column', in_box), ('wrist', in_box_wrist)):
            if (inside is not None and inside >= 0. and q[5] >= self.open_grip and not record.get('released_over_box')
                    and not (self.latch is not None and self.latch.holding)):
                record.update(released_over_box=True, released_over_box_by=f'{seen_by}_fish_in_box')
        if self.save_inputs:
            self._save_input(state, record)
        if self.wrist_memory is not None:
            self.wrist_memory.finish(record, latch=self.latch)
        self.record = record
        if self.mode == 'shadow':
            if self.latch is not None:
                record['grip_latch'] = dict(event=event, holding=self.latch.holding, reading=float(q[5]),
                                            would_command=None if jaw is None else jaw.tolist(), used='recorded_only',
                                            jaw_clearance_mm=clearance, over_box=over_box, box_margin_mm=margin,
                                            held_object_margin_mm=held_obj_margin_mm, over_box_source=over_box_source,
                                            wrist_box_sides_px=sides, wrist_beside=beside,
                                            held_back=self.latch.held_back,
                                            **getattr(self.latch, 'last_note', {}))
            record['executed'] = 'actor'
            self._last_sent_grip = float(actor5[0, -1, 5])
            return actor5
        record['executed'] = 'alignment_cem'
        if self.latch is not None:
            self._sync_clearance_solid(holding=bool(self.latch.holding) and event != 'release')
            used = 'actor'
            if jaw is not None:
                # the command of the latch; if the safety check rejects it (closing further at the table lowers the
                # fingertip), the gripper keeps its reading for this segment, without opening; if this is rejected as
                # well, the selection is unchanged
                tries = [('rule', jaw)] + ([('reading', np.full(5, float(q[5])))]
                                           if event in ('grasp', 'hold', 'release_held') else [])
                used = 'refused'
                for label, value in tries:
                    candidate = selected.copy()
                    candidate[:, 5] = value
                    if admissible(candidate):
                        exp_ok = True
                        step_pos = float(getattr(self.planner, '_solid_path_step_units', PATH_INTERPOLATION_STEP_POSITION))
                        if not is_stationary_block(q, candidate, step_position=step_pos):
                            exp_pred = np.asarray(forecast_fn(candidate[None]), np.float64)
                            exp_ok = admissible(candidate, expected_path=exp_pred[0, 1:])
                        if exp_ok:
                            selected, used = candidate, label
                            self.grip_override = candidate[:, 5].copy()
                            break
            record['grip_latch'] = dict(event=event, holding=self.latch.holding, reading=float(q[5]),
                                        actor_last=float(actor5[0, -1, 5]), command=None if jaw is None else jaw.tolist(),
                                        used=used, jaw_clearance_mm=clearance, over_box=over_box, box_margin_mm=margin,
                                        held_object_margin_mm=held_obj_margin_mm, over_box_source=over_box_source,
                                        wrist_box_sides_px=sides, wrist_beside=beside,
                                        held_back=self.latch.held_back,
                                        **getattr(self.latch, 'last_note', {}))
            self.let_go = event == 'release' or (self.let_go and event != 'grasp')
        if event == 'release' or record.get('released_over_box'):
            # the arm remains at the release position while the gripper opens and afterwards: within this half second it
            # had moved by up to 5 cm and dropped objects over the rim, and above a plate, where the object remains
            # visible, it descended to grasp it again
            still = np.asarray(selected).copy()
            still[:, :ARM] = q[:ARM]
            if self.planner.committed_grasp:        # nor does the gripper close again on the object in the container
                still[:, ARM] = np.maximum(still[:, ARM], q[ARM])
                up = self.planner.withdrawal(q) if record.get('released_over_box') else None
                if up is not None:                  # once open, it is withdrawn from the object it still touches
                    up[:, ARM] = still[:, ARM]
                    if admissible(up):
                        still, record['withdrawn_mm'] = up, WITHDRAWN_MM
            if admissible(still):
                selected = still
                record['stays_where_it_lets_go'] = True
                if self.planner.committed_grasp:
                    self.grip_override = still[:, ARM].copy()
        chosen5 = torch.as_tensor(selected, dtype=actor5.dtype, device=actor5.device)[None]
        arm_only = torch.tensor([1.] * ARM + [0.], dtype=actor5.dtype, device=actor5.device)
        self.offset5 = (chosen5 - actor5) * arm_only          # the gripper is the Actor's, held (below) or the rule's
        self.grip_hold = float(selected[0, 5]) if plan['close_deferred'] and self.grip_override is None else None
        self._last_sent_grip = float(chosen5[0, -1, 5])
        return chosen5

    def _choose_wrist_reference(self, q):
        """The source of the reference feature for the next exposure of the text-conditioned localization in the wrist
        image (fcpg/v21_text_finder.TextWristEncoder.reference_of): the external image (the named object, wherever it
        lies) while the gripper is open and further than NEAR_FISH_MM from the object in the external image; the
        wrist image itself while the gripper is nearer or closed and the object fills the wrist image (with the
        reference from the distant external image, the object was detected there in few cells or not at all: in one
        robot trial the gripper remained 5-28 mm from the fish for 10 s without a detection in the wrist image). ->
        'column' / 'wrist', None if there is no choice."""
        encoder = getattr(getattr(self.service, 'owner', None), 'object_relative', None)
        if getattr(self, 'column_reference_of', None) is None or encoder is None or self.column_camera is None:
            return None
        latch = getattr(self, 'latch', None)
        near = bool(latch.holding) if latch is not None else bool(q[5] < self.open_grip)
        point = self._column_fish_point()
        if not near and point is not None:
            try:
                jaws = np.asarray(self.column_camera.jaw(np.asarray(q, np.float64)[None]), np.float64)[0, :2]
                near = bool(np.linalg.norm(np.asarray(point, np.float64)[:2] - jaws) * 1000. <= NEAR_FISH_MM)
            except Exception:
                near = False
        encoder.reference_of = None if near else self.column_reference_of
        return 'wrist' if near else 'column'

    def _column_fish_point(self):
        """The object on the table (base frame, m): the centre of the complete object stored by _fish_axis, None without
        an external camera or before a mask of the trial showed the complete object. (Previously the record of every
        observation was used: with no fish on the table, the localization returned parts of the robot behind its
        base, and the arm was guided towards them until the table check stopped it.)"""
        if self.column_camera is None or getattr(self, 'fish_axis', None) is None:
            return None
        return np.asarray(self.fish_axis['point'], np.float64)

    def _measure_box_solid(self):
        """The container measured from the external image of this exposure: the output of the container localization
        network for the latest observation (LearnedBoxFinder.last_prob), fitted by fit_box_solid; at the first
        segment of a trial the arm is at HOME and does not hide the container. Never stops a segment: after a failure
        the alignment in the wrist image is used as before."""
        started = self.clock()
        finder = (getattr(self.service, 'object_finder', None) or {}).get('box')
        prob = (getattr(finder, 'last_prob', None) or {}).get('column')
        if prob is None:
            return dict(solid=None, reason='no column box map of this exposure', seconds=float(self.clock() - started))
        tg = self.task_geometry or {}

        def _dim_m(key):
            val = tg.get(key)
            if val is None:
                return None
            fval = float(val)
            return fval / 1000. if (math.isfinite(fval) and fval > 0.) else None

        l_m, w_m, h_m = _dim_m('container_length_mm'), _dim_m('container_width_mm'), _dim_m('container_wall_height_mm')
        fit_source = (
            'reference_dims_3dof' if (l_m is not None and w_m is not None and h_m is not None) else
            'free_6dof' if (l_m is None and w_m is None and h_m is None) else
            'reference_partial'
        )
        try:
            solid = fit_box_solid(self.column_camera, prob, length_m=l_m, width_m=w_m, height_m=h_m)
        except Exception as error:
            return dict(solid=None, source=fit_source, reason=f'{type(error).__name__}: {error}',
                        seconds=float(self.clock() - started))
        return dict(solid=None if solid is None else solid.describe(), solid_object=solid,
                    source=fit_source if solid is None else solid.source,
                    reason=None if solid is not None else 'the box finder found no box in the column picture',
                    seconds=float(self.clock() - started))

    def _held_object_opening_margin_mm(self, q):
        """Signed horizontal margin (mm) of the gate's held_object_solid inside the measured container
        opening, reusing the exact solid and container model already carried by V177ClearanceGate."""
        gate = getattr(getattr(self.service, 'owner', None), 'clearance', None)
        fn = None if gate is None else getattr(gate, 'held_object_opening_margin_mm', None)
        if fn is None:
            return None
        try:
            val = fn(np.asarray(q, np.float64).reshape(-1))
        except Exception:
            return None
        return None if (val is None or not np.isfinite(float(val))) else float(val)

    def _over_box_solid(self, q):
        """Whether the held object (as modelled by V177ClearanceGate as held_object_solid) lies completely inside the
        opening of the measured container (margin >= 0, without an additional margin). Falls back to the footprint
        margin of the gripper centre if no held_object_solid is available, and None if no container was measured."""
        held_margin = self._held_object_opening_margin_mm(q)
        if held_margin is not None:
            self._last_over_box_info = (held_margin, 'gate_held_object_solid')
            return bool(held_margin >= 0.)
        margin = self._box_solid_margin_mm(q)
        if margin is None:
            self._last_over_box_info = (None, 'no_container_solid')
            return None
        self._last_over_box_info = (margin, 'legacy_jaw_point_no_held_solid')
        return bool(margin >= 0.)

    def _over_container(self, over_box, margin_mm, held_margin_mm):
        """over_box (_over_box_solid), and once per planning step: an object hardly smaller than the container never lies
        completely inside its opening; with the gripper inside it (margin_mm) and the object protruding by a few
        millimetres (held_margin_mm), it counts as inside after NEARLY_PLANS planning steps, and a larger object after
        RELEASE_DEFERRALS: the planner has centred and aligned it by then."""
        inside = bool(over_box is False and margin_mm is not None and margin_mm > 0. and held_margin_mm is not None)
        self.protruding = self.protruding + 1 if inside else 0
        self.nearly_inside = self.nearly_inside + 1 if inside and held_margin_mm >= -NEARLY_INSIDE_MM else 0
        return True if self.nearly_inside > NEARLY_PLANS or self.protruding > RELEASE_DEFERRALS else over_box

    def _box_solid_margin_mm(self, q):
        """Distance (mm) of the gripper centre inside the footprint of the measured container to the nearer of its two
        sides, negative outside; None if no container was measured or the gripper position is not available."""
        solid, camera = getattr(self.planner, 'box_solid', None), getattr(self.planner, 'camera', None)
        if solid is None or camera is None:
            return None
        try:
            jaw = np.asarray(camera.jaw(np.asarray(q, np.float64).reshape(1, 6)), np.float64).reshape(-1)[:2]
        except Exception:
            return None
        if not np.isfinite(jaw).all():
            return None
        return footprint_margin_mm(solid, jaw)

    def _jaw_heights(self):
        """Joint states [n, 6] -> gripper heights above the table (mm) from the clearance check of the service (the
        clearance in the records), or None if the service has none."""
        gate = getattr(getattr(self.service, 'owner', None), 'clearance', None)
        if gate is None:
            return None
        return lambda states: np.asarray([gate.clearance_mm(s) for s in np.asarray(states, np.float64).reshape(-1, 6)])

    def _forget_grasp(self, event, clearance=None):
        """When the grasp latch detects that nothing is held ('empty'), the planner discards the grasp: it aims the
        reopened gripper at the object again instead of moving it to the container, and a later opening near the
        container is not a released_over_box. With the gripper more than DROPPED_ABOVE_MM above the table (clearance,
        mm), the object fell to another position: the stored complete object is discarded as well (-> True)."""
        if event == 'empty' and self.planner is not None:
            self.planner.grasped = False
        if event == 'empty' and clearance is not None and clearance > DROPPED_ABOVE_MM:
            self.fish_axis = None
            return True
        return False

    def _after_failed_grasp(self, q, failed):
        """Moves the stored position of an object after a grasp that failed while no camera delivers an image. The object
        is then either still there, or the closing fingers have pushed it out sideways, and no image tells which: after
        the second failure, repeated grasps at the stored position succeeded in 1 of 14 development trials. The
        positions of SEARCH are tried in turn, until a camera delivers an image and the object is measured again. Only
        for an object that fits between the open fingers in any orientation: an elongated one is not pushed out at its
        middle. -> note for the record, None if nothing was changed."""
        from .blank_pictures import any_picture
        if not self.planner.committed_grasp or any_picture(self):
            self.failed = None
            return None
        stored, length_mm = self._column_fish_point(), (self.task_geometry or {}).get('object_length_mm')
        if not failed or stored is None or length_mm is None:
            return None
        if self.failed is None:
            opened = np.r_[np.asarray(q, np.float64)[:ARM], opens_to(self.task_geometry.get('grasp_jaw_reading'))]
            jaw = np.asarray(self.column_camera.jaw(opened[None]), np.float64)[0, :2]
            line = np.asarray(self.column_camera.jaw_line(opened[None]), np.float64)[0]
            if not (np.isfinite(line).all() and np.isfinite(jaw).all()
                    and float(length_mm) < float(self.column_camera.jaw_gap_mm(opened))):
                return None
            beside = np.array((-line[1], line[0]))                              # across the closing line, unit
            beside = beside if beside @ jaw < 0. else -beside                   # towards the base of the arm
            shift = .5 * float(length_mm) + .5 * float(self.column_camera.jaw_pad_width_mm()) + PUSHED_BESIDE_MM
            self.failed = dict(count=0, stored=stored[:2].copy(), beside=beside * shift / 1000.)
        self.failed['count'] += 1
        place = SEARCH[(self.failed['count'] - 1) % len(SEARCH)]
        position = self.failed['stored'] + place * self.failed['beside']
        moved = position - stored[:2]
        self.fish_axis = dict(self.fish_axis, **{
            k: np.r_[np.asarray(self.fish_axis[k], np.float64)[:2] + moved, np.asarray(self.fish_axis[k], np.float64)[2:]]
            for k in ('point', 'centre') if self.fish_axis.get(k) is not None})
        memory = getattr(self.wrist_memory, '_memory', None)
        if memory is not None and memory.get('place') is not None:
            memory['place'] = position.copy()
        return dict(failed_grasps=self.failed['count'], place=place, position_mm=(position * 1000.).round(1).tolist())

    def _fish_in_box(self):
        """Distance (mm) of the complete object, observed after the last grasp of the trial, inside the footprint of the
        measured container (negative outside); None without a measured container, before a grasp or without such an
        observation."""
        solid, kept = getattr(self.planner, 'box_solid', None), getattr(self, 'fish_axis', None)
        if solid is None or kept is None or getattr(self, 'grasp_s', None) is None or not kept['measured_s'] > self.grasp_s:
            return None
        return footprint_margin_mm(solid, kept['centre'])

    def _fish_in_box_by_wrist(self, plan):
        """The same for the position on the table at which the wrist camera detects the object: the external camera does
        not see into a container with high walls."""
        solid, law = getattr(self.planner, 'box_solid', None), plan.get('plane_law') or {}
        if (solid is None or getattr(self, 'grasp_s', None) is None or law.get('target_source') != 'wrist_camera'
                or law.get('target_xy_mm') is None):
            return None
        return footprint_margin_mm(solid, np.asarray(law['target_xy_mm'], np.float64) / 1000.)

    def _held_lower_mm(self, q):
        """By how much the object has been grasped lower than in the demonstrations (CLOSE_BELOW_MM)"""
        shown = (self.task_geometry or {}).get('grasp_jaw_mid_clearance_mm')
        if not self.planner.committed_grasp or shown is None:
            return 0.
        return max(0., float(shown) - self._jaw_mid_height_mm(q))

    def _let_go_height_mm(self):
        """Height of the gripper above the table (mm) at which it lets go: that of the demonstrations, lowered by as much
        as the object is held lower, as far as the walls of the container permit; None without a demonstrated one."""
        geometry = self.task_geometry or {}
        shown = geometry.get('let_go_jaw_mid_clearance_mm')
        if shown is None:
            return None
        above_walls = float(geometry.get('container_wall_height_mm') or 0.) + ABOVE_WALLS_MM
        return max(float(shown) - self.held_lower_mm, min(float(shown), above_walls))

    def _jaw_mid_height_mm(self, q):
        """Height of the fingertip midpoint above the table (mm), as measured by the planner."""
        camera = self.planner.camera
        return 1000. * float(np.asarray(camera.jaw(np.asarray(q, np.float64).reshape(1, 6)), np.float64)[0, 2] - float(camera.table_z))

    def _jaw_clearance_mm(self, q):
        """Gripper height above the table (mm) from the clearance check of the service, or None if it has none."""
        gate = getattr(getattr(self.service, 'owner', None), 'clearance', None)
        if gate is None:
            return None
        try:
            value = float(gate.clearance_mm(np.asarray(q, np.float64)))
        except Exception:
            return None
        return value if np.isfinite(value) else None

    def _can_forecast(self, state):
        if self.dynamics == 'commands':
            return True
        rt = getattr(getattr(self.service, 'owner', None), 'runtime', None)
        core = getattr(rt, 'core', None)
        return (
            core is not None
            and hasattr(core, 'lewm')
            and hasattr(state, 'memory')
            and hasattr(state, 'history')
            and hasattr(state, 'time')
        )

    def _at_dispatch(self, actor5, state):
        """Re-derive the pending segment at the measured configuration immediately before it is sent, and admit it with
        the SAME test (commands + predicted path) as at planning. If it is rejected:
        (1) solve the same 1-parameter bisection family again from the measured configuration (~10 calls of the check);
        (2) if no container is registered (rejection by the table), try the segment of the Actor;
        (3) otherwise hold the MEASURED configuration (all 6 joints equal to state.q: no motion, always admitted by the
        container check, even if a fitting error places the start inside the container)."""
        if self._final_hold:
            held = state.q[:, None, :].to(actor5).expand_as(actor5).clone()
            self.service.owner.runtime._physical(state.q, held)
            self.record.setdefault('dispatch', {})['final_admission'] = 'measured_pose_hold'
            return held
        if self.wrist_memory is not None:
            self.wrist_memory.finish(self.record, dispatch=True)
        record = self.record if isinstance(self.record, dict) else {}
        note = record.setdefault('dispatch', dict(recomputed=0))
        note['recomputed'] += 1
        if self.mode == 'shadow':
            note['rule'] = 'actor_at_measured_pose'
            return actor5
        age = None if self.planned_at_s is None else float(self.clock()) - self.planned_at_s
        if self.offset5 is None or age is None or not 0. <= age <= DISPATCH_MAX_AGE_S:
            raise RuntimeError(f'alignment CEM selection cannot be re-based at dispatch (plan age {age})')
        self._sync_clearance_solid(holding=bool((self.latch is not None and self.latch.holding) and not self.let_go))
        if record.get('reason') == 'grip_settling':
            note.update(rule='hold_measured_grip_settling', plan_age_s=age)
            out = self._jaws(state.q.unsqueeze(1).expand_as(actor5).clone())
        else:
            note.update(rule='actor_at_measured_pose_plus_planned_offset', plan_age_s=age)
            offset = self.offset5.to(actor5.device, actor5.dtype)
            if (self.planner is not None and self.planner.lower is not None and self.planner.upper is not None
                    and not record.get('selected_is_actor')):
                lower = torch.as_tensor(self.planner.lower[:ARM], dtype=actor5.dtype, device=actor5.device)
                upper = torch.as_tensor(self.planner.upper[:ARM], dtype=actor5.dtype, device=actor5.device)
                clamped = torch.maximum(lower, torch.minimum(upper, actor5[..., :ARM] + offset[..., :ARM]))
                offset = offset.clone()
                offset[..., :ARM] = clamped - actor5[..., :ARM]
            out = self._jaws(actor5 + offset)
        rt = self.service.owner.runtime
        gate = getattr(getattr(self.service, 'owner', None), 'clearance', None)
        solid_active = bool(gate is not None and (
            getattr(gate, 'container_solid_active', False) or getattr(gate, 'own_body_solid_active', False)
        ))
        q_meas_np = state.q[0].detach().double().cpu().numpy()

        forecast_fn = None
        if self._can_forecast(state):
            offsets_t = getattr(self, '_last_command_offsets', None)
            if offsets_t is None:
                offsets_t = torch.arange(5, dtype=torch.float64, device=state.q.device)[None] * 0.1
            forecast_fn = self._forecast(state, offsets_t)

        last_err = [None]

        def admissible_raw(commands_t, *, expected_path=None):
            exp_t = (
                None if expected_path is None
                else torch.as_tensor(np.asarray(expected_path), dtype=actor5.dtype, device=actor5.device)[None]
            )
            try:
                if exp_t is None:
                    rt._physical(state.q, commands_t)
                else:
                    try:
                        rt._physical(state.q, commands_t, expected_path=exp_t)
                    except TypeError as exc:
                        if 'expected_path' not in str(exc):
                            raise
                        rt._physical(state.q, commands_t)
                return True
            except Exception as exc:
                last_err[0] = exc
                return False

        def admit_cand(cand_t):
            if not admissible_raw(cand_t):
                return False
            cand_np = cand_t[0].detach().double().cpu().numpy()
            step_pos = float(getattr(gate, 'interpolation_step_position', PATH_INTERPOLATION_STEP_POSITION))
            if not solid_active or forecast_fn is None or is_stationary_block(q_meas_np, cand_np, step_position=step_pos):
                return True
            pred = np.asarray(forecast_fn(cand_np[None]), np.float64)
            return admissible_raw(cand_t, expected_path=pred[0, 1:])

        if admit_cand(out):
            self._last_sent_grip = float(out[0, -1, 5])
            return out

        refusal = getattr(last_err[0], 'refusal', None) or (None if gate is None else getattr(gate, 'last_refusal', None))
        if isinstance(refusal, dict):
            note['refusal'] = dict(refusal)

        # Re-solve the SAME 1-parameter bisection family from the measured pose (~10 gate calls).
        ctx = None if self.planner is None else getattr(self.planner, '_last_plane_context', None)
        if ctx is not None and self.column_camera is not None:
            prop_np = actor5[0].detach().double().cpu().numpy()
            f_use = forecast_fn
            if f_use is None:
                def f_use(cmds):
                    c = np.asarray(cmds, np.float64)
                    return np.concatenate([np.broadcast_to(q_meas_np, (len(c), 1, 6)), c], 1)
            q_hat0 = np.asarray(f_use(prop_np[None]), np.float64)[0, PREFIX]
            jaw_len = float(ctx['jaw_length_mm'])
            jaw0_mm, pitch0_rad, _ = _camera_jaw_pitch_and_jac_mm(
                self.column_camera, q_hat0[None], jaw_len, need_jac=False
            )
            disp_plane = dict(
                active=True,
                q_hat0=q_hat0,
                jaw0_mm=jaw0_mm[0],
                pitch0_rad=float(pitch0_rad[0]),
                jaw_length_mm=jaw_len,
                target_xy_mm=ctx['target_xy_mm'],
            )
            roll_ctx = ctx.get('roll')
            lo5, hi5, lo_k, hi_k = self.planner._plane_law_box(q_meas_np, prop_np, roll_ctx)

            def adm_np(c5, *, expected_path=None):
                ct = torch.as_tensor(np.asarray(c5), dtype=actor5.dtype, device=actor5.device)[None]
                return admissible_raw(ct, expected_path=expected_path)

            zero_fn = lambda p: np.zeros(len(p), np.float64)
            perr_fn = lambda p: (
                disp_plane['target_xy_mm'][None]
                - np.asarray(self.column_camera.jaw(np.asarray(p)[:, PREFIX]), np.float64)[:, :2] * 1000.0
            )
            sa = self.planner._plane_law_solid_avoid(
                q_meas_np, prop_np, disp_plane, roll_ctx, lo5, hi5, lo_k, hi_k,
                f_use, adm_np, perr_fn, zero_fn, zero_fn, zero_fn,
                wanted_rise_prop=float(ctx.get('wanted_rise_prop', 0.0)),
                pitch_target_rad=ctx.get('pitch_target_rad'),
                priority_on_bound=bool(ctx.get('priority_on_bound', False)),
            )
            if sa.get('best_idx') is not None:
                cand_raw = torch.as_tensor(sa['batch'][0], dtype=actor5.dtype, device=actor5.device)[None]
                for resolved in (self._jaws(cand_raw), cand_raw):
                    if admit_cand(resolved):
                        note.update(
                            refused=True,
                            fallback='resolved',
                            resolved_r_star_mm=sa.get('r_star_mm'),
                            resolved_checks=sa.get('checks'),
                        )
                        self._last_sent_grip = float(resolved[0, -1, 5])
                        return resolved

        # Legacy table-only fallback when no container solid is active: try Actor before hold.
        if not solid_active:
            actor_cand = self._jaws(actor5.clone())
            if admit_cand(actor_cand):
                note.update(refused=True, fallback='actor')
                self._last_sent_grip = float(actor_cand[0, -1, 5])
                return actor_cand

        # Hold at the MEASURED pose (all 6 joints = state.q: moves nothing and is always admitted
        # by the container solid, even when fit error places the start inside the solid).
        held_all = state.q[:, None, :].to(actor5.device, actor5.dtype).expand_as(actor5).clone()
        if admissible_raw(held_all):
            note.update(refused=True, fallback='hold')
            self._last_sent_grip = float(held_all[0, -1, 5])
            return held_all

        held_arm = actor5.clone()
        held_arm[..., :ARM] = state.q[:, None, :ARM].to(actor5.device, actor5.dtype)
        held_arm_j = self._jaws(held_arm)
        if admissible_raw(held_arm_j):
            note.update(refused=True, fallback='hold')
            self._last_sent_grip = float(held_arm_j[0, -1, 5])
            return held_arm_j

        note.update(refused=True, fallback='none')
        self._last_sent_grip = float(out[0, -1, 5])
        return out

    def _jaws(self, block):
        """The segment with the gripper commands of this planning step: the five commands of the grasp latch, the hold
        of a deferred closing command, or its own."""
        if self.grip_override is not None:
            jaw = torch.as_tensor(self.grip_override, dtype=block.dtype, device=block.device).reshape(1, 5, 1)
            return torch.cat((block[..., :ARM], jaw), -1)
        if self.grip_hold is not None:
            return torch.cat((block[..., :ARM], torch.full_like(block[..., ARM:], self.grip_hold)), -1)
        return block
