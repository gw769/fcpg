"""align_roll (11/03): with the jaws open and aimed at
the fish, the alignment CEM also turns the wrist roll so the jaws close across the fish: the fish's axis from the column
picture and the jaw line by forward kinematics, both on the table."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from fcpg.v21_alignment_cem import (ARM, ARM_JOINT_NAMES, COLUMN_SCHEMA, MAX_ROLL_OFFSET, ROLL, WAY_UNKNOWN_PLANS,
                                    AlignmentCEM, AlignmentCEMAdapter, ColumnCamera, GeometricResponse, WristResponse,
                                    _camera_can_fast_fk, _camera_jaw_pitch_and_jac_fd_mm, across_deg, arc_from_across,
                                    fish_on_table, load_column_camera)

JACOBIAN4 = np.asarray([[-5.5, -1.5, -2.0, -1.2],
                        [5.0, -2.3, -3.9, -3.6]])          # the 10/11 fit's four searched joints (as test_v21_cem_teacher)
RATE = .0178                                               # rad of the wrist picture per roll unit (the geometry, 11/03)
DEG = 1.69                                                 # degrees of the jaw line per roll unit (the robot's calibration)
SCALE = 1500.                                              # wrist px per metre on the table at the fish
Q = np.asarray([-24.6, 26.2, 3.9, 53.9, -46.5, 30.])


class Arm:
    """The jaw midpoint moves with lift (x), pan (y) and elbow (z); pitch moves with wrist_flex (j3); the jaw line
    turns DEG degrees per roll unit about the vertical; the fingertips are 1.5 mm apart per gripper unit."""
    def forward_anchors(self, states):
        s = np.asarray(states, np.float64).reshape(-1, 6)
        centre = np.stack((.25 + .001 * s[:, 1], .001 * s[:, 0], .05 + .001 * s[:, 2]), 1)
        yaw = np.radians(DEG * s[:, ROLL])
        half = .00075 * s[:, 5:6] * np.stack((np.cos(yaw), np.sin(yaw), np.zeros(len(s))), 1)
        return np.stack((centre, centre + half, centre - half), 1)

    def gripper_pitch(self, states):
        return .01 * np.asarray(states, np.float64).reshape(-1, 6)[:, 3]


def camera():
    """Looking straight down from 1 m above the base: 4.4 mm of the table per letterbox224 pixel at the fish."""
    return ColumnCamera(np.r_[np.pi, 0., 0., 0., 0., 1., np.log(224.)], (224, 224), (224, 224), 0., Arm())


@dataclass(frozen=True)
class TurningGeometry(GeometricResponse):
    """The roll turns every point of the picture about the jaw midpoint by RATE per unit; the other joints shift every
    point alike; table_point places wrist offsets on the table at SCALE px/m."""
    def local(self, q, offset_px):
        x, y = np.asarray(offset_px, np.float64)
        return WristResponse(np.c_[JACOBIAN4, RATE * np.asarray((-y, x))], 0, 'turning')

    def table_point(self, q, offset_px, plane_z=None):
        jaw = camera().jaw(np.asarray(q, np.float64)[None])[0]
        off = np.asarray(offset_px, np.float64) / SCALE
        return np.array((jaw[0] + off[0], jaw[1] + off[1], 0. if plane_z is None else float(plane_z))), 1000. / SCALE


def geometry():
    return TurningGeometry(np.r_[200., np.zeros(11)], None)


def follows_commands(q):
    """An ideal LeWM: every read-back is the command before it."""
    return lambda commands: np.concatenate((np.repeat(q[None, None], len(commands), 0), np.asarray(commands)), 1)


def token(dx_px=0., dy_px=0.):
    return np.asarray([1., 1., dx_px / 224., dy_px / 224., .3, .1, 1., 0.])


def fish(degrees_from_the_jaw_line, length_m=.08, width_m=.02):
    """A fish on the table lying this far (degrees) from the jaw line at Q."""
    yaw = np.radians(DEG * Q[ROLL] + degrees_from_the_jaw_line)
    return dict(centre=np.zeros(2), direction=np.asarray((np.cos(yaw), np.sin(yaw))), length_m=length_m, width_m=width_m)


def proposal(grip_last=30.):
    block = np.repeat(Q[None], 5, 0)
    block[:, 5] = np.linspace(Q[5], grip_last, 5)
    return block


TEST_TASK_GEOM = dict(object_length_mm=103.43, object_width_mm=32.44, grasp_jaw_gap_mm=20.68,
                      closing_band_low_mm=-0.17, closing_band_high_mm=6.58, container_wall_height_mm=80.45)


def cem(**options):
    options.setdefault('task_geometry', TEST_TASK_GEOM)
    return AlignmentCEM(geometry(), column_camera=camera(), seed=3, **options)


def plan(planner, axis, *, grip_last=30., seen=True, fish_point=None):
    return planner.plan(Q, proposal(grip_last), token() if seen else None, follows_commands(Q), lambda c: True,
                        commit=False, fish_axis=axis, fish_point=fish_point)


def outline(cog=(112., 112.), axis=(1., 0.), length=20., width=5.):
    return dict(visible=True, cog_px=list(cog), axis_px=list(axis), length_px=length, width_px=width)


def test_the_fish_lies_on_the_table_from_its_column_outline():
    on_table = fish_on_table(camera(), outline())
    assert on_table['length_m'] == pytest.approx(20 * .985 / 224)                  # 88 mm
    assert np.allclose(np.abs(on_table['direction']), [1., 0.]) and np.allclose(on_table['centre'], 0., atol=1e-9)
    upright = fish_on_table(camera(), outline(axis=(0., 1.)))                       # the picture's y is the table's -y
    assert np.allclose(np.abs(upright['direction']), [0., 1.])
    from fcpg.v21_alignment_cem import FISH_LENGTH_AGREE
    min_len_m = (1. - FISH_LENGTH_AGREE) * TEST_TASK_GEOM['object_length_mm'] / 1000.
    max_len_m = (1. + FISH_LENGTH_AGREE) * TEST_TASK_GEOM['object_length_mm'] / 1000.
    assert fish_on_table(camera(), outline(length=40.), max_length_m=max_len_m) is None  # 176 mm > 1.25 * 103.43 mm
    assert fish_on_table(camera(), outline(length=14.), min_length_m=min_len_m) is None  # 61.6 mm < 0.75 * 103.43 mm
    assert fish_on_table(camera(), outline(width=18.)) is not None                       # a short outline still gives a position
    assert fish_on_table(camera(), dict(visible=False)) is None and fish_on_table(camera(), None) is None


def test_the_arc_from_across_and_the_angle_across():
    lines = np.asarray([[1., 0.], [0., 1.], [np.sqrt(.5), np.sqrt(.5)], [np.cos(.05), np.sin(.05)]])
    along_x = dict(direction=np.asarray((1., 0.)), length_m=.08)
    # the ends' arc to lying across: even per degree, near a fish lying along the jaws too
    assert np.allclose(arc_from_across(along_x, lines), [.04 * np.pi / 2, 0., .04 * np.pi / 4, .04 * (np.pi / 2 - .05)])
    assert np.allclose(across_deg(along_x, lines), [0., 90., 45., np.degrees(.05)])
    line = camera().jaw_line(np.r_[Q[:5], 2.][None])                               # the jaws shut: still their line
    assert np.allclose(line, [[np.cos(np.radians(DEG * Q[ROLL])), np.sin(np.radians(DEG * Q[ROLL]))]])


def test_without_the_switch_the_roll_stays_the_actors():
    selected, record = plan(cem(), fish(0.))
    assert np.array_equal(selected[:, ROLL], proposal()[:, ROLL]) and 'roll' not in record


def test_a_fish_lying_off_the_normal_turns_the_roll_to_lay_the_jaws_across():
    selected, record = plan(cem(align_roll=True), fish(70.))      # the nearer normal is 20 degrees back
    roll = record['roll']
    assert roll['turn_rad'] == pytest.approx(np.radians(-20.))
    assert roll['rate_rad_per_unit'] == pytest.approx(np.radians(DEG))
    assert roll['across_deg_proposal'] == pytest.approx(70.)
    turned = selected[-1, ROLL] - proposal()[-1, ROLL]
    assert turned == pytest.approx(-20. / DEG, abs=2.)
    assert roll['across_deg_selected'] > 85. and roll['selected_arc'] < roll['proposal_arc'] - 5.
    assert not record['selected_is_actor'] and roll['units'] == 'mm'
    # the other side of the normal turns the other way
    selected, record = plan(cem(align_roll=True), fish(110.))
    assert selected[-1, ROLL] - proposal()[-1, ROLL] == pytest.approx(20. / DEG, abs=2.)


def test_a_fish_lying_along_the_jaws_turns_as_far_as_a_block_may():
    selected, record = plan(cem(align_roll=True), fish(5.))       # the nearer normal 85 degrees back
    assert selected[-1, ROLL] - proposal()[-1, ROLL] == pytest.approx(-MAX_ROLL_OFFSET, abs=1e-6)
    assert record['roll']['across_deg_selected'] > record['roll']['across_deg_proposal'] + 25.


def test_a_fish_lying_across_the_jaws_keeps_the_roll():
    selected, record = plan(cem(align_roll=True), fish(90.))
    assert record['roll']['proposal_arc'] == pytest.approx(0., abs=1e-6)
    assert abs(selected[-1, ROLL] - proposal()[-1, ROLL]) < 2.


@pytest.mark.parametrize('width, turned', ((.09, -20. / DEG), (.15, 0.)))
def test_a_held_object_longer_than_the_container_is_wide_is_laid_along_it(width, turned):
    from fcpg.v21_alignment_cem import BoxSolid, GripLatch
    planner = cem(align_roll=True, steer_approach=True)                  # the object is 103 mm long
    planner.grip_latch = latch = GripLatch(encoder_resolution=.08, hold_squeeze=9.588)
    q = np.r_[Q[:5], 10.]
    for _ in range(2):
        latch.step(10., np.zeros(5), 0., False)
    planner.box_solid = BoxSolid(tuple(camera().jaw(q[None])[0, :2]), np.radians(DEG * Q[ROLL] + 70.), .2, width, .08, 1., 9)
    selected, record = planner.plan(q, np.repeat(q[None], 5, 0), token(), follows_commands(q), lambda c: True,
                                    commit=False, box_token=token(), latch_event='hold')
    assert record['aimed_by'] == 'box_solid'
    assert selected[-1, ROLL] - q[ROLL] == pytest.approx(turned, abs=2.)
    assert (record['roll']['across_deg_selected'] > 85.) if turned else 'roll' not in record


def test_a_close_waits_while_the_fish_lies_along_the_jaws():
    # The close gate is evaluated at measured Q; mock token() has L=44.8mm (<45mm gap at exact 0 deg) vs
    # W*sin(15)+L*cos(15)=47.1mm (>45mm gap) when lying near-along the jaws at 15 deg.
    planner = cem(align_roll=True)
    selected, record = plan(planner, fish(15.), grip_last=10.)
    assert record['closing'] and not record['close_gate']['aimed']
    assert record['close_gate']['tol_close_mm'] < 0.                               # rotated fish wider than open gap
    assert record['close_deferred'] and np.allclose(selected[:, 5], Q[5])          # the jaws held open
    selected, record = plan(cem(align_roll=True), fish(90.), grip_last=10.)
    assert record['closing'] and record['close_gate']['aimed'] and not record['close_deferred']


def test_the_column_leading_the_jaws_turns_the_roll_on_the_way():
    jaw = camera().jaw(Q[None])[0]
    selected, record = plan(cem(align_roll=True), fish(60.), seen=False, fish_point=jaw + np.r_[.02, .01, 0.])
    assert record['aimed_by'] == 'column_fish' and record['roll']['units'] == 'mm'
    assert record['roll']['scale_per_m'] == 1000.
    assert selected[-1, ROLL] - proposal()[-1, ROLL] < -5.


def test_the_column_leads_while_the_jaws_are_far_from_its_fish_whatever_the_wrist_reports():
    # 11/03 rollb trials 2-5: the wrist finder reported a fish in every picture while the column fish lay far away
    jaw = camera().jaw(Q[None])[0]
    selected, record = plan(cem(align_roll=True), fish(60.), fish_point=jaw + np.r_[.15, .08, 0.])
    assert record['aimed_by'] == 'column_fish' and record['column_leads_far'] and record['units'] == 'mm'
    assert record['column_fish_from_jaws_mm'] == pytest.approx(170., abs=1.)
    # near it, the wrist aims the jaws (and turns the roll) in table-plane mm
    selected, record = plan(cem(align_roll=True), fish(60.), fish_point=jaw + np.r_[.05, .03, 0.])
    assert record['aimed_by'] == 'wrist' and not record['column_leads_far'] and record['roll']['units'] == 'mm'
    # without a column fish the wrist aims in table-plane mm
    selected, record = plan(cem(align_roll=True), fish(60.))
    assert record['aimed_by'] == 'wrist' and record['column_fish_from_jaws_mm'] is None


def test_the_search_reaches_without_max_offset_on_linear_plane_law():
    from fcpg.v21_alignment_cem import MAX_OFFSET
    jaw = camera().jaw(Q[None])[0]
    selected, record = plan(cem(), None, seen=False, fish_point=jaw + np.r_[.0, .05, 0.])
    assert record['aimed_by'] == 'column_fish' and record['plane_law']['active']
    moved = selected[-1, 0] - proposal()[-1, 0]
    assert abs(moved) > MAX_OFFSET[0] and record['plane_law']['bound_by'] == 'none'


def test_a_close_far_from_the_column_fish_waits():
    jaw = camera().jaw(Q[None])[0]
    selected, record = plan(cem(align_roll=True), fish(90.), grip_last=10., fish_point=jaw + np.r_[.15, .08, 0.])
    assert record['closing'] and record['aimed_by'] == 'column_fish'
    assert record['close_deferred'] and np.allclose(selected[:, 5], Q[5])          # the jaws held open


def test_the_switch_needs_the_geometry_and_the_column_camera():
    with pytest.raises(ValueError):
        AlignmentCEM(WristResponse(np.c_[JACOBIAN4, np.zeros(2)], 0, 'measured'), align_roll=True,
                     column_camera=camera())
    with pytest.raises(ValueError):
        AlignmentCEM(geometry(), align_roll=True)
    with pytest.raises(ValueError):
        AlignmentCEM(geometry(), align_roll=1, column_camera=camera())


def test_no_fish_axis_leaves_the_roll_and_says_why():
    selected, record = plan(cem(align_roll=True), None)
    assert record['roll'] == dict(reason='no_fish_axis') and np.array_equal(selected[:, ROLL], proposal()[:, ROLL])
    assert ARM == 5


def test_a_fish_of_which_no_camera_shows_the_way_is_taken_in_the_end():
    planner = cem(align_roll=True)

    def close(axis):
        return planner.plan(Q, proposal(10.), token(), follows_commands(Q), lambda c: True, commit=True, fish_axis=axis)[1]
    for _ in range(WAY_UNKNOWN_PLANS):
        record = close(None)
        assert record['close_gate']['reason'] == 'no_fish_axis' and record['close_deferred']
    record = close(None)                                                           # as if it lay across the jaws
    assert record['close_gate']['axis_source'] == 'unknown' and record['close_gate']['aimed'] and not record['close_deferred']
    assert close(fish(15.))['close_deferred'] and planner.way_unknown == 0         # shown again: the way it lies counts
    assert close(None)['close_deferred']


class Service:
    def __init__(self):
        self.targets = None

    def show(self, column):
        self.targets = dict(targets=dict(pickup=dict(column=column)))


def test_the_axis_is_kept_from_the_last_outline_of_the_whole_fish():
    adapter = AlignmentCEMAdapter.__new__(AlignmentCEMAdapter)
    adapter.planner, adapter.column_camera, adapter.clock = cem(align_roll=True), camera(), iter(range(100)).__next__
    adapter.service, adapter.fish_axis, adapter.task_geometry = Service(), None, dict(TEST_TASK_GEOM)
    adapter.service.show(dict(visible=False))
    axis0, note0 = adapter._fish_axis()
    assert axis0 is None and note0['outline'] == 'no_outline' and note0['axis_source'] == 'none'
    adapter.service.show(outline())                                             # whole: 88 mm in [77.6, 129.3] mm
    axis, note = adapter._fish_axis()
    assert note['outline'] == 'whole' and note['axis_source'] == 'column' and np.allclose(np.abs(axis['direction']), [1., 0.])
    adapter.service.show(outline(axis=(0., 1.), length=10.))                    # half hidden (44 mm < 77.6): kept
    axis, note = adapter._fish_axis()
    assert note['outline'] == 'short_ignored' and np.allclose(np.abs(axis['direction']), [1., 0.])
    adapter.service.show(outline(axis=(0., 1.), length=22.))                    # pushed, whole (96.7 mm): updated
    axis, note = adapter._fish_axis()
    assert note['outline'] == 'whole' and np.allclose(np.abs(axis['direction']), [0., 1.])


def test_the_jaws_are_led_to_the_kept_whole_fish_not_to_a_jump():
    # 11/03 rolld trial 1: once a whole fish is kept, a later short/occluded blob does not overwrite its position
    adapter = AlignmentCEMAdapter.__new__(AlignmentCEMAdapter)
    adapter.planner, adapter.column_camera, adapter.clock = cem(), camera(), iter(range(100)).__next__
    adapter.service, adapter.fish_axis, adapter.task_geometry = Service(), None, dict(TEST_TASK_GEOM)
    adapter.service.show(outline(cog=(112., 112.)))
    assert adapter._fish_axis()[0] is None                       # no align_roll: the roll gets nothing ...
    assert np.allclose(adapter._column_fish_point()[:2], 0., atol=1e-9)      # ... the jaws are led to the fish
    adapter.service.show(outline(cog=(40., 40.), length=8.))                 # partial blob: 35 mm < 77.6 mm
    adapter._fish_axis()
    assert np.allclose(adapter._column_fish_point()[:2], 0., atol=1e-9)      # kept where the whole fish was
    adapter.service.show(outline(cog=(122., 112.)))                          # pushed 44 mm, whole: followed
    adapter._fish_axis()
    assert adapter._column_fish_point()[0] == pytest.approx(10 * .985 / 224)
    adapter.fish_axis = None                                                  # no whole fish yet: a short one is used
    adapter.service.show(outline(cog=(40., 40.), length=8.))
    axis_s, note_s = adapter._fish_axis()
    assert axis_s is None and note_s['outline'] == 'incomplete' and adapter._column_fish_point() is not None


def test_an_outline_that_is_too_long_gives_the_position_until_there_is_a_better_one():
    adapter = AlignmentCEMAdapter.__new__(AlignmentCEMAdapter)
    adapter.planner, adapter.column_camera, adapter.clock = cem(align_roll=True), camera(), iter(range(100)).__next__
    adapter.service, adapter.fish_axis, adapter.task_geometry = Service(), None, dict(TEST_TASK_GEOM)
    adapter.service.show(outline(cog=(122., 112.), length=40.))                 # 176 mm > 129.3 mm
    axis, note = adapter._fish_axis()
    assert not axis['whole'] and note['outline'] == 'incomplete'
    assert adapter._column_fish_point()[0] == pytest.approx(10 * .985 / 224)
    adapter.service.show(outline())                                             # a whole one replaces it
    assert adapter._fish_axis()[1]['outline'] == 'whole' and np.allclose(adapter._column_fish_point()[:2], 0., atol=1e-9)
    adapter.service.show(outline(cog=(122., 112.), length=40.))                 # and is not replaced by a long one
    assert adapter._fish_axis()[1]['outline'] == 'no_outline' and np.allclose(adapter._column_fish_point()[:2], 0., atol=1e-9)
    adapter.fish_axis = None
    adapter.service.show(outline(length=70.))                                   # 308 mm: more than twice the limit
    assert adapter._fish_axis()[1]['outline'] == 'no_outline' and adapter._column_fish_point() is None


def test_a_localization_that_only_the_second_finder_confirms_counts_for_an_object_not_localized_before():
    adapter = AlignmentCEMAdapter.__new__(AlignmentCEMAdapter)
    adapter.planner, adapter.column_camera, adapter.clock = cem(align_roll=True), camera(), iter(range(100)).__next__
    adapter.service, adapter.fish_axis, adapter.task_geometry = Service(), None, dict(TEST_TASK_GEOM)
    adapter.service.show(dict(visible=False, confirmed=outline(cog=(122., 112.))))
    assert adapter._fish_axis()[1]['outline'] == 'whole'
    assert adapter._column_fish_point()[0] == pytest.approx(10 * .985 / 224)
    adapter.service.show(dict(visible=False, confirmed=outline(cog=(132., 112.))))      # localized: only a certain one
    assert adapter._fish_axis()[1]['outline'] == 'no_outline'
    assert adapter._column_fish_point()[0] == pytest.approx(10 * .985 / 224)


MODEL = Path(__file__).resolve().parents[1] / 'third_party/so_arm100/Simulation/SO101/so101_new_calib.xml'


def unit(v):
    return v / np.linalg.norm(v)


def test_the_hinges_turn_the_jaws_past_the_model_range():
    pytest.importorskip('mujoco')
    from fcpg.so101_kinematics import SO101MuJoCoKinematics, normalized_positions_to_mujoco_qpos
    kinematics = SO101MuJoCoKinematics(MODEL)
    states = np.asarray([Q, [0., -97.6, 98.8, 62.7, -51.3, 30.]])
    qpos = normalized_positions_to_mujoco_qpos(states, kinematics.all_joint_ranges)
    assert np.allclose(kinematics.forward_anchors_qpos(qpos), kinematics.forward_anchors(states))
    edge, beyond = qpos[:1].copy(), qpos[:1].copy()
    edge[0, ROLL] = kinematics.all_joint_ranges[ROLL][0]
    beyond[0, ROLL] = edge[0, ROLL] - .2
    tips = [a[0, 1] - a[0, 2] for a in (kinematics.forward_anchors_qpos(edge), kinematics.forward_anchors_qpos(beyond))]
    assert np.degrees(np.arccos(unit(tips[0]) @ unit(tips[1]))) == pytest.approx(np.degrees(.2), abs=.5)


def calibrated_camera(tmp_path, **options):
    """A column camera with a robot calibration whose wrist roll turns further than the model's."""
    from fcpg.so101_kinematics import SO101MuJoCoKinematics
    ranges = np.asarray(SO101MuJoCoKinematics(MODEL).all_joint_ranges)[:ARM]
    # the model's ranges in motor counts, the roll as wide as the robot's (11/03: 122-3972, +-169 degrees)
    counts = 2047. + ranges * 4096. / (2 * np.pi)
    calibration = {name: dict(range_min=float(low), range_max=float(high)) for name, (low, high) in
                   zip(ARM_JOINT_NAMES, counts)}
    calibration['wrist_roll'] = dict(range_min=122, range_max=3972)
    (tmp_path / 'robot.json').write_text(json.dumps(calibration))
    (tmp_path / 'camera.json').write_text(json.dumps(dict(
        schema=COLUMN_SCHEMA, model=str(MODEL), conversion='robot_calibration',
        robot_calibration=str(tmp_path / 'robot.json'), params=[np.pi, 0., 0., 0., 0., 1., float(np.log(224.))],
        working_size=[224, 224], raw_size=[224, 224], table_z_m=0.)))
    return load_column_camera(tmp_path / 'camera.json', **options)


def test_the_exact_arm_model_is_used_when_the_jaw_reads_the_whole_range(tmp_path):
    pytest.importorskip('mujoco')
    camera = calibrated_camera(tmp_path, unclipped_jaw=True)
    assert _camera_can_fast_fk(camera) and not _camera_can_fast_fk(calibrated_camera(tmp_path))
    low, high = [-60.] * 4 + [-99., 0.], [60.] * 4 + [99., 40.]
    states = np.random.default_rng(0).uniform(low, high, (20, 6))
    for exact, stepped in zip(camera.jaw_pitch_and_jac_mm(states, 100.),
                              _camera_jaw_pitch_and_jac_fd_mm(camera, states, 100.)):
        assert np.allclose(exact, stepped, atol=1e-5)


def test_the_column_camera_jaw_line_reads_the_robots_whole_roll(tmp_path):
    pytest.importorskip('mujoco')
    camera = calibrated_camera(tmp_path)
    within = np.asarray([[0., -97.6, 98.8, 62.7, -51.3, 30.]])
    hinges = camera.to_hinges(within)
    assert hinges[0, ROLL] == pytest.approx(np.deg2rad((122 + (within[0, ROLL] + 100) / 200 * 3850 - 2047) * 360 / 4096))
    assert np.allclose(camera.kinematics.forward_anchors_qpos(hinges), camera.kinematics.forward_anchors(
        camera.to_model_units(within)))
    # roll -99 is 167.5 degrees on this robot, past the model's 157: the line still turns there
    rolls = np.repeat(within, 3, 0)
    rolls[:, ROLL] = (-90., -95., -99.)
    lines = camera.jaw_line(rolls)
    turns = np.degrees(np.arccos(np.clip(np.sum(lines[1:] * lines[:-1], 1), -1., 1.)))
    assert np.all(turns > 4.)


def test_the_wrist_reference_is_the_column_s_far_from_the_fish_and_its_own_near_it():
    from types import SimpleNamespace
    column_reference = object()
    encoder = SimpleNamespace(reference_of=column_reference)
    adapter = AlignmentCEMAdapter.__new__(AlignmentCEMAdapter)
    adapter.planner, adapter.column_camera, adapter.clock = cem(), camera(), iter(range(100)).__next__
    adapter.service, adapter.fish_axis, adapter.task_geometry = Service(), None, dict(TEST_TASK_GEOM)
    adapter.service.owner = SimpleNamespace(object_relative=encoder)
    adapter.column_reference_of = column_reference
    jaw = camera().jaw(Q[None])[0]
    adapter.fish_axis = dict(point=jaw + np.r_[.3, 0., 0.], centre=(jaw + np.r_[.3, 0., 0.])[:2],
                             direction=np.r_[1., 0.], length_m=.08, measured_s=0.)
    assert adapter._choose_wrist_reference(Q) == 'column' and encoder.reference_of is column_reference
    adapter.fish_axis = dict(adapter.fish_axis, point=jaw + np.r_[.05, 0., 0.])          # 50 mm: the wrist's own
    assert adapter._choose_wrist_reference(Q) == 'wrist' and encoder.reference_of is None
    adapter.fish_axis = dict(adapter.fish_axis, point=jaw + np.r_[.3, 0., 0.])
    shut = Q.copy()
    shut[5] = 5.                                                                         # jaws shut: the wrist's own
    assert adapter._choose_wrist_reference(shut) == 'wrist' and encoder.reference_of is None
    assert adapter._choose_wrist_reference(Q) == 'column' and encoder.reference_of is column_reference
    adapter.column_reference_of = None                                                   # no text finder: no choice
    assert adapter._choose_wrist_reference(Q) is None


def test_a_close_at_the_fish_off_the_jaw_centre_is_lowered_and_held_while_high():
    # With the object off-centre the Actor's close lowers toward the demonstrated closing band and waits above band_high
    band_high = TEST_TASK_GEOM['closing_band_high_mm']
    heights = lambda states: 50. + np.asarray(states, np.float64).reshape(-1, 6)[:, 2]     # mm; the elbow lowers them
    selected, record = cem().plan(Q, proposal(10.), token(35., 0.), follows_commands(Q), lambda c: True, commit=False,
                                  jaw_height=heights, fish_axis=fish(90.))
    assert record['closing'] and isinstance(record.get('descend'), dict)
    assert record['descend']['proposal_close_height_mm'] == pytest.approx(53.9)
    assert record['descend']['selected_close_height_mm'] < record['descend']['proposal_close_height_mm']   # lowered
    # When still above closing_band_high_mm at the physical joint bound, the close is held back.
    very_high = lambda states: 170. + np.asarray(states, np.float64).reshape(-1, 6)[:, 2]
    p_lim = cem()
    p_lim.lower, p_lim.upper = np.array([-100.] * 5 + [0.]), np.array([100.] * 6)
    held_sel, held_rec = p_lim.plan(Q, proposal(10.), token(0., 0.), follows_commands(Q), lambda c: True, commit=False,
                                    jaw_height=very_high, fish_axis=fish(90.))
    assert held_rec['descend']['selected_close_height_mm'] < held_rec['descend']['proposal_close_height_mm']
    assert held_rec['descend']['selected_close_height_mm'] > band_high
    assert held_rec['close_deferred'] and np.allclose(held_sel[:, 5], Q[5])            # the jaws held open


def test_a_slow_close_across_the_open_line_is_a_close_and_a_high_close_lowers_without_far_scale():
    from fcpg.v21_alignment_cem import OPEN_GRIP
    heights = lambda states: 50. + np.asarray(states, np.float64).reshape(-1, 6)[:, 2]
    q = Q.copy()
    q[5] = OPEN_GRIP + 1.9                                       # half shut; the Actor takes it 2 units further
    block = np.repeat(q[None], 5, 0)
    block[:, 5] = np.linspace(q[5], OPEN_GRIP - .1, 5)
    selected, record = cem().plan(q, block, token(0., 0.), follows_commands(q), lambda c: True, commit=False,
                                  jaw_height=heights)
    assert record['closing'] and record['close_deferred'] and np.allclose(selected[:, 5], q[5])
    assert 'search_scale' not in record and record['plane_law']['active']


def test_close_gate_judges_measured_pose_not_forecast():
    # The geometric close gate evaluates at measured `q`, NOT forecast `q_chk`.
    # (1) Off-target at measured `q` (token shifted 35 px -> ~35 mm > tol_close): even when forecast jumps to target,
    #     the close MUST be deferred (jaws stay open at Q[5]) while the arm moves toward the fish.
    selected, record = cem(align_roll=True).plan(Q, proposal(10.), token(0., 35.), follows_commands(Q),
                                                 lambda c: True, commit=False, fish_axis=fish(90.))
    assert record['closing'] and record['close_gate']['pose'] == 'measured'
    assert not record['close_gate']['aimed']
    assert record['close_deferred'] and np.allclose(selected[:, 5], Q[5])
    # (2) On-target at measured `q` (token at 0, 0): even when forecast drifts away from target, close is admitted.
    def drifting_forecast(batch):
        paths = follows_commands(Q)(batch)
        paths[:, 1:, 0] += 25.0
        return paths
    sel_ok, rec_ok = cem(align_roll=True).plan(Q, proposal(10.), token(0., 0.), drifting_forecast, lambda c: True,
                                               commit=False, fish_axis=fish(90.))
    assert rec_ok['closing'] and rec_ok['close_gate']['pose'] == 'measured'
    assert rec_ok['close_gate']['aimed'] and not rec_ok['close_deferred']
    assert sel_ok[-1, 5] == pytest.approx(10.)


def test_close_height_gate_judges_measured_clearance_not_forecast():
    # The height shutting condition reads measured clearance at `q` against closing_band_high_mm (6.58 mm).
    band_high = TEST_TASK_GEOM['closing_band_high_mm']
    # (1) Measured clearance at Q is 25 mm (> band_high), even though forecast descends to 4 mm -> MUST defer!
    def h_high_at_q(states):
        s = np.asarray(states, np.float64).reshape(-1, 6)
        return np.where(np.all(np.isclose(s, Q, atol=1e-6), axis=1), 25.0, 4.0)
    sel_h, rec_h = cem(align_roll=True).plan(Q, proposal(10.), token(0., 0.), follows_commands(Q), lambda c: True,
                                             commit=False, jaw_height=h_high_at_q, fish_axis=fish(90.))
    assert rec_h['close_gate']['aimed']
    assert rec_h['descend']['measured_close_height_mm'] == pytest.approx(25.0)
    assert rec_h['descend']['selected_close_height_mm'] <= band_high
    assert rec_h['descend']['held_back_high'] and rec_h['close_deferred']
    assert np.allclose(sel_h[:, 5], Q[5])
    # (2) Measured clearance at Q is 5 mm (<= band_high), even if forecast rises to 25 mm -> MUST NOT defer on height!
    def h_low_at_q(states):
        s = np.asarray(states, np.float64).reshape(-1, 6)
        return np.where(np.all(np.isclose(s, Q, atol=1e-6), axis=1), 5.0, 25.0)
    sel_l, rec_l = cem(align_roll=True).plan(Q, proposal(10.), token(0., 0.), follows_commands(Q), lambda c: True,
                                             commit=False, jaw_height=h_low_at_q, fish_axis=fish(90.))
    assert rec_l['close_gate']['aimed']
    assert rec_l['descend']['measured_close_height_mm'] == pytest.approx(5.0)
    assert not rec_l['descend']['held_back_high'] and not rec_l['close_deferred']
    assert sel_l[-1, 5] == pytest.approx(10.)


def test_far_target_is_cut_to_reach_with_direction_kept():
    # A wanted shift > PLANE_LAW_REACH_MM (100 mm) is scaled to reach with direction preserved.
    import fcpg.v21_alignment_cem as cem_mod
    class WideArm(Arm):
        def forward_anchors(self, states):
            s = np.asarray(states, np.float64).reshape(-1, 6)
            centre = np.stack((.25 + .003 * s[:, 1], .003 * s[:, 0], .05 + .003 * s[:, 2]), 1)
            yaw = np.radians(DEG * s[:, ROLL])
            half = .00075 * s[:, 5:6] * np.stack((np.cos(yaw), np.sin(yaw), np.zeros(len(s))), 1)
            return np.stack((centre, centre + half, centre - half), 1)
    cam = ColumnCamera(np.r_[np.pi, 0., 0., 0., 0., 1., np.log(224.)], (224, 224), (224, 224), 0., WideArm())
    planner = AlignmentCEM(geometry(), column_camera=cam, seed=3)
    jaw0 = cam.jaw(Q[None])[0]
    target_dir = np.array([3.0, 4.0]) / 5.0
    far_pt = np.r_[jaw0[:2] + 0.250 * target_dir, jaw0[2]]  # 250 mm away in direction (0.6, 0.8)
    selected, record = planner.plan(Q, proposal(), None, follows_commands(Q), lambda c: True,
                                    commit=False, fish_point=far_pt)
    pl = record['plane_law']
    assert pl['active'] and pl['reach_limited'] and pl['reach_mm'] == pytest.approx(cem_mod.PLANE_LAW_REACH_MM)
    ws = np.asarray(pl['wanted_shift'], np.float64)
    assert np.linalg.norm(ws) == pytest.approx(cem_mod.PLANE_LAW_REACH_MM, abs=1e-4)
    assert float((ws / np.linalg.norm(ws)) @ target_dir) > 0.999
    mv = (cam.jaw(selected[-1][None])[0, :2] - jaw0[:2]) * 1000.0
    assert np.linalg.norm(mv) == pytest.approx(cem_mod.PLANE_LAW_REACH_MM, abs=1.0)
    assert float((mv / np.linalg.norm(mv)) @ target_dir) > 0.999


def test_inside_reach_matches_unclipped_solve():
    # Inside PLANE_LAW_REACH_MM (e.g. 40 mm), the solve equals the unclipped one (not reach_limited).
    jaw0 = camera().jaw(Q[None])[0]
    near_pt = np.r_[jaw0[:2] + np.array([0.030, 0.025]), jaw0[2]]  # 39.1 mm << 100 mm
    selected, record = cem().plan(Q, proposal(), None, follows_commands(Q), lambda c: True,
                                  commit=False, fish_point=near_pt)
    pl = record['plane_law']
    assert pl['active'] and not pl['reach_limited']
    assert pl['selected_error_mm'] < 1.0


def test_close_check_removed_and_rise_computed_at_block_end():
    # Rise & close_heights evaluate at PREFIX (block end k=5).
    import fcpg.v21_alignment_cem as cem_mod
    assert not hasattr(cem_mod, 'CLOSE_CHECK')
    # Descending Actor block: k=3 is at +8 mm above k=5 (22 mm at k=3, 14 mm at block end k=5).
    # With GRASP_MM = 8 mm, block-end rise MUST be 8 - 14 = -6 mm (NOT 8 - 22 = -14 mm!),
    # landing the block end at 8 mm without overshooting below GRASP_MM.
    z_base = float(camera().jaw(Q[None])[0, 2]) * 1000.0
    def descending_forecast(batch):
        paths = follows_commands(Q)(batch)
        # Shift k=3 upward in elbow (+8 u = +8 mm) relative to k=5 (block end) on every candidate
        paths[:, 3, 2] += 8.0
        return paths
    def clear_mm(states):
        # Clearance = (jaw_z_mm - z_base) + 14.0 -> 14 mm at Q/k=5, 22 mm at k=3
        return camera().jaw(states)[:, 2] * 1000.0 - z_base + 14.0
    selected, record = cem().plan(Q, proposal(10.), token(0., 0.), descending_forecast, lambda c: True,
                                  commit=False, jaw_height=clear_mm)
    desc = record['descend']
    band_low = TEST_TASK_GEOM['closing_band_low_mm']
    band_high = TEST_TASK_GEOM['closing_band_high_mm']
    band_mid = 0.5 * (band_low + band_high)
    assert not hasattr(cem_mod, 'GRASP_MM') and not hasattr(cem_mod, 'GRASP_LOW_MM') and not hasattr(cem_mod, 'CLOSE_HIGH_MM')
    assert desc['proposal_close_height_mm'] == pytest.approx(14.0, abs=1e-4)
    assert band_low - 0.5 <= desc['selected_close_height_mm'] <= band_high + 0.5
    # Rise applied at block end is band_mid - 14 mm (not band_mid - 22 mm), so block-end does not overshoot below band_low
    assert float(record['plane_law']['wanted_shift'][2]) == pytest.approx(band_mid - 14.0, abs=1.0)


def test_incomplete_column_outline_is_used_until_a_complete_one_is_seen():
    # A short (< 0.75 * L) foreshortened column outline (e.g. 64 mm for 103.4 mm fish) gives position and axis as long
    # as there is nothing better; a whole [0.75*L, 1.25*L] outline replaces both, even if round.
    short_rec = outline(cog=(112., 112.), axis=(1., 0.), length=14.6, width=5.)  # 64.2 mm < 77.6 mm, elongated in px!
    adapter = AlignmentCEMAdapter.__new__(AlignmentCEMAdapter)
    adapter.planner, adapter.column_camera, adapter.clock = cem(align_roll=True), camera(), iter(range(100)).__next__
    adapter.service, adapter.fish_axis, adapter.task_geometry = Service(), None, dict(TEST_TASK_GEOM)
    adapter.service.show(short_rec)
    axis, note = adapter._fish_axis()
    assert note['outline'] == 'incomplete' and note['axis_source'] == 'column' and not axis['whole']
    assert np.allclose(np.abs(axis['direction']), [1., 0.])
    assert np.allclose(adapter._column_fish_point()[:2], 0., atol=1e-9)
    # A later whole outline in [77.6, 129.3] mm (even with l/w < 1.4, as ELONGATED is removed) upgrades both
    whole_rec = outline(cog=(122., 112.), axis=(0., 1.), length=22., width=18.)  # 96.7 mm in band
    adapter.service.show(whole_rec)
    axis2, note2 = adapter._fish_axis()
    assert axis2 is not None and note2['outline'] == 'whole' and note2['axis_source'] == 'column'
    assert np.allclose(np.abs(axis2['direction']), [0., 1.])
    # Once a whole outline is kept, a later short blob does not overwrite position or axis
    adapter.service.show(outline(cog=(40., 40.), length=14., width=5.))
    axis3, note3 = adapter._fish_axis()
    assert note3['outline'] == 'short_ignored' and np.allclose(np.abs(axis3['direction']), [0., 1.])
    assert adapter._column_fish_point()[0] == pytest.approx(10 * .985 / 224)


def test_unified_axis_wrist_first_and_gate_matches_roll_law():
    from types import SimpleNamespace
    import fcpg.v21_alignment_cem as cem_mod
    assert not hasattr(cem_mod, 'ELONGATED')
    cam = camera()
    jaw = cam.jaw(Q[None])[0]
    # a stand-in for the wrist camera: maps pixel (x, y) around (112, 112) at 0.5 mm/px onto table near jaw
    class MockProj:
        def cast(self, q, pixel, plane_z):
            dx = (float(pixel[0]) - 112.) * 0.0005
            dy = (float(pixel[1]) - 112.) * 0.0005
            return np.array([jaw[0] + dx, jaw[1] + dy, float(plane_z)], np.float64)
    adapter = AlignmentCEMAdapter.__new__(AlignmentCEMAdapter)
    adapter.planner, adapter.column_camera, adapter.clock = cem(align_roll=True), cam, iter(range(100)).__next__
    adapter.service, adapter.fish_axis, adapter.task_geometry = Service(), None, dict(TEST_TASK_GEOM)
    adapter.wrist_camera = MockProj()
    # Keep a column outline pointing along x (wrong by 90 deg) right near the jaw
    adapter.fish_axis = dict(centre=jaw[:2].copy(), point=jaw.copy(), direction=np.array([1., 0.]),
                             length_m=0.09, whole=True, source='column', measured_s=0.)
    # Wrist sees the object along y (theta=pi/2, 140 px -> 70 mm > 20.68 mm) within NEAR_FISH_MM
    wrist_rec = dict(cog_px=[112., 112.], theta_image=np.pi / 2., length_px=140., width_px=40.,
                     presence=0.99, cells=300, available=True)
    adapter.service.owner = SimpleNamespace(object_relative=SimpleNamespace(last_record=wrist_rec))
    adapter.service.show(dict(visible=False))
    axis, note = adapter._resolve_fish_axis(Q)
    assert axis is not None and axis['source'] == 'wrist' and note['axis_source'] == 'wrist'
    assert np.allclose(np.abs(axis['direction']), [0., 1.], atol=1e-6)
    # Plan a close request with this unified axis: roll law and close gate must agree identically
    sel, rec = plan(adapter.planner, axis, grip_last=10.)
    assert rec['roll']['axis_source'] == 'wrist' and rec['close_gate']['axis_source'] == 'wrist'
    assert rec['close_gate']['angle_deg'] == pytest.approx(90. - rec['roll']['across_deg_now'], abs=1e-9)
    # Short wrist stub (<= grasp_jaw_gap_mm = 20.68 mm: 30 px -> 15 mm) is rejected -> falls back to column
    stub_rec = dict(wrist_rec, length_px=30., width_px=20.)
    adapter.service.owner = SimpleNamespace(object_relative=SimpleNamespace(last_record=stub_rec))
    axis_fb, note_fb = adapter._resolve_fish_axis(Q)
    assert axis_fb is not None and axis_fb['source'] == 'column' and note_fb['axis_source'] == 'column'
    # Missing axis (align_roll=True, fish_axis=None): roll does not turn AND close gate does NOT pass even with wrist token cs
    sel_none, rec_none = adapter.planner.plan(
        Q, proposal(10.), np.asarray([1., 1., 0., 0., .2, .05, -1., 0.]),
        follows_commands(Q), lambda c: True, commit=False, fish_axis=None,
    )
    assert rec_none['roll'] == dict(reason='no_fish_axis')
    assert rec_none['close_gate']['aimed'] is False and rec_none['close_gate']['angle_deg'] is None
    assert rec_none['close_gate']['axis_source'] == 'none' and rec_none['close_deferred'] is True
    assert np.allclose(sel_none[:, 5], Q[5])


def test_the_way_the_wrist_camera_last_saw_it_lie_is_kept_until_a_grasp():
    from types import SimpleNamespace
    cam = camera()
    jaw = cam.jaw(Q[None])[0]

    class MockProj:
        def cast(self, q, pixel, plane_z):
            return np.array([jaw[0] + (pixel[0] - 112.) * .0005, jaw[1] + (pixel[1] - 112.) * .0005, float(plane_z)], np.float64)
    adapter = AlignmentCEMAdapter.__new__(AlignmentCEMAdapter)
    adapter.planner, adapter.column_camera, adapter.clock = cem(align_roll=True), cam, iter(range(100)).__next__
    adapter.service, adapter.fish_axis, adapter.task_geometry = Service(), None, dict(TEST_TASK_GEOM)
    adapter.wrist_camera, adapter.wrist_axis, adapter.grasp_s = MockProj(), None, None
    finder = SimpleNamespace(last_record=dict(cog_px=[112., 112.], theta_image=np.pi / 2., length_px=140., width_px=40.,
                                              presence=0.99, cells=300, available=True))
    adapter.service.owner = SimpleNamespace(object_relative=finder)
    adapter.service.show(dict(visible=False))
    seen, _ = adapter._resolve_fish_axis(Q)
    finder.last_record = None                                                      # the lens is covered
    kept, note = adapter._resolve_fish_axis(Q)
    assert seen['source'] == 'wrist' and kept['source'] == note['axis_source'] == 'wrist_kept'
    assert np.allclose(kept['direction'], seen['direction'])
    adapter.grasp_s = float(adapter.clock())                                       # it may lie another way since
    assert adapter._resolve_fish_axis(Q)[0] is None


def test_aimed_open_high_targets_closing_band_without_close_request():
    # Aimed + open + high -> target inside demonstrated closing band even with closing=False.
    band_low = TEST_TASK_GEOM['closing_band_low_mm']
    band_high = TEST_TASK_GEOM['closing_band_high_mm']
    band_mid = 0.5 * (band_low + band_high)
    heights = lambda states: 50. + np.asarray(states, np.float64).reshape(-1, 6)[:, 2]
    selected, record = cem(align_roll=True).plan(
        Q, proposal(), token(0., 0.), follows_commands(Q), lambda c: True,
        commit=False, jaw_height=heights, fish_axis=fish(90.),
    )
    assert not record['closing'] and not record['close_deferred']
    assert np.allclose(selected[:, 5], Q[5])                                 # jaws stay open; Actor decides when to close
    desc = record['descend']
    assert desc['section'] == 'aimed-closing-band' and desc['active'] is True
    assert desc['aimed'] is True and desc['closing'] is False
    assert desc['target_height_mm'] == pytest.approx(band_mid)
    assert desc['proposal_close_height_mm'] == pytest.approx(53.9)
    assert band_low - 0.5 <= desc['selected_close_height_mm'] <= band_high + 0.5
    assert len(record['plane_law']['wanted_shift']) == 3


def test_not_aimed_leaves_height_unchanged():
    # Not aimed (position off-axis or angle off-axis, open or closing) -> height unchanged.
    heights = lambda states: 50. + np.asarray(states, np.float64).reshape(-1, 6)[:, 2]
    # (a) Off-centre across the fish, open jaws
    sel_pos, rec_pos = cem(align_roll=True).plan(
        Q, proposal(), token(0., 35.), follows_commands(Q), lambda c: True,
        commit=False, jaw_height=heights, fish_axis=fish(90.),
    )
    assert 'descend' not in rec_pos
    assert len(rec_pos['plane_law']['wanted_shift']) == 2
    assert rec_pos['approach_height_floor']['floor_rise_mm'] == pytest.approx(0.)
    assert sel_pos[-1, 2] == pytest.approx(Q[2], abs=1e-6)
    # (b) Centred but roll misaligned (fish nearly along jaw line -> tol_close < 0 -> aimed=False)
    sel_ang, rec_ang = cem(align_roll=True).plan(
        Q, proposal(), token(0., 0.), follows_commands(Q), lambda c: True,
        commit=False, jaw_height=heights, fish_axis=fish(10.),
    )
    assert 'descend' not in rec_ang
    assert len(rec_ang['plane_law']['wanted_shift']) == 2
    assert sel_ang[-1, 2] == pytest.approx(Q[2], abs=1e-6)
    # (c) Off-centre when Actor requests close -> deferred and height stays unchanged until aimed
    sel_cls, rec_cls = cem(align_roll=True).plan(
        Q, proposal(10.), token(0., 35.), follows_commands(Q), lambda c: True,
        commit=False, jaw_height=heights, fish_axis=fish(90.),
    )
    assert rec_cls['closing'] and not rec_cls['close_gate']['aimed'] and rec_cls['close_deferred']
    assert 'descend' not in rec_cls and len(rec_cls['plane_law']['wanted_shift']) == 2
    assert sel_cls[-1, 2] == pytest.approx(Q[2], abs=1e-6)


def test_holding_leaves_height_unchanged():
    # While holding / grasped, the closing-band descent does not activate.
    heights = lambda states: 50. + np.asarray(states, np.float64).reshape(-1, 6)[:, 2]
    p_hold = cem(align_roll=True)
    p_hold.grasped = True
    sel_open, rec_open = p_hold.plan(
        Q, proposal(), token(0., 0.), follows_commands(Q), lambda c: True,
        commit=False, jaw_height=heights, fish_axis=fish(90.),
    )
    assert rec_open['grasped'] is True and 'descend' not in rec_open
    assert len(rec_open['plane_law']['wanted_shift']) == 2
    assert sel_open[-1, 2] == pytest.approx(Q[2], abs=1e-6)
    # Shut jaws (holding state): object='box', never descends toward fish closing band
    q_shut = Q.copy()
    q_shut[5] = 10.
    prop_shut = np.repeat(q_shut[None], 5, 0)
    sel_shut, rec_shut = p_hold.plan(
        q_shut, prop_shut, token(0., 0.), follows_commands(q_shut), lambda c: True,
        commit=False, box_token=token(0., 0.), jaw_height=heights, fish_axis=fish(90.),
    )
    assert rec_shut['object'] == 'box' and 'descend' not in rec_shut
    assert sel_shut[-1, 2] == pytest.approx(q_shut[2], abs=1e-6)


def test_missing_closing_band_keeps_todays_behaviour_with_reason():
    # Reference file without closing band (v1 None or v2 without band) -> rise=0 + recorded reason.
    heights = lambda states: 50. + np.asarray(states, np.float64).reshape(-1, 6)[:, 2]
    # (a) v1 reference file (task_geometry=None): _close_gate_check still aims via fish_axis size, band missing
    p_v1 = AlignmentCEM(geometry(), column_camera=camera(), seed=3, align_roll=True, task_geometry=None)
    sel_v1, rec_v1 = p_v1.plan(
        Q, proposal(), token(0., 0.), follows_commands(Q), lambda c: True,
        commit=False, jaw_height=heights, fish_axis=fish(90.),
    )
    assert rec_v1['descend'] == dict(section='aimed-closing-band', active=False,
                                     reason='no_closing_band', aimed=True, closing=False)
    assert len(rec_v1['plane_law']['wanted_shift']) == 2
    assert sel_v1[-1, 2] == pytest.approx(Q[2], abs=1e-6)
    # (b) v2 reference file (task_geometry has object size, no closing band; require_task_geometry=False)
    v2_geom = dict(object_length_mm=103.43, grasp_jaw_gap_mm=20.68)
    p_v2 = AlignmentCEM(geometry(), column_camera=camera(), seed=3, align_roll=True, task_geometry=v2_geom)
    sel_v2, rec_v2 = p_v2.plan(
        Q, proposal(), token(0., 0.), follows_commands(Q), lambda c: True,
        commit=False, jaw_height=heights, fish_axis=fish(90.),
    )
    assert rec_v2['descend'] == dict(section='aimed-closing-band', active=False,
                                     reason='no_closing_band', aimed=True, closing=False)
    assert len(rec_v2['plane_law']['wanted_shift']) == 2
    assert sel_v2[-1, 2] == pytest.approx(Q[2], abs=1e-6)
    # (c) Simulation path (require_task_geometry=True) still rejects missing closing band
    with pytest.raises(ValueError, match='closing_band_low_mm'):
        AlignmentCEM(geometry(), column_camera=camera(), seed=3, task_geometry=v2_geom, require_task_geometry=True)


def test_admissibility_gate_respected_during_open_aimed_descent():
    # Table/container admissibility gate still governs aimed open-jaw descent.
    heights = lambda states: 50. + np.asarray(states, np.float64).reshape(-1, 6)[:, 2]
    floor_j2 = Q[2] - 10.
    gate = lambda cmd: bool(np.all(np.asarray(cmd, np.float64)[:, 2] >= floor_j2 - 1e-9))
    selected, record = cem(align_roll=True).plan(
        Q, proposal(), token(0., 0.), follows_commands(Q), gate,
        commit=False, jaw_height=heights, fish_axis=fish(90.),
    )
    assert record['descend']['active'] is True and not record['closing']
    assert gate(selected) and float(selected[:, 2].min()) >= floor_j2 - 1e-9


def test_v5_grasp_point_height_and_demonstrated_pitch_5dof():
    # Over aimed open object with v5 geometry, 5 joints target XY, roll, jaw_mid height, and grasp pitch.
    import math
    v5_geom = dict(
        TEST_TASK_GEOM,
        closing_band_low_mm=3.56, closing_band_high_mm=8.09,
        closing_band_height_frame='jaw_midpoint',
        grasp_jaw_mid_clearance_mm=5.84,
        grasp_pitch_rad=-1.273585,
        grasp_hold_squeeze_units=9.588,
    )
    cam = camera()
    # Raise starting pose above band_high (8.09 mm) by adjusting Q[2] (fake kinematics: z_m = 0.02 + 0.001*(q[2]-Q[2]),
    # table_z=0.0 -> jaw_mid_mm = 20 mm at Q, pitch at Q is ~ -0.5 rad != -1.2736 rad).
    p = AlignmentCEM(geometry(), column_camera=cam, seed=3, align_roll=True, task_geometry=v5_geom)
    sel, rec = p.plan(
        Q, proposal(), token(0., 0.), follows_commands(Q), lambda c: True,
        commit=False, fish_axis=fish(90.),
    )
    assert rec['descend']['active'] is True
    assert rec['descend']['height_mode'] == 'jaw_midpoint'
    assert rec['descend']['pitch_mode'] == 'demonstrated_grasp_pitch'
    assert rec['plane_law']['height_mode'] == 'jaw_midpoint'
    assert rec['plane_law']['object_height_source'] == 'task_geometry.grasp_jaw_mid_clearance_mm'
    assert rec['plane_law']['object_height_mm'] == pytest.approx(5.84, abs=0.05)
    assert rec['plane_law']['pitch_target_deg'] == pytest.approx(math.degrees(-1.273585), abs=0.05)
    assert rec['plane_law']['priority_order'] == ['position', 'turn', 'height', 'pitch']
    # Height descended toward 5.84 mm (inside [3.56, 8.09])
    sel_h = float((cam.jaw(sel[-1:])[0, 2] - cam.table_z) * 1000.)
    assert 3.56 <= sel_h <= 8.09


def test_bound_hit_priority_records_gave_way():
    # When joint limits prevent reaching the demonstrated pitch, position & height are preserved and 'pitch' gives way.
    v5_geom = dict(
        TEST_TASK_GEOM,
        closing_band_low_mm=3.56, closing_band_high_mm=8.09,
        closing_band_height_frame='jaw_midpoint',
        grasp_jaw_mid_clearance_mm=5.84,
        grasp_pitch_rad=-1.5,
        grasp_hold_squeeze_units=9.588,
    )
    lo = Q - np.array([20., 20., 20., 0.05, 40., 30.])  # pin wrist_flex so pitch cannot move freely
    hi = Q + np.array([20., 20., 20., 0.05, 40., 30.])
    cam = camera()
    p = AlignmentCEM(geometry(), column_camera=cam, lower=lo, upper=hi, seed=3, align_roll=True, task_geometry=v5_geom)
    sel, rec = p.plan(
        Q, proposal(), token(0., 0.), follows_commands(Q), lambda c: True,
        commit=False, fish_axis=fish(90.),
    )
    pl = rec['plane_law']
    assert 'pitch' in pl['gave_way']
    assert 'position' not in pl['gave_way']
    assert pl['selected_error_mm'] < 1.0


def test_planner_target_follows_latch_only_not_raw_q5():
    # When GripLatch is attached and NOT holding, even q[5] < 15 MUST still aim at 'fish', never 'box'.
    from fcpg.v21_alignment_cem import GripLatch
    p = cem(align_roll=True)
    latch = GripLatch(encoder_resolution=0.08, hold_squeeze=9.588)
    p.grip_latch = latch
    q_shut_empty = Q.copy()
    q_shut_empty[5] = 5.0  # below OPEN_GRIP (15) with NO latch holding
    prop = np.repeat(q_shut_empty[None], 5, 0)
    _, rec_free = p.plan(
        q_shut_empty, prop, token(0., 0.), follows_commands(q_shut_empty), lambda c: True,
        commit=False, box_token=token(0., 0.), fish_axis=fish(90.), latch_event='free',
    )
    assert rec_free['object'] == 'fish'
    assert rec_free['held_source'] == 'grip_latch'
    assert rec_free['grasped'] is False and rec_free['latch_held'] is False
    # First kept-apart reading (unsettled): holds stationary ('grip_settling') while jaws finish closing
    latch.step(10.0, np.zeros(5), 8.0, False)
    assert latch.holding is True and latch.settled is False
    _, rec_settle = p.plan(
        q_shut_empty, prop, token(0., 0.), follows_commands(q_shut_empty), lambda c: True,
        commit=False, box_token=token(0., 0.), fish_axis=fish(90.), latch_event='grasp',
    )
    assert rec_settle['reason'] == 'grip_settling' and rec_settle['object'] == 'fish'
    assert rec_settle['latch_held'] is True and rec_settle['latch_settled'] is False
    # Once latch reading settles, planner switches to 'box'
    latch.step(10.0, np.zeros(5), 0.0, False)
    assert latch.holding is True and latch.settled is True
    _, rec_held = p.plan(
        q_shut_empty, prop, token(0., 0.), follows_commands(q_shut_empty), lambda c: True,
        commit=False, box_token=token(0., 0.), fish_axis=fish(90.), latch_event='hold',
    )
    assert rec_held['object'] == 'box'
    assert rec_held['held_source'] == 'grip_latch'
    assert rec_held['grasped'] is True and rec_held['latch_held'] is True and rec_held['latch_settled'] is True


def test_an_older_reference_file_keeps_its_behaviour_with_recorded_reasons():
    # Old v4 task_geometry (no closing_band_height_frame='jaw_midpoint', no grasp_pitch_rad) -> legacy height/pitch modes.
    heights = lambda states: 50. + np.asarray(states, np.float64).reshape(-1, 6)[:, 2]
    p = cem(align_roll=True)  # TEST_TASK_GEOM is v4
    _, rec = p.plan(
        Q, proposal(), token(0., 0.), follows_commands(Q), lambda c: True,
        commit=False, jaw_height=heights, fish_axis=fish(90.),
    )
    assert rec['descend']['height_mode'] == 'legacy_lowest_anchor_no_v5_band'
    assert rec['descend']['pitch_mode'] == 'legacy_hold_actor_pitch_no_v5_pitch'
    assert rec['plane_law']['object_height_source'] == 'legacy_ref_no_v5_grasp_height'
    assert rec['plane_law']['object_height_mm'] == pytest.approx(15.0, abs=1e-6)
