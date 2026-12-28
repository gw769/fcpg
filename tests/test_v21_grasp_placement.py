"""The grasp as one motion that is carried through (committed_grasp in fcpg/v21_alignment_cem.py): the fixed finger beside
the object, across first and then down, a descent that ends on the object, a closing that is completed, and an object
held at a wider side."""
from types import SimpleNamespace

import numpy as np
import pytest

from fcpg.v21_alignment_cem import (ACROSS_FIRST, CLOSE_BELOW_MM, DOWN_THEN, FIXED_FINGER_MM, FURTHER_MM, ON_OBJECT_MM,
                                    RAISED_MM, WAITING_PLANS, WITHDRAWN_MM, AlignmentCEM, GripLatch, knows_middle,
                                    object_grasp_height_m, opens_to, wrist_object_height_m)
from test_v21_alignment_roll import Q, TEST_TASK_GEOM, camera, fish, follows_commands, geometry, token


class Camera:
    """the fingertips of an open gripper whose fixed finger lies `gap` along +x from the moving one"""
    def __init__(self, gap):
        self.gap = gap

    def jaw_line(self, states):
        return np.tile((1., 0.), (len(states), 1))

    def jaw_gap_mm(self, q):
        return self.gap


def planner(gap, width=20., on=True):
    p = object.__new__(AlignmentCEM)
    p.camera, p.task_geometry, p.committed_grasp = Camera(gap), dict(grasp_jaw_gap_mm=width), on
    p.further = 0.
    return p


def test_the_fixed_finger_stands_beside_the_object():
    for gap in (50., 60., 90.):
        shift = planner(gap).beside_fixed_finger_mm(np.zeros(6), None)
        fixed_finger = shift[0] + .5 * gap                  # along the closing line, from the centre of the object
        assert fixed_finger - 10. == pytest.approx(FIXED_FINGER_MM) and shift[1] == 0.


def test_no_displacement_for_a_gripper_that_is_hardly_wider_than_the_object():
    assert not planner(20. + 2. * FIXED_FINGER_MM).beside_fixed_finger_mm(np.zeros(6), None).any()
    assert not planner(15.).beside_fixed_finger_mm(np.zeros(6), None).any()


def test_the_displacement_follows_the_axis_of_the_object_and_its_width():
    axis = dict(direction=np.array((-.6, .8)), source='column', width_m=.05)
    shift = planner(60.).beside_fixed_finger_mm(np.zeros(6), axis)
    assert shift @ axis['direction'] == pytest.approx(0.) and shift[0] < 0.          # across the axis, nearer direction
    assert np.linalg.norm(shift) == pytest.approx(20. - FIXED_FINGER_MM)
    wide = planner(80.).beside_fixed_finger_mm(np.zeros(6), dict(axis, source='any'))
    assert np.linalg.norm(wide) == pytest.approx(15. - FIXED_FINGER_MM)              # 50 mm wide, no distinct axis


def test_the_whole_outline_counts():
    p = planner(60.)
    p.task_geometry['object_width_mm'] = 40.                # an L-shaped object, held at a part 20 mm wide
    assert p.beside_fixed_finger_mm(np.zeros(6), None)[0] == pytest.approx(-(10. - FIXED_FINGER_MM))


def test_a_given_closing_line_is_used():
    shift = planner(60.).beside_fixed_finger_mm(np.zeros(6), None, line=np.array((0., 1.)))
    np.testing.assert_allclose(shift, (0., -(20. - FIXED_FINGER_MM)))


def test_an_admitted_closing_is_carried_through():
    p = planner(60.)
    p.lower, p.shutting, p.shut_plans = np.zeros(6), None, 0
    q, record = np.r_[np.zeros(5), 31.], {}
    first = p._shut(q, np.full((5, 6), 28.), record, True)
    np.testing.assert_allclose(first[:, 5], (26., 21., 16., 11., 6.))
    assert (first[:, :5] == 28.).all() and record['closing_commands'] == first[:, 5].tolist() and p.shut_plans == 1
    # the next planning step goes on from the last command, although the gripper lags behind it
    second = p._shut(np.r_[np.zeros(5), 14.], np.full((5, 6), 28.), dict(closing_continued=True), True)
    np.testing.assert_allclose(second[:, 5], (1., 0., 0., 0., 0.))
    p._shut(q, np.full((5, 6), 28.), {}, False)                         # not carried out (shadow): nothing changes
    assert p.shutting == 0. and p.shut_plans == 2


def linear_arm():
    """A gripper whose place is a linear function of the joints: pan and lift move it across, the elbow up and down"""
    class Linear:
        kinematics = None

        def jaw(self, states):
            s = np.atleast_2d(states)
            return np.stack((s[:, 0], s[:, 1], s[:, 2]), 1) / 1000.

        def jaw_length_mm(self):
            return 100.

        def gripper_pitch(self, states):
            return np.atleast_2d(states)[:, 3] / 100.

        def jaw_pitch_and_jac_mm(self, states, length, need_jac=True):
            s = np.atleast_2d(states)
            jac = np.zeros((len(s), 4, 4))
            jac[:, range(3), range(3)], jac[:, 3, 3] = 1., length / 100.
            return s[:, :3].copy(), s[:, 3] / 100., jac if need_jac else None

    return Linear()


def test_a_straight_descent_moves_across_first_and_then_down():
    p = planner(60.)
    p.camera, p.lower, p.upper = linear_arm(), np.r_[np.full(5, -100.), 0.], np.full(6, 100.)
    q, end = np.array((0., 0., 60., 0., 0., 31.)), np.array((10., -10., 0., 5., 20., 31.))
    commands = q + np.linspace(.2, 1., 5)[:, None] * (end - q)
    plane = dict(jaw_length_mm=100.)
    way = p._straight_down(q, commands, plane)
    np.testing.assert_allclose(way[:, 0], 10. * ACROSS_FIRST, atol=.05)
    np.testing.assert_allclose(way[:, 2], 60. * (1. - DOWN_THEN), atol=.05)
    np.testing.assert_allclose(way[-1], end, atol=.05)
    np.testing.assert_allclose(way[:, 4], 20. * ACROSS_FIRST)
    lower = p._straight_down(q, commands, plane, np.array((0., 0., -4.)))
    assert lower[-1, 2] == pytest.approx(-4., abs=.05)                  # corrected for the lag of the arm
    assert p._straight_down(np.r_[q[:2], 10., q[3:]], commands, plane) is None          # already low


def test_an_object_held_at_a_wider_side_counts_as_held_after_a_complete_closing():
    """Demonstrated at a reading of 12 (open from 17.4 on); the fingers stop at 24, commanded to 0"""
    def latch():
        return GripLatch(hold_squeeze=5., grasp_jaw_reading=12.)

    still_closing, held = latch(), latch()
    assert still_closing.step(24., np.zeros(5), 23., False, commanded=0.)[1] == 'free'          # as in release 2026.12
    command, event = held.step(24., np.zeros(5), 23., False, commanded=0., closed=True)         # the servo's goal: 23
    assert event == 'grasp' and held.holding and (command == 19.).all()
    command, event = held.step(24., np.full(5, 32.), 19., True, over_box=True)                 # above the container
    assert event == 'release' and command[-1] == pytest.approx(24. + 20.4)                      # wider than 32.4
    assert held.release_open == pytest.approx(32.4)                                             # for the next object
    empty = latch()
    assert empty.step(1., np.zeros(5), 0., False, commanded=0., closed=True)[1] == 'free'       # closed on nothing


def descending(start, planned, further=0.):
    p = planner(60.)
    p.descent, p.further, p.raise_to, p.aligned = (start, planned), further, None, True
    return p


def test_a_descent_that_makes_its_way_is_continued():
    p = descending(113., 79.)                                           # a long descent takes several planning steps
    assert p._stopped(76., 58., 16., True) == (False, False) and p.further == 0. and p.raise_to is None


def test_a_descent_onto_the_object_is_repeated_further_beside_it():
    p = descending(36.5, 11.1)                                          # stopped on an object 32 mm high
    before = p.beside_fixed_finger_mm(np.zeros(6), None)
    assert p._stopped(36.3, 22.6, 16., False) == (True, True) and p.further == 0.               # shadow: nothing changes
    assert p._stopped(36.3, 22.6, 16., True) == (True, True)
    assert p.further == FURTHER_MM and p.raise_to == pytest.approx(36.3 + RAISED_MM) and not p.aligned
    after = p.beside_fixed_finger_mm(np.zeros(6), None)
    assert (after - before) @ (1., 0.) == pytest.approx(FURTHER_MM)     # the fixed finger is the one at +x
    p.descent = (36.5, 11.1)                                            # no clearance left for the other finger
    assert p._stopped(36.3, 22.6, 16., True) == (True, False) and p.further == FURTHER_MM


def test_the_gripper_closes_just_above_the_closing_band_or_at_the_limit_of_the_arm():
    assert descending(21.5, 11.)._stopped(20.9, ON_OBJECT_MM - 1., 16., True) == (True, False)
    assert descending(21.5, 20.7)._stopped(21.5, 12., 16., True) == (True, False)
    p = descending(21.5, 20.7)
    p.descent = None                                                    # the first planning step over the object
    assert p._stopped(21.5, 12., 16., True) == (False, False)


def test_the_open_gripper_is_withdrawn_vertically():
    p = planner(60.)
    p.camera, p.lower, p.upper = linear_arm(), np.r_[np.full(5, -100.), 0.], np.full(6, 200.)
    q = np.array((10., -20., 30., 5., 40., 32.))
    up = p.withdrawal(q)
    np.testing.assert_allclose(up[:, 2], 30. + WITHDRAWN_MM * np.arange(1, 6) / 5, atol=.05)
    np.testing.assert_allclose(up[:, [0, 1, 3, 4, 5]], np.tile(q[[0, 1, 3, 4, 5]], (5, 1)), atol=.05)
    p.upper = np.full(6, 50.)                                           # beyond the reach of the arm
    assert p.withdrawal(q) is None


def whole_planner(**geometry_options):
    task = dict(TEST_TASK_GEOM, closing_band_low_mm=18., closing_band_high_mm=28., closing_band_height_frame='jaw_midpoint',
                grasp_jaw_mid_clearance_mm=24., v4_closing_band_high_mm=26., **geometry_options)
    return lambda on: AlignmentCEM(geometry(), column_camera=camera(), seed=3, align_roll=True, task_geometry=task,
                                   committed_grasp=on)


def step(p, q, grip_last, commit=False):
    """One planning step above the object, with the fingertip 3 mm below the grasp point"""
    block = np.repeat(q[None], 5, 0)
    block[:, 5] = np.linspace(q[5], grip_last, 5)
    return p.plan(q, block, token(), follows_commands(q), lambda c: True, commit=commit, fish_axis=fish(90.),
                  jaw_height=lambda states: 47. + np.asarray(states, np.float64).reshape(-1, 6)[:, 2])


def test_the_gripper_closes_near_the_table_also_where_the_demonstrations_closed_higher():
    q = Q.copy()
    q[2] = -27.                                         # the grasp point 23 mm, the fingertip 20 mm above the table
    stepwise, committed = (step(whole_planner()(on), q, 10.)[1] for on in (False, True))
    assert not stepwise['close_deferred'] and stepwise['descend']['close_high_mm'] == 26.
    assert committed['close_deferred'] and committed['descend']['held_back_high']
    assert committed['descend']['close_high_mm'] == CLOSE_BELOW_MM[1]
    assert committed['descend']['closing_band_low_mm'] == pytest.approx(3. + CLOSE_BELOW_MM[0])
    q[2] = -42.                                         # 5 mm above it
    assert not step(whole_planner()(True), q, 10.)[1]['close_deferred']


def test_the_planner_closes_when_the_actor_hesitates_over_the_object():
    q = Q.copy()
    q[2] = -42.
    p = whole_planner()(True)
    records = [step(p, q, q[5], commit=True)[1] for _ in range(WAITING_PLANS + 1)]
    assert [r['closing'] for r in records] == [False] * WAITING_PLANS + [True] and records[-1]['closing_waited']
    assert records[-1]['closing_commands'][-1] < q[5]
    p = whole_planner()(False)
    assert not any(step(p, q, q[5], commit=True)[1]['closing'] for _ in range(WAITING_PLANS + 3))


def test_a_half_closed_gripper_that_holds_nothing_is_opened():
    q = Q.copy()
    q[5] = 12.
    record = step(whole_planner()(True), q, 12.)[1]
    assert record['half_closed'] and not record['closing']
    assert record['closing_commands'][-1] == pytest.approx(opens_to(None)) and np.all(np.diff(record['closing_commands']) >= 0.)
    assert not step(whole_planner()(False), q, 12.)[1]['half_closed']


def test_the_wrist_image_has_its_own_projection_height():
    shown = dict(TEST_TASK_GEOM, outline_middle_height_mm=20.)
    if not knows_middle(shown):
        shown = dict(shown, closing_band_height_frame='jaw_midpoint', grasp_jaw_mid_clearance_mm=6.)
    assert wrist_object_height_m(shown) == object_grasp_height_m(shown) == (.020, 'task_geometry.outline_middle_height_mm')
    assert wrist_object_height_m(dict(shown, wrist_outline_middle_height_mm=33.))[0] == pytest.approx(.033)
    assert object_grasp_height_m(dict(shown, wrist_outline_middle_height_mm=33.))[0] == pytest.approx(.020)
