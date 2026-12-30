"""A fish dropped during the carry (fcpg/v21_alignment_cem.AlignmentCEMAdapter, 11/04 sam31hb trial 1: it slipped out of
the jaws 132 mm up and fell into the box; the kept whole fish stayed where it had lain on the table, its outlines in the
box measured 100-108 mm against the kept 72 and were not taken, and the arm searched the empty table to the end). A hold
found empty more than DROPPED_ABOVE_MM above the table forgets the kept fish, and the next outline sets it again; open
jaws holding nothing with the fish an outline showed after the last grasp inside the box solid's footprint end the
trial (released_over_box by column_fish_in_box). So does the wrist camera when it sees the object there (by
wrist_fish_in_box): the external camera does not see into a container with high walls. And lost over the box while both
cameras are covered it counts as let go there."""
import numpy as np
import pytest

from fcpg.v21_alignment_cem import DROPPED_ABOVE_MM, AlignmentCEMAdapter, BoxSolid
from test_v21_alignment_roll import Service, TEST_TASK_GEOM, camera, cem, outline

MM = .985 / 224                                            # m of the table per letterbox224 pixel at the fish (camera())


def adapter():
    a = AlignmentCEMAdapter.__new__(AlignmentCEMAdapter)
    a.planner, a.column_camera, a.clock = cem(), camera(), iter(range(100)).__next__
    a.service, a.fish_axis, a.grasp_s, a.task_geometry = Service(), None, None, dict(TEST_TASK_GEOM)
    a.nearly_inside = a.protruding = 0
    return a


def test_a_hold_lost_above_the_table_forgets_the_kept_fish():
    a = adapter()
    a.service.show(outline(cog=(112., 112.), length=20.))                    # whole on the table: 88 mm
    assert a._fish_axis()[1]['outline'] == 'whole'
    a.service.show(outline(cog=(160., 112.), length=12.))                    # partial/short (53 mm < 77.6): ignored
    assert a._fish_axis()[1]['outline'] == 'short_ignored'
    assert np.allclose(a._column_fish_point()[:2], 0., atol=1e-9)           # still led to the table
    assert a._forget_grasp('empty', DROPPED_ABOVE_MM - 10.) is False and a.fish_axis is not None   # at the table: kept
    assert a._forget_grasp('empty', 166.) is True and a.fish_axis is None
    assert a._fish_axis()[1]['outline'] == 'incomplete'                       # next outline sets position again
    assert a._column_fish_point()[0] == pytest.approx(48 * MM)
    assert a._forget_grasp('hold', 166.) is False and a.fish_axis is not None


def test_the_fish_in_the_box_after_a_grasp():
    a = adapter()
    a.planner.box_solid = BoxSolid(centre=(48 * MM, 0.), turn=0., length=.10, width=.10, height=.07, overlap=1., cells=9)
    a.service.show(outline(cog=(160., 112.), length=20.))                    # whole at the box, before any grasp
    a._fish_axis()
    assert a._fish_in_box() is None                                          # no grasp yet: nothing to say
    a.grasp_s = float(a.clock())
    assert a._fish_in_box() is None                                          # the outline is older than the grasp
    a._fish_axis()
    assert a._fish_in_box() == pytest.approx(50.)                            # an outline since: at the box's centre
    a.service.show(outline(cog=(112., 112.), length=20.))                    # back on the table, 211 mm away
    a._fish_axis()
    assert a._fish_in_box() < 0.


def test_the_wrist_camera_sees_it_in_the_box_after_a_grasp():
    a = adapter()
    a.planner.box_solid = BoxSolid(centre=(.2, .1), turn=0., length=.10, width=.10, height=.07, overlap=1., cells=9)
    there = dict(plane_law=dict(target_source='wrist_camera', target_xy_mm=[210., 100.]))
    assert a._fish_in_box_by_wrist(there) is None                            # no grasp yet
    a.grasp_s = float(a.clock())
    assert a._fish_in_box_by_wrist(there) == pytest.approx(40.)
    assert a._fish_in_box_by_wrist(dict(plane_law=dict(target_source='wrist_camera', target_xy_mm=[260., 100.]))) < 0.
    # aimed by the external camera, or at nothing on the table: nothing to say
    assert a._fish_in_box_by_wrist(dict(plane_law=dict(target_source='column_fish', target_xy_mm=[210., 100.]))) is None
    assert a._fish_in_box_by_wrist(dict(plane_law=None)) is None


@pytest.mark.parametrize("pictures, over_box, lost", (((False, False), True, True), ((False, False), False, False),
                                                      ((False, False), None, False), ((False, True), True, False),
                                                      ((True, False), True, False)))
def test_lost_over_the_box_while_no_camera_sees_counts_as_let_go(pictures, over_box, lost):
    from types import SimpleNamespace as N

    import torch
    a = adapter()
    a.service.owner = N(last_endpoint=N(observation=N(measurement_available=torch.tensor([pictures]))))
    assert a._lost_into_the_box(over_box) is lost


def test_an_object_hardly_smaller_than_the_container_counts_as_inside_after_a_while():
    from fcpg.v21_alignment_cem import NEARLY_INSIDE_MM, NEARLY_PLANS
    a = adapter()
    seen = [a._over_container(False, 40., -.7) for _ in range(NEARLY_PLANS + 1)]
    assert seen == [False] * NEARLY_PLANS + [True]
    assert a._over_container(False, 40., -NEARLY_INSIDE_MM - 1.) is False                   # protrudes: starts again
    assert a._over_container(False, 40., -.7) is False
    assert a._over_container(None, None, None) is None and a._over_container(True, 40., 3.) is True
    assert not any(a._over_container(False, -2., -1.) for _ in range(5))                    # the gripper itself is outside


def test_an_object_larger_than_the_container_is_released_after_the_deferrals():
    from fcpg.v21_alignment_cem import RELEASE_DEFERRALS
    a = adapter()
    seen = [a._over_container(False, 40., -30.) for _ in range(RELEASE_DEFERRALS + 1)]
    assert seen == [False] * RELEASE_DEFERRALS + [True]
    assert not any(a._over_container(False, margin, -30.) for margin in (-2., 40., 40.))   # outside once: starts again


def test_an_object_grasped_lower_than_demonstrated_is_let_go_lower():
    from fcpg.v21_alignment_cem import ABOVE_WALLS_MM
    a = adapter()
    a.held_lower_mm, a.planner.committed_grasp = 0., True
    assert a._let_go_height_mm() is None                                                    # none demonstrated
    a.task_geometry.update(let_go_jaw_mid_clearance_mm=50., container_wall_height_mm=8., grasp_jaw_mid_clearance_mm=25.)
    a._jaw_mid_height_mm = lambda q: 7.
    assert a._let_go_height_mm() == 50.
    a.held_lower_mm = a._held_lower_mm(np.zeros(6))
    assert a.held_lower_mm == 18. and a._let_go_height_mm() == 32.
    a.task_geometry['container_wall_height_mm'] = 30.                                       # not into the container
    assert a._let_go_height_mm() == 30. + ABOVE_WALLS_MM
    a.task_geometry['container_wall_height_mm'] = 45.                                       # nor higher than shown
    assert a._let_go_height_mm() == 50.
    a._jaw_mid_height_mm = lambda q: 30.
    assert a._held_lower_mm(np.zeros(6)) == 0.
    a.planner.committed_grasp = False
    assert a._held_lower_mm(np.zeros(6)) == 0.
