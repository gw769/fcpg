"""The arm file with the angles of the joints at the zero of their encoders (joint_zero_offsets_deg)."""
import json

import numpy as np
import pytest

pytest.importorskip("mujoco")

from fcpg.released_system import joint_ranges                                      # noqa: E402
from fcpg.v21_alignment_cem import load_column_camera                              # noqa: E402
from fcpg.v21_target_token import TRAINING_TABLE_M, TargetToken                    # noqa: E402

ARM = dict(schema="v21-arm-and-table-v1", conversion="robot_calibration", working_size=[320, 240], raw_size=[640, 480],
           table_z_m=TRAINING_TABLE_M, model="third_party/so_arm100/Simulation/SO101/so101_new_calib.xml",
           robot_calibration="sim/assets/robot/so101_follower.json")
OFFSETS = [0., 1., -8., -4.5, 5.]
Q = np.array([[5., -40., 30., 60., -10., 20.], [-30., 10., -20., 40., 50., 45.]])


def arm_file(folder, **changes):
    path = folder / f"arm-{len(list(folder.iterdir()))}.json"
    path.write_text(json.dumps({**ARM, **changes}))
    return path


def test_the_offsets_are_added_to_the_joint_angles(tmp_path):
    plain = load_column_camera(arm_file(tmp_path))
    corrected = load_column_camera(arm_file(tmp_path, joint_zero_offsets_deg=OFFSETS))
    moved = np.degrees(corrected.to_hinges(Q) - plain.to_hinges(Q))
    np.testing.assert_allclose(moved, [OFFSETS + [0.]] * 2, atol=1e-9)
    for with_offsets, without in zip(joint_ranges(corrected), joint_ranges(plain)):
        np.testing.assert_allclose(np.degrees(with_offsets - without), OFFSETS, atol=1e-9)


def test_an_offset_of_the_elbow_displaces_the_gripper_by_centimetres(tmp_path):
    from dataclasses import replace
    places = [replace(load_column_camera(arm_file(tmp_path, **changes)), unclipped_jaw=True).jaw(Q)
              for changes in ({}, dict(joint_zero_offsets_deg=[0., 0., -8., 0., 0.]))]
    assert (np.linalg.norm(places[0] - places[1], axis=1) > .02).all()


@pytest.mark.parametrize("changes", (dict(joint_zero_offsets_deg=[1., 2.]),
                                     dict(joint_zero_offsets_deg=[0., 0., float("nan"), 0., 0.]),
                                     dict(joint_zero_offsets_deg=OFFSETS, conversion="normalized")))
def test_an_invalid_field_is_refused(tmp_path, changes):
    with pytest.raises(ValueError):
        load_column_camera(arm_file(tmp_path, **changes))


def test_the_target_input_measures_heights_from_the_table(tmp_path):
    reference = dict(fish_height_m=-.0166, box_height_m=.0342, grasp_jaw_to_fish_axis_deg=90.)
    trained, raised = (TargetToken(arm_file(tmp_path, table_z_m=z), reference) for z in (TRAINING_TABLE_M, -.003))
    assert trained.height_m == dict(fish=-.0166, box=.0342)
    for kind in ("fish", "box"):
        assert raised.height_m[kind] - trained.height_m[kind] == pytest.approx(-.003 - TRAINING_TABLE_M)
