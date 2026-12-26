"""A thing that stands high covers the table behind it in a slanted picture: its place, its direction and its lengths come
from the height of its middle (fcpg/v21_alignment_cem: knows_middle, _own_place, any_way). The fish's reference says nothing
of it and is read as before."""
from types import SimpleNamespace

import numpy as np
import pytest

from fcpg.v21_alignment_cem import (AlignmentCEMAdapter, _own_place, _swept, fish_on_table, knows_middle,
                                    length_bounds_m, object_grasp_height_m, open_from)

FISH = dict(object_length_mm=72.0, object_width_mm=26.0, grasp_jaw_gap_mm=20.0, closing_band_height_frame="jaw_midpoint",
            grasp_jaw_mid_clearance_mm=12.0)


class Slanted:
    """A camera 0.5 m up and 0.6 m to the side, looking down at the middle of the table."""
    table_z, focal, centre = 0.0, 300.0, np.array((-0.6, 0.0, 0.5))

    def __init__(self):
        ahead = -self.centre / np.linalg.norm(self.centre)
        right = np.cross(ahead, (0.0, 0.0, 1.0))
        right /= np.linalg.norm(right)
        self.axes = np.stack((right, np.cross(ahead, right), ahead))

    def project(self, points):
        local = (np.asarray(points, float) - self.centre) @ self.axes.T
        return local[:, :2] / local[:, 2:] * self.focal + 112.0

    def point_on_plane(self, pixel, height):
        ray = self.axes.T @ np.r_[(np.asarray(pixel, float) - 112.0) / self.focal, 1.0]
        return self.centre + (height - self.centre[2]) / ray[2] * ray


def outline(camera, centre, length, width, height, turned):
    """The finder's record of a block [m] on the table: what its outline covers."""
    u = np.linspace(-0.5, 0.5, 60)
    a, b, h = (v.ravel() for v in np.meshgrid(u, u, np.linspace(0.0, height, 25)))
    c, s = np.cos(turned), np.sin(turned)
    px = camera.project(np.stack((centre[0] + a * length * c - b * width * s, centre[1] + a * length * s + b * width * c, h), 1))
    cells = np.unique(np.floor(px).astype(int), axis=0) + 0.5
    values, vectors = np.linalg.eigh(np.cov(cells.T, bias=True))
    return dict(visible=True, cog_px=cells.mean(0), axis_px=vectors[:, 1], length_px=np.sqrt(12 * values[1]),
                width_px=np.sqrt(12 * values[0]))


def test_the_moments_of_what_is_covered():
    long, wide = np.array((3.0, 0.0)), np.array((0.0, -2.0))
    assert np.allclose(_swept(np.stack((long, wide))), np.diag((9.0, 4.0)))
    assert np.allclose(_swept(np.stack((long, wide, np.array((-1.5, 0.0))))), np.diag((4.5**2, 4.0)))      # longer by the shift


@pytest.mark.parametrize("turned", (0.0, 0.5, 1.2, np.pi / 2, 2.5))
def test_what_the_height_covers_is_taken_out(turned):
    axis, behind = np.array((np.cos(turned), np.sin(turned))), np.array((65.0, 0.0))
    values, vectors = np.linalg.eigh(_swept(np.stack((60.0 * axis, 36.0 * np.array((-axis[1], axis[0])), behind))))
    seen = np.sqrt(values) * vectors
    direction, length, width = _own_place(seen[:, 1], seen[:, 0], behind)
    assert abs(direction @ axis) == pytest.approx(1.0, abs=1e-3) and (length, width) == pytest.approx((60.0, 36.0), abs=0.5)


@pytest.mark.parametrize("turned", (0.0, 0.6, np.pi / 2, 2.4))
def test_the_place_and_direction_of_a_high_block(turned):
    camera, centre = Slanted(), np.array((0.03, -0.05))
    record = outline(camera, centre, 0.066, 0.036, 0.042, turned)
    own = fish_on_table(camera, record, height_m=0.021, middle=True)
    axis = np.array((np.cos(turned), np.sin(turned)))
    assert np.linalg.norm(own["centre"] - centre) < 0.006
    assert abs(own["direction"] @ axis) > np.cos(np.radians(12.0))
    assert own["length_m"] == pytest.approx(0.066, abs=0.008) and own["width_m"] == pytest.approx(0.036, abs=0.008)
    if turned == 0.0:                                        # along the view, its height makes the outline much longer
        assert fish_on_table(camera, record, height_m=0.021)["length_m"] > 0.1


@pytest.mark.parametrize("turned", (0.0, 0.4, 0.8, 1.2, np.pi / 2))
def test_the_direction_of_a_flat_thing_across_a_slanted_view(turned):
    """A flat fish half turned from the view: the picture shortens it so much that its long axis there is not its own."""
    record = outline(Slanted(), np.array((0.03, -0.05)), 0.103, 0.045, 0.0, turned)
    seen = fish_on_table(Slanted(), record, height_m=0.0)
    assert abs(seen["direction"] @ (np.cos(turned), np.sin(turned))) > np.cos(np.radians(6.0))
    assert seen["length_m"] == pytest.approx(0.103, abs=0.008) and seen["width_m"] == pytest.approx(0.045, abs=0.008)


def adapter(**geometry):
    return SimpleNamespace(task_geometry=geometry, open_grip=open_from(geometry.get("grasp_jaw_reading")),
                           column_camera=SimpleNamespace(jaw_gap_mm=lambda q: 5.5 + 1.6 * q[5]))


def test_which_things_may_be_taken_any_way():
    """Those that the jaws would hold, not only take between them, by their longest side."""
    any_way = AlignmentCEMAdapter.any_way
    assert any_way(adapter(object_length_mm=33.0, outline_middle_height_mm=15.0, grasp_jaw_reading=14.0))
    assert any_way(adapter(object_length_mm=48.0, outline_middle_height_mm=8.0, grasp_jaw_reading=26.0))
    assert not any_way(adapter(object_length_mm=45.0, outline_middle_height_mm=15.0, grasp_jaw_reading=9.8))
    assert not any_way(adapter(object_length_mm=66.0, outline_middle_height_mm=21.0, grasp_jaw_reading=9.0))
    assert not any_way(SimpleNamespace(task_geometry=None, column_camera=None))


def test_how_far_a_measured_length_may_be_off():
    """A quarter of the length, but at least one cell of the outline: 45 mm for a ball of 33 mm lost its place."""
    assert length_bounds_m(FISH) == pytest.approx((0.054, 0.090))
    assert length_bounds_m(dict(object_length_mm=33.0)) == pytest.approx((0.018, 0.048))


def test_the_fish_is_read_as_before():
    assert not knows_middle(FISH) and not knows_middle(None)
    assert not AlignmentCEMAdapter.any_way(adapter(**dict(FISH, object_length_mm=40.0)))
    assert object_grasp_height_m(FISH)[0] == pytest.approx(0.012)
    assert object_grasp_height_m(dict(FISH, outline_middle_height_mm=20.0))[0] == pytest.approx(0.020)
