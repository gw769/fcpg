"""After repeated failed grasps without an image, the planner looks for a compact object beside its stored position."""
from types import SimpleNamespace

import numpy as np
import torch

from fcpg.v21_alignment_cem import PUSHED_BESIDE_MM, AlignmentCEMAdapter

Q = np.zeros(6)


class Camera:
    """The open gripper 200 mm in front of the base; the fingers close along y."""
    table_z = 0.

    def jaw(self, q):
        return np.tile((.2, 0., .02), (len(np.asarray(q)), 1))

    def jaw_line(self, q):
        return np.tile((0., 1.), (len(np.asarray(q)), 1))

    def jaw_pad_width_mm(self):
        return 12.

    def jaw_gap_mm(self, q):
        return 60.


def adapter(length_mm=24., pictures=False):
    a = AlignmentCEMAdapter.__new__(AlignmentCEMAdapter)
    seen = SimpleNamespace(observation=SimpleNamespace(measurement_available=torch.tensor([[pictures, pictures]])))
    a.service = SimpleNamespace(owner=SimpleNamespace(last_endpoint=seen))
    a.planner = SimpleNamespace(committed_grasp=True)
    a.column_camera, a.failed = Camera(), None
    a.task_geometry = dict(object_length_mm=length_mm, object_width_mm=20., grasp_jaw_gap_mm=20., grasp_jaw_reading=10.,
                           middle_from_masks=True)
    a.fish_axis = dict(point=np.array((.21, .01, .015)), centre=np.array((.21, .01)), direction=np.array((1., 0.)))
    a.wrist_memory = SimpleNamespace(_memory=dict(place=np.array((.212, .008))))
    return a


def test_the_third_grasp_without_an_image_is_aimed_beside_the_stored_position():
    a, shift = adapter(), 12. + 6. + PUSHED_BESIDE_MM
    places = []
    for _ in range(4):
        note = a._after_failed_grasp(Q, True)
        places.append(1000. * (a.fish_axis['point'][:2] - (.21, .01)))
        assert np.allclose(a.fish_axis['centre'], a.fish_axis['point'][:2]) and a.fish_axis['point'][2] == .015
        assert np.allclose(a.wrist_memory._memory['place'], a.fish_axis['point'][:2])
    # again at the same position; then across the closing line, first on the side of the base (x = 0); then again
    assert np.allclose(places, [(0., 0.), (-shift, 0.), (shift, 0.), (0., 0.)], atol=1e-9)
    assert note['failed_grasps'] == 4


def test_nothing_is_changed_between_failed_grasps():
    a = adapter()
    a._after_failed_grasp(Q, True)
    a._after_failed_grasp(Q, True)
    before = a.fish_axis['point'].copy()
    assert a._after_failed_grasp(Q, False) is None and np.array_equal(a.fish_axis['point'], before)


def test_an_image_ends_the_search():
    a = adapter()
    a._after_failed_grasp(Q, True)
    a._after_failed_grasp(Q, True)
    a.service.owner.last_endpoint.observation.measurement_available = torch.tensor([[False, True]])
    assert a._after_failed_grasp(Q, False) is None and a.failed is None
    a.fish_axis['point'] = np.array((.3, 0., .015))                     # measured again by the camera
    a.service.owner.last_endpoint.observation.measurement_available = torch.tensor([[False, False]])
    a._after_failed_grasp(Q, True)
    assert np.allclose(a.fish_axis['point'], (.3, 0., .015))            # the first grasp that fails there is repeated


def test_an_elongated_object_keeps_its_stored_position():
    a = adapter(length_mm=84.)
    for _ in range(3):
        assert a._after_failed_grasp(Q, True) is None
    assert np.allclose(a.fish_axis['point'], (.21, .01, .015))


def test_with_an_image_the_stored_position_is_never_moved():
    a = adapter(pictures=True)
    for _ in range(3):
        assert a._after_failed_grasp(Q, True) is None
    assert np.allclose(a.fish_axis['point'], (.21, .01, .015))
