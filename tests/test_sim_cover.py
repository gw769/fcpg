"""sim/cover.py: when a camera's lens is covered, for how long, and that the system notices it in the picture itself."""
from types import SimpleNamespace

import numpy as np
import pytest

from fcpg.letterbox_geometry import letterbox_rgb_image
from fcpg.v21_lens_cover import frame_is_covered
from sim.cover import Cover


class Clock:
    now = 100.

    def __call__(self):
        return self.now


def stand_in(away_mm=200., grip=30., touching=(False, False)):
    """What Cover reads of a trial's owner; `place` moves the thing."""
    truth = dict(fish=[away_mm / 1000., 0., 0.], q=[0.] * 5 + [grip], pads=list(touching))
    robot = SimpleNamespace(truth=lambda: truth, env=SimpleNamespace(tcp=lambda: (np.zeros(3),)))
    owner = SimpleNamespace(io=SimpleNamespace(robot=robot, clock=Clock()), runtime=SimpleNamespace(executing=False),
                            shim=SimpleNamespace(c4=SimpleNamespace(open_grip=15.)))

    def place(mm):
        truth["fish"] = [mm / 1000., 0., 0.]
    return owner, place


@pytest.mark.parametrize("cameras, hidden", [("wrist", {"wrist"}), ("external", {"column"}), ("both", {"wrist", "column"})])
def test_the_first_look_is_free_and_then_these_cameras_are_covered(cameras, hidden):
    owner, _ = stand_in()
    cover = Cover(owner, cameras)
    cover.before_capture()                                  # before the first block nothing has moved yet
    assert not any(cover.hides(v) for v in ("wrist", "column"))
    owner.runtime.executing = True
    cover.before_capture()
    assert {v for v in ("wrist", "column") if cover.hides(v)} == hidden
    cover.reset()
    assert not any(cover.hides(v) for v in ("wrist", "column"))


def test_covered_when_the_open_jaws_come_near():
    owner, place = stand_in(away_mm=61.)
    owner.runtime.executing = True
    cover = Cover(owner, "both", start_mm=60.)
    cover.before_capture()
    assert not cover.hides("wrist")
    place(59.)
    cover.before_capture()
    assert cover.hides("wrist") and cover.hides("column")
    place(200.)                                             # it stays when the jaws go away again
    cover.before_capture()
    assert cover.hides("wrist")


def test_covered_for_a_time():
    owner, _ = stand_in()
    owner.runtime.executing = True
    cover = Cover(owner, "wrist", seconds=4.)
    cover.before_capture()
    owner.io.clock.now += 3.9
    assert cover.hides("wrist")
    owner.io.clock.now += .2
    cover.before_capture()                                  # and it does not come back
    assert not cover.hides("wrist")


def test_the_system_sees_that_the_lens_is_covered():
    view = np.random.default_rng(0).integers(0, 256, (480, 640, 3), np.uint8)
    cover = Cover(stand_in()[0], "wrist")
    assert not frame_is_covered(letterbox_rgb_image(view, 224))
    assert frame_is_covered(letterbox_rgb_image(cover.picture(view), 224))


def test_an_invisible_thing_is_still_there():
    from sim import exam
    scene = exam.item("random", 0, check=False)["scene"]
    hidden = exam.invisible(scene)
    for before, after in zip(scene["things"], hidden["things"]):
        if before["role"] != "target":
            assert after is before
            continue
        assert [g["pos"] for g in after["spec"]["geoms"]] == [g["pos"] for g in before["spec"]["geoms"]]
        assert all(g["rgba"][3] == 0. for g in after["spec"]["geoms"]) and before["spec"]["geoms"][0]["rgba"][3] == 1.
