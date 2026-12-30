"""Detection of an occluded camera (paper on the lens). No camera and no robot."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fcpg.letterbox_geometry import letterbox_rgb_image
from fcpg.v21_lens_cover import (PAPER_RETENTION_S, SAME_VIEW, PaperCoverHold, frame_is_covered,
                                 similarity_to_stored, view_is_blocked)


def test_flat_paper_is_covered_and_a_textured_frame_is_not():
    paper = np.full((224, 224, 3), 210, np.uint8)
    scene = np.zeros((224, 224, 3), np.uint8)
    scene[::8] = 255
    scene[:, ::8] = 40
    assert frame_is_covered(paper)
    assert not frame_is_covered(scene)


@pytest.mark.parametrize("level", (0, 8, 60, 120, 240))
@pytest.mark.parametrize("side, vignetting, noise", ((0., 0., 0.), (80., .5, 2.), (0., .7, 12.)))
def test_an_occluded_lens_of_any_brightness_in_the_letterbox_of_the_service(level, side, vignetting, noise):
    """The bars of the letterbox are black: a bright occluder used to be taken for an image of the workspace."""
    y, x = np.meshgrid(np.linspace(-1., 1., 480), np.linspace(-1., 1., 640), indexing="ij")
    gray = (level + side * x) * (1. - vignetting * (x ** 2 + y ** 2) / 2.)
    frame = gray[..., None] + np.random.default_rng(0).normal(0., noise, (480, 640, 3))
    assert frame_is_covered(letterbox_rgb_image(np.clip(frame, 0, 255).astype(np.uint8), 224))


def test_a_gripper_in_front_of_a_plain_table_is_not_an_occlusion():
    frame = np.full((480, 640, 3), 128, np.uint8)
    frame[300:, 200:260] = 240
    frame[300:, 380:440] = 20
    assert not frame_is_covered(letterbox_rgb_image(frame, 224))


def test_a_black_image_with_a_hot_pixel_is_an_occlusion():
    frame = np.zeros((224, 224, 3), np.uint8)
    frame[100, 100] = 255
    assert frame_is_covered(frame)


def test_an_occluder_in_focus_resembles_no_earlier_image_of_its_camera():
    look = np.random.default_rng(0).standard_normal((3, 1, 1024))            # wrist view, external view, occluder
    image = lambda which: np.float32(look[which] + .5 * np.random.default_rng(which).standard_normal((196, 1024)))  # noqa: E731
    memory = SimpleNamespace(features=torch.zeros(1, 2, 4, 196, 1024), valid=torch.zeros(1, 2, 4, dtype=torch.bool))
    assert not view_is_blocked(image(2), None, 0) and not view_is_blocked(image(2), memory, 0)      # nothing to compare
    for view in (0, 1):
        memory.features[0, view, -1], memory.valid[0, view, -1] = torch.from_numpy(image(view)), True
        assert similarity_to_stored(image(view), memory, view) > .99 and not view_is_blocked(image(view), memory, view)
        assert similarity_to_stored(image(2), memory, view) < SAME_VIEW and view_is_blocked(image(2), memory, view)
    assert view_is_blocked(image(1), memory, 0)                              # only images of the same camera count


def test_the_black_bars_of_the_letterbox_do_not_count():
    memory = SimpleNamespace(features=torch.zeros(1, 2, 1, 196, 1024), valid=torch.ones(1, 2, 1, dtype=torch.bool))
    memory.features[0, 0, 0, :, 0], occluder = 1., np.zeros((196, 1024), np.float32)
    occluder[:28, 0] = occluder[168:, 0] = 100.
    occluder[28:168, 1] = 1.
    assert similarity_to_stored(occluder, memory, 0) == pytest.approx(0., abs=1e-6)


def test_cover_keeps_the_last_real_frame_for_two_seconds():
    hold = PaperCoverHold()
    real = np.full((224, 224, 3), 30, np.uint8)
    real[0, 0] = 255
    first = hold.update("column", real, False, 10.0)
    assert first["covered"] is False
    inside = hold.update("column", np.full_like(real, 200), True, 11.5)
    assert inside["retained_real_frame"] and inside["within_paper_window"]
    assert inside["age_s"] == 1.5
    assert np.array_equal(hold.retained_rgb("column"), real)
    outside = hold.update("column", np.full_like(real, 200), True, 10.0 + PAPER_RETENTION_S + 0.01)
    assert outside["retained_real_frame"] and not outside["within_paper_window"]


def test_cover_without_a_prior_real_frame_does_not_invent_one():
    hold = PaperCoverHold()
    decision = hold.update("wrist", np.full((224, 224, 3), 180, np.uint8), True, 1.0)
    assert decision["covered"] and not decision["retained_real_frame"]
    assert hold.retained_rgb("wrist") is None
