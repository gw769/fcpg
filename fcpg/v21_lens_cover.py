"""Reject the image of an occluded lens without inventing a new visual observation.

The submitted ICRA result says a retained real frame stays useful for about
1.5--2.0 s after that camera stops. A sheet over the lens is not that frame.
This module only classifies the pixels and times the hold. It does not write
memory, move the arm, or decide that recognition succeeded.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

PAPER_RETENTION_S = 2.0
VIEWS = ("wrist", "column")
SHARP_EDGE = 13.             # grey values. Occluders of any brightness, with sensor noise: at most 10; the workspace: at least
                             # 30 in the simulator (tables of a single colour), at least 52 on the robot (10,495 images)
SAME_VIEW = .7               # cosine similarity (measured in simulated and in recorded real trials, see README)


def picture_area(gray: np.ndarray) -> np.ndarray:
    """The image without the black bars of the letterbox; an image that is black almost everywhere is returned whole."""
    rows, columns = np.flatnonzero(gray.any(axis=1)), np.flatnonzero(gray.any(axis=0))
    if not len(rows) or min(np.ptp(rows), np.ptp(columns)) < min(gray.shape) // 2:
        return gray
    return gray[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]


def sharpest_edge(image: np.ndarray) -> float:
    """99.7th percentile of the differences between neighbouring blocks of 2 x 2 pixels (grey values)."""
    gray = picture_area(image.astype(np.float32).mean(axis=2))
    h, w = (n // 2 for n in gray.shape)
    blocks = gray[:2 * h, :2 * w].reshape(h, 2, w, 2).mean(axis=(1, 3))
    return float(np.percentile(np.concatenate([np.abs(np.diff(blocks, axis=axis)).ravel() for axis in (0, 1)]), 99.7))


def frame_is_covered(image: np.ndarray) -> bool:
    """Whether the lens is occluded. An occluder on the lens is out of focus: whatever its brightness, its image has no
    sharp edge, while every image of the workspace shows those of the gripper or the arm."""
    if getattr(image, "shape", None) != (224, 224, 3) or image.dtype != np.uint8:
        raise ValueError("lens-cover check requires uint8 RGB [224,224,3]")
    return sharpest_edge(image) < SHARP_EDGE


def similarity_to_stored(tokens, memory, view: int):
    """Cosine similarity of an image (mean of its patch features, [patches, features]) to the most similar one that this
    camera (view 0: wrist, 1: external) delivered before in the trial (VisualMemory). None without a stored image."""
    stored = None if memory is None else memory.features[0, view][memory.valid[0, view]]
    if stored is None or not len(stored):
        return None
    side = int(round(len(tokens) ** .5))
    bar = int(np.ceil(28 * side / 224))                  # rows of patches in the black bars of the letterbox
    picture = slice(bar * side, (side - bar) * side)
    image = torch.as_tensor(np.asarray(tokens), device=stored.device)[picture].float().mean(0)
    return float(F.cosine_similarity(stored[:, picture].float().mean(1), image[None]).max())


def view_is_blocked(tokens, memory, view: int) -> bool:
    """Whether an occluder in front of the camera, in focus or not, hides the view. The wrist camera always shows the
    gripper and the external one the scene, so an image unlike all earlier ones of the trial shows neither."""
    similarity = similarity_to_stored(tokens, memory, view)
    return similarity is not None and similarity < SAME_VIEW


class PaperCoverHold:
    """Remember the last real frame and how long a cover has lasted."""

    def __init__(self, retention_s: float = PAPER_RETENTION_S):
        if not np.isfinite(retention_s) or retention_s <= 0:
            raise ValueError("paper retention must be a positive finite duration")
        self.retention_s = float(retention_s)
        self._real: dict[str, tuple[np.ndarray, float]] = {}

    def update(self, view: str, image: np.ndarray, covered: bool, now: float) -> dict:
        if view not in VIEWS:
            raise ValueError("lens cover view must be wrist or column")
        if not np.isfinite(now):
            raise ValueError("lens cover clock must be finite")
        if not covered:
            self._real[view] = (np.array(image, copy=True), float(now))
            return dict(covered=False, retained_real_frame=False, age_s=0.0,
                        within_paper_window=False)
        saved = self._real.get(view)
        if saved is None:
            return dict(covered=True, retained_real_frame=False, age_s=None,
                        within_paper_window=False)
        _rgb, captured = saved
        age = float(now) - captured
        if age < 0:
            raise ValueError("lens cover clock moved backwards")
        return dict(covered=True, retained_real_frame=True, age_s=age,
                    within_paper_window=bool(age <= self.retention_s))

    def retained_rgb(self, view: str) -> np.ndarray | None:
        saved = self._real.get(view)
        return None if saved is None else saved[0]
