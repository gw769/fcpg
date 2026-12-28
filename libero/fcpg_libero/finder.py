"""Localization of the target object in the wrist image.

A small Transformer processes the image patches and the task index. For up to two object types it predicts for every
patch the fraction covered by such an object (one that is not yet at its goal), the position of the object centre within
the patch, and the depth. It is trained on simulated images with ground-truth labels; at test time it receives only the
image.
"""
import numpy as np
import torch
from torch import nn

from . import vision

KINDS, CELL = 2, 2 * vision.PATCH          # a patch is 32 pixels wide in the wrist image of 640 x 480
GRID_W, GRID_H = vision.GRID_W, vision.GRID_H
CENTRES = np.stack(np.meshgrid(np.arange(GRID_W), np.arange(GRID_H)), -1).reshape(-1, 2) * CELL + (CELL - 1) / 2


class ObjectFinder(nn.Module):
    def __init__(self, tasks=40, dim=256, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.config = dict(tasks=tasks, dim=dim, layers=layers, heads=heads, dropout=dropout)
        self.inp, self.pos = nn.Linear(vision.FEATURE_DIM, dim), nn.Parameter(0.02 * torch.randn(vision.PATCHES, dim))
        self.task = nn.Embedding(tasks, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout, batch_first=True, norm_first=True)
        self.body, self.norm = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False), nn.LayerNorm(dim)
        self.out = nn.Linear(dim, KINDS * 4)

    def forward(self, patches, task):
        """[B, 300, 1024], [B] -> logit of the covered fraction [B, 2, 300], object centre within the patch [B, 2, 300,
        2], log of the depth [B, 2, 300]"""
        x = self.inp(patches.float()) + self.pos + self.task(task)[:, None]
        y = self.out(self.norm(self.body(x))).float().unflatten(-1, (KINDS, 4)).transpose(1, 2)
        return y[..., 0], 0.5 * torch.tanh(y[..., 1:3]), y[..., 3]


def around(mask):
    """the patches of a mask and their neighbours"""
    wide = np.pad(mask, 1)
    return np.any([np.roll(wide, (r, c), (0, 1)) for r in (-1, 0, 1) for c in (-1, 0, 1)], 0)[1:-1, 1:-1]


def patches_together(on):
    """connected components of the patches"""
    left, out = on.copy(), []
    while left.any():
        group = np.zeros_like(on)
        group[tuple(np.argwhere(left)[0])] = True
        while (more := around(group) & on).sum() > group.sum():
            group = more
        left &= ~group
        out.append(group)
    return out


def decode(share, offset, log_depth, kinds, jaw, threshold=0.25, min_pixels=30.0):
    """One image: of all detected objects, the one nearest to the projected fingertip midpoint (jaw, in pixels) -> dict
    or None"""
    best = None
    for k in range(kinds):
        for group in patches_together((share[k] >= threshold).reshape(GRID_H, GRID_W)):
            cells = np.flatnonzero(around(group))
            w = share[k][cells]
            total = float(w.sum())
            if total * CELL ** 2 < min_pixels:
                continue
            centre = (w[:, None] * (CENTRES[cells] + CELL * offset[k, cells])).sum(0) / total
            distance = float(np.hypot(*(centre - np.asarray(jaw, np.float64))))
            if best is None or distance < best["distance"]:
                depth = float(np.exp((w * log_depth[k, cells]).sum() / total))
                best = dict(channel=k, centre=centre, depth=depth, distance=distance)
    return best
