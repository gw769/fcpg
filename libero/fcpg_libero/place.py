"""How far is the held thing from where it belongs?

Every patch of the wrist picture says how deep it is and where from it the held thing's middle and the middle of its
place are. Both middles are weighted means of these votes, and the answer is their difference; so what was learned
from one arrangement holds for a place anywhere in the picture. Trained on pictures of the moment before a thing is
put down, drawn again with hand and thing moved together (labels.py)."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import vision


class PlaceVotes(nn.Module):
    def __init__(self, tasks=40, dim=256, layers=3, heads=4, dropout=0.1):
        super().__init__()
        self.config = dict(tasks=tasks, dim=dim, layers=layers, heads=heads, dropout=dropout)
        self.inp, self.pos = nn.Linear(vision.FEATURE_DIM, dim), nn.Parameter(0.02 * torch.randn(vision.PATCHES, dim))
        self.task, self.whole = nn.Embedding(tasks, dim), nn.Parameter(0.02 * torch.randn(1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout, batch_first=True, norm_first=True)
        self.body, self.norm = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False), nn.LayerNorm(dim)
        self.vote, self.out = nn.Linear(dim, 7), nn.Linear(dim, 3)
        half_w, half_h = vision.GRID_W * 16, vision.GRID_H * 16
        x, y = np.meshgrid((np.arange(vision.GRID_W) + 0.5) * 32 - half_w,
            half_h - (np.arange(vision.GRID_H) + 0.5) * 32)
        # the wrist camera sees 75 degrees
        ray = np.stack((x, y), -1).reshape(-1, 2) / (half_h / np.tan(np.radians(75.0) / 2))
        self.register_buffer("ray", torch.tensor(ray, dtype=torch.float32), persistent=False)

    def forward(self, patches, task, drop=0.0):
        """-> [B, 5]: is a thing in the hand (logit); how far it is from its place, to the right and up in the
        picture, and how high above it (dm); log of the expected error (dm). drop: share of the patches that are
        hidden (training)"""
        x, ray = self.inp(patches.float()) + self.pos + self.task(task)[:, None], self.ray
        if drop > 0:
            keep = torch.randperm(x.shape[1], device=x.device)[:int(round((1 - drop) * x.shape[1]))]
            x, ray = x[:, keep], ray[keep]
        y = self.norm(self.body(torch.cat((self.whole.expand(len(x), 1, -1), x), 1)))
        v, g = self.vote(y[:, 1:]).float(), self.out(y[:, 0]).float()
        at = F.softplus(v[..., 2:3] + 1.0) * ray
        thing, place = (torch.softmax(v[..., i:i + 1], 1) for i in (0, 1))
        off = (thing * (at + v[..., 3:5])).sum(1) - (place * (at + v[..., 5:7])).sum(1)
        return torch.cat((g[:, :1], off, g[:, 1:]), 1)
