"""Mapping of an instruction of LIBERO-plus to one of the forty tasks.

Most of its instructions are one of the forty followed by the name of the variant: words that occur in none of the forty
are ignored. For the paraphrased instructions, words.json contains the scores of all forty tasks: a text encoder
(bge-m3, fine-tuned on our own paraphrases of the forty instructions) has been applied to them once, and its scores are
stored under a hash of the instruction. A small Transformer over the patches of both cameras scores how well the first
images match each task; the task with the largest product of both scores is selected. The images alone never exclude a
task.
"""
import hashlib
import re

import torch
from torch import nn

from . import vision

LEAST = 0.003                              # lower bound of the image score
ONE_SCENE = (list(range(20, 30)), [30, 31])  # tasks with the same scene, which the images cannot distinguish


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def key(text):
    return hashlib.sha1(text.encode()).hexdigest()[:16]


class Reader:
    def __init__(self, table):
        self.tasks, self.shares = table["tasks"], table["shares"]
        self.known, self.same = {w for t in self.tasks for w in words(t)}, {" ".join(words(t)): t for t in self.tasks}

    def __call__(self, line, said, pictures):
        fits = self.shares.get(key(said))
        if fits is not None:
            return self.tasks[line(kind="which", pictures=pictures, words=fits)]
        return self.same[" ".join(w for w in words(said) if w in self.known)]


class InView(nn.Module):
    """[B, 2, 300, 1024] -> [B, 40]: how well each task matches the first two images"""

    def __init__(self, dim=256, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.config = dict(dim=dim, layers=layers, heads=heads, dropout=dropout)
        self.inp = nn.Linear(vision.FEATURE_DIM, dim)
        self.pos = nn.Parameter(0.02 * torch.randn(2 * vision.PATCHES, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, 40)

    def forward(self, x):
        return self.out(self.norm(self.body(self.inp(x.float().flatten(1, 2)) + self.pos).mean(1)))


def shares(logits):
    p = logits.float().softmax(-1).clone()
    for g in ONE_SCENE:
        p[..., g] = p[..., g].mean(-1, keepdim=True)
    return p
