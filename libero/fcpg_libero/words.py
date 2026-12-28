"""Which of the forty tasks does a sentence of LIBERO-plus ask for?

Most of its sentences are one of the forty with the name of the variant behind it: words that none of the forty uses
are left aside. For the sentences it says in other words, words.json holds how well the words fit each of the forty
tasks: a text model (bge-m3, trained further on our own ways to say the forty tasks) has read them once, and its
answers are kept under a hash of the sentence. How well the first pictures fit each task is said by a small
Transformer over the patches of both cameras; the task with the largest product is taken. The picture alone can never
rule a task out."""
import hashlib
import re

import torch
from torch import nn

from . import vision

LEAST = 0.003                              # the picture's share counts for at least so much
ONE_SCENE = (list(range(20, 30)), [30, 31])  # tasks on the same table: a picture cannot tell them apart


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
    """[B, 2, 300, 1024] -> [B, 40]: which tasks fit the table in the first two pictures"""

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
