"""Recorded episodes, for the training programs.

An episode is a folder ep_* with
  data.npz    q [T + 1, 8]: joint positions before every command and at the end (seven in rad, the gripper
              opening in m), at 10 Hz
              cmd [T, 8] or [T, 16]: the target commands and, behind them if they differ, the executed ones
  meta.json   task: the instruction. Optional:
              begin: the first action segment used for training (earlier segments serve only as history, for
              example an erroneous motion)
              weight: sampling weight of the episode
              job: an integer; the episodes of every 50th job are held out
              truth {names, places [T // 5 + 1, N, 3]}: ground-truth object positions, only for parts() below
  NAME.npy, NAME.scale.npy (NAME: vision.NAME): features of the wrist and the external image before every
              fifth command, quantized as in vision.py
"""
import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import vision
from .model import BLOCK, HORIZON, Past

MOST = 140                                 # maximum number of action segments per episode
SHUT = 0.04                                # a command below this value (m) closes the gripper


def holds(commands):
    """[(close, open again)]: the commands at which the gripper closes and opens"""
    shut = np.concatenate(([False], commands[:, 7] < SHUT))
    at = np.flatnonzero(shut[1:] != shut[:-1])
    return [(int(at[i]), int(at[i + 1]) if i + 1 < len(at) else len(commands)) for i in range(0, len(at), 2)]


def parts(q, commands, meta, carried):
    """Selection of the informative action segments of an episode -> near, good [140]

    near: the gripper closes or opens within the next 1.5 s; these segments are rare and decisive, so they are sampled
    more often. good: excludes segments in which the arm is stationary for a full second, in which the gripper closed
    without an object or on a wrong one, and in which an object was released that had to be grasped again. carried: the
    objects that have to be transported in this task."""
    near, good, n = np.zeros(MOST, bool), np.ones(MOST, bool), len(commands)
    span = lambda a, b: slice(max(0, (a - 15) // BLOCK + 1), min(MOST, b))
    grips = holds(commands)
    for shut, opened in grips:
        near[span(shut, shut // BLOCK + 1)] = True
        if opened < n:
            near[span(opened, opened // BLOCK + 1)] = True
    for s in range(min(MOST, (n - 10) // BLOCK + 1)):
        a = BLOCK * s
        jaw = commands[a:a + 10, 7] < SHUT
        if np.abs(q[a:a + 11, :7] - q[a, :7]).max() < 0.02 and jaw.all() == jaw.any():
            good[s] = False
    truth = meta.get("truth") or {}
    if not carried or not set(carried) <= set(truth.get("names", ())):
        return near, good
    places = np.asarray(truth["places"], np.float32)[:, [truth["names"].index(o) for o in carried]]
    moved, last = [], len(places) - 1
    for shut, opened in grips:
        way = np.linalg.norm(places[min(opened // BLOCK + 1, last)] - places[min(shut // BLOCK, last)], axis=-1)
        moved.append(int(way.argmax()) if way.max() > 0.03 or opened >= n else None)
    for i, ((shut, opened), thing) in enumerate(zip(grips, moved)):
        if thing is None and not shut < BLOCK * meta.get("begin", 0) <= opened:
            good[span(shut, opened // BLOCK + (opened >= n))] = False
        elif thing is not None and opened < n and thing in moved[i + 1:]:
            good[span(opened, opened // BLOCK + 1)] = False
    return near, good


class Episodes:
    """Joint positions, commands and tasks of all episodes (in GPU memory); their image features remain on disk until
    they are requested by Card."""

    def __init__(self, folders, words, device="cuda", tasks=None, weights=None):
        """tasks {instruction: [names of the objects to be transported]}, weights {instruction: sampling weight}"""
        self.device, tasks, weights = device, tasks or {}, weights or {}
        found = sorted(p for f in folders for p in Path(f).glob("ep_*") if (p / "data.npz").exists())

        def read(folder):
            with np.load(folder / "data.npz") as d:
                q, c = d["q"].astype(np.float32), d["cmd"].astype(np.float32)
            meta = json.loads((folder / "meta.json").read_text())
            if len(q) != len(c) + 1 or len(c) < 6 or not (np.isfinite(q).all() and np.isfinite(c).all()):
                return None
            return folder, q, c[:, :8], c[:, -8:], meta, *parts(q, c[:, :8], meta, tasks.get(meta["task"]))
        with ThreadPoolExecutor(16) as pool:
            rows = [r for r in pool.map(read, found) if r]
        self.folders, q, learn, given, metas, near, good = zip(*rows)
        self.length, texts = np.array([len(c) for c in learn]), sorted({m["task"] for m in metas})
        self.apart = np.array([m.get("job", 1) % 50 == 0 for m in metas])
        self.weight = np.array([m.get("weight", 1.0) * weights.get(m["task"], 1.0) for m in metas])
        put = lambda x, kind=torch.long: torch.as_tensor(np.asarray(x), dtype=kind).to(device)
        start = lambda n: np.concatenate(([0], np.cumsum(n)[:-1]))
        self.on_card = dict(q=put(np.concatenate(q), torch.float32),
            learn=put(np.concatenate(learn), torch.float32), given=put(np.concatenate(given), torch.float32),
            q0=put(start(self.length + 1)), c0=put(start(self.length)), n=put(self.length),
            begin=put([m.get("begin", 0) for m in metas]), near=put(np.stack(near), torch.bool),
            good=put(np.stack(good), torch.bool), text=words(texts, device),
            early=put(np.full(len(metas), 0.3), torch.float32),
            task=put([texts.index(m["task"]) for m in metas]))

    def patches(self, e):
        v, s = (np.load(self.folders[e] / f"{vision.NAME}{end}.npy") for end in ("", ".scale"))
        if len(v) != self.length[e] // BLOCK + 1:
            raise ValueError(f"{self.folders[e]}: {len(v)} pictures for {self.length[e]} commands")
        return e, torch.from_numpy(v).pin_memory(), torch.from_numpy(s).pin_memory()


class Card:
    """Cache of the quantized image features of some hundred episodes in GPU memory. New episodes replace the oldest
    ones; batches are sampled from the cached episodes."""

    def __init__(self, episodes, pictures, device="cuda"):
        self.v = torch.empty((pictures, 2, vision.PATCHES, vision.FEATURE_DIM), dtype=torch.int8, device=device)
        self.s = torch.empty((pictures, 2, vision.PATCHES, vision.SCALES), dtype=torch.float16, device=device)
        self.episodes, self.head, self.here = episodes, 0, []

    def add(self, e, v, s):
        k = len(v)
        if self.head + k > len(self.v):
            self.here, self.head = [x for x in self.here if x[1] < self.head], 0
        self.here = [x for x in self.here if x[1] + x[2] <= self.head or x[1] >= self.head + k]
        self.v[self.head:self.head + k].copy_(v, non_blocking=True)
        self.s[self.head:self.head + k].copy_(s, non_blocking=True)
        self.here.append((e, self.head, k))
        self.head += k

    def rows(self, h, n, generator, events=3.0):
        """n samples with h preceding action segments -> episode, segment, index of its first image. events:
        oversampling factor of the segments before the gripper closes or opens. In episodes that begin with an
        erroneous motion, a fraction (on_card["early"]) of the samples comes from the first three segments after it."""
        c, device = self.episodes.on_card, self.v.device
        e, first = torch.as_tensor(np.array(self.here), device=device)[:, :2].T
        low = c["begin"][e].clamp_min(h)
        count = (c["n"][e] - BLOCK * low + BLOCK - 1).clamp_min(0) // BLOCK
        s = torch.arange(MOST, device=device)[None]
        there = (s >= low[:, None]) & (s < (low + count)[:, None]) & c["good"][e]
        chance = there * (1 + (events - 1) * c["near"][e])
        flat = torch.multinomial(chance.float().flatten(), n, replacement=True, generator=generator)
        i, s = flat // MOST, flat % MOST
        dice = lambda: torch.rand(n, generator=generator, device=device)
        early = low[i] + torch.minimum((3 * dice()).long(), count[i] - 1)
        s = torch.where((c["begin"][e[i]] > 0) & (dice() < c["early"][e[i]]), early, s)
        return e[i], s, first[i]

    def batch(self, h, rows):
        """-> Past; and of the next forty commands: the target commands, the joint positions after each, and a validity
        mask (beyond the end of an episode the last command is continued)"""
        (e, s, first), c, device = rows, self.episodes.on_card, self.v.device
        q0, c0, now, back = c["q0"][e], c["c0"][e], BLOCK * s, torch.arange(h + 1, device=device) - h
        five, six, forty = (torch.arange(k, device=device) for k in (BLOCK, BLOCK + 1, HORIZON))
        begin, frames = now[:, None] + BLOCK * back[None, :-1], (first + s)[:, None] + back[None]
        past = Past(vision.unpack(self.v[frames], self.s[frames], chunk=1 << 20),
            c["q"][q0[:, None] + now[:, None] + BLOCK * back[None]],
            c["given"][c0[:, None, None] + begin[..., None] + five],
            c["q"][q0[:, None, None] + begin[..., None] + six], c["text"][c["task"][e]])
        ahead = now[:, None] + forty[None]
        there = ahead < c["n"][e][:, None]
        ahead = torch.minimum(ahead, c["n"][e][:, None] - 1)
        return past, c["learn"][c0[:, None] + ahead], c["q"][q0[:, None] + ahead + 1], there


def feed(episodes, chosen, weight, seed, waiting=24, readers=4):
    """A queue that is kept filled with episodes and their image features; the sampling probability of an episode is
    proportional to its weight."""
    out, rng, p = queue.Queue(waiting), np.random.default_rng(seed), weight / weight.sum()

    def run():
        with ThreadPoolExecutor(readers) as pool:
            while True:
                some = rng.choice(chosen, min(2000, int((p > 0).sum())), replace=False, p=p)
                for i in range(0, len(some), 64):
                    for x in pool.map(episodes.patches, some[i:i + 64]):
                        out.put(x)
    threading.Thread(target=run, daemon=True).start()
    return out


def mean(values, there):
    """over the valid commands: every row has the same weight"""
    w = there.to(values)[..., None]
    return ((values * w).sum((1, 2)) / (there.sum(1) * values.shape[-1])).mean()


def near_and_far(values, there):
    """half from the next five commands, half from all forty"""
    return (mean(values, there) + mean(values[:, :BLOCK], there[:, :BLOCK])) / 2
