"""Train the hand forecast (fcpg/v21_hand_forecast.py) on pictures of scripts/make_camera_pictures.py.

python scripts/train_v21_hand_forecast.py models/hand-forecast.pt --pictures TRAIN ROOMS --held-out HELD_OUT --work WORK

The pictures go through the frozen DINOv3-L once, exactly as in the live system (fcpg/v21_live_encoder.py), and its tokens
(int8, 200 KB a picture) are kept in WORK. For every picture the network is asked, anew in every round, for 64 places the
jaws could go to: most of them low over the table within the arm's reach, some close to where the jaws are, the rest
anywhere the planner may ask for; and for the places where the parts of the arm are, which the picture itself shows. The
simulator says at which pixel each place is seen. The error counts in millimetres:
how far beside the place the jaws would go to be seen at the pixel the network gave. Up to 30% of a picture's patches are
left out while training. It is judged by the same millimetres, on average over the part of the table within the arm's
reach that the picture shows.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("V21_ENCODER", "dinov3_vitl16")
os.environ.setdefault("V21_DINOV2", "off")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from fcpg import model_files
from fcpg.v21_alignment_cem import IMAGE, load_column_camera
from fcpg.v21_hand_forecast import PATCHES, PLACES, SCHEMA, HandForecast, arm_points

BATCH, RATE, WARM_UP = 256, 5e-4, 600
ASKED = 64                                      # places of each picture in each round
RAW = IMAGE / 640.                              # letterbox224 pixels to one of the 640 x 480 picture
WITHIN = 0.35                                   # m: places further from the arm's base count less
BESIDE = 1.5 * IMAGE                            # px from the middle of the picture: further out nothing is asked


def encode(folder, work, device):
    """The tokens of a folder's pictures, one file per file; those already there stay. -> the files"""
    from fcpg.v21_live_encoder import ModelTokens, dinov3_int8_with_prefix
    encoder, out = None, []
    work.mkdir(parents=True, exist_ok=True)
    for path in sorted(folder.glob("part-*.npz")):
        done = work / path.name
        if not done.exists():
            encoder = encoder or ModelTokens(device)
            with np.load(path) as z:
                pictures = np.zeros((len(z["pictures"]), 224, 224, 3), np.uint8)
                pictures[:, 28:196] = z["pictures"]
                tokens, scales, _ = dinov3_int8_with_prefix(encoder.model, pictures, device, 96)
                np.savez(work / ("unfinished-" + path.name), tokens=tokens, scales=scales,
                         **{k: z[k] for k in ("cameras", "joints", "ids")})
            (work / ("unfinished-" + path.name)).rename(done)
        out.append(done)
    return out


class Pictures:
    """The encoded pictures on the graphics card, where the arm was in each, and the simulator's cameras to mark them by."""

    def __init__(self, paths, arm, device):
        self.device, self.table_z = device, arm.table_z
        labels = {k: [] for k in ("cameras", "joints", "ids", "scales")}
        for path in paths:                                    # one after another: they may be thousands
            with np.load(path) as z:
                for k, parts in labels.items():
                    parts.append(z[k])
        labels = {k: np.concatenate(parts) for k, parts in labels.items()}
        self.tokens = torch.empty((len(labels["ids"]), PATCHES, 1024), dtype=torch.int8, device=device)
        at = 0
        for path in paths:
            with np.load(path) as z:
                part = torch.from_numpy(z["tokens"])
            self.tokens[at:at + len(part)] = part.to(device)
            at += len(part)
        self.scales, self.ids = torch.from_numpy(labels["scales"]).to(device), labels["ids"]
        self.cameras = torch.from_numpy(labels["cameras"]).float().to(device)
        hinges = arm.to_hinges(labels["joints"])
        self.points = torch.from_numpy(np.stack([arm_points(arm.kinematics, h) for h in hinges])).float().to(device)

    def __len__(self):
        return len(self.tokens)

    def read(self, rows):
        return self.tokens[rows].float() * self.scales[rows].float()[..., None]


def seen_at(cameras, places):
    """The pixels [B, n, 2] at which the cameras [B, 13] see places [B, n, 3], how these move with the place along x and
    y [B, n, 2, 2] (px a metre), and whether the place is ahead (HandForecast) [B, n]."""
    axes = cameras[:, :9].reshape(-1, 3, 3)
    local = (places - cameras[:, None, 9:12]) @ axes.mT
    depth = local[..., 2].clamp(min=1e-3)
    flat, scale = local[..., :2] / depth[..., None], cameras[:, 12, None, None] * RAW
    slope = (axes[:, None, :2, :2] - flat[..., None] * axes[:, None, 2:, :2]) * (scale / depth[..., None])[..., None]
    pixels = flat * scale + IMAGE / 2.
    return pixels, slope, (local[..., 2] > .05) & ((pixels - IMAGE / 2.).abs() < BESIDE).all(-1)


def beside(slope, error):
    """[...] m: how far a pixel error [..., 2] puts the jaws beside the place they should go to."""
    square = slope.mT @ slope + 2500. * torch.eye(2, device=slope.device)
    return torch.linalg.solve_ex(square, (slope.mT @ error[..., None]))[0][..., 0]


def asked_places(points, table_z, n):
    """n places for each picture, and those of the arm's parts [B, n + 8, 3]."""
    B, device = len(points), points.device
    low, high = (torch.tensor([axis[k] for axis in PLACES], device=device).float() for k in (0, -1))
    anywhere = low + (high - low) * torch.rand(B, n, 3, device=device)
    reach = (.1 ** 2 + (.46 ** 2 - .1 ** 2) * torch.rand(B, n, device=device)).sqrt()
    turn = 1.75 * (2. * torch.rand(B, n, device=device) - 1.)
    over = torch.stack((reach * turn.cos(), reach * turn.sin(), .15 * torch.rand(B, n, device=device) ** 2), -1)
    now = points[:, None, -2:].mean(2) - torch.tensor([0., 0., table_z], device=device)
    close = now + .06 * torch.randn(B, n, 3, device=device)
    which = torch.rand(B, n, 1, device=device)
    places = torch.where(which < .6, over, torch.where(which < .8, close, anywhere))
    places[..., 2] = places[..., 2].clamp(0., float(high[2])) + table_z
    return torch.cat((places, points), 1)


def loss_of(model, tokens, points, cameras, places):
    pixels, slope, ahead = seen_at(cameras, places)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        answer, front = model(tokens, points, places)
    error = torch.where(ahead[..., None], answer - pixels, 0.)
    metres = beside(slope, error).norm(dim=-1)
    absolute = torch.where(metres < .02, metres * metres / .04, metres - .01).clamp(max=.5)      # smooth within 2 cm
    weight = ahead / (1. + (places[..., :2].norm(dim=-1) / WITHIN) ** 2)
    absolute = (absolute * weight).sum() / weight.sum()
    in_picture = (error.abs().sum(-1) / IMAGE * ahead).sum() / ahead.sum()
    return 20. * absolute + 5. * in_picture + .1 * F.binary_cross_entropy_with_logits(front, ahead.float())


@torch.no_grad()
def judge(model, data, rows, close=False):
    """Millimetres beside the true place, over the places on the table within reach that each picture shows (close: only
    those within 8 cm of where the jaws are)."""
    grid = torch.tensor([(x, y, data.table_z) for x in np.arange(.08, .41, .04) for y in np.arange(-.30, .31, .05)
                         if .14 < math.hypot(x, y) < .40], device=data.device).float()
    out = []
    for part in rows.split(512):
        places = grid[None].expand(len(part), -1, -1)
        pixels, slope, _ = seen_at(data.cameras[part], places)
        inside = ((pixels - IMAGE / 2.).abs() < torch.tensor([110., 82.], device=data.device)).all(-1)
        if close:
            inside = inside & ((places - data.points[part][:, None, -2:].mean(2))[..., :2].norm(dim=-1) < .08)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            answer, _ = model(data.read(part), data.points[part], places)
        off = torch.linalg.solve_ex(slope.double(), (answer - pixels).double()[..., None])[0][..., 0].norm(dim=-1)
        error = (off.nan_to_num(9.).clamp(max=9.) * inside).sum(1) / inside.sum(1).clamp(min=1)
        out.append(1000. * error[inside.any(1)])
    error = torch.cat(out)
    return f"{error.mean():.1f} mm on average, {error.quantile(.5):.1f} in half, {error.quantile(.95):.0f} in 95%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--pictures", type=Path, nargs="+", required=True)
    ap.add_argument("--held-out", type=Path, nargs="*", default=[], help="folders to measure with, never trained on")
    ap.add_argument("--work", type=Path, required=True, help="where the tokens are kept")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.manual_seed(0)
    arm, device = load_column_camera(model_files.ARM_AND_TABLE), args.device
    folders = {str(f): encode(f, args.work / f.name, device) for f in (*args.pictures, *args.held_out)}
    torch.cuda.empty_cache()
    data = Pictures([p for f in args.pictures for p in folders[str(f)]], arm, device)
    tests = {f.name: Pictures(folders[str(f)], arm, device) for f in args.held_out}
    scenes = np.unique(data.ids[:, 0])
    aside = np.isin(data.ids[:, 0], scenes[::50])                               # every 50th scene is not trained on
    train, other = (torch.from_numpy(np.flatnonzero(m)).to(device) for m in (~aside, aside))
    print(f"{len(train)} pictures to learn from, {len(other)} of other scenes, {({k: len(t) for k, t in tests.items()})} "
          f"held out", flush=True)
    model, average = HandForecast().to(device), HandForecast().to(device)
    average.load_state_dict(model.state_dict())
    steps, step, started = args.epochs * (len(train) // BATCH), 0, time.time()
    if not steps:
        sys.exit(f"{len(train)} pictures are fewer than one batch of {BATCH}: make more")
    optimizer = torch.optim.AdamW(model.parameters(), RATE, weight_decay=.05, betas=(.9, .98))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: min(1., (i + 1) / WARM_UP) * (
        .5 + .5 * math.cos(math.pi * min(1., i / steps))) + .002)
    for epoch in range(1, args.epochs + 1):
        for rows in train[torch.randperm(len(train), device=device)].split(BATCH):
            if len(rows) < BATCH:
                continue
            tokens, points = data.read(rows), data.points[rows]
            left_out = .3 * torch.rand(BATCH, 1, device=device)
            tokens = tokens * (torch.rand(tokens.shape[:2], device=device) > left_out)[..., None]
            loss = loss_of(model, tokens, points + .001 * torch.randn_like(points), data.cameras[rows],
                           asked_places(points, data.table_z, ASKED))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            schedule.step()
            step += 1
            with torch.no_grad():
                torch._foreach_lerp_(list(average.parameters()), list(model.parameters()),
                                     1. - min(.999, (1. + step) / (10. + step)))
        if epoch % 5 == 0 or epoch in (1, args.epochs):
            print(f"epoch {epoch}, {time.time() - started:.0f} s; other scenes: {judge(average, data, other)}" + "".join(
                f"; {k}: {judge(average, t, torch.arange(len(t), device=device))}, near the jaws "
                f"{judge(average, t, torch.arange(len(t), device=device), close=True)}" for k, t in tests.items()), flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(schema=SCHEMA, config=average.config,
                            state_dict={k: v.cpu() for k, v in average.state_dict().items()}), args.out)


if __name__ == "__main__":
    main()
