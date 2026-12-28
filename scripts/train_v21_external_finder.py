"""Fine-tuning of the object localization network for the external camera, on the images of
scripts/make_finder_pictures.py.

python scripts/train_v21_external_finder.py models/external-finder.pt --images TRAIN --held-out HELD_OUT --work WORK

The training starts from models/object-finder.pt, the network for both cameras (fcpg/v21_object_finder.py; same
architecture, same loss), which remains in use for the wrist camera. For each image the network is queried for the
object and for the container, conditioned on the mean DINOv3-L feature within their masks in the demonstration images,
and for those of another scene, which are absent. The images are encoded once by the frozen DINOv3-L, exactly as in the
live system; their tokens are stored in WORK.

--held-out: images of evaluation scenes (never used for training); --references names the folder with the reference
files of their unseen objects (sim/demonstrations.py); the fish and the paper box have
models/object-finder-references.npz.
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
from fcpg import v21_object_finder as finder

BATCH, RATE, WARM_UP = 96, 4e-4, 200


def encode(folder, work, device):
    """The tokens of a folder's images and the reference features from its demonstration images, one file per file;
    existing ones are kept. -> the files"""
    from fcpg.v21_live_encoder import ModelTokens, dinov3_int8_with_prefix
    encoder, out = None, []
    work.mkdir(parents=True, exist_ok=True)

    def tokens_of(small):
        pictures = np.zeros((len(small), 224, 224, 3), np.uint8)
        pictures[:, 28:196] = small
        return dinov3_int8_with_prefix(encoder.model, pictures, device, 96)[:2]

    for path in sorted(folder.glob("part-*.npz")):
        done = work / path.name
        if not done.exists():
            encoder = encoder or ModelTokens(device)
            with np.load(path) as z:
                tokens, scales = tokens_of(z["pictures"])
                keep = dict(tokens=tokens, scales=scales, ids=z["ids"], outlines=z["outlines"], cameras=z["cameras"])
                if "shown" in z.files:
                    n, m = z["shown"].shape[:2]
                    seen, size = tokens_of(z["shown"].reshape(n * m, *z["shown"].shape[2:]))
                    seen = (seen.astype(np.float32) * size[..., None]).reshape(n, m, 196, 1024)
                    keep.update(shown_ids=z["shown_ids"], references=np.stack([[_reference(seen[i], z["shown_patches"][i, :, k])
                                                                               for k in range(2)] for i in range(n)]))
                np.savez(work / ("unfinished-" + path.name), **keep)
            (work / ("unfinished-" + path.name)).rename(done)
        out.append(done)
    return out


def _reference(tokens, patches):
    """[2, 1024] the reference feature from the images of the first demonstration scene and from those of the second
    (zeros: not visible in it)."""
    pairs = [finder.reference(tokens[i:i + 2], patches[i:i + 2]) for i in (0, 2)]
    return np.stack([np.zeros(1024, np.float32) if r is None else r for r in pairs])


class Pictures:
    """The encoded images in GPU memory, the two masks of each, and the reference features on which the network is
    conditioned."""

    def __init__(self, paths, device, references=None):
        files = [np.load(p) for p in paths]
        self.ids = np.concatenate([z["ids"] for z in files])
        self.outlines = torch.from_numpy(np.concatenate([z["outlines"] for z in files])).to(device)
        self.scales = torch.from_numpy(np.concatenate([z["scales"] for z in files])).to(device)
        self.tokens = torch.empty((len(self.ids), 196, 1024), dtype=torch.int8, device=device)
        at = 0
        for z in files:
            part = torch.from_numpy(z["tokens"])
            self.tokens[at:at + len(part)] = part.to(device)
            at += len(part)
        if references is None:
            ids, told = (np.concatenate([z[k] for z in files]) for k in ("shown_ids", "references"))
        else:
            ids = np.unique(self.ids[:, 0])
            told = np.stack([references(int(i)) for i in ids])[:, :, None].repeat(2, 2)
        order = np.argsort(ids)
        self.scene = torch.from_numpy(order[np.searchsorted(ids[order], self.ids[:, 0])]).to(device)
        self.told = torch.from_numpy(told).float().to(device)                               # [scenes, 2, 2, 1024]

    def __len__(self):
        return len(self.tokens)

    def read(self, rows):
        return self.tokens[rows].float() * self.scales[rows].float()[..., None]


def exam_references(folder):
    """scene id of make_finder_pictures.py --groups -> [2, 1024] external reference features of object and container."""
    def of(number):
        from sim import exam
        group, index = exam.CATEGORIES[number // 100000], number % 100000
        path = Path(folder) / f"{index}.npz" if group in exam.NEW_THINGS else model_files.FINDER_REFERENCES
        with np.load(path, allow_pickle=False) as z:
            return np.stack([np.float32(z["column_reference"]), np.float32(z["column_box_reference"])])
    return of


def told_of(data, scenes, which):
    """One reference feature per query: from one demonstration scene, from the other, or from both; scenes without a
    visible object are excluded."""
    both = data.told[scenes, which]                                                         # [n, 2, 1024]
    there = (both.abs().sum(-1) > 0).float()
    pick = torch.randint(0, 3, (len(scenes),), device=both.device)
    weight = torch.stack((pick != 1, pick != 0), 1).float() * there
    weight = torch.where(weight.sum(1, keepdim=True) > 0, weight, there)
    return (both * weight[..., None]).sum(1) / weight.sum(1, keepdim=True).clamp(min=1.)


def loss_of(model, data, rows):
    n, device = len(rows), rows.device
    which = torch.cat((torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.long), torch.randint(0, 2, (n,)))).to(device)
    scenes = data.scene[rows].repeat(3)
    scenes[2 * n:] = data.scene[torch.randint(0, len(data), (n,), device=device)]      # from another scene: absent here
    told = told_of(data, scenes, which)
    own = told_of(data, data.scene[rows], which[2 * n:])
    same = F.cosine_similarity(told[2 * n:], own, dim=-1) > .8                       # unless the appearance is the same
    wanted = data.outlines[rows.repeat(3), which].float() / 255.
    wanted[2 * n:] = 0.
    ask = torch.cat((torch.ones(2 * n, dtype=torch.bool, device=device), ~same)) & (told.abs().sum(-1) > 0)
    tokens = data.read(rows)
    tokens = tokens * (torch.rand(tokens.shape[:2], device=device) > .1 * torch.rand(n, 1, device=device))[..., None]
    out = model.forward_full(tokens.repeat(3, 1, 1)[ask], told[ask])
    wanted = wanted[ask]
    there = wanted.sum((1, 2)) >= 1.
    grid = (torch.arange(finder.OUT, device=device) + .5) / finder.OUT
    mass = wanted.sum((1, 2)).clamp(min=1e-6)
    centre = torch.stack(((wanted.sum(1) * grid).sum(1), (wanted.sum(2) * grid).sum(1)), 1) / mass[:, None]
    off = (F.smooth_l1_loss(out["centre_norm"].float(), centre, beta=.02, reduction="none").sum(1) * there).sum() / there.sum()
    return (finder.loss(out["mask_logits"], wanted, there) + 2. * off
            + .1 * F.binary_cross_entropy_with_logits(out["presence_logit"], there.float()))


@torch.no_grad()
def judge(model, data, rows):
    """Per query the intersection over union of predicted and true cells, for images that show at least 5 cells of the
    object."""
    said = []
    for which, name in enumerate(("thing", "container")):
        overlap = []
        for part in rows.split(256):
            told = data.told[data.scene[part], which]
            told = told.sum(1) / (told.abs().sum(-1, keepdim=True) > 0).sum(1).clamp(min=1)
            found = torch.sigmoid(model(data.read(part), told).float()) >= finder.FOUND
            true = data.outlines[part, which] >= 128
            use = true.sum((1, 2)) >= 5
            overlap.append(((found & true).sum((1, 2)) / (found | true).sum((1, 2)).clamp(min=1))[use])
        overlap = torch.cat(overlap)
        said.append(f"{name} {overlap.mean():.3f}, under a half in {100 * (overlap < .5).float().mean():.1f}%")
    return "; ".join(said)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--images", "--pictures", dest="pictures", type=Path, nargs="+", required=True)
    ap.add_argument("--held-out", type=Path, nargs="*", default=[])
    ap.add_argument("--references", type=Path, default=None)
    ap.add_argument("--work", type=Path, required=True, help="folder in which the tokens are stored")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.manual_seed(0)
    device = args.device
    folders = {f: encode(f, args.work / f.name, device) for f in (*args.pictures, *args.held_out)}
    torch.cuda.empty_cache()
    data = Pictures([p for f in args.pictures for p in folders[f]], device)
    tests = {f.name: Pictures(folders[f], device, exam_references(args.references)) for f in args.held_out}
    scenes = np.unique(data.ids[:, 0])
    aside = np.isin(data.ids[:, 0], scenes[::50])                               # every 50th scene is held out
    train, other = (torch.from_numpy(np.flatnonzero(m)).to(device) for m in (~aside, aside))
    model, blob = finder.load(model_files.FINDER, device)
    average, _ = finder.load(model_files.FINDER, device)

    def report(when):
        print(f"{when}: other scenes: {judge(average, data, other)}" + "".join(
            f" | {k}: {judge(average, t, torch.arange(len(t), device=device))}" for k, t in tests.items()), flush=True)

    print(f"{len(train)} pictures to learn from, {len(other)} of other scenes", flush=True)
    report("before")
    model.train()
    steps, step, started = args.epochs * (len(train) // BATCH), 0, time.time()
    if not steps:
        sys.exit(f"{len(train)} pictures are fewer than one batch of {BATCH}: make more")
    optimizer = torch.optim.AdamW(model.parameters(), RATE, weight_decay=.02)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: min(1., (i + 1) / WARM_UP) * (
        .5 + .5 * math.cos(math.pi * min(1., i / steps))) + .002)
    for epoch in range(1, args.epochs + 1):
        for rows in train[torch.randperm(len(train), device=device)].split(BATCH):
            if len(rows) < BATCH:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_of(model, data, rows)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            schedule.step()
            step += 1
            with torch.no_grad():
                torch._foreach_lerp_(list(average.parameters()), list(model.parameters()),
                                     1. - min(.998, (1. + step) / (10. + step)))
        if epoch % 4 == 0 or epoch in (1, args.epochs):
            report(f"epoch {epoch}, {time.time() - started:.0f} s")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            finder.save(args.out, average, **{k: v for k, v in blob.items() if k not in ("config", "state")},
                        further_steps=step)


if __name__ == "__main__":
    main()
