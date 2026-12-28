"""Training of the object localization network for the wrist image (fcpg_libero/finder.py).

usage: python train_finder.py --data FOLDER [FOLDER ...] --planner models/planner.json --out finder.pt

It uses the episodes that contain finder.npz (written by labels.py): for every fifth reading, for up to two object types
and for each of the 300 patches: fraction (uint8, 255: the patch is completely covered by such an object that is not yet
at its goal), offset (int8, / 254: position of the object centre within the patch), depth (float16, m); and looked:
whether an object remained to be grasped. The released network was trained on 98,770 images of 12,622 episodes, in 20
minutes.
"""
import argparse
import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fcpg_libero import vision
from fcpg_libero.finder import KINDS, ObjectFinder, decode


def read(folder, take):
    if not (folder / "finder.npz").exists():
        return None
    meta = json.loads((folder / "meta.json").read_text())
    task = take.get(meta["task"])
    with np.load(folder / "finder.npz") as d:
        frames = np.flatnonzero(d["looked"])
        labels = {k: d[k][frames] for k in ("fraction", "offset", "depth")}
    return dict(folder=folder, frames=frames, task=task["index"], kinds=len(task["things"]),
        apart=meta.get("job", 1) % 50 == 0, **labels) if task and len(frames) else None


def pictures(e, some):
    """a subset of the wrist images of one episode with their labels"""
    v, s = (np.load(e["folder"] / f"{vision.NAME}{end}.npy", mmap_mode="r") for end in ("", ".scale"))
    f, n = e["frames"][some], len(some)
    v, s = np.stack([v[i, 0] for i in f]), np.stack([s[i, 0] for i in f])
    there = np.repeat(np.arange(KINDS)[None] < e["kinds"], n, 0)
    return v, s, np.full(n, e["task"]), there, e["fraction"][some], e["offset"][some], e["depth"][some]


def on_card(parts):
    v, s, task, there, *labels = (torch.from_numpy(np.concatenate(x)).cuda(non_blocking=True) for x in zip(*parts))
    fraction, offset, depth = (x.float() for x in labels)
    return vision.unpack(v, s), task, there[..., None].float(), fraction / 255, offset / 254, depth


def loss_of(answer, there, fraction, offset, depth):
    logits, where, deep = answer
    weight = there * (1 + 4 * (fraction > 0).float())
    share = (F.binary_cross_entropy_with_logits(logits, fraction, reduction="none") * weight).sum() / weight.sum()
    w, has = fraction * there, (depth > 0).float() * fraction * there
    middle = (w[..., None] * (where - offset).abs()).sum() / (2 * w.sum()).clamp(min=1e-6)
    away = (has * (deep - depth.clamp(min=1e-3).log()).abs()).sum() / has.sum().clamp(min=1e-6)
    return 4 * share + middle + away


@torch.no_grad()
def errors(net, episodes):
    """on held-out episodes: detections, misses, false detections, and the errors of position (pixels) and depth, for
    the object nearest to the image centre"""
    net.eval()
    n, off, deep = dict(right=0, wrong=0, missed=0, invented=0), [], []
    for e in episodes:
        patches, task, *_ = on_card([pictures(e, np.arange(len(e["frames"])))])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            share, where, depth = (x.float().cpu().numpy() for x in net(patches, task))
        for k in range(len(share)):
            truth = decode(e["fraction"][k] / 255, e["offset"][k] / 254,
                np.log(np.maximum(e["depth"][k].astype(float), 1e-3)), e["kinds"], (320, 240), 0.1)
            found = decode(1 / (1 + np.exp(-share[k])), where[k], depth[k], e["kinds"], (320, 240))
            if truth and found:
                off.append(float(np.hypot(*(found["centre"] - truth["centre"]))))
                deep.append(abs(found["depth"] / truth["depth"] - 1))
                n["right" if off[-1] < 64 else "wrong"] += 1
            elif truth or found:
                n["missed" if truth else "invented"] += 1
    net.train()
    half, most = np.percentile(off or [np.nan], (50, 90)).round(1).tolist()
    return dict(n, **{"error in pixels (half, 90 %)": (half, most),
        "error of the depth": round(float(np.median(deep or [np.nan])), 3)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--planner", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=4e-4)
    args = ap.parse_args()
    torch.manual_seed(0)
    take = json.loads(args.planner.read_text())["take"]
    folders = sorted(p for f in args.data for p in f.glob("ep_*"))
    with ThreadPoolExecutor(16) as pool:
        episodes = [e for e in pool.map(lambda p: read(p, take), folders) if e]
    train, apart = [e for e in episodes if not e["apart"]], [e for e in episodes if e["apart"]]
    many = np.array([len(e["frames"]) for e in train], float)
    print(f"{len(train)} episodes with {int(many.sum())} pictures; {len(apart)} episodes kept apart", flush=True)
    net, waiting = ObjectFinder().cuda(), queue.Queue(12)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)

    def feed(seed):
        rng = np.random.default_rng(seed)
        while True:
            four = lambda n: np.sort(rng.choice(n, min(4, n), replace=False))
            some = rng.choice(len(train), 32, p=many / many.sum())
            waiting.put([pictures(train[i], four(int(many[i]))) for i in some])
    for seed in range(6):
        threading.Thread(target=feed, args=(seed,), daemon=True).start()
    seen = []
    for step in range(1, args.steps + 1):
        patches, task, *labels = on_card(waiting.get())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_of(net(patches, task), *labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        for g in optimizer.param_groups:
            g["lr"] = args.lr * min(1, step / 200) * (1 - step / args.steps)
        optimizer.step()
        seen.append(loss.detach())
        if step % 500 == 0 or step == args.steps:
            now = float(torch.stack(seen).mean())
            print(f"{time.strftime('%T')} step {step} loss {now:.4f} {errors(net, apart) if apart else ''}",
                flush=True)
            seen = []
    torch.save(dict(settings=net.config, model={k: v.cpu() for k, v in net.state_dict().items()}), args.out)


if __name__ == "__main__":
    main()
