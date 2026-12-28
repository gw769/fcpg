"""Training of the goal offset network, which estimates the offset of the grasped object from its goal position
(fcpg_libero/place.py).

usage: python train_place.py --data FOLDER [FOLDER ...] --goal-positions places.json --out place.pt

Two types of images are used. ov_* folders (rendered by labels.py): the moment before a release, rendered again with
gripper and object displaced together, so that direction and magnitude of the offset are known. ep_* folders with ground
truth: the wrist images of the episode itself while the gripper is closed; they supervise only whether an object is
grasped and its distance from the goal, not the direction. places.json defines for each of the forty tasks the object,
its goal, and the extent of the goal region. The released network was trained on 51,320 images, 37,426 of them rendered
by labels.py, in ten minutes. The tasks in which the planner supports the placement, and the tolerances, are defined in
planner.json ("put") and are not changed here.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fcpg_libero import vision
from fcpg_libero.control import OPEN
from fcpg_libero.place import PlaceVotes


def packed(folder):
    return tuple(np.load(folder / f"{vision.NAME}{end}.npy", mmap_mode="r") for end in ("", ".scale"))


def aims(folders, goals):
    """{(task, goal): mean release position of the demonstrations relative to the centre of the goal region}. On a plate
    or a bowl, LIBERO requires the centre itself."""
    put = {}
    for f in folders:
        m = json.loads((f / "meta.json").read_text())
        for i, xy in m.get("put", {}).items():
            if goals[m["task"]][int(i)]["half"] is not None:
                put.setdefault((m["task"], int(i)), []).append(xy)
    out = {k: np.median(np.array(v), 0) for k, v in put.items() if len(v) >= 5}
    # not close to the edge, unless a second object has to be placed there
    for (task, i), a in out.items():
        g = goals[task][i]
        if sum((h["body"], h.get("region")) == (g["body"], g.get("region")) for h in goals[task]) == 1:
            half = 0.5 * np.array(g["half"][:2])
            out[task, i] = np.clip(a, -half, half)
    return out


def drawn(folder, goals, index, aim, most=1000):
    """ov_*: meta["over"] contains for every image: offset of the object from the centre of its goal to the right, up,
    above (m), index of the goal, gripper opening, rotation of the gripper, direction of the image's right axis on the
    table. Two images share one row of the stored features (the two cameras of an ordinary episode)."""
    m = json.loads((folder / "meta.json").read_text())
    o = np.array(m["over"], np.float32)
    a, c, s = np.array([aim.get((m["task"], int(g)), (0, 0)) for g in o[:, 3]]), np.cos(o[:, 6]), np.sin(o[:, 6])
    o[:, 0] -= c * a[:, 0] + s * a[:, 1]
    o[:, 1] -= -s * a[:, 0] + c * a[:, 1]
    some = np.sort(np.random.default_rng(m.get("job", 1)).permutation(len(o))[:most])
    v, s = (np.array(x).reshape(-1, *x.shape[2:])[some] for x in packed(folder))
    o, n = o[some], len(some)
    y = np.concatenate((np.ones((n, 1)), 10 * o[:, :3], 10 * np.hypot(o[:, :1], o[:, 1:2])), 1).astype(np.float32)
    return v, s, np.full(n, index[m["task"]]), y, np.ones(n, bool), np.full(n, m.get("job", 1) % 25 == 0)


def ordinary(folder, goals, index, aim):
    """ep_*: is an object grasped, and what is its distance from the goal (-1: unknown)?"""
    m = json.loads((folder / "meta.json").read_text())
    truth, rows = m.get("truth"), []
    if not truth or m["task"] not in goals:
        return None
    x = np.array(truth["places"], np.float32)
    with np.load(folder / "data.npz") as d:
        jaw = d["cmd"][:, -1]
    for k in range(1, len(x)):
        if 5 * k - 1 >= len(jaw) or jaw[5 * k - 1] > OPEN / 2:
            continue
        held, far = 0.0, -1.0
        for i, g in enumerate(goals[m["task"]]):
            at = x[:, truth["names"].index(g["thing"])]
            gone, left = np.linalg.norm(at[k] - at[0]), np.linalg.norm(at[k] - at[-1])
            if gone > 0.015 and left > 0.01:
                held = 1.0
                if g["body"] is not None and not g.get("moves"):
                    c, s, (a, b) = np.cos(g.get("yaw") or 0.0), np.sin(g.get("yaw") or 0.0), g["offset"]
                    middle = x[k, truth["names"].index(g["body"])][:2] + (c * a - s * b, s * a + c * b)
                    far = float(np.hypot(*(at[k][:2] - middle - aim.get((m["task"], i), (0, 0)))))
            elif gone > 0.003:
                held = max(held, 0.5)                              # ambiguous
        if held != 0.5:
            rows.append((k, held, 0, 0, 0, 10 * far))
    if not rows:
        return None
    k, y, n = [int(r[0]) for r in rows], np.array(rows, np.float32)[:, 1:], len(rows)
    v, s = (np.stack([x[i, 0] for i in k]) for x in packed(folder))
    return v, s, np.full(n, index[m["task"]]), y, np.zeros(n, bool), np.full(n, m.get("job", 1) % 25 == 0)


def collect(read, folders, most, rng):
    """images of randomly ordered episodes, until the requested number is reached"""
    folders, got, n = [folders[i] for i in rng.permutation(len(folders))], [], 0
    with ThreadPoolExecutor(12) as pool:
        for a in range(0, len(folders), 240):
            for r in pool.map(read, folders[a:a + 240]):
                if r is not None and n < most:
                    got.append(r)
                    n += len(r[2])
            if n >= most:
                break
    return got


def loss_of(p, y, exact):
    """y: grasped, right, up, above (dm), distance (dm, -1: unknown). exact: the direction is known. The error is
    weighted by the uncertainty that the network predicts."""
    held, spread = F.binary_cross_entropy_with_logits(p[:, 0], y[:, 0]), p[:, 4].clamp(-4.5, 1.5)
    distance = lambda v: (v + 1e-6).norm(dim=1)
    off = torch.where(exact, distance(p[:, 1:3] - y[:, 1:3]), (distance(p[:, 1:3]) - y[:, 4]).abs())
    use = exact | ((y[:, 4] >= 0) & (y[:, 0] > 0.5))
    off = ((off * torch.exp(-spread) + spread * (1 + exact.float())) * use).sum() / use.sum().clamp(min=1)
    return held + off + 0.5 * ((p[:, 3] - y[:, 3]).abs() * exact).sum() / exact.sum().clamp(min=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--goal-positions", "--places", dest="places", type=Path, required=True,
        help="places.json: object and goal of the forty tasks")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--images", "--pictures", dest="pictures", type=int, default=37_500,
        help="number of rendered images; one third as many are added from ordinary episodes")
    ap.add_argument("--lr", type=float, default=4e-4)
    args = ap.parse_args()
    torch.manual_seed(0)
    rng, table = np.random.default_rng(0), json.loads(args.places.read_text())
    # objects enter the microwave from the side: the goal is not visible from above
    goals = {r["language"]: [g for g in r["places"] if "microwave" not in str(g.get("body"))] for r in table}
    index = {r["language"]: r["index"] for r in table}
    every = sorted(p.parent for f in args.data for p in f.glob(f"*/{vision.NAME}.npy"))
    ov, ep = ([p for p in every if p.name.startswith(kind)] for kind in ("ov_", "ep_"))
    aim = aims(ov, goals)
    rows = collect(lambda f: drawn(f, goals, index, aim), ov, args.pictures, rng)
    rows += collect(lambda f: ordinary(f, goals, index, aim), ep, args.pictures // 3, rng)
    v, s, task, y, exact, apart = (torch.from_numpy(np.concatenate(x)) for x in zip(*rows))
    train, dev = torch.nonzero(~apart)[:, 0], torch.nonzero(apart)[:, 0]
    print(f"{len(train)} pictures, {int(exact[train].sum())} of them drawn; {len(dev)} kept apart", flush=True)
    net, seen = PlaceVotes().cuda(), []
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.02)
    batch = lambda i: (vision.unpack(v[i].cuda(), s[i].cuda()), task[i].cuda())

    @torch.no_grad()
    def errors():
        """[image]: planar error (right and up combined, cm), and whether the network is confident"""
        net.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.cat([net(*batch(i)).float().cpu() for i in dev.split(256)])
        net.train()
        return 10 * (p[:, 1:3] - y[dev][:, 1:3]).norm(dim=1), p[:, 4].exp() < 0.12
    near = exact[dev] & (y[dev][:, 4] < 0.5)
    for step in range(1, args.steps + 1):
        i = train[torch.randint(len(train), (256,))]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net(*batch(i), drop=float(rng.uniform(0, 0.5)))
        loss = loss_of(p.float(), y[i].cuda(), exact[i].cuda())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        for g in optimizer.param_groups:
            g["lr"] = args.lr * min(1, step / 200) * (1 - step / args.steps)
        optimizer.step()
        seen.append(loss.detach())
        if step % 1000 == 0 or step == args.steps:
            off = errors()[0][near] if near.any() else torch.full((1,), float("nan"))
            now, half, most = float(torch.stack(seen).mean()), float(off.median()), float(off.quantile(0.9))
            print(f"{time.strftime('%T')} step {step} loss {now:.3f}, near the place: error {half:.2f} cm, "
                f"90 % below {most:.2f} cm", flush=True)
            seen = []
    torch.save(dict(settings=net.config, model={k: x.cpu() for k, x in net.state_dict().items()}), args.out)
    off, sure = errors()
    for t in goals:
        here = near & sure & (task[dev] == index[t])
        if here.sum() >= 12:
            print(f"{off[here].quantile(0.8):5.2f} cm for 80 % of {int(here.sum()):4d} pictures: {t}")


if __name__ == "__main__":
    main()
