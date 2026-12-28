"""Training of the world model (LeWM) from random initialization.

usage: python train_lewm.py --data FOLDER [FOLDER ...] --settings models/lewm.pt --out FOLDER

The LeWM learns to predict the actual joint positions after each of the next forty commands, from the same recorded
episodes as the Actor, including the erroneous motions they contain. The released model: 40,000 steps with a batch size
of 64, on 12,000 episodes and 1,989 with obstacles, 1.5 hours on one A100. SIGReg keeps the distribution of the
last-layer embeddings close to an isotropic normal distribution, which prevents representation collapse (LeJEPA, arXiv
2511.08544; LeWM, arXiv 2603.19312).
"""
import argparse
import queue
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fcpg_libero.data import Card, Episodes, feed, near_and_far
from fcpg_libero.model import ARM, BLOCK, BLOCKS, LeWM, Words

BF16 = dict(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False)


def sigreg(x, directions=8192, knots=17):
    """x [B, K, D] -> deviation of the B embeddings of every command from a standard normal distribution: along random
    projections, the empirical characteristic function, the mean of exp(itx), is compared with exp(-t^2 / 2)"""
    t = torch.linspace(0, 3, knots, device=x.device)
    normal, weight = torch.exp(-t**2 / 2), torch.full_like(t, 2 * 3 / (knots - 1))
    weight[[0, -1]] /= 2
    along = F.normalize(torch.randn(x.shape[-1], directions, device=x.device), dim=0)
    y = (x.float().transpose(0, 1) @ along)[..., None] * t                       # [K, B, directions, knots]
    return (((y.cos().mean(1) - normal) ** 2 + y.sin().mean(1) ** 2) @ (weight * normal)).mean() * len(x)


def loss_of(path, sure, after, there, step):
    off = (path[:, 1:] - after) / step
    wrong = F.smooth_l1_loss(off, torch.zeros_like(off), reduction="none")
    sure = (sure / step).clamp_min(1e-3)
    return near_and_far(wrong + 0.05 * (0.5 * (off.detach() / sure) ** 2 + sure.log()), there)


@torch.no_grad()
def errors(lewm, episodes, chosen, moments=1024):
    """On held-out episodes, for the LeWM and under the perfect-tracking assumption: the error of the arm over the next
    5 and all 40 commands (in units of the typical increment), and the error of the gripper while a grasped object
    keeps it open by more than 5 mm."""
    rng, sums, first = np.random.default_rng(5), {}, {}
    chosen = chosen[rng.permutation(len(chosen))[:120]]
    card = Card(episodes, int(sum(episodes.length[e] // BLOCK + 1 for e in chosen)))
    for e in chosen:
        first[e] = card.head
        card.add(*episodes.patches(e))
    torch.cuda.synchronize()
    lewm.eval()
    for h in range(BLOCKS + 1):
        rows = [(e, s, first[e]) for e in chosen for s in range(h, (episodes.length[e] - 1) // BLOCK + 1)]
        rows = [rows[i] for i in rng.permutation(len(rows))[:moments // (BLOCKS + 1)]]
        for i in range(0, len(rows), 64):
            past, commands, after, there = card.batch(h, [torch.as_tensor(np.array(x), device="cuda")
                for x in zip(*rows[i:i + 64])])
            with torch.autocast(**BF16):
                path = lewm(past, commands)[0][:, 1:]
            holding = there & (after[..., ARM] - commands[..., ARM] > 0.005)
            for name, guess in (("LeWM", path), ("command", commands)):
                off = (guess - after).abs()
                for n in (5, 40):
                    w, x = there[:, :n, None].float(), sums.setdefault(f"{name}, arm, next {n}", [0.0, 0.0])
                    x[0] += float((off[:, :n, :ARM] / lewm.step[:ARM] * w).sum())
                    x[1] += float(w.sum() * ARM)
                x = sums.setdefault(f"{name}, jaw that holds something (mm)", [0.0, 0.0])
                x[0] += float(off[..., ARM][holding].sum()) * 1000
                x[1] += float(holding.sum())
    lewm.train()
    return {k: round(a / max(b, 1), 3) for k, (a, b) in sums.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--settings", required=True,
        help="a model file that provides the joint ranges and typical increments, not the weights")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=40_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--cached-images", "--pictures", dest="pictures", type=int, default=5000,
        help="image pairs in GPU memory, 0.65 MB each")
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    settings = torch.load(args.settings, map_location="cpu", weights_only=True)["settings"]
    settings = {k: settings[k] for k in ("lower", "upper", "step")}
    episodes = Episodes(args.data, Words(()))
    # the motion after an error is equally useful for training
    episodes.on_card["begin"].zero_()
    episodes.on_card["good"].fill_(True)
    torch.manual_seed(args.seed)
    lewm = LeWM(**settings).cuda().train()
    parameters = list(lewm.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.01, fused=True)
    train, apart = np.flatnonzero(~episodes.apart), np.flatnonzero(episodes.apart)
    print(f"{len(train)} episodes to learn from, {len(apart)} kept apart", flush=True)
    card, waiting = Card(episodes, args.pictures), feed(episodes, train, np.ones(len(train)), args.seed + 1, 16, 3)
    while card.head + 200 < args.pictures and len(card.here) < len(train):
        card.add(*waiting.get())
    generator = torch.Generator("cuda").manual_seed(args.seed)
    blocks = np.random.default_rng(args.seed + 7)
    seen = []
    began = time.time()
    for step in range(1, args.steps + 1):
        h = int(blocks.integers(0, BLOCKS + 1))
        past, commands, after, there = card.batch(h, card.rows(h, args.batch, generator, events=1.0))
        with torch.autocast(**BF16):
            path, sure, hidden = lewm(past, commands)
        loss = loss_of(path, sure, after, there, lewm.step) + 0.02 * sigreg(hidden)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        for g in optimizer.param_groups:
            g["lr"] = args.lr * min(1, step / args.warmup) * max(0.02,
                1 - max(0, step - args.warmup) / max(1, args.steps - args.warmup))
        optimizer.step()
        seen.append(loss.detach())
        try:
            card.add(*waiting.get_nowait())
        except queue.Empty:
            pass
        if step % 100 == 0:
            rate = step / (time.time() - began)
            now, left = float(torch.stack(seen).mean()), (args.steps - step) / rate / 60
            print(f"{time.strftime('%T')} step {step} loss {now:.4f}, {rate:.2f} steps/s, {left:.0f} min left",
                flush=True)
            seen = []
        if step % args.save_every == 0 or step == args.steps:
            if len(apart):
                print(f"{time.strftime('%T')} step {step} {errors(lewm, episodes, apart)}", flush=True)
            torch.save(dict(settings=settings, model={k: v.cpu().clone() for k, v in lewm.state_dict().items()},
                step=step), args.out / "lewm.pt")


if __name__ == "__main__":
    main()
