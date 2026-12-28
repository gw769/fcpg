"""Training of the reader and the Actor.

usage: python train_actor.py --data FOLDER [FOLDER ...] --settings models/actor.pt --out FOLDER
  second phase, with a fixed share of additional demonstrations of a new kind:
       python train_actor.py --data FOLDER NEW --settings models/actor.pt --init FIRST/actor.pt --share NEW=0.15 \
           --after-mistakes NEW=0.7 --steps 12000 --lr 5e-5 --warmup 500 --out SECOND

--settings provides the vocabulary, the joint ranges and the typical increment of every joint, not the weights. The
released Actor: phase 1, 100,000 steps with a batch size of 256 from random initialization, about eleven hours on one
RTX PRO 6000 (55 GB); phase 2, 12,000 steps as in the second command, half an hour. The samples of a batch have 0 to 3
preceding action segments as history. The saved weights are an exponential moving average. There is no checkpoint
selection: the final step is used.
"""
import argparse
import json
import queue
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fcpg_libero.data import Card, Episodes, feed, near_and_far
from fcpg_libero.model import BLOCK, BLOCKS, Policy, Words

BF16 = dict(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False)


class Average:
    """exponential moving average of the weights"""

    def __init__(self, parameters, keep=0.999):
        self.parameters, self.keep, self.n = parameters, keep, 0
        self.mean = [p.detach().clone() for p in parameters]

    def update(self):
        self.n += 1
        torch._foreach_lerp_(self.mean, [p.detach() for p in self.parameters],
            1 - min(self.keep, (1 + self.n) / (10 + self.n)))

    def swap(self):
        """exchanges the weights and their moving average; a second call restores them"""
        for p, m in zip(self.parameters, self.mean):
            p.data, m.data = m.data, p.data


def loss_of(commands, learn, q, there, step):
    """Smooth L1 loss of the positions and, weighted by one fifth, of the increments between commands, in units of the
    typical increment."""
    change = lambda c: torch.diff(torch.cat((q[:, None], c), 1), dim=1) / step
    off = F.smooth_l1_loss(commands / step, learn / step, reduction="none") + 0.2 * F.smooth_l1_loss(
        change(commands), change(learn), reduction="none")
    return near_and_far(off, there)


@torch.no_grad()
def errors(policy, episodes, chosen, step, moments=1024):
    """Deviation from the commands of the expert on held-out episodes, in units of the typical increment."""
    rng, sums = np.random.default_rng(5), {}
    chosen = chosen[rng.permutation(len(chosen))[:120]]
    card = Card(episodes, int(sum(episodes.length[e] // BLOCK + 1 for e in chosen)))
    first = {}
    for e in chosen:
        first[e] = card.head
        card.add(*episodes.patches(e))
    torch.cuda.synchronize()
    good, near, begin = (episodes.on_card[k].cpu().numpy() for k in ("good", "near", "begin"))
    policy.eval()
    for h in range(BLOCKS + 1):
        rows = [(e, s) for e in chosen for s in range(max(h, begin[e]),
            min(good.shape[1], (episodes.length[e] - 1) // BLOCK + 1)) if good[e][s]]
        rows = [rows[i] for i in rng.permutation(len(rows))[:moments // (BLOCKS + 1)]]
        for i in range(0, len(rows), 128):
            r = rows[i:i + 128]
            past, learn, _, there = card.batch(h, [torch.as_tensor(np.array(x), device="cuda")
                for x in zip(*((e, s, first[e]) for e, s in r))])
            with torch.autocast(**BF16):
                off = (policy(past) - learn).abs() / step
            jaw = torch.as_tensor(np.array([near[e][s] for e, s in r]), device="cuda")
            for name, some, n in (("next 5", slice(None), 5), ("all 40", slice(None), 40),
                    ("next 5 before the jaw moves", jaw, 5)):
                w, x = there[some][:, :n, None].float(), sums.setdefault(name, [0.0, 0.0])
                x[0] += float((off[some][:, :n] * w).sum())
                x[1] += float(w.sum() * off.shape[-1])
    policy.train()
    return {k: round(a / b, 3) for k, (a, b) in sums.items()}


class Cap:
    """Bound on the query and key matrices of every attention head. A saturated head receives almost no gradient, but
    always in the same direction, and AdamW normalizes by its magnitude: the matrices grow without bound, until an
    image with two nearly equal keys destabilizes the training. Therefore no query or key matrix may exceed `limit`
    times its initial norm."""

    def __init__(self, module, limit):
        self.of = [m for m in module.modules() if isinstance(m, torch.nn.MultiheadAttention)]
        self.most = [limit * self.size(m) for m in self.of]

    @staticmethod
    def size(m):
        """-> [2: query and key matrices, heads]"""
        w = torch.cat((m.in_proj_weight, m.in_proj_bias[:, None]), 1).detach()[:2 * m.embed_dim]
        return w.unflatten(0, (2, m.num_heads, -1)).flatten(2).norm(dim=-1)

    @torch.no_grad()
    def __call__(self):
        for m, most in zip(self.of, self.most):
            factor = (most / self.size(m)).clamp(max=1).repeat_interleave(m.embed_dim // m.num_heads, 1).flatten()
            m.in_proj_weight[:2 * m.embed_dim] *= factor[:, None]
            m.in_proj_bias[:2 * m.embed_dim] *= factor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--settings", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", help="json {instruction: [objects to be transported]}, see data.parts")
    ap.add_argument("--weights", help="json {instruction: sampling weight}")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.6e-4, help="learning rate; half of it for the reader")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--pictures", type=int, default=12_000, help="image pairs in GPU memory, 0.65 MB each")
    ap.add_argument("--renew", type=float, default=3.0, help="episodes exchanged in GPU memory in every step")
    ap.add_argument("--hide", type=float, default=0.2, help="fraction of masked patches")
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="resume from the last saved state in --out")
    ap.add_argument("--init", help="initialize with the weights of this file instead of randomly")
    ap.add_argument("--share", nargs="*", default=[], help="FOLDER=SHARE: fraction of the samples drawn from this "
                                                           "folder")
    ap.add_argument("--after-mistakes", nargs="*", default=[], help="FOLDER=SHARE: for the episodes of this folder "
                                                                    "that begin with an erroneous motion, fraction of "
                                                                    "the samples drawn from the segments immediately "
                                                                    "after it (otherwise 0.3)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    settings = torch.load(args.settings, map_location="cpu", weights_only=True)["settings"]
    read = lambda f: json.loads(Path(f).read_text()) if f else None
    episodes = Episodes(args.data, Words(settings["words"]), tasks=read(args.tasks), weights=read(args.weights))
    comes_from = lambda folder: np.array([f.parent == Path(folder) for f in episodes.folders])
    for folder, share in (x.split("=") for x in args.share):
        mine, rows, share = comes_from(folder) & ~episodes.apart, episodes.length * episodes.weight, float(share)
        episodes.weight[mine] *= share / (1 - share) * rows[~mine & ~episodes.apart].sum() / rows[mine].sum()
    for folder, share in (x.split("=") for x in args.after_mistakes):
        episodes.on_card["early"][torch.as_tensor(comes_from(folder))] = float(share)
    torch.manual_seed(args.seed)
    policy = Policy(**settings)
    if args.init:
        policy.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True)["model"])
    policy = policy.cuda().train()
    step_size, parameters, cap = policy.actor.step, list(policy.parameters()), Cap(policy.actor, 1.6)
    reader = {id(p) for p in policy.reader.parameters()}
    groups = [dict(params=[p for p in parameters if (id(p) in reader) == slow], times=0.5 if slow else 1.0)
        for slow in (True, False)]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01, fused=True)
    average, begin, last = Average(parameters), 0, args.out / "last.pt"
    if args.resume and last.exists():
        was = torch.load(last, map_location="cpu", weights_only=True)
        policy.load_state_dict(was["now"])
        optimizer.load_state_dict(was["optimizer"])
        begin, average.n, average.mean = was["step"], was["n"], [x.cuda() for x in was["mean"]]
    train, apart = np.flatnonzero(~episodes.apart), np.flatnonzero(episodes.apart)
    print(f"{len(train)} episodes to learn from, {len(apart)} kept apart; from step {begin}", flush=True)
    card = Card(episodes, args.pictures)
    waiting = feed(episodes, train, episodes.weight[train], args.seed + begin + 1)
    while card.head + 200 < args.pictures and len(card.here) < len(train):
        card.add(*waiting.get())
    generator = torch.Generator("cuda").manual_seed(args.seed + begin)
    blocks = np.random.default_rng(args.seed + begin + 7)
    usual, passed, due, seen, began = None, 0, 0.0, [], time.time()

    def save(step):
        average.swap()
        torch.save(dict(settings=settings, model={k: v.cpu().clone() for k, v in policy.state_dict().items()},
            step=step), args.out / "actor.pt")
        average.swap()
        torch.save(dict(step=step, now=policy.state_dict(), mean=average.mean, n=average.n,
            optimizer=optimizer.state_dict()), args.out / "last.tmp")
        (args.out / "last.tmp").rename(last)
    for step in range(begin + 1, args.steps + 1):
        h = int(blocks.integers(0, BLOCKS + 1))
        past, learn, _, there = card.batch(h, card.rows(h, args.batch, generator))
        dice = torch.rand(past.pictures.shape[:-1], generator=generator, device="cuda")
        past.pictures = past.pictures * (dice >= args.hide)[..., None]
        with torch.autocast(**BF16):
            commands = policy(past)
        loss = loss_of(commands, learn, past.q[:, -1], there, step_size)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        for g in optimizer.param_groups:
            g["lr"] = args.lr * g["times"] * min(step / args.warmup,
                max(0.0, (args.steps - step) / (args.steps - args.warmup)))
        now = float(loss)
        if usual is None or now < 2 * usual or passed >= 20:            # batches with a sudden large loss are skipped
            optimizer.step()
            cap()
            average.update()
            usual, passed = now if usual is None else 0.99 * usual + 0.01 * now, 0
        else:
            passed += 1
        optimizer.zero_grad(set_to_none=True)
        seen.append(now)
        due += args.renew
        while due >= 1:
            due -= 1
            try:
                card.add(*waiting.get_nowait())
            except queue.Empty:
                break
        if step % 100 == 0:
            rate = (step - begin) / (time.time() - began)
            left = (args.steps - step) / rate / 60
            now = f"{time.strftime('%T')} step {step}"
            print(f"{now} loss {np.mean(seen):.4f}, {rate:.2f} steps/s, {left:.0f} min left", flush=True)
            seen = []
        if step % args.save_every == 0 or step == args.steps:
            average.swap()
            if len(apart):
                off = errors(policy, episodes, apart, step_size)
                print(f"{time.strftime('%T')} step {step} error in episodes kept apart (usual steps): {off}",
                    flush=True)
            average.swap()
            save(step)


if __name__ == "__main__":
    main()
