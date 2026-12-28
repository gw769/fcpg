"""Training of the task consistency network (words.InView), which scores how well each of the forty tasks matches the
first two images; only needed for the paraphrased instructions of LIBERO-plus.

usage: python train_in_view.py --data FOLDER [FOLDER ...] --vocabulary models/words.json --out in_view.pt

The more the scenes of the episodes vary (surfaces, illumination, camera, distractors), the better the network isolates
what is characteristic of a task.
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
from fcpg_libero.words import InView, shares


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--vocabulary", "--words", dest="words", type=Path, required=True,
        help="words.json of the released models")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--per-task", type=int, default=240, help="episodes per task")
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    torch.manual_seed(0)
    rng, tasks = np.random.default_rng(0), {t: i for i, t in enumerate(json.loads(args.words.read_text())["tasks"])}
    folders = [p for f in args.data for p in sorted(f.glob("ep_*"))]
    rng.shuffle(folders)
    kept, have = ([], []), np.zeros((2, 40), int)

    def read(folder):
        meta = json.loads((folder / "meta.json").read_text())
        v, s = (np.array(np.load(folder / f"{vision.NAME}{end}.npy", mmap_mode="r")[0]) for end in ("", ".scale"))
        return tasks.get(meta["task"]), int(meta.get("job", 1) % 50 == 0), v, s
    with ThreadPoolExecutor(24) as pool:
        for a in range(0, len(folders), 1000):
            for task, apart, v, s in pool.map(read, folders[a:a + 1000]):
                if task is not None and have[apart, task] < args.per_task // (8 if apart else 1):
                    have[apart, task] += 1
                    kept[apart].append((v, s, task))
            if have[0].min() >= args.per_task and have[1].min() >= args.per_task // 8:
                break
    missing = np.flatnonzero(have[0] == 0)
    print(f"{len(kept[0])} first looks, {len(kept[1])} kept apart; tasks without any: {missing.tolist()}", flush=True)
    data = [[torch.as_tensor(np.stack(x)).cuda() for x in zip(*part)] if part else None for part in kept]
    look = lambda part, i: vision.unpack(data[part][0][i], data[part][1][i])
    net, of = InView().cuda(), [torch.nonzero(data[0][2] == t)[:, 0] for t in range(40) if have[0, t]]
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.05)
    for step in range(1, args.steps + 1):
        i = torch.stack([of[t][torch.randint(len(of[t]), ())] for t in torch.randint(len(of), (96,)).tolist()])
        for g in optimizer.param_groups:
            g["lr"] = args.lr * min(1, step / 200) * 0.5 * (1 + np.cos(np.pi * step / args.steps))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = net(look(0, i))
        loss = F.cross_entropy(y.float(), data[0][2][i])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        if (step % 500 == 0 or step == args.steps) and data[1]:
            net.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                p = torch.cat([shares(net(look(1, slice(a, a + 128)))) for a in range(0, len(data[1][2]), 128)])
            net.train()
            true = p[torch.arange(len(p)), data[1][2]]
            right = 100 * float((true >= p.max(1).values - 1e-6).float().mean())     # or a task with the same scene
            now = f"{time.strftime('%T')} step {step} loss {loss.item():.3f}"
            print(f"{now}, right for {right:.1f} % of those kept apart", flush=True)
    torch.save(dict(settings=net.config, model={k: v.cpu() for k, v in net.state_dict().items()}), args.out)


if __name__ == "__main__":
    main()
