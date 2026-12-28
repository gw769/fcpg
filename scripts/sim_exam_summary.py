"""Summary of the closed-loop evaluation: per group, the items evaluated with both systems, the successes of each
system (the object is in the container and the gripper is open after the trial), the discordant pairs b (only the
full system succeeds) and c (only the Actor), z = (b - c) / sqrt(b + c), and the conclusion (the full system is
better if it succeeds more often and z >= 2, worse if z <= -2, otherwise no difference).

  python scripts/sim_exam_summary.py OUT/results.jsonl [OUT2/results.jsonl ...] [--json OUT.json]
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import names  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    trials = {}
    for path in args.results:
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            trials[(r["category"], r["index"], r["mode"])] = r
    by = defaultdict(dict)
    for (c, i, m), r in trials.items():
        by[(c, i)][m] = r
    table = []
    for c in names.GROUPS.values():
        items = [v for (cc, _), v in sorted(by.items()) if cc == c and "control" in v and "shadow" in v]
        if not items:
            continue
        full = [bool(v["control"]["fish_in_box"]) for v in items]
        actor = [bool(v["shadow"]["fish_in_box"]) for v in items]
        b = sum(f and not a for f, a in zip(full, actor))
        cc_ = sum(a and not f for f, a in zip(full, actor))
        z = (b - cc_) / math.sqrt(b + cc_) if b + cc_ else 0.0
        verdict = ("full system better" if sum(full) > sum(actor) and z >= 2 else
                   "full system worse" if z <= -2 else "no difference")
        table.append(dict(category=c, items=len(items), full=sum(full), actor=sum(actor), b=b, c=cc_, z=z,
                          verdict=verdict))
    print(f"{'group':30s} {'items':>5s} {'full':>9s} {'actor':>9s} {'b':>3s} {'c':>3s} {'z':>6s}  verdict")
    for t in table:
        print(f"{names.standard(t['category']):30s} {t['items']:5d} "
              f"{t['full']:4d} {100 * t['full'] / t['items']:3.0f}% "
              f"{t['actor']:4d} {100 * t['actor'] / t['items']:3.0f}% {t['b']:3d} {t['c']:3d} {t['z']:6.2f}  "
              f"{t['verdict']}")
    if args.json:
        Path(args.json).write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
