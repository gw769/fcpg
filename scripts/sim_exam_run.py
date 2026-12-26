"""Run exam items (sim/exam.py) with both systems: control (the full system) and shadow (the Actor alone), the same
scene, start, instruction, picture noise and CEM seed. One line per (item, mode) in OUT/results.jsonl (outcome, the
fish in the box after the trial, blocks, time, the item's perturbation); the block rows in OUT/rows/. Lines already
there are skipped, so a stopped run starts again where it was. For the new_things groups the system first sees two
scripted demonstrations with the item's thing and container (sim/demonstrations.py; some minutes on a processor) and
keeps what it measured in OUT/references/.

  MUJOCO_GL=egl python scripts/sim_exam_run.py OUT --categories plain --indices 0 10 [--modes control shadow] [--shard 0/1]
  (--indices FIRST STOP: items FIRST..STOP-1 of each category; --shard k/n: every n-th item from the k-th)
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def code_version():
    """The commit of this repository, or 'unknown' outside a git checkout."""
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def done_keys(path):
    """(category, index, mode) of the lines there."""
    keys = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:                # a line cut off when the run was stopped
                continue
            keys.add((r["category"], r["index"], r["mode"]))
    return keys


def show(system, folder, index):
    """The reference file of a new_things item, made from its two demonstrations when it is not there yet."""
    from sim import demonstrations, exam
    path = folder / f"{index:03d}.npz"
    if not path.exists():
        scenes = ((exam.demonstration_scene(index, k), 1000 * index + k) for k in range(25))
        demonstrations.learn(system, scenes, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--categories", nargs="+", required=True)
    ap.add_argument("--indices", type=int, nargs=2, required=True)
    ap.add_argument("--modes", nargs="+", default=["control", "shadow"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda:0", help="cpu works too, at about two minutes a trial")
    ap.add_argument("--dark-from", type=float, default=None, metavar="MM",
                    help="the wrist camera goes dark when the jaws come this near the fish, and stays dark")
    ap.add_argument("--kept-still", action="store_true",
                    help="while the wrist camera is dark, keep the fish's last place in its picture instead of carrying "
                         "it along by the joints")
    ap.add_argument("--cover", choices=("wrist", "external", "both"), default=None,
                    help="cover the lens of these cameras after the first block; what they saw before stays remembered")
    ap.add_argument("--cover-from", type=float, default=None, metavar="MM",
                    help="cover them only when the jaws come this near the thing to pick up")
    ap.add_argument("--cover-seconds", type=float, default=None, metavar="S",
                    help="take the cover off again after this time (default: it stays)")
    ap.add_argument("--camera-moves-every", type=float, default=None, metavar="S",
                    help="after the first block and then every S seconds of the robot's time, the external camera suddenly "
                         "stands somewhere else")
    ap.add_argument("--no-world-model", action="store_true",
                    help="plan as if the arm followed every command, without the LeWM's forecast")
    ap.add_argument("--stored-camera", action="store_true",
                    help="take the external camera to stand where our robot's stands, instead of comparing inside its "
                         "pictures")
    ap.add_argument("--one-finder", action="store_true",
                    help="find the things in the external pictures with the wrist camera's object finder, instead of the "
                         "one trained further on pictures from all sides")
    ap.add_argument("--items", nargs="+", default=None, metavar="CATEGORY:INDEX",
                    help="only these items (of --categories and --indices), e.g. plain:5 noise:12")
    ap.add_argument("--shown-instead", type=int, default=0, metavar="N",
                    help="a control for the new_things groups: show the demonstrations of the N-th next item, another thing "
                         "and another container, instead of the item's own")
    ap.add_argument("--invisible", action="store_true",
                    help="a control: the thing to pick up is there, but no camera sees it")
    ap.add_argument("--references", default=None, metavar="FOLDER",
                    help="where the new_things groups keep and look for their reference files (default: OUT/references)")
    args = ap.parse_args()
    cover = (None if args.cover is None else
             dict(cameras=args.cover, start_mm=args.cover_from, seconds=args.cover_seconds))
    out = Path(args.out)
    (out / "rows").mkdir(parents=True, exist_ok=True)
    results = out / "results.jsonl"
    k, n = (int(v) for v in args.shard.split("/"))
    from sim import exam
    jobs = [(c, i) for c in args.categories for i in range(*args.indices)]
    if args.items:
        wanted = {(s.split(":")[0], int(s.split(":")[1])) for s in args.items}
        jobs = [j for j in jobs if j in wanted]
    jobs = jobs[k::n]
    done = done_keys(results)
    todo = [(c, i, m) for c, i in jobs for m in args.modes if (c, i, m) not in done]
    print(f"{len(todo)} trials to run ({len(jobs)} items, {len(done)} lines already there)", flush=True)
    if not todo:
        return
    from sim.driver import System
    t0 = time.time()
    system = System(out / f"service-{os.getpid()}", device=args.device, world_model=not args.no_world_model,
                    dark_from_mm=args.dark_from, kept_still=args.kept_still, cover=cover,
                    camera_moves_every=args.camera_moves_every, stored_camera=args.stored_camera,
                    one_finder=args.one_finder)
    print(f"system loaded in {time.time() - t0:.1f} s", flush=True)
    version = code_version()
    for c, i in jobs:
        modes = [m for m in args.modes if (c, i, m) not in done]
        if not modes:
            continue
        try:
            it = exam.item(c, i)
            references = system.R.model_files.FINDER_REFERENCES
            if c in exam.NEW_THINGS:
                references = show(system, Path(args.references or out / "references"), i + args.shown_instead)
            system.use_references(references)
            if args.invisible:
                it["scene"] = exam.invisible(it["scene"])
        except Exception as exc:                        # cannot be laid out or shown: recorded, the run goes on
            for m in modes:
                with results.open("a") as f:
                    f.write(json.dumps(dict(category=c, index=i, mode=m, fish_in_box=False, blocks=0, seconds=0.0,
                                            outcome=f"no_item:{type(exc).__name__}: {exc}", code=version)) + "\n")
            continue
        run = it["run"]
        try:
            system.set_task(run["task"])
        except Exception as exc:                        # the service refuses the words: no trial for either system
            for m in modes:
                line = dict(category=c, index=i, mode=m, outcome=f"refused:{type(exc).__name__}: {exc}",
                            fish_in_box=False, blocks=0, seconds=0.0, placement=it["placement"], box=it["box"],
                            perturbation=it["perturbation"], code=version)
                with results.open("a") as f:
                    f.write(json.dumps(line, default=str) + "\n")
            continue
        for m in modes:
            started = time.time()
            try:
                res = system.run_trial(m, it["scene"], run["seed"], log=lambda row: None, start=run["start"],
                                       noise=run["noise"])
            except Exception as exc:                    # recorded, as the service records an execution error
                res = dict(outcome=f"driver_error:{type(exc).__name__}: {exc}", fish_in_box=False, blocks=0, rows=[],
                           truth=None)
            seconds = time.time() - started
            (out / "rows" / f"{c}-{i:03d}-{m}.json").write_text(json.dumps(res.get("rows", []), default=str))
            line = dict(category=c, index=i, mode=m, outcome=res["outcome"], fish_in_box=bool(res["fish_in_box"]),
                        blocks=res["blocks"], seconds=round(seconds, 1), placement=it["placement"], box=it["box"],
                        perturbation=it["perturbation"], task=run["task"], start=run["start"], noise=run["noise"],
                        seed=run["seed"], checks=it["checks"], error=res.get("error"), final=res.get("truth"),
                        world_model=not args.no_world_model, dark_from_mm=args.dark_from,
                        kept_still=args.kept_still, cover=cover, shown_instead=args.shown_instead,
                        camera_moves_every=args.camera_moves_every, stored_camera=args.stored_camera,
                        one_finder=args.one_finder,
                        invisible=args.invisible, code=version)
            with results.open("a") as f:
                f.write(json.dumps(line, default=str) + "\n")
            print(f"{c} {i} {m}: {res['outcome']}, fish in box {res['fish_in_box']}, {res['blocks']} blocks, "
                  f"{seconds:.0f} s", flush=True)


if __name__ == "__main__":
    main()
