"""Runs evaluation items (sim/exam.py) with one or both systems: full (the full system) and actor_only (the Actor
alone), with the same scene, initial configuration, instruction, sensor noise and CEM seed. One line per item and
system in OUT/results.jsonl (outcome, whether the object is in the container after the trial, action segments, run
time, the perturbation of the item); the records of the segments in OUT/rows/. Existing lines are skipped, so an
interrupted run can be resumed. For the groups with unseen objects the system first receives two scripted
demonstrations with the object and the container of the item (sim/demonstrations.py; some minutes on a CPU) and stores
the measured reference file in OUT/references/.

  MUJOCO_GL=egl python scripts/sim_exam_run.py OUT --categories nominal --indices 0 10 [--modes full actor_only]
  (--indices FIRST STOP: items FIRST..STOP-1 of each group; --shard k/n: every n-th item from the k-th)

The groups are listed in sim/names.py. The result files, and the options of earlier versions, use the short names of
sim/exam.py and sim/driver.py (plain, random, new_things, ...; control, shadow).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import names  # noqa: E402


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
            except json.JSONDecodeError:                # an incomplete line from an interrupted run
                continue
            keys.add((r["category"], r["index"], r["mode"]))
    return keys


def show(system, folder, index):
    """The reference file of an item with an unseen object, made from its two demonstrations when it is missing."""
    from sim import demonstrations, exam
    path = folder / f"{index:03d}.npz"
    if not path.exists():
        scenes = ((exam.demonstration_scene(index, k), 1000 * index + k) for k in range(25))
        demonstrations.learn(system, scenes, path)
    return path


def options():
    """The parser of the command line; the second name of an option is its name in earlier versions."""
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--categories", nargs="+", required=True, type=names.group, metavar="GROUP",
                    help="groups of scenes (sim/names.py), e.g. nominal, randomized, unseen")
    ap.add_argument("--indices", type=int, nargs=2, required=True)
    ap.add_argument("--modes", nargs="+", default=["control", "shadow"], type=names.system, metavar="SYSTEM",
                    help="full: the full system; actor_only: the Actor alone (default: both)")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda:0", help="cpu is possible as well, at about two minutes per trial")
    ap.add_argument("--wrist-failure-onset", "--dark-from", dest="dark_from", type=float, default=None, metavar="MM",
                    help="late onset: the wrist camera fails when the gripper is within this distance (mm) of the "
                         "object, to the end of the trial, and its image memory is cleared")
    ap.add_argument("--no-propagation", "--kept-still", dest="kept_still", action="store_true",
                    help="ablation, with --wrist-failure-onset: the last object position in the wrist image is not "
                         "propagated by proprioception")
    ap.add_argument("--occlude", "--cover", dest="cover", choices=("wrist", "external", "both"), default=None,
                    help="occlude these cameras after the first action segment (early onset); images stored before "
                         "remain in memory")
    ap.add_argument("--occlusion-onset", "--cover-from", dest="cover_from", type=float, default=None, metavar="MM",
                    help="late onset: occlude them only when the gripper is within this distance (mm) of the target "
                         "object")
    ap.add_argument("--occlusion-duration", "--cover-seconds", dest="cover_seconds", type=float, default=None,
                    metavar="S",
                    help="duration of the occlusion (default: to the end of the trial)")
    ap.add_argument("--viewpoint-interval", "--camera-moves-every", dest="camera_moves_every", type=float,
                    default=None, metavar="S",
                    help="displace the external camera to a new viewpoint after the first action segment and then "
                         "every S seconds of robot time")
    ap.add_argument("--random-motion", type=float, default=None, metavar="S",
                    help="prolonged occlusion: interrupt the task after the first action segment by S seconds of "
                         "random joint motion; with --occlude, the cameras are occluded meanwhile and to the end of "
                         "the trial")
    ap.add_argument("--no-world-model", action="store_true",
                    help="ablation: assume perfect tracking of all commands instead of using the prediction of the "
                         "LeWM")
    ap.add_argument("--stepwise-grasp", action="store_true",
                    help="the grasp execution of release 2026.12: the object in the middle of the opening, and descent "
                         "and closing decided anew in every planning step, instead of one motion that is carried through")
    ap.add_argument("--fixed-camera-pose", "--stored-camera", dest="stored_camera", action="store_true",
                    help="assume the external camera at the calibrated pose of our robot's camera instead of using "
                         "the end-effector projection network")
    ap.add_argument("--shared-localization", "--one-finder", dest="one_finder", action="store_true",
                    help="localize the objects in the external image with the network of the wrist camera instead of "
                         "the one fine-tuned for the external camera")
    ap.add_argument("--items", nargs="+", default=None, metavar="GROUP:INDEX", type=names.item,
                    help="only these items (of --categories and --indices), e.g. nominal:5 image_noise:12")
    ap.add_argument("--mismatched-demonstrations", "--shown-instead", dest="shown_instead", type=int, default=0,
                    metavar="N", help="control for unseen objects: use the demonstrations of the N-th next item, with "
                                      "a different object and container")
    ap.add_argument("--hidden-target", "--invisible", dest="invisible", action="store_true",
                    help="control: the target object is present but not rendered in any camera image")
    ap.add_argument("--references", default=None, metavar="FOLDER",
                    help="folder of the reference files of the unseen objects (default: OUT/references)")
    return ap


def main():
    args = options().parse_args()
    cover = (None if args.cover is None else
             dict(cameras=args.cover, start_mm=args.cover_from, seconds=args.cover_seconds))
    out = Path(args.out)
    (out / "rows").mkdir(parents=True, exist_ok=True)
    results = out / "results.jsonl"
    k, n = (int(v) for v in args.shard.split("/"))
    from sim import exam
    jobs = [(c, i) for c in args.categories for i in range(*args.indices)]
    if args.items:
        wanted = set(args.items)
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
                    one_finder=args.one_finder, random_motion=args.random_motion,
                    committed_grasp=not args.stepwise_grasp)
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
        except Exception as exc:                        # no valid layout or demonstrations: recorded, the run continues
            for m in modes:
                with results.open("a") as f:
                    f.write(json.dumps(dict(category=c, index=i, mode=m, fish_in_box=False, blocks=0, seconds=0.0,
                                            outcome=f"no_item:{type(exc).__name__}: {exc}", code=version)) + "\n")
            continue
        run = it["run"]
        try:
            system.set_task(run["task"])
        except Exception as exc:                       # the service rejects the instruction: no trial for either system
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
            except Exception as exc:                    # recorded as the service records an execution error
                res = dict(outcome=f"driver_error:{type(exc).__name__}: {exc}", fish_in_box=False, blocks=0, rows=[],
                           truth=None)
            seconds = time.time() - started
            (out / "rows" / f"{c}-{i:03d}-{m}.json").write_text(json.dumps(res.get("rows", []), default=str))
            motion = res.get("motion")
            if motion is not None:
                (out / "motion").mkdir(exist_ok=True)
                (out / "motion" / f"{c}-{i:03d}-{m}.json").write_text(json.dumps(motion))
                motion = dict(motion, blocks=len(motion["blocks"]))
            line = dict(category=c, index=i, mode=m, outcome=res["outcome"], fish_in_box=bool(res["fish_in_box"]),
                        blocks=res["blocks"], seconds=round(seconds, 1), placement=it["placement"], box=it["box"],
                        perturbation=it["perturbation"], task=run["task"], start=run["start"], noise=run["noise"],
                        seed=run["seed"], checks=it["checks"], error=res.get("error"), final=res.get("truth"),
                        world_model=not args.no_world_model, committed_grasp=not args.stepwise_grasp,
                        dark_from_mm=args.dark_from,
                        kept_still=args.kept_still, cover=cover, shown_instead=args.shown_instead,
                        camera_moves_every=args.camera_moves_every, stored_camera=args.stored_camera,
                        one_finder=args.one_finder, invisible=args.invisible, random_motion=motion,
                        occluded_s=res.get("occluded_s"), code=version)
            with results.open("a") as f:
                f.write(json.dumps(line, default=str) + "\n")
            print(f"{c} {i} {m}: {res['outcome']}, fish in box {res['fish_in_box']}, {res['blocks']} blocks, "
                  f"{seconds:.0f} s", flush=True)


if __name__ == "__main__":
    main()
