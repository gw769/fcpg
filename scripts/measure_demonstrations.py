#!/usr/bin/env python3
"""Reference file of the object and the container from two demonstrations recorded on the robot. No network is trained.

    python scripts/measure_demonstrations.py references.npz --wrist CACHE --external CACHE --episodes 0 1 \\
        --masks object-wrist.npz object-external.npz container-wrist.npz container-external.npz \\
        --alignment-response wrist-response.json

CACHE: the demonstrations of one camera in the format so101-lewm-cache-v1 (frames.npy with letterboxed images of 224 x 224,
states.npy, actions.npy, episodes.npy). Masks: rows (frame in the cache), found, masks (packed bits, 224 x 224), e.g. of an
open-vocabulary segmentation model with the words of the task. The robot service reads the result with --finder-references.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":                      # before the encoder is imported; an importing process keeps its own setting
    os.environ.setdefault("V21_ENCODER", "dinov3_vitl16")
    os.environ.setdefault("V21_DINOV2", "off")

import numpy as np

VIEWS = (("wrist", "fish"), ("column", "fish"), ("wrist", "box"), ("column", "box"))
ABSENT_S = 1.0                      # not found for at least this long: absent; otherwise it may be partly occluded


def absent(found, frames):
    """Frames within an interval of at least `frames` in which nothing was found."""
    out, start = np.zeros(len(found), bool), None
    for i, seen in enumerate([*found, True]):
        if not seen and start is None:
            start = i
        elif seen and start is not None:
            out[start:i] = i - start >= frames
            start = None
    return out


def load(args, episode, fingertips):
    """One demonstration as fcpg/demonstrated_references.py describes it. fingertips: readings [n, 6] -> positions (mm)."""
    from fcpg import demonstrated_references as measured
    from fcpg.v21_encoder import GRID
    from fcpg.v21_object_finder import coverage_centre, targets
    rows = np.flatnonzero(np.load(args.wrist / "episodes.npy") == episode)
    states, commands = (np.float64(np.load(args.wrist / f"{k}.npy")[rows]) for k in ("states", "actions"))
    pictures, cells, patches, unknown = {}, {}, {}, {}
    for (view, name), path in zip(VIEWS, args.masks):
        with np.load(path, allow_pickle=False) as z:
            at = {int(r): k for k, r in enumerate(z["rows"])}
            masks, seen = z["masks"], z["found"]
        labelled = np.array([int(r) in at for r in rows])
        found = np.array([int(r) in at and bool(seen[at[int(r)]]) for r in rows])
        empty = np.zeros((224, 224), np.float32)
        fine, coarse = zip(*(targets(np.unpackbits(masks[at[int(r)]], axis=-1)[:, :224].astype(np.float32) if f else empty,
                                     grid=GRID) for r, f in zip(rows, found)))
        cells[view, name] = np.round(np.float64(fine) * 255) / 255
        patches[view, name] = np.stack(coarse)
        unknown[view, name] = ~(found | (absent(found, ABSENT_S * args.fps) & labelled))
    centres = [coverage_centre(c) for c in cells["wrist", "fish"]]
    begin, first, last, let_go = measured.grasp_interval(
        states[:, 5], fingertips(states), [(np.nan, np.nan) if c is None else c for c in centres], args.fps)
    lift = min(first + args.fps, last)
    frames = measured.spread([list(range(*p)) for p in ((0, begin), (begin, lift), (lift, last + 1), (last + 1, len(rows)))])
    held = (np.arange(len(rows)) >= first) & (np.arange(len(rows)) <= last)
    for view, folder in (("wrist", args.wrist), ("column", args.external)):
        images = np.load(folder / "frames.npy", mmap_mode="r")
        pictures[view] = np.stack([images[rows[i]] for i in frames])
    choose = lambda views: {k: v[frames] for k, v in views.items()}  # noqa: E731
    return dict(states=states[frames], commands=commands[frames], held=held[frames],
                before=np.arange(len(rows))[frames] < first, pictures=pictures, cells=choose(cells),
                patches=choose(patches), unknown=choose(unknown), let_go=let_go,
                interval=(int(begin), int(first), int(last)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--wrist", type=Path, required=True)
    ap.add_argument("--external", type=Path, required=True)
    ap.add_argument("--episodes", type=int, nargs=2, default=(0, 1))
    ap.add_argument("--masks", type=Path, nargs=4, required=True, metavar="NPZ")
    ap.add_argument("--alignment-response", type=Path, required=True)
    ap.add_argument("--container-mm", type=float, nargs=3, metavar=("LENGTH", "WIDTH", "WALL_HEIGHT"),
                    help="size of the container; by default it is estimated from the external images, which have to show "
                         "the container completely")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    import json

    import torch
    from fcpg import demonstrated_references as measured
    from fcpg import model_files as files
    from fcpg import released_system as released
    from fcpg import v21_alignment_cem as cem
    from fcpg import v21_object_finder as finders
    from fcpg.v21_encoder import ENCODER
    from fcpg.v21_hand_forecast import in_picture, load_hand_forecast
    from fcpg.v21_live_encoder import ModelTokens
    from fcpg.wrist_camera import MountedWristCamera
    from scripts.canary_so101_v21_research import clearance_gate
    arm = cem.load_column_camera(files.ARM_AND_TABLE)
    demos = [load(args, e, lambda q: 1000.0 * arm.jaw(q)) for e in args.episodes]
    response = cem.load_response(args.alignment_response)
    kinematics = released.measure_as_encoders(response.kinematics, *released.joint_ranges(arm))
    encode = ModelTokens(torch.device(args.device)).encode
    external = load_hand_forecast(files.HAND_FORECAST, args.device)
    shown = [[in_picture(arm, external, SimpleNamespace(last_model_tokens=(None, t), last_token_joints=(None, q)))
              for t, q in zip(encode(d["pictures"]["column"]), d["states"])] for d in demos]
    finder = finders.load(files.FINDER, torch.device(args.device))[0].eval()
    looks = measured.appearance(demos, encode, finder)
    geometry = measured.measure(demos, arm, shown, released.table_gate(clearance_gate(kinematics)),
                                MountedWristCamera(response), recorded=True, container_mm=args.container_mm)
    measured.write(args.out, demos, looks, geometry, encoder=ENCODER, finder_path=files.FINDER, provenance=dict(
        source="scripts/measure_demonstrations.py", episodes=[int(e) for e in args.episodes],
        intervals=[d["interval"] for d in demos], let_go=[d["let_go"] for d in demos]))
    for e, d in zip(args.episodes, demos):
        print(f"demonstration {e}: closing motion, grasp and release at frames {d['interval']}, "
              f"{'released by opening' if d['let_go'] else 'slipped out of the gripper'}")
    print(json.dumps(dict(geometry=geometry, detection=looks[2]), indent=1))


if __name__ == "__main__":
    main()
