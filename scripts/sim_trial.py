"""Single trials of the robot system in the simulation (sim.driver).

  MUJOCO_GL=egl python scripts/sim_trial.py OUT --placement 0.29 0.07 67 --seed 1 [--wrist-failure-onset 60]
Writes OUT/trials.jsonl (one line per trial: outcome, whether the fish is in the box, action segments and their records)
and OUT/<mode>-<seed>.png (the wrist and external images received by the system at every segment).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import names  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--modes", nargs="+", default=["control"], type=names.system, metavar="SYSTEM",
                    help="full: the full system (default); actor_only: the Actor alone")
    ap.add_argument("--placement", type=float, nargs=3, default=[0.29, 0.07, 67.0], help="fish x y yaw(deg)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda:0", help="cpu is possible as well, at about two minutes per trial")
    ap.add_argument("--wrist-failure-onset", "--dark-from", dest="dark_from", type=float, default=None, metavar="MM",
                    help="late onset: the wrist camera fails when the gripper is within this distance (mm) of the "
                         "object, to the end of the trial, and its image memory is cleared")
    ap.add_argument("--no-propagation", "--kept-still", dest="kept_still", action="store_true",
                    help="ablation, with --wrist-failure-onset: the last object position in the wrist image is not "
                         "propagated by proprioception")
    ap.add_argument("--no-world-model", action="store_true",
                    help="ablation: assume perfect tracking of all commands instead of using the prediction of the "
                         "LeWM")
    ap.add_argument("--save-inputs", action="store_true", help="store the model state of the adapter for every "
                                                               "segment")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from sim.driver import System
    t0 = time.time()
    system = System(out, device=args.device, world_model=not args.no_world_model, dark_from_mm=args.dark_from,
                    kept_still=args.kept_still)
    print(f"system loaded in {time.time() - t0:.1f} s", flush=True)
    from sim import tasks
    placement = dict(x=args.placement[0], y=args.placement[1], yaw=math.radians(args.placement[2]))
    for mode in args.modes:
        scene = tasks.fish_scene(placement, column=system._column())
        frames = []

        def log(row):
            cem = row.get("cem") or {}
            brief = {k: cem.get(k) for k in ("object", "aimed_by", "reason", "closing", "close_deferred", "deferrals",
                                              "grasp_seen", "token_px", "close_check_cost_px",
                                              "column_fish_from_jaws_mm") if k in cem}
            if isinstance(cem.get("roll"), dict):
                brief["across_deg_now"] = cem["roll"].get("across_deg_now")
            if isinstance(cem.get("descend"), dict):
                brief["close_height_mm"] = cem["descend"].get("selected_close_height_mm")
            print(json.dumps({k: v for k, v in row.items() if k not in ("truth", "cem", "commands")} | brief | (
                {"q": np.round(row["truth"]["q"], 1).tolist(), "fish": np.round(row["truth"]["fish"], 3).tolist(),
                 "in_box": row["truth"]["fish_in_box"], "pads": row["truth"]["pads"]}
                if "truth" in row else {}), default=str), flush=True)
            rgb = getattr(system.owner, "last_rgb", None)
            if rgb is not None:
                frames.append(np.concatenate([rgb[0], rgb[1]], axis=1))

        result = system.run_trial(mode, scene, args.seed, log=log, save_inputs=args.save_inputs)
        with open(out / "trials.jsonl", "a") as f:
            f.write(json.dumps(dict(result, placement=placement), default=str) + "\n")
        print(f"== {mode}: {result['outcome']}, fish in box {result['fish_in_box']}, {result['blocks']} blocks", flush=True)
        if frames:
            cols = 4
            rows = (len(frames) + cols - 1) // cols
            sheet = Image.new("RGB", (448 * cols, 224 * rows))
            for i, fr in enumerate(frames):
                im = Image.fromarray(fr)
                ImageDraw.Draw(im).text((4, 4), f"block {i + 1}", fill=(255, 255, 0))
                sheet.paste(im, ((i % cols) * 448, (i // cols) * 224))
            sheet.save(out / f"{mode}-{args.seed}.png")


if __name__ == "__main__":
    main()
