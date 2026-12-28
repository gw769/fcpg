"""Runs the scripted expert on fish scenes (the pose of the demonstrations and random ones) and renders a sheet of
frames.

  MUJOCO_GL=egl python scripts/sim_check_teacher.py OUT_PREFIX [N_RANDOM]
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import tasks  # noqa: E402
from sim.record import run_episode  # noqa: E402
from sim.teacher import PHASES  # noqa: E402


def sheet(ep, path, every=30):
    env = ep["env"]
    frames = list(range(0, len(ep["qpos"]), every))
    tiles = []
    for f in frames:
        env.set_state(ep["qpos"][f])
        for cam in ("wrist", "column"):
            img = Image.fromarray(env.render(cam)).resize((256, 192))
            label = PHASES[ep["phases"][min(f, len(ep["phases"]) - 1)]]
            ImageDraw.Draw(img).text((4, 4), f"{f / 30:.1f}s {label} {cam}", fill=(255, 255, 0))
            tiles.append(img)
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (256 * cols, 192 * rows))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * 256, (i // cols) * 192))
    out.save(path)


def main():
    prefix = Path(sys.argv[1])
    n_random = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    prefix.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    placements = [("demo", tasks.DEMO_PLACEMENT), ("held_out", tasks.HELD_OUT_PLACEMENT)]
    placements += [(f"random{k}", tasks.random_fish_placement(rng)) for k in range(n_random)]
    ok = 0
    for k, (name, placement) in enumerate(placements):
        scene = tasks.fish_scene(placement)
        ep = run_episode(scene, 100 + k, target="fish", container="box", home_units=tasks.HOME, render=(k < 2))
        ok += ep["success"]
        print(name, {kk: round(v, 3) for kk, v in placement.items()}, "success", ep["success"], "failure",
              ep["failure"], "retries", ep["retries"], "seconds", round(len(ep["commands"]) / 30, 1),
              "wall", round(ep["wall_seconds"], 1))
        if k < 2:
            sheet(ep, f"{prefix}-{name}.png")
        ep["env"].close()
    print(f"{ok} / {len(placements)} in the box")


if __name__ == "__main__":
    main()
