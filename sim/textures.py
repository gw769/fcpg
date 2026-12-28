"""Procedural table and background textures, rendered as PNG files into sim/assets/textures/ (deterministic) when a
scene needs them for the first time.

Two disjoint sets, since LIBERO-plus also excludes its new textures from training: TRAIN textures occur in the
pre-training scenes; EXAM textures occur only in the background category of the evaluation. The fish demonstrations used
`wood_demo`, a light wood similar to the table of our robot; the real-to-sim trials and the evaluation use `wood_robot`,
the same wood as dark as in the images of the robot.

  python -m sim.textures          # renders them again
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

TEX_DIR = Path(__file__).resolve().parent / "assets/textures"
SIZE = 512


def _noise(rng, size, scale):
    """Smooth value noise in [0, 1]: a random grid of (size // scale + 2)^2 values, bilinear upsampling."""
    n = size // scale + 2
    g = rng.uniform(0, 1, (n, n))
    y = np.linspace(0, n - 2.001, size)
    x = np.linspace(0, n - 2.001, size)
    yi, xi = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = (y - yi)[:, None], (x - xi)[None, :]
    a = g[yi][:, xi]
    b = g[yi][:, xi + 1]
    c = g[yi + 1][:, xi]
    d = g[yi + 1][:, xi + 1]
    return a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy


def _fbm(rng, size, octaves=4, base=64):
    out, amp, total = np.zeros((size, size)), 1.0, 0.0
    for k in range(octaves):
        out += amp * _noise(rng, size, max(2, base >> k))
        total += amp
        amp *= 0.5
    return out / total


def wood(rng, color, dark=0.72, rings=14.0, warp=6.0):
    """Wood grain along the x axis of the image."""
    y = np.linspace(0, 1, SIZE)[:, None]
    n = _fbm(rng, SIZE, 4, 128)
    grain = 0.5 + 0.5 * np.sin(2 * np.pi * (rings * y + warp * n * 0.25 + 0.02 * np.arange(SIZE)[None, :] / SIZE))
    fine = _fbm(rng, SIZE, 3, 8)
    shade = 1 - (1 - dark) * (0.65 * grain ** 3 + 0.35 * fine)
    return np.clip(np.asarray(color)[None, None, :] * shade[..., None], 0, 1)


def marble(rng, color, vein=(0.35, 0.35, 0.38)):
    n = _fbm(rng, SIZE, 5, 128)
    x = np.linspace(0, 1, SIZE)[None, :]
    v = np.abs(np.sin(2 * np.pi * (3 * x + 4 * n)))
    t = (v ** 0.25)[..., None]
    return np.clip(t * np.asarray(color) + (1 - t) * np.asarray(vein), 0, 1)


def fabric(rng, color, period=6):
    i = np.arange(SIZE)
    weave = 0.5 + 0.25 * (np.sin(2 * np.pi * i / period)[:, None] + np.sin(2 * np.pi * i / period)[None, :])
    n = _fbm(rng, SIZE, 3, 32)
    shade = 0.82 + 0.12 * weave + 0.10 * (n - 0.5)
    return np.clip(np.asarray(color)[None, None, :] * shade[..., None], 0, 1)


def tiles(rng, color, grout=(0.85, 0.85, 0.83), cells=8):
    i = np.arange(SIZE)
    edge = ((i % (SIZE // cells)) < 4)
    mask = edge[:, None] | edge[None, :]
    n = _fbm(rng, SIZE, 3, 16)
    base = np.asarray(color)[None, None, :] * (0.9 + 0.2 * n[..., None])
    return np.clip(np.where(mask[..., None], np.asarray(grout), base), 0, 1)


def speckle(rng, color, density=0.08):
    base = np.asarray(color)[None, None, :] * (0.92 + 0.1 * _fbm(rng, SIZE, 3, 32)[..., None])
    dots = rng.uniform(0, 1, (SIZE, SIZE)) < density
    tone = rng.choice([0.6, 1.25])
    return np.clip(np.where(dots[..., None], base * tone, base), 0, 1)


def stripes(rng, color, color2, period=32):
    i = np.arange(SIZE)
    band = ((i // (period // 2)) % 2 == 0)[None, :]
    n = _fbm(rng, SIZE, 3, 32)[..., None]
    out = np.where(band[..., None], np.asarray(color), np.asarray(color2)) * (0.92 + 0.12 * n)
    return np.clip(out, 0, 1)


def _palette(rng, light=True):
    """Low-saturation table colours (objects are saturated): wood browns, greys, beiges, muted blues/greens."""
    hues = [(0.78, 0.62, 0.45), (0.66, 0.50, 0.34), (0.86, 0.78, 0.66), (0.55, 0.40, 0.28), (0.70, 0.70, 0.70),
            (0.45, 0.45, 0.47), (0.88, 0.88, 0.86), (0.52, 0.58, 0.62), (0.55, 0.60, 0.52), (0.30, 0.30, 0.32),
            (0.80, 0.74, 0.62), (0.62, 0.56, 0.60)]
    c = np.array(hues[int(rng.integers(len(hues)))]) + rng.uniform(-0.05, 0.05, 3)
    return np.clip(c, 0.05, 0.95)


KINDS = ("wood", "marble", "fabric", "tiles", "speckle", "stripes")


def make(kind, rng):
    c = _palette(rng)
    if kind == "wood":
        return wood(rng, c, dark=float(rng.uniform(0.6, 0.85)), rings=float(rng.uniform(8, 22)))
    if kind == "marble":
        return marble(rng, np.clip(c + 0.15, 0, 1), vein=np.clip(c - 0.3, 0, 1))
    if kind == "fabric":
        return fabric(rng, c, period=int(rng.integers(4, 10)))
    if kind == "tiles":
        return tiles(rng, c, cells=int(rng.integers(4, 12)))
    if kind == "speckle":
        return speckle(rng, c, density=float(rng.uniform(0.03, 0.15)))
    return stripes(rng, c, np.clip(c * rng.uniform(0.6, 0.85), 0, 1), period=int(rng.choice([16, 32, 64])))


def _whole(name, write):
    """Puts a completed file in place atomically: several processes may render the same ones in parallel."""
    part = TEX_DIR / f"{os.getpid()}.part"
    write(part)
    os.replace(part, TEX_DIR / name)


def ready():
    if not (TEX_DIR / "index.json").exists():           # written last
        build()


def build(n_train=48, n_exam=24, seed=20261107):
    from PIL import Image
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    def save(img, name):
        _whole(name, lambda part: Image.fromarray((img * 255).astype(np.uint8)).save(part, format="PNG"))
    rng = np.random.default_rng(seed)
    index = dict(train=[], exam=[])
    # the table of our robot: light wood, grain along its long side
    demo = wood(np.random.default_rng(7), (0.86, 0.80, 0.68), dark=0.88, rings=9.0, warp=4.0)
    save(demo, "wood_demo.png")
    index["demo"] = "wood_demo.png"
    # the same wood as the robot's wrist camera shows its table (185 171 148 there, 231 225 189 with wood_demo), with a
    # little more grain
    robot = wood(np.random.default_rng(7), (0.69, 0.61, 0.53), dark=0.82, rings=9.0, warp=4.0)
    save(robot, "wood_robot.png")
    index["robot"] = "wood_robot.png"
    for split, n in (("train", n_train), ("exam", n_exam)):
        for k in range(n):
            kind = KINDS[k % len(KINDS)]
            img = make(kind, rng)
            name = f"{split}_{k:02d}_{kind}.png"
            save(img, name)
            index[split].append(name)
    _whole("index.json", lambda part: part.write_text(json.dumps(index, indent=1)))
    return index


if __name__ == "__main__":
    idx = build()
    print({k: (len(v) if isinstance(v, list) else v) for k, v in idx.items()})
