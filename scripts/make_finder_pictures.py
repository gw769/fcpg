"""Training images of the object localization network for the external camera (scripts/train_v21_external_finder.py):
random viewpoints, with the masks of object and container.

Two of three scenes contain a procedurally generated object (two to four primitive bodies joined at random), a
procedurally generated container with three or five to eight walls, or both; the others contain the toy fish and the
paper box. None of the 13 object types and six container types of the evaluation (sim/objects.py) occurs, neither as a
target nor as a distractor. The network is conditioned on the images of two demonstration scenes: both objects in their
original colours on the table of the first demonstrations, from the camera pose of our robot. In the scene itself, each
of the two has another colour with probability 1/2, and everything else is randomized as in
scripts/make_camera_pictures.py. In one of three scenes the two do not fit on the table; such a scene is omitted.

python scripts/make_finder_pictures.py OUT --scenes 3000                          (about 60 images per minute and core)
python scripts/make_finder_pictures.py HELD_OUT --indices 0 100 \\
    --groups randomized_arbitrary_viewpoint unseen_arbitrary_viewpoint

OUT/part-KKK-JJ.npz: images [n, 168, 224, 3], outlines [n, 2, 64, 64] (fraction of each cell covered by the object and
by the container, 255 = all), cameras [n, 13], joints [n, 6], ids [n, 2]; shown, shown_patches [s, 4, 2, 14, 14]: the
four images of the demonstration scenes of every scene of the file, in the order of shown_ids.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

from fcpg.letterbox_geometry import letterbox_rgb_image
from fcpg.v21_object_finder import letterbox_coverage, targets
from scripts import make_camera_pictures as places
from sim import exam, names, objects, tasks
from sim.demonstrations import _as_camera
from sim.env import SimEnv
from sim.ik import IK
from sim.realcams import column_from_calibration
from sim.scene import TABLE_Z
from sim.textures import TEX_DIR, ready

SEED = 20261226
SCENES_PER_FILE = 10


def made_up_thing(rng):
    """A procedurally generated object: two to four boxes, ellipsoids, capsules, cylinders and prisms in a row, each
    slightly rotated and displaced."""
    colour = np.array(list(objects.COLORS.values())[int(rng.integers(len(objects.COLORS)))])
    geoms, meshes, along = [], [], 0.0
    several = rng.uniform() < 0.4
    for k in range(int(rng.integers(2, 5))):
        wide, half, high = rng.uniform(0.007, 0.020), rng.uniform(0.008, 0.026), rng.uniform(0.006, 0.024)
        if along + 2 * half > 0.115 and k > 1:
            break
        own = np.array(list(objects.COLORS.values())[int(rng.integers(len(objects.COLORS)))]) if several else colour
        rgba = [*np.clip(own + rng.uniform(-0.06, 0.06, 3), 0.02, 0.98).tolist(), 1.0]
        x, y, turn = rng.uniform(-0.006, 0.006), along + half, rng.uniform(-0.5, 0.5)
        kind = ("box", "ellipsoid", "cylinder", "capsule", "mesh")[int(rng.integers(5))]
        if kind in ("box", "ellipsoid"):
            g = dict(type=kind, pos=[x, y, high], size=[wide, half, high], euler=[0, 0, turn])
        elif kind == "cylinder":
            half = wide
            g = dict(type=kind, pos=[x, along + half, high], size=[wide, high], euler=[0, 0, 0])
        elif kind == "capsule":
            high = wide
            g = dict(type=kind, pos=[x, y, wide], size=[wide, max(half - wide, 0.003)], euler=[math.pi / 2, 0, 0])
        else:
            half, n = wide, int(rng.choice((3, 5, 7, 8)))
            prism = np.array(objects._prism_mesh(n, wide, wide * rng.uniform(0.4, 1.0), 2 * high, rng.uniform(0, 2)))
            meshes.append(dict(name=f"prism{k}", vertex=prism + (x, along + half, 0.0)))
            g = dict(type="mesh", mesh=f"prism{k}", pos=[0.0, 0.0, 0.0], euler=[0, 0, 0])
        geoms.append(dict(g, rgba=rgba))
        along += 2 * half * rng.uniform(0.7, 1.0)
    for g in geoms:
        if g["type"] != "mesh":
            g["pos"][1] -= along / 2
    for m in meshes:
        m["vertex"] = (m["vertex"] - (0.0, along / 2, 0.0)).tolist()
    top = max(g["pos"][2] + (g["size"][-1] if g["type"] in ("box", "ellipsoid", "cylinder") else g["size"][0])
              if g["type"] != "mesh" else max(v[2] for v in next(m for m in meshes if m["name"] == g["mesh"])["vertex"])
              for g in geoms)
    return dict(kind="made-up", color="random", words="object", geoms=geoms, meshes=meshes, height=float(top),
                half_extent=float(along / 2 + 0.02), grasp_width=0.03, grasp_axis=0.0, mass=0.06)


def made_up_container(rng, need):
    """A procedurally generated container: three or five to eight walls on a floor, vertical or inclined outwards."""
    n = int(rng.choice((3, 5, 6, 7, 8)))
    r = rng.uniform(max(0.05, need + 0.02), 0.085) * (0.7 if n == 3 else 1.0)           # to the centre of a wall
    wall, lean = float(np.exp(rng.uniform(math.log(0.006), math.log(0.11)))), rng.uniform(0.0, 0.35)
    names = list(objects.COLORS.values())
    outside, inside = (np.clip(np.array(names[int(rng.integers(len(names)))]) + rng.uniform(-0.06, 0.06, 3), 0.02, 0.98)
                       for _ in range(2))
    if rng.uniform() < 0.6:
        inside = outside
    phase = rng.uniform(0, 2 * math.pi)
    corner = r / math.cos(math.pi / n)
    floor = dict(name="floor", vertex=objects._prism_mesh(n, corner, corner, 0.003, phase + math.pi / n))
    geoms = [dict(type="mesh", mesh="floor", pos=[0, 0, 0], euler=[0, 0, 0], rgba=[*inside.tolist(), 1.0])]
    for k in range(n):
        a = phase + 2 * math.pi * k / n
        c, s, out = math.cos(a), math.sin(a), r + 0.5 * wall * math.tan(lean)
        half = [0.002, (out + 0.002) * math.tan(math.pi / n), 0.5 * wall / math.cos(lean)]
        turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array(
            [[math.cos(lean), 0, math.sin(lean)], [0, 1, 0], [-math.sin(lean), 0, math.cos(lean)]])
        euler = [math.atan2(-turn[1, 2], turn[2, 2]), math.asin(np.clip(turn[0, 2], -1, 1)),
                 math.atan2(-turn[0, 1], turn[0, 0])]                                    # MuJoCo's order: x, y, z
        geoms.append(dict(type="box", pos=[out * c, out * s, 0.5 * wall], size=half, euler=euler,
                          rgba=[*outside.tolist(), 1.0]))
    outer = corner + wall * math.tan(lean)
    return dict(kind="bowl", color="random", words="container", geoms=geoms, meshes=[floor], inner=[0.7 * r, 0.7 * r],
                height=wall, half_extent=float(outer + 0.004))         # "bowl": placed as a round object of this extent


def lying_about(rng, fish, box, thing, container, count):
    """Procedurally generated distractors on the table, clear of object and container and of each other."""
    taken, out = [], []
    for k in range(count):
        spec = made_up_thing(rng)
        for _ in range(300):
            x, y = float(rng.uniform(0.10, 0.42)), float(rng.uniform(-0.32, 0.32))
            r = spec["half_extent"] + 0.02
            if (not exam._in_box(box, [(x, y)], r, container).any()
                    and exam._clear_of(exam._footprint(fish, thing), (x, y), r + 0.02)
                    and all(math.hypot(x - a, y - b) > r + c for a, b, c in taken) and math.hypot(x, y) > 0.14):
                taken.append((x, y, spec["half_extent"]))
                out.append(dict(name=f"distractor{k}", role="distractor", spec=spec, pos=[x, y, TABLE_Z + 0.001],
                                yaw=float(rng.uniform(-math.pi, math.pi)), free=True, density=500))
                break
    return out


def scene_and_shown(number, base, surfaces):
    """-> the scene, two demonstration scenes with its object and container in their original colours, the random
    parameters."""
    rng = np.random.default_rng([SEED, number])
    thing = None if rng.uniform() < 0.33 else made_up_thing(rng)
    container = (None if rng.uniform() < (0.8 if thing is None else 0.2) else
                 made_up_container(rng, 0.045 if thing is None else min(thing["half_extent"], 0.05)))
    shown = []
    for _ in range(2):
        box, fish = exam._geometric_layout(rng, base, thing=thing, container=container)
        shown.append(tasks.fish_scene(fish, box=box, column=dict(base), thing=thing, container=container))
    seen_from = base if rng.uniform() < 0.5 else exam.mirrored_column(base)         # the container on the left or right
    box, fish = exam._geometric_layout(rng, seen_from, None, thing, container)
    kw = {}
    if rng.uniform() < 0.85:
        kw["table"] = surfaces[int(rng.integers(len(surfaces)))]
        kw["backdrop"] = dict(texture=surfaces[int(rng.integers(len(surfaces)))], rgb=[0.6] * 3,
                              floor_rgb=rng.uniform(0.1, 0.8, 3).tolist())
    if rng.uniform() < 0.5:
        kw["light"] = exam.lit(rng)[0]
    if rng.uniform() < 0.5:
        kw["extra_things"] = lying_about(rng, fish, box, thing, container, int(rng.integers(1, 5)))
    scene = tasks.fish_scene(fish, box=box, tube=False, column=dict(base), thing=thing, container=container, **kw)
    if "table" in kw:
        scene["table"]["texrepeat"] = rng.uniform(0.8, 3.2, 2).tolist()
    tube = exam.placed_tube(rng, fish, box, thing, container)
    if tube is not None and rng.uniform() < 0.7:
        scene["things"].append(tube)
    for item in scene["things"]:
        if rng.uniform() < 0.5:
            item["spec"] = exam.recoloured(rng, item["spec"])[0]
    return scene, shown, rng


def outlines(env):
    """Fraction of each cell of the output grid, and of each image patch, covered by the object and by the container."""
    body = env.segmentation("column")
    fine, coarse = zip(*(targets(letterbox_coverage((body == env.body[name]).astype(np.float32)), grid=14)
                         for name in ("fish", "box")))
    return np.round(255 * np.stack(fine)).astype(np.uint8), np.stack(coarse).astype(np.float32)


def shown_pictures(scenes, rng):
    """Two images of each demonstration scene: the arm at HOME and in another configuration."""
    pictures, patches = [], []
    for scene in scenes:
        env = SimEnv(scene)
        env.reset(tasks.HOME, settle_s=0.3)
        ik = IK(env.model, env.qadr, env.dadr, env.ranges, env.site)
        for k in range(2):
            if k:
                env.data.qpos[env.qadr] = env.to_radians(places.random_pose(rng, env, ik))
                mujoco.mj_forward(env.model, env.data)
            pictures.append(letterbox_rgb_image(_as_camera(env.render("column")), 224)[28:196])
            patches.append(outlines(env)[1])
        env.close()
    return np.stack(pictures), np.stack(patches)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--scenes", type=int, default=3000)
    ap.add_argument("--first-scene", type=int, default=0)
    ap.add_argument("--images", "--pictures", dest="pictures", type=int, default=12, help="images per scene")
    ap.add_argument("--groups", "--exam", dest="exam", nargs="+", default=None, metavar="GROUP", type=names.group,
                    help="images for evaluation instead: the scenes and viewpoints of these groups (sim/names.py)")
    ap.add_argument("--indices", type=int, nargs=2, default=(0, 100))
    ap.add_argument("--shard", default="0/1", help="K/N: this process generates the K-th of N parts")
    args = ap.parse_args()
    share, shares = (int(v) for v in args.shard.split("/"))
    ready()
    surfaces, base = json.loads((TEX_DIR / "index.json").read_text())["train"], column_from_calibration()
    jobs = ([(None, args.first_scene + i) for i in range(args.scenes)] if args.exam is None else
            [(group, i) for group in args.exam for i in range(*args.indices)])[share::shares]
    args.out.mkdir(parents=True, exist_ok=True)
    started, waiting, shown_all, left_out = time.time(), [], [], 0
    for n, (group, number) in enumerate(jobs):
        try:
            if group is None:
                scene, shown, rng = scene_and_shown(number, base, surfaces)
                shown_all.append((number, *shown_pictures(shown, rng)))
                name = number
            else:
                scene, rng = exam.item(group, number, check=False)["scene"], np.random.default_rng([SEED, 7, number])
                name = 100000 * exam.CATEGORIES.index(group) + number
            waiting += places.pictures_of(scene, rng, name, base, args.pictures, rng.uniform() < 0.5 and group is None,
                                          group is None, there=True, also=lambda env: outlines(env)[0])
        except RuntimeError as error:                                        # the two do not fit on the table
            left_out += 1
            print(f"scene {number} left out: {error}", flush=True)
        if waiting and (n % SCENES_PER_FILE == SCENES_PER_FILE - 1 or n == len(jobs) - 1):
            pictures, joints, cameras, ids, masks = zip(*waiting)
            path = args.out / f"part-{share:03d}-{n // SCENES_PER_FILE:02d}.npz"
            unfinished = path.with_name("unfinished-" + path.name)
            shown = {} if group is not None else dict(
                shown_ids=np.array([s[0] for s in shown_all]), shown=np.stack([s[1] for s in shown_all]),
                shown_patches=np.stack([s[2] for s in shown_all]))
            np.savez(unfinished, pictures=np.stack(pictures), joints=np.stack(joints), cameras=np.stack(cameras),
                     ids=np.array(ids), outlines=np.stack(masks), **shown)
            unfinished.rename(path)
            waiting, shown_all = [], []
            print(f"{path.name}: scene {n + 1} of {len(jobs)}, {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
