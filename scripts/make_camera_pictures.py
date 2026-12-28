"""Training images of the end-effector projection network (fcpg/v21_hand_forecast.py): the external camera at random
viewpoints.

Every scene has a random table, room, illumination, object and container, with the container to the left or to the right
of the arm. Every image has its own viewpoint: in six of ten images an arbitrary one to the left of, to the right of or
in front of the arm, in the others one near the camera pose of our robot or its mirror image, but never exactly this
pose: a network could memorize this one pose and would then contain a calibration of our camera. The arm configuration
is new in every image, in one of five at or near the initial configuration of a trial, since the planner measures the
container in the first image of a trial. With --randomize-room, the table dimensions, the walls, the floor, the mount
and the colours of the arm also differ in every image, so that only the arm itself reveals the camera pose. The table
and wall textures are the training set of sim/textures.py; the evaluation (sim/exam.py) uses the other set.

python scripts/make_camera_pictures.py OUT --scenes 1000                          (about 150 images per minute and core)
python scripts/make_camera_pictures.py OUT_ROOMS --scenes 4000 --first-scene 10000 --randomize-room
python scripts/make_camera_pictures.py HELD_OUT --groups randomized_viewpoint unseen_viewpoint --indices 0 100

OUT/part-KKK-JJ.npz: images [n, 168, 224, 3] (the letterboxed image without its black bands), joints [n, 6] as read by
the robot, cameras [n, 13] (axes right, down, forward; position; focal length at 640 x 480), ids [n, 2].
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
from PIL import Image, ImageFilter

from fcpg.letterbox_geometry import letterbox_rgb_image
from sim import exam, names, tasks
from sim.env import SimEnv
from sim.ik import IK, solve_down
from sim.realcams import column_from_calibration
from sim.scene import TABLE_Z, look_at_xyaxes
from sim.teacher import TILTS
from sim.textures import TEX_DIR, ready

SEED = 20261225
SCENES_PER_FILE = 10
ARM_BODIES = ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")
ROOM_FIELDS = ("geom_pos", "geom_size", "geom_rgba", "geom_matid", "geom_rbound", "mat_rgba")


def looking(at, azimuth, elevation, distance, roll, fovy):
    """An external camera directed at a point on the table."""
    away = np.array([math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)])
    position = at + distance * away
    axes = np.array([float(t) for t in look_at_xyaxes(position, at, (0, 0, 1)).split()])
    right, up = axes[:3], axes[3:]
    right, up = math.cos(roll) * right + math.sin(roll) * up, -math.sin(roll) * right + math.cos(roll) * up
    return dict(pos=position.tolist(), xyaxes=[*right.tolist(), *up.tolist()], fovy=float(fovy))


def random_camera(rng, base, anywhere):
    """An arbitrary viewpoint left of, right of or in front of the arm; otherwise one near the camera pose of our robot
    or, equally often, its mirror image."""
    position, axis = np.asarray(base["pos"]), -np.cross(base["xyaxes"][:3], base["xyaxes"][3:])
    aim = position + axis * (TABLE_Z - position[2]) / axis[2]
    back = position - aim
    distance = np.linalg.norm(back)
    while True:
        if anywhere:
            azimuth, elevation = math.radians(rng.uniform(-80, 80)), math.radians(rng.uniform(14, 60))
            at = np.array([rng.uniform(-0.02, 0.22), rng.uniform(-0.13, 0.13), TABLE_Z])
        else:
            azimuth = math.atan2(back[1], back[0]) + math.radians(rng.uniform(-30, 30))
            elevation = math.asin(back[2] / distance) + math.radians(rng.uniform(-12, 12))
            at = aim + [rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 0.0]
        column = looking(at, azimuth, elevation, rng.uniform(0.78, 1.28) * distance, math.radians(rng.uniform(-9, 9)),
                         base["fovy"] + rng.uniform(-9, 9))
        if not anywhere and rng.uniform() < 0.5:
            column = exam.mirrored_column(column)
        if exam._in_picture(column, [(0.0, 0.0, 0.0), (0.2, 0.0, TABLE_Z)]):
            return column


def camera_of_picture(rng, base, k, there):
    """there: every eighth image exactly from the camera pose of our robot, every sixteenth from its mirror image."""
    if there and k % 8 == 0:
        return dict(base)
    if there and k % 16 == 4:
        return exam.mirrored_column(base)
    return random_camera(rng, base, rng.uniform() < 0.6)


def random_scene(number, base, surfaces):
    """-> (the scene, its random parameters)"""
    rng = np.random.default_rng([SEED, number])
    thing, container = exam.new_things(500000 + number) if rng.uniform() < 0.6 else (None, None)
    seen_from = base if rng.uniform() < 0.5 else exam.mirrored_column(base)         # the container on the left or right
    box, fish = exam._geometric_layout(rng, seen_from, None, thing, container)
    kw = {}
    if rng.uniform() < 0.85:
        kw["table"] = surfaces[int(rng.integers(len(surfaces)))]
        kw["backdrop"] = dict(texture=surfaces[int(rng.integers(len(surfaces)))], rgb=[0.6] * 3,
                              floor_rgb=rng.uniform(0.1, 0.8, 3).tolist())
    if rng.uniform() < 0.5:
        kw["light"] = exam.lit(rng)[0]
    if rng.uniform() < 0.4:
        kw["extra_things"] = exam.distractors(rng, fish, box, int(rng.integers(1, 5)))
    scene = tasks.fish_scene(fish, box=box, tube=False, column=dict(base), thing=thing, container=container, **kw)
    tube = exam.placed_tube(rng, fish, box, thing, container)
    if tube is not None:
        scene["things"].append(tube)
    if "table" in kw:
        scene["table"]["texrepeat"] = rng.uniform(0.8, 3.2, 2).tolist()
    for item in scene["things"]:
        if rng.uniform() < 0.7:
            item["spec"] = exam.recoloured(rng, item["spec"])[0]
    return scene, rng


def start_pose(rng):
    """Joint positions (units) near the initial configuration of a trial, within the range of the robot_init category of
    sim/exam.py."""
    q = tasks.HOME + np.r_[rng.uniform(-1, 1, 5) * (20, 12, 12, 15, 25), 0.0]
    return np.clip(q, (-100,) * 5 + (0,), 100)


def random_pose(rng, env, ik):
    """Joint positions (units): in three of four images with the gripper above the table, as in a trial, otherwise
    arbitrary."""
    if rng.uniform() < 0.75:
        for _ in range(20):
            x, y = rng.uniform(0.06, 0.40), rng.uniform(-0.33, 0.33)
            if 0.13 < math.hypot(x, y) < 0.40:
                break
        place = np.array([x, y, TABLE_Z + 0.012 + 0.22 * rng.uniform() ** 1.5])
        angles = solve_down(ik, place, rng.uniform(-math.pi, math.pi), env.to_radians(tasks.HOME)[:5],
                            tilts=(float(rng.choice(TILTS)),))[0]            # the closest solution suffices
        q = env.to_units(np.r_[angles, 0.0]) + np.r_[rng.normal(0, 5, 5), 0.0]
    else:
        q = np.r_[rng.uniform(-75, 75), rng.uniform(-95, 60), rng.uniform(-80, 95), rng.uniform(-20, 98),
                  rng.uniform(-98, 98), 0.0]
    return np.r_[np.clip(q[:5], -100, 100), rng.uniform(0, 80)]


def other_room(rng, model, as_built):
    """Another table, other walls and floor, another mount and other colours of the arm, set in the compiled model."""
    for name, value in as_built.items():
        getattr(model, name)[:] = value
    table, mount, back, side, floor = (model.geom(n).id for n in ("table", "base_mount", "backdrop", "backdrop_side",
                                                                  "floor"))
    low, high = rng.uniform((-0.7, -1.2), (-0.07, -0.36)), rng.uniform((0.43, 0.36), (1.2, 1.2))
    model.geom_pos[table][:2], model.geom_size[table][:2] = (low + high) / 2, (high - low) / 2
    if rng.uniform() < 0.5:                                                                      # a thick table top
        model.geom_pos[table][2] -= 0.1
        model.geom_size[table][2] += 0.1
    model.geom_rbound[table] = np.linalg.norm(model.geom_size[table])
    model.geom_size[mount][:2] = rng.uniform(0.035, 0.075, 2)
    model.geom_rgba[mount][:3] = rng.uniform(0.05, 0.9, 3) if rng.uniform() < 0.5 else rng.uniform(0.05, 0.5)
    model.geom_pos[back][0] = low[0] - rng.uniform(0.05, 1.5)
    model.geom_pos[side][1] = high[1] + rng.uniform(0.1, 1.5) if rng.uniform() < 0.5 else low[1] - rng.uniform(0.1, 1.5)
    model.geom_pos[floor][2] = rng.uniform(-1.1, -0.35)
    for wall in (back, side):
        if rng.uniform() < 0.25:                                                                 # without this wall
            model.geom_rgba[wall][3], model.geom_matid[wall] = 0.0, -1
    printed = rng.uniform(0.1, 1.0, 3) if rng.uniform() < 0.5 else np.full(3, rng.uniform(0.6, 1.0))
    motors = rng.uniform(0.02, 0.3)
    arm = {model.body(n).id for n in ARM_BODIES}
    for g in range(model.ngeom):
        if model.geom_bodyid[g] in arm and model.geom_group[g] != 3:                             # 3: not rendered
            k = model.geom_matid[g]
            colour, before = ((model.mat_rgba[k], as_built["mat_rgba"][k]) if k >= 0 else
                              (model.geom_rgba[g], as_built["geom_rgba"][g]))
            colour[:3] = np.clip(before[:3] * printed, 0, 1) if before[:3].mean() > 0.35 else motors


def as_photographed(rng, rgb):
    """Photometric augmentation: illumination, optics and sensor noise differ between images."""
    if rng.uniform() < 0.5:
        f = np.clip(rgb.astype(np.float32) / 255.0 * rng.uniform(0.6, 1.4) * rng.uniform(0.9, 1.1, 3), 0, 1)
        f = f ** rng.uniform(0.7, 1.45)
        if rng.uniform() < 0.5:
            f = np.clip(f + rng.normal(0, rng.uniform(0, 0.035), f.shape), 0, 1)
        rgb = (255 * f).astype(np.uint8)
        if rng.uniform() < 0.4:
            rgb = np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.8))))
    packed = io.BytesIO()
    Image.fromarray(rgb).save(packed, format="JPEG", quality=int(rng.integers(70, 96)))
    return np.asarray(Image.open(packed).convert("RGB"))


def pictures_of(scene, rng, number, base, count, rooms, moving, there=False, also=None):
    """count images of one scene; moving: a new viewpoint in each, otherwise that of the scene; there: as for the images
    of the object localization network, with `there` of camera_of_picture and few initial configurations. also(env):
    an additional array stored with each image."""
    env = SimEnv(scene)
    env.reset(tasks.HOME, settle_s=0.3)
    model, data = env.model, env.data
    camera, at_rest = model.camera("column").id, data.qpos.copy()
    thing = model.jnt_qposadr[model.joint("fish_free").id]
    ik = IK(model, env.qadr, env.dadr, env.ranges, env.site)
    as_built = {name: getattr(model, name).copy() for name in ROOM_FIELDS}
    out = []
    for k in range(count):
        column = camera_of_picture(rng, base, k, there) if moving else scene["column"]
        right, up = np.asarray(column["xyaxes"][:3], float), np.asarray(column["xyaxes"][3:], float)
        backward, quat = np.cross(right, up), np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.stack((right, up, backward), 1).ravel())
        for _ in range(60):
            q = (np.asarray(tasks.HOME, float) if k == 0 else start_pose(rng) if moving and not there and k % 6 == 1
                 else random_pose(rng, env, ik))
            data.qpos[:] = at_rest
            data.qpos[env.qadr] = env.to_radians(q)
            mujoco.mj_forward(model, data)
            if data.site_xpos[env.site][2] > TABLE_Z + 0.008:
                break
        if k % 5 == 2:                                                                       # the object in the gripper
            data.qpos[thing:thing + 3] = data.site_xpos[env.site]
        if rooms:
            other_room(rng, model, as_built)
        model.cam_pos[camera], model.cam_quat[camera], model.cam_fovy[camera] = column["pos"], quat, column["fovy"]
        mujoco.mj_forward(model, data)
        picture = letterbox_rgb_image(as_photographed(rng, env.render("column")), 224)[28:196]
        focal = 240.0 / math.tan(math.radians(column["fovy"]) / 2.0)
        out.append((picture, env.readback(), np.r_[right, -up, -backward, column["pos"], focal], (number, k),
                    *(() if also is None else (also(env),))))
    env.close()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--scenes", type=int, default=1000)
    ap.add_argument("--first-scene", type=int, default=0)
    ap.add_argument("--images", "--pictures", dest="pictures", type=int, default=24, help="images per scene")
    ap.add_argument("--randomize-room", "--rooms", dest="rooms", action="store_true",
                    help="another table, room, mount and arm colour in every image")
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
    started, waiting = time.time(), []
    for n, (group, number) in enumerate(jobs):
        if group is None:
            scene, rng = random_scene(number, base, surfaces)
        else:
            scene, rng = exam.item(group, number, check=False)["scene"], np.random.default_rng([SEED, 7, number])
        waiting += pictures_of(scene, rng, number, base, args.pictures, args.rooms, group is None)
        if n % SCENES_PER_FILE == SCENES_PER_FILE - 1 or n == len(jobs) - 1:
            pictures, joints, cameras, ids = zip(*waiting)
            path = args.out / f"part-{share:03d}-{n // SCENES_PER_FILE:02d}.npz"
            unfinished = path.with_name("unfinished-" + path.name)
            np.savez(unfinished, pictures=np.stack(pictures), joints=np.stack(joints), cameras=np.stack(cameras),
                     ids=np.array(ids))
            unfinished.rename(path)
            waiting = []
            print(f"{path.name}: scene {n + 1} of {len(jobs)}, {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
