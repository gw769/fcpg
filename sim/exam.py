"""The exam: LIBERO-plus's seven kinds of perturbation (github.com/sylvestf/LIBERO-plus) on our fish task, and a group
without any. An item is (category, index): a scene and the run
settings, made from numpy's generator seeded by (EXAM_SEED, category, index), so any machine rebuilds the same item.
Both systems take every item: control (the full system) and shadow (the Actor alone), with the same CEM seed.

Every item lays the box and the fish anew: the box anywhere the
arm reaches over it (centre 17-33 cm from the base, turned up to 15 degrees), the fish anywhere it reaches down to
(15-36 cm), its heading uniform over 360 degrees; the fish 3 cm or more clear of the box, both clear of the blue tube
and the base, neither under the jaws at HOME (the box 5 cm clear of them, the arm at HOME touching nothing of it);
both whole in the column picture and not hidden behind the arm at
HOME (the system measures the box from that picture), both reached by the arm (inverse kinematics: the jaws down
across the fish at its height, over the box's middle 6 cm above its rim). Then the category's perturbation:

  plain       none.
  camera      the column camera moved around the point it aims at on the table (azimuth 5-20 degrees either way,
              elevation -8..+8), nearer or further (0.85-1.15), turned about its axis (-5..+5), field of view -6..+6
              degrees; the system keeps the robot's calibration. Only the column camera (LIBERO-plus moves only its
              agent-view camera); the box and the fish stay whole in the picture.
  robot_init  the arm starts away from HOME: pan 5-20, lift 4-12, elbow 4-12, wrist flex 5-15, wrist roll 5-25 units,
              each either way (the fingertips 3 cm or more over the table).
  language    the instruction in other words (TASKS_PARAPHRASED; every word in the Actor package's vocabulary, as the
              robot service refuses others; the object finder takes its phrase from the words).
  light       brightness 0.35-1.8 times, the main light from elsewhere (any azimuth, elevation 25-80 degrees), a warm or
              cool tint, shadows off in a third, a second light (a spot) in a third.
  background  the table and the walls in the exam's own textures (assets/textures exam_*, never in any training
              scene), another floor colour.
  noise       the column picture through one of LIBERO-plus's 50 corruptions (sim/noise.py: five kinds, ten levels).
  layout      1-4 other objects on the table besides the tube (not red; sim/objects.random_object).

Three more groups are ours:

  color       the fish, the box and the tube each in one random colour: any hue and saturation, dark to bright. The
              instruction then names no colour.
  random      background and color together, and the tube at any place and angle: with the box and the fish laid anew as
              in every item, nothing stands or looks as in the demonstrations.
  random_camera  random with the column camera moved as in camera.
"""
from __future__ import annotations

import colorsys
import json
import math

import numpy as np

from . import objects, tasks
from .realcams import column_from_calibration
from .scene import TABLE_Z, default_light, look_at_xyaxes
from .textures import TEX_DIR

EXAM_SEED = 20261107
CATEGORIES = ("plain", "camera", "robot_init", "language", "light", "background", "noise", "layout", "color", "random",
              "random_camera")                    # an item's seed holds its group's place in this list: add at the end
FISH_REGION = dict(x=(0.12, 0.36), y=(-0.24, 0.28), r=(0.15, 0.36))
BOX_REGION = dict(x=(0.06, 0.33), y=(-0.30, 0.33), r=(0.17, 0.33), turn_deg=15.0)
TASK = "Pick up the red fish toy and place it in the cardboard box"           # the robot service's (sim/driver.py)
TASK_NO_COLOR = "Pick up the fish toy and place it in the cardboard box"
TASKS_PARAPHRASED = (
    "Put the red fish in the box",
    "Grab the fish toy and drop it into the cardboard box",
    "Pick the red toy fish up and put it in the box",
    "Move the red fish into the cardboard box",
    "Place the fish toy inside the box",
    "Take the red fish and put it in the brown box",
    "Pick up the fish and place it in the box",
    "Please pick up the red fish toy on the table and place it in the cardboard box",
    "Get the red fish and put it into the paper box",
    "Lift the fish toy and drop it in the box",
    "Transfer the red fish to the box",
    "Grasp the red fish toy and place it into the cardboard box",
)
FISH_HALF_LENGTH = 0.058
FISH_TOP = 0.022                                  # the fish's back over the table
BASE_HALF = (0.055, 0.045)                        # the base's mounting block (sim/scene.py)
_HOME_TIP = None


def _footprint(placement):
    """Points along the fish's axis on the table (its head at +x of its own frame)."""
    c, s = math.cos(placement["yaw"]), math.sin(placement["yaw"])
    t = np.linspace(-FISH_HALF_LENGTH, FISH_HALF_LENGTH, 7)
    return np.stack((placement["x"] + c * t, placement["y"] + s * t), axis=1)


def _box_half():
    spec = objects.paper_box()
    return spec["inner"][0] + 0.004, spec["inner"][1] + 0.004, spec["height"]


def _in_box(box, points, margin):
    """Which points [n, 2] lie within the box's outer walls widened by margin."""
    hx, hy, _ = _box_half()
    c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
    d = np.asarray(points, float) - (box["x"], box["y"])
    lx, ly = d @ (c, s), d @ (-s, c)
    return (np.abs(lx) < hx + margin) & (np.abs(ly) < hy + margin)


def _box_corners(box):
    hx, hy, h = _box_half()
    c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
    pts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for z in (TABLE_Z, TABLE_Z + h):
                pts.append((box["x"] + c * sx * hx - s * sy * hy, box["y"] + s * sx * hx + c * sy * hy, z))
    return np.asarray(pts)


def _clear_of(points, centre, radius):
    return bool((np.linalg.norm(np.asarray(points) - np.asarray(centre), axis=1) >= radius).all())


def _project(column, point, width=640, height=480):
    """Base-frame point -> pixel of a scene column camera dict (pos, xyaxes, fovy); None behind it."""
    x, y = np.asarray(column["xyaxes"][:3], float), np.asarray(column["xyaxes"][3:], float)
    z = np.cross(x, y)
    c = np.asarray(point, float) - np.asarray(column["pos"], float)
    depth = -c @ z
    if depth <= 1e-3:
        return None
    f = 0.5 * height / math.tan(math.radians(column["fovy"]) / 2)
    return np.array([width / 2 + f * (c @ x) / depth, height / 2 - f * (c @ y) / depth])


def _in_picture(column, points, margin=15):
    for p in points:
        px = _project(column, p)
        if px is None or not (margin <= px[0] <= 640 - margin and margin <= px[1] <= 480 - margin):
            return False
    return True


def _home_tip():
    """Where the jaws are at HOME (base frame, x y)."""
    global _HOME_TIP
    if _HOME_TIP is None:
        from .env import SimEnv
        env = SimEnv(tasks.fish_scene(dict(x=0.30, y=0.20, yaw=0.0), tube=False), render=False)
        env.reset(tasks.HOME, settle_s=0.0)
        _HOME_TIP = env.tcp()[0][:2].copy()
        env.close()
    return _HOME_TIP


def _sample(rng, region, turn):
    while True:
        x, y = float(rng.uniform(*region["x"])), float(rng.uniform(*region["y"]))
        if region["r"][0] <= math.hypot(x, y) <= region["r"][1]:
            return dict(x=x, y=y, yaw=turn(rng))


def _geometric_layout(rng, column, tube=tasks.TUBE_POS):
    """A box and a fish that pass the checks needing no simulation. tube: where the tube lies; None: it comes later."""
    base_pts = [(sx * (BASE_HALF[0] + 0.03), sy * (BASE_HALF[1] + 0.03)) for sx in (-1, 0, 1) for sy in (-1, 0, 1)]
    tube_pts = np.empty((0, 2)) if tube is None else (
        [(tube[0] + 0.05 * math.cos(a), tube[1] + 0.05 * math.sin(a))
         for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)] + [tube])
    for _ in range(20000):
        box = _sample(rng, BOX_REGION, lambda r: math.radians(r.uniform(-BOX_REGION["turn_deg"], BOX_REGION["turn_deg"])))
        if (_in_box(box, base_pts, 0.0).any() or _in_box(box, tube_pts, 0.02).any()
                or _in_box(box, [_home_tip()], 0.05).any()):
            continue
        if not _in_picture(column, _box_corners(box)):
            continue
        fish = _sample(rng, FISH_REGION, lambda r: float(r.uniform(-math.pi, math.pi)))
        pts = _footprint(fish)
        if (_in_box(box, pts, 0.03).any() or (tube is not None and not _clear_of(pts, tube, 0.07))
                or not _clear_of(pts, _home_tip(), 0.07) or (np.abs(pts) < np.add(BASE_HALF, 0.03)).all(1).any()):
            continue
        if not _in_picture(column, [(px, py, z) for px, py in pts for z in (TABLE_Z, TABLE_Z + FISH_TOP)]):
            continue
        return box, fish
    raise RuntimeError("no layout")


def _checked(scene, box, fish):
    """The checks needing the simulation: the arm reaches both (inverse kinematics), and at HOME the column picture
    shows at least 90% of the box and 80% of the fish (the arm hides the rest). -> (ok, notes)."""
    import mujoco
    from .env import SimEnv
    from .ik import IK, solve_down
    from .teacher import TILTS
    env = SimEnv(scene, render=False)
    try:
        env.reset(tasks.HOME, settle_s=0.0)
        m, d = env.model, env.data
        box_id = m.body("box").id
        arm = {m.body(n).id for n in ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")}
        touching = [m.geom_bodyid[c.geom1] if m.geom_bodyid[c.geom2] == box_id else m.geom_bodyid[c.geom2]
                    for c in d.contact[:d.ncon] if box_id in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2])]
        if any(b in arm for b in touching):                    # the arm at HOME would stand in the box
            return False, dict(home_touches_box=True)
        ik = IK(m, env.qadr, env.dadr, env.ranges, env.site)
        q0 = env.to_radians(tasks.HOME)[:5]
        grasp = solve_down(ik, np.array([fish["x"], fish["y"], TABLE_Z + 0.012]), fish["yaw"] + math.pi / 2, q0,
                           tilts=TILTS, flip=True)
        over = solve_down(ik, np.array([box["x"], box["y"], TABLE_Z + _box_half()[2] + 0.06]),
                          math.atan2(box["y"], box["x"]) + math.pi / 2, q0, tilts=TILTS, flip=True)
        notes = dict(grasp_error_mm=grasp[1] * 1000, over_box_error_mm=over[1] * 1000)
        if grasp[1] > 0.006 or over[1] > 0.006:
            return False, notes
        renderer = mujoco.Renderer(m, 480, 640)
        renderer.enable_segmentation_rendering()
        seen = {}
        for arm_shown in (True, False):
            option = mujoco.MjvOption()
            option.geomgroup[2] = 1 if arm_shown else 0           # the arm's printed parts are group 2
            renderer.update_scene(d, camera="column", scene_option=option)
            seg = renderer.render()
            body = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, m.geom_bodyid[np.clip(seg[..., 0], 0, None)], -1)
            seen[arm_shown] = {k: int((body == m.body(k).id).sum()) for k in ("box", "fish")}
        renderer.close()
        notes.update(box_seen=seen[True]["box"] / max(seen[False]["box"], 1),
                     fish_seen=seen[True]["fish"] / max(seen[False]["fish"], 1))
        return notes["box_seen"] >= 0.9 and notes["fish_seen"] >= 0.8, notes
    finally:
        env.close()


def moved_column(rng, base, must_see):
    """The camera category's column camera: base (the calibrated one) moved around its aim point on the table, the
    points must_see staying in the picture."""
    pos = np.asarray(base["pos"], float)
    x, y = np.asarray(base["xyaxes"][:3], float), np.asarray(base["xyaxes"][3:], float)
    axis = -np.cross(x, y)                                     # looking direction
    aim = pos + axis * (TABLE_Z - pos[2]) / axis[2]
    for _ in range(1000):
        d_az = math.radians(rng.uniform(5, 20)) * rng.choice([-1, 1])
        d_el = math.radians(rng.uniform(-8, 8))
        scale = float(rng.uniform(0.85, 1.15))
        roll = math.radians(rng.uniform(-5, 5))
        fovy = float(base["fovy"] + rng.uniform(-6, 6))
        v = pos - aim
        r = np.linalg.norm(v)
        az, el = math.atan2(v[1], v[0]) + d_az, math.asin(v[2] / r) + d_el
        el = min(max(el, math.radians(15)), math.radians(80))
        new = aim + scale * r * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        xy = np.array([float(t) for t in look_at_xyaxes(new, aim, (0, 0, 1)).split()])
        right, up = xy[:3], xy[3:]
        right, up = math.cos(roll) * right + math.sin(roll) * up, -math.sin(roll) * right + math.cos(roll) * up
        column = dict(pos=new.tolist(), xyaxes=[*right.tolist(), *up.tolist()], fovy=fovy)
        if _in_picture(column, list(must_see) + [(0.0, 0.0, 0.0)]):
            return column, dict(azimuth_deg=math.degrees(d_az), elevation_deg=math.degrees(d_el), distance=scale,
                                roll_deg=math.degrees(roll), fovy=fovy)
    return None, None


def start_pose(rng):
    """The robot_init category's start: HOME moved per joint (units), the fingertips 3 cm or more over the table."""
    from . import fingers
    from .env import SimEnv
    spans = ((5, 20), (4, 12), (4, 12), (5, 15), (5, 25))
    env = SimEnv(tasks.fish_scene(dict(x=0.30, y=0.20, yaw=0.0), tube=False), render=False)
    m, d = env.model, env.data
    try:
        for _ in range(200):
            q = tasks.HOME.copy()
            offsets = [float(rng.uniform(*s)) * rng.choice([-1, 1]) for s in spans]
            q[:5] = np.clip(q[:5] + offsets, -100, 100)
            env.reset(q, settle_s=0.0)
            low = []
            for body, which in (("gripper", "fixed"), ("moving_jaw_so101_v1", "moving")):
                b = m.body(body).id
                pts = fingers.body_points(which)
                low.append(float((d.xpos[b] + pts @ d.xmat[b].reshape(3, 3).T)[:, 2].min()))
            if min(low) - TABLE_Z > 0.03:
                return q.tolist(), dict(offsets=offsets)
    finally:
        env.close()
    raise RuntimeError("no start pose")


def lit(rng):
    """The light category's lights."""
    b = float(rng.uniform(0.35, 1.8))
    tint = np.array((1.0, 0.86, 0.70)) if rng.uniform() < 0.5 else np.array((0.78, 0.88, 1.0))
    tint = 1 + float(rng.uniform(0.3, 1.0)) * (tint - 1)
    az, el = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(25, 80))
    direction = -np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    base = default_light()
    light = dict(ambient=base["ambient"] * b, head=base["head"] * b,
                 main=dict(pos=(np.array([0.3, 0.0, 0.0]) - 1.5 * direction).tolist(), dir=direction.tolist(),
                           diffuse=(np.asarray(base["main"]["diffuse"]) * b * tint).clip(0, 1).tolist(),
                           castshadow=bool(rng.uniform() > 1 / 3)), extra=[])
    if rng.uniform() < 1 / 3:
        spot = np.array([rng.uniform(-0.1, 0.6), rng.uniform(-0.5, 0.5), rng.uniform(0.6, 1.2)])
        light["extra"].append(dict(pos=spot.tolist(), dir=(np.array([0.25, 0.05, TABLE_Z]) - spot).tolist(),
                                   diffuse=(0.35 * b * tint).clip(0, 1).tolist(), castshadow=False,
                                   cutoff=float(rng.uniform(30, 60))))
    return light, dict(brightness=b, tint=tint.tolist(), azimuth_deg=math.degrees(az), elevation_deg=math.degrees(el),
                       shadows=light["main"]["castshadow"], spot=bool(light["extra"]))


def backdrop(rng):
    exam = json.loads((TEX_DIR / "index.json").read_text())["exam"]
    table = exam[int(rng.integers(len(exam)))]
    wall = exam[int(rng.integers(len(exam)))]
    floor = np.clip(rng.uniform(0.15, 0.7, 3), 0, 1).tolist()
    return (dict(texture=table, texrepeat=[float(rng.uniform(1, 3)), float(rng.uniform(1, 3))], reflectance=0.03),
            dict(texture=wall, rgb=[0.6, 0.6, 0.6], floor_rgb=floor), dict(table=table, wall=wall, floor=floor))


def placed_tube(rng, fish, box):
    """The tube anywhere on the table, any heading, clear of the fish, the box, the base and the jaws at HOME."""
    for _ in range(5000):
        x, y = float(rng.uniform(0.10, 0.42)), float(rng.uniform(-0.30, 0.32))
        if (math.hypot(x, y) >= 0.15 and not _in_box(box, [(x, y)], 0.07).any()
                and _clear_of(_footprint(fish), (x, y), 0.07) and _clear_of([(x, y)], _home_tip(), 0.10)):
            return dict(name="tube", role="distractor", spec=objects.blue_tube(), pos=[x, y, TABLE_Z + 0.001],
                        yaw=float(rng.uniform(-math.pi, math.pi)), free=True, density=600)
    return None


def recoloured(rng, spec):
    """The object in one random colour, its parts in the same steps of brightness as before. -> (spec, colour)"""
    colour = np.array(colorsys.hsv_to_rgb(rng.uniform(), rng.uniform(), rng.uniform(0.2, 1.0)))
    brightest = max(max(g["rgba"][:3]) for g in spec["geoms"])
    geoms = [dict(g, rgba=[*(colour * max(g["rgba"][:3]) / brightest).tolist(), g["rgba"][3]]) for g in spec["geoms"]]
    return dict(spec, geoms=geoms, color="random", words=spec["kind"]), colour.round(3).tolist()


def distractors(rng, fish, box, n):
    things, placed = [], [(tuple(p), 0.06) for p in _footprint(fish)]
    colours = [c for c in objects.COLORS if c not in ("red", "pink", "orange")]
    for k in range(n):
        spec = objects.random_object(rng, color=colours[int(rng.integers(len(colours)))])
        r = spec["half_extent"] + 0.02
        for _ in range(500):
            x, y = float(rng.uniform(0.10, 0.42)), float(rng.uniform(-0.30, 0.32))
            if not FISH_REGION["r"][0] - 0.02 <= math.hypot(x, y) <= 0.42:
                continue
            if (not _in_box(box, [(x, y)], r).any() and _clear_of([(x, y)], tasks.TUBE_POS, r + 0.05)
                    and all(_clear_of([(x, y)], o, r + rr) for o, rr in placed)
                    and _clear_of([(x, y)], _home_tip(), r + 0.04)):
                placed.append(((x, y), spec["half_extent"]))
                things.append(dict(name=f"distractor{k}", role="distractor", spec=spec, pos=[x, y, TABLE_Z + 0.001],
                                   yaw=float(rng.uniform(-math.pi, math.pi)), free=True, density=500))
                break
    return things


def item(category, index, check=True):
    """-> dict(category, index, scene, run=dict(task, start, noise, seed), placement, box, perturbation, checks).
    check=False skips the simulation's checks (reach, what the arm hides): for quick listings only."""
    if category not in CATEGORIES:
        raise ValueError(category)
    rng = np.random.default_rng([EXAM_SEED, CATEGORIES.index(category), int(index)])
    calibrated = column_from_calibration()
    everything = category in ("random", "random_camera")
    for attempt in range(50):
        box, fish = _geometric_layout(rng, calibrated, None if everything else tasks.TUBE_POS)
        run = dict(task=TASK, start=None, noise=None, seed=int(index) + 1)
        perturbation, kw = {}, dict(column=calibrated, box=box)
        if category in ("camera", "random_camera"):
            must_see = list(_box_corners(box)) + [(px, py, TABLE_Z) for px, py in _footprint(fish)]
            column, perturbation = moved_column(rng, calibrated, must_see)
            if column is None:
                continue
            kw["column"] = column
        elif category == "robot_init":
            run["start"], perturbation = start_pose(rng)
        elif category == "language":
            run["task"] = TASKS_PARAPHRASED[int(index) % len(TASKS_PARAPHRASED)]
            perturbation = dict(task=run["task"])
        elif category == "light":
            kw["light"], perturbation = lit(rng)
        elif category == "background":
            table, kw["backdrop"], perturbation = backdrop(rng)
        elif category == "noise":
            run["noise"] = int(rng.integers(1, 51))
            from .noise import KINDS
            perturbation = dict(k=run["noise"], kind=KINDS[(run["noise"] - 1) // 10],
                                level=(run["noise"] - 1) % 10 + 1)
        elif category == "layout":
            kw["extra_things"] = distractors(rng, fish, box, int(rng.integers(1, 5)))
            perturbation = dict(distractors=[t["spec"]["words"] for t in kw["extra_things"]])
        if everything:
            tube = placed_tube(rng, fish, box)
            if tube is None:
                continue
            table, kw["backdrop"], surfaces = backdrop(rng)
            kw.update(tube=False, extra_things=[tube])
            perturbation = dict(perturbation, **surfaces)
        scene = tasks.fish_scene(fish, **kw)
        if everything or category == "background":
            scene["table"] = table
        if everything or category == "color":
            run["task"], perturbation = TASK_NO_COLOR, dict(perturbation, colors={})
            for thing in scene["things"]:
                thing["spec"], perturbation["colors"][thing["name"]] = recoloured(rng, thing["spec"])
        notes = {}
        if check:
            ok, notes = _checked(scene, box, fish)
            if not ok:
                continue
        return dict(category=category, index=int(index), scene=scene, run=run, placement=fish, box=box,
                    perturbation=perturbation, checks=dict(notes, attempts=attempt + 1))
    raise RuntimeError(f"no item {category} {index}")
