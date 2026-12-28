"""Objects on the table: random objects and containers, and the red toy fish, paper box and blue tube of the task.

Every object is a list of primitive geoms (and a few convex meshes) in its own frame, z = 0 at its bottom, so that the
scene can be written as MuJoCo XML on any machine from a JSON description. No random object has a tail or a fish-like
body: the fish remains the only one.
"""
from __future__ import annotations

import math

import numpy as np

COLORS = {                                      # saturated object colours (tables and walls are muted)
    "red": (0.80, 0.10, 0.09), "green": (0.15, 0.62, 0.22), "blue": (0.12, 0.30, 0.82), "yellow": (0.93, 0.80, 0.12),
    "orange": (0.95, 0.48, 0.08), "purple": (0.48, 0.20, 0.66), "pink": (0.95, 0.45, 0.66), "white": (0.92, 0.92, 0.90),
    "black": (0.08, 0.08, 0.09), "cyan": (0.10, 0.70, 0.78), "brown": (0.45, 0.28, 0.14), "gray": (0.52, 0.53, 0.55),
}
OBJECT_KINDS = ("cube", "block", "cylinder", "ball", "hexagon", "cone", "stone", "lshape", "tshape", "mug", "bottle",
                "tube", "bar", "disk")
OBJECT_WORDS = {"cube": "cube", "block": "block", "cylinder": "cylinder", "ball": "ball", "hexagon": "hexagon",
                "cone": "cone", "stone": "stone", "lshape": "l-shaped block", "tshape": "t-shaped block", "mug": "cup",
                "bottle": "bottle", "tube": "tube", "bar": "bar", "disk": "disk"}
CONTAINER_KINDS = ("box", "tray", "bowl", "plate", "basket", "mat")


def _u(rng, a, b):
    return float(rng.uniform(a, max(a, b)))


def jitter(rng, rgb, amount=0.06):
    return tuple(float(x) for x in np.clip(np.asarray(rgb) + rng.uniform(-amount, amount, 3), 0.02, 0.98))


def _box(pos, half, rgba=None, euler=(0, 0, 0)):
    return dict(type="box", pos=list(pos), size=list(half), euler=list(euler), rgba=rgba)


def _cyl(pos, r, half_h, rgba=None, euler=(0, 0, 0)):
    return dict(type="cylinder", pos=list(pos), size=[r, half_h], euler=list(euler), rgba=rgba)


def _prism_mesh(n, r_bottom, r_top, h, phase=0.0):
    verts = []
    for z, r in ((0.0, r_bottom), (h, r_top)):
        for k in range(n):
            a = phase + 2 * math.pi * k / n
            verts.append([r * math.cos(a), r * math.sin(a), z])
    return verts


def _stone_mesh(rng, size):
    """A random convex blob: points on a squashed sphere, jittered."""
    pts = []
    for _ in range(24):
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        pts.append(v * np.array([size[0], size[1], size[2]]) * _u(rng, 0.8, 1.0))
    pts = np.array(pts)
    pts[:, 2] -= pts[:, 2].min()
    return pts.tolist()


def random_object(rng, color=None, kind=None):
    """-> dict(kind, color, words, geoms, meshes, half_extent, height, grasp_width, grasp_axis)

    grasp_axis: angle (rad, in the object frame) across which the gripper should close; grasp_width: the width of the
    object along this axis (m). The scripted expert closes across it; the policy does not receive it."""
    kind = kind or OBJECT_KINDS[int(rng.integers(len(OBJECT_KINDS)))]
    color = color or list(COLORS)[int(rng.integers(len(COLORS)))]
    rgb = jitter(rng, COLORS[color], 0.05)
    rgba = [*rgb, 1.0]
    g, meshes = [], []
    if kind == "cube":
        s = _u(rng, 0.014, 0.022)
        g.append(_box((0, 0, s), (s, s, s)))
        half, h, width, axis = s * 1.42, 2 * s, 2 * s, 0.0
    elif kind == "block":
        a, b, c = _u(rng, 0.012, 0.018), _u(rng, 0.022, 0.035), _u(rng, 0.012, 0.022)
        g.append(_box((0, 0, c), (a, b, c)))
        half, h, width, axis = math.hypot(a, b), 2 * c, 2 * a, 0.0
    elif kind == "cylinder":
        r, hh = _u(rng, 0.012, 0.021), _u(rng, 0.016, 0.035)
        g.append(_cyl((0, 0, hh), r, hh))
        half, h, width, axis = r, 2 * hh, 2 * r, 0.0
    elif kind == "ball":
        r = _u(rng, 0.016, 0.024)
        g.append(dict(type="sphere", pos=[0, 0, r], size=[r], euler=[0, 0, 0], rgba=None))
        half, h, width, axis = r, 2 * r, 2 * r, 0.0
    elif kind == "hexagon":
        r, hh = _u(rng, 0.014, 0.022), _u(rng, 0.008, 0.02)
        meshes.append(dict(name="hex", vertex=_prism_mesh(6, r, r, 2 * hh)))
        g.append(dict(type="mesh", mesh="hex", pos=[0, 0, 0], euler=[0, 0, 0], rgba=None))
        half, h, width, axis = r, 2 * hh, 2 * r * math.cos(math.pi / 6), math.pi / 2
    elif kind == "cone":
        rb, rt, hh = _u(rng, 0.018, 0.024), _u(rng, 0.008, 0.014), _u(rng, 0.015, 0.03)
        meshes.append(dict(name="cone", vertex=_prism_mesh(16, rb, rt, 2 * hh)))
        g.append(dict(type="mesh", mesh="cone", pos=[0, 0, 0], euler=[0, 0, 0], rgba=None))
        half, h, width, axis = rb, 2 * hh, rb + rt, 0.0
    elif kind == "stone":
        size = (_u(rng, 0.016, 0.026), _u(rng, 0.014, 0.02), _u(rng, 0.010, 0.016))
        meshes.append(dict(name="stone", vertex=_stone_mesh(rng, size)))
        g.append(dict(type="mesh", mesh="stone", pos=[0, 0, 0], euler=[0, 0, 0], rgba=None))
        half, h, width, axis = max(size[:2]), 2 * size[2], 2 * size[1], math.pi / 2
    elif kind == "lshape":
        t, l1, l2, c = _u(rng, 0.009, 0.013), _u(rng, 0.025, 0.035), _u(rng, 0.018, 0.028), _u(rng, 0.01, 0.016)
        g.append(_box((0, 0, c), (t, l1, c)))
        g.append(_box((l2 - t, l1 - t, c), (l2, t, c)))
        half, h, width, axis = math.hypot(l1, l2), 2 * c, 2 * t, 0.0
    elif kind == "tshape":
        t, l1, l2, c = _u(rng, 0.009, 0.013), _u(rng, 0.025, 0.035), _u(rng, 0.018, 0.026), _u(rng, 0.01, 0.016)
        g.append(_box((0, 0, c), (t, l1, c)))
        g.append(_box((0, l1 + t, c), (l2, t, c)))
        half, h, width, axis = l1 + 2 * t, 2 * c, 2 * t, 0.0
    elif kind == "mug":
        r, hh = _u(rng, 0.016, 0.021), _u(rng, 0.02, 0.03)
        g.append(_cyl((0, 0, hh), r, hh))
        g.append(_box((r + 0.006, 0, hh), (0.006, 0.003, hh * 0.6)))
        half, h, width, axis = r + 0.012, 2 * hh, 2 * r, math.pi / 2
    elif kind == "bottle":
        r, hh = _u(rng, 0.012, 0.017), _u(rng, 0.03, 0.045)
        g.append(_cyl((0, 0, r), r, hh, euler=(math.pi / 2, 0, 0)))                  # lying along y
        g.append(_cyl((0, hh + 0.008, r), r * 0.45, 0.009, euler=(math.pi / 2, 0, 0)))
        half, h, width, axis = hh + 0.017, 2 * r, 2 * r, 0.0
    elif kind == "tube":
        w, l, t = _u(rng, 0.012, 0.018), _u(rng, 0.035, 0.05), _u(rng, 0.006, 0.01)
        g.append(_box((0, 0, t), (w, l, t)))
        g.append(_cyl((0, l + 0.006, t), 0.006, 0.006, euler=(math.pi / 2, 0, 0)))
        half, h, width, axis = l + 0.012, 2 * t, 2 * w, 0.0
    elif kind == "bar":
        a, b = _u(rng, 0.008, 0.012), _u(rng, 0.04, 0.055)
        g.append(_box((0, 0, a), (a, b, a)))
        half, h, width, axis = b, 2 * a, 2 * a, 0.0
    else:   # disk
        r, hh = _u(rng, 0.02, 0.028), _u(rng, 0.006, 0.01)
        g.append(_cyl((0, 0, hh), r, hh))
        half, h, width, axis = r, 2 * hh, 2 * r, 0.0
    for x in g:
        x["rgba"] = x["rgba"] or rgba
    # some objects get a second colour band (a pattern), as real objects often have
    if rng.uniform() < 0.3 and kind in ("cube", "block", "cylinder", "bar", "tube"):
        other = jitter(rng, COLORS[list(COLORS)[int(rng.integers(len(COLORS)))]], 0.05)
        g[0] = dict(g[0], rgba=[*other, 1.0]) if kind == "tube" else g[0]
    return dict(kind=kind, color=color, words=f"{color} {OBJECT_WORDS[kind]}", geoms=g, meshes=meshes,
                half_extent=float(half), height=float(h), grasp_width=float(width), grasp_axis=float(axis),
                mass=float(_u(rng, 0.03, 0.12)))


def random_container(rng, need=0.03, avoid_color=None, kind=None):
    """-> dict(kind, color, words, geoms, inner (half sizes of the drop area), height, half_extent)."""
    kind = kind or CONTAINER_KINDS[int(rng.integers(len(CONTAINER_KINDS)))]
    names = [c for c in COLORS if c != avoid_color]
    color = names[int(rng.integers(len(names)))]
    rgb = jitter(rng, COLORS[color], 0.06)
    rgba = [*rgb, 1.0]
    g = []
    if kind in ("box", "tray", "basket"):
        ix, iy = _u(rng, max(0.045, need + 0.02), 0.075), _u(rng, max(0.04, need + 0.015), 0.065)
        wall = {"box": _u(rng, 0.025, 0.04), "tray": _u(rng, 0.008, 0.014), "basket": _u(rng, 0.04, 0.05)}[kind]
        t = 0.004
        g.append(_box((0, 0, t / 2), (ix + t, iy + t, t / 2)))
        g.append(_box((-ix - t / 2, 0, wall / 2), (t / 2, iy + t, wall / 2)))
        g.append(_box((ix + t / 2, 0, wall / 2), (t / 2, iy + t, wall / 2)))
        g.append(_box((0, -iy - t / 2, wall / 2), (ix, t / 2, wall / 2)))
        g.append(_box((0, iy + t / 2, wall / 2), (ix, t / 2, wall / 2)))
        inner, height, half = (ix, iy), wall, math.hypot(ix, iy) + t
    elif kind in ("bowl", "plate"):
        r = _u(rng, max(0.045, need + 0.02), 0.07)
        rim = _u(rng, 0.025, 0.035) if kind == "bowl" else 0.008
        g.append(_cyl((0, 0, 0.002), r * (0.7 if kind == "bowl" else 1.0), 0.002))
        n = 16
        for k in range(n):
            a = 2 * math.pi * k / n
            seg = r * math.sin(math.pi / n) + 0.002
            g.append(_box((r * math.cos(a), r * math.sin(a), rim / 2), (0.003, seg, rim / 2), euler=(0, 0, a)))
        if kind == "bowl":
            g[0] = _cyl((0, 0, 0.002), r, 0.002)
        inner, height, half = (0.7 * r, 0.7 * r), rim, r + 0.004
    else:   # mat: a flat square
        s = _u(rng, max(0.05, need + 0.02), 0.08)
        g.append(_box((0, 0, 0.0015), (s, s, 0.0015)))
        inner, height, half = (s, s), 0.003, s * 1.42
    for x in g:
        x["rgba"] = x["rgba"] or rgba
    words = {"box": "box", "tray": "tray", "basket": "basket", "bowl": "bowl", "plate": "plate", "mat": "mat"}[kind]
    return dict(kind=kind, color=color, words=f"{color} {words}", geoms=g, meshes=[], inner=[float(x) for x in inner],
                height=float(height), half_extent=float(half))


# --- the objects of the task ------------------------------------------------------------------------------------

FISH_RED = (0.90, 0.20, 0.22)
# A toy the jaws squeeze by a millimetre or two (the soft fingers give way more, sim/so101.py PAD_CONTACT). The softer
# setting before (solref 0.03, solimp 0.6 0.95 0.012) let the jaws sink through it to a read-back of 0. The body
# 2.6 cm wide at the head (it was 1.6 cm): with the flat-sided boxes the jaws hold, the soft pads stop them at a
# read-back of 8.8-11.0 on it (the robot's: 10-11) and every one of 10 closes lifted it (3 cm wide: 8 of 10).
FISH_SOFT = dict(solref="0.01 1", solimp="0.9 0.95 0.004", condim="4")
FISH_HEAD_HALF_WIDTH = 0.013


def fish(scale=0.6, head_half_width=FISH_HEAD_HALF_WIDTH, contact=None):
    """The red toy fish: about 11 cm long with its tail fin, lying on its belly, head towards +x in its own frame, a
    segmented body (as the articulated toy of the robot), soft, grasped at the head and front body (the gripper
    closes across it, along y). Geometry drawn at 17 cm and scaled by `scale` (the fish masks of the robot measured
    55-114 mm, and the released code accepts masks up to 120 mm). head_half_width (m): the body widened so that the
    head has this half width (segments and side fins in proportion; heights unchanged); contact: in place of
    FISH_SOFT."""
    a = [*FISH_RED, 1.0]
    b = [0.80, 0.14, 0.16, 1.0]                 # seams between segments, fins
    g = [dict(type="ellipsoid", pos=[0.060, 0, 0.0145], size=[0.026, 0.0125, 0.0145], euler=[0, 0, 0], rgba=a)]
    for k, (x, ry, rz) in enumerate(((0.030, 0.0130, 0.0150), (0.008, 0.0128, 0.0148), (-0.014, 0.0118, 0.0138),
                                     (-0.034, 0.0102, 0.0122), (-0.052, 0.0085, 0.0102), (-0.067, 0.0068, 0.0082))):
        g.append(dict(type="ellipsoid", pos=[x, 0, 0.003 + rz], size=[0.0125, ry, rz], euler=[0, 0, 0],
                      rgba=a if k % 2 == 0 else b))
    g += [
        dict(type="box", pos=[-0.088, 0.010, 0.012], size=[0.014, 0.0018, 0.011], euler=[0, 0, 0.6], rgba=b),
        dict(type="box", pos=[-0.088, -0.010, 0.012], size=[0.014, 0.0018, 0.011], euler=[0, 0, -0.6], rgba=b),
        dict(type="box", pos=[0.012, 0, 0.031], size=[0.013, 0.0014, 0.006], euler=[0, 0.3, 0], rgba=b),
        dict(type="box", pos=[0.040, 0.018, 0.006], size=[0.009, 0.008, 0.0015], euler=[0.3, 0, 0.5], rgba=b),
        dict(type="box", pos=[0.040, -0.018, 0.006], size=[0.009, 0.008, 0.0015], euler=[-0.3, 0, -0.5], rgba=b),
    ]
    for x in g:
        x["pos"] = [v * scale for v in x["pos"]]
        x["size"] = [v * scale for v in x["size"]]
    wide = 1.0 if head_half_width is None else head_half_width / g[0]["size"][1]
    for x in g:
        if x["type"] == "ellipsoid":
            x["size"][1] *= wide
        else:
            x["pos"][1] *= wide
    # Collision geometry: a box with flat sides in each round segment (the soft toy of the robot offers the fingers a
    # flat face; round segments slipped out of the gripper when squeezed). The round segments and the fins are the
    # visual geometry.
    for x in list(g):
        x["visual_only"] = True
        if x["type"] == "ellipsoid":
            rx, ry, rz = x["size"]
            g.append(dict(type="box", pos=list(x["pos"]), size=[0.85 * rx, 0.9 * ry, rz], euler=[0, 0, 0],
                          rgba=[0, 0, 0, 0], collision_only=True))
    return dict(kind="fish", color="red", words="red fish", geoms=g, meshes=[], half_extent=0.10 * scale,
                height=0.030 * scale, grasp_width=0.025 * scale * wide, grasp_axis=math.pi / 2, mass=0.04,
                grasp_offset=[0.045 * scale, 0.0], contact=FISH_SOFT if contact is None else contact)


CARDBOARD = (0.66, 0.50, 0.34)


def paper_box():
    """The paper box: open top, 15 x 16 cm inside, 8 cm walls, cardboard brown (roughly our box)."""
    c = [*CARDBOARD, 1.0]
    inside = [0.58, 0.43, 0.28, 1.0]
    ix, iy, wall, t = 0.075, 0.08, 0.08, 0.004
    g = [
        _box((0, 0, t / 2), (ix + t, iy + t, t / 2), rgba=inside),
        _box((-ix - t / 2, 0, wall / 2), (t / 2, iy + t, wall / 2), rgba=c),
        _box((ix + t / 2, 0, wall / 2), (t / 2, iy + t, wall / 2), rgba=c),
        _box((0, -iy - t / 2, wall / 2), (ix, t / 2, wall / 2), rgba=c),
        _box((0, iy + t / 2, wall / 2), (ix, t / 2, wall / 2), rgba=c),
    ]
    return dict(kind="box", color="brown", words="box", geoms=g, meshes=[], inner=[ix, iy], height=wall,
                half_extent=math.hypot(ix, iy) + t)


def blue_tube():
    """The distractor of the robot trials: a blue tube (similar to a toothpaste tube) with a white cap."""
    blue = [0.18, 0.45, 0.88, 1.0]
    g = [_box((0, 0, 0.009), (0.016, 0.045, 0.009), rgba=blue),
         _box((0, -0.045, 0.004), (0.016, 0.006, 0.003), rgba=[0.9, 0.9, 0.9, 1.0]),
         _cyl((0, 0.052, 0.009), 0.008, 0.008, rgba=[0.95, 0.95, 0.95, 1.0], euler=(math.pi / 2, 0, 0))]
    return dict(kind="tube", color="blue", words="blue tube", geoms=g, meshes=[], half_extent=0.06, height=0.018,
                grasp_width=0.032, grasp_axis=0.0, mass=0.05)
