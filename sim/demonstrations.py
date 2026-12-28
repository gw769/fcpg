"""Specification of an unseen object and container by two demonstrations: two episodes of the scripted expert
(sim/teacher.py) and the reference file measured from them (the one of the fish and the box is
models/object-finder-references.npz).

From the images, the joint readings and the masks of object and container, a reference file stores

  appearance   the mean DINOv3 feature within the mask: the object in the wrist image while it is grasped and in the
               external image before that, the container in both; and the score of the object localization network
               above which each counts as detected
  dimensions   length, width and centre height of the object above the table, from all views of both cameras before
               the grasp; length, width and wall height of the container
  grasp        gripper reading, opening, height and pitch when the fingers have stopped at the object, the height from
               which the gripper descended, the difference between command and reading during the grasp, the lowest
               height above the container and the release height; the position of the grasped object in the wrist image

No network is trained. The masks are rendered by the simulator; ground-truth positions and dimensions are not used.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

from . import record, tasks
from .env import SimEnv
from .teacher import PHASES
from .wrist_camera import WristCamera

FRAMES = 60                                     # images of a demonstration, distributed evenly over its four phases
PARTS = (("idle", "reach", "descend", "retry"), ("close", "lift"), ("carry", "lower"),
         ("release", "retreat", "home", "hold"))
ROLES = (("fish_reference", "wrist", "fish"), ("column_reference", "column", "fish"),
         ("wrist_box_reference", "wrist", "box"), ("column_box_reference", "column", "box"))
STOPPED = 0.5                                   # the gripper counts as stopped if the reading changes by less per frame
SAME_HEIGHT = 0.1                               # weight of "both cameras show the centre at the same height" against a view


class NoDemonstration(RuntimeError):
    """The scripted expert did not produce two successful demonstrations with these objects, or none that can be
    measured."""


def _frames(phases):
    parts = [[t for t, p in enumerate(phases) if PHASES[p] in names] for names in PARTS]
    quota, left = [0] * len(parts), FRAMES
    active = [k for k, frames in enumerate(parts) if frames]
    while left > 0 and active:
        share = max(1, left // len(active))
        for k in list(active):
            take = min(share, len(parts[k]) - quota[k], left)
            quota[k], left = quota[k] + take, left - take
            if quota[k] == len(parts[k]):
                active.remove(k)
    return np.array(sorted(frames[i] for frames, n in zip(parts, quota) if n
                           for i in np.unique(np.linspace(0, len(frames) - 1, n).round().astype(int))))


def _as_camera(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=85)          # as sim/robot.py
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def demonstrate(scene, seed):
    """One episode of the scripted expert -> its images, readings and masks; None unless the first grasp succeeded and
    the object was placed in the container."""
    from fcpg.letterbox_geometry import letterbox_rgb_image
    from fcpg.v21_encoder import GRID
    from fcpg.v21_object_finder import letterbox_coverage, targets
    run = record.run_episode(scene, seed, target="fish", container="box", home_units=tasks.HOME,
                             style=dict(idle_s=1.0, return_home=True, approach=0.04), max_seconds=45.0)
    run["env"].close()
    if not run["success"] or run["retries"]:
        return None
    picked = _frames(run["phases"])
    views, names = ("wrist", "column"), ("fish", "box")
    pictures, held = {v: [] for v in views}, []
    cells, patches = ({(v, k): [] for v in views for k in names} for _ in range(2))
    env = SimEnv(scene)
    try:
        for t in picked:
            env.set_state(run["qpos"][t])
            held.append(all(env.pad_contacts("fish")))
            for view in views:
                pictures[view].append(letterbox_rgb_image(_as_camera(env.render(view)), 224))
                body = env.segmentation(view)
                for name in names:
                    fine, coarse = targets(letterbox_coverage((body == env.body[name]).astype(np.float32)), grid=GRID)
                    cells[view, name].append(np.round(np.float64(fine) * 255) / 255)
                    patches[view, name].append(coarse)
    finally:
        env.close()
    held = np.array(held)
    if not held.any():
        return None
    return dict(states=np.float64(run["readback"][picked]), commands=np.float64(run["commands"][picked]), held=held,
                before=np.arange(len(picked)) < int(np.argmax(held)),
                pictures={v: np.stack(p) for v, p in pictures.items()},
                cells={k: np.stack(c) for k, c in cells.items()}, patches={k: np.stack(c) for k, c in patches.items()})


# --- dimensions and grasp ----------------------------------------------------------------------------------------

def _shape(demos, camera, external, wrist, jaws, stops, opened):
    """(height above the table at which the external image shows the centre of the object, the same for the wrist image,
    length, width) in mm, from all views of both cameras before the grasp. The centre: the intersection of the rays
    through the mask centroids, with one height per camera for all demonstrations (without a complete view of the wrist
    camera, the closing position of the gripper indicates where the object was, although the fingers displace it while
    closing). The external camera sees the object from the side, the wrist camera from above: there the top face is
    closer and larger, and the centroid of a tall object lies above half its height. Length and width: what the system
    itself will measure from such masks at these heights (fish_on_table, wrist_fish_on_table), the median over the
    views."""
    from fcpg.v21_alignment_cem import fish_on_table, wrist_fish_on_table
    from fcpg.v21_object_finder import coverage_centre, cut_off, geometry
    table = float(camera.table_z)
    n = 2 * len(demos) + 2                       # x and y of the centre in each demonstration, and the two heights
    left, right, looks = np.zeros((n, n)), np.zeros(n), []
    same = np.zeros(n)                           # views that do not determine the difference of the heights: none
    same[-2:] = 1.0, -1.0
    left += SAME_HEIGHT * np.outer(same, same)

    def meet(k, low, high, wrist_view):
        ray = high - low
        off = np.eye(3) - np.outer(ray, ray) / (ray @ ray)
        pick = np.zeros((3, n))
        pick[0, 2 * k] = pick[1, 2 * k + 1] = pick[2, -1 if wrist_view else -2] = 1.0
        return pick.T @ off @ pick, pick.T @ off @ low

    for k, demo in enumerate(demos):
        outlines = demo["cells"]["wrist", "fish"]
        seen = [None] + [i for i in np.flatnonzero(demo["before"]) if demo["states"][i, 5] >= opened[k]
                         and (outlines[i] >= 0.5).sum() > 3 and not cut_off(outlines[i], camera.raw_size)]
        looks.append([(demo["cells"]["column", "fish"][0] if i is None else outlines[i],
                       None if i is None else demo["states"][i]) for i in seen])
        rays = [(np.r_[jaws[k][stops[k]], 0.0], np.r_[jaws[k][stops[k]], 0.05], False)] if len(seen) == 1 else []
        for outline, q in looks[-1]:
            middle = coverage_centre(outline)
            if middle is not None:
                ends = [external[k][0].point_on_plane(middle, h) if q is None else wrist.cast(q, middle, table + h)
                        for h in (0.0, 0.05)]
                if all(e is not None for e in ends):
                    rays.append((*(np.r_[e[:2], h] for e, h in zip(ends, (0.0, 0.05))), q is not None))
        for low, high, wrist_view in rays:
            a, b = meet(k, low, high, wrist_view)
            left, right = left + a, right + b
    middle = np.linalg.solve(left, right)
    height, wrist_height = (max(float(v), 0.001) for v in middle[-2:])
    sizes = []
    for k, outline, q in ((k, *look) for k, seen in enumerate(looks) for look in seen):
        g = geometry(outline)
        if not g["found"]:
            continue
        record = dict(visible=True, cog_px=g["centre_px"], length_px=g["length_px"], width_px=g["width_px"])
        if q is None:
            record["axis_px"] = (math.cos(g["theta"]), math.sin(g["theta"]))
            place = fish_on_table(external[k][0], record, height_m=height, middle=True)
        else:
            record["theta_image"] = g["theta"]
            place = wrist_fish_on_table(camera, q, record, plane_z=table + wrist_height, wrist_camera=wrist, middle=True)
        if place is not None and "width_m" in place:
            sizes.append((place["length_m"], place["width_m"]))
    if not sizes:
        raise ValueError("no look shows the whole thing")
    length, width = 1000.0 * np.median(sizes, axis=0)
    return 1000.0 * height, 1000.0 * wrist_height, float(length), float(width)


def _closing(demo, clearance, opened):
    """First and last frame of the closing motion: from the open gripper until the fingers stop at the object."""
    grip = demo["states"][:, 5]
    stop = first = int(np.argmax(demo["held"]))
    was_open = np.flatnonzero(grip[:first] >= opened)    # at HOME the gripper is not open enough for a very wide object
    if len(was_open):
        first = int(was_open[-1]) + 1
    lowest = clearance[first:first + 10].min()
    for i in range(first, len(grip) - 1):
        if grip[i] >= opened or clearance[i] > lowest + 5.0:
            break
        if abs(grip[i + 1] - grip[i]) <= STOPPED:
            stop = i
            break
    start = stop
    while start > 0 and grip[start - 1] - grip[start] > STOPPED:
        start -= 1
    return start, stop


def _came_down_from(height, jaws, stop):
    """The upper end (mm) of the last descent before the closing motion that ended at frame `stop`, from the last frame
    with the gripper at its maximum opening: during the closing motion the expert may pause and raise the arm."""
    top = -np.inf
    for h in height[np.flatnonzero(jaws[:stop + 1] >= jaws[:stop + 1].max() - 1.0)[-1]::-1]:
        if h < top - 10.0:
            break
        top = max(top, h)
    return float(top)


def _lowest_over(solid, demo, jaws, clearance, stop, opened):
    """The lowest height of the gripper above the container before the release (mm)."""
    from fcpg.v21_alignment_cem import footprint_margin_mm
    if solid is None:
        raise ValueError("the container is not in the column picture")
    over = [i for i in range(stop, len(jaws)) if footprint_margin_mm(solid, jaws[i]) > 0.0]
    let_go = next((i for i in over if demo["states"][i, 5] >= opened), len(jaws))
    over = [i for i in over if i < let_go]
    if not over:
        raise ValueError("the jaws were never over the measured container")
    return float(clearance[over].min())


def _container(demos, external, jaws, clearances, stops, under_mm, opened):
    """Length, width and wall height (mm), and the lowest pass above it. The grasped object extends under_mm below the
    fingertips and cleared the wall: this gives the height; with it, the mask in the external image gives length and
    width."""
    from fcpg.v21_alignment_cem import fit_box_solid
    whole = []
    for demo, seen, wide in zip(demos, external, opened):
        outlines = demo["cells"]["column", "box"]
        cells = (outlines >= 0.5).reshape(len(outlines), -1).sum(1)
        frames = np.flatnonzero(demo["before"] & (demo["states"][:, 5] >= wide))
        if not cells[frames].any():
            raise ValueError("the container is in no column picture before the hold")
        frames = frames[cells[frames] == cells[frames].max()]
        if len(frames) > 2:
            frames = frames[[0, -1]]
        whole.append([(seen[i], outlines[i]) for i in frames])

    fitted = {}

    def fit(camera, outline, **size):
        key = (id(camera), outline.tobytes(), *size.values())
        if key not in fitted:
            fitted[key] = fit_box_solid(camera, outline, seed=0, **size)
        return fitted[key]

    def lowest(**size):
        return min(_lowest_over(fit(*w[0], **size), *rest)
                   for w, *rest in zip(whole, demos, jaws, clearances, stops, opened))
    low = lowest()
    for _ in range(6):
        height = round(low - under_mm, 2)
        if height <= 0.0:
            raise ValueError(f"the container's walls measure {height} mm")
        solids = [fit(*look, height_m=height / 1000.0) for w in whole for look in w]
        length, width = (float(np.median([pick(s.length, s.width) for s in solids])) * 1000.0 for pick in (max, min))
        again = lowest(length_m=length / 1000.0, width_m=width / 1000.0, height_m=height / 1000.0)
        if abs(again - low) <= 0.005:       # converged: the pass above the container as now measured is the one assumed
            return length, width, height, low
        low = again
    raise ValueError("the container's size does not settle")


def measure(demos, camera, external, gate, wrist):
    """The dimensions and grasp parameters for the planner (task_geometry of fcpg/v21_alignment_cem.py). camera: the arm
    and the table; external: for each demonstration and each of its external images, the image functions of the
    planner."""
    from fcpg.v21_alignment_cem import open_from
    holds = [(np.median(d["states"][d["held"], 5]), np.median(camera.jaw_gap_mm(d["states"][d["held"]])),
              np.median((d["states"] - d["commands"])[d["held"], 5])) for d in demos]
    reading, gap, squeeze = (float(np.mean(v)) for v in zip(*holds))
    opened = [open_from(r) for r, *_ in holds]              # each may grasp a different part of it, thick or thin
    clearances = [np.array([float(gate.clearance_mm(q)) for q in d["states"]]) for d in demos]
    anchors = [np.asarray(gate.kinematics.forward_anchors(d["states"]), np.float64) for d in demos]
    heights = [1000.0 * a[:, 0, 2] - float(gate.table_z_mm) for a in anchors]       # of the point between the fingertips
    jaws = [a[:, 0, :2] for a in anchors]
    closes = [_closing(d, c, o) for d, c, o in zip(demos, clearances, opened)]
    stops = [stop for _, stop in closes]
    shut = [[i for i in range(a, b + 1) if d["states"][i, 5] < o] or [b] for d, (a, b), o in zip(demos, closes, opened)]
    band = np.concatenate([h[i] for h, i in zip(heights, shut)])
    mean = lambda values: float(np.mean(values))  # noqa: E731
    taken_at = mean([c[s] for c, s in zip(clearances, stops)])
    try:                                        # half of its thickness
        length, width, wall, low = _container(demos, external, jaws, clearances, stops, 0.5 * gap, opened)
    except ValueError:                          # wide and flat: the height of the gripper above the table at the grasp
        length, width, wall, low = _container(demos, external, jaws, clearances, stops, taken_at, opened)
    middle, wrist_middle, longest, narrowest = _shape(demos, camera, external, wrist, jaws, stops, opened)
    down_from, let_go_from = [], []
    for d, stop in zip(demos, stops):
        at_hold = d["states"].copy()
        at_hold[:, 5] = reading              # as the planner measures the height: with the gripper opening of the grasp
        height = 1000.0 * (camera.jaw(at_hold)[:, 2] - float(camera.table_z))
        down_from.append(_came_down_from(height, d["states"][:, 5], stop))
        let_go_from.append(height[np.flatnonzero(d["held"])[-1]])
    out = dict(
        approach_jaw_mid_clearance_mm=min(down_from), let_go_jaw_mid_clearance_mm=min(let_go_from),
        object_length_mm=longest, object_width_mm=narrowest, outline_middle_height_mm=middle,
        wrist_outline_middle_height_mm=wrist_middle,
        grasp_clearance_mm=taken_at,
        closing_band_low_mm=band.min(), closing_band_high_mm=band.max(),
        v4_closing_band_high_mm=max(c[a:b + 1].max() for c, (a, b) in zip(clearances, closes)),
        grasp_jaw_mid_clearance_mm=mean([h[s] for h, s in zip(heights, stops)]),
        grasp_jaw_gap_mm=gap, container_length_mm=length, container_width_mm=width, container_wall_height_mm=wall,
        container_over_opening_min_clearance_mm=low)
    out = {k: round(float(v), 2) for k, v in out.items()}
    pitch = mean([camera.gripper_pitch(d["states"][s:s + 1])[0] for d, s in zip(demos, stops)])
    out.update(grasp_jaw_reading=round(reading, 3), grasp_hold_squeeze_units=round(squeeze, 3),
               grasp_pitch_rad=round(pitch, 6), closing_band_height_frame="jaw_midpoint")
    return out


# --- appearance --------------------------------------------------------------------------------------------------

def hold(demos):
    """The position of the grasped object in the wrist image, as read by fcpg/v21_sam3_finder.demo_hold_reference: per
    demonstration its mean centre, in the original camera image (168 x 224; the letterbox adds a bar of 28 above it)."""
    from fcpg.v21_object_finder import geometry
    report = {}
    for k, demo in enumerate(demos):
        found = [geometry(outline) for outline in demo["cells"]["wrist", "fish"][demo["held"]]]
        centres = [g["centre_px"] for g in found if g["found"]]
        if not centres:
            raise ValueError("the held thing is in no wrist picture")
        x, y = np.mean(centres, axis=0)
        report[str(k)] = dict(reference_px=[float(x), float(y) - 28.0], picture_hw=[168, 224])
    return report


def appearance(demos, encode, finder):
    """-> (the four mean features, the four detection thresholds, how these were obtained). encode: images -> DINOv3
    patch features; finder: the object localization network."""
    import torch
    from fcpg.v21_object_finder import demonstrated_presence_threshold, reference
    features = {v: np.concatenate([encode(d["pictures"][v]) for d in demos]) for v in ("wrist", "column")}
    when = dict(fish_reference=np.concatenate([d["held"] for d in demos]),
                column_reference=np.concatenate([d["before"] for d in demos]))
    vectors, seen_from, notes = {}, {}, {}
    for role, view, name in ROLES:
        patches = np.concatenate([d["patches"][view, name] for d in demos])
        shown = patches.reshape(len(patches), -1).sum(1) > 0
        use = shown & when.get(role, True)
        vectors[role] = reference(features[view][use], patches[use]) if use.any() else None
        if vectors[role] is None:
            raise ValueError(f"the demonstrations do not show the {role.replace('_', ' ')}")
        device = next(finder.parameters()).device
        ref = torch.from_numpy(vectors[role])[None].to(device)
        with torch.inference_mode():
            scores = np.concatenate([
                finder.forward_full(x, ref.expand(len(x), -1))["presence_logit"].float().cpu().numpy()
                for x in torch.from_numpy(np.float32(features[view])).to(device).split(32)])
        notes[role] = demonstrated_presence_threshold(scores[shown], scores[~shown])
        seen_from[role] = notes[role]["threshold"]
    return vectors, seen_from, notes


def learn(system, scenes, path):
    """Two demonstrations, the first of `scenes` ((scene, seed) pairs) that succeed at the first attempt and can be
    measured together -> the reference file `path`, for System.use_references. NoDemonstration: there were fewer than
    two."""
    from fcpg import v21_object_finder as finders
    finder, demos, tried, why = None, [], [], ""
    for scene, seed in scenes:
        demo = demonstrate(scene, seed)
        tried.append(dict(seed=int(seed), used=False))
        if demo is None:
            continue
        for k, before in demos:                 # in one of them the object may occlude the container
            try:
                finder = finder or finders.load(system.R.model_files.FINDER, system.owner.device)[0].eval()
                looks = appearance([before, demo], system.owner.model_tokens.encode, finder)
                pair = [dict(t, used=i in (k, len(tried) - 1)) for i, t in enumerate(tried)]
                return write(system, [before, demo], pair, looks, path)
            except ValueError as error:
                why = f"; the last two: {error}"
        demos.append((len(tried) - 1, demo))
    raise NoDemonstration(f"{len(demos)} clean demonstrations in {len(tried)} tries{why}")


def write(system, demos, tried, looks, path):
    """The reference file `path` of two demonstrations and their appearance()."""
    from fcpg import v21_object_finder as finders
    files, (vectors, seen_from, notes) = system.R.model_files, looks
    geometry = measure(demos, system.R.cem.load_column_camera(files.ARM_AND_TABLE),
                       [system.external_cameras(d["pictures"]["column"], d["states"]) for d in demos],
                       system.owner.clearance, WristCamera(system.owner.io.robot.env))
    notes["finder_sha256"] = hashlib.sha256(Path(files.FINDER).read_bytes()).hexdigest()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(part, schema=finders.REFERENCE_SCHEMA_V6, encoder=system.owner.model_tokens.encoder,
             provenance=json.dumps(dict(source="sim/demonstrations.py", tries=tried)),
             task_geometry=json.dumps(geometry), presence_threshold_meta=json.dumps(notes),
             report=json.dumps(hold(demos)), **vectors,
             **{finders.PRESENCE_THRESHOLD_KEYS[role]: np.float32(v) for role, v in seen_from.items()},
             **{k: np.float32(geometry[k]) for k in finders.TASK_GEOMETRY_V5_KEYS})
    os.replace(part, path)
    finders.load_references(path, require_v6=True)           # as it is read by the system
