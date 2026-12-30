"""Specification of an unseen object and container by two demonstrations in the simulator: two episodes of the scripted
expert (sim/teacher.py) and the reference file measured from them by fcpg/demonstrated_references.py (the one of the fish and
the box is models/object-finder-references.npz). No network is trained. The masks are rendered by the simulator;
ground-truth positions and dimensions are not used.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from fcpg import demonstrated_references as measured

from . import record, tasks
from .env import SimEnv
from .teacher import PHASES
from .wrist_camera import WristCamera

PARTS = (("idle", "reach", "descend", "retry"), ("close", "lift"), ("carry", "lower"),
         ("release", "retreat", "home", "hold"))


class NoDemonstration(RuntimeError):
    """The scripted expert did not produce two successful demonstrations with these objects, or none that can be
    measured."""


def _frames(phases):
    return measured.spread([[t for t, p in enumerate(phases) if PHASES[p] in names] for names in PARTS])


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
                looks = measured.appearance([before, demo], system.owner.model_tokens.encode, finder)
                pair = [dict(t, used=i in (k, len(tried) - 1)) for i, t in enumerate(tried)]
                return write(system, [before, demo], pair, looks, path)
            except ValueError as error:
                why = f"; the last two: {error}"
        demos.append((len(tried) - 1, demo))
    raise NoDemonstration(f"{len(demos)} clean demonstrations in {len(tried)} tries{why}")


def write(system, demos, tried, looks, path):
    """The reference file `path` of two demonstrations and their appearance()."""
    files = system.R.model_files
    geometry = measured.measure(demos, system.R.cem.load_column_camera(files.ARM_AND_TABLE),
                                [system.external_cameras(d["pictures"]["column"], d["states"]) for d in demos],
                                system.owner.clearance, WristCamera(system.owner.io.robot.env))
    measured.write(path, demos, looks, geometry, encoder=system.owner.model_tokens.encoder, finder_path=files.FINDER,
                   provenance=dict(source="sim/demonstrations.py", tries=tried))
