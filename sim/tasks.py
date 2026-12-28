"""The scenes of the fish task: the red toy fish, the paper box and the blue tube on our light wooden table.

Poses are given in the robot base frame (metres; x forward from the base, y to the robot's left, yaw of the fish's head
direction). The box stands as on the table of our robot: to the right of the fish in the external image.
"""
from __future__ import annotations

import math

import numpy as np

from . import objects
from .scene import COLUMN_DEFAULT, TABLE_Z, default_light

# HOME as the robot service drives it in the trials, LeRobot normalized units
HOME = np.array([0.14450867, -97.94153595, 98.22537994, 62.08053589, -51.37662506, 31.34034157])

# Object poses in the robot trials (forward kinematics with the robot's calibration): the box to the robot's left
# near the base, the fish grasped at site (0.27, 0.075). Demonstrations 0, 1 and 3 lay the fish at the placements below.
BOX_POS = (0.16, 0.22)
BOX_YAW = 0.0
TUBE_POS = (0.32, -0.06)
TUBE_YAW = 1.2

# Both training demonstrations: the fish lying on its belly with its head to the right in the external image
# (towards the box), at the same place; the held-out demonstration: head towards the arm, elsewhere.
DEMO_PLACEMENT = dict(x=0.256, y=-0.114, yaw=math.radians(103))      # demos 0 and 1: head towards the box
HELD_OUT_PLACEMENT = dict(x=0.273, y=-0.056, yaw=math.radians(174))  # demo 3: head towards the arm

FISH_REGION_X = (0.17, 0.30)
FISH_REGION_Y = (-0.17, 0.0)


def fish_scene(placement, *, box=None, tube=True, table="wood_robot.png", light=None, column=None, extra_things=(),
               backdrop=None, thing=None, container=None):
    """box: dict(x, y, yaw) of the paper box (default: its position in the robot trials). thing, container: other
    objects (sim/objects.py) in place of the fish and the paper box; in the scene they keep the names "fish" and
    "box"."""
    box = dict(x=BOX_POS[0], y=BOX_POS[1], yaw=BOX_YAW) if box is None else box
    things = [dict(name="fish", role="target", spec=thing or objects.fish(),
                   pos=[placement["x"], placement["y"], TABLE_Z + 0.001], yaw=float(placement["yaw"]), free=True,
                   density=600 if thing else 900),
              dict(name="box", role="container", spec=container or objects.paper_box(),
                   pos=[box["x"], box["y"], TABLE_Z], yaw=float(box["yaw"]), free=False)]
    if tube:
        things.append(dict(name="tube", role="distractor", spec=objects.blue_tube(),
                           pos=[TUBE_POS[0], TUBE_POS[1], TABLE_Z + 0.001], yaw=TUBE_YAW, free=True, density=600))
    things.extend(extra_things)
    return dict(table=dict(texture=table, texrepeat=[1.6, 1.2], reflectance=0.03),
                backdrop=backdrop or dict(texture=None, rgb=[0.62, 0.63, 0.66], floor_rgb=[0.36, 0.34, 0.33]),
                light=light or default_light(), column=column or dict(COLUMN_DEFAULT),
                things=things, task="pick up the red fish and put it in the box")


def random_fish_placement(rng, region_x=FISH_REGION_X, region_y=FISH_REGION_Y, tube=TUBE_POS):
    """Any position in the region with any heading, at least 7 cm from the outer wall of the box and 10 cm from the
    tube."""
    box = objects.paper_box()
    hx, hy = box["inner"][0] + 0.004 + 0.07, box["inner"][1] + 0.004 + 0.07
    for _ in range(500):
        x = float(rng.uniform(*region_x))
        y = float(rng.uniform(*region_y))
        if abs(x - BOX_POS[0]) < hx and abs(y - BOX_POS[1]) < hy:
            continue
        if tube is not None and math.hypot(x - tube[0], y - tube[1]) < 0.10:
            continue
        return dict(x=x, y=y, yaw=float(rng.uniform(-math.pi, math.pi)))
    raise RuntimeError("no fish placement found")
