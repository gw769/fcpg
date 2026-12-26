"""The Actor's target input, second layout: where the jaws have to go next, measured from where they are.

Eight numbers: [1 when there is a target, turn about the pan axis, reach (0.1 m), 1 while the target is the fish, jaw height
above the target height (0.1 m), cos 2d, sin 2d, 0]. The target is the fish until the grip latch holds it, then the box, then
nothing once it is let go. d is how far the line between the fingertips is turned from the way the demonstrations took
hold of the fish; it counts double, as a line has no direction.

The places come from the pictures alone: the fish from the column finder's outline (its last place while the camera does
not see it), its direction from the wrist finder's outline first, the box from the planner's fit of the column picture.
The two target heights are the demonstrations'. fcpg/v21_place_goal.py is the first layout, which the robot service gives.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .v21_alignment_cem import fish_on_table, knows_middle, length_bounds_m, object_grasp_height_m
from .v21_place_goal import UNIT_M, LivePlaceGoal

LAYOUT = 'v2'


def target_reference(model_root):
    """The heights and the grasp angle a model learned its target input with (config.json), or None for a model with the
    first layout."""
    config = json.loads((Path(model_root) / 'config.json').read_text(encoding='utf-8'))
    layout = config.get('target_layout')
    if layout in (None, 'v1'):
        return None
    if layout != LAYOUT or not isinstance(config.get('target_reference'), dict):
        raise ValueError(f'unknown target layout {layout!r}, or no target_reference in config.json')
    return config['target_reference']


class TargetToken:
    def __init__(self, column_camera, reference):
        live = LivePlaceGoal.from_column_camera(column_camera, unclipped_jaw=True)
        self.frame, self.camera, self.pan_scale = live.frame, live.camera, live.pan_scale
        self.height_m = {kind: float(reference[f'{kind}_height_m']) for kind in ('fish', 'box')}
        self.grasp_rad = math.radians(float(reference['grasp_jaw_to_fish_axis_deg']))
        self.reset()

    def reset(self):
        """A new trial, from HOME."""
        self.fish_xy, self.fish_direction, self.fish_whole, self.released = None, None, False, False
        self.last = dict(target_token=[0.] * 8, target_kind='none')

    def note(self, record):
        """After a plan: keep the input it was made with in its record, and the grip latch's release."""
        record.update(self.last)
        self.released = self.released or (record.get('grip_latch') or {}).get('event') == 'release'

    def read(self, adapter, targets, q):
        """The input at the joints q [6]: from the finders' records of this exposure (targets) and what the planner
        (fcpg/v21_alignment_cem.AlignmentCEMAdapter) knows of the box and the grip."""
        q = np.asarray(q, np.float64).reshape(6)
        fish = self._fish(adapter, targets)
        if fish is not None and (fish['whole'] or not self.fish_whole):     # a part of the outline never replaces a whole one
            self.fish_xy = np.asarray(fish['point'], np.float64)[:2]
        if fish is not None and fish['whole']:
            self.fish_whole, self.fish_direction = True, np.asarray(fish['direction'], np.float64)
        seen_from_wrist = adapter._wrist_fish_axis(
            q, col_point=adapter._column_fish_point() if fish is None else fish['point'])

        out, kind = np.zeros(8, np.float32), 'none'
        if not self.released and adapter.latch is not None and adapter.latch.holding:
            solid = adapter.planner.box_solid
            kind, xy = ('none', None) if solid is None else ('box', np.asarray(solid.centre, np.float64)[:2])
        elif not self.released:
            kind, xy = ('none', None) if self.fish_xy is None else ('fish', self.fish_xy)
            direction = self.fish_direction if xy is not None else None
            if seen_from_wrist is not None:
                direction = seen_from_wrist['direction']
            if xy is not None and adapter.any_way():
                out[5:7] = 1., 0.                               # the jaws are right whichever way they are turned
            elif direction is not None:
                line = self.camera.jaw_line(q[None])[0]
                turned = 2. * (math.atan2(line[1], line[0]) - math.atan2(direction[1], direction[0]) - self.grasp_rad)
                out[5:7] = math.cos(turned), math.sin(turned)
        if kind != 'none':
            jaws = self.camera.jaw(q[None])[0]
            out[:3] = self.frame.goal_vectors(jaws, np.r_[xy, self.height_m[kind]])[:3]
            out[1] = (math.pi if out[1] <= -math.pi else out[1]) * self.pan_scale
            out[3], out[4] = kind == 'fish', (jaws[2] - self.height_m[kind]) / UNIT_M
        self.last = dict(target_token=out.tolist(), target_kind=kind)
        return out

    @staticmethod
    def _fish(adapter, targets):
        """The fish on the table from this exposure's column record, whole when its length agrees with the demonstrated
        one (as the planner's own test)."""
        record = ((targets.get('targets') or {}).get('pickup') or {}).get('column') or {}
        if record.get('view_source') != 'current_observation':
            return None
        geometry = adapter.task_geometry
        shortest, longest = length_bounds_m(geometry)
        fish = fish_on_table(adapter.column_camera, record, max_length_m=longest,
                             height_m=object_grasp_height_m(geometry)[0], middle=knows_middle(geometry))
        return None if fish is None else dict(fish, whole=bool(fish['length_m'] >= shortest))
