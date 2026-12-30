"""The target input of the Actor, second layout: the next target position relative to the current gripper position.

Eight numbers: [1 if there is a target, rotation about the pan axis, reach (0.1 m), 1 while the target is the fish,
gripper height above the target height (0.1 m), cos 2d, sin 2d, 0]. The target is the fish until the grasp latch holds
it, then the box, and none after the release. d is the angle between the line through the fingertips and the grasp
direction of the demonstrations relative to the fish; it is doubled because a line has no sign.

The positions are obtained from the images alone: the fish from the mask in the external image (its last position while
the camera does not see it), its orientation primarily from the mask in the wrist image, the box from the planner's fit
to the external image. The two target heights are those of the demonstrations. fcpg/v21_place_goal.py is the first
layout, used by the robot service.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .v21_alignment_cem import (fish_on_table, knows_middle, length_bounds_m, object_grasp_height_m,
                                with_confirmed)
from .v21_place_goal import UNIT_M, LivePlaceGoal

LAYOUT = 'v2'
TRAINING_TABLE_M = -0.0305               # the table in the base frame of the training data, to which the heights refer


def target_reference(model_root):
    """The heights and the grasp angle with which the target input of a model was trained (config.json), or None for a
    model with the first layout."""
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
        raised = self.camera.table_z - TRAINING_TABLE_M
        self.height_m = {kind: float(reference[f'{kind}_height_m']) + raised for kind in ('fish', 'box')}
        self.grasp_rad = math.radians(float(reference['grasp_jaw_to_fish_axis_deg']))
        self.reset()

    def reset(self):
        """A new trial, from HOME."""
        self.fish_xy, self.fish_direction, self.fish_whole, self.released = None, None, False, False
        self.last = dict(target_token=[0.] * 8, target_kind='none')

    def note(self, record):
        """After a planning step: store the input used in its record, and the release reported by the grasp latch."""
        record.update(self.last)
        self.released = self.released or (record.get('grip_latch') or {}).get('event') == 'release'

    def read(self, adapter, targets, q):
        """The input at the joints q [6]: from the localization results of this exposure (targets) and the planner's
        knowledge (fcpg/v21_alignment_cem.AlignmentCEMAdapter) of the box and the grasp."""
        q = np.asarray(q, np.float64).reshape(6)
        fish = self._fish(adapter, with_confirmed(targets) if self.fish_xy is None else targets)
        if fish is not None and (fish['whole'] or not self.fish_whole):   # a partial mask never replaces a complete one
            self.fish_xy = np.asarray(fish['point'], np.float64)[:2]
            self.fish_whole, self.fish_direction = fish['whole'], np.asarray(fish['direction'], np.float64)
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
                out[5:7] = 1., 0.                               # any orientation of the gripper is valid
            elif direction is not None:
                line = self.camera.jaw_line(q[None])[0]
                if np.isfinite(line).all():                     # undefined with one finger above the other
                    turned = 2. * (math.atan2(line[1], line[0]) - math.atan2(direction[1], direction[0]) - self.grasp_rad)
                    out[5:7] = math.cos(turned), math.sin(turned)
        if kind != 'none':
            jaws = self.camera.jaw(q[None])[0]
            out[:3] = self.frame.goal_vectors(jaws, np.r_[xy, self.height_m[kind]])[:3]
            out[1] = (math.pi if out[1] <= -math.pi else out[1]) * self.pan_scale
            out[3], out[4] = kind == 'fish', (jaws[2] - self.height_m[kind]) / UNIT_M
        self.last = dict(target_token=out.tolist(), target_kind=kind)
        return out

    def _fish(self, adapter, targets):
        """The fish on the table from the external image of this exposure; complete if its length agrees with that of
        the demonstrations, and before anything is known up to twice that length (as in the planner's own test)."""
        record = ((targets.get('targets') or {}).get('pickup') or {}).get('column') or {}
        if record.get('view_source') != 'current_observation':
            return None
        geometry = adapter.task_geometry
        shortest, longest = length_bounds_m(geometry)
        fish = fish_on_table(adapter.column_camera, record,
                             max_length_m=2. * longest if self.fish_xy is None else longest,
                             height_m=object_grasp_height_m(geometry)[0], middle=knows_middle(geometry))
        return None if fish is None else dict(fish, whole=bool(shortest <= fish['length_m'] <= longest))
