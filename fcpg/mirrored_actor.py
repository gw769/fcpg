"""Mirrored inference of the Actor while the container is to the right of the arm.

In both demonstrations the container is to the left of the arm, and so it is in all rows generated from them by
transforming the positions. The Actor learned there when to close and when to open the gripper, partly as a function of
the joint positions: with a container on the right, it held an object above it without releasing it (3 of 43 trials;
none of about 580 with the container on the left).

The arm is nearly symmetric. With the container on the right, the Actor therefore receives the mirrored scene, as in
half of its Archive training rows (fcpg/v21_mirror.py): the joint positions and their history, the images on their patch
grid, the mask features and the target. Its output is mirrored back. With the container on the left nothing changes. The
world model, the object localization and the planner always use the actual scene.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .v21_encoder import GRID
from .v21_mirror import CUE_SIGN

JOINT_SIGN = (-1., 1., 1., 1., -1., 1.)             # shoulder pan and wrist roll
TARGET_SIGN = (1., -1., 1., 1., 1., 1., -1., 1.)    # fcpg/v21_target_token.py: rotation and sine of the doubled angle
ROLL_CENTRE = -103.                                 # twice the roll at which the wrist camera is level, as in training


class Mirror:
    """Reflection of the Actor's inputs about the forward axis of the arm. It is an involution: applied twice, it
    returns the original."""

    def __init__(self, to_hinges):
        """to_hinges: the joint calibration of the external camera file, units [n, 6] -> angles (rad), per joint."""
        zero, one = np.asarray(to_hinges(np.stack((np.zeros(6), np.ones(6)))), np.float64)
        self.shift = (float(-2. * zero[0] / (one[0] - zero[0])), 0., 0., 0., ROLL_CENTRE, 0.)

    def joints(self, values):
        """[..., 6] joint positions; for commands the inverse is the same function."""
        return values * values.new_tensor(JOINT_SIGN) + values.new_tensor(self.shift)

    @staticmethod
    def cue(value):
        """[..., 8] of fcpg/v21_object_relative.py (torch, numpy or None)."""
        if value is None or isinstance(value, np.ndarray):
            return None if value is None else value * np.asarray(CUE_SIGN)
        return value * value.new_tensor(CUE_SIGN)

    def state(self, state):
        """The mirrored inputs of the Actor. The output of the reader is left unchanged: observe() computes it again."""
        memory, history = state.memory, state.history
        grid = memory.features.unflatten(3, (GRID, GRID)).flip(4).flatten(3, 4)
        target = state.place_goal
        return replace(
            state, q=self.joints(state.q), q_error=state.q_error * state.q_error.new_tensor(JOINT_SIGN), pictures=None,
            memory=replace(memory, features=grid, q_at_image=self.joints(memory.q_at_image)),
            history=replace(history, commands_position=self.joints(history.commands_position),
                            readbacks_position=self.joints(history.readbacks_position)),
            object_relative=self.cue(state.object_relative), place_relative=self.cue(state.place_relative),
            place_goal=None if target is None else target * target.new_tensor(TARGET_SIGN))
