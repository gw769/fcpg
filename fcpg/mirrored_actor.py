"""The Actor asked in the mirror while the container stands on the arm's right.

In both demonstrations the container stands on the arm's left, and so it does in all rows made from them by moving the
places. There the Actor learned when to shut the jaws and when to open them, and in part it learned that by the joints:
with a container on the right it held a thing over it and never let go (3 of 43 trials; none of about 580 on the left).

The arm is as good as symmetric. So with the container on the right the Actor gets the whole scene left to right, the way
one in two of its Archive training rows was mirrored (fcpg/v21_mirror.py): the joints and their history, the pictures on
their grid of patches, the cues and the target. Its answer is mirrored back. With the container on the left nothing
changes. The world model, the finders and the planner always go by the scene as it is.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .v21_encoder import GRID
from .v21_mirror import CUE_SIGN

JOINT_SIGN = (-1., 1., 1., 1., -1., 1.)             # shoulder pan and wrist roll
TARGET_SIGN = (1., -1., 1., 1., 1., 1., -1., 1.)    # fcpg/v21_target_token.py: the turn and the sine of twice the angle
ROLL_CENTRE = -103.                                 # twice the roll that holds the wrist camera level, as in training


class Mirror:
    """What a mirror along the arm's forward axis shows of what the Actor reads. Twice is once too often: it gives back
    what was there."""

    def __init__(self, to_hinges):
        """to_hinges: the external camera's calibration of the joints, units [n, 6] -> angles (rad), joint by joint."""
        zero, one = np.asarray(to_hinges(np.stack((np.zeros(6), np.ones(6)))), np.float64)
        self.shift = (float(-2. * zero[0] / (one[0] - zero[0])), 0., 0., 0., ROLL_CENTRE, 0.)

    def joints(self, values):
        """[..., 6] joint positions; for commands the way back is the same."""
        return values * values.new_tensor(JOINT_SIGN) + values.new_tensor(self.shift)

    @staticmethod
    def cue(value):
        """[..., 8] of fcpg/v21_object_relative.py (torch, numpy or None)."""
        if value is None or isinstance(value, np.ndarray):
            return None if value is None else value * np.asarray(CUE_SIGN)
        return value * value.new_tensor(CUE_SIGN)

    def state(self, state):
        """The Actor's inputs in the mirror. What the reader made of the pictures stays as it was: observe() makes it anew."""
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
