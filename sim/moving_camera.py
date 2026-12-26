"""The external camera does not stay where it is: during a trial it suddenly stands somewhere else, again and again.

Nothing tells the system. The first move comes after the first block, the next ones every `seconds` of the robot's time.
Each time the camera goes anywhere left, right or in front of the arm, as in the exam's groups with the camera anywhere
(sim/exam.py), to a place from which it sees the thing and the container.
"""
from __future__ import annotations

import numpy as np

from .exam import _in_picture, anywhere_column
from .realcams import column_from_calibration


class MovingCamera:
    def __init__(self, owner, seconds):
        self.owner, self.seconds = owner, float(seconds)
        self.reset(0)

    def reset(self, seed):
        self.rng, self.moves, self.next = np.random.default_rng([20261226, int(seed)]), 0, None

    def before_capture(self):
        """Every picture taken after a block is one after the camera may have moved."""
        now = self.owner.io.clock()
        if self.owner.runtime.executing and (self.next is None or now >= self.next):
            env = self.owner.io.robot.env
            env.place_camera("column", self._elsewhere(env))
            self.next, self.moves = now + self.seconds, self.moves + 1

    def _elsewhere(self, env):
        (thing, _), (container, turn) = env.pose("fish"), env.pose("box")
        hx, hy = env.things["box"]["spec"]["inner"]
        must_see = [thing] + [container + turn @ [sx * hx, sy * hy, 0.] for sx in (-1, 1) for sy in (-1, 1)]
        while True:
            column, _ = anywhere_column(self.rng, column_from_calibration())
            if _in_picture(column, must_see, margin=25):
                return column
