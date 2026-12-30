"""Occlusion of one or both cameras during a trial: from its onset on, the images of an occluded camera are dark and
nearly uniform.

The system is not notified. It detects the occlusion in the image itself (fcpg/v21_lens_cover.py) and does not count
such an image as an observation; images stored before the onset remain in memory. The onset is after the first action
segment (early onset) or, with start_mm, when the open, empty gripper is within start_mm of the target object (late
onset; determined from the ground truth of the simulation, as the success criterion). The occlusion lasts to the end of
the trial, or for `seconds` of robot time.
(sim/blackout.py is a different condition: the wrist camera fails, and its stored images are cleared as well.)
"""
from __future__ import annotations

import numpy as np

CAMERAS = dict(wrist=("wrist",), external=("column",), both=("wrist", "column"))
DARK = 8                                        # grey value of an occluded image


class Cover:
    def __init__(self, owner, cameras, start_mm=None, seconds=None):
        self.owner, self.cameras = owner, CAMERAS[cameras]
        self.start_mm = None if start_mm is None else float(start_mm)
        self.seconds = None if seconds is None else float(seconds)
        self.reset()

    def reset(self):
        self.since = None

    def before_capture(self):
        """The onset may have occurred before any image that is captured after an action segment."""
        if self.since is None and self.owner.runtime.executing and self._near():
            self.since = self.owner.io.clock()

    def _near(self):
        if self.start_mm is None:
            return True
        robot = self.owner.io.robot
        truth = robot.truth()
        away_mm = np.linalg.norm(robot.env.tcp()[0] - np.asarray(truth["fish"])) * 1000.
        empty = truth["q"][5] >= self.owner.localizer.c4.open_grip and not all(truth["pads"])
        return bool(empty and away_mm < self.start_mm)

    def hides(self, view):
        return (self.since is not None and view in self.cameras
                and (self.seconds is None or self.owner.io.clock() - self.since < self.seconds))

    def picture(self, raw):
        return np.full_like(raw, DARK)
