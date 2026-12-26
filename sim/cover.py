"""Something covers the lens of a camera, or of both, during a trial: from then on its pictures are dark and flat.

Nothing tells the system. It finds the cover in the picture itself (fcpg/v21_lens_cover.py) and counts no such picture
as seen; what it saw before stays in its memory. The cover comes after the first block, or, with start_mm, when the open,
empty jaws are within start_mm of the thing to pick up (the simulation's truth, as the judge reads it). It stays to the
end of the trial, or for `seconds` of the robot's time.
(sim/blackout.py is another test: the wrist camera is gone, and its remembered pictures are erased as well.)
"""
from __future__ import annotations

import numpy as np

CAMERAS = dict(wrist=("wrist",), external=("column",), both=("wrist", "column"))
DARK = 8                                        # the grey value under the cover


class Cover:
    def __init__(self, owner, cameras, start_mm=None, seconds=None):
        self.owner, self.cameras = owner, CAMERAS[cameras]
        self.start_mm = None if start_mm is None else float(start_mm)
        self.seconds = None if seconds is None else float(seconds)
        self.reset()

    def reset(self):
        self.since = None

    def before_capture(self):
        """Every picture taken after a block is one after the cover may have come."""
        if self.since is None and self.owner.runtime.executing and self._near():
            self.since = self.owner.io.clock()

    def _near(self):
        if self.start_mm is None:
            return True
        robot = self.owner.io.robot
        truth = robot.truth()
        away_mm = np.linalg.norm(robot.env.tcp()[0] - np.asarray(truth["fish"])) * 1000.
        empty = truth["q"][5] >= self.owner.shim.c4.open_grip and not all(truth["pads"])
        return bool(empty and away_mm < self.start_mm)

    def hides(self, view):
        return (self.since is not None and view in self.cameras
                and (self.seconds is None or self.owner.io.clock() - self.since < self.seconds))

    def picture(self, raw):
        return np.full_like(raw, DARK)
