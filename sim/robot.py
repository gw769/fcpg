"""The simulated arm and cameras below the robot code.

The physics follows the clock given to the robot (sim/clock.py; without one, that of the computer): every read, write
and image capture first advances the simulation to the time elapsed since the start, so that the waits and deadlines of
the robot code move the simulated servos as they move the real ones; while the code computes, the arm keeps tracking its
last goal. Joint readings are quantized to servo ticks, as those of the encoders; images are 640 x 480 RGB after JPEG
compression (the cameras deliver compressed frames).
"""
from __future__ import annotations

import io
import threading
import time

import numpy as np
from PIL import Image

from .env import SimEnv


class SimRobot:
    def __init__(self, scene, home_units, *, jpeg_quality=85, settle_s=0.6, clock=time.monotonic):
        self.env = SimEnv(scene)
        self.env.reset(home_units, settle_s=settle_s)
        self.lock = threading.RLock()
        self.jpeg_quality = jpeg_quality
        self.clock = clock
        self.t0 = clock() - self.env.data.time
        self.goal = np.asarray(home_units, dtype=np.float64).copy()

    def _sync(self):
        target = self.clock() - self.t0
        dt = target - self.env.data.time
        if dt > 0:
            self.env.advance(dt)

    def read_q(self):
        with self.lock:
            self._sync()
            q = self.env.readback()
            # quantize to whole encoder ticks (4096 per turn) as the bus reports
            span = np.append(self.env.tick_hi - self.env.tick_lo, 4096.0 * (self.env.ranges[5, 1] - self.env.ranges[5, 0])
                             / (2 * np.pi))
            per_unit = span / np.array([200.0] * 5 + [100.0])
            return (np.round(q * per_unit) / per_unit).astype(np.float32)

    def set_goal(self, q6):
        with self.lock:
            self._sync()
            self.goal = np.asarray(q6, dtype=np.float64).copy()
            self.env.set_goal(self.goal)

    def freeze(self):
        """Goal := present position (the servo hold used by the robot code)."""
        with self.lock:
            self._sync()
            q = self.env.readback()
            self.goal = q.copy()
            self.env.set_goal(q)
            return q

    def render(self, view):
        with self.lock:
            self._sync()
            rgb = self.env.render(view)
        if self.jpeg_quality:
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=self.jpeg_quality)
            rgb = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        return rgb

    def truth(self):
        """Ground truth, for the success criterion only (never a model input)."""
        with self.lock:
            self._sync()
            fish, _ = self.env.pose("fish")
            return dict(time=float(self.env.data.time), fish=fish.tolist(),
                        fish_in_box=bool(self.env.inside("fish", "box")),
                        pads=list(self.env.pad_contacts("fish")), q=self.env.readback().tolist())

    def close(self):
        self.env.close()
