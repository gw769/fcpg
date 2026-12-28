"""Scripted expert with access to the ground-truth object poses (privileged information), used only to generate
demonstrations.

Closed loop: every phase starts from the current object pose; when the lift reveals a failed grasp, the expert opens the
gripper, retreats upwards and tries again (at most twice), so that the data contain failures and corrections. Every
episode draws a style (speed, approach height, tilt, aiming noise, pauses, gripper opening, release height, return to
HOME), so that the same motion is executed in different ways.

run() is a generator of (command [6, LeRobot units], phase) at 30 Hz; the caller advances the physics in between, so
that the expert always acts on the newest state.

The gripper of the SO-101 has one fixed jaw. The gripperframe site lies on the inner face of the fixed jaw (its z axis
points to the moving jaw), so the expert places the fixed jaw beside the object (half the width of the object plus a few
millimetres from its centre) and closes the moving jaw onto it.
"""
from __future__ import annotations

import math

import numpy as np

from .ik import IK, solve_down
from .scene import TABLE_Z
from .so101 import TIP_BEYOND_SITE

PHASES = ("idle", "reach", "descend", "close", "lift", "retry", "carry", "lower", "release", "retreat", "home", "hold")
FPS = 30
TILTS = tuple(round(t, 2) for t in np.arange(-0.5, 1.01, 0.1))     # tool lean from vertical, outwards positive


def min_jerk(n):
    s = np.linspace(0.0, 1.0, n + 1)[1:]
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


class Teacher:
    def __init__(self, env, rng, target, container=None, home_units=None, style=None):
        self.env, self.rng = env, rng
        self.target, self.container = target, container
        self.spec = env.things[target]["spec"]
        self.ik = IK(env.model, env.qadr, env.dadr, env.ranges, env.site)
        self.home = np.asarray(home_units if home_units is not None else env.readback(), dtype=float)
        u = lambda a, b: float(rng.uniform(a, b))  # noqa: E731
        self.p = dict(speed=u(0.10, 0.24), joint_speed=u(0.9, 1.8), approach=u(0.05, 0.10), lift=u(0.06, 0.12),
                      release=u(0.015, 0.045), aim_xy=u(0.0, 0.006), aim_yaw=u(0.0, 0.15), tilt=u(0.0, 0.4),
                      pause_p=u(0.0, 0.3), open=u(45.0, 70.0), close_s=u(0.45, 0.9), idle_s=u(0.2, 1.6),
                      return_home=bool(rng.uniform() < 0.5), grasp_depth=u(0.4, 0.6), side_gap=u(0.002, 0.007))
        if style:
            self.p.update(style)
        self.cmd = self.home.copy()
        self.failure = None
        self.retries = 0
        self.grasp_tilt = None

    # --- helpers ---------------------------------------------------------------------------------------------
    def _q5(self):
        return self.env.to_radians(self.cmd)[:5]

    def _units(self, q5, grip_units):
        r = self.env.to_radians(self.cmd)
        r[:5] = q5
        u = self.env.to_units(r)
        u[5] = grip_units
        return u

    def _hold(self, seconds, phase):
        for _ in range(max(1, int(round(seconds * FPS)))):
            yield self.cmd.copy(), phase

    def _move_joints(self, q5, grip, phase, seconds=None):
        """Min-jerk joint-space move from the last command to q5 (radians), gripper ramped to grip (units)."""
        start = self.cmd.copy()
        end = self._units(q5, grip)
        if seconds is None:
            span = np.max(np.abs(self.env.to_radians(end)[:5] - self.env.to_radians(start)[:5]))
            seconds = max(0.5, span / self.p["joint_speed"])
        n = max(2, int(round(seconds * FPS)))
        for s in min_jerk(n):
            self.cmd = start + s * (end - start)
            yield self.cmd.copy(), phase
        if self.rng.uniform() < self.p["pause_p"]:
            yield from self._hold(float(self.rng.uniform(0.1, 0.5)), phase)

    def _line(self, pos_from, pos_to, closing_yaw, tilt, grip, phase, seconds=None):
        """Straight tool path with inverse kinematics at every frame: the closing direction is maintained, the tilt may
        change by up to 0.05 rad per frame where the arm cannot maintain it (at larger heights and distances the
        gripper is inclined further)."""
        dist = float(np.linalg.norm(np.asarray(pos_to) - np.asarray(pos_from)))
        if seconds is None:
            seconds = max(0.4, dist / self.p["speed"])
        n = max(2, int(round(seconds * FPS)))
        g0 = self.cmd[5]
        self.line_tilt = tilt
        for k, s in enumerate(min_jerk(n)):
            p = np.asarray(pos_from) + s * (np.asarray(pos_to) - np.asarray(pos_from))
            near = [self.line_tilt + d for d in (0.0, 0.05, -0.05) if -0.6 <= self.line_tilt + d <= 1.1]
            sol = solve_down(self.ik, p, closing_yaw, self._q5(), tilts=near, prefer_tilt=self.line_tilt)
            if sol[1] > 0.006 or sol[2] > 0.1:
                self.failure = f"ik:{phase}"
                return
            self.line_tilt = sol[3]
            self.cmd = self._units(sol[0], g0 + (k + 1) / n * (grip - g0))
            yield self.cmd.copy(), phase

    def _object(self):
        return self.env.pose(self.target)

    def _grasp_target(self):
        """Grasp centre (world frame, at the fingertip height), closing direction (yaw) and height of the object, with
        aiming noise."""
        pos, R = self._object()
        yaw_obj = math.atan2(R[1, 0], R[0, 0])
        off = self.spec.get("grasp_offset", (0.0, 0.0))
        p = pos + R @ np.array([off[0], off[1], 0.0])
        p[:2] += self.rng.normal(0, self.p["aim_xy"], 2)
        closing = yaw_obj + self.spec["grasp_axis"] + float(self.rng.normal(0, self.p["aim_yaw"]))
        h = self.spec["height"]
        # the pads run from 10 mm beyond the site to 41 mm before it: keep the fingertips 2-6 mm over the table
        # and the pads around the object's middle
        site_h = max(TIP_BEYOND_SITE + 0.002, h * self.p["grasp_depth"] - 0.006) + float(self.rng.uniform(0, 0.004))
        return np.array([p[0], p[1], TABLE_Z + site_h]), closing, h

    def _plan_grasp(self, centre, closing, above_height):
        """Fixed jaw beside the object: for both closing directions, the site goes to centre - zhat * (w/2 + gap),
        zhat the site z axis (towards the moving jaw). -> (q_above, above, grasp, tilt, yaw) or None."""
        best, best_key = None, None
        half = 0.5 * self.spec["grasp_width"] + self.p["side_gap"]
        for yaw in (closing, closing + math.pi):
            zhat = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            grasp = centre - half * zhat
            above = grasp + np.array([0.0, 0.0, above_height])
            sol = solve_down(self.ik, above, yaw, self._q5(), tilts=TILTS, prefer_tilt=self.p["tilt"])
            q, ep, er, tilt, yaw_sol = sol
            if abs(math.remainder(yaw_sol - yaw, 2 * math.pi)) > 1e-6:
                continue                          # solve_down flipped the jaws: the offset would be on the wrong side
            ok = ep < 0.006 and er < 0.08
            key = (not ok, abs(q[4] - self._q5()[4]))
            if best_key is None or key < best_key:
                best, best_key = (q, above, grasp, tilt, yaw, ok), key
        if best is None or not best[5]:
            return None
        return best[:5]

    def holding(self):
        fixed, moving = self.env.pad_contacts(self.target)
        pos, _ = self._object()
        lifted = pos[2] - (TABLE_Z) > 0.012
        return fixed and moving and lifted

    # --- the task --------------------------------------------------------------------------------------------
    def run(self):
        yield from self._hold(self.p["idle_s"], "idle")
        held = False
        for attempt in range(3):
            centre, closing, h = self._grasp_target()
            plan = self._plan_grasp(centre, closing, self.p["approach"] + h * 0.5)
            if plan is None:
                self.failure = "ik:reach"
                return
            q_above, above, target, tilt, yaw = plan
            yield from self._move_joints(q_above, self.p["open"], "reach" if attempt == 0 else "retry")
            yield from self._line(above, target, yaw, tilt, self.p["open"], "descend")
            if self.failure:
                return
            # close: command the gripper closed; the object stops it
            n = max(2, int(round(self.p["close_s"] * FPS)))
            g0 = self.cmd[5]
            for s in min_jerk(n):
                self.cmd[5] = g0 + s * (0.0 - g0)
                yield self.cmd.copy(), "close"
            yield from self._hold(0.2, "close")
            up = target + np.array([0, 0, self.p["lift"]])
            yield from self._line(target, up, yaw, tilt, 0.0, "lift")
            if self.failure:
                return
            if self.holding():
                held = True
                self.grasp_tilt = tilt
                break
            self.retries += 1
            g0 = self.cmd[5]
            for k in range(int(0.4 * FPS)):
                self.cmd[5] = g0 + (k + 1) / (0.4 * FPS) * (self.p["open"] - g0)
                yield self.cmd.copy(), "retry"
        if not held:
            self.failure = "not_held"
            yield from self._move_joints(self.env.to_radians(self.home)[:5], self.home[5], "home")
            return
        if self.container is None:          # lift task: hold the object, place it back at its initial position, release
            yield from self._hold(float(self.rng.uniform(0.5, 1.2)), "hold")
            pos_now = self.env.tcp()[0]
            down = np.array([pos_now[0], pos_now[1], target[2] + 0.006])
            yield from self._line(pos_now, down, yaw, tilt, 0.0, "lower")
        else:
            cpos, cR = self.env.pose(self.container)
            c = self.env.things[self.container]["spec"]
            drop = cpos + cR @ (np.array(self.rng.uniform(-0.2, 0.2, 2).tolist() + [0.0]) * np.array(
                [c["inner"][0], c["inner"][1], 0.0]))
            rim = cpos[2] + c["height"]
            # the held object hangs about a centimetre below the fingertips: carry it 2-5 cm over the rim, then lower
            # to 1.5-4.5 cm over the rim (or over the floor for low containers) and release
            carry_tip = rim + 0.02 + float(self.rng.uniform(0.0, 0.03))
            release_tip = max(cpos[2] + 0.004 + h * 0.5, rim) + self.p["release"]
            carry = np.array([drop[0], drop[1], max(carry_tip, release_tip + 0.01)])
            sol = solve_down(self.ik, carry, yaw, self._q5(), tilts=TILTS, prefer_tilt=max(tilt, 0.3), flip=True)
            if sol[1] > 0.006 or sol[2] > 0.08:
                self.failure = "ik:carry"
                return
            q_carry, _, _, tilt_c, yaw_c = sol
            yield from self._move_joints(q_carry, 0.0, "carry")
            low = np.array([drop[0], drop[1], release_tip])
            yield from self._line(self.ik.fk(self._q5())[0], low, yaw_c, tilt_c, 0.0, "lower")
            if self.failure:
                return
        g0 = self.cmd[5]
        n = int(round(float(self.rng.uniform(0.3, 0.6)) * FPS))
        for k in range(n):
            self.cmd[5] = g0 + (k + 1) / n * (self.p["open"] - g0)
            yield self.cmd.copy(), "release"
        yield from self._hold(float(self.rng.uniform(0.2, 0.5)), "release")
        pos_now = self.env.tcp()[0]
        q5_now = self._q5()
        _, R_now = self.ik.fk(q5_now)
        up = pos_now + np.array([0, 0, float(self.rng.uniform(0.05, 0.1))])
        yaw_now = math.atan2(R_now[1, 2], R_now[0, 2])
        tilt_now = math.acos(float(np.clip(-R_now[2, 0], -1, 1)))
        yield from self._line(pos_now, up, yaw_now, tilt_now, self.p["open"], "retreat")
        self.failure = None
        if self.p["return_home"]:
            yield from self._move_joints(self.env.to_radians(self.home)[:5], self.home[5], "home")
        yield from self._hold(float(self.rng.uniform(0.2, 0.6)), "hold")
