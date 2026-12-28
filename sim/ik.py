"""Inverse kinematics of the gripperframe site (the fingertip midpoint) for the scripted expert.

Damped least squares on position and orientation over the five arm joints, from MuJoCo's site Jacobian. The x axis of
the site runs along the fingers (the tool direction), and its z axis is the closing direction of the gripper.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np


def grasp_frame(tool, closing):
    """Rotation whose columns are the site axes: x = tool (unit), z = closing made perpendicular to it."""
    x = np.asarray(tool, dtype=float)
    x /= np.linalg.norm(x)
    z = np.asarray(closing, dtype=float)
    z = z - x * (x @ z)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return np.column_stack((x, y, z))


def down_frame(yaw_closing, tilt=0.0, azimuth=0.0):
    """Tool pointing down, tilted by `tilt` (rad) outwards along `azimuth` (the direction from the base), jaws closing
    along the horizontal direction `yaw_closing`."""
    tool = np.array([math.sin(tilt) * math.cos(azimuth), math.sin(tilt) * math.sin(azimuth), -math.cos(tilt)])
    closing = np.array([math.cos(yaw_closing), math.sin(yaw_closing), 0.0])
    return grasp_frame(tool, closing)


def _rot_error(R_target, R):
    q_t = np.zeros(4)
    q_c = np.zeros(4)
    mujoco.mju_mat2Quat(q_t, R_target.reshape(-1))
    mujoco.mju_mat2Quat(q_c, R.reshape(-1))
    q_cinv = np.array([q_c[0], -q_c[1], -q_c[2], -q_c[3]])
    q_e = np.zeros(4)
    mujoco.mju_mulQuat(q_e, q_t, q_cinv)
    if q_e[0] < 0:
        q_e = -q_e
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q_e, 1.0)
    return v


class IK:
    def __init__(self, model, qadr, dadr, ranges, site):
        self.m = model
        self.d = mujoco.MjData(model)
        self.qadr, self.dadr = qadr[:5], dadr[:5]
        self.lo, self.hi = ranges[:5, 0], ranges[:5, 1]
        self.site = site
        self.jp = np.zeros((3, model.nv))
        self.jr = np.zeros((3, model.nv))

    def fk(self, q5):
        self.d.qpos[self.qadr] = q5
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, pos, R_target, q0, *, rot_weight=0.25, free_closing=False, iters=200, tol_pos=1e-3,
              tol_rot=0.02, damping=1e-3):
        """-> (q5 radians, position error m, rotation error rad). free_closing: only the tool axis is constrained."""
        q = np.clip(np.asarray(q0, dtype=float).copy(), self.lo, self.hi)
        for _ in range(iters):
            self.d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            p = self.d.site_xpos[self.site]
            R = self.d.site_xmat[self.site].reshape(3, 3)
            ep = np.asarray(pos) - p
            if free_closing:
                er = np.cross(R[:, 0], R_target[:, 0])
            else:
                er = _rot_error(R_target, R)
            if np.linalg.norm(ep) < tol_pos and np.linalg.norm(er) < tol_rot:
                break
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.site)
            J = np.vstack((self.jp[:, self.dadr], rot_weight * self.jr[:, self.dadr]))
            e = np.concatenate((ep, rot_weight * er))
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
            step = np.max(np.abs(dq))
            if step > 0.2:
                dq *= 0.2 / step
            q = np.clip(q + dq, self.lo, self.hi)
        p, R = self.fk(q)
        ep = float(np.linalg.norm(np.asarray(pos) - p))
        er = float(np.linalg.norm(np.cross(R[:, 0], R_target[:, 0]) if free_closing else _rot_error(R_target, R)))
        return q, ep, er


def solve_down(ik, pos, closing_yaw, q0, *, tilts=(0.0, 0.15, 0.3, 0.45), azimuth=None, prefer_tilt=0.0, flip=False):
    """Tool pointing down (tilted outwards by one of `tilts`), jaws closing along closing_yaw (with flip=True also
    its opposite): -> best (q5, pos error, rot error, tilt, yaw), preferring small errors, then the tilt nearest
    prefer_tilt, then the smaller wrist-roll change from q0. The jaws are not interchangeable (one is fixed), so the
    grasp planner pins the direction and tries both itself."""
    if azimuth is None:
        azimuth = math.atan2(pos[1], pos[0])
    best, best_key = None, None
    for tilt in sorted(tilts, key=lambda t: abs(t - prefer_tilt)):
        for yaw in ((closing_yaw, closing_yaw + math.pi) if flip else (closing_yaw,)):
            q, ep, er = ik.solve(pos, down_frame(yaw, tilt, azimuth), q0)
            ok = ep < 0.004 and er < 0.05
            key = (not ok, round(abs(tilt - prefer_tilt), 3), abs(q[4] - q0[4]), ep + 0.05 * er)
            if best_key is None or key < best_key:
                best, best_key = (q, ep, er, tilt, yaw), key
        if best_key is not None and not best_key[0]:
            break
    return best
