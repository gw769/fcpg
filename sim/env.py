"""The simulated SO-101 workspace: one scene (sim.scene), joints in LeRobot's normalized units, 30 Hz control.

Units as on our robot: each arm joint -100..100 and the gripper 0..100. The arm joints follow the LeRobot calibration of
our robot (sim/assets/robot/so101_follower.json): raw ticks = range_min + (q + 100) / 200 * (range_max - range_min),
angle = (raw - 2047) * 360 / 4096 deg (the calibration pose reads 2047), the joint limits widened to the ranges of the
robot. The forward kinematics of the released code maps units linearly onto the ranges of the official model instead
(fcpg/so101_kinematics.py), so its small errors on the robot occur here as well. The gripper keeps the linear map onto
the hinge of the model (0 = closed, -0.1745 rad; 100 = open, 1.745 rad), as in the released code.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from . import so101
from .scene import build_xml

FPS = 30
TIMESTEP = 1.0 / 600.0                      # 20 physics steps per 1/30 s
SUBSTEPS = int(round(1.0 / FPS / TIMESTEP))
WIDTH, HEIGHT = 640, 480


class SimEnv:
    def __init__(self, scene: dict, render: bool = True):
        self.scene = scene
        self.xml = build_xml(scene)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.model.opt.timestep = TIMESTEP
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.joint_ids = np.array([m.joint(n).id for n in so101.JOINTS])
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.joint_ids])
        self.dadr = np.array([m.jnt_dofadr[j] for j in self.joint_ids])
        self.ranges = np.array(m.jnt_range[self.joint_ids], dtype=np.float64)       # the model's ranges
        self.tick_lo, self.tick_hi = so101.robot_ticks()
        self.act_ids = np.array([m.actuator(n).id for n in so101.JOINTS])
        self.site = m.site("gripperframe").id
        self.things = {t["name"]: t for t in scene["things"]}
        self.body = {name: m.body(name).id for name in self.things}
        self.time = 0.0
        self.renderer = mujoco.Renderer(m, HEIGHT, WIDTH) if render else None
        self.seg_renderer = None

    def close(self):
        for r in (self.renderer, self.seg_renderer):
            if r is not None:
                r.close()
        self.renderer = self.seg_renderer = None

    # --- units ---------------------------------------------------------------------------------------------
    def to_radians(self, units):
        u = np.asarray(units, dtype=np.float64)
        out = np.empty_like(u)
        raw = self.tick_lo + (np.clip(u[..., :5], -100.0, 100.0) + 100.0) / 200.0 * (self.tick_hi - self.tick_lo)
        out[..., :5] = np.radians((raw - 2047.0) * 360.0 / 4096.0)
        frac = np.clip(u[..., 5], 0.0, 100.0) / 100.0
        out[..., 5] = self.ranges[5, 0] + frac * (self.ranges[5, 1] - self.ranges[5, 0])
        return out

    def to_units(self, radians):
        r = np.asarray(radians, dtype=np.float64)
        out = np.empty_like(r)
        raw = np.degrees(r[..., :5]) * 4096.0 / 360.0 + 2047.0
        out[..., :5] = np.clip((raw - self.tick_lo) / (self.tick_hi - self.tick_lo) * 200.0 - 100.0, -100.0, 100.0)
        g = np.clip(r[..., 5], self.ranges[5, 0], self.ranges[5, 1])
        out[..., 5] = 100.0 * (g - self.ranges[5, 0]) / (self.ranges[5, 1] - self.ranges[5, 0])
        return out

    # --- state ---------------------------------------------------------------------------------------------
    def reset(self, arm_units, settle_s=0.5):
        """Arm at arm_units (held there), objects at the poses of the scene; then a settling time until they are at
        rest."""
        mujoco.mj_resetData(self.model, self.data)
        self.pending = []
        q = self.to_radians(arm_units)
        self.data.qpos[self.qadr] = q
        self.data.ctrl[self.act_ids] = q
        mujoco.mj_forward(self.model, self.data)
        for _ in range(int(round(settle_s * FPS))):
            mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        self.data.time = 0.0
        self.time = 0.0
        return self.readback()

    def readback(self):
        return self.to_units(self.data.qpos[self.qadr])

    def set_goal(self, command_units, at=None):
        """A command reaches the servos COMMAND_DELAY_S after it has been sent (sim/so101.py)."""
        when = (self.data.time if at is None else at) + so101.COMMAND_DELAY_S
        self.pending.append((when, self.to_radians(command_units)))

    def advance(self, seconds):
        """Physics for `seconds`, applying the sent commands when they arrive."""
        end = self.data.time + seconds
        while self.data.time < end - 1e-9:
            while self.pending and self.pending[0][0] <= self.data.time + 1e-9:
                self.data.ctrl[self.act_ids] = self.pending.pop(0)[1]
            mujoco.mj_step(self.model, self.data)

    def step(self, command_units):
        """Send one command and run 1/30 s."""
        self.set_goal(command_units)
        self.advance(1.0 / FPS)
        self.time += 1.0 / FPS
        return self.readback()

    def state(self):
        """The state from which this instant can be rendered elsewhere (qpos is sufficient for images)."""
        return np.array(self.data.qpos, dtype=np.float64)

    def set_state(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)

    # --- images --------------------------------------------------------------------------------------------
    def render(self, camera):
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()

    def place_camera(self, name, column):
        """Displaces this camera: column: dict(pos, xyaxes, fovy), as in the scene."""
        m, camera = self.model, self.model.camera(name).id
        right, up = np.reshape(np.asarray(column["xyaxes"], dtype=np.float64), (2, 3))
        m.cam_pos[camera], m.cam_fovy[camera] = column["pos"], column["fovy"]
        mujoco.mju_mat2Quat(m.cam_quat[camera], np.stack((right, up, np.cross(right, up)), 1).ravel())
        mujoco.mj_camlight(m, self.data)

    def segmentation(self, camera):
        """Per pixel: the body id of the geom rendered there (-1 = none)."""
        if self.seg_renderer is None:
            self.seg_renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
            self.seg_renderer.enable_segmentation_rendering()
        self.seg_renderer.update_scene(self.data, camera=camera)
        seg = self.seg_renderer.render()
        geom = seg[..., 0]
        objtype = seg[..., 1]
        body = np.full(geom.shape, -1, dtype=np.int32)
        ok = (geom >= 0) & (objtype == mujoco.mjtObj.mjOBJ_GEOM)
        body[ok] = self.model.geom_bodyid[geom[ok]]
        return body

    # --- ground truth (expert and success criterion only; never a model input) -------------------------------
    def tcp(self):
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def pose(self, name):
        b = self.body[name]
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()

    def pad_contacts(self, name):
        """(contact of the fixed pad, contact of the moving pad) with the object."""
        m, d = self.model, self.data
        fixed, moving = m.geom("fixed_pad").id, m.geom("moving_pad").id
        body = self.body[name]
        touch = [False, False]
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            for k, pad in enumerate((fixed, moving)):
                if (g1 == pad and m.geom_bodyid[g2] == body) or (g2 == pad and m.geom_bodyid[g1] == body):
                    touch[k] = True
        return tuple(touch)

    def inside(self, name, container):
        """The centre of the object is above the inner area of the container and below its rim + 2 cm, and no pad
        touches the object."""
        p, _ = self.pose(name)
        c = self.things[container]
        cp, cr = self.pose(container)
        local = cr.T @ (p - cp)
        ix, iy = c["spec"]["inner"]
        over = abs(local[0]) <= ix and abs(local[1]) <= iy
        low = local[2] <= c["spec"]["height"] + 0.02
        return bool(over and low and not any(self.pad_contacts(name)))
