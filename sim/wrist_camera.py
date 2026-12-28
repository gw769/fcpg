"""The wrist camera of the simulated arm, known exactly, and the joints of the arm as measured by the encoders of the
robot.

On the robot the planner uses a wrist response fitted to recorded motion; the simulator can provide the camera it
renders with. Camera and kinematics only: the positions of the fish and the box are still obtained from the images.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .scene import TABLE_Z
from .so101 import robot_joint_ranges

PICTURE = 224                           # the square input image of the models: 640 x 480 scaled to 224 x 168 and padded
NEAR_M = 1e-5


def measure_as_encoders(kinematics):
    """Interprets the units -100..100 of the arm over the calibrated range of each joint instead of that of the model
    file."""
    low, high = robot_joint_ranges()
    kinematics.all_joint_ranges = np.array(kinematics.all_joint_ranges, dtype=np.float64)
    kinematics.all_joint_ranges[:5] = np.stack((low, high), axis=1)
    kinematics.joint_ranges = kinematics.all_joint_ranges[:5].copy()
    return kinematics


class WristCamera:
    """cast(q, pixel, plane height) and mm_per_px(q, point), as used by the planner (wrist_camera of AlignmentCEM)."""

    def __init__(self, env):
        self.env, self.data = env, mujoco.MjData(env.model)
        self.camera = env.model.camera("wrist").id
        self.focal = 240. / np.tan(np.radians(env.model.cam_fovy[self.camera]) / 2.) * PICTURE / 640.

    def frame(self, q):
        """-> the camera's position [3] and its axes (right, down, forward) as columns [3, 3], base frame."""
        self.data.qpos[self.env.qadr] = self.env.to_radians(np.asarray(q, np.float64).reshape(6))
        mujoco.mj_kinematics(self.env.model, self.data)
        mujoco.mj_camlight(self.env.model, self.data)
        axes = self.data.cam_xmat[self.camera].reshape(3, 3) * np.array([1., -1., -1.])
        return self.data.cam_xpos[self.camera].copy(), axes

    def cast(self, q, pixel, plane_z):
        """The intersection of the pixel's ray with the horizontal plane at plane_z, or None."""
        origin, axes = self.frame(q)
        ray = axes @ np.r_[(np.asarray(pixel, np.float64) - PICTURE / 2.) / self.focal, 1.]
        if not np.isfinite(ray).all() or abs(ray[2]) <= 1e-9:
            return None
        distance = (plane_z - origin[2]) / ray[2]
        return origin + distance * ray if np.isfinite(distance) and distance > NEAR_M else None

    def project(self, q, points):
        """Points [n, 3] -> their pixels [n, 2], NaN behind the camera."""
        origin, axes = self.frame(q)
        local = (np.asarray(points, np.float64) - origin) @ axes
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(local[:, 2:] > NEAR_M, local[:, :2] / local[:, 2:] * self.focal + PICTURE / 2., np.nan)

    def mm_per_px(self, q, point):
        origin, axes = self.frame(q)
        depth = float(axes[:, 2] @ (np.asarray(point, np.float64) - origin))
        return depth * 1000. / self.focal if depth > 1e-3 else None


def rotation_vector(rotation):
    """[3, 3] -> axis times angle [3] (inverse of sim/realcams.rodrigues)."""
    quaternion, vector = np.empty(4), np.empty(3)
    mujoco.mju_mat2Quat(quaternion, np.asarray(rotation, np.float64).reshape(9))
    mujoco.mju_quat2Vel(vector, quaternion, 1.)
    return vector


def wrist_response(env, kinematics):
    """The wrist response of the planner (fcpg/v21_alignment_cem.GeometricResponse) from the mounting of the simulated
    camera."""
    from fcpg.v21_alignment_cem import GeometricResponse
    model, data = env.model, mujoco.MjData(env.model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    site, camera = model.site("gripperframe").id, model.camera("wrist").id
    hand = data.site_xmat[site].reshape(3, 3)
    mount = hand.T @ data.cam_xmat[camera].reshape(3, 3) * np.array([1., -1., -1.])
    offset = hand.T @ (data.cam_xpos[camera] - data.site_xpos[site])
    focal = 240. / np.tan(np.radians(model.cam_fovy[camera] / 2.)) * PICTURE / 640.
    theta = np.r_[focal, PICTURE / 2., PICTURE / 2., rotation_vector(mount), offset, TABLE_Z, 0., 0.]

    def jaw(states):
        """[n, 6] or [6] measured joints -> the jaw midpoint's pixel in the wrist image."""
        q = np.asarray(states, np.float64).reshape(-1, 6)
        pose, points = kinematics.forward_gripper_poses(q), kinematics.forward_anchors(q)[:, 0]
        axes = pose[:, :3, :3] @ mount
        origin = pose[:, :3, 3] + np.einsum("nij,j->ni", pose[:, :3, :3], offset)
        local = np.einsum("nji,nj->ni", axes, points - origin)
        with np.errstate(divide="ignore", invalid="ignore"):
            pixel = local[:, :2] / local[:, 2:3] * focal + PICTURE / 2.
        pixel[local[:, 2] <= 1e-6] = np.nan
        return pixel[0] if len(pixel) == 1 else pixel
    return GeometricResponse(theta, kinematics, 0, "the simulated wrist camera and the robot's joint calibration", jaw)
