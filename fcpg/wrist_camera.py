"""A wrist camera of known geometry, as used by the CEM planner (wrist_camera of AlignmentCEM): it projects a pixel of
the wrist image onto a horizontal plane, and points in the base frame into the image."""
from __future__ import annotations

import numpy as np

PICTURE = 224                           # the square input image of the models: 640 x 480 scaled to 224 x 168 and padded
NEAR_M = 1e-5


class WristCameraModel:
    """cast(q, pixel, plane height), project(q, points) and mm_per_px(q, point) of a pinhole camera; a subclass gives
    its focal length (pixels), its principal point and its pose frame(q)."""
    focal, centre = None, PICTURE / 2.

    def frame(self, q):
        """-> the camera's position [3] and its axes (right, down, forward) as columns [3, 3], base frame."""
        raise NotImplementedError

    def cast(self, q, pixel, plane_z):
        """The intersection of the pixel's ray with the horizontal plane at plane_z, or None."""
        origin, axes = self.frame(q)
        ray = axes @ np.r_[(np.asarray(pixel, np.float64) - self.centre) / self.focal, 1.]
        if not np.isfinite(ray).all() or abs(ray[2]) <= 1e-9:
            return None
        distance = (plane_z - origin[2]) / ray[2]
        return origin + distance * ray if np.isfinite(distance) and distance > NEAR_M else None

    def project(self, q, points):
        """Points [n, 3] -> their pixels [n, 2], NaN behind the camera."""
        origin, axes = self.frame(q)
        local = (np.asarray(points, np.float64) - origin) @ axes
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(local[:, 2:] > NEAR_M, local[:, :2] / local[:, 2:] * self.focal + self.centre, np.nan)

    def mm_per_px(self, q, point):
        origin, axes = self.frame(q)
        depth = float(axes[:, 2] @ (np.asarray(point, np.float64) - origin))
        return depth * 1000. / self.focal if depth > 1e-3 else None


class MountedWristCamera(WristCameraModel):
    """The wrist camera of the robot from its mounting on the gripper: the parameters and the kinematics of a
    GeometricResponse (fcpg/v21_alignment_cem.py)."""

    def __init__(self, response):
        from .v21_alignment_cem import _rotation
        self.kinematics, self.focal, self.centre = response.kinematics, float(response.theta[0]), response.theta[1:3]
        self.mount, self.offset = _rotation(response.theta[3:6]), np.asarray(response.theta[6:9])

    def frame(self, q):
        pose = self.kinematics.forward_gripper_poses(np.asarray(q, np.float64).reshape(1, 6))[0]
        return pose[:3, 3] + pose[:3, :3] @ self.offset, pose[:3, :3] @ self.mount
