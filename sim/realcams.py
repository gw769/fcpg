"""The cameras of our robot, from its existing calibration files (read, not measured again).

External camera ("column camera"): v21-column-self-calibration-v1 (the file read by --alignment-box-solid of the robot
service): params = Rodrigues rotation (3), translation (3) of the base frame into the OpenCV camera frame (x right, y
down, z forward), log focal length in pixels at 320 x 240; principal point at the centre. Its camera centre (-R^T t) and
optical axis (R^T z) are stored beside the params and are checked here.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

COLUMN_CALIBRATION = dict(
    params=[1.3731986064842754, 1.8742246260948723, -1.0735930199967527, -0.033631206777204596,
            -0.06367226118617329, 0.7424582416152218, 6.058742295974078],
    working_size=[320, 240],
    camera_center_m=[0.6264564109404445, 0.24101956619421314, 0.3254095717083144],
    optical_axis_base=[-0.8156086441344805, -0.26875569653547476, -0.5123991756363843],
    table_z_m=-0.002400001698325275,
    source="the robot's own calibration file, fitted 2026-10-15 (held-out error 10.2 px)",
)


def rodrigues(rvec):
    r = np.asarray(rvec, dtype=float)
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3)
    k = r / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta) * K + (1 - math.cos(theta)) * K @ K


def column_from_calibration(cal=COLUMN_CALIBRATION, check=True):
    """-> scene column dict (pos, xyaxes as a MuJoCo camera: x right, y up, looking along -z; fovy)."""
    p = cal["params"]
    R = rodrigues(p[:3])
    t = np.asarray(p[3:6])
    centre = -R.T @ t
    axis = R.T @ np.array([0.0, 0.0, 1.0])
    if check:
        assert np.allclose(centre, cal["camera_center_m"], atol=1e-6), (centre, cal["camera_center_m"])
        assert np.allclose(axis, cal["optical_axis_base"], atol=1e-6), (axis, cal["optical_axis_base"])
    right = R.T @ np.array([1.0, 0.0, 0.0])
    up = -(R.T @ np.array([0.0, 1.0, 0.0]))
    f = math.exp(p[6])
    fovy = math.degrees(2 * math.atan(cal["working_size"][1] / 2 / f))
    return dict(pos=centre.tolist(), xyaxes=[*right.tolist(), *up.tolist()], fovy=fovy)
