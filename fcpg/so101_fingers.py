"""The robot's fingers as solids, for the clearance gate's solid model.

The robot does not carry the official SO-101 jaws: triangular fingers (a straight inner face, a curved outer wall,
extruded across the closing plane) stand on what is left of the official jaw parts (the mounts). The official model
file describes the official jaws, so a solid check built from it alone reasons about fingers the robot does not have.

One outline serves both fingers (u along the finger towards the apex at u = 0, v outward from the inner face):
outer wall v = W (1 - (1 - s)^k), s = -u / L from 0 at the apex to 1 at the base. The apex lies at the fingertip
point of each jaw (so101_kinematics fixed_tip_local / moving_tip_local), the inner face runs through the apex
parallel to the official jaw's. L, W, k, T were fitted to the robot's wrist pictures; the simulator builds its
fingers from the same numbers (sim/fingers.py).
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

# length along the finger, width at the base, outer wall exponent, height across the closing plane (m)
FINGER = dict(L=0.0850, W=0.0287, k=1.143, T=0.0202)
FINGER_BODIES = {"gripper": "fixed", "moving_jaw_so101_v1": "moving"}
JAW_MESHES = {"wrist_roll_follower_so101_v1": "fixed", "moving_jaw_so101_v1": "moving"}

# the fingertip points (official meshes): fixed in the gripper body frame, moving in the moving jaw's body frame
CODE_FIXED_TIP = np.array([-0.01114, -0.00021, -0.10436])
CODE_MOVING_TIP = np.array([-0.01147, -0.08195, 0.01889])
# the gripperframe site in the gripper body (official model): its x runs along the fingers to the tips, its z across
# them towards the moving jaw
SITE_POS = np.array([-0.0079, -0.000218121, -0.0981274])
SITE_R = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])          # columns: site x, y, z
# the moving jaw's body in the gripper body at gripper angle 0 (official model: pos, quat w x y z)
JAW_POS = np.array([0.0202, 0.0188, -0.0234])
JAW_QUAT = np.array([0.707107, 0.707107, -1.85362e-08, 1.85362e-08])


def quat_matrix(q):
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


JAW_R = quat_matrix(JAW_QUAT)


def to_site(p_body):
    return (np.asarray(p_body) - SITE_POS) @ SITE_R


def from_site(p_site):
    return SITE_POS + np.asarray(p_site) @ SITE_R.T


def jaw_to_body(p_jaw):
    return JAW_POS + np.asarray(p_jaw) @ JAW_R.T


def body_to_jaw(p_body):
    return (np.asarray(p_body) - JAW_POS) @ JAW_R


FIXED_APEX = to_site(CODE_FIXED_TIP)                       # site frame
MOVING_APEX = to_site(jaw_to_body(CODE_MOVING_TIP))        # site frame, gripper angle 0


def outline(L, W, k, n=14):
    s = np.linspace(0.0, 1.0, n)
    return np.vstack((np.stack((-L * s, W * (1.0 - (1.0 - s) ** k)), axis=1), [[-L, 0.0]]))


def site_points(which):
    """Vertices [m, 3] of a finger in the site frame (the moving one at gripper angle 0)."""
    f = FINGER
    apex, out = (FIXED_APEX, -1.0) if which == "fixed" else (MOVING_APEX, 1.0)
    pts = [apex + np.array([u, w, out * v]) for w in (-f["T"] / 2, f["T"] / 2) for u, v in outline(f["L"], f["W"], f["k"])]
    return np.asarray(pts)


def body_points(which):
    """Vertices of a finger (a convex solid) in its own body frame: the gripper body (fixed), the moving jaw's
    body (moving)."""
    p = from_site(site_points(which))
    return p if which == "fixed" else body_to_jaw(p)


def _read_stl(path):
    b = Path(path).read_bytes()
    n = struct.unpack("<I", b[80:84])[0]
    rec = np.frombuffer(b, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
    return rec["v"].astype(np.float64)


def mount_vertices(stl_path, geom_pos, geom_quat, which):
    """What is left of an official jaw mesh on the robot (the mount): the vertices [m, 3], in the mesh file's frame,
    of its triangles that lie wholly behind the finger's base plane (site x below the apex's less L). geom_pos / quat
    place the mesh in its body (the fixed jaw's in the gripper body, the moving jaw's in its own)."""
    tris = _read_stl(stl_path)
    body = tris @ quat_matrix(geom_quat).T + np.asarray(geom_pos, np.float64)
    flat = body.reshape(-1, 3)
    if which == "moving":
        flat = jaw_to_body(flat)
    sx = to_site(flat)[:, 0].reshape(-1, 3)
    apex_x = (FIXED_APEX if which == "fixed" else MOVING_APEX)[0]
    keep = (sx <= apex_x - FINGER["L"] + 0.001).all(axis=1)
    return np.unique(tris[keep].reshape(-1, 3), axis=0)
