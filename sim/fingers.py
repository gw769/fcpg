"""The fingers of our robot in place of the official SO-101 jaws: light grey triangular fingers, a straight inner face
and a curved outer wall (those of the robot have ribs in between; only the outline is modelled), extruded 2-3 cm
across the closing plane.

One outline serves both fingers (u along the finger towards the apex at u = 0, v outward from the inner face): outer
wall v = W (1 - (1 - s)^k), s = -u / L from 0 at the apex to 1 at the base. The apex lies at the fingertip point of each
jaw in the released code (fcpg/so101_kinematics.py fixed_tip_local, moving_tip_local), so that the wrist calibration of
the robot, which maps those points to the fingertips in its images, points at the simulated apexes; the inner face runs
through the apex parallel to that of the printed jaw. L, W, k, T and the wrist camera were fitted jointly to the wrist
images of the robot.

The official jaw meshes are cut at the base plane of the fingers (the part beyond it is the official finger; what
remains is the white mount, as on our robot), written once into sim/assets/fingers/ (deterministic).
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "assets/fingers"

# fitted to the wrist images of a robot session: length along the finger, width at the base, outer wall exponent, height
FINGER = dict(L=0.0850, W=0.0287, k=1.143, T=0.0202)
FINGER_RGBA = (0.50, 0.60, 0.65, 1.0)            # the robot's light grey prints as its cameras show them (blue-grey:
                                                 # lit 128 157 165, in shade 51 77 92)
MOUNT_RGBA = (0.93, 0.93, 0.91, 1.0)         # what remains of the official jaw parts: white, as the mounts of the robot

# the released code's fingertip points (SO101MuJoCoKinematics, official meshes): fixed in the gripper body frame,
# moving in the moving jaw's body frame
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


def site_points(which, finger=None):
    """Vertices [m, 3] of a finger in the site frame (the moving one at gripper angle 0)."""
    f = FINGER if finger is None else finger
    apex, out = (FIXED_APEX, -1.0) if which == "fixed" else (MOVING_APEX, 1.0)
    pts = [apex + np.array([u, w, out * v]) for w in (-f["T"] / 2, f["T"] / 2) for u, v in outline(f["L"], f["W"], f["k"])]
    return np.asarray(pts)


def body_points(which, finger=None):
    """Vertices in the finger's own body frame: the gripper body (fixed), the moving jaw's body (moving)."""
    p = from_site(site_points(which, finger))
    return p if which == "fixed" else body_to_jaw(p)


def pad(which, finger=None, thickness=0.005, inside=0.001):
    """The grip pad on a finger's inner face (pos, size, quat in its body frame): a box over the inner face, its
    surface `inside` into the gap, `thickness` deep into the finger."""
    f = FINGER if finger is None else finger
    apex, out = (FIXED_APEX, -1.0) if which == "fixed" else (MOVING_APEX, 1.0)
    centre_site = apex + np.array([-f["L"] / 2, 0.0, out * (thickness / 2 - inside)])
    size = np.array([f["L"] / 2 - 0.002, f["T"] / 2 - 0.001, thickness / 2])      # along site x, y, z
    centre = from_site(centre_site)
    R = SITE_R if which == "fixed" else JAW_R.T @ SITE_R                     # box axes = site axes, in the body
    if which != "fixed":
        centre = body_to_jaw(centre)
    w = np.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    quat = np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    return centre, size, quat


# ---- cutting the official meshes -------------------------------------------------------------------------------

def read_stl(path):
    b = Path(path).read_bytes()
    n = struct.unpack("<I", b[80:84])[0]
    rec = np.frombuffer(b, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
    return rec["v"].astype(np.float64)


def write_stl(path, tris):
    tris = np.asarray(tris, np.float32)
    rec = np.zeros(len(tris), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["v"] = tris
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    rec["n"] = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(b"\0" * 80 + struct.pack("<I", len(tris)) + rec.tobytes())


def cut_mesh(src, dst, geom_pos, geom_quat, which, finger=None):
    """Keep the triangles of an official jaw mesh that lie wholly behind the fingers' base plane (site x below the
    apex's less L); geom_pos/quat place the mesh in its body (the fixed jaw's in the gripper body, the moving jaw's in
    its own). -> (kept, total) triangles."""
    f = FINGER if finger is None else finger
    tris = read_stl(src)
    Rg = quat_matrix(geom_quat)
    body = tris @ Rg.T + np.asarray(geom_pos)
    flat = body.reshape(-1, 3)
    if which == "moving":
        flat = jaw_to_body(flat)
    sx = to_site(flat)[:, 0].reshape(-1, 3)
    apex_x = (FIXED_APEX if which == "fixed" else MOVING_APEX)[0]
    keep = (sx <= apex_x - f["L"] + 0.001).all(axis=1)
    write_stl(dst, tris[keep])
    return int(keep.sum()), len(tris)
