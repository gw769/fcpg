"""The SO-101 arm of the simulation: the official MuJoCo model (third_party/so_arm100, Apache-2.0) with three additions,
made here in code, so that the official file remains unchanged:

1. The fingers of our robot (sim/fingers.py): the official jaws are cut at the base of the fingers and replaced by the
triangular fingers of the robot (their outline, 2-3 cm high), with the apexes at the fingertip points of the released
code.
2. Collision groups. The official collision geoms are the convex hulls of the printed parts; what remains of the two
gripper parts (gripper body, moving jaw) does not collide with movable objects (its hull extends between the jaws). The
fingers (convex) collide with everything but the arm, and a box-shaped pad on the inner face of each finger holds the
grasped object. Every other part of the arm collides with everything, as in the official model.
3. The wrist camera, fixed to the gripper, fitted to the wrist images and the calibration of our robot.

Bits of contype / conaffinity (two geoms collide when one's contype shares a bit with the other's conaffinity): 1 static
world (table, containers fixed in place), 2 movable objects, 4 finger pads (movable objects only), 8 arm links, 16
gripper parts, 32 fingers. The contact parameters of the static world outrank those of the fingers (priority 1,
sim/scene.py): the fingers stop on the table as those of the robot do (the code reads them -1.8 mm above its table at
the median of the lowest segments of the robot trials, never below -10).
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARM_XML = ROOT / "third_party/so_arm100/Simulation/SO101/so101_new_calib.xml"
MESH_DIR = ARM_XML.parent / "assets"

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER_JOINT = "gripper"
JOINTS = ARM_JOINTS + (GRIPPER_JOINT,)

STATIC, MOVABLE, PAD, LINK, GRIPPER_PART, FINGER = 1, 2, 4, 8, 16, 32
COLLISION = {                                   # name: (contype, conaffinity)
    "static": (STATIC, MOVABLE | LINK | GRIPPER_PART | FINGER),
    "movable": (MOVABLE, STATIC | MOVABLE | PAD | LINK | FINGER),
    "pad": (PAD, MOVABLE),                      # the grip only: the soft pads let the jaws sink into the table and
                                                # the full system went below the -10 mm table floor, which the
                                                # robot never did
    "link": (LINK, STATIC | MOVABLE | LINK),
    "gripper_part": (GRIPPER_PART, STATIC | LINK),
    "finger": (FINGER, STATIC | MOVABLE),
}
GRIPPER_BODIES = ("gripper", "moving_jaw_so101_v1")

# The fingertips (the fingers' apexes, sim/fingers.py) reach about 7 mm beyond the gripperframe site along the fingers;
# the scripted expert keeps the site this much (and 2 mm more) above the table.
TIP_BEYOND_SITE = 0.010
# Our robot's fingers are soft: the pads give way by a few millimetres as the fingers'
# faces do (solref 0.015, solimp over 6 mm), and they outrank the objects' own contact settings (priority 3 over the
# soft objects' 2, sim/scene.py), so their friction holds what the jaws grip; with a lower priority a contact took the
# object's friction 1.0 and the fish slipped out in the lift. With the fish 3 cm
# wide at the head the jaws stop at a read-back of 9.5-13.6 on it (the robot's: 10-11).
PAD_CONTACT = dict(condim="4", friction="1.6 0.02 0.002", solref="0.015 1", solimp="0.7 0.95 0.006", priority="3")
FINGER_CONTACT = dict(condim="3", friction="1.0 0.01 0.001", solref="0.01 1", solimp="0.8 0.95 0.005")
JAW_MESHES = {"wrist_roll_follower_so101_v1": "fixed", "moving_jaw_so101_v1": "moving"}

# Wrist camera in the gripper body frame, fitted together with the fingers: the fingers' outlines cover the robot's
# fingers in six wrist images of a session (overlap 0.61), and the apexes are 6.5 px (640 x 480) from where the robot's
# wrist calibration puts the fingertips.
WRIST_CAMERA = dict(pos="-0.00679 0.03952 -0.02324", xyaxes="0.99878 0.04533 0.01947 -0.03689 0.94836 -0.31503",
                    fovy="49.30")


ROBOT_CALIBRATION = ROOT / "sim/assets/robot/so101_follower.json"     # our robot's LeRobot calibration


def robot_ticks():
    """(range_min, range_max) ticks of the five arm joints, in ARM_JOINTS order."""
    import json
    import numpy as np
    cal = json.loads(ROBOT_CALIBRATION.read_text())
    return (np.array([cal[j]["range_min"] for j in ARM_JOINTS], dtype=np.float64),
            np.array([cal[j]["range_max"] for j in ARM_JOINTS], dtype=np.float64))


def robot_joint_ranges():
    """The arm joints' ranges in radians as our robot moves them (its calibration), for the model's joint limits."""
    import numpy as np
    lo, hi = robot_ticks()
    return np.radians((lo - 2047.0) * 360.0 / 4096.0), np.radians((hi - 2047.0) * 360.0 / 4096.0)


# Servo response fitted to our robot's recorded motion (30 sessions at the servos' P gain 16: 1,047 blocks of the arm
# moving freely and 595 of the empty gripper), with the wrist camera's weight on the hand. The gripper runs at half
# torque, as LeRobot sets it. joint: (kp, kv, frictionloss, torque limit)
SERVOS = dict(shoulder_pan=(41.0858, 2.3916, 0.0555, 3.35), shoulder_lift=(28.8192, 1.1899, 0.3785, 3.35),
              elbow_flex=(24.8392, 1.0541, 0.3313, 3.35), wrist_flex=(27.4087, 0.7747, 0.1413, 3.35),
              wrist_roll=(22.8837, 1.0387, 0.0546, 3.35), gripper=(28.2486, 1.5199, 0.08, 1.675))
DAMPING, ARMATURE = 0.6, 0.028
COMMAND_DELAY_S = 0.05123                       # a command reaches the servos this late
WRIST_CAMERA_KG = 0.11187


def _attrs(el: ET.Element, **kw) -> ET.Element:
    for k, v in kw.items():
        el.set(k, v if isinstance(v, str) else " ".join(f"{x:.6g}" for x in v))
    return el


def arm_elements() -> tuple[ET.Element, ET.Element, ET.Element, list[ET.Element]]:
    """The official model, changed as described above -> (worldbody's base body, asset, actuator, default list).

    The mesh files are given with absolute paths, so the scene can be compiled from a string anywhere."""
    from . import fingers
    tree = ET.parse(ARM_XML)
    root = tree.getroot()
    defaults = root.findall("default")
    asset = root.find("asset")
    base = root.find("worldbody").find("body")
    placed = {g.get("mesh"): (g.get("pos"), g.get("quat")) for g in base.iter("geom") if g.get("mesh") in JAW_MESHES}
    for mesh in asset.findall("mesh"):
        name = mesh.get("name") or Path(mesh.get("file")).stem
        path = MESH_DIR / mesh.get("file")
        if name in JAW_MESHES:                    # the official jaw without its finger (cached per finger length)
            pos, quat = ([float(v) for v in placed[name][k].split()] for k in (0, 1))
            cut = fingers.OUT_DIR / f"{name}-cut-L{fingers.FINGER['L'] * 1000:.1f}mm.stl"
            if not cut.exists():
                part = cut.with_name(f"{os.getpid()}.part")          # several processes may cut it in parallel
                fingers.cut_mesh(path, part, pos, quat, JAW_MESHES[name])
                os.replace(part, cut)
            mesh.set("name", name)
            path = cut
        mesh.set("file", str(path))
    for which in ("fixed", "moving"):
        ET.SubElement(asset, "mesh", name=f"finger_{which}",
                      vertex=" ".join(f"{v:.6g}" for v in fingers.body_points(which).ravel()))
    lo, hi = robot_joint_ranges()
    limits = {j: (float(a), float(b)) for j, a, b in zip(ARM_JOINTS, lo, hi)}
    for joint in base.iter("joint"):
        if joint.get("name") in limits:
            a, b = limits[joint.get("name")]
            joint.set("range", f"{a:.6f} {b:.6f}")
        if joint.get("name") in SERVOS:
            _attrs(joint, damping=f"{DAMPING:.6g}", frictionloss=f"{SERVOS[joint.get('name')][2]:.6g}",
                   armature=f"{ARMATURE:.6g}")
    for act in root.find("actuator"):
        if act.get("joint") in limits:
            a, b = limits[act.get("joint")]
            act.set("ctrlrange", f"{a:.6f} {b:.6f}")
        kp, kv, _, torque = SERVOS[act.get("joint")]
        _attrs(act, kp=f"{kp:.6g}", kv=f"{kv:.6g}", forcerange=(-torque, torque))
    for body in base.iter("body"):
        name = body.get("name")
        for geom in body.findall("geom"):
            if geom.get("class") != "collision":
                continue
            kind = "gripper_part" if name in GRIPPER_BODIES else "link"
            geom.set("contype", str(COLLISION[kind][0]))
            geom.set("conaffinity", str(COLLISION[kind][1]))
        if name in GRIPPER_BODIES:
            which = "fixed" if name == "gripper" else "moving"
            ET.SubElement(body, "geom", name=f"finger_{which}_visual", type="mesh", mesh=f"finger_{which}",
                          contype="0", conaffinity="0", group="2", mass="0",
                          rgba=" ".join(f"{v:.3g}" for v in fingers.FINGER_RGBA))
            finger = ET.SubElement(body, "geom", name=f"finger_{which}", type="mesh", mesh=f"finger_{which}",
                                   group="3", mass="0", rgba="0 0 0 0", **FINGER_CONTACT)
            finger.set("contype", str(COLLISION["finger"][0]))
            finger.set("conaffinity", str(COLLISION["finger"][1]))
            centre, size, quat = fingers.pad(which)
            pad = ET.SubElement(body, "geom", name=f"{which}_pad", type="box", group="3", rgba="0 0 0 0", mass="0")
            _attrs(pad, pos=centre, size=size, quat=quat, **PAD_CONTACT)
            pad.set("contype", str(COLLISION["pad"][0]))
            pad.set("conaffinity", str(COLLISION["pad"][1]))
        if name == "gripper":
            ET.SubElement(body, "camera", name="wrist", **WRIST_CAMERA)
            weight = ET.SubElement(body, "body", name="wrist_camera_weight", pos=WRIST_CAMERA["pos"])
            inertia = 0.4 * WRIST_CAMERA_KG * 0.015 ** 2         # a ball of 15 mm radius
            _attrs(ET.SubElement(weight, "inertial"), pos="0 0 0", mass=f"{WRIST_CAMERA_KG:.6g}",
                   diaginertia=(inertia,) * 3)
    # Printed parts white, as on our robot (the official colours are yellow; the fingers are grey); servos stay black.
    for mat in asset.findall("material"):
        name = mat.get("name")
        if name.startswith("sts3215"):
            continue
        mat.set("rgba", " ".join(f"{v:.3g}" for v in fingers.MOUNT_RGBA))
    actuator = root.find("actuator")
    return base, asset, actuator, defaults


# The convex hull of the shoulder bracket is fuller than the printed part: with the elbow folded to HOME (elbow 98
# units) the lower arm meets that hull although the real parts do not touch. Only this pair is excluded.
SELF_COLLISION_EXCLUDE = (("shoulder", "lower_arm"),)
