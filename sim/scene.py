"""One scene = one JSON-able dict -> MuJoCo XML. The same dict rebuilds the same scene on any machine.

scene = dict(
  table=dict(texture="wood_demo.png", texrepeat=[2, 2], reflectance=0.03),
  backdrop=dict(texture=..., rgb=[...]),           # the wall behind the table and the floor colour
  light=dict(ambient=a, head=h, main=dict(pos, dir, diffuse, castshadow), extra=[dict(pos, dir, diffuse, castshadow, cutoff)]),
  column=dict(pos=[...], target=[...], up=[0, 0, 1], fovy=46),   # the external camera
  wrist=dict(...) or None,                         # optional change of the wrist camera mount (exam only)
  things=[dict(name, role, spec, pos=[x, y, z], yaw, free)],   # spec from sim.objects
  arm_qpos=[6 radians],
)
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

from . import so101
from .textures import TEX_DIR, ready as textures_ready

TABLE_HALF = (0.45, 0.40)          # table top: x from -0.15 to 0.75 m, y from -0.40 to 0.40 m
TABLE_CENTRE = (0.30, 0.0)
# The table lies 30.9 mm below the base frame: with the joints turned by the robot's calibration (sim/env.py) the
# released code's table gate then reads fingertips resting on the table at about -6.5 mm, as on our robot
# (the code's FK is 7.3 mm higher than the calibrated arm at low poses; resting jaws read
# -23.6 mm by the code's FK on the robot). The base stands on a mounting block of that height.
TABLE_Z = -0.0309
# condim 6: with 4 the third friction number, against rolling, does not count, and a bottle lying on the table rolled away
# by itself. The fish keeps 4 (sim/objects.py FISH_SOFT)
OBJECT_CONTACT = dict(condim="6", friction="1.0 0.01 0.001", solref="0.004 1", solimp="0.95 0.99 0.001")

# The external ("column") camera of our robot, as set up in the earlier SO-101 MuJoCo scene of the project:
# 38 cm in front of the base, 31 cm to its right, 29 cm up, looking back at the work area.
COLUMN_DEFAULT = dict(pos=[0.38, -0.31, 0.29], target=[0.18, 0.02, 0.0], up=[0.0, 0.0, 1.0], fovy=46.0)


def look_at_xyaxes(pos, target, up):
    """MuJoCo camera frame looking from pos to target: -> 'xyaxes' string (image right, image up)."""
    pos, target, up = (np.asarray(v, dtype=float) for v in (pos, target, up))
    f = target - pos
    f /= np.linalg.norm(f)
    right = np.cross(f, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, f)
    return " ".join(f"{v:.6f}" for v in (*right, *cam_up))


def euler_quat(e):
    """xyz intrinsic Euler (MuJoCo default eulerseq) -> quaternion (w, x, y, z)."""
    cx, sx = math.cos(e[0] / 2), math.sin(e[0] / 2)
    cy, sy = math.cos(e[1] / 2), math.sin(e[1] / 2)
    cz, sz = math.cos(e[2] / 2), math.sin(e[2] / 2)
    qx = np.array([cx, sx, 0, 0])
    qy = np.array([cy, 0, sy, 0])
    qz = np.array([cz, 0, 0, sz])
    return quat_mul(quat_mul(qx, qy), qz)


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def yaw_quat(yaw):
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def _fmt(v):
    return " ".join(f"{float(x):.6g}" for x in v)


def _geom(parent, g, name, kind, prefix):
    el = ET.SubElement(parent, "geom", name=name, type=g["type"])
    if g["type"] == "mesh":
        el.set("mesh", f"{prefix}_{g['mesh']}")
    else:
        el.set("size", _fmt(g["size"]))
    el.set("pos", _fmt(g["pos"]))
    if any(abs(x) > 0 for x in g.get("euler", (0, 0, 0))):
        el.set("euler", _fmt(g["euler"]))
    el.set("rgba", _fmt(g["rgba"]))
    if g.get("visual_only"):                     # visual only: no collision, no mass
        el.set("contype", "0")
        el.set("conaffinity", "0")
        el.set("density", "0")
        return el
    if g.get("collision_only"):                  # collision geometry with the mass, not rendered
        el.set("group", "3")
    contype, conaffinity = so101.COLLISION[kind]
    el.set("contype", str(contype))
    el.set("conaffinity", str(conaffinity))
    for k, v in OBJECT_CONTACT.items():
        el.set(k, v)
    return el


def build_xml(scene: dict) -> str:
    textures_ready()
    base, arm_asset, actuator, defaults = so101.arm_elements()
    root = ET.Element("mujoco", model="so101_sim")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep="0.002", integrator="implicitfast", cone="elliptic", impratio="10")
    visual = ET.SubElement(root, "visual")
    light = scene["light"]
    ET.SubElement(visual, "headlight", ambient=_fmt([light["ambient"]] * 3), diffuse=_fmt([light["head"]] * 3),
                  specular="0.1 0.1 0.1")
    ET.SubElement(visual, "global", offwidth="640", offheight="480")
    # no multisampling: GPU and software renderer then produce the same image
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="0")
    # near clipping 4 mm (znear is a fraction of the extent, fixed to 1 m below): the jaws are 3-10 cm from the
    # wrist camera and must not be cut away; the default near plane of a scene this size lies centimetres out
    ET.SubElement(visual, "map", znear="0.004", zfar="8")
    ET.SubElement(root, "statistic", extent="1.0", center="0.25 0 0.1")
    for d in defaults:
        root.append(d)
    asset = ET.SubElement(root, "asset")
    for el in arm_asset:
        asset.append(el)
    table = scene["table"]
    ET.SubElement(asset, "texture", name="table_tex", type="2d", file=str(TEX_DIR / table["texture"]))
    ET.SubElement(asset, "material", name="table_mat", texture="table_tex", texrepeat=_fmt(table["texrepeat"]),
                  texuniform="false", reflectance=f"{table.get('reflectance', 0.03):.3g}", specular="0.2")
    back = scene["backdrop"]
    if back.get("texture"):
        ET.SubElement(asset, "texture", name="back_tex", type="2d", file=str(TEX_DIR / back["texture"]))
        ET.SubElement(asset, "material", name="back_mat", texture="back_tex", texrepeat="3 2", rgba="1 1 1 1")
    else:
        ET.SubElement(asset, "material", name="back_mat", rgba=_fmt([*back["rgb"], 1.0]))
    ET.SubElement(asset, "material", name="floor_mat", rgba=_fmt([*back.get("floor_rgb", (0.35, 0.33, 0.32)), 1.0]))
    for thing in scene["things"]:
        for m in thing["spec"].get("meshes", []):
            ET.SubElement(asset, "mesh", name=f"{thing['name']}_{m['name']}", vertex=_fmt(np.ravel(m["vertex"])))

    world = ET.SubElement(root, "worldbody")
    main = light["main"]
    ET.SubElement(world, "light", name="main_light", pos=_fmt(main["pos"]), dir=_fmt(main["dir"]),
                  diffuse=_fmt(main["diffuse"]), directional="true",
                  castshadow="true" if main.get("castshadow", True) else "false")
    for k, ex in enumerate(light.get("extra", [])):
        ET.SubElement(world, "light", name=f"extra_light{k}", pos=_fmt(ex["pos"]), dir=_fmt(ex["dir"]),
                      diffuse=_fmt(ex["diffuse"]), cutoff=f"{ex.get('cutoff', 60):.3g}",
                      castshadow="true" if ex.get("castshadow") else "false")
    st, sa = so101.COLLISION["static"]
    ET.SubElement(world, "geom", name="table", type="box",
                  pos=_fmt([TABLE_CENTRE[0], TABLE_CENTRE[1], TABLE_Z - 0.02]),
                  size=_fmt([TABLE_HALF[0], TABLE_HALF[1], 0.02]),
                  material="table_mat", contype=str(st), conaffinity=str(sa), priority="1", **OBJECT_CONTACT)
    ET.SubElement(world, "geom", name="base_mount", type="box", pos=_fmt([0.0, 0.0, TABLE_Z / 2]),
                  size=_fmt([0.055, 0.045, -TABLE_Z / 2]), rgba="0.25 0.25 0.27 1", contype=str(st),
                  conaffinity=str(sa))
    ET.SubElement(world, "geom", name="floor", type="plane", pos="0 0 -0.75", size="4 4 0.1", material="floor_mat",
                  contype="0", conaffinity="0")
    ET.SubElement(world, "geom", name="backdrop", type="box", pos="-0.9 0 0.2", size="0.02 2.0 1.2",
                  material="back_mat", contype="0", conaffinity="0")
    ET.SubElement(world, "geom", name="backdrop_side", type="box", pos="0.3 1.6 0.2", size="1.4 0.02 1.2",
                  material="back_mat", contype="0", conaffinity="0")
    col = scene["column"]
    xyaxes = (_fmt(col["xyaxes"]) if "xyaxes" in col else
              look_at_xyaxes(col["pos"], col["target"], col.get("up", (0, 0, 1))))
    ET.SubElement(world, "camera", name="column", pos=_fmt(col["pos"]), xyaxes=xyaxes, fovy=f"{col['fovy']:.4g}")
    if scene.get("wrist"):
        cam = base.find(".//camera[@name='wrist']")
        for k, v in scene["wrist"].items():
            cam.set(k, v if isinstance(v, str) else (f"{float(v):.6g}" if np.isscalar(v) else _fmt(v)))
    world.append(base)
    for thing in scene["things"]:
        spec = thing["spec"]
        body = ET.SubElement(world, "body", name=thing["name"], pos=_fmt(thing["pos"]), quat=_fmt(yaw_quat(thing["yaw"])))
        if thing.get("free", True):
            ET.SubElement(body, "freejoint", name=f"{thing['name']}_free")
            kind = "movable"
        else:
            kind = "static"
        for k, g in enumerate(spec["geoms"]):
            el = _geom(body, g, f"{thing['name']}_g{k}", kind, thing["name"])
            if g.get("visual_only"):
                continue
            if kind == "movable":
                el.set("density", f"{thing.get('density', 600):.4g}")
            else:
                el.set("priority", "1")              # stiff against the fingers, as the table (so101.COLLISION)
            for key, value in spec.get("contact", {}).items():
                el.set(key, value)
                if key in ("solref", "solimp"):
                    el.set("priority", "2")          # the soft object's softness wins over the pads' stiffness
        if spec.get("inner") is not None and not thing.get("free", True):
            ix, iy = spec["inner"]
            ET.SubElement(body, "site", name=f"{thing['name']}_drop", pos=_fmt([0, 0, 0.01]),
                          size=_fmt([ix, iy, 0.005]), type="box", rgba="0 1 0 0", group="4")
    contact = ET.SubElement(root, "contact")
    for b1, b2 in so101.SELF_COLLISION_EXCLUDE:
        ET.SubElement(contact, "exclude", body1=b1, body2=b2)
    root.append(actuator)
    return ET.tostring(root, encoding="unicode")


def default_light():
    """The illumination of our room: bright, diffuse ceiling light (the images of the robot are bright with soft
    shadows)."""
    return dict(ambient=0.40, head=0.35, main=dict(pos=[0.3, -0.2, 1.6], dir=[-0.05, 0.1, -1.0],
                                                   diffuse=[0.55, 0.55, 0.53], castshadow=True), extra=[])
