"""Renders the fish scene from both cameras at HOME and at inverse-kinematics configurations above the fish into one
sheet, for comparison with the images of the robot.

  MUJOCO_GL=egl python scripts/sim_check_scene.py OUT.png
"""
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import tasks  # noqa: E402
from sim.env import SimEnv  # noqa: E402
from sim.ik import IK, down_frame  # noqa: E402
from sim.scene import TABLE_Z  # noqa: E402


def main():
    out = Path(sys.argv[1])
    scene = tasks.fish_scene(tasks.DEMO_PLACEMENT)
    env = SimEnv(scene)
    ik = IK(env.model, env.qadr, env.dadr, env.ranges, env.site)
    env.reset(tasks.HOME, settle_s=0.6)
    fish, _ = env.pose("fish")
    home_q = env.to_radians(tasks.HOME)
    poses = [("HOME", tasks.HOME)]
    yaw = tasks.DEMO_PLACEMENT["yaw"] + math.pi / 2           # closing direction across the body of the fish
    azimuth = math.atan2(fish[1], fish[0])
    for label, height, tilt in (("above 15 cm", 0.15, 0.35), ("above 6 cm", 0.06, 0.25), ("grasp", 0.016, 0.2)):
        target = np.array([fish[0] + 0.02 * math.cos(tasks.DEMO_PLACEMENT["yaw"]),
                           fish[1] + 0.02 * math.sin(tasks.DEMO_PLACEMENT["yaw"]), TABLE_Z + height])
        q5, ep, er = ik.solve(target, down_frame(yaw, tilt, azimuth), home_q[:5])
        units = env.to_units(np.append(q5, env.to_radians(np.array([0, 0, 0, 0, 0, 35.0]))[5]))
        print(label, "ik error", round(ep * 1000, 1), "mm", round(math.degrees(er), 1), "deg", "units", np.round(units, 1))
        poses.append((label, units))
    tiles = []
    for label, units in poses:
        env.reset(units, settle_s=0.4)
        for cam in ("wrist", "column"):
            img = Image.fromarray(env.render(cam)).resize((320, 240))
            ImageDraw.Draw(img).text((6, 6), f"{label} {cam}", fill=(255, 255, 0))
            tiles.append(img)
        print(label, "readback", np.round(env.readback(), 1), "tcp", np.round(env.tcp()[0], 3),
              "fish", np.round(env.pose("fish")[0], 3), "contacts", env.data.ncon)
    sheet = Image.new("RGB", (640, 240 * len(poses)))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 2) * 320, (i // 2) * 240))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
