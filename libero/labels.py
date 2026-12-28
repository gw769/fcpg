"""Training labels of the object localization network and of the goal offset network, rendered by the simulator from
recorded episodes (exam.py --record).

usage: python labels.py FOLDER [FOLDER ...] --models models [--renders 24]

For the object localization network, finder.npz in every ep_* folder: for every patch of the wrist image, the fraction
covered by an object that still has to be grasped, the position of the object centre within the patch, and its depth.
For the network that estimates the offset of a grasped object from its goal position, a folder ov_* beside every ep_*:
the moment before the release is rendered again with gripper and object displaced together to positions around the goal.
From the demonstrations alone, the network would learn that an object close to the table is at its goal. Afterwards
extract.py computes the features of these images.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

from fcpg_libero import vision
from fcpg_libero.control import OPEN, TIP, axis_angle, rotation
from fcpg_libero.finder import CELL, CENTRES, GRID_H, GRID_W, KINDS
from fcpg_libero.planner import HEIGHT, WIDTH, picture_axes

EYE = "robot0_eye_in_hand"


class Scene:
    """The scene of one task; states of recorded episodes are loaded into it, nothing is simulated."""

    def __init__(self, suite, t):
        from exam import suites
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        task = suites("occ" if suite.endswith("_occluded") else "libero")[suite].get_task(t)
        file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        self.env = OffScreenRenderEnv(bddl_file_name=file, camera_heights=HEIGHT, camera_widths=WIDTH,
            camera_names=[EYE])
        self.env.seed(0)
        self.env.reset()
        self.inner, self.words = self.env.env, task.name
        self.goals = [list(g) for g in self.inner.parsed_problem["goal_state"]]

    def put(self, state):
        self.env.sim.set_state_from_flattened(state)
        self.env.sim.forward()
        self.model, self.data = self.env.sim.model._model, self.env.sim.data._data
        return self

    def true(self, goal):
        return bool(self.inner._eval_predicate(goal))

    def held(self, thing):
        return bool(self.inner._check_grasp(self.inner.robots[0].gripper, self.inner.objects_dict[thing]))

    def body(self, name):
        """the bodies of an object"""
        parts = {self.inner.obj_body_id[name]}
        for b in range(self.model.nbody):
            if self.model.body_parentid[b] in parts:
                parts.add(b)
        return np.flatnonzero(np.isin(self.model.geom_bodyid, list(parts)))

    def where(self, region):
        """the position of an object, or of a region of one"""
        if region in self.inner.obj_body_id and region not in self.inner.object_sites_dict:
            return self.data.xpos[self.inner.obj_body_id[region]].copy()
        return self.data.site_xpos[self.model.site(region).id].copy()


def to_pick_up(scene, states, shut, kinds):
    """the labels of one episode, see train_finder.py. None while the gripper is closed, and none before the stove is on
    or the drawer is open, if the task requires this first."""
    place, rows, xy = {}, [], np.stack(np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT)), -1).astype(float)
    for g in scene.goals if "push" not in scene.words else ():
        if len(g) == 3 and g[0] in ("on", "in"):
            place.setdefault(g[1], []).append(g)
    first = [g for g in scene.goals if g[0] == "turnon"]
    if "open" in scene.words:
        first += [["open", g[2]] for g in scene.goals if g[0] == "in"]
    cells = lambda v: v.reshape(GRID_H, CELL, GRID_W, CELL, -1).sum((1, 3)).reshape(GRID_H * GRID_W, -1)
    for state, closed in zip(states, shut):
        share = np.zeros((KINDS, 300))
        most = np.zeros((KINDS, 300))
        offset = np.zeros((KINDS, 300, 2))
        depth = np.zeros((KINDS, 300))
        left = []
        scene.put(state)
        if not closed and all(scene.true(g) for g in first):
            left = [o for o in place if not all(scene.true(g) for g in place[o])]
        seen = scene.env.sim.render(WIDTH, HEIGHT, camera_name=EYE, segmentation=True)[::-1] if left else None
        for o in left:
            mask = ((seen[..., 0] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(seen[..., 1], scene.body(o))).astype(float)
            k, n, eye = kinds.index(o.rsplit("_", 1)[0]), cells(mask)[:, 0], scene.model.camera(EYE).id
            # two objects of one type in a patch: the larger area
            mine = n > most[k]
            share[k] += n
            most[k][mine] = n[mine]
            offset[k][mine] = ((cells(mask[..., None] * xy) / np.maximum(n, 1)[:, None] - CENTRES) / CELL)[mine]
            away = scene.data.xipos[scene.inner.obj_body_id[o]] - scene.data.cam_xpos[eye]
            depth[k][mine] = -scene.data.cam_xmat[eye].reshape(3, 3)[:, 2] @ away
        rows.append((np.clip(np.round(255 * share / CELL**2), 0, 255).astype(np.uint8),
            np.clip(np.round(254 * offset), -127, 127).astype(np.int8), depth.astype(np.float16), bool(left)))
    return dict(zip(("fraction", "offset", "depth", "looked"), map(np.stack, zip(*rows))))


def reach(scene, joints, p, R, rounds=30):
    """solves for the seven joint positions that bring the fingertip midpoint to p with orientation R -> whether a
    solution was found"""
    m, d, site = scene.model, scene.data, scene.model.site(TIP).id
    low, high = m.jnt_range[[m.joint(f"robot0_joint{i}").id for i in range(1, 8)]].T
    dofs = [m.joint(f"robot0_joint{i}").dofadr[0] for i in range(1, 8)]
    Jp = np.zeros((3, m.nv))
    Jr = np.zeros((3, m.nv))
    for _ in range(rounds):
        off = np.concatenate((p - d.site_xpos[site], axis_angle(R @ d.site_xmat[site].reshape(3, 3).T)))
        if np.linalg.norm(off[:3]) < 0.002 and np.linalg.norm(off[3:]) < 0.02:
            return True
        mujoco.mj_jacSite(m, d, Jp, Jr, site)
        J = np.vstack((Jp, Jr))[:, dofs]
        d.qpos[joints] = np.clip(d.qpos[joints] + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), off), low, high)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
    return False


def around_the_place(scene, states, many, rng):
    """-> images, rows (see train_place.drawn), {goal: release position relative to the centre of the goal region (m, on
    the table)}"""
    last, out, rows, put = {}, [], [], {}
    goals = [g for g in scene.goals if len(g) == 3 and g[0] in ("on", "in") and g[1] in scene.inner.objects_dict
        and "microwave" not in g[2]]
    for state in states:
        scene.put(state)
        last.update({i: (state, scene.where(g[2])) for i, g in enumerate(goals) if scene.held(g[1])})
    for i, (state, place) in last.items():
        m = scene.put(state).model
        d = scene.data
        address = scene.env.sim.model.get_joint_qpos_addr(scene.inner.objects_dict[goals[i][1]].joints[-1])[0]
        site = m.site(TIP).id
        eye = m.camera(EYE).id
        joints = [m.joint(f"robot0_joint{k}").qposadr[0] for k in range(1, 8)]
        qpos = d.qpos.copy()
        p0 = d.site_xpos[site].copy()
        R0 = d.site_xmat[site].reshape(3, 3).copy()
        x0 = qpos[address:address + 3].copy()
        w0 = qpos[address + 3:address + 7].copy()
        put[i] = (x0[:2] - place[:2]).round(5).tolist()
        for _ in range(many):
            far = 0.11 * rng.random() ** 0.7
            way = rng.uniform(0, 2 * np.pi)
            up = 0.12 * rng.random() ** 1.5
            yaw = float(np.clip(rng.normal(0, 0.2), -0.5, 0.5))
            if goals[i][0] == "in" and far > 0.035:                 # over the rim
                up = max(up, 0.05 + 0.04 * rng.random())
            turn = rotation(np.append(np.clip(rng.normal(0, 0.05, 2), -0.12, 0.12), 0)) @ rotation((0, 0, yaw))
            d.qpos[:] = qpos
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            if not reach(scene, joints, x0 + (far * np.cos(way), far * np.sin(way), up) - turn @ (x0 - p0),
                    turn @ R0):
                continue
            turn, w = d.site_xmat[site].reshape(3, 3) @ R0.T, np.zeros(4)
            d.qpos[address:address + 3] = x = d.site_xpos[site] + turn @ (x0 - p0)
            mujoco.mju_mat2Quat(w, turn.reshape(-1))
            mujoco.mju_mulQuat(d.qpos[address + 3:address + 7], w.copy(), w0)
            scene.env.sim.forward()
            axes = picture_axes(d.cam_xmat[eye])
            seen = scene.env.sim.render(WIDTH, HEIGHT, camera_name=EYE)[::-1]
            out.append(vision.resize(np.ascontiguousarray(seen)))
            rows.append((*(axes @ (x[:2] - place[:2])), x[2] - x0[2], i, 0.0, yaw,
                np.arctan2(axes[0, 1], axes[0, 0])))
    return out, rows, put


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--renders", "--drawn", dest="drawn", type=int, default=24,
        help="rendered images per goal position")
    args = ap.parse_args()
    take, tasks = json.loads((args.models / "planner.json").read_text())["take"], {}
    for p in (p for f in args.folders for p in sorted(f.glob("ep_*")) if not (p / "finder.npz").exists()):
        meta = json.loads((p / "meta.json").read_text())
        tasks.setdefault((meta["suite"], meta["task_index"]), []).append((p, meta))
    for (suite, t), episodes in sorted(tasks.items()):
        scene = Scene(suite, t)
        for folder, meta in episodes:
            with np.load(folder / "data.npz") as d:
                states, commands = d["state"], d["cmd"]
            shut = [k > 0 and commands[5 * k - 1, 7] < OPEN / 2 for k in range(len(states))]
            pictures, rows, put = around_the_place(scene, states, args.drawn, np.random.default_rng(meta["job"]))
            n = len(pictures) // 2 * 2
            # two images share one row of the file, as the two cameras of an episode
            if n:
                out = folder.with_name(folder.name.replace("ep_", "ov_", 1))
                out.mkdir(exist_ok=True)
                both = np.stack(pictures[:n]).reshape(n // 2, 2, vision.INPUT_H, vision.INPUT_W, 3)
                np.save(out / "pictures.npy", both)
                about = dict(task=meta["task"], job=meta["job"], over=np.array(rows[:n]).round(5).tolist(), put=put)
                (out / "meta.json").write_text(json.dumps(about))
            if meta["task"] in take:
                kinds = list(take[meta["task"]]["things"])
                np.savez_compressed(folder / "finder.npz", **to_pick_up(scene, states, shut, kinds))
        scene.env.close()
        print(suite, t, len(episodes), "episodes", flush=True)


if __name__ == "__main__":
    main()
