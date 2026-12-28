"""The planner of one simulated arm: a cross-entropy method (CEM) over displacements of the gripper.

Grasping. The object localization network provides position and depth of the target object in the wrist image. The
Actor's next five commands and displaced copies of them are passed through the LeWM, which predicts the resulting joint
positions; from these, forward kinematics yields the position of the object in the wrist image. The candidate that
brings the object closest to the grasp position between the fingers is executed, and the gripper remains open as long as
the object would not be there.

Placement. A second network estimates the offset of the grasped object from its goal position. The same search reduces
this offset, and the gripper remains closed as long as the object would be released outside the goal region.

Without a detection, or while the arm is still approaching, the commands of the Actor are executed unchanged. Only the
joint positions and the kinematic model of the arm are read from the simulator; the grasp position between the fingers
and the placement tolerances (planner.json) were measured once on the LIBERO demonstrations and scene files.
"""
import json
from multiprocessing.connection import Client
from pathlib import Path

import mujoco
import numpy as np

from .control import OPEN, TIP

WIDTH, HEIGHT = 640, 480                   # the localization refers to a wrist image of this size
POPULATION, ELITES, ROUNDS = 32, 8, 3
# time steps of the prediction: closing of the gripper, and the next observation
CHECK = 3
END = 5
RAMP = np.array((0.2, 0.4, 0.6, 0.8, 1.0))  # a displacement is applied gradually over the five commands


class Line:
    """The connection of one arm to serve.py."""

    def __init__(self, socket):
        self.client = Client(str(socket), family="AF_UNIX")

    def __call__(self, **question):
        self.client.send(question)
        return self.client.recv()


class Hand:
    """The wrist camera and the fingertip midpoint, computed from the kinematic model and the joint positions."""

    def __init__(self, sim):
        m = self.model = sim.model._model
        self.sim, self.camera, self.tip = sim, m.camera("robot0_eye_in_hand").id, m.site(TIP).id
        self.focal = (HEIGHT / 2) / np.tan(np.radians(float(m.cam_fovy[self.camera])) / 2)
        joints = [m.joint(f"robot0_joint{i}") for i in range(1, 8)]
        self.qpos = [j.qposadr[0] for j in joints]
        self.dofs = [j.dofadr[0] for j in joints]
        self.scratch = mujoco.MjData(m)

    @property
    def now(self):
        return self.sim.data._data

    def pixel(self, data, point):
        x, y, z = (point - data.cam_xpos[self.camera]) @ data.cam_xmat[self.camera].reshape(3, 3)
        return None if -z <= 1e-3 else np.array((WIDTH / 2 + self.focal * x / -z, HEIGHT / 2 - self.focal * y / -z))

    def between_fingers(self):
        return self.pixel(self.now, self.now.site_xpos[self.tip])

    def point(self, pixel, depth):
        """a pixel of the wrist image and its depth -> the 3D point"""
        ray = np.array(((pixel[0] - WIDTH / 2) / self.focal, -(pixel[1] - HEIGHT / 2) / self.focal, -1.0))
        return self.now.cam_xpos[self.camera] + depth * self.now.cam_xmat[self.camera].reshape(3, 3) @ ray

    def later(self, postures, point):
        """[n, 7] arm configurations -> [n, 2]: position of a fixed 3D point in the wrist image of each"""
        d, out = self.scratch, np.full((len(postures), 2), 1e6)            # far away: behind the camera
        d.qpos[:] = self.now.qpos
        for k, q in enumerate(postures):
            d.qpos[self.qpos] = q
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_camlight(self.model, d)
            seen = self.pixel(d, point)
            if seen is not None:
                out[k] = seen
        return out

    def picture_response(self, q, point, step=1e-3):
        """[2, 7]: image Jacobian of a fixed 3D point in the wrist image (pixels per radian of every joint); None if the
        point is behind the camera"""
        d, out = self.scratch, np.zeros((2, 7))
        d.qpos[:] = self.now.qpos
        d.qpos[self.qpos] = q
        for k, a in enumerate(self.qpos):
            seen = []
            for sign in (1.0, -1.0):
                d.qpos[a] = q[k] + sign * step
                mujoco.mj_kinematics(self.model, d)
                mujoco.mj_camlight(self.model, d)
                seen.append(self.pixel(d, point))
            if seen[0] is None or seen[1] is None:
                return None
            d.qpos[a] = q[k]
            out[:, k] = (seen[0] - seen[1]) / (2 * step)
        return out

    def shifts(self, q):
        """-> [2, 7] Jacobian of the horizontal hand position (m per radian of every joint), and [7, 2] the joint
        displacement that moves the gripper by one metre along x and y at constant height and orientation"""
        d = self.scratch
        d.qpos[:] = self.now.qpos
        d.qpos[self.qpos] = q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        p, r = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, d, p, r, self.tip)
        J = np.vstack((p[:, self.dofs], r[:, self.dofs]))
        return J[:2], J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.eye(6)[:, :2])


def picture_axes(camera_orientation):
    """The directions "right" and "up" of an image taken from above, projected onto the table -> [2, 2], rows."""
    x = camera_orientation.reshape(3, 3)[:2, 0]
    x = x / max(float(np.linalg.norm(x)), 1e-6)
    return np.array((x, (-x[1], x[0])))


class Planner:
    def __init__(self, line, models, use_lewm=True):
        c = self.settings = json.loads((Path(models) / "planner.json").read_text())
        self.line, self.use_lewm = line, use_lewm
        self.lower, self.upper = np.array(c["lower"]), np.array(c["upper"])

    def start(self, sim, task):
        return Episode(self, sim, task)

    def forecast(self, q, commands):
        """commands [n, 5, 8] -> predicted joint positions, now and after each command [n, 6, 8]"""
        if self.use_lewm:
            return np.asarray(self.line(kind="forecast", commands=commands.astype(np.float32)), np.float64)
        here = np.repeat(q.astype(np.float32)[None, None], len(commands), 0)
        return np.concatenate((here, commands.astype(np.float32)), 1).astype(np.float64)

    def shifted(self, proposal, change):
        """the proposal with a gradually increasing joint displacement: [n, 7] -> [n, 5, 8]"""
        out = np.repeat(proposal[None], len(change), 0)
        out[:, :, :7] += RAMP[None, :, None] * change[:, None]
        return np.clip(out, self.lower, self.upper)


class Episode:
    """The planner of one episode: planner(q [8], the Actor's commands [n, 8], last gripper command) -> the five
    commands to execute"""

    def __init__(self, planner, sim, task):
        c = planner.settings
        self.p, self.c, self.hand, self.rng = planner, c, Hand(sim), np.random.default_rng(0)
        self.take, self.put = c["take"].get(task), c["put"].get(task)
        self.kept_open = self.kept_shut = 0
        self.things, self.kind = list(self.take["things"].values()) if self.take else [], 0

    def __call__(self, q, commands, jaw):
        q, proposal = np.asarray(q, np.float64), np.asarray(commands[:END], np.float64)
        chosen = self.put_down(q, proposal, jaw) if self.put else None
        if chosen is None:
            chosen = self.pick_up(q, proposal, jaw) if self.take else proposal
        return chosen

    def search(self, q, proposal, move, mean, cost):
        """Gripper displacements of up to `most` metres: 3 iterations of 32 samples, each centred on the 8 best of
        the previous one. -> commands, their predictions and costs; the first row is the proposal itself"""
        most = self.c["most_m"]
        mean = np.clip(mean, -most, most)
        spread = np.maximum(np.abs(mean) / 2, most / 6)
        commands = [proposal[None]]
        paths = [self.first]
        for _ in range(ROUNDS):
            some = mean + spread * self.rng.standard_normal((POPULATION - 1, 2))
            shift = np.clip(np.concatenate((mean[None], some)), -most, most)
            commands.append(self.p.shifted(proposal, shift @ move.T))
            paths.append(self.p.forecast(q, commands[-1]))
            best = np.argsort(cost(paths[-1]), kind="stable")[:ELITES]
            mean, spread = shift[best].mean(0), np.maximum(shift[best].std(0), self.c["least_spread_m"])
        paths = np.concatenate(paths)
        return np.concatenate(commands), paths, cost(paths)

    def pick_up(self, q, proposal, jaw):
        c, closing = self.c, bool(proposal[-1, 7] < OPEN / 2)
        middle = self.hand.between_fingers()
        found = self.p.line(kind="find", task=self.take["index"], channels=len(self.things), jaw=middle)
        if found is not None and found["channel"] != self.kind:
            self.kind, self.kept_open = found["channel"], 0
        on_its_way = np.abs(proposal[:, :7] - q[:7]).max() > c["on_its_way_rad"] and not closing
        if jaw < OPEN / 2 or found is None or on_its_way:
            return proposal
        point = self.hand.point(found["centre"], found["depth"])
        response = self.hand.picture_response(q[:7], point)
        if response is None:
            return proposal
        # position of the object in the image relative to the fingertip midpoint
        here = found["centre"] - middle
        goal = np.array(self.things[self.kind])
        # the grasp is invariant to a rotation of the gripper by half a turn
        goal[0] = np.copysign(goal[0], here[0])
        _, move = self.hand.shifts(q[:7])
        there = lambda path, k: self.hand.later(path[:, k, :7], point) - middle
        cost = lambda path: np.linalg.norm(there(path, END) - goal, axis=1)
        self.first = self.p.forecast(q, proposal[None])
        try:
            mean = np.linalg.solve(response @ move, goal - there(self.first, END)[0])
        except np.linalg.LinAlgError:
            mean = np.zeros(2)
        commands, paths, costs = self.search(q, proposal, move, mean, cost)
        best = int(np.argmin(costs))
        best = best if costs[best] <= costs[0] - c["least_gain_px"] else 0
        chosen = commands[best].copy()
        if closing:
            off = np.linalg.norm(there(paths[best:best + 1], CHECK)[0] - goal)
            wait = off > c["shut_within_px"] and self.kept_open < c["most_waits"]
            self.kept_open = self.kept_open + 1 if wait else 0
            if wait:
                chosen[:, 7] = q[7]
        return chosen

    def put_down(self, q, proposal, jaw):
        c, room = self.c, self.put["room"]
        if jaw > OPEN / 2:
            self.kept_shut = 0
            return None
        held, right, up, _, error = self.p.line(kind="place", task=self.put["index"])
        if held < 0.5 or np.hypot(right, up) > c["put_from_m"] or error > c["put_sure_m"]:
            return None
        off = picture_axes(self.hand.now.cam_xmat[self.hand.camera]).T @ np.array((right, up))
        J, move = self.hand.shifts(q[:7])
        opens = np.flatnonzero(proposal[:, 7] > OPEN / 2)
        when = int(opens[0]) if len(opens) else END
        there = lambda path, k: np.linalg.norm(off + (path[:, k, :7] - q[:7]) @ J.T, axis=1)
        self.first = self.p.forecast(q, proposal[None])
        if there(self.first, when)[0] <= c["put_good"] * room:
            return proposal

        def nearest(k):
            mean = -(off + (self.first[0, k, :7] - q[:7]) @ J.T)
            commands, _, costs = self.search(q, proposal, move, mean, lambda path: there(path, k))
            best = int(np.argmin(costs))
            return commands[best].copy(), float(costs[best])
        chosen, far = nearest(when) if when else (proposal, float(np.hypot(*off)))
        if len(opens) and self.kept_shut < c["put_most_waits"] and far > c["put_outside"] * room:
            chosen, _ = nearest(END)
            chosen[:, 7] = jaw
            self.kept_shut += 1
        return chosen.astype(np.float32)
