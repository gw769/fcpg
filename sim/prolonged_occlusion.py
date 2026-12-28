"""Prolonged occlusion: after the first action segment the arm executes random joint motions for a given time, returns
to the configuration in which the task was interrupted, and only then does the policy resume the task.

The motion is executed in action segments of 0.5 s through the runtime of the robot, so that joint readings, image
capture and memories continue as during the task; only the commands originate here. Together with sim/cover.py the
cameras are occluded during the motion and to the end of the trial: the occlusion then lasts `seconds` plus the return
motion and the duration of the task. Without sim/cover.py it is the control condition: the same motion with both
cameras available.

The arm moves between random configurations with the fingertips 17 to 28 cm above the table, at up to 20 units per
second and joint. The paths are straight lines in joint space; between the random configurations the fingertips remain
at least 15 cm above the table. The motion must not change the scene, because the system could not observe the change:
all paths keep a distance of 2 cm between the gripper and the objects, according to the ground truth of the simulation,
or, if the gripper is closer to an object at the interruption, a distance that does not decrease. The arm returns on the
path on which it left. All paths are checked in advance with the safety checks of the robot. If these checks
nevertheless stop a motion (the measured container is in the way), the arm goes back and moves to another configuration.

Recorded are the displacement of the target object during the motion and, for every segment, the error of the LeWM's
prediction of the joint trajectory: the prediction error as a function of the time since the onset of the occlusion.
"""
from __future__ import annotations

from itertools import islice

import numpy as np

SOURCE = "v21_actor_explore"                    # the runtime's label of commands that do not come from the policy
STEP = 2.                                       # units per 0.1 s
POSES, CANDIDATES = 6, 40
LOW, HIGH = np.array((-45., -85., 0., 0., -90.)), np.array((45., 10., 95., 95., 10.))
CLEAR = 0.15                                    # m: fingertips above the table between the random configurations
DISTANCE = 0.02                                 # m between the gripper and the objects


def along(a, b):
    """-> the configuration at a path length (units, maximum norm) between two configurations, and the whole length"""
    length = float(np.abs(b - a).max())
    return (lambda s: a + np.minimum(np.atleast_1d(s) / max(length, 1e-6), 1.)[:, None] * (b - a)), length


class Scene:
    """The scene in its present state, for checking configurations of the arm: ground truth, not available to the
    system."""
    def __init__(self, robot, grip):
        import mujoco

        from . import exam, fingers
        self.mujoco, self.env, self.grip, self.table_z = mujoco, robot.env, grip, exam.TABLE_Z
        model = self.env.model
        self.data = mujoco.MjData(model)
        with robot.lock:
            self.data.qpos[:] = self.env.data.qpos
        self.fingers = {model.body("gripper").id: fingers.body_points("fixed"),
                        model.body("moving_jaw_so101_v1").id: fingers.body_points("moving")}
        geoms = lambda bodies: [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies
                                and (model.geom_contype[g] or model.geom_conaffinity[g])]
        self.gripper = geoms({model.body("wrist").id, *self.fingers})
        self.objects = geoms(set(self.env.body.values()))

    def move(self, q):
        self.data.qpos[self.env.qadr] = self.env.to_radians(np.append(q, self.grip))
        self.mujoco.mj_kinematics(self.env.model, self.data)

    def height(self, q):
        """of the lowest point of the fingers above the table (m)"""
        self.move(q)
        return min(float((self.data.xpos[b] + p @ self.data.xmat[b].reshape(3, 3).T)[:, 2].min())
                   for b, p in self.fingers.items()) - self.table_z

    def distance(self, q, limit=0.05):
        """between the gripper and the nearest object or container (m), at most `limit`"""
        pairs = [(a, b) for a in self.gripper for b in self.objects]
        out = {}
        for shift in (0., 0.1, -0.1, 0.2):                      # exactly zero is a failure of the distance computation
            self.move(q + shift)
            out.update({ab: self.mujoco.mj_geomDistance(self.env.model, self.data, *ab, limit, None) for ab in pairs})
            pairs = [ab for ab in pairs if out[ab] == 0.]
            if not pairs:
                break
        return min(out.values())


class RandomMotion:
    wants_command_offsets = True

    def __init__(self, owner, seconds):
        self.owner, self.seconds = owner, float(seconds)

    def __call__(self, state, command_offsets):
        """The next five commands on the path; if the safety checks of the robot do not admit them, the arm holds its
        configuration. The gripper opening is unchanged."""
        path = self.path(self.at + STEP * np.arange(1, 6))
        commands = state.q.new_tensor(np.concatenate((path, np.full((5, 1), self.grip)), 1))[None]
        try:
            self.owner.runtime._physical(state.q, commands)
        except RuntimeError:
            self.refused = True
            return state.q[:, None].repeat(1, 5, 1)
        return commands

    def run(self, seed):
        """-> record of the motion: begin and end (s), path length (units, summed over the five arm joints), number of
        paths on which the arm was stopped, displacements of gripper and object (mm), and for every action segment its
        time and prediction error"""
        owner, clock = self.owner, self.owner.io.clock
        rng = np.random.default_rng([20261228, int(seed)])
        start, self.grip = np.asarray(owner.io.robot.goal, float)[:5].copy(), float(owner.io.robot.goal[5])
        gripper, target = self._gripper(), self._object()
        poses, ways, first = self._poses(rng, start)
        self.began, self.blocks, self.way, stopped = clock(), [], 0., 0

        def step(here, there):
            nonlocal stopped
            if self._go(poses[here], poses[there]):
                return there
            stopped += 1
            if len(ways[here]) > 1:                             # this path is blocked; at least one remains
                ways[here].remove(there)
            self._back(poses[here])
            return here
        for here in first:
            if self._go(start, poses[here]):
                break
            stopped += 1
            self._back(start)
        else:
            raise RuntimeError("the random motion is blocked at its start")
        end = here
        while clock() - self.began < self.seconds:
            here = step(here, int(rng.choice(ways[here])))
        moved_s = clock() - self.began
        while here != end:                                      # the arm returns on the path on which it left
            here = step(here, end if end in ways[here] else int(rng.choice(ways[here])))
            if clock() - self.began > self.seconds + 120.:
                raise RuntimeError("the random motion did not come back to the start")
        if not self._go(poses[end], start):
            raise RuntimeError("the random motion is blocked at its end")
        self._segment()                                         # the arm comes to rest at the last command
        moved = None if target is None else round(float(1000. * np.linalg.norm(self._object() - target)), 2)
        return dict(seconds=self.seconds, moved_s=round(moved_s, 1), began=self.began, ended=clock(),
                    way=round(self.way, 1), stopped=stopped, object_moved_mm=moved,
                    back_mm=round(float(1000. * np.linalg.norm(self._gripper() - gripper)), 2), blocks=self.blocks)

    def _go(self, a, b):
        """Action segments from one configuration to another. -> False if the arm was stopped on the way"""
        (self.path, length), self.at = along(a, b), 0.
        while self.at < length:
            if not self._segment():
                return False
        return True

    def _back(self, goal):
        """After a stop: from the last command that was admitted to a configuration"""
        if not self._go(self.path(self.at)[0], goal):
            raise RuntimeError("the random motion is blocked")

    def _segment(self):
        """One action segment of 0.5 s. -> False if the safety checks of the robot, here or before the execution, did
        not admit it"""
        import torch
        owner, self.refused = self.owner, False
        before = np.asarray(owner.io.robot.read_q(), float)[:5]
        owner.stop_event.clear()
        with torch.inference_mode():
            owner.bridge.plan_from_completed_observation(command_builder=self, action_source=SOURCE)
            result = owner.bridge.execute()
        sent = np.asarray(result["commands_position"], float)[-1, :5]
        self.way += float(np.abs(np.asarray(owner.io.robot.read_q(), float)[:5] - before).sum())
        self.blocks.append(dict(t=round(owner.io.clock() - self.began, 2),
                                **prediction_error(result, owner.kinematics)))
        if self.refused or np.abs(sent - self.path(self.at + 5 * STEP)[0]).max() > 0.5:
            return False
        self.at += 5 * STEP
        return True

    def _gripper(self):
        q = np.append(np.asarray(self.owner.io.robot.read_q(), float)[:5], self.grip)
        return np.asarray(self.owner.kinematics.forward_gripper_poses(q[None]), float)[0, :3, 3]

    def _object(self):
        """Ground truth, only for the record"""
        truth = getattr(self.owner.io.robot, "truth", None)
        return None if truth is None else np.asarray(truth()["fish"], float)

    def _poses(self, rng, start):
        """Random configurations; for each, those that can be reached from it on a straight path in joint space; and
        those that can be reached from the start."""
        scene = Scene(self.owner.io.robot, self.grip)

        def free(a, b, low=None):
            """Fingers higher than `low` above the table; distance from the objects at least 2 cm or not decreasing"""
            (path, length), most = along(a, b), -np.inf
            for q in path(np.append(np.arange(0., length, STEP), length)):
                if low is not None and scene.height(q) < low:
                    return False
                distance = scene.distance(q)
                if distance < min(DISTANCE, most - 0.001):
                    return False
                most = max(most, distance)
            return self._admitted(a, b)
        random = (rng.uniform(LOW, HIGH) for _ in range(4000))
        poses = list(islice((q for q in random if 0.17 < scene.height(q) < 0.28), CANDIDATES))
        first = list(islice((k for k, q in enumerate(poses) if free(start, q) and self._admitted(q, start)), POSES))
        rest = [k for k in range(len(poses)) if k not in first][:POSES - len(first)]
        poses, first = [poses[k] for k in first + rest], range(len(first))
        ways = [[j for j, b in enumerate(poses) if j != i and free(a, b, CLEAR)] for i, a in enumerate(poses)]
        ways = [[j for j in way if i in ways[j]] for i, way in enumerate(ways)]                 # in both directions
        keep = set(first[:1])                                   # connected over any number of paths
        while keep and not all(keep.issuperset(ways[i]) for i in keep):
            keep = keep.union(*(ways[i] for i in keep))
        if len(keep) < 3:
            raise RuntimeError("no paths for the random motion")
        order = {k: i for i, k in enumerate(sorted(keep))}
        ways = [[order[j] for j in ways[k]] for k in order]
        return [poses[k] for k in order], ways, [order[k] for k in first if k in order]

    def _admitted(self, a, b):
        """Whether the safety checks of the robot (joint limits, table, self-collision) admit the action segments from
        one configuration to another."""
        import torch
        path, length = along(a, b)
        for at in np.arange(0., length, 5 * STEP):
            q = np.append(path(at + STEP * np.arange(6)), np.full((6, 1), self.grip), 1)
            q = torch.as_tensor(q, dtype=torch.float32, device=self.owner.device)[None]
            try:
                self.owner.runtime._physical(q[:, 0], q[:, 1:])
            except RuntimeError:
                return False
        return True


def prediction_error(result, kinematics):
    """Deviation of the predicted from the measured joint trajectory of an executed action segment"""
    predicted, measured = result.get("predicted_q_path"), result.get("measured_q_path")
    if predicted is None or measured is None or len(measured) != 6:
        return {}
    measured = np.asarray(measured, float)[1:]
    place = lambda q: np.asarray(kinematics.forward_gripper_poses(q), float)[:, :3, 3]
    out = {}
    for name, path in (("", np.asarray(predicted, float)[0, 1:]),
                       ("commands_", np.asarray(result["commands_position"], float))):
        out[name + "units"] = round(float(np.abs(path - measured).mean()), 4)
        out[name + "mm"] = round(float(1000. * np.linalg.norm(place(path) - place(measured), axis=1).mean()), 3)
    return out
