"""Prolonged occlusion: after the first action segment the arm executes random joint motions for a given time, returns
to the configuration in which the task was interrupted, and only then does the policy resume the task.

The motion is executed in action segments of 0.5 s through the runtime of the robot, so that joint readings, image
capture and memories continue as during the task; only the commands originate here. Together with sim/cover.py the
cameras are occluded during the motion and to the end of the trial: the occlusion then lasts `seconds` plus the return
motion and the duration of the task. Without sim/cover.py it is the control condition: the same motion with both cameras
available.

The arm moves between random configurations with the fingertips 17 to 28 cm above the table, at up to 20 units per
second and joint. The configurations and the paths between them are checked in advance: at least 15 cm above the table,
and admitted by the safety checks of the robot. If these checks nevertheless stop a motion (the measured container is in
the way), the arm returns or moves to another configuration. For every segment, the error of the LeWM's prediction of
the joint trajectory is recorded: the prediction error as a function of the time since the onset of the occlusion.
"""
from __future__ import annotations

import numpy as np

SOURCE = "v21_actor_explore"                    # the runtime's label of commands that do not come from the policy
STEP = 2.                                       # units per 0.1 s
POSES = 6
LOW, HIGH = np.array((-45., -85., 0., 0., -90.)), np.array((45., 10., 95., 95., 10.))


class RandomMotion:
    wants_command_offsets = True

    def __init__(self, owner, seconds):
        self.owner, self.seconds = owner, float(seconds)

    def __call__(self, state, command_offsets):
        """Five commands towards the next configuration or, where the safety checks of the robot do not admit the
        motion, back to the previous one or to any other; the gripper opening is unchanged."""
        q = state.q[0].detach().double().cpu().numpy()
        steps = np.arange(1, 6)[:, None] * STEP
        for k in (self.goal, self.origin, *range(len(self.poses))):
            if k in self.closed:
                continue
            path = q[:5] + np.clip(self.poses[k] - q[:5], -steps, steps)
            commands = state.q.new_tensor(np.concatenate((path, np.full((5, 1), self.grip)), 1))[None]
            try:
                self.owner.runtime._physical(state.q, commands)
            except RuntimeError:
                continue
            self.goal = k
            return commands
        self.held, self.closed = self.held + 1, set()           # no admissible path: hold for this segment
        return state.q[:, None].repeat(1, 5, 1)

    def run(self, seed):
        """-> record of the motion: begin and end (s), path length (units, summed over the five arm joints), number of
        reversals, and for every action segment its time and prediction error"""
        owner, clock = self.owner, self.owner.io.clock
        rng = np.random.default_rng([20261228, int(seed)])
        self.grip = float(owner.io.robot.goal[5])
        start = np.asarray(owner.io.robot.read_q(), float)[:5]
        self.poses, ways = self._poses(rng, start)
        began, blocks, here, self.way, self.held, turned = clock(), [], 0, 0., 0, 0

        def step(there):
            nonlocal turned
            arrived = self._go(here, there, blocks, began)
            if arrived != there:
                turned += 1
                if len(ways[here]) > 1:                         # this path is blocked; at least one remains
                    ways[here].remove(there)
            return arrived
        while clock() - began < self.seconds:
            here = step(int(rng.choice(ways[here])))
        moved_s = clock() - began
        while here != 0:                                        # back to the configuration in which the policy was interrupted
            here = step(0 if 0 in ways[here] else int(rng.choice(ways[here])))
            if clock() - began > self.seconds + 120.:
                raise RuntimeError("the random motion did not come back to the start")
        return dict(seconds=self.seconds, moved_s=round(moved_s, 1), began=began, ended=clock(), way=round(self.way, 1),
                    turned_back=turned, held=self.held, back_mm=self._off(start), blocks=blocks)

    def _go(self, origin, goal, blocks, began):
        """Action segments until the arm has reached a configuration: the target, or another one if the path to it is
        blocked. -> its index"""
        import torch
        owner = self.owner
        before = np.asarray(owner.io.robot.read_q(), float)[:5]
        self.origin, self.goal, self.closed = origin, goal, set()
        for _ in range(80):
            owner.stop_event.clear()
            with torch.inference_mode():
                owner.bridge.plan_from_completed_observation(command_builder=self, action_source=SOURCE)
                result = owner.bridge.execute()
            now = np.asarray(owner.io.robot.read_q(), float)[:5]
            step, before = np.abs(now - before), now
            self.way += float(step.sum())
            blocks.append(dict(t=round(owner.io.clock() - began, 2), **prediction_error(result, owner.kinematics)))
            if np.abs(self.poses[self.goal] - now).max() < 2.5:
                return self.goal
            if step.max() < 0.3:                                # the safety checks stopped the arm: path not admissible
                self.closed.add(self.goal)
            elif step.max() > 2.:
                self.closed = set()
        raise RuntimeError("the arm did not reach a pose of the random motion")

    def _off(self, start):
        place = lambda q: np.asarray(self.owner.kinematics.forward_gripper_poses(np.append(q, self.grip)[None]), float)[0, :3, 3]
        return round(float(1000. * np.linalg.norm(place(np.asarray(self.owner.io.robot.read_q(), float)[:5]) - place(start))), 2)

    def _poses(self, rng, start):
        """The start (0) and random configurations, and for each those that can be reached from it on a straight path in
        joint space."""
        from . import exam, fingers, tasks
        from .env import SimEnv
        env = SimEnv(tasks.fish_scene(dict(x=0.30, y=0.20, yaw=0.0), tube=False), render=False)
        points = [(env.model.body(b).id, fingers.body_points(f)) for b, f in
                  (("gripper", "fixed"), ("moving_jaw_so101_v1", "moving"))]

        def height(q):
            env.reset(np.append(q, self.grip), settle_s=0.0)
            return min(float((env.data.xpos[b] + p @ env.data.xmat[b].reshape(3, 3).T)[:, 2].min()) for b, p in points) - exam.TABLE_Z

        def free(a, b, low):
            path = a + np.linspace(0., 1., 13)[:, None] * (b - a)
            return all(self._admitted(q) for q in path) and all(height(q) > low for q in path)

        try:
            low = min(0.15, height(start) - 0.005)
            poses = [start]
            for _ in range(4000):
                q = rng.uniform(LOW, HIGH)
                if self._admitted(q) and 0.17 < height(q) < 0.28 and (len(poses) > 1 or free(start, q, low)):
                    poses.append(q)
                if len(poses) > POSES:
                    break
            ways = [[j for j in range(len(poses)) if j != i and free(poses[i], poses[j], low if 0 in (i, j) else 0.15)]
                    for i in range(len(poses))]
        finally:
            env.close()
        keep = {0}                                              # configurations reachable from the start over any number of paths
        while True:
            more = {j for i in keep for j in ways[i]} - keep
            if not more:
                break
            keep |= more
        if len(keep) < 3:
            raise RuntimeError("no random poses")
        order = sorted(keep)
        return [poses[i] for i in order], [[order.index(j) for j in ways[i] if j in keep] for i in order]

    def _admitted(self, q):
        """The safety checks of the robot for a configuration: joint limits, table, self-collision."""
        import torch
        state = torch.as_tensor(np.append(q, self.grip), dtype=torch.float32, device=self.owner.device)[None]
        try:
            self.owner.runtime._physical(state, state[:, None].repeat(1, 5, 1))
            return True
        except RuntimeError:
            return False


def prediction_error(result, kinematics):
    """Deviation of the predicted from the measured joint trajectory of an executed action segment"""
    predicted, measured = result.get("predicted_q_path"), result.get("measured_q_path")
    if predicted is None or measured is None or len(measured) != 6:
        return {}
    measured = np.asarray(measured, float)[1:]
    place = lambda q: np.asarray(kinematics.forward_gripper_poses(q), float)[:, :3, 3]
    out = {}
    for name, path in (("", np.asarray(predicted, float)[0, 1:]), ("commands_", np.asarray(result["commands_position"], float))):
        out[name + "units"] = round(float(np.abs(path - measured).mean()), 4)
        out[name + "mm"] = round(float(1000. * np.linalg.norm(place(path) - place(measured), axis=1).mean()), 3)
    return out
