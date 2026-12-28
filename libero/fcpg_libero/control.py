"""Conversion of the commands of the Actor (seven joint targets and the gripper opening, at 10 Hz) to the actions of
LIBERO's own controller (OSC_POSE, at 20 Hz), so that the arm moves as in the LIBERO demonstrations.
"""
import mujoco
import numpy as np

OPEN = 0.08                               # gripper completely open (m)
TIP = "gripper0_grip_site"                # the fingertip midpoint


def axis_angle(R):
    """rotation matrix -> axis times angle (rad)"""
    angle = float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))
    if angle < 1e-8:
        return np.zeros(3)
    v = np.array((R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]))
    if np.pi - angle < 1e-4:                                  # close to half a turn: the axis from R + 1
        axis = np.sqrt(np.clip((np.diag(R) + 1) / 2, 0.0, None))
        axis *= np.sign(v + (v == 0))
        return angle * axis / max(np.linalg.norm(axis), 1e-9)
    return angle * v / (2 * np.sin(angle))


def rotation(vector):
    """axis times angle (rad) -> rotation matrix"""
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    k = np.asarray(vector, np.float64) / angle
    K = np.array(((0, -k[2], k[1]), (k[2], 0, -k[0]), (-k[1], k[0], 0)))
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


class JointTargetToOSC:
    """One instance per simulation. LIBERO creates a new simulation at every reset, so the model is looked up again each
    time."""

    def __init__(self, env):
        controller = env.env.robots[0].controller
        if controller.name != "OSC_POSE" or not controller.use_delta:
            raise ValueError(f"expected LIBERO's delta OSC_POSE controller, got {controller.name}")
        self.env, self.model = env, None
        self.scale = np.asarray(controller.output_max, np.float64)

    def pose(self, data):
        return data.site_xpos[self.site].copy(), data.site_xmat[self.site].reshape(3, 3).copy()

    def goal(self, command):
        """pose of the gripper (position, orientation) at the joint targets of the command"""
        model, data = self.env.sim.model._model, self.env.sim.data._data
        if model is not self.model:
            self.model, self.scratch = model, mujoco.MjData(model)
            self.qpos = np.asarray(self.env.env.robots[0]._ref_joint_pos_indexes)
            self.site = model.site(TIP).id
        self.scratch.qpos[:] = data.qpos
        self.scratch.qpos[self.qpos] = np.asarray(command[:7], np.float64)
        mujoco.mj_kinematics(model, self.scratch)
        return self.pose(self.scratch)

    def action(self, command):
        """command [8] -> action of the controller [7]: the displacement from the current pose to the goal, in units of
        the largest step; gripper +1 close, -1 open"""
        p, R = self.goal(command)
        p_now, R_now = self.pose(self.env.sim.data._data)
        delta = np.concatenate([p - p_now, axis_angle(R @ R_now.T)]) / self.scale
        return np.append(np.clip(delta, -1.0, 1.0), 1.0 if command[7] < OPEN / 2 else -1.0)
