"""sim/prolonged_occlusion.py: the arm moves for the given time and returns, also if a path is blocked, without coming
close to the objects; and the target input of the Actor (fcpg/v21_target_token.py) remains finite in all configurations
on the way."""
import threading
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")

from fcpg.v21_target_token import TargetToken               # noqa: E402
from sim import tasks                                       # noqa: E402
from sim.env import SimEnv                                  # noqa: E402
from sim.prolonged_occlusion import RandomMotion, Scene, prediction_error           # noqa: E402

START = np.array((0., -40., 60., 40., -40., 31.))
NEAR = np.array((-27.7, 8.3, 30.2, 27.1, 1.6, 31.8))         # a configuration at the object, close to the table


class Arm:
    """An arm that tracks every command exactly. wall: limit of the pan joint, enforced only at execution."""
    def __init__(self, wall=None, start=START, fish=(0.30, 0.20)):
        self.q, self.now, self.goal, self.sent = start.copy(), 100., start.copy(), []
        self.wall, self.armed = wall, False
        self.runtime = SimpleNamespace(_physical=self.check)
        env = SimEnv(tasks.fish_scene(dict(x=fish[0], y=fish[1], yaw=0.0), tube=False), render=False)
        env.reset(start, settle_s=0.)
        self.io = SimpleNamespace(clock=lambda: self.now, robot=SimpleNamespace(
            read_q=lambda: self.q.copy(), goal=self.goal, env=env, lock=threading.Lock()))
        self.bridge = SimpleNamespace(plan_from_completed_observation=self.plan, execute=self.execute)
        self.kinematics = SimpleNamespace(forward_gripper_poses=lambda q: np.tile(np.eye(4), (len(q), 1, 1)))
        self.stop_event, self.device = threading.Event(), "cpu"

    def check(self, q, commands, **_):
        if self.armed and self.wall is not None and float(commands[..., 0].max()) > self.wall:
            raise RuntimeError("the wall")

    def plan(self, command_builder, action_source):
        self.armed = True
        state = SimpleNamespace(q=torch.as_tensor(self.q, dtype=torch.float32)[None])
        self.commands = command_builder(state, None)[0].double().numpy()

    def execute(self):
        before, self.q, self.now = self.q, self.commands[-1].copy(), self.now + 1.
        self.sent.append(self.commands)
        measured = np.concatenate((before[None], self.commands))
        return dict(predicted_q_path=measured[None] + 1., measured_q_path=measured, commands_position=self.commands)


@pytest.mark.parametrize("wall", [None, 12.])
def test_it_moves_for_the_time_and_comes_back(wall):
    arm = Arm(wall)
    motion = RandomMotion(arm, 60.)
    record = motion.run(seed=3)
    assert record["moved_s"] >= 60. and arm.now - 100. >= record["moved_s"]
    assert np.abs(arm.q - START).max() < 1e-3               # the configuration at the interruption
    sent = np.concatenate(arm.sent)
    assert np.abs(sent[:, 5] - START[5]).max() < 1e-4       # constant gripper opening
    assert record["way"] > 200. and np.ptp(sent[:, 0]) > 10.
    assert np.abs(np.diff(sent, axis=0)).max() < 2.01       # at most 20 units per second
    if wall is not None:
        assert sent[:, 0].max() <= wall
    assert len(record["blocks"]) == len(arm.sent) and record["blocks"][0]["units"] == pytest.approx(1.)


@pytest.mark.parametrize("fish, start_mm", [((0.33, 0.05), (20., 50.)), ((0.29, 0.06), (0., 10.))])
def test_the_gripper_keeps_its_distance_from_the_objects(fish, start_mm):
    arm = Arm(start=NEAR, fish=fish)
    RandomMotion(arm, 30.).run(seed=1)
    scene, way = Scene(arm.io.robot, NEAR[5]), np.concatenate((NEAR[None], *arm.sent))[:, :5]
    distance, height = (1000. * np.array([f(q) for q in way]) for f in (scene.distance, scene.height))
    assert start_mm[0] < distance[0] < start_mm[1] and height[0] < 60.
    first, last = np.flatnonzero(height > 150.)[[0, -1]]
    assert height[first:last].min() > 140.                  # never close to the table in between
    for part in (distance[:first], distance[last:][::-1]):  # 2 cm, or a distance that does not decrease
        assert (part >= np.minimum(20., np.maximum.accumulate(part)) - 1.5).all()


def test_the_same_seed_gives_the_same_motion():
    ways = []
    for _ in range(2):
        arm = Arm()
        RandomMotion(arm, 20.).run(seed=5)
        ways.append(np.concatenate(arm.sent))
    assert np.array_equal(*ways)
    assert tasks.HOME is not None


def test_no_error_without_a_measured_path():
    assert prediction_error({}, None) == {}


@pytest.mark.parametrize("line", [(np.nan, np.nan), (1., 0.)])
def test_the_target_input_is_finite_with_one_finger_above_the_other(line):
    token = TargetToken.__new__(TargetToken)
    token.camera = SimpleNamespace(jaw=lambda q: np.array([[.19, -.07, .30]]), jaw_line=lambda q: np.array([line]))
    token.frame = SimpleNamespace(goal_vectors=lambda jaws, goal: np.r_[1., .3, .4, np.zeros(5)])
    token.pan_scale, token.grasp_rad = 1., .1
    token.height_m = dict(fish=-.02, box=.05)
    token.reset()
    token.fish_xy, token.fish_direction, token.fish_whole = np.array((.24, .03)), np.array((-.97, .25)), True
    adapter = SimpleNamespace(latch=None, any_way=lambda: False, _wrist_fish_axis=lambda q, col_point=None: None,
                              _column_fish_point=lambda: None)
    token._fish = lambda adapter, targets: None
    out = token.read(adapter, {}, START)
    assert np.isfinite(out).all() and out[0] == 1. and out[3] == 1.
    assert (np.abs(out[5:7]).max() > 0.) == np.isfinite(line).all()
