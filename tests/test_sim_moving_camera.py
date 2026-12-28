"""sim/moving_camera.py: times at which the external camera is displaced, and visibility of object and container."""
from types import SimpleNamespace

import numpy as np
import pytest

from sim import exam, tasks
from sim.moving_camera import MovingCamera

mujoco = pytest.importorskip("mujoco")


class Clock:
    now = 100.

    def __call__(self):
        return self.now


@pytest.fixture(scope="module")
def env():
    from sim.env import SimEnv
    env = SimEnv(tasks.fish_scene(tasks.DEMO_PLACEMENT), render=False)
    env.reset(tasks.HOME, settle_s=0.)
    yield env
    env.close()


def stand_in(env):
    io = SimpleNamespace(robot=SimpleNamespace(env=env), clock=Clock())
    return SimpleNamespace(io=io, runtime=SimpleNamespace(executing=False))


def seen_from(env):
    camera = env.model.camera("column").id
    turn = env.data.cam_xmat[camera].reshape(3, 3)
    return dict(pos=env.data.cam_xpos[camera].copy(), xyaxes=[*turn[:, 0], *turn[:, 1]], fovy=env.model.cam_fovy[camera])


def test_the_camera_moves_after_the_first_block_and_then_again_and_again(env):
    owner = stand_in(env)
    moving, places = MovingCamera(owner, 5.), [seen_from(env)["pos"]]
    steps = ((False, 0., 0), (True, 1., 1), (True, 3., 1), (True, 2., 2), (True, 1., 2), (True, 9., 3))
    for executing, seconds, moves in steps:
        owner.runtime.executing = executing
        owner.io.clock.now += seconds
        moving.before_capture()
        assert moving.moves == moves
        places.append(seen_from(env)["pos"])
    moved = [np.linalg.norm(b - a) > .01 for a, b in zip(places, places[1:])]
    assert moved == [False, True, False, True, False, True]


def test_it_sees_the_thing_and_the_container_from_every_place(env):
    owner = stand_in(env)
    owner.runtime.executing = True
    moving = MovingCamera(owner, 0.)                          # 0: before every image
    for _ in range(20):
        moving.before_capture()
        assert exam._in_picture(seen_from(env), [env.pose("fish")[0], env.pose("box")[0]], margin=20)


def test_the_places_come_from_the_trials_seed(env):
    def places(seed):
        owner = stand_in(env)
        owner.runtime.executing = True
        moving = MovingCamera(owner, 0.)
        moving.reset(seed)
        out = []
        for _ in range(3):
            moving.before_capture()
            out.append(seen_from(env)["pos"])
        return np.array(out)
    assert np.allclose(places(1), places(1)) and not np.allclose(places(1), places(2))
