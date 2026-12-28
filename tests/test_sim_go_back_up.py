"""sim/driver.py: after the release, the arm retreats along its path of descent before the success is evaluated."""
from types import SimpleNamespace

import numpy as np
import pytest

from sim.driver import System


def ended_at(heights_mm):
    """The final height (mm) of the arm; joint 1 represents the height, joint 6 (the gripper) is unchanged."""
    goals, camera = [], SimpleNamespace(jaw=lambda q: np.stack([0 * q[:, 0], 0 * q[:, 0], q[:, 0] / 1000.0], 1))
    blocks = [dict(truth=dict(q=[h, 0, 0, 0, 0, 40.0])) for h in heights_mm]
    robot = SimpleNamespace(goal=np.array([heights_mm[-1], 0, 0, 0, 0, 55.0]), set_goal=lambda q: goals.append(np.array(q)))
    System._go_back_up(SimpleNamespace(np=np, clock=SimpleNamespace(sleep=lambda s: None)), robot, blocks, camera)
    assert all(g[5] == 55.0 for g in goals)
    return goals[-1][0] if goals else heights_mm[-1]


@pytest.mark.parametrize("heights, top", (([5, 60, 66, 40, 26], 66), ([5, 40, 66, 66, 26, 30, 28], 66), ([5, 70, 72, 24, 28, 27], 72)))
def test_it_goes_up_also_when_the_jaws_moved_while_opening(heights, top):
    assert ended_at(heights) == top


@pytest.mark.parametrize("heights, top", (([2, 1, 0, 90, 95, 30], 95), ([20, 28, 36, 44, 52, 60, 30], 60), ([30, 31, 30], 31), ([30], 30)))
def test_it_goes_no_further_than_the_highest_point_of_the_way_down(heights, top):
    assert ended_at(heights) == top
