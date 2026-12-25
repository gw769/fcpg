"""Run one scripted episode and keep what a recording keeps, at 30 Hz.

Per frame t: the readback (joints at t, before the command), the command sent at t, the teacher's phase and the full
simulator state (qpos), from which both camera pictures of any frame can be drawn again later.
"""
from __future__ import annotations

import time

import numpy as np

from .env import FPS, SimEnv
from .teacher import PHASES, Teacher


def run_episode(scene, seed, *, target, container, home_units, style=None, max_seconds=40.0, settle_s=0.5,
                render=False):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    env = SimEnv(scene, render=render)
    env.reset(home_units, settle_s=settle_s)
    teacher = Teacher(env, rng, target, container, home_units=home_units, style=style)
    readback, commands, phases, qpos = [], [], [], []
    for cmd, phase in teacher.run():
        readback.append(env.readback())
        commands.append(np.asarray(cmd, dtype=np.float64))
        phases.append(PHASES.index(phase))
        qpos.append(env.state())
        env.step(cmd)
        if len(commands) >= max_seconds * FPS:
            teacher.failure = teacher.failure or "too_long"
            break
    # the last readback and state after the last command
    readback.append(env.readback())
    qpos.append(env.state())
    success = (teacher.failure is None and (env.inside(target, container) if container is not None
                                             else lifted_and_back(env, target)))
    return dict(
        readback=np.asarray(readback, np.float32), commands=np.asarray(commands, np.float32),
        phases=np.asarray(phases, np.int8), qpos=np.asarray(qpos, np.float64),
        success=bool(success), failure=teacher.failure if not success and teacher.failure else (None if success else "not_in_container"),
        retries=teacher.retries, style=teacher.p, wall_seconds=time.time() - t0, env=env)


def lifted_and_back(env, target):
    """Lift task: it was held up during the episode (the teacher checked) and rests on the table again."""
    pos, _ = env.pose(target)
    return not any(env.pad_contacts(target))
