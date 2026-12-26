"""fcpg/mirrored_actor.py: with the container on the arm's right the Actor reads the scene left to right, and its answer
is turned back."""
from dataclasses import replace
from types import SimpleNamespace as N

import numpy as np
import pytest
import torch

from fcpg import model_files
from fcpg.blank_pictures import BlankPictures
from fcpg.mirrored_actor import Mirror
from fcpg.v21_core import V21Config, V21ResearchCore
from fcpg.v21_data import TaskVocabulary
from fcpg.v21_memory import VisualObservation
from fcpg.v21_mirror import mirrored

ZERO, PER_UNIT = np.radians([13., 0., 0., 0., 0., -10.]), np.radians([1.2, 1.07, .99, 1.05, 1.7, 1.1])


def to_hinges(units):
    return ZERO + np.asarray(units, np.float64) * PER_UNIT


MIRROR = Mirror(to_hinges)


def test_the_joints_are_those_of_the_mirrored_arm():
    from fcpg.so101_kinematics import SO101MuJoCoKinematics
    from fcpg.v21_hand_forecast import arm_points
    kinematics = SO101MuJoCoKinematics(model_files.REPO / 'third_party/so_arm100/Simulation/SO101/so101_new_calib.xml')
    units = torch.from_numpy(np.random.default_rng(0).uniform((-60, -80, -50, -20, -90, 10), (60, 40, 60, 90, 0, 60), (30, 6)))
    turned = MIRROR.joints(units)
    torch.testing.assert_close(MIRROR.joints(turned), units)
    for here, there in zip(to_hinges(units), to_hinges(turned)):
        straight = there.copy()
        straight[4] = -here[4]                                                      # what a mirror shows
        a, b = (arm_points(kinematics, q) for q in (here, straight))
        off = np.linalg.norm(a * (1, -1, 1) - b, axis=1)
        assert off[4] < .001 and off[-2] < .002 and off[-1] < .01                   # the gripper, the two fingertips
        # half a turn further the jaws open along the same line, and the rest pose keeps the roll it has in training
        assert abs(abs(np.degrees(there[4] - straight[4])) - 180.) < 7.


def test_it_is_the_mirror_of_the_training_rows():
    """fcpg/v21_mirror.py turns the pan about the middle of its range; here it is the arm's forward axis."""
    units = torch.randn(4, 6) * 40
    trained = mirrored(units, torch.full((4,), -103.))
    torch.testing.assert_close(MIRROR.joints(units)[:, 1:], trained[:, 1:])
    shift = MIRROR.joints(units)[:, 0] - trained[:, 0]
    torch.testing.assert_close(shift, torch.full((4,), -2 * 13. / 1.2))


def clock(stamp):
    return torch.tensor([float(stamp)], dtype=torch.float64)


@pytest.fixture
def core():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(5)
        config = V21Config(len(TaskVocabulary.build(['pick red fish']).words), place_goal=True, object_relative=True,
                           place_relative=True)
        yield V21ResearchCore(config).eval()
    torch.set_num_threads(threads)


def look(core, k, *, turned, seen=(True, True)):
    """Exposure k of a made-up trial, or what the mirror shows of it."""
    rng = torch.Generator().manual_seed(k)
    shape = core.initial_state(torch.zeros(1, 6), clock(0.)).memory.features[:, :, -1].shape
    q = torch.randn((1, 6), generator=rng) * 30
    cue, place, target = (torch.randn((1, 8), generator=rng) for _ in range(3))
    features = torch.randn(shape, generator=rng)
    if turned:
        features = features.unflatten(2, (14, 14) if shape[2] == 196 else (16, 16)).flip(3).flatten(2, 3)
        q, cue, place = MIRROR.joints(q), MIRROR.cue(cue), MIRROR.cue(place)
        target = target * torch.tensor([1., -1., 1., 1., 1., 1., -1., 1.])
    return VisualObservation(features, q[:, None].repeat(1, 2, 1), clock(10. + k)[:, None].repeat(1, 2),
                             torch.tensor([list(seen)]), object_relative=cue, place_relative=place, place_goal=target), q


def after_a_block(state):
    """A state that is no new trial's: a block has been completed."""
    return replace(state, history=replace(state.history, valid=torch.ones_like(state.history.valid),
                                          time_deltas=torch.full_like(state.history.time_deltas, .1)))


def same(a, b, *more):
    for name in ('q', 'grounding', 'object_relative', 'place_relative', 'place_goal', 'measurement_available',
                 'visual_feedback_available', *more):
        torch.testing.assert_close(getattr(a, name), getattr(b, name), msg=lambda m, n=name: f'{n}: {m}')
    for name in ('features', 'q_at_image', 'image_times', 'valid'):
        torch.testing.assert_close(getattr(a.memory, name), getattr(b.memory, name))


def test_the_actor_reads_what_it_would_have_read_in_the_mirrored_world(core):
    """From the third look on, with pictures, with one camera covered and with both (blank pictures)."""
    real = other = None
    own = BlankPictures()
    for k in range(6):
        seen, blank = ((True, True), (True, True), (True, True), (True, False), (False, False), (True, True))[k], k == 4
        exposure, q = look(core, k, turned=False, seen=seen)
        real = after_a_block(core.observe(real, exposure, q, clock(10. + k)))
        exposure, turned = look(core, k, turned=True, seen=seen)
        other = core.observe(other, exposure, turned, clock(10. + k))
        # the history of these made-up blocks stands still at zero, which in the mirror is not zero
        history = replace(other.history, valid=torch.ones_like(other.history.valid),
                          time_deltas=torch.full_like(other.history.time_deltas, .1),
                          commands_position=MIRROR.joints(real.history.commands_position),
                          readbacks_position=MIRROR.joints(real.history.readbacks_position))
        other = replace(other, history=history)
        read = own.state(core, real, picture=not blank, mirror=MIRROR if k >= 2 else None)
        if k < 2:
            assert read is real
            continue
        there = BlankPictures().state(core, other, picture=not blank)
        # at the first plan with pictures again, the one that fell out of the full memory for the newest is gone
        same(read, there, *(['visual_error'] if k < 5 else []))
        q = q + 1.                                              # the send: newer joints, the same pictures
        now = own.state(core, replace(real, q=q, time=clock(10.2 + k)), picture=not blank, dispatch=True, mirror=MIRROR)
        torch.testing.assert_close(now.grounding, core.observe(there, None, MIRROR.joints(q), clock(10.2 + k)).grounding)
        torch.testing.assert_close(now.place_goal, there.place_goal)


@pytest.mark.parametrize('side', (.2, -.2))
def test_the_side_is_settled_once_per_trial_and_the_answer_turned_back(core, side):
    from fcpg.v21_alignment_cem import AlignmentCEMAdapter as Adapter
    got, answer = [], torch.tensor([[[10., 20., 30., 40., -60., 5.]]])
    runtime = N(recomputing_at_dispatch=False, text_ids=None,
                core=N(act=lambda state, text, offsets: got.append(state) or N(commands_position=answer.clone())))
    owner = N(runtime=runtime, last_endpoint=N(observation=N(measurement_available=torch.tensor([[True, True]]))))
    a = N(service=N(owner=owner), wrist_memory=N(begin=lambda adapter, state: (None, None)), latch=N(holding=False),
          task_geometry={}, planner=N(box_solid=N(centre=np.array([.2, -side, .05]))), mirror=MIRROR, mirrored=None,
          blank_pictures=N(state=lambda core, state, *, picture, cue, dispatch, mirror: mirror))
    a._actor_mirror, a._wrist_shows_it = lambda state: Adapter._actor_mirror(a, state), lambda state: False
    plan = lambda new: Adapter._act_with_wrist_memory(a, N(history=N(valid=torch.tensor([not new]))), None)
    torch.testing.assert_close(plan(True), answer)              # the last trial's container says nothing
    a.planner.box_solid.centre[1] = side
    for _ in range(2):
        torch.testing.assert_close(plan(False), answer if side > 0 else MIRROR.joints(answer))
        assert got[-1] is (None if side > 0 else MIRROR)
        a.planner.box_solid.centre[1] = -side                   # measured anew during the trial
