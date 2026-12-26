"""fcpg/blank_pictures.py: while no camera sees anything, the Actor reads the blank pictures of its training rows."""
from dataclasses import fields, replace
from types import SimpleNamespace

import pytest
import torch

from fcpg.blank_pictures import BlankPictures, any_picture
from fcpg.v21_core import V21Config, V21ResearchCore
from fcpg.v21_data import TaskVocabulary
from fcpg.v21_memory import VisualObservation

GOAL = torch.tensor([[1., .1, .2, 0., .7, 0., 0., 0.]])


def exposure(core, q, stamp, *, seen, marker=0.):
    """Pictures of both cameras (marker 0: blank ones that arrived), or, seen=False, none."""
    shape = core.initial_state(q, clock(stamp), feature_dtype=q.dtype).memory.features[:, :, -1].shape
    return VisualObservation(torch.full(shape, float(marker)), q[:, None].repeat(1, 2, 1), clock(stamp)[:, None].repeat(1, 2),
                             torch.full((1, 2), seen), place_goal=GOAL.clone())


def clock(stamp):
    return torch.tensor([float(stamp)], dtype=torch.float64)


@pytest.fixture
def seeing():
    """A core, and its state after a first look, with a completed block behind it (not a new trial)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(21)
        core = V21ResearchCore(V21Config(len(TaskVocabulary.build(['pick red fish']).words), place_goal=True)).eval()
        q = torch.zeros(1, 6)
        state = core.observe(None, exposure(core, q, 10., seen=True, marker=1.), q, clock(10.))
        done = replace(state.history, valid=torch.ones_like(state.history.valid),
                       time_deltas=torch.full_like(state.history.time_deltas, .1))
        yield core, replace(state, history=done)
    torch.set_num_threads(threads)


def same(a, b):
    for field in fields(a):
        x, y = getattr(a, field.name), getattr(b, field.name)
        if isinstance(x, torch.Tensor):
            torch.testing.assert_close(x, y, msg=lambda m, n=field.name: f'{n}: {m}')
    for name in ('features', 'q_at_image', 'image_times', 'valid', 'readback_indices', 'current_readback_index'):
        torch.testing.assert_close(getattr(a.memory, name), getattr(b.memory, name))


def blank_row(core, state):
    """The state as a training row without pictures had it: blank from the first exposure on."""
    q = state.memory.q_at_image[:, 0, -1]
    first = core.observe(None, exposure(core, q, 10., seen=True), q, clock(10.))
    return replace(first, history=state.history)


def test_the_actor_reads_what_it_read_in_its_training_rows_without_pictures(seeing):
    core, state = seeing
    trained = blank_row(core, state)
    blank = BlankPictures()
    for k in range(1, 5):
        q = torch.full((1, 6), .1 * k)
        state = core.observe(state, exposure(core, q, 10. + k, seen=False), q, clock(10. + k))
        trained = core.observe(trained, exposure(core, q, 10. + k, seen=True), q, clock(10. + k))
        same(blank.state(core, state, picture=False), trained)
        assert state.memory.features.any()                      # the runtime's own memory keeps the real picture
    assert not trained.memory.features.any()
    q = torch.full((1, 6), .45)                                 # at the dispatch: newer joints, no newer picture
    now = blank.state(core, replace(state, q=q, time=clock(14.2)), picture=False, dispatch=True)
    expected = core.observe(trained, None, q, clock(14.2))
    torch.testing.assert_close(now.grounding, expected.grounding)
    torch.testing.assert_close(now.visual_error, expected.visual_error)
    torch.testing.assert_close(now.place_goal, GOAL)


def test_with_a_picture_nothing_changes(seeing):
    core, state = seeing
    blank = BlankPictures()
    assert blank.state(core, state, picture=True) is state
    q = torch.full((1, 6), .1)
    covered = core.observe(state, exposure(core, q, 11., seen=False), q, clock(11.))
    assert blank.state(core, covered, picture=False) is not covered
    assert blank.state(core, covered, picture=True) is covered and blank.blind is None
    assert blank.state(core, covered, picture=True, dispatch=True) is covered


def test_once_the_wrist_shows_the_thing_the_actor_goes_by_its_outline(seeing):
    """The pictures are blank, the outline is there: a training row of --cue-only-share."""
    core, state = seeing
    trained, own = blank_row(core, state), BlankPictures()
    for k in range(1, 5):
        q = torch.full((1, 6), .1 * k)
        cue, place = torch.rand(1, 8), torch.rand(1, 8)
        look = lambda marker: replace(exposure(core, q, 10. + k, seen=True, marker=marker), object_relative=cue, place_relative=place)  # noqa: B023,E731
        state = core.observe(state, look(1. + k), q, clock(10. + k))
        trained = core.observe(trained, look(0.), q, clock(10. + k))
        same(own.state(core, state, picture=False, cue=True), trained)
        later = replace(state, q=q + .05, time=clock(10.2 + k))
        now = own.state(core, later, picture=False, cue=True, dispatch=True)
        torch.testing.assert_close(now.grounding, core.observe(trained, None, q + .05, clock(10.2 + k)).grounding)
        for name in ('object_relative', 'place_relative', 'place_goal'):
            torch.testing.assert_close(getattr(now, name), getattr(state, name))
    assert own.state(core, state, picture=True) is state        # it does not show it any more: the real memory


def test_any_picture():
    def adapter(available):
        observation = SimpleNamespace(measurement_available=torch.tensor([available]))
        return SimpleNamespace(service=SimpleNamespace(owner=SimpleNamespace(last_endpoint=SimpleNamespace(observation=observation))))
    assert any_picture(adapter([True, False])) and any_picture(adapter([False, True]))
    assert not any_picture(adapter([False, False]))
    assert any_picture(SimpleNamespace(service=SimpleNamespace(owner=SimpleNamespace())))


def test_which_pictures_the_actor_gets():
    """Seen from the adapter: which pictures the plan gets, and the send gets those of its plan."""
    from types import SimpleNamespace as N

    import torch

    from fcpg.v21_alignment_cem import AlignmentCEMAdapter
    got, shown, remembered = [], [False], [None]
    runtime = N(recomputing_at_dispatch=False, text_ids=None, core=N(act=lambda state, text, offsets: N(commands_position=state)))
    owner = N(runtime=runtime, last_endpoint=N(observation=N(measurement_available=torch.tensor([[True, True]]))))
    a = N(service=N(owner=owner), wrist_memory=N(begin=lambda adapter, state: (remembered[0], {})), latch=N(holding=False), actor_sees=True,
          blank_pictures=N(state=lambda core, state, *, picture, cue, dispatch, mirror: got.append((picture, cue, dispatch)) or state),
          actor_mirror=None, _actor_mirror=lambda state: None, _wrist_shows_it=lambda state: shown[0])

    def act(dispatch, holding):
        runtime.recomputing_at_dispatch, a.latch.holding = dispatch, holding
        AlignmentCEMAdapter._act_with_wrist_memory(a, "state", None)
        return got[-1][0]
    a.task_geometry = dict(outline_middle_height_mm=20.0)
    assert act(False, False) and act(True, True)          # it took hold during this plan: the send still sees
    assert not act(False, True) and not act(True, False)  # it lets go during this plan: the send still does not
    a.task_geometry = {}
    assert act(False, True)                               # the fish it learned with
    shown[0] = True                                       # its outline is in the wrist picture
    assert act(False, True) and not got[-1][1]
    assert not act(False, False) and got[-1] == (False, True, False)
    assert not act(True, True) and got[-1] == (False, True, True)
    shown[0], remembered[0] = False, [1.0, 1.0, 0.1, 0.2, 0.14, 0.06, 1.0, 0.0]     # it was there, and the camera is dark now
    owner.last_endpoint.observation.measurement_available = torch.tensor([[False, True]])
    assert not act(False, False) and got[-1] == (False, False, False)
    remembered[0] = None
    assert act(False, False)
