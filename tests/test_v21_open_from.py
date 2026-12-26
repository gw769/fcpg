"""From which read-back the jaws count as open (fcpg/v21_alignment_cem.open_from) and how far they open (opens_to): 15 and 30
for the fish, more for a thing that the demonstrations held wider apart."""
import numpy as np
import pytest

from fcpg.v21_alignment_cem import (KEPT_APART, OPEN_ABOVE_HOLD, OPEN_GRIP, RELEASE_DEFERRALS, RELEASE_OPEN, SETTLE_PLANS,
                                    GripLatch, open_from, opens_to)

SHUT = np.zeros(5)


def test_the_fish_keeps_its_limit():
    assert open_from(None) == open_from(9.588) == open_from(OPEN_GRIP - OPEN_ABOVE_HOLD) == OPEN_GRIP
    assert GripLatch(grasp_jaw_reading=9.588).open_grip == GripLatch().open_grip == OPEN_GRIP


def test_a_wide_thing_can_be_held():
    wide = 25.
    assert open_from(wide) == pytest.approx(wide + OPEN_ABOVE_HOLD)
    # the jaws are sent shut and stop at the thing: held, where the limit of 15 saw open jaws
    held = GripLatch(hold_squeeze=6., grasp_jaw_reading=wide)
    commands, event = held.step(wide, SHUT, 20., False)
    assert event == 'grasp' and held.holding and np.allclose(commands, wide - 6.)
    assert GripLatch(hold_squeeze=6.).step(wide, SHUT, 20., False) == (None, 'free')


def test_jaws_that_are_on_their_way_are_not_a_hold():
    latch = GripLatch(hold_squeeze=6., grasp_jaw_reading=25.)
    assert latch.step(latch.open_grip, SHUT, 20., False)[1] == 'free'                      # still open
    assert latch.step(25., SHUT, latch.open_grip, False)[1] == 'free'                      # not sent shut
    assert latch.step(20. + KEPT_APART / 2., SHUT, 20., False)[1] == 'free'                # nothing keeps them apart


def test_what_the_actor_asks_for_is_read_on_its_own_scale():
    latch = GripLatch(hold_squeeze=6., grasp_jaw_reading=25.)
    latch.step(25., SHUT, 20., False)
    # it learned to open over the container with a thing held at 10: an opening to 20 is its wish to let go
    assert latch.step(25., np.full(5, OPEN_GRIP - .1), None, True, over_box=True)[1] == 'hold'
    assert latch.step(25., np.full(5, 20.), None, True, True, over_box=False)[1] == 'release_held'
    assert latch.step(25., np.full(5, 20.), None, True, over_box=True)[1] == 'release'


def test_a_thing_that_keeps_giving_a_little_is_settled_in_the_end():
    latch = GripLatch(encoder_resolution=.05, hold_squeeze=6., grasp_jaw_reading=25.)
    reading = 26.
    assert latch.step(reading, SHUT, 5., False)[1] == 'grasp'
    for plan in range(1, SETTLE_PLANS + 1):
        reading -= .2
        latch.step(reading, SHUT, None, False)
        assert latch.settled == (plan == SETTLE_PLANS)
    assert latch.grasp_reading == pytest.approx(reading)


def test_a_wide_thing_gets_the_room_the_fish_has():
    assert opens_to(None) == opens_to(9.588) == RELEASE_OPEN
    assert opens_to(26.) - 26. == pytest.approx(RELEASE_OPEN - 9.6)
    latch = GripLatch(hold_squeeze=6., grasp_jaw_reading=26.)
    latch.step(26., SHUT, 20., False)
    assert latch.step(26., np.full(5, 30.), None, True, over_box=True)[0][-1] == pytest.approx(opens_to(26.))
    latch.step(26., SHUT, 20., False)
    commands, event = latch.step(1., SHUT, None, False)                                     # nothing between them: open again
    assert event == 'empty' and commands[-1] == pytest.approx(opens_to(26.))


def test_a_thing_that_does_not_spring_back_is_held():
    """Sent to 6.5 the jaws stopped at 13.2 on the fish; the arm then held where it stood, and the reading stayed."""
    latch = GripLatch(hold_squeeze=9.6, grasp_jaw_reading=9.6)
    assert latch.step(13.2, SHUT, 13.1, False) == (None, 'free')
    commands, event = latch.step(13.2, SHUT, 13.1, False, commanded=6.5)
    assert event == 'grasp' and np.allclose(commands, 13.2 - 9.6)
    assert latch.step(12.9, SHUT, None, False, commanded=3.6)[1] == 'hold'
    assert GripLatch().step(8., SHUT, 8., False, commanded=6.5)[1] == 'free'                # an empty close


def test_it_comes_down_before_it_lets_go():
    """Asked to let go over the box while too high: held until the jaws are down, also when the Actor no longer asks."""
    ask = np.full(5, 30.)
    latch = GripLatch(hold_squeeze=6., grasp_jaw_reading=12.)
    latch.step(12., SHUT, 9., False)
    assert latch.step(12., SHUT, None, True, over_box=True, too_high=True)[1] == 'hold'       # nobody asked yet
    assert latch.step(12., ask, None, True, over_box=True, too_high=True)[1] == 'release_held' and latch.lowering
    assert latch.step(12., SHUT, None, True, over_box=True, too_high=True)[1] == 'release_held' and latch.lowering
    assert latch.step(12., SHUT, None, True, over_box=True, too_high=False)[1] == 'release'
    # beside the box again: only the Actor's own word counts
    latch.step(12., SHUT, 9., False)
    latch.step(12., ask, None, True, over_box=True, too_high=True)
    assert latch.step(12., SHUT, None, True, True, over_box=False, too_high=False)[1] == 'hold'


def test_it_lets_go_in_the_end_when_it_cannot_come_down():
    latch = GripLatch(hold_squeeze=6., grasp_jaw_reading=12.)
    latch.step(12., SHUT, 9., False)
    events = [latch.step(12., np.full(5, 30.), None, True, over_box=True, too_high=True)[1] for _ in range(RELEASE_DEFERRALS + 1)]
    assert events == ['release_held'] * RELEASE_DEFERRALS + ['release']


def test_the_jaws_stay_wide_open_for_a_wide_thing():
    latch = GripLatch(hold_squeeze=6., grasp_jaw_reading=26.)
    half = latch.open_grip + 1.
    commands, event = latch.step(half, np.full(5, half), half, False)                      # the Actor leaves them where they are
    assert event == 'free' and commands[-1] == pytest.approx(opens_to(26.)) and commands[0] > half
    assert latch.step(half, SHUT, half, False) == (None, 'free')                           # it closes them
    assert latch.step(opens_to(26.), np.full(5, 46.), 46., False) == (None, 'free')        # they are open
    fish = GripLatch(hold_squeeze=6., grasp_jaw_reading=9.6)
    assert fish.step(20., np.full(5, 20.), 20., False) == (None, 'free')
