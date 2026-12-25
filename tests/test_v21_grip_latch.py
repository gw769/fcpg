"""The mechanical gripper rule (fcpg/v21_alignment_cem.GripLatch):
- grasp when jaws were sent shut (last_sent < OPEN_GRIP), read-back is in [CLOSED_GRIP, OPEN_GRIP),
  and reading is kept apart from last_sent by >= KEPT_APART;
- settled reading: grasp_reading tracks closing jaws until two consecutive readings match within
  the encoder's 1-tick resolution, then locks;
- hold command (v5): max(lower, grasp_reading - hold_squeeze) using demonstrated grasp_hold_squeeze_units
  (SQUEEZE_LIMIT is gone); old v1..v4 refs lacking hold_squeeze keep legacy behaviour with recorded reason;
- withdrawn on reading < CLOSED_GRIP or LOST_PLANS plans in a row without kept-apart."""
import numpy as np
import pytest

import fcpg.v21_alignment_cem as cem_mod
from fcpg.v21_alignment_cem import CLOSED_GRIP, KEPT_APART, LOST_PLANS, OPEN_GRIP, SQUEEZE, GripLatch


def test_squeeze_limit_and_fish_half_height_are_deleted():
    assert not hasattr(cem_mod, 'SQUEEZE_LIMIT')
    assert not hasattr(cem_mod, 'FISH_HALF_HEIGHT_M')


def test_v5_settled_reading_and_demonstrated_hold_squeeze():
    enc = 100. / 1251.5556  # sim 1-tick resolution (~0.0799 u)
    latch = GripLatch(lower=0., encoder_resolution=enc, hold_squeeze=9.588, grasp_jaw_reading=9.588)
    shut = np.zeros(5)
    # Mid-close reading (13.2 u): latches immediately, not settled yet, commands 13.2 - 9.588 = 3.612 u
    commands, event = latch.step(13.2, shut, 12.0, False)
    assert event == 'grasp' and latch.holding and not latch.settled
    assert np.allclose(commands, 13.2 - 9.588)
    assert latch.last_note['squeeze_source'] == 'task_geometry.grasp_hold_squeeze_units'
    # Next block still settling onto object (9.4 u): grasp_reading updates down (not pinned to 13.2), cmd -> 0.0
    commands, event = latch.step(9.4, shut, 3.612, False)
    assert event == 'hold' and not latch.settled and latch.grasp_reading == pytest.approx(9.4)
    assert np.allclose(commands, 0.0)
    # Next block within 1 tick (9.35 u): settles and locks grasp_reading
    commands, event = latch.step(9.35, shut, 0.0, False)
    assert event == 'hold' and latch.settled and latch.grasp_reading == pytest.approx(9.35)
    assert np.allclose(commands, 0.0)
    # Opening Actor without box stays held at demonstrated squeeze
    commands, event = latch.step(9.35, np.full(5, 30.), 0.0, False)
    assert event == 'hold' and np.allclose(commands, 0.0)
    # Over box with Actor opening: releases
    commands, event = latch.step(9.35, np.full(5, 30.), 0.0, True)
    assert event == 'release' and commands[-1] >= 29. and not latch.holding


def test_v5_settled_lock_prevents_chasing_down_on_smaller_real_squeeze():
    enc = 100. / 1522.  # real robot calibrated 1-tick resolution (~0.0657 u)
    latch = GripLatch(lower=0., encoder_resolution=enc, hold_squeeze=4.9, grasp_jaw_reading=9.7)
    # Latches mid-close at 13.5 -> cmd 8.6
    commands, event = latch.step(13.5, np.zeros(5), 12.0, False)
    assert event == 'grasp' and not latch.settled and np.allclose(commands, 8.6)
    # Arrives on object at 9.7 -> not settled yet -> updates grasp_reading=9.7, cmd=4.8
    commands, event = latch.step(9.7, np.zeros(5), 8.6, False)
    assert event == 'hold' and not latch.settled and np.allclose(commands, 4.8)
    # Consecutive reading 9.7 (within 1 tick) -> settles and locks at 9.7 / cmd 4.8
    commands, event = latch.step(9.7, np.zeros(5), 4.8, False)
    assert event == 'hold' and latch.settled and latch.grasp_reading == pytest.approx(9.7)
    assert np.allclose(commands, 4.8)
    # Soft compression to 9.1 after settling: grasp_reading stays locked at 9.7 and cmd stays 4.8 (never chases down!)
    commands, event = latch.step(9.1, np.zeros(5), 4.8, False)
    assert event == 'hold' and latch.grasp_reading == pytest.approx(9.7) and np.allclose(commands, 4.8)


def test_legacy_v3_v4_fallback_preserves_old_behaviour_with_reason():
    latch = GripLatch()
    shut = np.zeros(5)
    commands, event = latch.step(10.4, shut, 9.0, False)
    assert event == 'grasp' and np.allclose(commands, 10.4 - (SQUEEZE + 1.))
    assert latch.last_note['squeeze_source'] == 'legacy_no_hold_squeeze'
    commands, event = latch.step(8., shut, 9.0, False)
    assert event == 'hold' and np.allclose(commands, 10.4 - (SQUEEZE + 1.))
    latch = GripLatch()
    commands, event = latch.step(10.4, np.full(5, 6.9), 9.0, False)
    assert event == 'grasp' and np.allclose(commands, 6.9)


def test_jaws_that_met_hold_nothing_and_lost_plans_withdraws():
    enc = 100. / 1251.5556
    latch = GripLatch(encoder_resolution=enc, hold_squeeze=9.588)
    latch.step(10., np.zeros(5), 8.0, False)
    commands, event = latch.step(CLOSED_GRIP - .5, np.zeros(5), 8.0, False)
    assert event == 'empty' and commands[-1] > 20. and not latch.holding
    # Empty close (reading tracks last_sent -> gap < KEPT_APART): never grasps
    latch = GripLatch(encoder_resolution=enc, hold_squeeze=9.588)
    assert latch.step(8.0, np.zeros(5), 7.6, False)[1] == 'free'
    assert latch.step(10.0, np.zeros(5), OPEN_GRIP, False)[1] == 'free'
    assert latch.step(CLOSED_GRIP - 0.1, np.zeros(5), 0.0, False)[1] == 'free'
    # LOST_PLANS consecutive blocks with gap < KEPT_APART withdraw and reopen
    latch = GripLatch(encoder_resolution=enc, hold_squeeze=4.0)
    assert latch.step(10.0, np.zeros(5), 9.0, False)[1] == 'grasp'           # command = 6.0
    assert latch.step(6.0 + KEPT_APART - 0.1, np.zeros(5), 6.0, False)[1] == 'hold'
    assert latch.unseen == 1
    commands, event = latch.step(latch.command + KEPT_APART - 0.1, np.zeros(5), latch.command, False)
    assert event == 'empty' and commands[-1] > 20. and not latch.holding
    # Boolean grasp_seen from old picture interface is rejected
    with pytest.raises(TypeError):
        latch.step(10.0, np.zeros(5), True, False)

def test_over_box_true_releases_without_wrist_box_seen():
    from fcpg.v21_alignment_cem import RELEASE_DEFERRALS, RELEASE_OPEN
    latch = GripLatch(lower=0., encoder_resolution=0.08, hold_squeeze=9.588, grasp_jaw_reading=9.588)
    _, ev0 = latch.step(10.0, np.zeros(5), 5.0, False, False, over_box=False)
    assert ev0 == 'grasp'
    # over_box=False holds back forever (even with box_seen=True and past RELEASE_DEFERRALS)
    for _ in range(RELEASE_DEFERRALS + 3):
        _, ev = latch.step(9.5, np.full(5, 30.), None, True, True, over_box=False)
        assert ev == 'release_held' and latch.holding
    # over_box=True releases immediately on Actor open even when wrist box_seen=False
    cmd, ev = latch.step(9.5, np.full(5, 30.), None, False, False, over_box=True)
    assert ev == 'release' and not latch.holding and cmd[-1] >= RELEASE_OPEN


def test_over_box_none_falls_back_to_wrist_box_seen():
    latch = GripLatch(lower=0., encoder_resolution=0.08, hold_squeeze=9.588, grasp_jaw_reading=9.588)
    latch.step(10.0, np.zeros(5), 5.0, False, False, over_box=None)
    # Without container solid (over_box=None), box_seen=False does not release
    _, ev1 = latch.step(9.5, np.full(5, 30.), None, False, False, over_box=None)
    assert ev1 == 'hold' and latch.holding
    # With box_seen=True and hold_back=False, releases
    _, ev2 = latch.step(9.5, np.full(5, 30.), None, True, False, over_box=None)
    assert ev2 == 'release' and not latch.holding

