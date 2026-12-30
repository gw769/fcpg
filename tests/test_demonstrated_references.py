"""The reference file from demonstrations recorded on the robot: which frames show the grasp, how high the walls are."""
import numpy as np
import pytest

from fcpg import demonstrated_references as measured
from scripts import measure_demonstrations as script


def demonstration(opens=True):
    """A first grasp that slips (closing at frame 60, the object stays behind) and a second one that holds (closing at
    150, released at 260)."""
    n = 330
    grip, hand, seen = np.full(n, 40.), np.zeros((n, 3)), np.tile([60., 90.], (n, 1))
    grip[60:66], grip[66:100], grip[100:110] = np.linspace(40., 10., 6), 10., np.linspace(10., 40., 10)
    grip[150:156], grip[156:260] = np.linspace(40., 12., 6), 12.
    grip[260:] = 40. if opens else 12.
    hand[70:110, 2] = np.linspace(0., 60., 40)                                  # raised without the object: it leaves the image
    seen[70:110] = np.linspace([60., 90.], [60., 200.], 40)
    hand[110:150], seen[110:150] = np.linspace(hand[109], [0., 0., 0.], 40), np.linspace([60., 200.], [60., 90.], 40)
    hand[165:260, 1] = np.linspace(0., 190., 95)                                # transported: fixed in the wrist image
    hand[260:], seen[260:] = hand[259], np.nan
    return grip, hand, seen + .3 * np.random.default_rng(0).standard_normal((n, 2))


@pytest.mark.parametrize("opens", (True, False))
def test_the_last_grasp_that_holds_is_measured(opens):
    begin, first, last, released = measured.grasp_interval(*demonstration(opens))
    assert 148 <= begin <= 151 and 154 <= first <= 158 and 255 <= last <= 261
    assert released is opens


def test_a_demonstration_without_a_grasp_is_refused():
    grip, hand, seen = demonstration()
    hand[165:] = 0.
    with pytest.raises(ValueError):
        measured.grasp_interval(grip, hand, seen)


def test_the_wall_height_is_that_of_the_best_overlap():
    for true in (35., 80., 100.):
        tried = []

        def overlap(height):
            tried.append(height)
            return 1. - abs(height - true) / 200.
        assert abs(measured._wall_height(overlap) - true) <= 5. and len(tried) <= 13


@pytest.mark.parametrize("size", ((140., 90., 77.), (90., 140., 77.)))
def test_the_container_measured_with_a_ruler_in_either_order(size):
    demo = {"cells": {("column", "box"): np.ones((4, 256))}, "before": np.ones(4, bool), "states": np.full((4, 6), 40.)}
    out = measured._container([demo], [[None] * 4], [None], [None], [None], 10., [30.], True, size)
    assert out == (140., 90., 77., 87.)


def test_only_a_long_absence_is_an_absence():
    found = np.ones(200, bool)
    found[20:30] = found[100:150] = found[190:] = False
    out = script.absent(found, 30)
    assert out[100:150].all() and out.sum() == 50
