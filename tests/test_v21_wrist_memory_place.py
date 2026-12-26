"""The wrist camera's last look of the thing is used while its lens is covered (fcpg/wrist_token_memory.py) only if it lay
where the external camera saw the thing: a look at something else would otherwise never be corrected. The last look at the
whole of it is used also while the picture shows only a part of it."""
import numpy as np
import pytest

from fcpg.v21_alignment_cem import NEAR_FISH_MM
from fcpg.v21_object_finder import cut_off
from fcpg.wrist_token_memory import MOVED_MM, WristTokenMemory
from sim.blackout import keep_still

Q = np.array((0.0, -60.0, 60.0, 50.0, 0.0, 31.0))
SEEN, HIDDEN = np.array((1.0, 1.0, 0.1, 0.2, 0.14, 0.06, 1.0, 0.0)), np.zeros(8)
PLACE = np.array((0.24, 0.09))


class Memory(WristTokenMemory):
    move = staticmethod(lambda response, token, q0, q1, **_: (np.asarray(token, float).copy(), np.zeros(2), None))


def covered_after_a_look(place, column_place):
    memory = Memory()
    assert memory.step(response=None, q=Q, raw_token=SEEN, wrist_delivered=True, place=place)[0] is None
    return memory.step(response=None, q=Q, raw_token=HIDDEN, wrist_delivered=False, column_place=column_place)


@pytest.mark.parametrize("place, column_place", ((PLACE, PLACE + (0.03, 0.0)), (None, PLACE), (PLACE, None)))
def test_a_look_at_the_thing_is_used(place, column_place):
    token, note = covered_after_a_look(place, column_place)
    assert note["applied"] and np.allclose(token, SEEN)


def test_a_look_at_something_else_is_not():
    token, note = covered_after_a_look(PLACE, PLACE - (0.0, 1.2 * NEAR_FISH_MM / 1000.0))
    assert token is None and not note["applied"] and note["apart_mm"] == pytest.approx(1.2 * NEAR_FISH_MM)


def part_after_the_whole(moved_mm, q=Q, project=None):
    memory = Memory()
    memory.step(response=None, q=Q, raw_token=SEEN, wrist_delivered=True, place=PLACE)
    part = SEEN + (0, 0, 0.05, 0.05, 0, 0, 0, 0)
    looks = [memory.step(response=None, q=q, raw_token=part, wrist_delivered=True, place=PLACE + (moved_mm / 1000.0, 0.0),
                         cut_off=True, project=project, hold_px=(100.0, 100.0)) for _ in range(2)]
    return looks


def test_where_the_whole_was_seen_counts_more_than_a_part():
    for token, note in part_after_the_whole(0.8 * MOVED_MM):
        assert note["applied"] and note["reason"] == "only_a_part_in_the_picture" and np.allclose(token, SEEN)


def dark_after(column_place, middle_known=False, **look):
    memory = Memory()
    memory.step(response=None, q=Q, raw_token=SEEN, wrist_delivered=True, place=PLACE, middle_known=middle_known, **look)
    shows = lambda q, place: 100.0 + 1000.0 * np.asarray(place)
    return memory.step(response=None, q=Q, raw_token=HIDDEN, wrist_delivered=False, column_place=column_place,
                       project=shows, hold_px=(100.0, 100.0), middle_known=middle_known)


@pytest.mark.parametrize("middle_known", (False, True))
@pytest.mark.parametrize("look", (dict(cut_off=True), dict(far=True)))
def test_what_the_external_camera_saw_counts_more_than_a_part_and_a_look_from_far(look, middle_known):
    whole = PLACE - (0.03, 0.01)
    token, note = dark_after(whole, middle_known, **look)
    assert note["applied"] and note["place_from"] == "the external camera" and np.allclose(token[2:4], 1000.0 * whole / 224.0)
    token, note = dark_after(None, middle_known, **look)     # it saw nothing: this look is all there is
    assert note["applied"] and "place_from" not in note and np.allclose(token[2:4], 1000.0 * PLACE / 224.0)


def test_a_look_at_the_whole_from_near_counts_more_than_the_external_camera():
    token, note = dark_after(PLACE - (0.03, 0.01))
    assert note["applied"] and "place_from" not in note and np.allclose(token[2:4], 1000.0 * PLACE / 224.0)


def test_only_a_known_middle_makes_an_earlier_look_count_more_than_a_part():
    memory = Memory()
    memory.step(response=None, q=Q, raw_token=SEEN, wrist_delivered=True, place=PLACE)
    assert memory.step(response=None, q=Q, raw_token=SEEN, wrist_delivered=True, place=PLACE, cut_off=True, middle_known=False)[0] is None


@pytest.mark.parametrize("project", (None, lambda q, place: np.array((150.0, 20.0))))
def test_the_kept_still_control_keeps_it_still(project):
    memory = WristTokenMemory()
    keep_still(memory)
    memory.step(response=None, q=Q, raw_token=SEEN, wrist_delivered=True, place=PLACE)
    token, note = memory.step(response=None, q=Q + 5.0, raw_token=HIDDEN, wrist_delivered=False, project=project, hold_px=(100.0, 100.0))
    assert note["applied"] and note["fallback_reason"] == "kept still" and np.allclose(token, SEEN)


def test_a_thing_that_was_moved_is_looked_at_anew():
    for token, note in part_after_the_whole(1.2 * MOVED_MM):
        assert token is None and not note["applied"]


def test_the_close_goes_by_what_is_seen():
    shut = Q.copy()
    shut[5] = 5.0
    assert part_after_the_whole(0.0, q=shut)[0][0] is None


def test_the_camera_model_says_where_the_place_shows():
    token, note = part_after_the_whole(0.0, project=lambda q, place: np.array((100.0 + 22.4, 100.0 - 44.8)))[0]
    assert note["used"] == "camera" and np.allclose(token[2:4], (0.1, -0.2)) and np.allclose(token[4:], SEEN[4:])


def test_cut_off():
    outline = np.zeros((64, 64))
    outline[20:30, 20:30] = 1.0
    assert not cut_off(outline)
    outline[20:30, 50:64] = 1.0
    assert cut_off(outline) and cut_off(np.zeros((64, 64)))
    low = np.zeros((64, 64))
    low[50:56, 20:30] = 1.0                      # the 640 x 480 picture ends at row 56 of the square one
    assert cut_off(low) and not cut_off(low, raw_size=(480, 480))
