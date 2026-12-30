"""What the line on the screen says (src/live/advice.py), and a full screen of another shape as the readers know it (src/live/screen.py)."""
import numpy as np
import pytest

from src.live.advice import Steady, in_words, line, possible, top
from src.live.screen import as_stream


@pytest.mark.parametrize("move, words", [
    (("buy", "Vi"), "Buy Vi"), (("sell", "Vi", 1), "Sell Vi"), (("sell", "Vi", 2), "Sell Vi 2★"), (("reroll",), "Roll"), (("buy_xp",), "Buy XP"),
    (("to_board", "Jax", 1), "Jax onto the board"), (("to_bench", "Jax", 1), "Jax to the bench"), (("equip", "Blue Buff", "Vi"), "Blue Buff on Vi"),
    (("pick", "Crit Rune+"), "Take Crit Rune+"), (("end",), "Nothing more")])
def test_moves_in_words(move, words):
    assert in_words(move) == words


def test_the_best_moves_come_first_with_their_share():
    moves = top([("reroll",), ("end",), ("buy", "Vi")], np.log([0.2, 0.1, 0.7]), n=2)
    assert [m for m, _ in moves] == [("buy", "Vi"), ("reroll",)]
    assert [round(p, 2) for _, p in moves] == [0.7, 0.2]


def test_the_line_drops_what_is_unlikely():
    assert line([(("buy", "Vi"), 0.7), (("reroll",), 0.2), (("end",), 0.02)]) == "Buy Vi 70%   |   Roll 20%"


def test_a_stream_sized_picture_stays_as_it_is():
    frame = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), np.uint8)
    assert as_stream(frame) is frame


def test_a_taller_screen_keeps_the_middle_in_the_middle_and_the_side_panels_at_the_edges():
    frame = np.zeros((1200, 1920, 3), np.uint8)
    frame[600:620, 950:970] = 255                               # middle of the arena
    frame[600:620, 1900:1920] = 200                             # the player list's outer edge
    frame[600:620, 0:20] = 100                                  # the item column's outer edge
    got = as_stream(frame)
    assert got.shape == (1080, 1920, 3)
    assert got[549, 960, 0] == 255 and got[549, 1915, 0] == 200 and got[549, 5, 0] == 100


def test_other_shapes_are_refused():
    with pytest.raises(ValueError):
        as_stream(np.zeros((1440, 3440, 3), np.uint8))


def test_in_a_fight_the_board_stands_still():
    state = {"planning": False, "board": [{"name": "Vi", "star": 1}], "bench": [{"name": "Jax", "star": 1}]}
    moves = [("buy", "Zac"), ("sell", "Vi", 1), ("sell", "Jax", 1), ("to_board", "Jax", 1), ("to_bench", "Vi", 1), ("equip", "Blue Buff", "Vi"), ("end",)]
    assert possible(moves, state) == [("buy", "Zac"), ("sell", "Jax", 1), ("equip", "Blue Buff", "Vi"), ("end",)]
    assert possible(moves, {**state, "planning": True}) == moves


def test_a_new_best_move_is_shown_once_two_frames_agree():
    vi, roll = [(("buy", "Vi"), 0.7)], [(("reroll",), 0.6)]
    shown = Steady()
    assert [shown(m) for m in (vi, vi, roll, vi, roll, roll)] == [[], vi, vi, vi, vi, roll]


def test_what_can_no_longer_be_said_goes_at_once():
    shown = Steady()
    shown([(("buy", "Vi"), 0.7)]), shown([(("buy", "Vi"), 0.7)])
    assert shown([]) == []


def test_a_shown_move_that_is_done_does_not_wait_for_a_second_frame_to_leave():
    shown = Steady()
    shown([(("buy", "Vi"), 0.7)]), shown([(("buy", "Vi"), 0.7)])
    assert shown([(("reroll",), 0.6)], still={("reroll",), ("end",)}) == []
