"""Questions with a known answer for any measure of how alike two boards are."""

import numpy as np
import pytest

from src.models.next_action.board_checks import by_boards, far_and_near_rounds, ordered_ends, same_comp, share_right
from src.models.next_action.board_edits import board_tokens
from src.models.next_action.board_space import exact_distance
from src.models.next_action.examples import Encoder
from src.state.game_data import load_game_data

GAME = load_game_data("TFTSet19")
ENC = Encoder(GAME, clock=False)
NAMES = [u for u in ENC.units if GAME.traits_of(u)][:20]


def board(*which, star=1):
    return [{"name": NAMES[i], "star": star, "items": []} for i in which]


def tokens(b):
    return board_tokens({"board": b}, ENC)


def test_the_end_more_like_the_real_one_is_the_nearer():
    real, near, far = board(0, 1, 2, 3), board(0, 1, 2, 9), board(0, 8, 9, 10)
    for ends in ([near, far], [far, near]):
        assert ordered_ends(real, ends, GAME) == [(real, near, far)]


def test_ends_about_as_good_are_not_asked():
    real = board(0, 1, 2, 3)
    assert ordered_ends(real, [board(0, 1, 2, 9), board(0, 1, 2, 9)], GAME) == []


def test_ends_the_two_plain_measures_disagree_on_are_not_asked():
    # all four units at another star (exact: nothing in common, paired: close) against one unit of four the same
    real = board(0, 1, 2, 3)
    assert ordered_ends(real, [board(0, 1, 2, 3, star=2), board(0, 11, 12, 13)], GAME) == []


def test_share_right_counts_ties_as_half():
    asked = [(0, 1, 2), (0, 2, 1), (0, 3, 3), (0, 1, 5)]
    assert share_right(asked, lambda a, b: np.array([abs(x - y) for x, y in zip(a, b)])) == pytest.approx(2.5 / 4)


def states(game, first=12, n=12, units=(0, 1, 2)):
    return [{"game": game, "at": first + k, "tok": tokens(board(*units))} for k in range(n)]


def test_the_comp_question_takes_the_other_board_from_the_same_time():
    S = states("a") + states("b", units=(5, 6, 7))
    asked = same_comp(S, np.random.default_rng(0), 50)
    assert asked
    where = {id(s["tok"]): (s["game"], s["at"]) for s in S}
    for me, later, other in asked:
        (g, t), (h, u), (k, w) = (where[id(x)] for x in (me, later, other))
        assert g == h != k and 5 <= u - t <= 9 and abs(w - u) <= 1


def test_the_next_round_is_asked_against_three_rounds_later():
    S = states("a") + states("b", first=30, n=2)
    where = {id(s["tok"]): (s["game"], s["at"]) for s in S}
    asked = far_and_near_rounds(S, np.random.default_rng(0), 50)
    assert len(asked) == 9                                          # b has no board three rounds later
    for me, near, far in asked:
        t = where[id(me)][1]
        assert (where[id(near)][1] - t, where[id(far)][1] - t) == (1, 3)


def test_equal_boards_in_both_rounds_ask_nothing_wrong():
    asked = far_and_near_rounds(states("a"), np.random.default_rng(0), 50)
    assert share_right(asked, by_boards(exact_distance, ENC, GAME)) == 0.5


def test_a_plain_measure_answers_from_tokens():
    asked = [(tokens(board(0, 1, 2)), tokens(board(0, 1, 3)), tokens(board(0, 4, 5)))]
    assert share_right(asked, by_boards(exact_distance, ENC, GAME)) == 1.0
