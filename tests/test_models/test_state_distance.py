"""How far one end of a round is from another, over the whole state (src/models/next_action/state_distance.py)."""
import numpy as np
import pytest

from src.models.next_action.examples import Encoder
from src.models.next_action.free_run import play
from src.models.next_action.replay import replay
from src.models.next_action.state_distance import PARTS, WEIGHTS, apart_from_his, parts_apart, try_apart, usual_change
from src.models.next_action.whole_rounds import with_goal
from test_models.test_free_run import rounds


@pytest.fixture(scope="module")
def game():
    from src.state.game_data import load_game_data
    return load_game_data("TFTSet19")


@pytest.fixture(scope="module")
def enc(game):
    return Encoder(game, clock=False)


def unit(name, star=1, *items):
    return {"name": name, "star": star, "items": list(items)}


def end(board=(), bench=(), items=(), gold=10, level=5, xp=0):
    return {"board": list(board), "bench": list(bench), "bench_items": list(items), "gold": gold, "level": level, "xp_current": xp}


def apart(a, b, game):
    return dict(zip(PARTS, parts_apart(a, b, game).tolist()))          # without the moves: a state doesn't show them


def test_the_same_state_is_at_zero_whatever_the_order(game):
    a = end([unit("Vi"), unit("Jinx", 2)], [unit("Zac"), unit("Lux")], ["Recurve Bow", "Chain Vest"], 20, 6, 4)
    b = end([unit("Jinx", 2), unit("Vi")], [unit("Lux"), unit("Zac")], ["Chain Vest", "Recurve Bow"], 20, 6, 4)
    assert apart(a, b, game) == dict.fromkeys(PARTS[:-1], 0)


def test_each_part_sees_only_its_own_change(game):
    a = end([unit("Vi")], [unit("Zac")], ["Recurve Bow"], 20, 5, 4)
    assert apart(end([unit("Vi"), unit("Jinx")], [unit("Zac")], ["Recurve Bow"], 20, 5, 4), a, game) == {**dict.fromkeys(PARTS[:-1], 0), "board": 1}
    assert apart(end([unit("Vi")], [], ["Recurve Bow"], 20, 5, 4), a, game) == {**dict.fromkeys(PARTS[:-1], 0), "bench": 1}
    assert apart(end([unit("Vi")], [unit("Zac")], ["Recurve Bow", "Chain Vest"], 20, 5, 4), a, game) == {**dict.fromkeys(PARTS[:-1], 0), "items": 1}
    assert apart(end([unit("Vi")], [unit("Zac")], ["Chain Vest"], 20, 5, 4), a, game)["items"] == 1       # one for another: one wrong item
    assert apart(end([unit("Vi")], [unit("Zac")], ["Recurve Bow"], 13, 5, 4), a, game) == {**dict.fromkeys(PARTS[:-1], 0), "gold": 7}


def test_xp_counts_across_levels(game):
    # level 5 needs 20: 16 of 20 and two of the next level are 6 apart
    assert apart(end(level=5, xp=16), end(level=6, xp=2), game)["xp"] == 6


def test_a_unit_on_the_bench_instead_of_the_board_is_wrong_in_both(game):
    got = apart(end([unit("Vi")], []), end([], [unit("Vi")]), game)
    assert (got["board"], got["bench"]) == (1, 1)


def test_a_missing_star_is_a_smaller_mistake_than_a_missing_unit(game):
    his = end([unit("Vi", 2), unit("Jinx")])
    assert 0 < apart(end([unit("Vi", 1), unit("Jinx")]), his, game)["board"] < apart(end([unit("Jinx")]), his, game)["board"]


def test_more_and_fewer_moves_than_his_cost_the_same(game):
    rnd = {"goal": {"end": end(), "moves": 5}}

    class Stands:
        row = end()

    def moves(n):
        return try_apart({"round": Stands, "keys": [("reroll",)] * n + [("end",)]}, rnd, game).tolist()
    assert moves(5) == [0] * 6 and moves(3) == moves(7) == [0] * 5 + [2]


def test_his_moves_are_counted_like_the_models(game, enc):
    rs = with_goal(rounds(game), game)
    assert rs[0]["goal"]["moves"] == sum("key" in s for s in rs[0]["steps"]) > 0


def test_one_is_as_much_as_he_changes_in_a_usual_round(game, enc):
    rs = with_goal(rounds(game), game)
    usual = usual_change(rs, game)
    assert usual.shape == (len(PARTS),) and (usual > 0).all() and usual[-1] == rs[0]["goal"]["moves"]
    out = play(rs * 6, lambda E: [np.zeros(len(e["keys"])) for e in E], enc, game, draw=np.random.default_rng(0), luck=[0] * 6)
    out[2] = {"round": replay(rs[0], game, until=float("inf"))[0], "keys": [s["key"] for s in rs[0]["steps"] if "key" in s]}       # his own round
    whole = apart_from_his(rs, [out], game, usual)
    assert whole.shape == (1, 6) and whole[0, 2] == 0 and whole.max() > 0
    by_hand = [try_apart(o, rs[0], game) / usual for o in out]
    assert np.allclose(whole[0], [np.average(p, weights=WEIGHTS) for p in by_hand])
    assert np.allclose(apart_from_his(rs, [out], game, usual, weights=(1, 0, 0, 0, 0, 0))[0], [p[0] for p in by_hand])
