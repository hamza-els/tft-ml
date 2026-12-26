"""Playing whole rounds and comparing what stands there afterwards (src/models/next_action/free_run.py)."""
import numpy as np
import pytest

from src.models.next_action.examples import KINDS, Encoder
from src.models.next_action.free_run import play, score
from src.models.next_action.replay import his_rounds
from src.state.game_data import load_game_data


@pytest.fixture(scope="module")
def game():
    return load_game_data("TFTSet19")


def unit(name, star=1, items=(), **at):
    return {"name": name, "star": star, "items": list(items), "p": 0.95, **at}


def row(frame, **kw):
    return {"frame": frame, "stage": 3, "round_num": 2, "gold": 20, "hp": 80, "level": 4, "xp_current": 0, "xp_needed": 10, "streak": 2, "other_hp": [],
            "planning": True, "home_board": True, "timer_fill": 0.5, "free_rerolls": 0, "augments": [], "item_in_hand": None, "bench_items": [],
            "shop_slots": ["Vi", "Jax", None, None, None], "shop_prices": [5, 2, None, None, None], "board": [], "bench": [], **kw}


def rounds(game, **kw):
    acts = [{"kind": "buy", "name": "Vi", "cost": 5, "state_frame": 1, "frame": 2, "confirmed": True},
            {"kind": "to_board", "name": "Vi", "star": 1, "state_frame": 2, "frame": 3, "confirmed": True}]
    return his_rounds([row(1), row(2, gold=15, bench=[unit("Vi")]), row(3, gold=15, board=[unit("Vi", hex=[0, 1])])], acts, game)


def likes(*wanted):
    """Scores a choice by its place among the wanted ones (champion names or kinds)."""
    def scores(examples):
        out = []
        for e in examples:
            at = [next((len(wanted) - i for i, w in enumerate(wanted) if w == k[0] or w == k[:2]), 0) for k in e["keys"]]
            out.append(np.array(at, float))
        return out
    return scores


def test_his_own_choices_give_his_board(game):
    rs = rounds(game)
    ran = play(rs, likes(("buy", "Vi"), "to_board", "end"), Encoder(game, clock=False), game)
    assert ran[0]["keys"] == [("buy", "Vi"), ("to_board", "Vi", 1), ("end",)]
    s = score(rs, ran, game)
    assert (s["board"], s["units"], s["gold"], s["level"], s["rounds"]) == (1.0, 1.0, 0.0, 1.0, 1)


def test_doing_nothing_changes_nothing(game):
    rs = rounds(game)
    s = score(rs, play(rs, likes("end"), Encoder(game, clock=False), game), game)
    assert s["board"] == 0.0 and s["gold"] == 5.0 and s["actions"] == 0.0 and s["his_actions"] == 2.0


def test_half_right(game):
    rs = rounds(game)                                     # both bought, both put on: of two changes one is his
    s = score(rs, play(rs, likes("buy", "to_board", "end"), Encoder(game, clock=False), game), game)
    assert s["board"] == pytest.approx(2 / 3) and s["gold"] == -2.0


def test_a_round_left_alone(game):
    rs = his_rounds([row(1), row(2)], [], game)
    enc = Encoder(game, clock=False)
    assert score(rs, play(rs, likes("end"), enc, game), game)["alone"] == 1.0
    assert score(rs, play(rs, likes("buy", "to_board", "end"), enc, game), game)["alone"] == 0.0


def test_playing_stops_after_so_many_choices(game):
    rs = his_rounds([row(1, gold=400), row(2, gold=400)], [], game)
    ran = play(rs, likes("reroll"), Encoder(game, clock=False), game, most=7)
    assert ran[0]["capped"] and len(ran[0]["keys"]) == 7 and ran[0]["round"].over
