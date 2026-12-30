"""Playing whole rounds and comparing what stands there afterwards (src/models/next_action/free_run.py)."""
import numpy as np
import pytest

from src.models.next_action.examples import KINDS, Encoder
from src.models.next_action.free_run import dealt_shops, play, score
from src.models.next_action.replay import his_rounds
from src.models.next_action.simulator import World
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
    on = {"gold": 15, "board": [unit("Vi", hex=[0, 1])]}
    return his_rounds([row(0.5), row(1), row(2, gold=15, bench=[unit("Vi")]), row(3, **on), row(4, **on)], acts, game)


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


def test_playing_deals_shops_past_his_last(game):
    rs = rounds(game)
    ran = play(rs, likes("reroll", "end"), Encoder(game, clock=False), game, more={4: [[("Jax", 2)] * 5]})
    assert ran[0]["keys"].count(("reroll",)) == 10 and ran[0]["round"].beyond == 10
    assert ran[0]["round"].row["shop_slots"] == ["Jax"] * 5 and not rs[0]["world"].more                    # his own round stays as it was
    assert score(rs, ran, game)["beyond"] == 10


def test_dealt_shops_are_whole_ones_he_rolled_to_by_level():
    full, half = [("Vi", 5)] * 5, [("Jax", 2), None, None, None, None]
    def rnd(level, shops, *keys):
        return {"start": {"level": level}, "world": World(shops=shops), "steps": [{"key": k} for k in keys]}
    got = dealt_shops([rnd(4, [half, full, half, None]), rnd(6, [full, full]), rnd(6, [None, full], ("buy_xp",))])
    assert got == {4: [full], 6: [full]}                  # not a round's first shop (it can be bought from already), nor where the level may have risen


def test_plays_of_one_round_share_what_is_the_same(game):
    rs = rounds(game) * 6
    enc, asked = Encoder(game, clock=False), []

    def even(examples):
        asked.append(len(examples))
        return [np.zeros(len(e["keys"])) for e in examples]
    alone = play(rs, even, enc, game, draw=np.random.default_rng(3), luck=[0] * 6)
    apart = sum(asked)
    asked.clear()
    shared = play(rs, even, enc, game, draw=np.random.default_rng(3), luck=[0] * 6, share=True)
    assert [o["keys"] for o in shared] == [o["keys"] for o in alone]
    assert asked[0] == 1 and sum(asked) < apart
    assert len({tuple(o["keys"]) for o in shared}) > 1
