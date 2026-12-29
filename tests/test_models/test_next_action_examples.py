import numpy as np
import pytest

from src.models.next_action.examples import CAND, Encoder, choices
from src.state.game_data import load_game_data


@pytest.fixture(scope="module")
def game():
    return load_game_data("TFTSet19")


def unit(name, star=1, items=(), **at):
    return {"name": name, "star": star, "items": list(items), "p": 0.95, **at}


def row(**kw):
    return {"frame": 1, "stage": 3, "round_num": 2, "gold": 10, "hp": 80, "level": 6, "xp_current": 4, "xp_needed": 36, "streak": 2,
            "other_hp": [90, 70], "planning": True, "timer_fill": 0.5, "free_rerolls": 0, "augments": ["Silver Spoon"],
            "shop_slots": ["Zac", None, "Vi", "Vi", "Jinx"], "shop_prices": [1, None, 2, 2, 30],
            "board": [unit("Vi", 1, hex=[0, 1]), unit("Jax", 2, ["Red Buff"], hex=[0, 2])],
            "bench": [unit("Vi", 1, slot=0), unit("_unknown", 1, slot=1)], "bench_items": ["B.F. Sword"], "item_in_hand": None, **kw}


def test_choices_are_what_can_be_done_in_the_state(game):
    got = choices(row(), game)
    assert ("buy", "Zac") in got and got.count(("buy", "Vi")) == 1
    assert ("buy", "Jinx") not in got                                     # 30 gold
    assert {("sell", "Vi", 1), ("sell", "Jax", 2), ("to_bench", "Jax", 2), ("to_board", "Vi", 1)} <= set(got)
    assert ("to_board", "Jax", 2) not in got and not any("_unknown" in c for c in got)
    assert {("equip", "B.F. Sword", "Vi"), ("equip", "B.F. Sword", "Jax")} <= set(got)
    assert ("reroll",) in got and ("buy_xp",) in got and ("end",) in got


def test_no_gold_no_reroll_but_a_free_one(game):
    assert ("reroll",) not in choices(row(gold=1), game) and ("buy_xp",) not in choices(row(gold=3), game)
    assert ("reroll",) in choices(row(gold=1, free_rerolls=2), game)
    assert ("buy_xp",) not in choices(row(level=10), game)


def test_an_item_in_the_hand_can_go_on_a_unit(game):
    assert ("equip", "Giant Slayer", "Vi") in choices(row(bench_items=[], item_in_hand="Giant Slayer"), game)


def test_an_open_choice_offers_its_cards(game):
    assert ("pick", "Max Build") in choices(row(), game, ["Max Build", "Silver Spoon"])


def test_an_example_marks_the_targets_among_the_choices(game):
    enc = Encoder(game)
    d = {"frame": 1, "round": (3, 2), "targets": {("buy", "Zac"), ("buy", "Jinx")}, "options": [], "before": [("reroll",)]}
    e = enc.example(row(), d)
    assert e["keys"][int(np.flatnonzero(e["target"])[0])] == ("buy", "Zac") and e["target"].sum() == 1      # Jinx can't be bought
    assert e["cand"].shape == (len(e["keys"]), len(CAND)) and np.isfinite(e["cand"]).all() and np.isfinite(e["state"]).all()
    assert len(e["state"]) == len(enc.STATE)
    assert enc.example(row(), {**d, "targets": {("buy", "Jinx")}}) is None      # nothing he did was possible here


def test_a_buy_knows_the_copies_he_has(game):
    enc = Encoder(game)
    e = enc.example(row(), {"frame": 1, "round": (3, 2), "targets": {("buy", "Vi")}, "options": [], "before": []})
    f = dict(zip(CAND, e["cand"][e["keys"].index(("buy", "Vi"))]))
    assert f["copies"] * 9 == pytest.approx(2) and f["stars_up"] == 1 and f["on_board"] == 1
    f = dict(zip(CAND, e["cand"][e["keys"].index(("buy", "Zac"))]))
    assert f["copies"] == 0 and f["stars_up"] == 0 and f["on_board"] == 0


def test_missing_readings_do_not_break_it(game):
    enc = Encoder(game)
    bare = row(gold=None, hp=None, level=None, xp_current=None, xp_needed=None, streak=None, other_hp=[], timer_fill=None,
               free_rerolls=None, shop_slots=[None] * 5, shop_prices=[None] * 5, board=[], bench=[], bench_items=[])
    e = enc.example(bare, {"frame": 1, "round": (3, 2), "targets": {("end",)}, "options": [], "before": []})
    assert np.isfinite(e["cand"]).all() and np.isfinite(e["state"]).all() and e["target"].sum() == 1


def test_the_clock_can_be_hidden(game):
    with_, without = Encoder(game), Encoder(game, clock=False)
    a, b = with_.state(row(), []), without.state(row(), [])
    differ = {n for n, x, y in zip(Encoder.STATE, a, b) if x != y}
    assert differ == {"timer", "planning"} and (without.state(row(timer_fill=0.0, planning=False), []) == b).all()


def test_a_state_can_be_described_without_knowing_what_was_done(game):
    enc, keys = Encoder(game), choices(row(), game)
    seen = enc.view(row(), keys, [("reroll",)])
    known = enc.example(row(), {"targets": {("reroll",)}, "before": [("reroll",)]})
    assert set(seen) == set(known) and not seen["target"].any()
    assert all((seen[k] == known[k]).all() for k in ("state", "cand", "cand_id", "tok", "past")) and seen["keys"] == known["keys"]


def test_a_misread_streak_or_xp_stays_in_range(game):
    """v2947419635/game_11 reads a streak of 210 on one frame, y9MEXIgsZhw/game_00 999 XP at level 10."""
    enc = Encoder(game)
    s = dict(zip(enc.STATE, enc.view(row(streak=210, xp_current=1, xp_needed=999), [("end",)], [])["state"].tolist()))
    assert s["streak"] == 2.5 and s["xp_left"] < 1.7
    assert dict(zip(enc.STATE, enc.view(row(streak=-7), [("end",)], [])["state"].tolist()))["streak"] == pytest.approx(-7 / 6)
