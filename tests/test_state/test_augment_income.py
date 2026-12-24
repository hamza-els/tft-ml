"""Augments that change the XP and the interest a round brings (src/state/economy.py), and what the action reader makes of it."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state.actions import derive_actions, proven  # noqa: E402
from src.state.economy import round_income, round_xp  # noqa: E402
from src.state.game_data import load_game_data  # noqa: E402

SHOPS = {1: ["Yorick", "Karma", "Rakan", "Akali", "Kobuko"], 2: ["Varus", "Leona", "Azir", "Diana", "Shen"]}


def _rows(change: list[tuple], augments=()):
    """(round, gold, xp) per step, 6 rows each, level 5 with 20 XP to go to 6."""
    out = []
    for rnd, gold, xp in change:
        for _ in range(6):
            out.append({"frame": 100 + len(out), "stage": rnd[0], "round_num": rnd[1], "planning": True, "home_board": True,
                        "shop_visible": True, "shop_slots": SHOPS[rnd[1] % 2 + 1], "gold": gold, "level": 5, "xp_current": xp,
                        "xp_needed": 20, "streak": 0, "augments": list(augments), "bench": [], "board": []})
    return out


@pytest.mark.parametrize("new, augments, amounts", [
    ((3, 2), [], (2,)),
    ((3, 2), ["Late Game Scaling"], (4, 2)),
    ((3, 7), ["Late Game Scaling"], (2,)),               # monsters: not a player combat round
    ((3, 3), ["Patient Study"], (4, 5, 2, 3)),           # 2 for a win, 3 for a loss, some rows before the round's own 2
    ((3, 1), ["Patient Study"], (2,)),                   # after monsters
    ((3, 5), ["Patient Study"], (2,)),                   # after the carousel
])
def test_xp_a_round_brings(new, augments, amounts):
    assert round_xp(new, augments) == amounts


@pytest.mark.parametrize("augments, income", [([], 10), (["Hedge Fund"], 12), (["Hustler"], 5), (["Going Long"], 5)])
def test_interest(augments, income):
    assert round_income((3, 2), 73, 0, augments) == income


def test_xp_from_an_augment_is_not_bought():
    rows = _rows([((3, 2), 20, 4), ((3, 3), 27, 8), ((3, 4), 27, 8)], ["Late Game Scaling"])
    actions, _ = derive_actions(rows[:12], load_game_data())
    assert [a["kind"] for a in actions if a["kind"] != "income"] == []


def test_xp_bought_on_top_of_an_augments():
    rows = _rows([((3, 2), 20, 4), ((3, 3), 23, 12)], ["Late Game Scaling"])          # 7 gold came, 4 spent
    actions, _ = derive_actions(rows, load_game_data())
    assert [(a["kind"], proven(a)) for a in actions if a["kind"] != "income"] == [("buy_xp", True)]


def test_patient_study_after_a_lost_fight():
    rows = _rows([((3, 2), 20, 4), ((3, 3), 27, 9)], ["Patient Study"])
    actions, stats = derive_actions(rows, load_game_data())
    assert [a["kind"] for a in actions if a["kind"] != "income"] == [] and not stats["stretch_xp_odd"]


# from the texts on the choice cards (2026-12-24)

@pytest.mark.parametrize("new, augments, amounts", [
    ((3, 1), ["Epoch"], (6, 10, 2)),                     # every stage start: 4 XP, Epoch+ (one name here) 8
    ((3, 2), ["Epoch"], (2,)),
    ((3, 3), ["Clear Mind"], (2, 5, 3)),                 # 3 when the bench is empty at the end of a player combat
    ((3, 1), ["Clear Mind"], (2,)),
    ((2, 4), ["Time Skip"], (2, 34)),                    # 32 once, three rounds after the pick
])
def test_xp_from_the_card_texts(new, augments, amounts):
    assert round_xp(new, augments) == amounts


def test_epoch_is_not_bought():
    rows = _rows([((3, 7), 20, 4), ((4, 1), 27, 10)], ["Epoch"])
    actions, _ = derive_actions(rows, load_game_data())
    assert [a["kind"] for a in actions if a["kind"] != "income"] == []


def test_upward_mobility_makes_xp_cheaper():
    """Buying XP costs 1 less: 3 gold for 4 XP closes the gold."""
    rows = _rows([((3, 2), 20, 4), ((3, 3), 24, 10)], ["Upward Mobility"])            # 7 gold came, 3 spent
    actions, _ = derive_actions(rows, load_game_data())
    assert [(a["kind"], proven(a)) for a in actions if a["kind"] != "income"] == [("buy_xp", True)]
