"""Items put on units, from what left the item column and what the units hold after (src/state/equips.py)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state.equips import equip_actions  # noqa: E402
from src.state.game_data import load_game_data  # noqa: E402

BOW, VEST, SWORD, CLOAK = "Recurve Bow", "Chain Vest", "B.F. Sword", "Negatron Cloak"


@pytest.fixture(scope="module")
def game():
    return load_game_data("TFTSet19")


def _rows(*steps):
    """(column, {champion: items}, planning) per step, each held for 3 rows (1.5 s); units keep their hex."""
    out = []
    for column, units, planning in steps:
        for _ in range(3):
            out.append({"frame": 100 + len(out), "stage": 3, "round_num": 2, "home_board": True, "planning": planning,
                        "in_game": True, "bench_items": list(column), "bench": [],
                        "board": [{"name": n, "star": 1, "hex": [0, k], "items": list(x)} for k, (n, x) in enumerate(units.items())]})
    return out


def _short(actions):
    return [(a["kind"], a["item"], a["name"], a.get("makes"), a["confirmed"]) for a in actions]


def test_a_component_dropped_on_a_unit(game):
    rows = _rows(([BOW, VEST], {"Jax": []}, True), ([VEST], {"Jax": [BOW]}, True))
    acts, _ = equip_actions(rows, game)
    assert _short(acts) == [("equip", BOW, "Jax", None, True)]
    assert acts[0]["to"] == ["h", 0, 0] and (acts[0]["state_frame"], acts[0]["frame"]) == (102, 103)


def test_the_second_component_makes_the_item(game):
    rows = _rows(([VEST], {"Jax": [BOW]}, True), ([], {"Jax": ["Titan's Resolve"]}, True)) if set(
        game.items["Titan's Resolve"]["recipe"]) == {BOW, VEST} else None
    assert rows is not None, "the recipe changed"
    assert _short(equip_actions(rows, game)[0]) == [("equip", VEST, "Jax", "Titan's Resolve", True)]


def test_two_components_dropped_in_a_fight_show_as_one_item_after_it(game):
    a, b = game.items["Bloodthirster"]["recipe"]
    rows = _rows(([a, b, BOW], {"Jax": [], "Braum": []}, True), ([b, BOW], {}, False), ([BOW], {}, False),
                 ([BOW], {"Jax": ["Bloodthirster"], "Braum": []}, True))
    acts, _ = equip_actions(rows, game)
    assert _short(acts) == [("equip", a, "Jax", None, True), ("equip", b, "Jax", "Bloodthirster", True)]
    assert [x["frame"] for x in acts] == [103, 106]       # dated by the column, not by the next planning phase


def test_a_whole_item_from_the_column(game):
    rows = _rows((["Bloodthirster"], {"Jax": [BOW]}, True), ([], {"Jax": [BOW, "Bloodthirster"]}, True))
    assert _short(equip_actions(rows, game)[0]) == [("equip", "Bloodthirster", "Jax", None, True)]


def test_an_item_out_of_sight_for_a_moment_is_not_put_on_again(game):
    rows = _rows(([], {"Jax": [BOW]}, True), ([], {"Jax": []}, True), ([], {"Jax": [BOW]}, True))
    assert equip_actions(rows, game)[0] == []


def test_a_unit_that_came_with_its_item_was_not_given_it(game):
    rows = _rows(([], {}, True), ([], {"Jax": [BOW]}, True))
    acts, stats = equip_actions(rows, game)
    assert acts == [] and stats["came_with_items"] == 1


def test_another_players_column_says_nothing(game):
    rows = _rows(([BOW], {"Jax": []}, True), ([SWORD, CLOAK], {}, False), ([BOW], {"Jax": []}, True))
    for r in rows[3:6]:
        r["home_board"] = False
    assert equip_actions(rows, game)[0] == []


def test_an_item_gone_from_the_column_that_no_unit_shows(game):
    rows = _rows(([BOW, VEST], {"Jax": []}, True), *[([VEST], {"Jax": []}, True)] * 10)
    assert _short(equip_actions(rows, game)[0]) == [("equip", BOW, None, None, False)]


def test_an_item_gone_for_a_moment_is_in_the_hand(game):
    rows = _rows(([BOW, VEST], {"Jax": []}, True), ([VEST], {"Jax": []}, True), *[([BOW, VEST], {"Jax": []}, True)] * 9)
    assert equip_actions(rows, game)[0] == []


def test_an_item_shown_on_a_unit_but_never_seen_leaving_the_column(game):
    rows = _rows(([], {"Jax": []}, True), *[([], {"Jax": [BOW]}, True)] * 3)
    assert _short(equip_actions(rows, game)[0]) == [("equip", BOW, "Jax", None, False)]


def test_copies_merging_bring_their_items_along(game):
    rows = _rows(([], {"Jax": [BOW]}, True), ([], {"Jax": [BOW]}, True))
    for r in rows[3:]:
        r["board"][0].update(star=2, hex=[1, 1])
    assert equip_actions(rows, game)[0] == []


def test_items_that_are_used_up(game):
    rows = _rows((["Reforger", BOW], {"Jax": []}, True), *[([BOW], {"Jax": []}, True)] * 10)
    assert _short(equip_actions(rows, game)[0]) == [("use_item", "Reforger", None, None, True)]


def test_thiefs_gloves_change_by_themselves(game):
    rows = _rows(([], {"Jax": ["Thief's Gloves"]}, True), *[([], {"Jax": ["Thief's Gloves", "Bloodthirster"]}, True)] * 4)
    assert equip_actions(rows, game)[0] == []


def test_item_taken_off_goes_back_to_the_column(game):
    rows = _rows(([], {"Jax": ["Bloodthirster"]}, True), *[(["Bloodthirster"], {"Jax": []}, True)] * 4)
    assert _short(equip_actions(rows, game)[0]) == [("unequip", "Bloodthirster", "Jax", None, True)]


def test_a_radiant_item_read_without_its_shine(game):
    rows = _rows((["Radiant Bloodthirster"], {"Jax": []}, True), ([], {"Jax": ["Bloodthirster"]}, True))
    assert _short(equip_actions(rows, game)[0]) == [("equip", "Radiant Bloodthirster", "Jax", None, True)]


def test_thiefs_gloves_put_on(game):
    glove = "Sparring Gloves"
    rows = _rows(([glove, glove], {"Jax": []}, True), ([glove], {"Jax": [glove]}, True),
                 ([], {"Jax": ["Thief's Gloves", "Bloodthirster", "Red Buff"]}, True))
    assert _short(equip_actions(rows, game)[0]) == [("equip", glove, "Jax", None, True),
                                                    ("equip", glove, "Jax", "Thief's Gloves", True)]


def test_items_that_turn_into_others_were_not_used(game):
    """Pandora's Items: what lies in the column is another item each round."""
    rows = _rows(([BOW, VEST], {"Jax": []}, True), *[([SWORD, VEST], {"Jax": []}, True)] * 9)
    assert equip_actions(rows, game)[0] == []


def test_an_item_seen_in_the_column_only_once_before_it_went_on(game):
    rows = _rows(([], {"Jax": []}, True), ([], {"Jax": ["Bloodthirster"]}, True), ([], {"Jax": ["Bloodthirster"]}, True))
    rows[2]["bench_items"] = ["Bloodthirster"]
    acts, _ = equip_actions(rows, game)
    assert _short(acts) == [("equip", "Bloodthirster", "Jax", None, True)]
    assert (acts[0]["state_frame"], acts[0]["frame"]) == (102, 103)


def test_icons_that_show_long_after_the_drop(game):
    """The unit's icons were covered for a while: the one drop of that item without a taker."""
    rows = _rows(([BOW], {"Jax": []}, True), *[([], {"Jax": []}, True)] * 10, *[([], {"Jax": [BOW]}, True)] * 2)
    acts, _ = equip_actions(rows, game)
    assert _short(acts) == [("equip", BOW, "Jax", None, True)] and acts[0]["frame"] == 103


def test_a_unit_that_cannot_be_named(game):
    rows = _rows(([BOW], {"_unknown": []}, True), ([], {"_unknown": [BOW]}, True))
    acts, _ = equip_actions(rows, game)
    assert _short(acts) == [("equip", BOW, None, None, True)] and acts[0]["to"] == ["h", 0, 0]


def test_pandoras_items_change_at_a_rounds_start_also_when_some_were_used(game):
    rows = _rows(([BOW, VEST, CLOAK], {"Jax": []}, True), *[([SWORD], {"Jax": []}, True)] * 9)
    for r in rows:
        r["augments"] = ["Pandora's Items II"]
    assert len(equip_actions(rows, game)[0]) == 3          # within one round: used
    for r in rows[3:]:
        r["round_num"] = 3
    assert equip_actions(rows, game)[0] == []
