"""Items put on units, from what left the item column and what the units hold after (src/state/equips.py)."""

import json
import os
import subprocess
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


# --- 2026-12-24, second pass: what the open equips of 53 Set 19 games turned out to be ---------------------------------

TEAR, ROD, GLOVE, BELT = "Tear Of The Goddess", "Needlessly Large Rod", "Sparring Gloves", "Giant's Belt"
SHOJIN, BLOOD, DEATH = "Spear of Shojin", "Bloodthirster", "Deathblade"


def _full(actions):
    return [(a["kind"], a["item"], a["name"], a["check"]) for a in actions]


def test_two_components_combined_in_the_column(game):
    """9UQXNhcp0Xc/game_00 1451: the sword dragged onto the tear, the spear lies in the column 3 s later."""
    rows = _rows(([SWORD, TEAR, VEST], {"Jax": []}, True), ([VEST], {"Jax": []}, True), ([SHOJIN, VEST], {"Jax": []}, True),
                 *[([VEST], {"Jax": [SHOJIN]}, True)] * 3)
    acts, stats = equip_actions(rows, game)
    assert _full(acts) == [("combine", SHOJIN, None, "linked"), ("equip", SHOJIN, "Jax", "linked")]
    assert sorted(acts[0]["of"]) == sorted([SWORD, TEAR]) and stats["combined"] == 1
    assert (acts[0]["state_frame"], acts[0]["frame"]) == (102, 106)


def test_two_of_the_same_component_combined(game):
    rows = _rows(([GLOVE, GLOVE], {"Jax": []}, True), ([], {"Jax": []}, True), *[(["Thief's Gloves"], {"Jax": []}, True)] * 8)
    assert _full(equip_actions(rows, game)[0]) == [("combine", "Thief's Gloves", None, "linked")]


def test_the_combined_item_seen_for_one_reading_only(game):
    rows = _rows(([SWORD, TEAR], {"Jax": []}, True), ([], {"Jax": []}, True), *[([], {"Jax": [SHOJIN]}, True)] * 3)
    rows[5]["bench_items"] = [SHOJIN]
    assert _full(equip_actions(rows, game)[0]) == [("combine", SHOJIN, None, "linked"), ("equip", SHOJIN, "Jax", "linked")]


def test_a_component_a_unit_got_was_not_combined_in_the_column(game):
    """nkFgoUAcU-w/game_07 37906: the rod went onto Ahri; the Morellonomicon that came then was no combination."""
    a, b = game.items["Morellonomicon"]["recipe"]
    gone = next(x for x in game.items["Jeweled Gauntlet"]["recipe"] if x in (a, b))
    other = next(x for x in game.items["Jeweled Gauntlet"]["recipe"] if x != gone)
    rows = _rows(([a, b], {"Ahri": [other]}, True), ([], {"Ahri": ["Jeweled Gauntlet"]}, True),
                 *[(["Morellonomicon"], {"Ahri": ["Jeweled Gauntlet"]}, True)] * 8)
    acts, _ = equip_actions(rows, game)
    assert ("equip", gone, "Ahri", "linked") in _full(acts) and not [x for x in acts if x["kind"] == "combine"]


def test_the_column_on_an_away_fight_is_his_own(game):
    """The shop bar shows on away fights, not while he looks at another player."""
    rows = _rows(([SWORD], {"Jax": []}, True), ([SWORD, BOW], {}, False), ([SWORD], {}, False), ([SWORD], {"Jax": [BOW]}, True),
                 ([SWORD], {"Jax": [BOW]}, True))
    for r in rows[3:9]:
        r.update(home_board=False, shop_visible=True)
    acts, _ = equip_actions(rows, game)
    assert _full(acts) == [("equip", BOW, "Jax", "linked")] and acts[0]["frame"] == 106


def test_a_column_under_the_team_planner_is_no_empty_column(game):
    """y9MEXIgsZhw/game_08 38194: the planner darkens the column, all of it is 'gone' within half a second."""
    rows = _rows((["Item Remover", BOW, "Reforger", SWORD], {"Jax": []}, True), *[([], {"Jax": []}, True)] * 10)
    assert equip_actions(rows, game)[0] == []
    rows = _rows(([BOW], {"Jax": []}, True), *[([], {"Jax": []}, True)] * 10)      # the last item: used
    assert _full(equip_actions(rows, game)[0]) == [("equip", BOW, None, "no_unit")]


def test_an_item_that_replaces_another_with_a_component_in_common(game):
    """Morellonomicon on, Jeweled Gauntlet off: both hold a rod, it is still the whole item that went on."""
    rows = _rows((["Morellonomicon"], {"Mel": ["Jeweled Gauntlet"]}, True), *[(["Jeweled Gauntlet"], {"Mel": ["Morellonomicon"]}, True)] * 4)
    acts, _ = equip_actions(rows, game)
    assert ("equip", "Morellonomicon", "Mel", "linked") in _full(acts)
    assert not [a for a in acts if not a["confirmed"]]


def test_clones_show_an_item_that_was_put_on_once(game):
    """Rakan's two clones wear what he wears."""
    rows = _rows((["Void Staff"], {"Rakan": []}, True), *[([], {"Rakan": ["Void Staff"]}, True)] * 3)
    for r in rows:
        r["board"] += [dict(r["board"][0], hex=[1, 1]), dict(r["board"][0], hex=[1, 2])]
    assert _full(equip_actions(rows, game)[0]) == [("equip", "Void Staff", "Rakan", "linked")]


def test_an_item_that_goes_from_one_unit_to_another(game):
    """LTMieHzCBSw: taken off and put on within a look, never at rest in the column."""
    rows = _rows(*[([], {"Olaf": [BLOOD], "Braum": []}, True)] * 3, *[([], {"Olaf": [], "Braum": [BLOOD]}, True)] * 4)
    acts, stats = equip_actions(rows, game)
    assert _full(acts) == [("equip", BLOOD, "Braum", "linked")] and acts[0]["from_unit"] == "Olaf" and stats["moved"] == 1


def test_a_unit_read_under_another_name_for_a_moment_was_given_nothing(game):
    """nkFgoUAcU-w/game_04: Aphelios with his three items is 'Amumu' for four rows."""
    rows = _rows(([], {"Aphelios": [BLOOD, DEATH], "Amumu": []}, True), ([], {"Aphelios": [], "Amumu": [BLOOD, DEATH]}, True),
                 ([], {"Aphelios": [], "Amumu": [BLOOD, DEATH]}, True), *[([], {"Aphelios": [BLOOD, DEATH], "Amumu": []}, True)] * 4)
    assert equip_actions(rows, game)[0] == []


def test_a_unit_shown_twice_while_it_is_dragged_was_given_nothing(game):
    """9UQXNhcp0Xc/game_11: Kayn in the hand and still on his hex."""
    rows = _rows(*[([], {"Kayn": [BLOOD]}, True)] * 6)
    for r in rows[6:10]:
        r["board"].append(dict(r["board"][0], hex=[3, 3]))
    assert equip_actions(rows, game)[0] == []


def test_items_taken_off_and_put_back_on(game):
    """nkFgoUAcU-w/game_01 Shyvana: off and on again within a fight, the same set before and after."""
    rows = _rows(([], {"Shyvana": [BLOOD]}, True), ([BLOOD], {}, False), ([], {}, False), *[([], {"Shyvana": [BLOOD]}, True)] * 3)
    acts, _ = equip_actions(rows, game)
    assert _full(acts) == [("unequip", BLOOD, "Shyvana", "linked"), ("equip", BLOOD, "Shyvana", "linked")]
    assert [a["frame"] for a in acts] == [103, 106]


def test_items_put_back_on_two_units_stay_nameless_when_one_copy_stayed(game):
    """Two units held it, one copy came off and went back on: whose it was can't be told."""
    rows = _rows(([], {"Jax": [BLOOD], "Olaf": [BLOOD]}, True), ([BLOOD], {}, False), ([], {}, False),
                 *[([], {"Jax": [BLOOD], "Olaf": [BLOOD]}, True)] * 8)
    assert _full(equip_actions(rows, game)[0]) == [("equip", BLOOD, None, "no_unit")]


def test_an_item_a_unit_shows_on_one_row_only(game):
    """LTMieHzCBSw/game_01 Renekton: put on, then reforged at once."""
    rows = _rows(([CLOAK, "Reforger"], {"Renekton": []}, True), (["Reforger"], {"Renekton": []}, True), *[([], {"Renekton": []}, True)] * 9)
    rows[4]["board"][0]["items"] = [CLOAK]
    assert _full(equip_actions(rows, game)[0]) == [("equip", CLOAK, "Renekton", "linked"), ("use_item", "Reforger", None, "linked")]


def test_an_item_whose_icon_on_the_unit_is_unknown(game):
    """11q1c-qgT18/game_03: Lich Bane left the column, Bard has one icon more that no template knows."""
    rows = _rows((["Lich Bane"], {"Bard": [BLOOD], "Jax": []}, True), *[([], {"Bard": [BLOOD, None], "Jax": []}, True)] * 10)
    assert _full(equip_actions(rows, game)[0]) == [("equip", "Lich Bane", "Bard", "linked")]


def test_an_icon_that_becomes_readable_is_no_new_item(game):
    rows = _rows(([], {"Taric": [BLOOD, None]}, True), *[([], {"Taric": [BLOOD, DEATH]}, True)] * 5)
    assert equip_actions(rows, game)[0] == []


def test_icons_drawn_a_moment_after_the_unit_came(game):
    """9UQXNhcp0Xc/game_07 Taric: bought back or from the carousel, his items show 3 s after his bar."""
    rows = _rows(([], {"Jax": []}, True), ([], {"Jax": [], "Taric": []}, True), *[([], {"Jax": [], "Taric": [BLOOD]}, True)] * 5)
    acts, stats = equip_actions(rows, game)
    assert acts == [] and stats["came_with_items"] == 1


def test_icons_not_drawn_yet_after_a_fight(game):
    """The drop was in the fight; the first looks after it show the unit without icons."""
    rows = _rows(([BOW, SWORD], {"Jax": []}, True), ([SWORD], {}, False), *[([SWORD], {}, False)] * 12, ([SWORD], {"Jax": []}, True),
                 *[([SWORD], {"Jax": [BOW, VEST]}, True)] * 3)
    acts, _ = equip_actions(rows, game)
    assert ("equip", BOW, "Jax", "linked") in _full(acts) and not [a for a in acts if a["name"] is None]


def test_an_item_that_was_never_readable_in_the_column(game):
    """nkFgoUAcU-w/game_06 Gnar: an extra unreadable slot comes and goes as he gets the item."""
    rows = _rows(([BOW], {"Gnar": []}, True), ([BOW, None], {"Gnar": []}, True), *[([BOW], {"Gnar": [BLOOD]}, True)] * 5)
    acts, _ = equip_actions(rows, game)
    assert _full(acts) == [("equip", BLOOD, "Gnar", "linked")] and acts[0]["via"] == "unread slot"


def test_a_slot_unreadable_under_the_cursor_is_not_an_extra_one(game):
    rows = _rows(([BOW, VEST], {"Gnar": []}, True), ([BOW, None], {"Gnar": []}, True), *[([BOW, VEST], {"Gnar": [BLOOD]}, True)] * 5)
    assert _full(equip_actions(rows, game)[0]) == [("equip", BLOOD, "Gnar", "no_drop")]


def test_bards_horn_leaves_with_him(game):
    """It lies in the column while Bard is on the board without it."""
    horn = "Bard's Horn of the Traveler"
    rows = _rows(([horn], {"Bard": [], "Jax": []}, True), *[([], {"Jax": []}, True)] * 10)
    acts, stats = equip_actions(rows, game)
    assert acts == [] and stats["changed_by_itself"] == 1
    rows = _rows(([horn], {"Bard": []}, True), *[([], {"Bard": [horn]}, True)] * 10)
    assert _full(equip_actions(rows, game)[0]) == [("equip", horn, "Bard", "linked")]


@pytest.mark.parametrize("item", ["Gwen's Scissors", "Energetic Charm", "Fearless Charm"])
def test_more_items_that_are_used_up(game, item):
    rows = _rows(([item, BOW], {"Jax": []}, True), *[([BOW], {"Jax": []}, True)] * 10)
    assert _full(equip_actions(rows, game)[0]) == [("use_item", item, None, "linked")]


def test_an_item_dropped_when_no_board_was_seen_any_more(game):
    """The last fight of a game: nothing can confirm it."""
    rows = _rows(([BOW], {"Jax": []}, True), *[([], {}, False)] * 10)
    assert _full(equip_actions(rows, game)[0]) == [("equip", BOW, None, "no_look")]


def test_after_a_wrong_combination_both_components_are_matched(game):
    """y9MEXIgsZhw/game_02 Elise: bow and tear went onto her, a second Void Staff came into the column 10 s later."""
    a, b = game.items["Void Staff"]["recipe"]
    rows = _rows(([a, b], {"Elise": []}, True), ([b], {"Elise": []}, True), ([], {"Elise": []}, True),
                 *[([], {"Elise": ["Void Staff"]}, True)] * 3, *[(["Void Staff"], {"Elise": ["Void Staff"]}, True)] * 4)
    assert _full(equip_actions(rows, game)[0]) == [("equip", a, "Elise", "linked"), ("equip", b, "Elise", "linked")]


def test_a_combined_item_lies_where_its_component_lay(game):
    """9UQXNhcp0Xc/game_04 21453: Sterak's Gage before the rod that stood behind sword and belt: combined there,
    whatever else a unit got a sword from. New items come in at the end."""
    a, b = game.items["Sterak's Gage"]["recipe"]
    rows = _rows(([a, b, CLOAK], {"Graves": [], "Jax": []}, True), (["Sterak's Gage", CLOAK], {"Graves": [], "Jax": []}, True),
                 *[([CLOAK], {"Graves": ["Sterak's Gage"], "Jax": [a]}, True)] * 4)
    acts = _full(equip_actions(rows, game)[0])
    assert ("combine", "Sterak's Gage", None, "linked") in acts and ("equip", "Sterak's Gage", "Graves", "linked") in acts
    rows = _rows(([a, b, CLOAK], {"Graves": []}, True), ([CLOAK, "Sterak's Gage"], {"Graves": []}, True),
                 *[([CLOAK, "Sterak's Gage"], {"Graves": []}, True)] * 8)
    assert not [x for x in equip_actions(rows, game)[0] if x["kind"] == "combine"]


def test_an_item_that_left_later_is_not_what_a_unit_showed_before(game):
    """nkFgoUAcU-w/game_02 13271: of two swords the first is on Vayne, the one that left after that went onto Swain."""
    rows = _rows(([SWORD, SWORD], {"Vayne": [], "Swain": []}, True), ([SWORD], {}, False), ([SWORD], {}, False), ([SWORD], {}, False),
                 ([SWORD], {"Vayne": [SWORD], "Swain": []}, True), ([], {"Vayne": [SWORD], "Swain": [SWORD]}, True),
                 ([], {"Vayne": [SWORD], "Swain": [SWORD]}, True))
    acts, _ = equip_actions(rows, game)
    assert [(a["name"], a["frame"]) for a in acts] == [("Vayne", 103), ("Swain", 115)]


def test_items_taken_off_as_another_goes_on(game):
    """9UQXNhcp0Xc/game_08 Vayne: the remover, and Giant Slayer on her at once."""
    rows = _rows((["Giant Slayer"], {"Vayne": [BLOOD, DEATH]}, True), ([BLOOD, DEATH], {"Vayne": ["Giant Slayer"]}, True),
                 *[([BLOOD, DEATH], {"Vayne": ["Giant Slayer"]}, True)] * 3)
    assert sorted(_full(equip_actions(rows, game)[0])) == sorted([
        ("unequip", BLOOD, "Vayne", "linked"), ("unequip", DEATH, "Vayne", "linked"), ("equip", "Giant Slayer", "Vayne", "linked")])


def test_an_item_out_of_sight_for_a_moment_takes_nobodys_drop(game):
    """9UQXNhcp0Xc/game_13 59039: Kai'Sa's icons are gone for a second; the rod that left the column then went elsewhere."""
    a, b = game.items["Hextech Gunblade"]["recipe"]
    rod = next(x for x in (a, b) if x != SWORD)
    rows = _rows(([rod], {"Kai'Sa": ["Hextech Gunblade"], "Zoe": []}, True), ([rod], {"Kai'Sa": [], "Zoe": []}, True),
                 ([], {"Kai'Sa": ["Hextech Gunblade"], "Zoe": []}, True), *[([], {"Kai'Sa": ["Hextech Gunblade"], "Zoe": []}, True)] * 8)
    assert _full(equip_actions(rows, game)[0]) == [("equip", rod, None, "no_unit")]


def test_an_item_a_unit_held_before_can_be_built_again(game):
    """LTMieHzCBSw/game_01 K'Sante: his Pentakill Emblem was gone; sword and spatula leave the column, and he has it again."""
    a, b = game.items["Bloodthirster"]["recipe"]
    rows = _rows(([a, b], {"Jax": [BLOOD]}, True), ([a, b], {"Jax": []}, True), ([a, b], {"Jax": []}, True), ([b], {"Jax": []}, True),
                 ([], {"Jax": []}, True), *[([], {"Jax": [BLOOD]}, True)] * 3)
    assert _full(equip_actions(rows, game)[0]) == [("equip", a, "Jax", "linked"), ("equip", b, "Jax", "linked")]


def test_an_item_held_over_a_unit_belongs_to_the_one_that_keeps_it(game):
    """y9MEXIgsZhw/game_00 4935: Sunfire Cape in the hand over Leona for three rows, then on Wukong."""
    rows = _rows((["Sunfire Cape"], {"Leona": [], "Wukong": [], "Jax": []}, True), ([], {"Leona": ["Sunfire Cape"], "Wukong": [], "Jax": []}, True),
                 *[([], {"Leona": [], "Wukong": ["Sunfire Cape"], "Jax": []}, True)] * 4)
    acts, stats = equip_actions(rows, game)
    assert _full(acts) == [("equip", "Sunfire Cape", "Wukong", "linked")] and "from_unit" not in acts[0]


def test_the_same_game_gives_the_same_actions_every_run(game, tmp_path):
    """One vest, five units that could have got it: which one must not hang on Python's random order of names."""
    names = ["Jax", "Nasus", "Olaf", "Braum", "Garen"]
    rows = _rows(([VEST], {n: [] for n in names}, True), ([], {}, False), *[([], {n: [VEST] for n in names}, True)] * 3)
    (tmp_path / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    code = ("import json, sys; from src.state.equips import equip_actions; from src.state.game_data import load_game_data; "
            "print(json.dumps(equip_actions(json.load(open(sys.argv[1], encoding='utf-8')), load_game_data('TFTSet19'))[0]))")
    runs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "rows.json")], stdout=subprocess.PIPE, text=True,
                             cwd=Path(__file__).resolve().parents[2], env={**os.environ, "PYTHONHASHSEED": str(k)}) for k in (1, 2, 3)]
    out = [r.communicate(timeout=60)[0] for r in runs]
    assert out[0].strip() and out[0] == out[1] == out[2]


def test_an_unreadable_slot_names_nothing_across_a_fight(game):
    """9UQXNhcp0Xc/game_11 50156: a red icon left the column in the fight, Swain shows Protector's Vow after it: not that one."""
    rows = _rows(([BOW], {"Jax": []}, True), ([BOW, None], {}, False), *[([BOW], {}, False)] * 14, *[([BOW], {"Jax": [BLOOD]}, True)] * 4)
    assert _full(equip_actions(rows, game)[0]) == [("equip", BLOOD, "Jax", "no_drop")]


def test_a_round_trip_needs_an_item_that_stays_out_of_the_column(game):
    """11q1c-qgT18/game_02 10884 Illaoi: she had her cloak back long before, the other one was only hidden for a second."""
    rows = _rows(([], {"Illaoi": [CLOAK]}, True), ([CLOAK], {}, False), ([], {}, False),
                 *[([], {"Illaoi": [CLOAK]}, True)] * 2, *[([CLOAK], {"Illaoi": [CLOAK]}, True)] * 6)
    acts = equip_actions(rows, game)[0]
    assert not [a for a in acts if a["kind"] == "equip"]


def test_a_reforger_takes_every_item_off_the_unit(game):
    # 11q1c-qgT18/game_00 1607: three items gone from Swain, others in the column two seconds later
    rows = _rows((["Reforger"], {"Swain": [BOW, "Bloodthirster"]}, True), ([], {"Swain": []}, True), ([], {"Swain": []}, True), ([VEST, "Red Buff"], {"Swain": []}, True))
    acts, _ = equip_actions(rows, game)
    off = [(a["item"], a["name"], a.get("via")) for a in acts if a["kind"] == "unequip"]
    assert sorted(off) == [("Bloodthirster", "Swain", "reforged"), (BOW, "Swain", "reforged")]
    assert all(a["confirmed"] and a["unit_frame"] == 103 for a in acts if a["kind"] == "unequip")


def test_items_that_go_out_of_sight_were_not_taken_off(game):
    rows = _rows(([BOW], {"Swain": [VEST]}, True), ([BOW], {"Swain": []}, True), ([BOW], {"Swain": []}, True))
    assert [a for a in equip_actions(rows, game)[0] if a["kind"] == "unequip"] == []


def test_a_removers_items_go_back_to_the_column(game):
    # v2960754709/game_03 15916: Viego's emblem lands under a slot that can't be read
    rows = _rows((["Item Remover"], {"Viego": ["Red Buff"]}, True), ([], {"Viego": []}, True), (["Item Remover", None], {"Viego": []}, True))
    assert [(a["item"], a["via"]) for a in equip_actions(rows, game)[0] if a["kind"] == "unequip"] == [("Red Buff", "removed")]


@pytest.mark.parametrize("before, after", [([VEST], ["Bramble Vest"]), (["Red Buff"], ["Red Buff"])])
def test_an_item_built_in_or_held_again_was_not_taken_off(game, before, after):
    # v2950395716/game_00 4378: the Chain Vest went into a Gargoyle Stoneplate; 4377: one row without the item
    rows = _rows((["Reforger"], {"Ekko": before}, True))
    rows += _rows(([], {"Ekko": after if after != before else []}, True), (["Reforger"], {"Ekko": after}, True), (["Reforger"], {"Ekko": after}, True))
    for i, r in enumerate(rows):
        r["frame"] = 100 + i
    assert [a for a in equip_actions(rows, game)[0] if a.get("via") in ("reforged", "removed")] == []


def test_the_remover_seen_in_the_hand_once(game):
    # v2951624825/game_12 50646: the column shows it again on the next row, the item lies there for one row and is picked up
    rows = _rows((["Item Remover"], {"Jinx": ["Red Buff"]}, True), (["Item Remover"], {"Jinx": []}, True), (["Item Remover"], {"Jinx": []}, True))
    rows[2].update(bench_items=[], item_in_hand="Item Remover")
    rows[5].update(bench_items=["Item Remover", "Red Buff"])
    assert [(a["item"], a["via"]) for a in equip_actions(rows, game)[0] if a["kind"] == "unequip"] == [("Red Buff", "removed")]


def test_thiefs_gloves_come_off(game):
    # v2953440803/game_06 32466: K'Sante's gloves, with the two items they had made
    rows = _rows((["Item Remover"], {"K'Sante": ["Edge of Night", "Blue Buff", "Thief's Gloves"]}, True),
                 (["Item Remover"], {"K'Sante": []}, True), (["Item Remover", "Thief's Gloves"], {"K'Sante": []}, True))
    acts, _ = equip_actions(rows, game)
    assert [(a["kind"], a["item"], a["name"]) for a in acts] == [("unequip", "Thief's Gloves", "K'Sante")]


def test_gloves_that_only_hide_for_a_moment_stay(game):
    a, b = ["Edge of Night", "Blue Buff", "Thief's Gloves"], ["Edge of Night", "Blue Buff"]
    rows = _rows(([], {"K'Sante": a}, True), ([], {"K'Sante": b}, True), ([], {"K'Sante": a}, True))
    assert equip_actions(rows, game)[0] == []


@pytest.mark.parametrize("lies, hand", [(["Red Buff"], None), ([None], None), ([], "Red Buff")])
def test_an_item_seen_off_the_unit_for_one_row_was_taken_off(game, lies, hand):
    # y9MEXIgsZhw/game_04 19443: no Remover seen in the hand, the item lies in the column for one row
    rows = _rows((["Item Remover"], {"Sett": ["Red Buff"]}, True), (["Item Remover"], {"Sett": []}, True), (["Item Remover"], {"Sett": []}, True))
    rows[4].update(bench_items=["Item Remover", *lies], item_in_hand=hand)
    assert [(a["item"], a["name"], a["via"]) for a in equip_actions(rows, game)[0] if a["kind"] == "unequip"] == [("Red Buff", "Sett", "removed")]


def test_a_component_from_one_unit_goes_into_an_item_on_another(game):
    """9UQXNhcp0Xc/game_01 at 2-5: gloves off Ziggs straight onto Yunara, the sword from the column on top: Infinity Edge."""
    gloves = "Sparring Gloves"
    assert set(game.items["Infinity Edge"]["recipe"]) == {SWORD, gloves}
    rows = _rows(([SWORD], {"Ziggs": [gloves], "Yunara": []}, True), ([], {"Ziggs": [], "Yunara": ["Infinity Edge"]}, True), *[([], {"Ziggs": [], "Yunara": ["Infinity Edge"]}, True)] * 3)
    acts, stats = equip_actions(rows, game)
    got = sorted((a["kind"], a["item"], a["name"], a.get("from_unit"), a["confirmed"]) for a in acts)
    assert got == [("equip", SWORD, "Yunara", None, True), ("equip", gloves, "Yunara", "Ziggs", True)] and stats["moved"] == 1


def test_a_component_another_unit_still_holds_did_not_go_into_the_item(game):
    gloves = "Sparring Gloves"
    rows = _rows(([SWORD], {"Ziggs": [gloves], "Yunara": []}, True), *[([], {"Ziggs": [gloves], "Yunara": ["Infinity Edge"]}, True)] * 4)
    acts, _ = equip_actions(rows, game)
    assert not any(a.get("from_unit") for a in acts)


def _by(actions, kind):
    return [(a["item"], a["name"]) for a in actions if a["kind"] == kind]


def test_components_put_together_unseen_before_they_went_on(game):
    """v2951534354/game_06 3-1: Ziggs keeps his tear beside the new Morellonomicon. A rod dropped on him would have joined the tear."""
    rod, belt = game.items["Morellonomicon"]["recipe"]
    tear = "Tear Of The Goddess"
    rows = _rows(([rod, belt], {"Ziggs": [tear]}, True), ([belt], {}, False), *[([], {}, False)] * 3, ([], {"Ziggs": [tear, "Morellonomicon"]}, True))
    acts, _ = equip_actions(rows, game)
    assert _short(acts) == [("combine", "Morellonomicon", None, None, True), ("equip", "Morellonomicon", "Ziggs", None, True)]
    assert sorted(acts[0]["of"]) == sorted((rod, belt)) and acts[1]["unit_frame"] == rows[-3]["frame"]


def test_components_that_join_one_after_the_other_were_dropped_singly(game):
    """The vest joins what lies on Jax, belt and tear come after it."""
    a, b = game.items["Spirit Visage"]["recipe"]
    rows = _rows(([VEST, a, b], {"Jax": [BOW]}, True), ([a, b], {"Jax": ["Titan's Resolve"]}, True), ([b], {}, False),
                 *[([], {}, False)] * 3, ([], {"Jax": ["Titan's Resolve", "Spirit Visage"]}, True))
    acts, _ = equip_actions(rows, game)
    assert _by(acts, "combine") == [] and _by(acts, "equip") == [(VEST, "Jax"), (a, "Jax"), (b, "Jax")]


def test_a_component_put_on_only_to_be_reforged(game):
    """v2949270678/game_09 36993: the sword lies on Leona for a second, then the Reforger makes a tear of it."""
    tear = "Tear Of The Goddess"
    rows = _rows(([SWORD, "Reforger"], {"Leona": []}, True), (["Reforger"], {"Leona": [SWORD]}, True), ([], {"Leona": [SWORD]}, True),
                 (["Reforger"], {"Leona": []}, True), *[(["Reforger", tear], {"Leona": []}, True)] * 8)
    rows[5:7] = [{**r, "bench_items": []} for r in rows[5:7]]
    del rows[7:9]
    rows = [{**r, "frame": 100 + k / 2} for k, r in enumerate(rows)]
    acts, _ = equip_actions(rows, game)
    assert _by(acts, "equip") == [(SWORD, "Leona")]
    assert [(a["item"], a["name"], a["via"]) for a in acts if a["kind"] == "unequip"] == [(SWORD, "Leona", "reforged")]


def test_loot_of_the_kind_that_was_built_in_is_nothing_taken_off(game):
    """v2951624825/game_00 3-7: Malzahar holds a bow, another falls out of a chest and goes onto him: Red Buff."""
    assert game.items["Red Buff"]["recipe"] == [BOW, BOW]
    rows = _rows(([], {"Malzahar": [BOW, "Bloodthirster"]}, True), ([BOW], {}, False), ([], {}, False),
                 ([], {"Malzahar": ["Red Buff", "Bloodthirster"]}, True))
    assert _short(equip_actions(rows, game)[0]) == [("equip", BOW, "Malzahar", "Red Buff", True)]


def test_an_item_picked_up_and_put_back_was_not_put_on(game):
    """v2949346794/game_09 65204: the rod in his hand for a second; the one that went onto Thresh left the column after that."""
    rod = "Needlessly Large Rod"
    rows = _rows(([rod], {"Thresh": [VEST]}, True), ([], {}, False), ([rod], {}, False), ([], {"Thresh": ["Crownguard"]}, True))
    assert sorted(game.items["Crownguard"]["recipe"]) == sorted((rod, VEST))
    assert _short(equip_actions(rows, game)[0]) == [("equip", rod, "Thresh", "Crownguard", True)]


def test_another_players_column_in_a_fight(game):
    """v2949270678/game_09 36176: a look at another player mid-fight that passed as his own board; then his column is back as it was."""
    own = ["Reforger", BOW, SWORD]
    rows = _rows((own, {"Neeko": [BOW]}, True), (own, {}, False), *[([CLOAK, VEST], {}, False)] * 9, (own, {}, False), (own, {"Neeko": [BOW]}, True))
    for r in rows:
        r["shop_visible"] = r["bench_items"] == own
    assert equip_actions(rows, game)[0] == []


def test_an_item_goes_back_to_the_unit_it_came_from(game):
    """11q1c-qgT18/game_04 20668: Shojin off Alune straight onto Janna, who had worn it some rounds before."""
    rows = _rows(*[([], {"Janna": ["Spear of Shojin"], "Alune": []}, True)] * 2, *[([], {"Janna": [], "Alune": ["Spear of Shojin"]}, True)] * 14,
                 *[([], {"Janna": ["Spear of Shojin"], "Alune": []}, True)] * 4)
    assert [(a["item"], a["name"], a.get("from_unit"), a["confirmed"]) for a in equip_actions(rows, game)[0] if a["kind"] == "equip"] == [
        ("Spear of Shojin", "Alune", "Janna", True), ("Spear of Shojin", "Janna", "Alune", True)]


def test_an_item_off_a_unit_sold_that_moment(game):
    """v2948143748/game_00 2888: Yasuo is sold, his gloves go onto Akali before the column shows them."""
    rows = _rows(*[([], {"Akali": [], "Yasuo": ["Bloodthirster"]}, True)] * 2, ([], {"Akali": []}, True), *[([], {"Akali": ["Bloodthirster"]}, True)] * 4)
    acts, _ = equip_actions(rows, game)
    assert [(a["item"], a["name"], a["confirmed"], a.get("from_unit"), a["via"]) for a in acts] == [("Bloodthirster", "Akali", True, None, "sold unit")]


def test_an_item_moved_in_a_fight_is_dated_when_it_left_the_other_unit(game):
    """v2950395716/game_04 23278: the Ionic Spark comes off Vladimir at the end of planning, after the fight Thresh shows it."""
    rows = _rows(*[([], {"Vladimir": ["Ionic Spark"], "Thresh": []}, True)] * 2, ([], {"Vladimir": [], "Thresh": []}, True), *[([], {}, False)] * 6,
                 *[([], {"Vladimir": [], "Thresh": ["Ionic Spark"]}, True)] * 3)
    acts, _ = equip_actions(rows, game)
    assert [(a["item"], a["name"], a["from_unit"], a["frame"], a["unit_frame"]) for a in acts] == [("Ionic Spark", "Thresh", "Vladimir", 106, 127)]


def test_a_drop_after_the_unit_showed_the_item_is_not_its_own(game):
    """K9afoFFDdHk/game_03 16928: Neeko had her Void Staff before the one left the column that went onto Seraphine."""
    rows = _rows((["Void Staff"], {"Neeko": [], "Seraphine": []}, True), *[(["Void Staff"], {"Neeko": ["Void Staff"], "Seraphine": []}, True)] * 2,
                 *[([], {"Neeko": ["Void Staff"], "Seraphine": ["Void Staff"]}, True)] * 4)
    assert ("Void Staff", "Neeko", True) not in [(a["item"], a["name"], a["confirmed"]) for a in equip_actions(rows, game)[0]]


def test_a_component_dropped_on_one_that_came_later(game):
    """v2948418081/game_05 27000: the bow leaves its place in front for the tear that fell in last; the Void Staff lies where the tear lay."""
    tear, rod = "Tear Of The Goddess", "Needlessly Large Rod"
    assert sorted(game.items["Void Staff"]["recipe"]) == sorted((BOW, tear))
    rows = _rows(([BOW, SWORD, rod], {"Jax": []}, True), ([SWORD, rod, tear], {"Jax": []}, True), ([SWORD, rod], {"Jax": []}, True),
                 *[([SWORD, rod, "Void Staff"], {"Jax": []}, True)] * 8)
    assert _short(equip_actions(rows, game)[0]) == [("combine", "Void Staff", None, None, True)]


def test_a_remover_in_the_hand_takes_nothing_the_column_does_not_show(game):
    """v2948418081/game_05 26276: the remover was for Yuumi; Jinx's icons are covered for a while and come back."""
    rows = _rows((["Item Remover", SWORD], {"Jinx": ["Red Buff"]}, True), (["Item Remover", SWORD], {"Jinx": []}, True), *[(["Item Remover", SWORD], {"Jinx": []}, True)] * 20)
    rows[2].update(bench_items=[SWORD], item_in_hand="Item Remover")
    assert equip_actions(rows, game)[0] == []


@pytest.mark.parametrize("on, parts", [(["Steadfast Heart"], ["Chain Vest", "Sparring Gloves"]), (["Sunfire Cape", "Red Buff"], ["Chain Vest", "Giant's Belt", BOW])])
def test_the_scissors_cut_every_item_into_its_components(game, on, parts):
    """v2951624825/game_00 2848 and 3331: gone from the unit, the components fall into the column (which shows ten things, no more)."""
    cut = "Gwen's Scissors"
    rows = _rows(*[([cut, SWORD], {"Ekko": on}, True)] * 2, ([SWORD], {"Ekko": []}, True), ([cut, SWORD], {"Ekko": []}, True),
                 *[([cut, SWORD, *parts], {"Ekko": []}, True)] * 8)
    rows[2]["item_in_hand"] = cut
    assert sorted((a["kind"], a["item"], a["name"], a["via"]) for a in equip_actions(rows, game)[0]) == sorted(("unequip", x, "Ekko", "reforged") for x in on)


def test_one_component_does_not_show_that_an_item_was_cut(game):
    cut = "Gwen's Scissors"
    rows = _rows(*[([cut, SWORD], {"Ekko": ["Steadfast Heart"]}, True)] * 2, ([SWORD], {"Ekko": []}, True), *[([cut, SWORD, VEST], {"Ekko": []}, True)] * 8)
    rows[2]["item_in_hand"] = cut
    assert equip_actions(rows, game)[0] == []


def test_an_item_off_a_unit_and_on_again_before_the_next_look(game):
    """9UQXNhcp0Xc/game_09 40758: the remover takes three items off Jinx; the first is out of the column again when her icons are seen gone."""
    three = ["Morellonomicon", "Deathblade", "Gambler's Blade"]
    rows = _rows(*[([BOW], {"Jinx": three}, True)] * 3, ([BOW, *three], {"Jinx": three}, True), ([BOW, *three], {"Jinx": three}, True),
                 *[([BOW, *three[:2]], {"Jinx": []}, True)] * 2, *[([BOW, *three[:2]], {"Jinx": three[2:]}, True)] * 8)
    acts, _ = equip_actions(rows, game)
    assert sorted(a["item"] for a in acts if a["kind"] == "unequip") == sorted(three)
    assert _by(acts, "equip") == [("Gambler's Blade", "Jinx")]


def test_a_component_reforged_on_a_unit_that_gets_another_of_the_kind(game):
    """v2948143748/game_12 50291: one cloak after the other goes onto Kayn to be reforged."""
    cloak, tool = "Negatron Cloak", "Reforger"
    rows = _rows(*[([tool, cloak, cloak], {"Kayn": []}, True)] * 6, *[([tool, cloak], {"Kayn": [cloak]}, True)] * 3, ([cloak], {"Kayn": [cloak]}, True),
                 *[([tool, cloak], {"Kayn": []}, True)] * 3, *[([tool, cloak, SWORD], {"Kayn": []}, True)] * 5, *[([tool, SWORD], {"Kayn": [cloak]}, True)] * 8)
    rows[9]["item_in_hand"] = tool
    acts, _ = equip_actions(rows, game)
    assert _by(acts, "equip") == [(cloak, "Kayn")] * 2
    assert [(a["item"], a["name"], a["via"]) for a in acts if a["kind"] == "unequip"] == [(cloak, "Kayn", "reforged")]


def test_the_same_item_off_two_units(game):
    """LTMieHzCBSw/game_04 25127: a Spear of Shojin comes off Ahri, another off Alune with her other items."""
    more, spear, tooth = "Morellonomicon", "Spear of Shojin", "Nashor's Tooth"
    both, half = {"Alune": [spear, tooth, "Jeweled Gauntlet"], "Ahri": [spear, more]}, {"Alune": [spear, tooth, "Jeweled Gauntlet"], "Ahri": []}
    off = {"Alune": [], "Ahri": []}
    rows = _rows(*[([BOW], both, True)] * 3, *[([BOW, more, spear], half, True)] * 3, *[([BOW, more, spear, spear, tooth, "Jeweled Gauntlet"], off, True)] * 8)
    acts, _ = equip_actions(rows, game)
    assert sorted((a["item"], a["name"]) for a in acts) == sorted([(x, "Ahri") for x in (spear, more)] + [(x, "Alune") for x in both["Alune"]])


def test_a_component_like_the_one_built_in_long_ago(game):
    """v2950469140/game_00 2924: Alune's first rod became her Gunblade; the rod she shows now is new, from the monsters' round."""
    rod = "Needlessly Large Rod"
    rows = _rows(*[([], {"Alune": [rod]}, True)] * 3, *[([], {"Alune": ["Hextech Gunblade"]}, True)] * 8, *[([], {"Alune": ["Hextech Gunblade", rod]}, True)] * 8)
    assert (rod, "Alune", False) in [(a["item"], a["name"], a["confirmed"]) for a in equip_actions(rows, game)[0]]


def test_items_the_gloves_made_go_nowhere(game):
    """v2947479150/game_02 9295: the Sparring Gloves beside Swain's Thief's Gloves are not those that left the column."""
    glove, tool = "Sparring Gloves", "Thief's Gloves"
    rows = _rows(*[([], {"Briar": [glove], "Swain": []}, True)] * 3, *[([glove], {}, False)] * 3, *[([], {}, False)] * 3, *[([tool], {}, False)] * 3, *[([], {}, False)] * 22,
                 *[([], {"Briar": [], "Swain": [glove, "Quicksilver", tool]}, True)] * 8)
    assert (glove, "Swain") not in _by(equip_actions(rows, game)[0], "equip") and (tool, "Swain") in _by(equip_actions(rows, game)[0], "equip")


def test_a_unit_drawn_twice_gets_no_items(game):
    """v2947479150/game_02 9414: Elise is carried and stands on two bench places with the same three items for seconds."""
    three = ["Evenshroud", "Protector's Vow", "Gargoyle Stoneplate"]
    rows = _rows(*[([], {"Elise": three}, True)] * 20)
    for r in rows[5:15]:
        r["bench"].append({"name": "Elise", "star": 2, "slot": 5, "items": three})
    assert equip_actions(rows, game)[0] == []


def test_a_component_off_and_on_again_as_part_of_an_item(game):
    """v2948418081/game_13 64756: the gloves come off Kai'Sa in the fight; gloves and vest go onto her as Steadfast Heart."""
    glove = "Sparring Gloves"
    rows = _rows(*[([VEST], {"Kai'Sa": ["Deathblade", glove]}, True)] * 3, *[([VEST, glove], {}, False)] * 3, *[([VEST], {}, False)] * 3, *[([], {}, False)] * 22,
                 *[([], {"Kai'Sa": ["Deathblade", "Steadfast Heart"]}, True)] * 8)
    acts, _ = equip_actions(rows, game)
    assert _by(acts, "unequip") == [(glove, "Kai'Sa")]
    assert sorted((a["item"], a["name"], a["confirmed"]) for a in acts if a["kind"] == "equip") == sorted([(glove, "Kai'Sa", True), (VEST, "Kai'Sa", True)])


def test_icons_that_stay_after_the_items_came_off(game):
    """v2950395716/game_04 24808: the column shows what came off Mel; her icons are read for five seconds more."""
    rows = _rows(*[([], {"Mel": ["Void Staff", "Red Buff"], "Vladimir": []}, True)] * 3, *[(["Void Staff", "Red Buff"], {"Mel": ["Void Staff", "Red Buff"], "Vladimir": []}, True)] * 4,
                 *[(["Red Buff"], {"Mel": [], "Vladimir": ["Void Staff"]}, True)] * 8)
    acts, _ = equip_actions(rows, game)
    assert sorted((a["kind"], a["item"], a["name"], a.get("via")) for a in acts) == [
        ("equip", "Void Staff", "Vladimir", None), ("unequip", "Red Buff", "Mel", None), ("unequip", "Void Staff", "Mel", None)]
    assert all(a["frame"] == 109 for a in acts if a["kind"] == "unequip")


def test_a_component_picked_up_put_back_and_then_built_in(game):
    """v2951534354/game_06 25480: the tear in the hand goes back into the column, then joins the one Ziggs holds."""
    tear = "Tear Of The Goddess"
    assert game.items["Blue Buff"]["recipe"] == [tear] * 2
    rows = _rows(*[([BOW, tear], {"Ziggs": [tear]}, True)] * 2, ([BOW], {"Ziggs": [tear]}, True), ([BOW, tear], {"Ziggs": [tear]}, True), *[([BOW], {"Ziggs": ["Blue Buff"]}, True)] * 8)
    assert _short(equip_actions(rows, game)[0]) == [("equip", tear, "Ziggs", "Blue Buff", True)]


def test_an_item_built_on_one_unit_and_moved_to_another_right_away(game):
    """v2950395716/game_04 23275: rod and cloak become an Ionic Spark on Vladimir, the remover takes it off, after the fight Thresh has it."""
    rod = "Needlessly Large Rod"
    off, on = {"Vladimir": [], "Thresh": ["Crownguard"]}, {"Vladimir": [], "Thresh": ["Crownguard", "Ionic Spark"]}
    rows = _rows(*[([BOW, rod, CLOAK], off, True)] * 3, ([BOW], {**off, "Vladimir": ["Ionic Spark"]}, True), ([BOW], off, True), *[([BOW], {}, False)] * 6,
                 *[([BOW], on, True)] * 4)
    got = [(a["item"], a["name"], a.get("from_unit"), a["confirmed"]) for a in equip_actions(rows, game)[0]]
    assert sorted(got[:2]) == sorted([(rod, "Vladimir", None, True), (CLOAK, "Vladimir", None, True)]) and got[2:] == [("Ionic Spark", "Thresh", "Vladimir", True)]


def test_an_item_moved_to_a_unit_and_back_much_later(game):
    """LTMieHzCBSw/game_04 23952: the Spear of Shojin goes from Lux to Malzahar; a round later she wears it again."""
    spear = "Spear of Shojin"
    lux, malz = {"Lux": [spear], "Malzahar": []}, {"Lux": [], "Malzahar": [spear]}
    rows = _rows(*[([], lux, True)] * 3, *[([], malz, True)] * 5, *[([], {}, False)] * 20, *[([], malz, True)] * 2, *[([], lux, True)] * 6)
    assert [(a["item"], a["name"], a.get("from_unit")) for a in equip_actions(rows, game)[0]] == [(spear, "Malzahar", "Lux"), (spear, "Lux", "Malzahar")]


def test_a_second_component_seen_in_the_column_on_one_row(game):
    """v2949270678/game_13 54100: a second B.F. Sword lies there for one reading and goes onto Mel with the other one."""
    glove, tear = "Sparring Gloves", "Tear Of The Goddess"
    rows = _rows(([SWORD, glove], {"Mel": []}, True), ([SWORD, glove, SWORD], {}, False), ([SWORD, glove, tear], {}, False), ([SWORD, glove], {}, False), ([glove], {}, False),
                 *[([], {}, False)] * 6, *[([], {"Mel": ["Infinity Edge", "Spear of Shojin"]}, True)] * 5)
    del rows[3:5]
    assert sorted((a["item"], a["name"], a["confirmed"]) for a in equip_actions(rows, game)[0]) == sorted((x, "Mel", True) for x in (SWORD, SWORD, glove, tear))


def test_an_item_seen_for_a_second_long_before_it_goes_on(game):
    """11q1c-qgT18/game_00 2254: a Blue Buff is read on Zac for a second; he gets one much later."""
    blue = "Blue Buff"
    rows = _rows(*[([], {"Zac": []}, True)] * 3, ([], {"Zac": [blue]}, True), *[([], {"Zac": []}, True)] * 10, *[([blue], {"Zac": []}, True)] * 3, *[([], {"Zac": [blue]}, True)] * 6)
    assert [(a["item"], a["name"], a["frame"]) for a in equip_actions(rows, game)[0]] == [(blue, "Zac", 151)]


def test_an_item_out_of_sight_on_the_unit_before_it_came_off(game):
    """v2959917226/game_00 2936: Ziggs' third icon is covered at the end of planning; in the fight all three fall into the column."""
    void, more = "Void Staff", "Morellonomicon"
    rows = _rows(*[([BOW], {"Ziggs": [more, void]}, True)] * 3, *[([BOW], {"Ziggs": [more]}, True)] * 2, *[([BOW], {}, False)] * 2, *[([BOW, void, more], {}, False)] * 4,
                 *[([BOW, void, more], {"Ziggs": []}, True)] * 4)
    assert sorted((a["kind"], a["item"], a["name"]) for a in equip_actions(rows, game)[0]) == [("unequip", more, "Ziggs"), ("unequip", void, "Ziggs")]


def test_a_component_did_not_change_into_a_selector(game):
    """v2948418081/game_09 45228: the gloves go onto Alune in the moment a Bias Selector falls in."""
    glove, pick = "Sparring Gloves", "Bias Selector #1"
    rows = _rows(*[([BOW, glove], {"Alune": [VEST]}, True)] * 2, *[([BOW, pick], {}, False)] * 12, ([BOW, pick], {"Alune": [VEST]}, True), *[([BOW, pick], {"Alune": ["Steadfast Heart"]}, True)] * 6)
    assert _short(equip_actions(rows, game)[0]) == [("equip", glove, "Alune", "Steadfast Heart", True)]


def test_a_component_without_a_name_after_everything_came_off(game):
    """v2952394183/game_09 58904: Zoe's items came off; then tear and rod (its slot can't be read) go on: the rod is hers though she had rods before."""
    tear, rod = "Tear Of The Goddess", "Needlessly Large Rod"
    rows = _rows(*[([BOW, tear], {"Zoe": ["Jeweled Gauntlet"]}, True)] * 4, *[([BOW, tear, "Jeweled Gauntlet"], {"Zoe": []}, True)] * 2, *[([BOW, "Jeweled Gauntlet"], {"Zoe": ["Archangel's Staff"]}, True)] * 4)
    assert sorted((a["item"], a["name"], a["confirmed"]) for a in equip_actions(rows, game)[0] if a["kind"] == "equip") == [(rod, "Zoe", False), (tear, "Zoe", True)]


def test_an_item_shown_on_a_unit_and_put_back(game):
    """v2965352748/game_05 25939: Thief's Gloves are held over Kennen, lie in the column again and go onto Lillia."""
    tool = "Thief's Gloves"
    rows = _rows(*[([BOW, tool], {"Kennen": [], "Lillia": []}, True)] * 5, *[([BOW], {"Kennen": [], "Lillia": []}, True)] * 2, *[([BOW, tool], {"Kennen": [], "Lillia": []}, True)] * 3,
                 *[([BOW], {"Kennen": [], "Lillia": [tool]}, True)] * 8)
    rows[17]["board"][0]["items"] = [tool]
    assert _by(equip_actions(rows, game)[0], "equip") == [(tool, "Lillia")]


def test_everything_in_the_column_changes_when_the_round_does(game):
    """v2959917226/game_12 51977: vest and Sunfire Cape are gone for a second as the round ends, then a cloak and an Infinity Edge lie there."""
    rows = _rows(*[([BOW, VEST, "Sunfire Cape"], {"Kennen": [VEST]}, True)] * 5, ([BOW], {}, False), *[([BOW, CLOAK, "Infinity Edge"], {"Kennen": [VEST]}, True)] * 12)
    for r in rows[15:]:
        r["round_num"] = 3
    assert equip_actions(rows, game)[0] == []


def test_an_icon_left_behind_when_two_units_change_places(game):
    """v2948143748/game_12 49905: Alune takes Yunara's hex and shows her tear for a second; then the remover takes the tear off Yunara."""
    tear = "Tear Of The Goddess"
    a, b = {"Yunara": [tear, "Void Staff"], "Alune": []}, {"Yunara": [tear, "Void Staff"], "Alune": [tear]}
    rows = _rows(*[([BOW], a, True)] * 5, ([BOW], b, True), ([BOW], a, True), ([BOW], {**a, "Yunara": []}, True), *[([BOW, tear, "Void Staff"], {**a, "Yunara": []}, True)] * 8)
    assert sorted((a["kind"], a["item"], a["name"]) for a in equip_actions(rows, game)[0]) == [("unequip", tear, "Yunara"), ("unequip", "Void Staff", "Yunara")]


def test_a_component_hidden_before_it_became_part_of_an_item(game):
    """v2949346794/game_05 48709: the bow on Jhin is out of sight when the sword is dropped on it: one bow, not two."""
    rows = _rows(*[([BOW, SWORD, VEST], {"Jhin": []}, True)] * 4, *[([SWORD, VEST], {"Jhin": [BOW]}, True)] * 5, ([SWORD, VEST], {"Jhin": []}, True), ([VEST], {"Jhin": []}, True),
                 *[([VEST], {"Jhin": ["Giant Slayer"]}, True)] * 8)
    assert _by(equip_actions(rows, game)[0], "equip") == [(BOW, "Jhin"), (SWORD, "Jhin")]


def test_an_item_put_on_and_taken_off_with_few_looks_between(game):
    """v2954257630/game_05 21935: a vest goes onto Annie, is seen on three rows over 5 s and comes off with a Remover: it was on her."""
    rows = _rows(*[([BOW, VEST], {"Annie": []}, True)] * 3, ([BOW], {"Annie": [VEST]}, True), ([BOW], {"Annie": []}, True), *[([BOW, VEST], {"Annie": []}, True)] * 6)
    for r in rows[11:]:
        r["frame"] += 9
    assert _by(equip_actions(rows, game)[0], "equip") == [(VEST, "Annie")]
    assert _by(equip_actions(rows, game)[0], "unequip") == [(VEST, "Annie")]


def test_an_icon_left_behind_on_the_unit_that_gets_the_item_next(game):
    """v2953440803/game_06 31262: Zac and Annie change places, her helm shows on him for a second; it comes off her and then goes onto him."""
    helm = "Adaptive Helm"
    a = {"Annie": [helm, "Sunfire Cape"], "Zac": []}
    rows = _rows(*[([BOW], a, True)] * 4, ([BOW], a, True), ([BOW], {"Annie": [], "Zac": []}, True), ([BOW, "Sunfire Cape", helm], {"Annie": [], "Zac": []}, True),
                 *[([BOW, "Sunfire Cape"], {"Annie": [], "Zac": [helm]}, True)] * 6)
    rows[12]["board"][1]["items"] = rows[13]["board"][1]["items"] = [helm]
    assert sorted(_by(equip_actions(rows, game)[0], "unequip")) == [(helm, "Annie"), ("Sunfire Cape", "Annie")]


def test_the_order_of_two_components_dropped_at_once_comes_from_what_they_made(game):
    """v2961688740/game_07 33953: after a sword, tear and rod leave the column on one row; Yasuo shows a Gunblade and a tear: the rod went on first."""
    tear, rod, whisper = "Tear Of The Goddess", "Needlessly Large Rod", "Last Whisper"
    rows = _rows(*[([BOW, tear, rod, SWORD], {"Yasuo": [whisper]}, True)] * 3, *[([BOW, tear, rod], {}, False)] * 3, *[([BOW], {}, False)] * 2,
                 *[([BOW], {"Yasuo": [whisper, "Hextech Gunblade", tear]}, True)] * 6)
    assert [(a["item"], a.get("makes")) for a in equip_actions(rows, game)[0]] == [(SWORD, None), (rod, "Hextech Gunblade"), (tear, None)]


def test_an_item_that_comes_off_while_the_unit_is_out_of_sight(game):
    """v2950395716/game_00 4889: Gnar isn't read for a second while his Red Buff comes off, then he stands there without it."""
    red = "Red Buff"
    rows = _rows(*[([BOW], {"Gnar": [red], "Zac": []}, True)] * 4, ([BOW], {"Zac": []}, True), ([BOW], {"Gnar": [], "Zac": []}, True), *[([BOW, red], {"Gnar": [], "Zac": []}, True)] * 6)
    assert _by(equip_actions(rows, game)[0], "unequip") == [(red, "Gnar")]


def test_a_unit_sold_with_its_item_and_bought_again_later(game):
    """The item of a sold unit comes back with the sale: it didn't come off the copy he buys half a minute later."""
    red = "Red Buff"
    rows = _rows(*[([BOW], {"Gnar": [red], "Zac": []}, True)] * 4, *[([BOW, red], {"Zac": []}, True)] * 20, *[([BOW, red], {"Gnar": [], "Zac": []}, True)] * 6)
    assert _by(equip_actions(rows, game)[0], "unequip") == []


def test_an_icon_that_could_not_be_read_a_moment_before_it_came_off(game):
    """v2950395716/game_08 41922: Annie's vow flickers between read and unread, then everything comes off her: the vow too."""
    vow, belt = "Protector's Vow", "Warmog's Armor"
    rows = _rows(*[([BOW], {"Annie": [None, belt]}, True)] * 5, ([BOW], {"Annie": [vow, belt]}, True), ([BOW], {"Annie": [None, belt]}, True), ([BOW], {"Annie": [vow, belt]}, True), *[([BOW, belt, vow], {"Annie": []}, True)] * 6)
    assert sorted(_by(equip_actions(rows, game)[0], "unequip")) == [(vow, "Annie"), (belt, "Annie")]


def test_an_item_put_on_in_a_fight_and_moved_on_at_once(game):
    """v2949270678/game_13 54168: Mel got a sword and a Shojin in the fight; both come off, the sword is in his hand after one row and goes onto Vladimir."""
    edge, shojin = "Infinity Edge", "Spear of Shojin"
    none, both = {"Mel": [], "Vladimir": []}, {"Mel": [edge, shojin], "Vladimir": []}
    rows = _rows(*[([BOW, shojin, edge], none, True)] * 3, *[([BOW, shojin, edge], {}, False)] * 2, *[([BOW, shojin], {}, False)] * 2, *[([BOW], {}, False)] * 6, ([BOW], both, True),
                 ([BOW, shojin], none, True), *[([BOW, shojin], {"Mel": [], "Vladimir": [edge]}, True)] * 6)
    rows[42]["bench_items"] = [BOW, shojin, edge]
    for r in rows[39:]:
        r["round_num"] = 3
    assert sorted(_by(equip_actions(rows, game)[0], "unequip")) == [(edge, "Mel"), (shojin, "Mel")]


def test_icons_out_of_sight_for_a_moment_just_before_they_come_off(game):
    """v2950469140/game_20 84300: K'Sante's items aren't seen for a second, are there again and then come off: each once."""
    visage = "Spirit Visage"
    rows = _rows(*[([BOW], {"K'Sante": [visage, VEST]}, True)] * 5, ([BOW], {"K'Sante": []}, True), ([BOW], {"K'Sante": [visage, VEST]}, True), ([BOW], {"K'Sante": []}, True),
                 *[([BOW, visage, VEST], {"K'Sante": []}, True)] * 6)
    for k, r in enumerate(rows):
        r["frame"] = 100 + k / 2
    assert sorted(_by(equip_actions(rows, game)[0], "unequip")) == [(VEST, "K'Sante"), (visage, "K'Sante")]


def test_icons_that_flash_up_again_after_they_came_off(game):
    """9UQXNhcp0Xc/game_09 40943: Braum's Gargoyle came off and went onto Shyvana; as the two change places it shows on him again: off once."""
    stone, crown = "Gargoyle Stoneplate", "Crownguard"
    off = {"Braum": [], "Shyvana": []}
    tool, on = "Item Remover", {"Braum": [stone, crown], "Shyvana": []}
    rows = _rows(*[([tool, BOW], on, True)] * 5, ([BOW], on, True), ([tool, BOW], off, True), ([tool, BOW, stone], off, True), ([tool, BOW], {"Braum": [], "Shyvana": [stone]}, True), ([tool, BOW], {**on, "Shyvana": [stone]}, True),
                 *[([tool, BOW], {"Braum": [], "Shyvana": [stone, crown]}, True)] * 6)
    for k, r in enumerate(rows):
        r["frame"] = 100 + k / 2
    assert sorted(_by(equip_actions(rows, game)[0], "unequip")) == [(stone, "Braum")]


def test_a_unit_sold_with_its_items_while_a_smaller_copy_is_bought(game):
    """y9MEXIgsZhw/game_02 12293: the 2-star Malzahar is sold with his items, a 1-star copy stands there a second later: nothing came off that one."""
    red = "Red Buff"
    rows = _rows(*[([BOW], {"Malzahar": [red], "Zac": []}, True)] * 4, ([BOW, red], {"Zac": []}, True), *[([BOW, red], {"Malzahar": [], "Zac": []}, True)] * 6)
    for r in rows[:12]:
        r["board"][0]["star"] = 2
    assert _by(equip_actions(rows, game)[0], "unequip") == []


def test_a_radiant_item_read_as_the_normal_one_for_a_moment(game):
    """nkFgoUAcU-w/game_06 31355: Lillia's Radiant Warmog's is read as Warmog's in between, then it comes off: once."""
    normal, radiant = "Warmog's Armor", "Radiant Warmog's Armor"
    rows = _rows(*[([BOW], {"Lillia": [radiant, VEST]}, True)] * 4, ([BOW], {"Lillia": [normal, VEST]}, True), ([BOW], {"Lillia": []}, True), *[([BOW, radiant, VEST], {"Lillia": []}, True)] * 6)
    assert _by(equip_actions(rows, game)[0], "unequip") == [(radiant, "Lillia"), (VEST, "Lillia")]


def test_items_still_drawn_on_the_unit_when_they_lie_in_the_column(game):
    """v2950395716/game_06 33136: Twisted Fate isn't read for a second, is there with his items while the column shows them too, then without."""
    stone, crown = "Gargoyle Stoneplate", "Crownguard"
    on = {"Braum": [stone, crown], "Zac": []}
    rows = _rows(*[([BOW], on, True)] * 5, ([BOW], {"Zac": []}, True), ([BOW, stone, crown], on, True), *[([BOW, stone, crown], {"Braum": [], "Zac": []}, True)] * 6)
    for k, r in enumerate(rows):
        r["frame"] = 100 + k / 2
    assert sorted(_by(equip_actions(rows, game)[0], "unequip")) == [(crown, "Braum"), (stone, "Braum")]


def test_an_item_seen_on_a_few_rows_after_a_fight_that_comes_off(game):
    """v2951534354/game_00 2809: Kai'Sa's Flickerblades, moved to her in the fight before, are on four rows of the round and come off:
    nobody else shows any and none was in the hand, so they were hers."""
    red = "Red Buff"
    rows = _rows(*[([BOW], {"Kai'Sa": []}, True)] * 4, *[([BOW], {}, False)] * 6, ([BOW], {"Kai'Sa": [red]}, True), *[([BOW, red], {"Kai'Sa": []}, True)] * 6)
    assert _by(equip_actions(rows, game)[0], "unequip") == [(red, "Kai'Sa")]
