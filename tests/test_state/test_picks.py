"""Picks as actions: which of the offered items or augments he took (hand-made rows)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state.game_data import load_game_data  # noqa: E402
from src.state.picks import pick_actions  # noqa: E402

GAME = load_game_data("TFTSet19")


def row(frame, items=(), board=(), augments=(), home=True, rnd=(5, 1)):
    return {"frame": frame, "bench_items": list(items) if items is not None else None, "home_board": home, "planning": True, "stage": rnd[0],
            "round_num": rnd[1], "board": [{"name": n, "star": 1, "hex": [0, 0], "items": list(i)} for n, i in board], "bench": [],
            "augments": list(augments)}


OFFER = {"round": "5-1", "first": 102, "last": 110, "cards": ["Chain Vest", "B.F. Sword", "Giant's Belt", "Recurve Bow"]}


def test_the_item_that_came_into_the_column_is_the_one_he_took():
    rows = [row(100, ["Giant's Belt"]), row(102, None), row(110, None), row(113, ["Giant's Belt", "Giant's Belt"]), row(115, ["Giant's Belt", "Giant's Belt"])]
    (a,), stats = pick_actions(rows, {"item_offers": [OFFER]}, GAME)
    assert a == {"kind": "pick_item", "name": "Giant's Belt", "options": OFFER["cards"], "state_frame": 100, "frame": 113, "confirmed": True, "check": "linked"}


def test_an_item_that_was_there_all_along_is_no_pick():
    """Nothing offered came in: the pick is kept, its item unknown."""
    rows = [row(100, ["Chain Vest"]), row(113, ["Chain Vest", "Tear Of The Goddess"]), row(115, ["Chain Vest", "Tear Of The Goddess"])]
    (a,), _ = pick_actions(rows, {"item_offers": [OFFER]}, GAME)
    assert a["name"] is None and not a["confirmed"] and a["frame"] == 113


def test_dropped_straight_onto_a_unit():
    """Also as the completed item it made there: a Bow on a unit with a Rod shows Guinsoo's Rageblade."""
    rows = [row(100, [], [("Yunara", ["Needlessly Large Rod"])]), row(113, [], [("Yunara", ["Guinsoo's Rageblade"])]), row(115, [], [("Yunara", ["Guinsoo's Rageblade"])])]
    (a,), _ = pick_actions(rows, {"item_offers": [OFFER]}, GAME)
    assert a["name"] == "Recurve Bow" and a["confirmed"]


def test_two_spellings_of_one_item_are_the_same_item():
    """The set data and the icon templates write "Talisman Of Ascension" and "Talisman of Ascension"."""
    offer = dict(OFFER, cards=["Talisman of Ascension", "Hullcrusher"])
    rows = [row(100, []), row(113, ["Talisman Of Ascension"]), row(115, ["Talisman Of Ascension"])]
    (a,), _ = pick_actions(rows, {"item_offers": [offer]}, GAME)
    assert a["name"] == "Talisman of Ascension" and a["confirmed"]


def test_two_offered_items_came_in_at_once_cannot_be_told_apart():
    rows = [row(100, []), row(113, ["Chain Vest", "Recurve Bow"]), row(115, ["Chain Vest", "Recurve Bow"])]
    (a,), _ = pick_actions(rows, {"item_offers": [OFFER]}, GAME)
    assert a["name"] is None and not a["confirmed"]


def test_another_board_after_the_choice_does_not_count():
    rows = [row(100, []), row(111, ["B.F. Sword"], home=False), row(113, ["Chain Vest"]), row(115, ["Chain Vest"])]
    (a,), _ = pick_actions(rows, {"item_offers": [OFFER]}, GAME)
    assert a["name"] == "Chain Vest" and a["frame"] == 113


def test_the_augment_he_took_with_what_was_offered():
    """The last names of each card were on offer when he chose; earlier ones he rerolled."""
    offers = [{"round": "2-1", "cards": [["Big Grab Bag", "Flexible"], ["Solo Plate"], ["Staffsmith"]]},
              {"round": "3-2", "cards": [["Max Build"], ["Aim High"], ["Mad Science"]]}]
    rows = [row(10, rnd=(1, 4)), row(20, augments=["Flexible"], rnd=(2, 1)), row(30, augments=["Flexible"], rnd=(3, 1)),
            row(40, augments=["Flexible", "Aim High"], rnd=(3, 2))]
    a, b = pick_actions(rows, {"offers": offers}, GAME)[0]
    assert a == {"kind": "pick_augment", "name": "Flexible", "options": ["Flexible", "Solo Plate", "Staffsmith"], "rerolled": ["Big Grab Bag"],
                 "state_frame": 10, "frame": 20, "confirmed": True, "check": "linked"}
    assert (b["name"], b["frame"], b["state_frame"], b["rerolled"]) == ("Aim High", 40, 30, [])


def test_a_granted_augment_showing_first_does_not_hide_the_pick():
    # 9UQXNhcp0Xc/game_05: at 4-2 the bar grew twice, by the Lucky Gloves a Blind Box gave, then by the pick
    offers = [{"round": "2-1", "cards": [["Flexible"], ["Solo Plate"], ["Staffsmith"]]},
              {"round": "3-2", "cards": [["Max Build"], ["Aim High"], ["Mad Science"]]}]
    rows = [row(10, rnd=(1, 4)), row(20, augments=["Big Grab Bag"], rnd=(2, 1)), row(24, augments=["Big Grab Bag", "Flexible"], rnd=(2, 1)),
            row(40, augments=["Big Grab Bag", "Flexible", "Aim High"], rnd=(3, 2))]
    a, b = pick_actions(rows, {"offers": offers}, GAME)[0]
    assert (a["name"], a["state_frame"], a["frame"], a["confirmed"]) == ("Flexible", 20, 24, True)
    assert (b["name"], b["frame"]) == ("Aim High", 40)
    # but not one that comes with the next round's choice
    rows[2]["augments"], offers[0]["cards"][1] = ["Big Grab Bag"], ["Aim High"]
    a, b = pick_actions(rows, {"offers": offers}, GAME)[0]
    assert (a["name"], a["frame"]) == (None, 20) and b["name"] == "Aim High"


def test_an_augment_not_among_the_offered_leaves_the_pick_open():
    offers = [{"round": "2-1", "cards": [["Flexible"], ["Solo Plate"], ["Staffsmith"]]}]
    rows = [row(10, rnd=(1, 4)), row(20, augments=["Mad Science"], rnd=(2, 1))]
    (a,), _ = pick_actions(rows, {"offers": offers}, GAME)
    assert a["name"] is None and not a["confirmed"] and a["frame"] == 20


def test_the_action_reader_lists_the_picks_among_the_other_actions():
    from src.state.actions import derive_actions
    rows = [dict(row(f, i), gold=10, level=5, xp_current=0, xp_needed=20, shop_slots=[None] * 5, in_game=True)
            for f, i in ((100, []), (113, ["Chain Vest"]), (115, ["Chain Vest"]), (117, ["Chain Vest"]))]
    actions, stats = derive_actions(rows, GAME, seen={"item_offers": [OFFER]})
    assert [(a["kind"], a["name"], a["stretch"]) for a in actions if a["kind"] == "pick_item"] == [("pick_item", "Chain Vest", None)]
    assert stats["pick_item"] == stats["pick_item_confirmed"] == 1
    assert not [a for a in derive_actions(rows, GAME)[0] if a["kind"] == "pick_item"]
