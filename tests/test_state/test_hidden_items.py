"""
Items whose icons weren't seen for a while (src/state/items.py, bring_back): a unit's items can only go into the column
or onto another unit; an item nothing else gained in between and that is on the unit again later was there all along.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state.game_data import load_game_data  # noqa: E402
from src.state.units import clean_units  # noqa: E402

G = load_game_data("TFTSet18")
VOW, SPIRIT, SWORD, BOW = "Protector's Vow", "Spirit Visage", "B.F. Sword", "Recurve Bow"


def _rows(held, column=(), at="h03"):
    """One planning row a second; held: the items read on the unit, column: the column of all rows, or one per row."""
    per = list(column) if column and isinstance(column[0], (list, tuple)) else [column] * len(held)
    return [{"frame": k * 2, "bench_items": list(c), "units_raw": [
        {"at": at if isinstance(at, str) else at[k], "name": "Vi", "p": 0.95, "star": 1, "items": list(h)}]} for k, (h, c) in enumerate(zip(held, per))]


def _items(rows):
    out, _ = clean_units(rows, [None] * len(rows), G)
    return [sorted(x for x in o["board"][0]["items"] if x) for o in out]


def test_items_not_seen_for_long_were_there_when_nothing_else_got_them():
    held = [[VOW, SPIRIT]] * 6 + [[]] * 20 + [[VOW, SPIRIT]] * 6
    assert _items(_rows(held, [SWORD])) == [sorted([VOW, SPIRIT])] * 32


def test_one_item_of_two_missing_or_unread_is_there_too():
    held = [[VOW, SPIRIT]] * 6 + [[VOW]] * 8 + [[None, SPIRIT]] * 8 + [[VOW, SPIRIT]] * 6
    assert _items(_rows(held, [SWORD])) == [sorted([VOW, SPIRIT])] * 28


def test_the_unit_may_move_meanwhile():
    held = [[VOW]] * 6 + [[]] * 12 + [[VOW]] * 6
    at = ["h03"] * 10 + ["h14"] * 14
    assert _items(_rows(held, [SWORD], at)) == [[VOW]] * 24


def test_items_that_lay_in_the_column_meanwhile_were_off():
    held = [[VOW]] * 6 + [[]] * 12 + [[VOW]] * 6
    column = [[SWORD]] * 6 + [[SWORD, VOW]] * 12 + [[SWORD]] * 6
    assert _items(_rows(held, column)) == [[VOW]] * 6 + [[]] * 12 + [[VOW]] * 6


def test_a_full_column_shows_nothing_of_what_came_off():
    held = [[VOW]] * 6 + [[]] * 12 + [[VOW]] * 6
    assert _items(_rows(held, [SWORD] * 10))[6 + 4:18] == [[]] * 8


def test_a_component_made_into_an_item_was_not_hidden():
    held = [[BOW]] * 6 + [["Last Whisper"]] * 12 + [["Last Whisper", BOW]] * 6
    column = [["Sparring Gloves"]] * 6 + [[]] * 18
    assert _items(_rows(held, column))[6:18] == [["Last Whisper"]] * 12


def test_an_icon_seen_for_a_moment_twice_is_not_on_the_unit_in_between():
    held = [[]] * 6 + [[VOW]] + [[]] * 20 + [[VOW]] + [[]] * 6
    assert _items(_rows(held, [SWORD]))[8:26] == [[]] * 18


def test_other_items_clearly_read_in_between_are_no_hidden_icons():
    held = [[VOW]] * 6 + [[SPIRIT]] * 12 + [[VOW]] * 6
    assert _items(_rows(held, [SWORD]))[9:18] == [[SPIRIT]] * 9


def test_an_emblem_back_on_its_unit_is_not_counted_a_second_time():
    # the panel showed the trait while the icon was hidden: the row holds it as an emblem not read (trait_fit)
    emblem = next(iter(G.emblems))
    held = [[emblem]] * 6 + [[]] * 12 + [[emblem]] * 6
    rows = _rows(held, [SWORD])
    for r in rows[6:18]:
        r["traits_extra"] = [G.emblems[emblem], "Another"]
    out, _ = clean_units(rows, [None] * len(rows), G)
    assert all(o["board"][0]["items"] == [emblem] for o in out)
    assert [o.get("traits_extra") for o in out] == [None] * 6 + [["Another"]] * 12 + [None] * 6


def test_an_item_seen_in_the_column_for_one_look_was_off():
    # taken off with the remover, picked up again at once, put back on him (nkFgoUAcU-w/game_00 3987, Illaoi's emblem)
    held = [[VOW, SPIRIT]] * 6 + [[]] * 8 + [[VOW]] * 6
    column = [[SWORD]] * 7 + [[SWORD, VOW, SPIRIT]] + [[SWORD, SPIRIT]] * 12
    assert _items(_rows(held, column))[9:14] == [[]] * 5            # track_items keeps what vanished for two rows more


def test_items_of_one_unit_come_off_together():
    # the other one lies in the column: this one was in his hand all the time
    held = [[VOW, SPIRIT]] * 6 + [[]] * 8 + [[VOW]] * 6
    column = [[SWORD]] * 7 + [[SWORD, SPIRIT]] * 13
    assert _items(_rows(held, column))[9:14] == [[]] * 5
