"""The item column over time: slots that couldn't be read, and the item in his hand (hand-made rows)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state.game_data import load_game_data  # noqa: E402
from src.state.item_column import fill_column, items_in_hand  # noqa: E402

GAME = load_game_data("TFTSet19")
SWORD, ROD, VEST, BOW = "B.F. Sword", "Needlessly Large Rod", "Chain Vest", "Recurve Bow"


def cols(*columns, step=.5):
    return [{"frame": 100 + k * step, "bench_items": c} for k, c in enumerate(columns)]


def test_a_slot_under_the_cursor_keeps_its_item():
    assert fill_column(cols([SWORD, ROD], [None, ROD], [SWORD, ROD])) == [[SWORD, ROD]] * 3


def test_a_slot_unread_at_first_takes_the_item_read_after():
    assert fill_column(cols([None, ROD], [SWORD, ROD])) == [[SWORD, ROD]] * 2


def test_another_item_missing_as_well_shifts_the_slots():
    """The sword is in his hand, the rod under it lights up (9UQXNhcp0Xc/game_10 45840.5)."""
    assert fill_column(cols([VEST, SWORD, ROD, BOW], [VEST, None, BOW])) == [[VEST, SWORD, ROD, BOW], [VEST, None, BOW]]
    assert fill_column(cols([VEST, SWORD, ROD, BOW], [VEST, ROD, BOW], [VEST, None, BOW]))[2] == [VEST, ROD, BOW]


def test_a_column_that_changed_is_not_filled():
    assert fill_column(cols([SWORD, ROD], [None, VEST]))[1] == [None, VEST]


def test_no_column_and_long_ago_say_nothing():
    rows = cols([SWORD, ROD], None, [None, ROD])
    assert fill_column(rows)[1] is None
    rows[2]["frame"] = 100 + 1000
    assert fill_column(rows)[2] == [None, ROD]


def held(columns, units, game=GAME):
    rows = cols(*columns)
    return items_in_hand([r["frame"] for r in rows], columns, [None if u is None else Counter_(u) for u in units], game)


def Counter_(items):
    from collections import Counter
    return Counter(items)


def test_held_until_it_lies_on_a_unit():
    got = held([[VEST, SWORD], [VEST], [VEST], [VEST]], [[], [], [], [SWORD]])
    assert got == {1: SWORD, 2: SWORD}


def test_held_until_it_is_put_back():
    assert held([[VEST, SWORD], [VEST], [VEST, SWORD]], [[]] * 3) == {1: SWORD}


def test_held_until_it_became_part_of_an_item():
    gunblade_like = next(n for n, d in GAME.items.items() if sorted(d["recipe"]) == sorted([SWORD, ROD]))
    assert held([[VEST, SWORD], [VEST], [VEST]], [[ROD], [ROD], [gunblade_like]]) == {1: SWORD}


def test_an_item_never_seen_again_was_not_held():
    """Used up (a remover, a chest), or on a unit nobody saw: no guess."""
    assert held([[VEST, SWORD], [VEST], [VEST]], [[]] * 3) == {}


def test_not_held_for_minutes():
    columns = [[VEST, SWORD]] + [[VEST]] * 100
    assert held(columns, [[]] * 100 + [[SWORD]]) == {}


def gunblade():
    return next(n for n, d in GAME.items.items() if sorted(d["recipe"]) == sorted([SWORD, ROD]))


def test_held_until_it_is_dropped_on_its_other_half_in_the_column():
    """9UQXNhcp0Xc/game_10 45839-45848: the sword laid on the rod mid-fight, the Gunblade seen on Bard 19 s later."""
    columns = [[SWORD, ROD, VEST]] + [[ROD, VEST]] * 3 + [[VEST]] * 38
    units = [[]] + [None] * 40 + [[gunblade()]]
    assert held(columns, units) == {1: SWORD, 2: SWORD, 3: SWORD}


def test_not_in_hand_for_the_rest_of_a_fight():
    """The board isn't read in a fight: when he put it on the unit can't be told."""
    assert held([[VEST, SWORD]] + [[VEST]] * 21, [[]] + [None] * 20 + [[SWORD]]) == {}


def test_held_while_the_units_were_seen_without_it():
    assert held([[VEST, SWORD]] + [[VEST]] * 21, [[]] * 3 + [None] * 18 + [[SWORD]]) == {1: SWORD, 2: SWORD}


def test_a_moment_without_a_unit_reading_does_not_matter():
    assert held([[VEST, SWORD], [VEST], [VEST], [VEST]], [[], None, None, [SWORD]]) == {1: SWORD, 2: SWORD}


def test_a_second_item_leaving_ends_the_first():
    """One hand: when the vest goes too (and the two make nothing seen later), the sword has been put down."""
    columns = [[ROD, VEST, SWORD], [ROD, VEST], [ROD, VEST], [ROD], [ROD], [ROD]]
    assert held(columns, [[]] * 5 + [[SWORD]]) == {1: SWORD, 2: SWORD}


def test_a_column_gone_dark_is_no_item_in_the_hand():
    """9UQXNhcp0Xc/game_09 41591.5: the Team Planner darkens the column, its only item seems gone until it closes."""
    assert held([[SWORD], [], [], [SWORD]], [[]] * 4) == {}
    assert held([[SWORD], [], [], []], [[], [], [], [SWORD]]) == {1: SWORD, 2: SWORD}
