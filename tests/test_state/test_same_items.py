"""Accomplice's Gloves are Thief's Gloves under a second name: same picture, same behaviour (Hamza's item check, 2026-12-27)."""

from src.state.game_data import load_game_data
from src.state.item_column import fill_column

SET19 = load_game_data("TFTSet19")
NAME, SAME = "Accomplice's Gloves", "Thief's Gloves"


def test_the_second_name_is_folded():
    assert SET19.canonical_item(NAME) == SAME and SET19.canonical_item(SAME) == SAME


def test_item_numbers_stay_as_they_are():
    # trained models hold these numbers: the unused name keeps its place
    assert NAME in SET19.item_vocab()


def test_stored_columns_get_the_one_name():
    rows = [{"frame": 1, "bench_items": ["Reforger", NAME]}, {"frame": 2, "bench_items": None}, {"frame": 3}]
    assert fill_column(rows, SET19) == [["Reforger", SAME], None, None]


def test_the_column_reader_never_says_the_second_name():
    from src.vision.items import ItemColumnReader
    reader = ItemColumnReader(game=SET19)
    assert NAME not in reader.official.names and NAME not in reader.seen.names
