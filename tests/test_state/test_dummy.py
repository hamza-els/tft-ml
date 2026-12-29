"""The straw dummy of some augments (src/state/units.py, name_dummies): the unit model never saw one."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state.game_data import load_game_data  # noqa: E402
from src.state.units import clean_units  # noqa: E402

G = load_game_data("TFTSet19")


def _names(units, augment="Armor Stand", rows=8, level=2):
    raw = [{"frame": 2 * k, "units_raw": [{"at": at, "name": n[k % len(n)], "p": p, "star": 2, "items": []} for at, n, p in units]}
           for k in range(rows)]
    out, _ = clean_units(raw, [level] * rows, G, [(3, 2)] * rows, [10] * rows, [[augment]] * rows)
    return [sorted(u["name"] for u in o["board"]) for o in out]


MINE = [("h31", ["Nasus"], 0.98), ("h32", ["Mel"], 0.9)]


def test_a_spot_read_as_an_unsure_kennen_is_the_dummy_and_takes_no_place():
    assert _names([*MINE, ("h04", ["Kennen", "Kennen", "Akali", "Vi"], 0.25)]) == [["Mel", "Nasus", "Training Dummy"]] * 8


def test_a_kennen_read_surely_is_one():
    assert _names([MINE[0], ("h04", ["Kennen"], 0.97)]) == [["Kennen", "Nasus"]] * 8


def test_without_such_an_augment_nothing_changes():
    assert "Training Dummy" not in sum(_names([MINE[0], ("h04", ["Kennen"], 0.25)], "Epoch"), [])


def test_another_unsure_unit_is_not_the_dummy():
    assert _names([MINE[0], ("h04", ["Evelynn"], 0.55)]) == [["Evelynn", "Nasus"]] * 8
