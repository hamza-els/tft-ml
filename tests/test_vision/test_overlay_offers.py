"""The overlay step's offer reading: which frames of a game are looked at (scripts/read_augment_overlay.py)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from read_augment_overlay import choice_rows, hidden_bar_rows  # noqa: E402


def _r(frame, stage, rnd, gold=None):
    return {"frame": frame, "stage": stage, "round_num": rnd, "gold": gold}


def test_the_choice_hides_the_stage():
    """The cards cover the stage number, so the frame belongs to the last round read before it."""
    rows = [_r(1, 1, 4, 5), _r(2, 1, 4), _r(3, None, None), _r(4, 2, 1), _r(5, None, None), _r(6, 2, 1, 8), _r(7, 2, 5),
            _r(8, None, None), _r(9, 3, 1, 20), _r(10, None, None)]
    assert choice_rows(rows) == [((1, 4), 2), ((1, 4), 3), ((2, 1), 4), ((2, 1), 5), ((3, 1), 10)]


def test_an_item_choice_can_come_in_any_round():
    rows = [dict(_r(1, None, None), in_game=True), dict(_r(2, 5, 1, 30), in_game=True), dict(_r(3, 5, 1), in_game=True),
            dict(_r(4, None, None), in_game=True), dict(_r(5, 5, 2), in_game=False)]
    assert hidden_bar_rows(rows) == [((5, 1), 3), ((5, 1), 4)]
