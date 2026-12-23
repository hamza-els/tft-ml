"""The reroll button: paid, free with its count, or not readable (src/vision/reroll_button.py)."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.vision.reroll_button import BUTTON, free_rerolls  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "reroll"


def _frame(name: str, dx: int = 0) -> np.ndarray:
    """A black frame with a real button crop at its place (the bottom bar shifted by dx)."""
    crop = cv2.imread(str(FIXTURES / f"{name}.png"))
    assert crop is not None
    frame = np.zeros((1080, 1920, 3), np.uint8)
    x, y, w, h = BUTTON
    assert crop.shape[:2] == (h, w)
    frame[y:y + h, x + dx:x + dx + w] = crop
    return frame


@pytest.mark.parametrize("count", [1, 5, 10, 13])
def test_free_count_is_read(count):
    assert free_rerolls(_frame(f"free_{count}")) == count


@pytest.mark.parametrize("name", ["paid_gold", "paid_grey"])        # grey: not enough gold
def test_paid_button_reads_zero(name):
    assert free_rerolls(_frame(name)) == 0


@pytest.mark.parametrize("name", ["covered", "dark"])
def test_button_not_visible_is_unread(name):
    assert free_rerolls(_frame(name)) is None


def test_button_moves_with_the_bottom_bar():
    assert free_rerolls(_frame("free_5", dx=-105), dx=-105) == 5
    assert free_rerolls(_frame("free_5", dx=-105)) is None


def test_covered_number_is_unread_not_zero():
    # the arrow says free, a pop-up hides the number
    frame = _frame("free_5")
    x, y, _, _ = BUTTON
    frame[y:y + 70, x:x + 140] = 20
    assert free_rerolls(frame) is None


def test_half_covered_two_digit_number_is_unread():
    # only the 3 of 13 shows: must not read as 3
    frame = _frame("free_13")
    x, y, _, _ = BUTTON
    frame[y:y + 70, x:x + 131] = 20
    assert free_rerolls(frame) is None
