"""The sell panel's "Sell for Ng" (src/vision/sell_price.py)."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.vision.sell_price import REGION, sell_price  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "sell_price"


def _frame(name: str, dx: int = 0) -> np.ndarray:
    crop = cv2.imread(str(FIXTURES / f"{name}.png"))
    x, y, w, h = REGION
    assert crop.shape[:2] == (h, w)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[y:y + h, x + dx:x + dx + w] = crop
    return frame


@pytest.mark.parametrize("price", [1, 2, 3, 4, 5, 8, 9, 10, 11, 14, 16, 17, 22, 26])
def test_price_is_read(price):
    assert sell_price(_frame(str(price))) == price


@pytest.mark.parametrize("name", ["covered_a", "covered_b"])
def test_price_under_the_cursor_is_not_guessed(name):
    assert sell_price(_frame(name)) is None


def test_no_panel_no_price():
    assert sell_price(np.zeros((1080, 1920, 3), np.uint8)) is None
    frame = cv2.imread(str(sorted((FIXTURES.parent).glob("*.jpg"))[0]))
    assert sell_price(frame) is None
