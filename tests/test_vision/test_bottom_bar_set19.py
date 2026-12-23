"""Set 19 moved the bottom bar 72 px left of its calibrated place (the crop is from y9MEXIgsZhw)."""
from pathlib import Path

import cv2
import numpy as np

from src.vision.hud import HudDetector
from src.vision.shop_cards import read_cards

BAR = cv2.imread(str(Path(__file__).resolve().parents[1] / "fixtures" / "bottom_bar_set19.png"))


def test_bar_of_set_19_is_found_and_its_cards_read():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[870:1080, 240:1510] = BAR
    hud = HudDetector().detect(frame)
    assert hud.shop_visible and hud.bottom_dx == -72
    kinds, prices = read_cards(frame, hud.bottom_dx)
    assert prices == [1, 3, None, 1, 2]
    assert kinds == ["champion", "champion", "empty", "champion", "champion"]
