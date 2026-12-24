"""The slot under the unit he picked up: the white frame on real sell-panel frames (the file name ends in the slot)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.vision.grab import grab_slot  # noqa: E402

FOLDER = Path(__file__).resolve().parents[1] / "fixtures" / "grab"


def frame(name, dx=0):
    out = np.zeros((1080, 1920, 3), np.uint8)
    out[690:850, 330 + dx:1530 + dx] = cv2.imread(str(FOLDER / f"{name}.png"))
    return out


@pytest.mark.parametrize("name", [p.stem for p in sorted(FOLDER.glob("*.png"))])
def test_the_framed_slot(name):
    assert grab_slot(frame(name)) == (None if name.startswith("none") else int(name[-1]))


def test_an_arena_whose_bench_sits_elsewhere():
    assert grab_slot(frame("stage_4", dx=30), dx=30) == 4


def test_nothing_on_a_white_or_black_picture():
    assert grab_slot(np.zeros((1080, 1920, 3), np.uint8)) is None
    assert grab_slot(np.full((1080, 1920, 3), 255, np.uint8)) is None
