"""The units / team size counter on Set 19's arenas, where its edges stand out less than on Set 18's."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.vision.board_counter import CFG, BoardCounter  # noqa: E402

FOLDER = Path(__file__).resolve().parents[1] / "fixtures" / "board_counter_set19"


@pytest.mark.parametrize("stem", sorted(p.stem for p in FOLDER.glob("*.png")))
def test_counter_is_read(stem):
    x, y, w, h = CFG["strip"]
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[y:y + h, x:x + w] = cv2.imread(str(FOLDER / f"{stem}.png"))
    assert BoardCounter().read(frame) == tuple(int(n) for n in stem.split("_"))
