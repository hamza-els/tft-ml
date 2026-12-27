"""The player list's HP read digit by digit (src/vision/hp_digits.py)."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.vision import hp_digits

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.mark.parametrize("name, own, others", [
    ("frame_030059.jpg", 51, [23, 18, 1, 0, 0, 0, 0]),               # the cursor beside the 23, Set 18
    ("frame_010313.jpg", 100, [100] * 7),
])
def test_a_whole_list(name, own, others):
    got = hp_digits.read(cv2.imread(str(FIXTURES / name)))
    assert got[0] == own
    assert [v for v in got[1] if v is not None] == [o for v, o in zip(got[1], others) if v is not None]
    assert sum(v is not None for v in got[1]) >= 5


def test_a_covered_list_reads_as_nothing():
    frame = cv2.imread(str(FIXTURES / "frame_030059.jpg"))
    frame[150:900, 1700:] = 20
    assert hp_digits.read(frame) == (None, [])


def test_a_number_with_its_first_digit_hidden_is_not_a_smaller_number():
    frame = cv2.imread(str(FIXTURES / "frame_030059.jpg"))
    own_row = hp_digits.own_row(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    assert own_row == (0, 51)
    x, dy, w, h = hp_digits.OWN_BOX
    frame[hp_digits.ROW0 + dy:hp_digits.ROW0 + dy + h, x + 14:x + 21] = 90       # a grey blur over half the 5
    assert hp_digits.own_row(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)) in (None, (0, 51))


def _drawn(digits, y=3, row=0):
    """Grey frame whose row holds these digits (their pictures) as (digit, x of the middle)."""
    import numpy as np
    gray = np.full((1080, 1920), 20, np.uint8)
    x0, dy, _, _ = hp_digits.OWN_BOX
    source = cv2.cvtColor(cv2.imread(str(FIXTURES / "frame_010313.jpg")), cv2.COLOR_BGR2GRAY)
    i, value = hp_digits.own_row(source)
    top = hp_digits.ROW0 + hp_digits.ROW_PITCH * i + dy
    parts = [p for p in hp_digits._parts(source[top:top + 24, x0:x0 + 44] > hp_digits.BRIGHT) if p[4] >= 8]
    one, zero = parts[0], parts[1]
    for digit, x in digits:
        px, py, w, h, _ = one if digit == 1 else zero
        at = hp_digits.ROW0 + hp_digits.ROW_PITCH * row + dy + y
        gray[at:at + h, x0 + x:x0 + x + w] = source[top + py:top + py + h, x0 + px:x0 + px + w]
    return gray


def test_a_thin_one_leaves_a_wider_gap():
    """9UQXNhcp0Xc/game_13 frame 57822: 100 under the damage recap, 6 px between the 1 and the first 0."""
    gray = _drawn([(1, 12), (0, 24), (0, 36)])
    assert hp_digits.own_row(gray) == (0, 100)


@pytest.mark.parametrize("x, y", [(0, 0), (0, 3), (25, 7), (25, 0)])
def test_a_digit_that_is_not_where_his_number_sits_is_none(x, y):
    """Same game: a 1 at the box's edge (57822) and a 7 four pixels low on a unit's panel (60148) were his HP."""
    assert hp_digits.own_row(_drawn([(1, 25)])) == (0, 1)
    assert hp_digits.own_row(_drawn([(1, x)], y=y)) is None


def test_a_last_digit_cut_by_the_boxs_edge_is_compared_whole():
    """shoma, 2026-12-27: the last 0 of "100" ends 3 px past the box, matched at 0.28 and left HP empty through stage 1."""
    strip = cv2.imread(str(Path(__file__).parents[1] / "fixtures" / "hp_own_100.png"), 0)
    gray = np.zeros((1080, 1920), np.uint8)
    y = hp_digits.ROW0 + 2 * hp_digits.ROW_PITCH
    gray[y:y + strip.shape[0], hp_digits.OWN_BOX[0]:hp_digits.OWN_BOX[0] + strip.shape[1]] = strip
    assert hp_digits.own_row(gray) == (2, 100)
    x, _, w, h = hp_digits.OWN_BOX
    patches = hp_digits.own_patches(gray[y:y + h, x:x + w + hp_digits.OWN_PAST])
    assert (np.stack(patches) @ hp_digits._pictures()[0].T).max(axis=1).min() > .8


def test_a_bright_ring_just_past_the_number_doesnt_join_it():
    """The glowing portrait ring starts 4 px past the box (12 more of shoma's and k3soju's "100"s)."""
    strip = cv2.imread(str(Path(__file__).parents[1] / "fixtures" / "hp_own_100.png"), 0)
    x, _, w, h = hp_digits.OWN_BOX
    strip[:, w + 3:] = 230
    gray = np.zeros((1080, 1920), np.uint8)
    gray[hp_digits.ROW0:hp_digits.ROW0 + h, x:x + strip.shape[1]] = strip
    assert hp_digits.own_row(gray) == (0, 100)
