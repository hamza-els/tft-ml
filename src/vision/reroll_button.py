"""
Free rerolls left, from the reroll button (2026-12-22, Hamza: tells a free reroll from a paid one).

The button's round arrow is gold when a reroll costs 2 gold (grey when he can't afford it) and cyan
when it is free; then a badge left of the arrow counts the free rerolls left. The arrow's shape is the
same in all three, so shape says whether the button is in view and colour which kind it is. On 7,329
buttons of 6 games the shape scores were below 0.5 (a sponsor pop-up over it) or above 0.8, 25 in
between (half covered). The number is read digit by digit (always 13 px tall, on one line), so counts
not seen in the calibration footage read too; it must stand centred in its badge, else part of it is hidden.
"""

from pathlib import Path

import cv2
import numpy as np

_DIR = Path(__file__).resolve().parents[2] / "assets" / "templates" / "reroll_button"

BUTTON = (340, 1000, 205, 70)       # x, y, w, h for bottom_dx 0
_ARROW = (145, 20, 36, 36)          # inside the button; the template has 4 px more on each side
_PAD = 4
_NUMBER = (115, 12, 31, 25)         # the badge, left of the arrow
SHAPE_MIN = 0.80
BRIGHT_MIN = 60                     # a faded-out bar keeps the arrow's shape at brightness ~23; a dimmed button has 100+
FREE_MIN, PAID_MAX = 7, 4           # blue minus red over the arrow: free ~+27, grey ~0, gold ~-60
TEXT_SHARE = 0.65                   # text pixels: cream (bright in all three channels; the swirl round the arrow is
TEXT_MIN = 80                       # cyan), above this share of the badge's brightest, at least this (dimmed button)
DIGIT_H = (12, 14)
DIGIT_MAX_DIFF = 20                 # pixels that differ from the digit (33 in a 1, 47-64 in the others)
DIGIT_MARGIN = 4                    # ... and every other digit differs by this many more
CENTRE, CENTRE_TOL = 20.0, 2.5      # middle of the number in _NUMBER


def _load():
    arrow = cv2.imread(str(_DIR / "arrow.png"), cv2.IMREAD_GRAYSCALE)
    if arrow is None:
        raise FileNotFoundError(f"no reroll button templates in {_DIR}")
    digits = {d: cv2.imread(str(_DIR / f"digit_{d}.png"), cv2.IMREAD_GRAYSCALE) > 127 for d in range(10)}
    return arrow.astype(np.float32), digits


_ARROW_IMG, _DIGITS = _load()
_ZERO_MEAN = _ARROW_IMG - _ARROW_IMG.mean()
_NORM = float(np.sqrt((_ZERO_MEAN ** 2).sum()))
_PIXELS = _ARROW_IMG > _ARROW_IMG.min() + 0.6 * (_ARROW_IMG.max() - _ARROW_IMG.min())


def _digit(mask: np.ndarray) -> int | None:
    """The digit a mask shows, sliding up to 1 px, or None."""
    diff = {}
    for d, t in _DIGITS.items():
        h, w = max(mask.shape[0], t.shape[0]) + 2, max(mask.shape[1], t.shape[1]) + 2
        a = np.zeros((h, w), bool)
        a[1:1 + t.shape[0], 1:1 + t.shape[1]] = t
        for y in range(h - mask.shape[0] + 1):
            for x in range(w - mask.shape[1] + 1):
                b = np.zeros((h, w), bool)
                b[y:y + mask.shape[0], x:x + mask.shape[1]] = mask
                diff[d] = min(diff.get(d, mask.size), int((a != b).sum()))
    first, second = sorted(diff, key=diff.get)[:2]
    return first if diff[first] <= min(DIGIT_MAX_DIFF, diff[second] - DIGIT_MARGIN) else None


def _number(badge: np.ndarray) -> int | None:
    text = badge.min(axis=2)
    top = float(text[5:18, 12:24].max())                # the middle only: the swirl glares at the right edge
    if top < TEXT_MIN:
        return None
    mask = (text > max(TEXT_SHARE * top, TEXT_MIN)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    parts = sorted((int(x), int(y), int(w), int(h), k) for k, (x, y, w, h, _) in enumerate(stats)
                   if k and DIGIT_H[0] <= h <= DIGIT_H[1])
    if not 1 <= len(parts) <= 2:
        return None
    if abs((parts[0][0] + parts[-1][0] + parts[-1][2]) / 2 - CENTRE) > CENTRE_TOL:
        return None                                       # off centre: a digit is hidden
    out = 0
    for x, y, w, h, k in parts:
        d = _digit(labels[y:y + h, x:x + w] == k)
        if d is None:
            return None
        out = out * 10 + d
    return out or None


def free_rerolls(frame: np.ndarray, dx: int = 0) -> int | None:
    """
    Free rerolls left (0: the next reroll costs gold), None when the button or its number can't
    be read. dx: the bottom bar's shift (HudState.bottom_dx).
    """
    bx, by = BUTTON[0] + dx, BUTTON[1]
    x, y, w, h = _ARROW
    a = frame[by + y - _PAD:by + y + h + _PAD, bx + x - _PAD:bx + x + w + _PAD].astype(np.float32)
    v = a.max(axis=2)
    if float(np.median(v[_PIXELS])) < BRIGHT_MIN:
        return None
    z = v - v.mean()
    if float((z * _ZERO_MEAN).sum()) < SHAPE_MIN * _NORM * float(np.sqrt((z ** 2).sum())):
        return None
    colour = float(np.median((a[..., 0] - a[..., 2])[_PIXELS]))
    if colour <= PAID_MAX:
        return 0
    if colour < FREE_MIN:
        return None
    x, y, w, h = _NUMBER
    return _number(frame[by + y:by + y + h, bx + x:bx + x + w])
