"""
The price on the sell panel (2026-12-23): while a unit is dragged the shop bar turns into a panel saying
"Sell for 10g". The game's own word on what the unit is worth, also where the rules can't tell (some
units sell for double: 4U1ElMhf6m8/game_04 19785, a 1-star Draven for 10).

"Sell for" is found by its picture (it sits left, middle or right in the bar), then the glyphs after it
are read one by one up to the "g". Anything unclear (the cursor over a digit) is None, never a guess.
"""

from pathlib import Path

import cv2
import numpy as np

_DIR = Path(__file__).resolve().parents[2] / "assets" / "templates" / "sell_price"

REGION = (740, 980, 560, 42)        # x, y, w, h
WORDS_MIN = 0.70                    # 3,899 panels scored 0.8+, everything else below 0.6
GLYPH_MIN = 0.85
GLYPH_MARGIN = 0.04                 # better than the next digit by this much
TEXT_SHARE = 0.5                    # of the brightest: separates touching glyphs


def _load():
    words = cv2.imread(str(_DIR / "sell_for.png"), cv2.IMREAD_GRAYSCALE)
    if words is None:
        raise FileNotFoundError(f"no sell price templates in {_DIR}")
    names = [str(d) for d in range(10)] + ["g"]
    glyphs = {n: cv2.imread(str(_DIR / (f"{'digit_' if n != 'g' else ''}{n}.png")), cv2.IMREAD_GRAYSCALE) for n in names}
    return words, glyphs


_WORDS, _GLYPHS = _load()


def _glyph(img: np.ndarray, x0: int, x1: int) -> str | None:
    """The glyph drawn over columns x0..x1 of the number strip, or None."""
    score = {}
    for name, t in _GLYPHS.items():
        w = t.shape[1]
        if abs((w - 2) - (x1 - x0 + 1)) > 3:
            continue
        patch = img[:, max(0, x0 - 3):x0 - 1 + w + 3]
        if patch.shape[1] >= w:
            score[name] = float(cv2.matchTemplate(patch, t[1:-1], cv2.TM_CCOEFF_NORMED).max())
    if not score:
        return None
    best = sorted(score.values(), reverse=True) + [0.0]
    return max(score, key=score.get) if best[0] >= GLYPH_MIN and best[0] - best[1] >= GLYPH_MARGIN else None


def sell_price(frame: np.ndarray) -> int | None:
    """What the unit in the hand sells for, or None (no sell panel, or not readable)."""
    x, y, w, h = REGION
    crop = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    _, score, _, (wx, wy) = cv2.minMaxLoc(cv2.matchTemplate(crop, _WORDS, cv2.TM_CCOEFF_NORMED))
    if score < WORDS_MIN:
        return None
    img = crop[wy:wy + _GLYPHS["g"].shape[0], wx + _WORDS.shape[1]:wx + _WORDS.shape[1] + 62]
    tall = img[:18]
    cols = np.where(tall.max(axis=0) > TEXT_SHARE * float(tall.max()))[0]
    runs = [r for r in np.split(cols, np.where(np.diff(cols) > 1)[0] + 1) if len(r)]
    text = ""
    for r in runs:
        got = _glyph(img, int(r[0]), int(r[-1]))
        if got is None:
            return None
        if got == "g":
            return int(text) if text else None
        text += got
    return None
