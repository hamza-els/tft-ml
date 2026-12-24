"""
The augment choice screen: three cards side by side under a "Choose One" header, each with its name.

titles() gives the three names as pictures (bright text), enough to tell that a card was rerolled, so the frame
extraction can keep every offer (src/data_collection/stream_extract.py). Reading the names: src/vision/augment_offers.py.
"""

from pathlib import Path

import cv2
import numpy as np

HEADER = (840, 180, 240, 45)                 # x, y, w, h the header is searched in
HEADER_MIN = 0.7                             # normalised correlation of the bright pixels
BRIGHT = 170
CARD_X = (532, 962, 1391)                    # centres of the three cards
TITLE = (520, 40, 140)                       # y, height, half width of a card's name
SAME = 0.8                                   # two pictures of one name correlate at least this much

_ROOT = Path(__file__).resolve().parents[2]
_header = cv2.imread(str(_ROOT / "assets" / "templates" / "hud" / "choose_one.png"), cv2.IMREAD_GRAYSCALE)


def _bright(cut: np.ndarray) -> np.ndarray:
    return (cv2.cvtColor(cut, cv2.COLOR_BGR2GRAY) > BRIGHT).astype(np.float32)


def shown(frame: np.ndarray) -> bool:
    x, y, w, h = HEADER
    zone = _bright(frame[y:y + h, x:x + w])
    if not zone.any():
        return False
    return float(cv2.matchTemplate(zone, (_header > 127).astype(np.float32), cv2.TM_CCOEFF_NORMED).max()) >= HEADER_MIN


def title_region(card: int) -> tuple[int, int, int, int]:
    y, h, half = TITLE
    return CARD_X[card] - half, y, 2 * half, h


def titles(frame: np.ndarray) -> list[np.ndarray] | None:
    """The bright pixels of the three names; None when no choice is open."""
    if not shown(frame):
        return None
    return [_bright(frame[y:y + h, x:x + w]) for x, y, w, h in map(title_region, range(3))]


def changed(before: list[np.ndarray] | None, now: list[np.ndarray] | None) -> bool:
    """Whether another name is offered than before (or the choice just opened)."""
    if now is None:
        return False
    if before is None:
        return True
    return any(_likeness(a, b) < SAME for a, b in zip(before, now))


def _likeness(a: np.ndarray, b: np.ndarray) -> float:
    if not a.any() or not b.any():
        return float(a.any() == b.any())
    return float(np.corrcoef(cv2.blur(a, (3, 3)).ravel(), cv2.blur(b, (3, 3)).ravel())[0, 1])
