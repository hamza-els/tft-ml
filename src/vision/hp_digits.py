"""
HP of all eight players read digit by digit, without OCR.

The game draws every number of the player list with the same ten digits at the same size, right-aligned in its box: the
own number big (15-16 px tall), the others' small (8-9 px). A number is cut into its connected bright parts and each
part is compared with ten pictures. Any part that isn't a whole digit, or anything left beside them, makes the number
unread (None) rather than wrong.

2026-12-25, on random Set 19 frames, each VOD read with digits learnt from the others: his own number on 3,999 frames,
one wrong ("|51", a stray line); the others' 3,756 of 4,193 read, one wrong by eye, the unread ones covered by a panel
or touching a glowing portrait ring. Of 169 readings that differed from the stored HP the digits were right on 167.
The digits' pictures: scripts/build_hp_digits.py -> assets/templates/hp_digits.npz.
"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

FILE = Path(__file__).resolve().parents[2] / "assets" / "templates" / "hp_digits.npz"
ROW0, ROW_PITCH, OWN_EXTRA = 193, 80, 10     # eight rows; the own row is taller and pushes those below it down
OWN_BOX = (1779, 0, 44, 24)                  # his number: x, y from the row's top, w, h (his ring starts at 1824)
OWN_PAST = 3                                 # the last 0 of "100" ends up to 3 px past the box: it is followed that far
OWN_MIDDLE, OWN_TOP = (21, 33), (2, 5)       # where the number sits in that box: 4,000 Set 19 numbers 26-31 and 2-4, Set 18 from 22
ROW_BOX = (1812, -8, 54, 32)                 # another player's number with its frame
BRIGHT = 170
MAX_HP = 150
ALIKE = 0.8                                  # correlation with the digit's picture (small numbers; typical 0.93)


@lru_cache(maxsize=1)
def _pictures() -> tuple[np.ndarray, np.ndarray]:
    z = np.load(FILE)
    return z["own"], z["row"]


def _patch(gray: np.ndarray, part: tuple, size: tuple[int, int]) -> np.ndarray:
    x, y, w, h, _ = part
    p = cv2.getRectSubPix(gray, size, (x + w / 2 - .5, y + h / 2 - .5)).astype(np.float32).ravel()
    p -= p.mean()
    return p / (np.linalg.norm(p) + 1e-6)


def _parts(mask: np.ndarray) -> list[tuple]:
    stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)[2][1:]
    return sorted(tuple(int(v) for v in s) for s in stats)


def _number(patches: list[np.ndarray], pictures: np.ndarray, alike: float) -> int | None:
    score = np.stack(patches) @ pictures.T
    if score.max(axis=1).min() < alike:
        return None
    digits = score.argmax(axis=1)
    value = int("".join(map(str, digits)))
    return value if value <= MAX_HP and (len(digits) == 1 or digits[0]) else None


def _whole(part: tuple, wide: np.ndarray) -> tuple:
    """A digit cut by the box's right edge as it goes on in the wider strip; as it was if it runs into something there."""
    x, y, w, h, _ = part
    if x + w < OWN_BOX[2] or wide.shape[1] <= OWN_BOX[2]:
        return part
    more = [p for p in _parts(wide > BRIGHT) if p[0] == x and p[1] == y]
    return more[0] if len(more) == 1 and more[0][2] <= 13 and more[0][3] == h else part


def own_patches(strip: np.ndarray) -> list[np.ndarray] | None:
    """
    The digits of his number's box, or None when it holds anything but one to three tall digits (names are lower).
    With OWN_PAST more columns a last digit reaching over the box's edge is taken whole.
    """
    box = strip[:, :OWN_BOX[2]]
    parts = [p for p in _parts(box > BRIGHT) if p[4] >= 8]
    if not 1 <= len(parts) <= 3 or not all(14 <= p[3] <= 18 and p[2] <= 13 for p in parts):
        return None
    middle = (parts[0][0] + parts[-1][0] + parts[-1][2]) / 2
    if not OWN_MIDDLE[0] <= middle <= OWN_MIDDLE[1] or not all(OWN_TOP[0] <= p[1] <= OWN_TOP[1] for p in parts):
        return None
    if any(b[0] - (a[0] + a[2]) > 7 for a, b in zip(parts, parts[1:])):
        return None
    last = _whole(parts[-1], strip)
    return [_patch(box, p, (13, 18)) for p in parts[:-1]] + [_patch(box if last is parts[-1] else strip, last, (13, 18))]


def own_row(gray: np.ndarray) -> tuple[int, int] | None:
    """(row 0-7, his HP), or None when not exactly one row holds a big number."""
    x, dy, w, h = OWN_BOX
    found = []
    for i in range(8):
        y = ROW0 + ROW_PITCH * i + dy
        patches = own_patches(gray[y:y + h, x:x + w + OWN_PAST])
        value = _number(patches, _pictures()[0], 0.3) if patches else None
        if value is not None:
            found.append((i, value))
    return found[0] if len(found) == 1 else None


def row_patches(box: np.ndarray) -> list[np.ndarray] | str | None:
    """The digits of another player's box, "negative" for a number behind a minus (just knocked out), or None."""
    top = np.percentile(box[8:24, 15:36], 99)
    if top < 90:
        return None
    mask = box > max(80, .62 * top)
    mask[:7] = mask[24:] = False
    mask[:, :15] = mask[:, 36:] = False                 # the digits end at column 36, a glowing ring starts there
    parts = [p for p in _parts(mask) if p[4] >= 2]
    digits = [p for p in parts if 8 <= p[3] <= 11 and p[2] <= 10 and p[4] >= 6 and 8 <= p[1] <= 14]
    if not 1 <= len(digits) <= 3 or not 34 <= digits[-1][0] + digits[-1][2] <= 36:
        return None
    if any(b[0] - (a[0] + a[2]) > 4 for a, b in zip(digits, digits[1:])):
        return None
    x0, y0 = digits[0][:2]
    rest = [p for p in parts if p not in digits]
    if len(rest) == 1 and rest[0][3] <= 3 and 2 <= rest[0][2] <= 5 and 0 <= x0 - rest[0][0] - rest[0][2] <= 3:
        return "negative"
    before = box[y0:y0 + 9, 16:max(16, x0 - 1)]         # a digit too faint to be a part of its own?
    if rest or (before.size and (before > max(60, .45 * top)).any()):
        return None
    return [_patch(box, p, (9, 13)) for p in digits]


def read(frame: np.ndarray) -> tuple[int | None, list[int | None]]:
    """(his HP, the seven others top to bottom, None = unread); (None, []) when his row can't be found."""
    x0 = min(OWN_BOX[0], ROW_BOX[0])
    gray = np.zeros(frame.shape[:2], np.uint8)
    gray[:, x0:x0 + 100] = cv2.cvtColor(frame[:, x0:x0 + 100], cv2.COLOR_BGR2GRAY)
    own = own_row(gray)
    if own is None:
        return None, []
    others = []
    x, dy, w, h = ROW_BOX
    for i in range(8):
        if i == own[0]:
            continue
        y = ROW0 + ROW_PITCH * i + (OWN_EXTRA if i > own[0] else 0) + dy
        patches = row_patches(gray[y:y + h, x:x + w])
        others.append(0 if patches == "negative" else _number(patches, _pictures()[1], ALIKE) if patches else None)
    return own[1], others
