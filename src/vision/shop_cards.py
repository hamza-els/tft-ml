"""
What each shop slot holds and the price printed on it (2026-12-23), beside the OCR of its name:

- "champion": a card with a price;  "special": one of Set 18's Wisps (a brown card);  "empty": the slot's
  helmet picture, so the card was bought. None: covered (the cursor, a pop-up, the sell panel).
- the price, digit by digit: what a Wisp costs, a 2-star card's triple price, and a check on the name.

Before, an empty slot, a Wisp and an unreadable name were all None, and a bought-out shop looked like the
sell panel. Kinds are told apart by how far the slot is from two fixed pictures (mean difference of the
grey levels over 3,510 slots of 26 games: Wisps below 12 and nothing else below 16; empty slots below 8,
nothing else below 12). Wisps with long texts, a plain frame or a pink card are further off (14-42): those
are told by their price on a dark name strip, where a champion's strip has its cost's colour.
"""

from pathlib import Path

import cv2
import numpy as np

from src.vision.reroll_button import free_rerolls
from src.vision.sell_price import sell_price

_DIR = Path(__file__).resolve().parents[2] / "assets" / "templates" / "shop_cards"

X0, PITCH, WIDTH = 549, 202, 202    # slots for bottom_dx 0
Y0, Y1 = 934, 1076
PRICE = (165, 104, 37, 38)          # x, y, w, h inside the slot, right of the coin
SPECIAL_MAX, EMPTY_MAX = 14.0, 9.0
STRIP = (12, 116, 138, 20)          # x, y, w, h: the name's strip, coloured by a champion's cost
STRIP_MAX, STRIP_RED = 46, 0.8       # a Wisp's strip is dark (at most 41) and not blue; a 1-cost's 44+ with red 0.55 of blue
TEXT_SHARE, TEXT_MIN = 0.65, 105     # white in all three channels: this share of the brightest (dimmed cards)
DIGIT_H = (12, 19)
DIGIT_MIN, DIGIT_MARGIN = 0.80, 0.05


def _load():
    special = cv2.imread(str(_DIR / "special.png"))
    if special is None:
        raise FileNotFoundError(f"no shop card templates in {_DIR}")
    mask = cv2.imread(str(_DIR / "special_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
    digits = {int(p.stem[6:]): cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in sorted(_DIR.glob("digit_*.png"))}
    return special, mask, cv2.imread(str(_DIR / "empty.png")), digits


_SPECIAL, _MASK, _EMPTY, _DIGITS = _load()


def _digit(text: np.ndarray, box: tuple) -> int | None:
    """The digit in a box (x, y, w, h) of the price text, or None."""
    x, y, w, h = box
    patch = cv2.copyMakeBorder(text, 4, 4, 4, 4, cv2.BORDER_REPLICATE)[y + 1:y + h + 7, x + 1:x + w + 7]
    score = {}
    for d, t in _DIGITS.items():
        if abs(t.shape[1] - 2 - w) <= 3 and t.shape[0] <= patch.shape[0] and t.shape[1] <= patch.shape[1]:
            score[d] = float(cv2.matchTemplate(patch, t, cv2.TM_CCOEFF_NORMED).max())
    if not score:
        return None
    best = sorted(score.values(), reverse=True) + [0.0]
    return max(score, key=score.get) if best[0] >= DIGIT_MIN and best[0] - best[1] >= DIGIT_MARGIN else None


def _price(slot: np.ndarray) -> int | None:
    x, y, w, h = PRICE
    text = slot[y:y + h, x:x + w].min(axis=2)
    n, _, stats, _ = cv2.connectedComponentsWithStats((text > max(TEXT_MIN, TEXT_SHARE * float(text.max()))).astype(np.uint8), connectivity=8)
    boxes = sorted(tuple(int(v) for v in s[:4]) for s in stats[1:n] if DIGIT_H[0] <= s[3] <= DIGIT_H[1] and 3 <= s[2] <= 14)
    got = [_digit(text, b) for b in boxes]
    return int("".join(map(str, got))) if got and len(got) <= 2 and None not in got else None


def _dark_strip(slot: np.ndarray) -> bool:
    x, y, w, h = STRIP
    b, g, r = np.median(slot[y:y + h, x:x + w].reshape(-1, 3), axis=0)
    return max(b, g, r) < STRIP_MAX and r >= STRIP_RED * b


def _off(slot: np.ndarray, picture: np.ndarray) -> np.ndarray:
    """Per pixel, how far the slot is from a picture in the channel where they differ most."""
    b, g, r = cv2.split(cv2.absdiff(slot, picture))
    return cv2.max(cv2.max(b, g), r)


def read_cards(frame: np.ndarray, dx: int = 0) -> tuple[list[str | None], list[int | None]]:
    """(kind, price) of the five shop slots, left to right. dx: the bottom bar's shift (HudState.bottom_dx)."""
    kinds, prices = [], []
    for k in range(5):
        x = X0 + dx + PITCH * k
        slot = frame[Y0:Y1, x:x + WIDTH]
        kind = price = None
        if _off(slot, _EMPTY).mean() <= EMPTY_MAX:
            kind = "empty"
        else:
            price = _price(slot)
            if _off(slot, _SPECIAL)[_MASK].mean() <= SPECIAL_MAX or (price is not None and _dark_strip(slot)):
                kind = "special"
            elif price is not None:
                kind = "champion"
        kinds.append(kind), prices.append(price)
    return kinds, prices


def shop_bar(frame: np.ndarray, dx: int = 0) -> dict:
    """
    What the shop bar shows beside the card names (OCR): the state fields free_rerolls, shop_kinds,
    shop_prices and sell_price (the sell panel's, shown instead of the cards while a unit is held).
    """
    kinds, prices = read_cards(frame, dx)
    return {"free_rerolls": free_rerolls(frame, dx), "shop_kinds": kinds, "shop_prices": prices,
            "sell_price": None if any(kinds) else sell_price(frame)}
