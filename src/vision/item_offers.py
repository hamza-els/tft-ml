"""
The items offered by an anvil, a chest or an augment: three to five cards under a "Choose One" header where the shop
bar was, each with the item's name. What he turned down is as much part of the choice as what he took.

Called per game by scripts/read_augment_overlay.py -> "item_offers" in augment_overlay.json; src/state/picks.py turns
them into actions. The augment choice (three big cards higher up) is src/vision/choice.py.
"""

from pathlib import Path

import cv2
import numpy as np

from src.vision.augment_offers import in_order, name_of
from src.vision.choice import BRIGHT

HEADER = (880, 828, 160, 40)                 # x, y, w, h the header is searched in
HEADER_MIN = 0.7
NAMES = (410, 974, 1110, 34)                 # the row of names on the cards
CARD_GAP = 100                               # boxes with centres this near are words of one name (cards are 241 px apart)
SAME_CHOICE = 60                             # frames (30 s) between two looks at one choice

_ROOT = Path(__file__).resolve().parents[2]
_header = cv2.imread(str(_ROOT / "assets" / "templates" / "hud" / "choose_one_items.png"), cv2.IMREAD_GRAYSCALE)


def one_spelling(items: dict) -> list[str]:
    """The item names, one for those the set data spells twice ("Tear of the Goddess"): the recipes' spelling."""
    used = {c for i in items.values() for c in i.get("recipe") or []}
    out: dict[str, str] = {}
    for n in items:
        if n.lower() not in out or n in used:
            out[n.lower()] = n
    return list(out.values())


def shown(frame: np.ndarray) -> bool:
    x, y, w, h = HEADER
    zone = (cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY) > BRIGHT).astype(np.float32)
    if not zone.any():
        return False
    return float(cv2.matchTemplate(zone, (_header > 127).astype(np.float32), cv2.TM_CCOEFF_NORMED).max()) >= HEADER_MIN


def read_cards(frame: np.ndarray, reader, names) -> list[str] | None:
    """The items on offer, left to right; a card in his hand or under a tooltip is left out. None without a choice."""
    if not shown(frame):
        return None
    x, y, w, h = NAMES
    found = reader.readtext(cv2.resize(frame[y:y + h, x:x + w], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
    cards: list[list] = []
    for centre, box in sorted(((sum(p[0] for p in f[0]) / 8, f) for f in found), key=lambda c: c[0]):
        if cards and centre - cards[-1][0] < CARD_GAP:
            cards[-1][1].append(box)
        else:
            cards.append([centre, [box]])
    return [n for _, boxes in cards if (n := name_of(in_order(boxes), names))]


def offers(seen: list[tuple[tuple[int, int], float, list[str]]]) -> list[dict]:
    """
    ((stage, round), frame, cards) in time order -> one entry per choice: {"round", "first", "last" frame, "cards"},
    and "gone" when one card seen before is missing at the last look: he is taking it.
    """
    out: list[dict] = []
    for rnd, frame, cards in seen:
        if not cards:
            continue
        last = out[-1] if out else None
        if last and frame - last["last"] <= SAME_CHOICE and (set(cards) <= set(last["cards"]) or set(last["cards"]) <= set(cards)):
            last["last"] = frame
            last["cards"] = max(last["cards"], cards, key=len)
        else:
            last = {"round": f"{rnd[0]}-{rnd[1]}", "first": frame, "last": frame, "cards": cards}
            out.append(last)
        last.pop("gone", None)
        missing = [c for c in last["cards"] if c not in cards]
        if len(missing) == 1:
            last["gone"] = missing[0]
    return out
