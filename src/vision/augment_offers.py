"""
The three augments offered at each pick (2-1, 3-2, 4-2), read from the choice cards (src/vision/choice.py), rerolled
ones included: what he turned down, and a check on the augment he took.

On the first 24 Set 19 games (2026-12-24) the choice was on a kept frame for 68 of 72 picks; 708 of the 735 names on
screen read at >= 0.9 likeness, every one of them an augment the set allows in that round. The augment held afterwards
was one of the last three offered in 57 picks, another held one was (an augment handing out others) in 7.

Called per game by scripts/read_augment_overlay.py (read_game), into augment_overlay.json: "offers", and for games
without the stream overlay "taken" (the bar's icons named among the offered augments only).
"""

import difflib
import re
from collections import Counter

import cv2
import numpy as np

from src.vision import choice

MIN_SIM = 0.8                    # a card's text must be this like a name
MIN_LEAD = 0.1                   # an icon must fit its offered name this much better than the others of the pick
MIN_SCORE = 0.5
PICKS = ((2, 1), (3, 2), (4, 2))


def _norm(text: str) -> str:
    text = text.lower().replace("$", "s").replace("ñ", "n").replace("|", "i").replace("!", "l")
    return re.sub(r"[^a-z0-9+]", "", text).replace("i", "l")            # OCR: "Il" for "II", "Upl" for "Up!"


def name_of(text: str, names) -> str | None:
    """The set's augment whose name the text is, or None."""
    text = _norm(text)
    if not text:
        return None
    sim, name = max((difflib.SequenceMatcher(None, text, _norm(n)).ratio(), n) for n in names)
    return name if sim >= MIN_SIM else None


def in_order(found: list) -> str:
    """OCR results (box, text, confidence) as one line, left to right."""
    return " ".join(text for _, text in sorted((min(p[0] for p in box), text) for box, text, *_ in found))


def read_cards(frame: np.ndarray, reader, names) -> list[str | None] | None:
    """The three offered augments left to right (None: not readable, e.g. the card still turning); None without a choice."""
    if not choice.shown(frame):
        return None
    out = []
    for x, y, w, h in map(choice.title_region, range(3)):
        cut = cv2.resize(frame[y:y + h, x:x + w], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        out.append(name_of(in_order(reader.readtext(cut)), names))
    return out


def on_card(names: list[str]) -> list[str]:
    """
    The names one card really showed, in order. A rerolled augment does not come back within the pick, so when a name
    returns, those read in between were misreads of it ("III" lost off the end of "Pandora's Items III").
    """
    out = []
    for name in names:
        out = out[:out.index(name) + 1] if name in out else out + [name]
    return out


def picks(seen: list[tuple[tuple[int, int], list[str | None]]]) -> list[dict]:
    """
    ((stage, round), cards) in time order -> one entry per pick: every name each of the three cards showed, in order
    (the last one was on offer when he chose). The first choice opens while the round still reads 1-4.
    """
    out = {}
    for rnd, cards in seen:
        pick = next((p for p in PICKS if tuple(rnd) <= p), None)
        if pick is None:
            continue
        shown = out.setdefault(pick, [[], [], []])
        for names, name in zip(shown, cards):
            if name and (not names or names[-1] != name):
                names.append(name)
    return [{"round": f"{p[0]}-{p[1]}", "cards": [on_card(names) for names in out[p]]} for p in PICKS if p in out and any(out[p])]


def by_tier(picks: list[dict], augments: dict) -> list[dict]:
    """
    Two augments whose names differ in capitals only ("TONS of Stats!" prismatic, "Tons of Stats!" gold) can't be told
    apart by a card's text, but one choice offers one tier: the name of the tier most other cards of the pick have.
    """
    tier = lambda n: ((augments.get(n) or {}).get("tiers") or [None])[0]
    alike = {}
    for n in augments:
        alike.setdefault(_norm(n), []).append(n)
    twins = {n: names for names in alike.values() if len(names) > 1 for n in names}
    out = []
    for pick in picks:
        beside = Counter(tier(n) for names in pick["cards"] for n in names if n not in twins and tier(n))
        want = beside.most_common(1)[0][0] if beside else None
        right = lambda n: next((t for t in twins.get(n, ()) if tier(t) == want), n)
        out.append({**pick, "cards": [[right(n) for n in names] for names in pick["cards"]]})
    return out


def last_offer(pick: dict) -> list[str | None]:
    return [names[-1] if names else None for names in pick["cards"]]


def taken(offers: list[list[str | None]], scores: dict[int, dict[str, float]]) -> dict[int, str]:
    """
    Which offered augment sits in which slot of the bar. offers: the last three names of each pick; scores: per bar slot
    how well its icon fits each offered name. For each pick the best (slot, name), if it leads the pick's other names in
    that slot; a slot is used once.
    """
    found = []
    for k, offer in enumerate(offers):
        for slot, fit in scores.items():
            mine = sorted(((fit.get(n, 0.0), n) for n in offer if n), reverse=True)
            if mine and mine[0][0] >= MIN_SCORE and mine[0][0] - (mine[1][0] if len(mine) > 1 else 0.0) >= MIN_LEAD:
                found.append((mine[0][0], k, slot, mine[0][1]))
    out, done = {}, set()
    for _, k, slot, name in sorted(found, reverse=True):
        if k not in done and slot not in out:
            out[slot] = name
            done.add(k)
    return dict(sorted(out.items()))
