"""
Names for units no model knows yet (a new set), worked out from the player's actions (Hamza, 2026-12-23:
"you can infer the units using actions and I can just confirm them").

A card that leaves the shop puts its champion on the bench. So when one unit more stands there right after
a single purchase, its picture has a name (landings). The same unit is then followed
through the game by its place and its look (follow), and every picture of it gets that name. Looks are the
features of the previous set's unit model: it doesn't know the champions, but the same champion gives
similar features. What's left is guessed by scripts/infer_unit_labels.py from the named ones; Hamza confirms.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

SAME_PLACE = 0.55      # two looks at least this alike (cosine) at one place are one unit
MOVED = 0.70           # ... at two places, when the first is empty now and the second was
LATE = 2               # frames (1 s) after a purchase its unit must be seen
BLINK = 8              # a bench slot filled within this many frames (4 s) before a purchase counts as filled
MEMORY = 6             # scans a unit may be hidden before its place is taken as new


@dataclass
class Scan:
    """One frame's units: place -> (look, star). covered: places under a tooltip."""
    frame: float
    units: dict
    covered: set = field(default_factory=set)


def _new_on_bench(before: list[Scan], now: Scan) -> list[str] | None:
    """
    Bench slots of a scan holding a unit that wasn't there before: the slot empty on all the scans just before
    (bars blink out for a frame or two), or another look than the last one in it. Not a unit carried there from a
    place that is empty now. None if a new one stands where a tooltip was.
    """
    was: dict = {}
    for s in before:
        was.update(s.units)
    last = before[-1]
    left = [look for at, (look, _) in was.items() if at not in now.units]
    new = []
    for at, (look, _) in sorted(now.units.items()):
        if at[0] != "s" or at in was and float(was[at][0] @ look) >= SAME_PLACE:
            continue                                                    # there before, or its bar blinked out
        if any(float(o @ look) >= MOVED for o in left):
            continue                                                    # carried here
        if at in last.covered and at not in was:
            return None
        new.append(at)
    return new


def landings(scans: list[Scan], buys: list[dict]) -> dict[tuple[int, str], str]:
    """
    {(scan index, bench slot): champion} for purchases whose unit can be told. buys: "frame" (first frame with
    the card gone), "before" (last frame with the card there), "name", in order. The bench before is what the
    scans just before "before" show; the bench after is the first scan within LATE frames with a new unit.
    Only a purchase that is alone between the two, and one new unit. (Also naming purchases made together, or
    seen later or after a fight, was tried on 16 games: such names agreed with the looks learned from the others
    on 31-65% where those were sure, clean ones on 79%; without them the guesses got better, 77 -> 86% right.)
    """
    out = {}
    for n, b in enumerate(buys):
        i = max((k for k, s in enumerate(scans) if s.frame <= b["before"]), default=None)
        if i is None:
            continue
        before = [s for s in scans[:i + 1] if scans[i].frame - s.frame <= BLINK]
        for k in range(i + 1, len(scans)):
            if scans[k].frame - b["frame"] > LATE:
                break
            if scans[k].frame < b["frame"]:
                continue
            new = _new_on_bench(before, scans[k])
            if new == []:
                continue
            alone = not any(o is not b and o["before"] < scans[k].frame and o["frame"] > scans[i].frame for o in buys[max(0, n - 6):n + 7])
            if new and len(new) == 1 and alone:
                out[(k, new[0])] = b["name"]
            break
    return out


@dataclass
class _Unit:
    number: int
    look: np.ndarray            # running average of its looks
    last: np.ndarray            # its latest one
    seen: int                   # scan index
    at: str

    def add(self, look: np.ndarray, k: int, at: str):
        m = 0.8 * self.look + 0.2 * look
        self.look, self.last, self.seen, self.at = m / max(float(np.linalg.norm(m)), 1e-6), look, k, at


def follow(scans: list[Scan]) -> dict[tuple[int, str], int]:
    """
    {(scan index, place): unit number}: a unit stays itself where it stands while it looks the same, and
    where it goes: gone from one place and, looking the same, new at another on the same scan. One that
    looks otherwise for a moment (an effect, a tooltip's edge) is picked up again within MEMORY scans.
    """
    out, units, n = {}, [], 0
    for k, s in enumerate(scans):
        units = [u for u in units if k - u.seen <= MEMORY or u.at in s.covered]
        pairs = []
        places = list(s.units)
        if places and units:            # one product for the frame: a game has over 100,000 pictures
            now = np.stack([s.units[at][0] for at in places])
            alike = np.maximum(now @ np.stack([u.look for u in units]).T, now @ np.stack([u.last for u in units]).T)
        for i, at in enumerate(places):
            for j, u in enumerate(units):
                score = float(alike[i, j])
                if u.at == at and score >= SAME_PLACE:
                    pairs.append((2 + score, u.seen, at, u))              # staying comes before moving
                elif u.at != at and score >= MOVED:
                    pairs.append((score, u.seen, at, u))
        taken, done = set(), set()
        for _, _, at, u in sorted(pairs, key=lambda p: p[:2], reverse=True):
            if at not in done and u.number not in taken:
                out[(k, at)] = u.number
                u.add(s.units[at][0], k, at)
                taken.add(u.number), done.add(at)
        for at, (look, _) in s.units.items():
            if at not in done:
                out[(k, at)] = n = n + 1
                units.append(_Unit(n, look, look, k, at))
    return out


def name_tracks(tracks: dict, named: dict) -> dict[int, tuple[str, int, int]]:
    """{unit number: (its commonest name, pictures that say so, pictures with any name)}."""
    votes = defaultdict(Counter)
    for key, name in named.items():
        if key in tracks:
            votes[tracks[key]][name] += 1
    return {t: (*c.most_common(1)[0], sum(c.values())) for t, c in votes.items()}
