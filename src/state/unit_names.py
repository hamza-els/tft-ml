"""
Names for units no model knows yet (a new set), worked out from the player's actions (Hamza, 2026-12-23:
"you can infer the units using actions and I can just confirm them").

A card that leaves the shop puts its champion in the leftmost empty bench slot. So when one unit more stands
on the bench right after a purchase, its picture has a name (landings). The same unit is then followed
through the game by its place and its look (follow), and every picture of it gets that name. Looks are the
features of the previous set's unit model: it doesn't know the champions, but the same champion gives
similar features. What's left is guessed by scripts/infer_unit_labels.py from the named ones; Hamza confirms.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

SAME_PLACE = 0.55      # two looks at least this alike (cosine) at one place are one unit
MOVED = 0.70           # ... at two places, when the first is empty now and the second was
LATE = 6               # frames (3 s) after a purchase its unit must be seen, when he is watched then
FIGHT = 160            # ... else (bought during a fight) it is looked for on the first scan within this many (80 s)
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
    scans just before "before" show; the bench after is the first scan within LATE frames with as many new units
    as there were purchases since, or, with no scan in that time (a fight), the next one there is. Several fill
    the bench from the left. More new units than purchases: nothing is said.
    """
    out = {}
    done = 0
    while done < len(buys):
        first = buys[done]
        i = max((k for k, s in enumerate(scans) if s.frame <= first["before"]), default=None)
        if i is None:
            done += 1
            continue
        before = [s for s in scans[:i + 1] if scans[i].frame - s.frame <= BLINK]
        group, found = [first], None
        for k in range(i + 1, len(scans)):
            if scans[k].frame < first["frame"]:
                continue
            late = scans[k].frame - group[-1]["frame"] > LATE
            if late and (scans[k - 1].frame >= first["frame"] or scans[k].frame - first["frame"] > FIGHT):
                break
            group = [b for b in buys[done:] if b["frame"] <= scans[k].frame]
            new = _new_on_bench(before, scans[k])
            if new is None or len(new) >= len(group):
                found = (k, new)
                break
            if late:
                break
        if found and found[1] and len(found[1]) == len(group):
            out.update({(found[0], at): b["name"] for at, b in zip(found[1], group)})
        done += len(group)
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
