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

SAME_PLACE = 0.80      # two looks at least this alike (cosine) at one place are one unit
MOVED = 0.85           # ... at two places, when the first is empty now and the second was
LATE = 6               # frames (3 s) after a purchase its unit must be seen
MEMORY = 6             # scans a unit may be hidden before its place is taken as new


@dataclass
class Scan:
    """One frame's units: place -> (look, star). covered: places under a tooltip."""
    frame: float
    units: dict
    covered: set = field(default_factory=set)


def _bench(scan: Scan) -> set[str]:
    return {at for at in scan.units if at[0] == "s"}


def landings(scans: list[Scan], buys: list[dict]) -> dict[tuple[int, str], str]:
    """
    {(scan index, bench slot): champion} for purchases whose unit can be told. buys: "frame" (first frame with
    the card gone), "before" (last frame with the card there), "name", in order. The bench before is the last
    scan not after "before"; the bench after is the first scan within LATE frames that shows new units. Named
    only when there are as many new units as purchases in between; several fill the bench from the left.
    """
    out = {}
    done = 0
    while done < len(buys):
        first = buys[done]
        i = max((k for k, s in enumerate(scans) if s.frame <= first["before"]), default=None)
        if i is None:
            done += 1
            continue
        old, hidden = _bench(scans[i]), {at for at in scans[i].covered if at[0] == "s"}
        group, found = [first], None
        for k in range(i + 1, len(scans)):
            if scans[k].frame < first["frame"]:
                continue
            if scans[k].frame - group[-1]["frame"] > LATE:
                break
            group = [b for b in buys[done:] if b["frame"] <= scans[k].frame]
            new = _bench(scans[k]) - old
            if len(new) >= len(group):
                found = (k, sorted(new))
                break
        if found and len(found[1]) == len(group) and not hidden & set(found[1]):
            out.update({(found[0], at): b["name"] for at, b in zip(found[1], group)})
        done += len(group)
    return out


def follow(scans: list[Scan]) -> dict[tuple[int, str], int]:
    """
    {(scan index, place): unit number}: a unit stays itself where it stands while it looks the same, and
    where it goes: gone from one place and, looking the same, new at another on the same scan.
    """
    out, last, n = {}, {}, 0            # last: place -> (unit, look, scan index it was seen on)
    for k, s in enumerate(scans):
        fresh = []
        for at, (look, _) in s.units.items():
            seen = last.get(at)
            if seen and float(seen[1] @ look) >= SAME_PLACE:
                out[(k, at)] = seen[0]
            else:
                fresh.append(at)
        free = [at for at, (_, _, i) in last.items() if at not in s.units and at not in s.covered and k - i <= MEMORY]
        free += [at for at in fresh if at in last and k - last[at][2] <= MEMORY]       # swapped with another unit
        pairs = sorted(((float(last[a][1] @ s.units[b][0]), a, b) for a in free for b in fresh if a != b), reverse=True)
        used_a, used_b = set(), set()
        for score, a, b in pairs:
            if score >= MOVED and a not in used_a and b not in used_b:
                out[(k, b)] = last[a][0]
                used_a.add(a), used_b.add(b)
        for at in fresh:
            if at not in used_b:
                out[(k, at)] = n = n + 1
        for a in used_a:
            if a not in s.units:
                last.pop(a)
        for at, (look, _) in s.units.items():
            last[at] = (out[(k, at)], look, k)
    return out


def name_tracks(tracks: dict, named: dict) -> dict[int, tuple[str, int, int]]:
    """{unit number: (its commonest name, pictures that say so, pictures with any name)}."""
    votes = defaultdict(Counter)
    for key, name in named.items():
        if key in tracks:
            votes[tracks[key]][name] += 1
    return {t: (*c.most_common(1)[0], sum(c.values())) for t, c in votes.items()}
