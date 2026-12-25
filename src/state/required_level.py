"""
Champions that can't be there yet: 12 of Set 19's unlockable champions need a level (Yasuo 7, Smeech 9, ...;
Hamza, 2026-12-25). Below it a reading of one is a misread. Over 53 games 67 of 792,769 single readings were, 3 of
them sure. The quests themselves are not followed (his word: too hard), and a champion's cost says nothing: expensive
ones do come early (Akali in the shop at level 6).
"""
from __future__ import annotations

GUESS_MIN = 0.1      # a next guess this likely takes the reading's place, else "can't tell"


def too_early(levels: list, game) -> list[frozenset]:
    """Per row the champions whose required level hasn't been reached; none before the level was first read."""
    out, highest = [], None
    for level in levels:
        if level is not None:
            highest = max(level, highest or 0)
        out.append(frozenset(n for n, need in game.required_level.items() if highest is not None and highest < need))
    return out


def _reading(u: dict, barred: frozenset) -> dict:
    alt = [a for a in u.get("alt") or [] if a[0] not in barred]
    if u.get("name") not in barred:
        return u if len(alt) == len(u.get("alt") or []) else dict(u, alt=alt)
    guess = next((a for a in alt if a[1] >= GUESS_MIN and a[0][0] != "_"), None)
    name, p = guess if guess else ("_unknown", u.get("p", 0))
    return dict(u, name=name, p=p, alt=[a for a in alt if a is not guess], renamed=u["name"])


def without_too_early(rows: list[dict], levels: list, game) -> list[dict]:
    """The rows with such readings on the next guess, or on "can't tell". The rows passed in stay as they were."""
    out = []
    for r, barred in zip(rows, too_early(levels, game)):
        new = {}
        for k in ("units_raw", "bench_raw"):
            if barred and r.get(k):
                units = [_reading(u, barred) for u in r[k]]
                if any(a is not b for a, b in zip(units, r[k])):
                    new[k] = units
        slots = r.get("bench_slots")
        if barred and slots and any(s and s[0] in barred for s in slots):
            new["bench_slots"] = [["_unknown", *s[1:]] if s and s[0] in barred else s for s in slots]
        out.append({**r, **new} if new else r)
    return out
