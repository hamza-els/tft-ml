"""
Picks as actions: what was offered and what he took (scripts/read_augment_overlay.py reads the offers off the cards).

  pick_item     {"name", "options"}               an anvil's, a chest's or an augment's items (src/vision/item_offers.py)
  pick_augment  {"name", "options", "rerolled"}   the three on offer when he chose, and those he rerolled before

The item taken is the offered one that then shows in the item column, or on a unit when he dropped it there at once
(also as the completed item it made). The augment taken is the offered one the bar shows after. When that doesn't point
to exactly one, name is None and the pick is not confirmed: the offer itself is still sure.
"""

from collections import Counter

from src.state.sequence import canonical_augment
from src.vision.augment_offers import on_card
from src.vision.item_offers import one_spelling

AFTER = 60           # frames (30 s) after the choice in which the item must show


def _own(r: dict) -> bool:
    return bool(r.get("home_board")) and r.get("bench_items") is not None


def _taken(cards: list[str], before: dict, now: dict, game) -> str | None:
    """The one offered item that `now` has more of than `before`, in the column or on the units; None if none or several."""
    def one(item: str) -> str:                      # "Talisman Of Ascension" and "Talisman of Ascension" are one item
        return spelling.get(item.lower(), item)

    def parts(item: str) -> Counter:
        base = game.item_base(item)[0]
        return Counter((game.items.get(base) or {}).get("recipe") or [base])

    def held(r: dict) -> Counter:
        return Counter(one(x) for u in (r.get("board") or []) + (r.get("bench") or []) for x in u.get("items") or [] if x)

    def broken(items: Counter) -> Counter:
        return sum((parts(x) for x in items.elements()), Counter())

    spelling = {n.lower(): n for n in one_spelling(game.items)}
    column = [Counter(one(x) for x in r["bench_items"] if x) for r in (before, now)]
    came = column[1] - column[0]
    found = [c for c in cards if came[one(c)]]
    if not found:                                   # on a unit: more than what he put there from the column
        on = held(now) - held(before)
        found = [c for c in cards if on[one(c)] > (column[0] - column[1])[one(c)]]
    if not found:
        gained = broken(held(now)) - broken(held(before)) - broken(column[0] - column[1])
        found = [c for c in cards if not parts(c) - gained]
    return found[0] if len(found) == 1 else None


def _item_picks(rows: list[dict], offers: list[dict], game) -> list[dict]:
    out = []
    for offer in offers:
        before = next((r for r in reversed(rows) if r["frame"] < offer["first"] and _own(r)), None)
        after = [r for r in rows if offer["last"] < r["frame"] <= offer["last"] + AFTER and _own(r)]
        name, at = None, after[0] if after else None
        if before is not None:
            seen = [_taken(offer["cards"], before, r, game) for r in after]
            # two looks in a row must say the same: items fly in, the hand is out of the column
            k = next((k for k in range(len(seen) - 1) if seen[k] and seen[k] == seen[k + 1]), None)
            if k is not None:
                name, at = seen[k], after[k]
        out.append({"kind": "pick_item", "name": name, "options": list(offer["cards"]),
                    "state_frame": before["frame"] if before else offer["first"], "frame": at["frame"] if at else offer["last"],
                    "confirmed": name is not None, "check": "linked" if name else "unexplained"})
    return out


def _augment_picks(rows: list[dict], offers: list[dict]) -> list[dict]:
    out = []
    rounds = [tuple(int(x) for x in offer["round"].split("-")) for offer in offers]

    def at(r):
        return (r.get("stage") or 0, r.get("round_num") or 0)

    def new(k):                                     # the augments row k has more than the row before
        had, now = rows[k - 1].get("augments") or [], rows[k].get("augments") or []
        return {canonical_augment(n) for n in now[len(had):]}

    grown = [k for k in range(1, len(rows)) if len(rows[k].get("augments") or []) > len(rows[k - 1].get("augments") or [])]
    for offer, rnd in zip(offers, rounds):
        options = [names[-1] if names else None for names in offer["cards"]]
        rerolled = [n for names in offer["cards"] for n in on_card(names)[:-1]]
        # the bar's list grows in the pick's round, or a round later when the choice is read late; it can grow by
        # an augment another one gave first, so the growth that brings an offered one counts, up to the next choice
        after = [k for k in grown if at(rows[k]) >= rnd]
        if not after:
            continue
        until = min((r for r in rounds if r > rnd), default=(99, 0))
        found = {k: [n for n in options if n and canonical_augment(n) in new(k)] for k in after if k == after[0] or at(rows[k]) < until}
        grew = next((k for k, names in found.items() if len(names) == 1), after[0])
        name = found[grew][0] if len(found[grew]) == 1 else None
        out.append({"kind": "pick_augment", "name": name, "options": options, "rerolled": rerolled, "state_frame": rows[grew - 1]["frame"],
                    "frame": rows[grew]["frame"], "confirmed": name is not None, "check": "linked" if name else "unexplained"})
    return out


def pick_actions(rows: list[dict], seen: dict, game) -> tuple[list[dict], Counter]:
    """One game's cleaned rows and its entry in augment_overlay.json -> (picks in order, stats)."""
    out = _augment_picks(rows, seen.get("offers") or []) + _item_picks(rows, seen.get("item_offers") or [], game)
    out.sort(key=lambda a: a["frame"])
    stats: Counter = Counter()
    for a in out:
        stats[a["kind"]] += 1
        stats[a["kind"] + "_confirmed"] += a["confirmed"]
    return out, stats
