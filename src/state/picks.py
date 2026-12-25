"""
Picks as actions: what was offered and what he took (scripts/read_augment_overlay.py reads the offers off the cards).

  pick_item     {"name", "options"}               an anvil's, a chest's or an augment's items (src/vision/item_offers.py)
  pick_augment  {"name", "options", "rerolled"}   the three on offer when he chose, and those he rerolled before

The item taken is the offered one that then shows in the item column; else the one whose card is gone at the last look
("gone", src/vision/item_offers.py); else what the sum of all components has gained (_by_components); else what the
units have gained, whole or as part of an item it made. Once a later choice is open, a card it offers too doesn't count
any more. The augment taken is the offered one the bar shows after. When that doesn't point to exactly one, name is None
and the pick is not confirmed: the offer itself is still sure.
"""

from collections import Counter

from src.state.equips import CONSUMABLE
from src.state.sequence import canonical_augment
from src.vision.augment_offers import on_card
from src.vision.item_offers import one_spelling

AFTER = 60           # frames (30 s) after the choice in which the item must show
BEFORE = 60          # frames before it: what he had is the most that two rows show (units get hidden)
LATER = 240          # frames (2 min) after it in which the components may still tell (a fight away hides his units)


def _own(r: dict) -> bool:
    return bool(r.get("home_board")) and r.get("bench_items") is not None


def _his_column(r: dict) -> bool:
    """Is the item column his: on his board, and in a fight on another one (the shop bar shows; it doesn't while scouting)."""
    return r.get("bench_items") is not None and bool(r.get("home_board") or r.get("shop_visible"))


def _parts(item: str, game) -> Counter:
    base = game.item_base(item)[0]
    return Counter((game.items.get(base) or {}).get("recipe") or [base])


def _by_components(cards: list[str], earlier: list[dict], later: list[dict], game) -> str | None:
    """
    The one offered item that makes up all he has more of, in components, column and units together, nothing being gone:
    items put together or onto units change nothing in that sum. Two looks in a row; a sum that is off (a unit hidden,
    loot that came in too) settles nothing. Consumables are left out.
    """
    def sum_of(r: dict) -> Counter:
        items = [*r["bench_items"], *_held(r)]
        return sum((_parts(x, game) for x in items if x and not CONSUMABLE.search(x)), Counter())

    read = [sum_of(r) for r in earlier if None not in r["bench_items"]]
    if not read:
        return None
    had, last = _most(read), None
    for r in later:
        if None in r["bench_items"]:
            continue
        now = sum_of(r)
        fits = [c for c in cards if _parts(c, game) == now - had] if not had - now else []
        one = fits[0] if len(fits) == 1 else None
        if one and one == last:
            return one
        last = one
    return None


def _held(r: dict) -> list[str]:
    return [x for u in (r.get("board") or []) + (r.get("bench") or []) for x in u.get("items") or [] if x]


def _most(counts) -> Counter:
    """As many of each item as two of them show (one can hold a misread); of a single one, what it shows."""
    counts = list(counts)
    if len(counts) < 2:
        return Counter(*counts)
    return +Counter({item: sorted(c[item] for c in counts)[-2] for item in set().union(*counts)})


def _changes(before: dict, now: dict, game) -> tuple:
    """(one spelling of an item, what the column has more of, what it has less of, what the units have now, had before)."""
    spelling = {n.lower(): n for n in one_spelling(game.items)}

    def one(item: str) -> str:                      # "Talisman Of Ascension" and "Talisman of Ascension" are one item
        return spelling.get(item.lower(), item)

    column = [Counter(one(x) for x in r["bench_items"] if x) for r in (before, now)]
    return one, column[1] - column[0], column[0] - column[1], *(Counter(map(one, _held(r))) for r in (now, before))


def _came_in(cards: list[str], before: dict, now: dict, game) -> str | None:
    """The one offered item the column has more of than `before`, and not off one of his units; None if none or several."""
    one, came, _, units, had = _changes(before, now, game)
    off = had - units if now.get("home_board") else Counter()
    found = [c for c in cards if came[one(c)] > off[one(c)]]
    return found[0] if len(found) == 1 else None


def _on_units(cards: list[str], earlier: list[dict], now: dict, game) -> str | None:
    """The one offered item his units have more of than what he put there from the column, whole or as part of another."""
    def broken(items: Counter) -> Counter:
        return sum((_parts(x, game) for x in items.elements()), Counter())

    one, _, used, units, _ = _changes(earlier[-1], now, game)
    held = [Counter(map(one, _held(r))) for r in earlier]
    found = [c for c in cards if (units - _most(held))[one(c)] > used[one(c)]]
    if not found:
        gained = broken(units) - _most(map(broken, held)) - broken(used)
        found = [c for c in cards if not _parts(c, game) - gained]
    return found[0] if len(found) == 1 else None


def _item_picks(rows: list[dict], offers: list[dict], game) -> list[dict]:
    out = []
    for i, offer in enumerate(offers):
        until = offers[i + 1]["first"] if i + 1 < len(offers) else float("inf")

        def cards_at(row):                              # a card a later choice offers too may be from that one
            later = {c for o in offers[i + 1:] if o["first"] <= row["frame"] for c in o["cards"]}
            return [c for c in offer["cards"] if c not in later]

        before = next((r for r in reversed(rows) if r["frame"] < offer["first"] and _own(r)), None)
        earlier = [r for r in rows if offer["first"] - BEFORE <= r["frame"] < offer["first"] and _own(r)] or [before]
        rest = [r for r in rows if offer["last"] < r["frame"] <= offer["last"] + LATER]
        after = [r for r in rest if r["frame"] <= offer["last"] + AFTER and _his_column(r)]
        name, at = None, after[0] if after else None
        if before is not None:
            # the surest first: what comes into the column, at the first look (he may use it at once)
            came = next(((r, n) for r in after if (n := _came_in(cards_at(r), before, r, game))), None)
            if came:
                at, name = came
            else:
                alone = [r for r in rest if _own(r) and r["frame"] < until]
                name = offer.get("gone") or _by_components(offer["cards"], earlier, alone, game)
            if not name:                                # units hidden before and read now seem to gain too: last
                home = [r for r in after if _own(r)]
                seen = [_on_units(cards_at(r), earlier, r, game) for r in home]
                k = next((k for k in range(len(seen) - 1) if seen[k] and seen[k] == seen[k + 1]), None)
                if k is not None:
                    name, at = seen[k], home[k]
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
