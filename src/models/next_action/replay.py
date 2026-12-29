"""
His rounds, put on the simulator: his_rounds() takes a game apart, replay() does what he did, compare() says whether the
result is what stood there. Where it isn't, an action was misread, a rule is missing, or something came in that nobody saw.

A round begins with the first row of it that shows his own board in planning: before, the stored board can be a round old.
It goes on through the fight: leads_on() says whether what he did leads to the start of the next one (Hamza, 2026-12-28).
"""

from __future__ import annotations

from collections import Counter

from src.models.next_action.simulator import REROLL, XP_BUY, XP_NEEDED, Round, World
from src.models.next_action.windows import CARD_GONE, key
from src.state.actions import _not_units, put_right, sell_value
from src.state.economy import xp_cost
from src.state.units import sell_panel

ORDER = ("give", "sell", "buy", "to_board", "to_bench", "equip", "pick", "buy_xp", "reroll")      # tried in this order when one frame holds several
PURSE = ("buy", "sell", "reroll", "buy_xp", "income")
WAIT = 12                                                  # half seconds something that isn't possible yet waits for what makes it possible
LATE = 0.25                                                # half seconds: after a round's last frame, before the next one's first
ROUND_XP = 2                                               # every new round
CREDIT = 1000                                              # a sale's gold can be read after what it paid for


def _outside(a: dict) -> list[dict]:
    """What an action that isn't one of the model's choices did."""
    kind, name = a["kind"], a.get("name")
    if kind == "income":
        return [] if a.get("source") == "round" else [{"gold": a["gold"]}]
    if kind == "sell" and name is None:
        return [{"gold": a.get("value") or 0}]
    if kind == "gain" and name:
        return [{"unit": (name, int(a.get("star") or 1))}]
    if kind == "vanished" and name:
        return [{"gone": (name, int(a.get("star") or 1), *(["board"] if (a.get("from") or "s")[0] == "h" else []))}]
    if kind == "equip" and a.get("item") and name:                     # a choice's or loot's item, never in the column
        return [{"on": (a["item"], name)}]
    if kind == "unequip" and a.get("item") and name:
        return [{"lost" if a.get("via") == "reforged" else "off": (a["item"], name)}]
    if kind == "use_item" and a.get("item"):
        return [{"take_item": a["item"]}]
    return []


def _shop(rows: list[dict]) -> list | None:
    """
    A shop's cards (name, price) per slot, each from the first row that shows it. A row with two or more other names is
    another shop (the round before's was still there): only what comes from there on counts.
    """
    cards: list = [None] * 5
    for r in rows:
        prices = r.get("shop_prices") or [None] * 5
        if sum(bool(n and c and n != c[0]) for n, c in zip(r.get("shop_slots") or [], cards)) >= 2:
            cards = [None] * 5
        for i, name in enumerate((r.get("shop_slots") or [])[:5]):
            if name and cards[i] is None:
                cards[i] = (name, prices[i])
    return cards if any(cards) else None


def _with_cards(acts: list[dict], turns: list, shops: list) -> list[dict]:
    """
    The actions with every purchase in the shop its card was in: one read just after a reroll belongs to the shop before;
    a card no row showed is put into its shop.
    """
    out = []
    for a in acts:
        if a["kind"] == "buy" and a.get("name"):
            k = sum(t < a["frame"] for t in turns)

            def there(i: int) -> int:
                bought = sum(b["kind"] == "buy" and b.get("name") == a["name"] and sum(t < b["frame"] for t in turns) == i for b in out)
                return sum(c is not None and c[0] == a["name"] for c in shops[i] or []) - bought
            if there(k) <= 0:
                if k and a["frame"] - turns[k - 1] <= CARD_GONE and there(k - 1) > 0:
                    a = {**a, "frame": turns[k - 1]}
                else:
                    shops[k] = shops[k] or [None] * 5
                    free = [i for i, c in enumerate(shops[k]) if c is None]
                    if not free:                                           # over a card he leaves, never over one he buys
                        his = {b.get("name") for b in acts if b["kind"] == "buy" and sum(t < b["frame"] for t in turns) == k}
                        free = [i for i, c in enumerate(shops[k]) if c[0] not in his]
                    slot = a.get("slot")
                    if free:
                        shops[k][slot if slot in free else free[0]] = (a["name"], a.get("cost"))
        out.append(a)
    return sorted(out, key=lambda a: a["frame"])


def _purse(rows: list[dict], acts: list[dict], start: dict) -> dict:
    """Gold, level and XP on the last row before he first spends or earns: at an augment choice the first row still has the round before's."""
    spent = next((a["frame"] for a in acts if a["kind"] in PURSE and a.get("source") != "round"), float("inf"))
    r = next((r for r in reversed(rows) if start["frame"] <= r["frame"] < spent and r.get("gold") is not None), start)
    return {k: r.get(k) for k in ("gold", "level", "xp_current", "xp_needed")}


STOOD = 4                       # half seconds: a picture that stood this long needs no second one to agree


def _same_units(a: dict, b: dict) -> bool:
    """The same units with the same items on them."""
    return _units(a["board"] + a["bench"]) == _units(b["board"] + b["bench"]) and _items(a) == _items(b)


def his_rounds(rows: list[dict], actions: list[dict], game) -> list[dict]:
    """
    Per round he can be followed in: {"round", "start": the row it begins with, "last": the last row that shows his board
    in planning, "end": the round's last frame, "steps": what happened, "world": what the simulator can't know,
    "next": the row the next round begins with, None when that isn't the round right after, "between": what happened from "end" to there, as gifts}.
    """
    out, now, by = [], None, {}
    as_read = {r["frame"]: r for r in rows}
    for r in put_right(rows, actions):
        if r.get("stage") and r.get("round_num"):
            now = (int(r["stage"]), int(r["round_num"]))
        by.setdefault(now, []).append(r)
    followed = []
    for rd, mine in by.items():
        seen = [r for r in mine if r.get("planning") and r.get("home_board") and r.get("gold") is not None]
        if rd is None or not seen:
            continue
        seen = [r for r in seen if not sell_panel(r)] or seen                      # a unit in his hand stands nowhere
        seen = [r for r in seen if not r.get("choice")] or seen                    # the augment cards cover his units
        after = {id(r): q["frame"] for r, q in zip(mine, mine[1:])}
        sure = [r for k, r in enumerate(seen) if after.get(id(r), 0) - r["frame"] >= STOOD
                or any(_same_units(r, q) for q in seen[max(0, k - 1):k] + seen[k + 1:k + 2])] or seen
        followed.append((rd, mine, sure[0], sure[-1]))
    actions = _dated(actions, [(mine[-1]["frame"], start["frame"]) for _, mine, start, _ in followed])
    for rd, mine, start, last in followed:
        end = mine[-1]["frame"]
        start = _without_phantoms(start, actions)
        if out and _right_after(out[-1]["round"], rd):
            start = _agreeing(out[-1], start, mine, actions, game, as_read.get(start["frame"]))
        out.append(_with_early(rd, mine, start, last, actions, game, out[-1] if out and _right_after(out[-1]["round"], rd) else None))
    for a, b in zip(out, [*out[1:], None]):
        after = b is not None and _right_after(a["round"], b["round"])
        a["next"] = {**b["start"], "not_his": a["last"]["not_his"]} if after else None
        a["between"] = _between(a, b["start"], actions) if after else []
    return out


def _put_together(rd: tuple, mine: list[dict], start: dict, last: dict, actions: list[dict], game, purse: dict | None = None) -> dict:
    """One round from a start: what his_rounds() gives, without the next round. purse: the start's gold, level and XP where they are known."""
    end = mine[-1]["frame"]
    acts = sorted((a for a in actions if (a.get("confirmed") or a.get("check") == "no_drop") and start["frame"] < a["frame"] <= end + LATE),
                  key=lambda a: a["frame"])
    if purse is None:
        start = _with_icons(start, mine, [a for a in actions if a["kind"] in ("equip", "unequip") and a["frame"] <= end + LATE])
    turns = [a["frame"] for a in acts if a["kind"] == "reroll"]
    before = [a for a in actions if a.get("confirmed") and mine[0]["frame"] <= a["frame"] <= start["frame"]]
    since = max([a["frame"] for a in before if a["kind"] == "reroll"], default=mine[0]["frame"])
    edges = [since, *turns, float("inf")]
    shops = [_shop([r for r in mine if a <= r["frame"] < b]) for a, b in zip(edges, edges[1:])]
    for a in before:
        if a["kind"] == "buy" and a["frame"] > since and shops[0]:
            i = next((i for i, c in enumerate(shops[0]) if c and c[0] == a.get("name")), None)
            if i is not None:
                shops[0][i] = None
    acts = _with_cards(acts, turns, shops)
    first = [*(shops[0] or []), *[None] * 5][:5]
    start = {**start, **(purse or _purse(mine, acts, start)), "shop_slots": [c and c[0] for c in first], "shop_prices": [c and c[1] for c in first],
             "free_rerolls": sum(a["kind"] == "reroll" and bool(a.get("free")) for a in acts)}
    steps, choices = [], []
    for a in acts:
        shop, k = sum(t < a["frame"] for t in turns), key(a) if a.get("confirmed") else None
        if k:
            if a.get("from_unit"):
                steps.append({"frame": a["frame"], "shop": shop, "give": {"off": (a["item"], a["from_unit"])}})
            if k[0] == "sell" and (a.get("from") or "s")[0] == "h" and _both_places(mine, a):
                steps.append({"frame": a["frame"], "shop": shop, "key": ("to_bench", *k[1:]), "added": True})      # that copy, not the one on the bench
            steps.append({"frame": a["frame"], "shop": shop, "key": k})
            if k[0] == "pick":
                choices.append(list(a.get("options") or [k[1]]))
        else:
            steps += [{"frame": a["frame"], "shop": shop, "give": g} for g in _outside(a)]
    got = {"round": rd, "start": start, "last": {**last, "not_his": sorted(_not_units(game))}, "end": end, "steps": steps, "world": World(shops=shops, choices=choices)}
    found: list = []
    _, missed = replay(got, game, until=float("inf"), found=found)
    if any(s.get("added") and s["key"] in missed for s in steps):                                     # he had taken it there himself
        steps[:] = [s for s in steps if not (s.get("added") and s["key"] in missed)]
        found.clear()
        replay(got, game, until=float("inf"), found=found)
    got["steps"] = sorted(steps + found, key=lambda s: s["frame"])
    for s in got["steps"]:
        if "give" in s:
            got["world"].outside.setdefault(s["shop"], []).append(s["give"])
    return got


def _with_early(rd: tuple, mine: list[dict], start: dict, last: dict, actions: list[dict], game, before: dict | None = None) -> dict:
    """
    The round from before what he did ahead of his board's first sure picture (Hamza, 2026-12-29): often he buys in the round's first second,
    and the shop shows it. The picture is taken back action by action; of the starts whose actions lead to the picture again the earliest counts.
    before: the round before; where it ends in another start that leads to the picture as well, that one is right (which copy, whose item).
    """
    got = _put_together(rd, mine, start, last, actions, game)
    seen, not_his = got["start"], got["last"]["not_his"]
    near = sorted((a for a in actions if (a.get("confirmed") or a.get("check") == "no_drop") and mine[0]["frame"] <= a["frame"] <= seen["frame"] + STOOD
                   and (key(a) or _outside(a))), key=lambda a: a["frame"])
    merged = [a for a in actions if a["kind"] == "star_up" and mine[0]["frame"] <= a["frame"] <= seen["frame"] + STOOD]
    if not any(key(a) and a["frame"] <= seen["frame"] for a in near):
        return got
    for until in sorted({seen["frame"], *(a["frame"] for a in near if a["frame"] > seen["frame"])}):       # a move can be dated just after the picture that shows it
        early, row, starts = [a for a in near if a["frame"] <= until], seen, []
        for i in reversed(range(len(early))):
            row = _taken_back(row, early[i], game, merged)
            if row is None:
                break
            if (i == 0 or early[i - 1]["frame"] < early[i]["frame"]) and any(key(a) for a in early[i:] if a["frame"] == early[i]["frame"]):
                starts.append({**row, "frame": early[i]["frame"] - LATE})
        for first in reversed(starts):
            for begins in ([_as_ended(before, first, actions, game)] if before else []) + [first]:
                if begins is None or begins["frame"] >= seen["frame"]:
                    continue
                sooner = _put_together(rd, mine, begins, last, actions, game, purse={k: first[k] for k in ("gold", "level", "xp_current", "xp_needed")})
                r, missed = replay(sooner, game, until=until)
                c = compare(r.row, {**seen, "not_his": not_his})
                if not missed and c["board"] and c["units"] and c["items"] and c["level"]:
                    return {**sooner, "start": {**sooner["start"], "gold": _gold_shown(mine, begins, early)}}
    return got


def _gold_shown(rows: list[dict], start: dict, early: list[dict]) -> int:
    """The gold a start taken back has, if the screen showed it before; else (a win or an augment paid some) what it showed ahead of his first step."""
    first = min((a for a in early if a["frame"] > start["frame"]), key=lambda a: a["frame"])
    shown = [(r["frame"], r["gold"]) for r in rows if r["frame"] < first["frame"] and r.get("gold") is not None]
    if not shown or start["gold"] in {g for _, g in shown}:
        return start["gold"]
    return next((g for f, g in reversed(shown) if f <= first["state_frame"]), shown[0][1])


def _as_ended(before: dict, start: dict, actions: list[dict], game) -> dict | None:
    """The start with the units and items the round before ends with, None when they are the same. What stands in both keeps its place."""
    end = _played_on(before, _between(before, start, actions), game)
    c = compare(end, {**start, "not_his": before["last"]["not_his"]})
    if c["board"] and c["units"] and c["items"]:
        return None
    out, left = {**start, "bench_items": list(end["bench_items"])}, {k: list(start.get(k) or []) for k in ("board", "bench")}
    for k in ("board", "bench"):
        out[k] = []
        for u in end[k]:
            same = next((v for v in left[k] if v["name"] == u["name"] and int(v.get("star") or 1) == int(u.get("star") or 1)), None)
            if same is not None:
                left[k].remove(same)
            out[k].append({**(same or u), "items": list(u["items"])})
    return out


def _at(row: dict, name: str, star: int, pos: list | None) -> dict | None:
    """The copy at a place as the actions name it (["h", row, col] / ["s", slot])."""
    return next((u for u in row["board"] + row["bench"] if pos and u["name"] == name and int(u.get("star") or 1) == star
                 and (["h", *u["hex"]] if u.get("hex") else ["s", u.get("slot")]) == list(pos)), None)


def _taken_back(row: dict, a: dict, game, merged: list = ()) -> dict | None:
    """The row as it was before an action, None when it doesn't show what the action did. merged: the star-ups read, for where the copies stood."""
    row = {**row, **{k: [{**u, "items": list(u.get("items") or [])} for u in row.get(k) or []] for k in ("board", "bench")},
           "bench_items": list(row.get("bench_items") or []), "augments": list(row.get("augments") or []), "gold": row.get("gold") or 0}
    star = int(a.get("star") or 1)

    def add(name: str, star: int, where: str, items=()) -> None:
        row[where].append({"name": name, "star": star, "items": list(items), "hex" if where == "board" else "slot": None, "p": 1.0})

    def take(name: str, star: int, first: str, only: bool = False) -> dict | None:
        """A copy away, the one without items first; where three have merged they stand apart again."""
        for where in (first,) if only else (first, "board" if first == "bench" else "bench"):
            u = min((u for u in row[where] if u["name"] == name and int(u.get("star") or 1) == star), key=lambda u: len(u["items"]), default=None)
            if u is not None:
                row[where] = [v for v in row[where] if v is not u]
                return u
        up = next((m for m in merged if m["name"] == name and int(m.get("star") or 2) == star + 1), {})
        made = None if only or star >= 3 else _at(row, name, star + 1, up.get("to")) or take(name, star + 1, "board")
        if made is None:
            return None
        for where in ("board", "bench"):
            row[where] = [v for v in row[where] if v is not made]
        stood = (["board" if q[0] == "h" else "bench" for q in up.get("from") or []] or ["board" if made.get("hex") else "bench"]) + ["bench"]
        for i, where in enumerate(sorted(stood[:2], reverse=True)):
            add(name, star, where, [] if i else made["items"])
        return {**made, "star": star, "items": []}

    def take_off(item: str, name: str) -> bool:
        """The item off a holder; of one it was made into, the other component stays."""
        about = [n for n, i in game.items.items() if item in (i.get("recipe") or ())]
        for u in row["board"] + row["bench"]:
            if u["name"] == name:
                gloves = GLOVES in u["items"]                       # the other two are dealt
                held = [GLOVES] if gloves else u["items"]
                made = next((i for i in held if i == item), None) or next((i for i in held if i in about), None)
                if made:
                    if gloves:
                        u["items"] = [GLOVES]
                    u["items"].remove(made)
                    if made != item:
                        left = list(game.items[made]["recipe"])
                        left.remove(item)
                        u["items"] += left
                    return True
        return False

    def put_on(item: str, name: str) -> bool:
        u = next((u for u in row["board"] + row["bench"] if u["name"] == name), None)
        if u is not None:
            u["items"].append(item)
        return u is not None

    def out_of_column(item: str) -> bool:
        there = item in row["bench_items"]
        if there:
            row["bench_items"].remove(item)
        return there
    k = key(a) if a.get("confirmed") else None
    if k is None:
        for what, v in (p for g in _outside(a) for p in g.items()):
            if what == "gold":
                row["gold"] = max(0, row["gold"] - v)
            elif what == "unit" and take(*v, "bench") is None:
                return None
            elif what == "gone":
                add(*v[:2], v[2] if len(v) > 2 else "bench")
            elif what == "on" and not take_off(*v):
                return None
            elif what in ("off", "lost") and not (put_on(*v) and (what == "lost" or out_of_column(v[0]))):
                return None
            elif what == "take_item":
                row["bench_items"].append(v)
        return row
    kind = k[0]
    if kind == "buy":
        if take(k[1], star, "bench") is None:
            return None
        row["gold"] += a.get("cost") or game.cost(k[1])
    elif kind == "sell":
        add(k[1], k[2], "board" if (a.get("from") or "s")[0] == "h" else "bench")
        row["gold"] = max(0, row["gold"] - sell_value(game.cost(k[1]), k[2]))
    elif kind in ("to_board", "to_bench"):
        old, new = ("bench", "board") if kind == "to_board" else ("board", "bench")
        u = take(k[1], k[2], new, only=True)
        if u is None:
            return None
        add(k[1], k[2], old, u["items"])
    elif kind == "equip":
        if not take_off(k[1], k[2]) or a.get("from_unit") and not put_on(k[1], a["from_unit"]):
            return None
        if not a.get("from_unit"):
            row["bench_items"].append(k[1])
    elif kind == "buy_xp":
        level, now = int(row.get("level") or 1), int(row.get("xp_current") or 0) - XP_BUY
        while now < 0 and level > 1:
            level -= 1
            now += XP_NEEDED[level]
        row.update(level=level, xp_current=max(0, now), xp_needed=XP_NEEDED.get(level, 0), gold=row["gold"] + xp_cost(row["augments"]))
    elif kind == "reroll":
        row["gold"] += 0 if a.get("free") else REROLL
    elif kind == "pick":
        same = next((i for i in row["augments"] if i == k[1]), None) or next((i for i in row["augments"] if i and game.augment_base(i) == game.augment_base(k[1])), None)
        if a["kind"] == "pick_augment" and same:
            row["augments"].remove(same)
        elif not out_of_column(k[1]) and any(k[1] in u["items"] for u in row["board"] + row["bench"]):
            return None                                     # nowhere at all: the picture was taken before it came
    return row


CHANGES = ("buy", "sell", "gain", "vanished", "star_up", "to_board", "to_bench", "equip", "unequip")


def _agreeing(before: dict, start: dict, rows: list[dict], actions: list[dict], game, as_read: dict | None = None) -> dict:
    """
    The start as another picture shows it that stood and was taken before he changed anything, when the round before leads to that one
    and not to the first: for a moment after a fight some units or icons aren't drawn, or a unit is that isn't there (2026-12-29).
    as_read: the start before it was put right; it counts when only that one fits.
    """
    ends = _played_on(before, _between(before, start, actions), game)
    def agrees(r: dict) -> int:                             # 2: units and items, 1: units
        c = compare(ends, {**r, "not_his": before["last"]["not_his"]})
        return (c["board"] and c["units"]) * (1 + c["items"])
    as_is = agrees(start)
    if as_is == 2:
        return start
    if as_read and agrees(as_read) > as_is:
        return {**start, "board": as_read.get("board") or [], "bench": as_read.get("bench") or []}
    first = min((a["frame"] for a in actions if a["kind"] in CHANGES and a["frame"] > start["frame"]), default=float("inf"))
    own = [r for r in rows if start["frame"] < r["frame"] < first and r.get("planning") and r.get("home_board") and not sell_panel(r) and not r.get("choice")]
    after = {id(r): q["frame"] for r, q in zip(rows, rows[1:])}
    fits = [r for k, r in enumerate(own) if agrees(r) > as_is and (min(after.get(id(r), 0), first) - r["frame"] >= STOOD or any(_same_units(r, q) for q in own[max(0, k - 1):k] + own[k + 1:k + 2]))]
    if not fits:
        return start
    r = max(fits, key=agrees)                               # the first of the best
    return {**start, "board": r.get("board") or [], "bench": r.get("bench") or []}


def _between(rnd: dict, start: dict, actions: list[dict]) -> list[dict]:
    """What happened from a round's end to the next one's start, as gifts."""
    return [g for x in sorted(actions, key=lambda x: x["frame"]) if rnd["end"] + LATE < x["frame"] <= start["frame"] for g in _as_gifts(x)]


def _played_on(rnd: dict, between: list[dict], game) -> dict:
    """The row his round ends with when it is played to its end and what came between is added."""
    r, _ = replay(rnd, game, until=float("inf"))
    gifts = [{"xp": ROUND_XP}, *between]
    while True:                                             # what isn't possible yet waits for the others
        left = [g for g in gifts if not (r.do(g["do"]) if "do" in g else r.give(g))]
        if len(left) in (0, len(gifts)):
            return r.row
        gifts = left


def _without_phantoms(row: dict, actions: list[dict]) -> dict:
    """The row without copies that were drawn but never there (actions.phantoms)."""
    for a in actions:
        if a["kind"] == "phantom" and a["frame"] <= row["frame"] < a["until"]:
            for k in ("board", "bench"):
                us = row.get(k) or []
                i = next((i for i, u in enumerate(us) if u["name"] == a["name"] and int(u.get("star") or 1) == a["star"]
                          and (["h", *u["hex"]] if "hex" in u else ["s", u.get("slot")]) == list(a["from"])), None)
                if i is not None:
                    row = {**row, k: us[:i] + us[i + 1:]}
                    break
    return row


def _right_after(a: tuple, b: tuple) -> bool:
    return tuple(b) in ((a[0], a[1] + 1), (a[0] + 1, 1))


def _dated(actions: list[dict], rounds: list[tuple[float, float]]) -> list[dict]:
    """
    Items put on (or taken off) count from when the unit shows it: they leave the column when he picks them up. Those of a fight show only in the
    next planning; they count for the fight's round when the next round's start already shows them. rounds: (last frame, start frame) of each.
    """
    out = []
    for a in actions:
        if a["kind"] in ("equip", "unequip") and a.get("unit_frame"):
            frame = a["unit_frame"]
            for (end, _), (_, start) in zip(rounds, [*rounds[1:], (0, float("inf"))]):
                if a["frame"] <= end < frame <= start:
                    frame = end + LATE
                    break
            a = {**a, "frame": frame}
        out.append(a)
    return out


def _as_gifts(a: dict) -> list[dict]:
    """An action between two rounds, as something that comes to every end alike: it is the new round's, made before its first sure picture."""
    k = key(a) if a.get("confirmed") else None
    if not k:
        return _outside(a) if a.get("confirmed") or a.get("check") == "no_drop" else []
    if k[0] == "sell":
        return [{"gone": (*k[1:], *(["board"] if (a.get("from") or "s")[0] == "h" else []))}]
    return {"buy": [{"unit": (k[-1], 1)}], "equip": [{"on": k[1:]}], "buy_xp": [{"xp": 4}], "to_board": [{"do": k}], "to_bench": [{"do": k}]}.get(k[0], [])


def _with_icons(start: dict, rows: list[dict], item_steps: list[dict]) -> dict:
    """Icons that couldn't be read on the first picture, named from the nearest one that shows the unit's items whole."""
    def named(u: dict) -> dict:
        have = Counter(i for i in u.get("items") or [] if i)
        if sum(have.values()) == len(u.get("items") or []):
            return u
        for r in sorted(rows, key=lambda r: abs(r["frame"] - start["frame"])):
            a, b = sorted((r["frame"], start["frame"]))
            if any(s.get("name") in (u["name"], None) and a - 4 <= s["frame"] <= b + 4 for s in item_steps):
                break
            for v in (r.get("board") or []) + (r.get("bench") or []) if r.get("planning") and r.get("home_board") else []:
                its = v.get("items") or []
                if v["name"] == u["name"] and len(its) == len(u["items"]) and all(its) and not have - Counter(its):
                    return {**u, "items": list(its)}
        return u
    return {**start, **{k: [named(u) for u in start.get(k) or []] for k in ("board", "bench")}}


def _both_places(rows: list[dict], sale: dict) -> bool:
    """Whether copies of the unit sold stood on the board and on the bench at once in the 5 s before the sale."""
    return any(all(any(u["name"] == sale["name"] and int(u.get("star") or 1) == int(sale.get("star") or 1) for u in r.get(k) or [])
                   for k in ("board", "bench"))
               for r in rows if sale["frame"] - 10 <= r["frame"] < sale["frame"] and r.get("planning") and r.get("home_board"))


def _told(step: dict) -> tuple:
    return step.get("key") or ("give", step["give"])


def replay(rnd: dict, game, until: float | None = None, found: list | None = None) -> tuple[Round, list]:
    """
    His round done again up to a frame (rnd["last"] by default), and his actions that weren't possible.
    found: gets the items he put on or used up without having them; they are handed out then.
    """
    until = rnd["last"]["frame"] if until is None else until
    r = Round(rnd["start"], game, World(shops=rnd["world"].shops, choices=rnd["world"].choices))
    r.row["gold"] += CREDIT
    missed, waiting, steps = [], [], [s for s in rnd["steps"] if s["frame"] <= until]
    for frame in sorted({s["frame"] for s in steps}):
        missed += [_told(s) for s in waiting if frame - s["frame"] > WAIT]
        left = sorted([s for s in waiting if frame - s["frame"] <= WAIT] + [s for s in steps if s["frame"] == frame],
                      key=lambda s: ORDER.index("give" if "give" in s else s["key"][0]))
        while left:
            done = next((s for s in left if (r.give(s["give"]) if "give" in s else r.do(s["key"]))), None)
            if done is None and found is not None:
                k = next((s for s in left if s.get("key", ("",))[0] == "equip" and s["key"][1] not in r.row["bench_items"] and r.owns(s["key"][2])), None)
                if k:
                    found.append({"frame": k["frame"], "shop": k["shop"], "give": {"item": k["key"][1]}})
                    r.give(found[-1]["give"])
                    continue
                k = next((s for s in left if "take_item" in s.get("give", ())), None)      # used up before any picture showed it in the column
                if k:
                    found.append({"frame": k["frame"], "shop": k["shop"], "give": {"item": k["give"]["take_item"]}})
                    r.give(found[-1]["give"])
                    continue
            if done is None:
                break
            left.remove(done)
        waiting = left
    missed += [_told(s) for s in waiting]
    r.row["gold"] -= CREDIT
    return r, missed


def leads_on(rnd: dict, game) -> dict | None:
    """Whether his round, played to its end with what came between, gives the next round's start: board, units, items, level. None without a next one."""
    if rnd["next"] is None:
        return None
    got = compare(_played_on(rnd, rnd["between"], game), rnd["next"])
    return {k: got[k] for k in ("board", "units", "items", "level")}


def _units(units, skip=()) -> Counter:
    return Counter((u["name"], int(u.get("star") or 1)) for u in units or [] if u.get("name") and u["name"] not in skip)


GLOVES = "Thief's Gloves"       # deals its holder two other items every round


def _items(row: dict) -> Counter:
    """(item, holder); a Radiant item as its normal one, the shine is easily missed; of Thief's Gloves the gloves alone."""
    return Counter((i.removeprefix("Radiant "), u["name"]) for u in (row.get("board") or []) + (row.get("bench") or [])
                   for i in ([GLOVES] if GLOVES in (u.get("items") or []) else u.get("items") or []) if i)


def _unread(row: dict) -> Counter:
    """Icons that couldn't be read, per champion."""
    return Counter(u["name"] for u in (row.get("board") or []) + (row.get("bench") or [])
                   if GLOVES not in (u.get("items") or []) for i in u.get("items") or [] if not i)


def _same_items(a: dict, b: dict) -> bool:
    """An icon that couldn't be read can be any item."""
    x, y = _items(a), _items(b)
    more, less = Counter(n for _, n in (x - y).elements()), Counter(n for _, n in (y - x).elements())
    return not more - _unread(b) and not less - _unread(a)


def compare(row: dict, real: dict) -> dict:
    """What agrees: the board, all units with their stars, the items on them, the level; and the gold too much (+) or too little."""
    skip = real.get("not_his") or ()
    return {"board": _units(row["board"], skip) == _units(real["board"], skip),
            "units": _units(row["board"] + row["bench"], skip) == _units((real.get("board") or []) + (real.get("bench") or []), skip),
            "items": _same_items(row, real),
            "gold": None if real.get("gold") is None else row["gold"] - real["gold"],
            "level": real.get("level") is None or int(row["level"]) == int(real["level"])}
