"""
The books of a game must balance: copies of a champion he had, plus what came, less what went, are the copies he has.
The action list is put together from gold, shop cards and unit changes, and each can count the same thing (a purchase seen
in the gold and again in the shop) or name the wrong unit for a sale. Here every champion's copies (in one-star copies) are
followed through the whole game: the course that fits the screens best with the fewest corrections to the list wins.

A correction keeps the gold right: a purchase is only struck out together with gold made up to pay for it, a sale takes over
the name of a unit of the same price that left. What stays unexplained is a `gain` or `vanished` with source "ledger".
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

WEIGHT = {1: 1, 2: 3, 3: 9, 4: 27}
COMES, GOES = ("buy", "gain"), ("sell", "vanished")
NEW = 5.0                       # a correction that brings or takes copies nobody saw come or go, in seconds of disagreeing screens
PAID = 2.5                      # ... when made-up gold of just its price came in (a sale) or it takes over a struck-out one's name
STRIKE = {"gain": 1.0, "vanished": 1.0, "loose": 1.5, "made_up": 1.5, "no_card": 0.5, "sold_back": 1.0, "proven": 12.0}
FIGHT = 0.3                     # ... and this much of it in a fight, where only the bench is read
LOOK = 2.0                      # a screen counts for as long as it stood, at most this many seconds
NEAR = 16                       # half seconds between a sale and the unit that really went
PAIR = 40                       # half seconds between a sale and a purchase of the same price that cancel out
LOOT = 40                       # half seconds after a PvE round in which its loot is still being sold


def looks(rows: list[dict], snaps: list) -> list[tuple[Counter, Counter, float, bool] | None]:
    """
    Per row (copies seen, copies of them only filled in by the cleaning, seconds it counts, something there unread), None where
    his units weren't in view. snaps: the unit sets the actions were read from (actions._derive), fights with the bench read too.
    """
    out = []
    for i, (r, snap) in enumerate(zip(rows, snaps)):
        if snap is None:
            out.append(None)
            continue
        stood = (rows[i + 1]["frame"] - r["frame"]) / 2 if i + 1 < len(rows) else 0.5
        have, filled = Counter(), Counter()
        for name, star, _ in snap:
            have[name] += WEIGHT.get(star, 1)
        units = (r.get("board") or []) + (r.get("bench") or [])
        for u in units if r.get("planning") else ():
            if u.get("filled") and have[u.get("name")]:
                filled[u["name"]] += WEIGHT.get(int(u.get("star") or 1), 1)
        out.append((have, filled, min(LOOK, max(0.25, stood)) * (1.0 if r.get("planning") else FIGHT),
                    any(u.get("name") == "_unknown" for u in units)))
    return out


def _pve(r: dict) -> bool:
    return r.get("stage") == 1 or r.get("round_num") == 7


def _weight(a: dict) -> int:
    return WEIGHT.get(int(a.get("star") or 1), 1) * (1 if a["kind"] in COMES else -1)


def course(seen: list, events: list[tuple[int, int, float]], new: dict[int, float] | None = None) -> tuple[list[int], list[int], list[tuple[int, int]]]:
    """
    seen: per row (fewest copies, most copies, seconds) or None; events: (row, change, cost of striking it out); new: row -> cost of a loss there.
    -> (copies per row, events struck out, corrections [(row, change)]) with the least cost.
    """
    at = defaultdict(list)
    for k, (i, d, c) in enumerate(events):
        at[i].append((k, d, c))
    top = max([s[1] for s in seen if s] + [0]) + sum(max(0, d) for _, d, _ in events) + 1
    top = min(top, 60)
    n = np.arange(top + 1)
    hi = next((s[1] for s in seen if s), 0)                             # what the first screen shows he may have bought before it
    cost = np.where(n <= hi, 0.0, NEW + 3.0)
    back = []
    for i, s in enumerate(seen):
        steps = []
        for k, d, c in at.get(i, ()):
            done = np.full(top + 1, np.inf)
            if d > 0:
                done[d:] = cost[:top + 1 - d]
            else:
                done[:top + 1 + d] = cost[-d:]
            struck = cost + c
            take = done <= struck
            steps.append(("event", k, d, take))
            cost = np.where(take, done, struck)
        if s is not None or at.get(i) or i in (new or {}):
            lose = (new or {}).get(i, NEW)
            m = int(cost.argmin())
            jump = cost[m] + np.where(n < m, lose, NEW) + 0.1 * np.abs(n - m)
            take = jump < cost
            if take.any():
                steps.append(("new", m, None, take))
                cost = np.where(take, jump, cost)
        if s is not None:
            off = np.maximum(s[0] - n, 0) + np.maximum(n - s[1], 0)
            cost = cost + s[2] * np.where(off == 0, 0.0, 1.0 + 0.05 * np.minimum(off, 6))
        back.append(steps)
    c = int(cost.argmin())
    path, struck, made = [0] * len(seen), [], []
    for i in range(len(seen) - 1, -1, -1):
        path[i] = c
        for what, k, d, take in reversed(back[i]):
            if what == "new":
                if take[c]:
                    made.append((i, c - k))
                    c = k
            elif take[c]:
                c -= d
            else:
                struck.append(k)
    return path, sorted(struck), made[::-1]


def balance(actions: list[dict], rows: list[dict], snaps: list, game, sell_value) -> tuple[list[dict], Counter]:
    """The actions with the books balanced (new dicts where changed), and what was corrected."""
    stats: Counter = Counter()
    row_of = {r["frame"]: i for i, r in enumerate(rows)}
    look = looks(rows, snaps)
    income = defaultdict(list)
    for a in actions:
        if a["kind"] == "income" and not a.get("source") and a.get("gold"):
            income[a.get("stretch")].append(a)
    left = {id(a): a["gold"] for x in income.values() for a in x}
    by = defaultdict(list)
    for a in actions:
        if a["kind"] in COMES + GOES and a.get("name") and a["frame"] in row_of:
            by[a["name"]].append(a)
    names = set(by) | {n for c in look if c for n in c[0]}

    unnamed = [a for a in actions if a["kind"] == "sell" and not a.get("name") and a.get("confirmed") and a.get("value") and a["frame"] in row_of]
    never = [a for a in actions if a["kind"] == "buy" and a.get("no_card")]

    def strike_cost(a: dict) -> float:
        if a["kind"] in ("gain", "vanished"):
            return STRIKE[a["kind"]]
        if a.get("no_card"):                                             # the shop never held its card
            return STRIKE["no_card"]
        if a["kind"] == "sell" and any(b.get("cost") == a.get("value") and abs(b["frame"] - a["frame"]) <= PAIR for b in never):
            return STRIKE["sold_back"]
        if a["kind"] == "buy" and any(left[id(x)] >= (a.get("cost") or 99) for x in income.get(a.get("stretch"), ())):
            return STRIKE["made_up"]
        return STRIKE["loose"] if not a.get("confirmed") else STRIKE["proven"] if a["kind"] == "buy" else 4.0

    struck, made = [], []
    for name in sorted(names):
        mine = by.get(name, [])
        events = [(row_of[a["frame"]], _weight(a), strike_cost(a)) for a in mine]
        price = {sell_value(game.cost(name), s) for s in (1, 2)}
        cheap = {row_of[x["frame"]]: PAID for xs in income.values() for x in xs if left[id(x)] in price and x["frame"] in row_of}
        cheap |= {row_of[x["frame"]]: PAID for x in unnamed if x["value"] in price}
        seen = [c and (max(0, c[0][name] - c[1][name]), c[0][name], c[2]) for c in look]
        _, out, new = course(seen, events, cheap)
        struck += [mine[k] for k in out]
        made += [{"name": name, "row": i, "change": d} for i, d in new]

    gone, add = set(), []
    for b in (b for b in struck if b.get("no_card") and b.get("confirmed")):                 # the gold closed between the two: neither happened
        a = min((a for a in struck if a["kind"] == "sell" and a.get("confirmed") and id(a) not in gone and a.get("value") == b.get("cost")
                 and abs(a["frame"] - b["frame"]) <= PAIR), key=lambda a: abs(a["frame"] - b["frame"]), default=None)
        if a is not None:
            gone |= {id(a), id(b)}
            stats["struck_pair"] += 1
    for a in (a for a in struck if id(a) not in gone):
        if a["kind"] in ("gain", "vanished", "buy") or not a.get("confirmed"):
            if a["kind"] == "buy" and a.get("confirmed"):
                x = next((x for x in income.get(a.get("stretch"), ()) if left[id(x)] >= (a.get("cost") or 99)), None)
                if x is None:
                    continue
                left[id(x)] -= a["cost"]
            gone.add(id(a))
            stats["struck_" + a["kind"]] += 1
    sales = [a for a in struck if a["kind"] == "sell" and id(a) not in gone]
    for m in made:
        f, name, d = rows[m["row"]]["frame"], m["name"], m["change"]
        before = rows[max(0, m["row"] - 1)]["frame"]
        for star in (3, 2, 1):
            while abs(d) >= WEIGHT[star]:
                w = WEIGHT[star] * (1 if d > 0 else -1)
                d -= w
                base = {"name": name, "star": star, "state_frame": before, "frame": f, "source": "ledger", "check": "ledger"}
                if w < 0:
                    v = sell_value(game.cost(name), star)
                    a = next((a for a in sorted(sales, key=lambda a: abs(a["frame"] - f)) if a.get("value") == v and abs(a["frame"] - f) <= NEAR), None)
                    if a is not None:                                    # that sale was this unit's
                        sales.remove(a)
                        gone.add(id(a))
                        add.append({**a, "name": name, "star": star, "from": None, "renamed": a["name"]})
                        stats["sell_renamed"] += 1
                        continue
                    a = min((a for a in unnamed if a["value"] == v and abs(a["frame"] - f) <= NEAR), key=lambda a: abs(a["frame"] - f), default=None)
                    if a is not None:                                    # a sale the sell panel proved without a name
                        unnamed.remove(a)
                        gone.add(id(a))
                        add.append({**a, "name": name, "star": star, "named": "books"})
                        stats["sell_named"] += 1
                        continue
                    x = next((x for xs in income.values() for x in xs if left[id(x)] == v and abs(x["frame"] - f) <= NEAR), None)
                    if x is not None:                                    # the gold taken for income was its price
                        left[id(x)] = 0
                        add.append({**base, "kind": "sell", "value": v, "from": None, "confirmed": True, "stretch": x.get("stretch"), "check": "linked"})
                        stats["sell_from_income"] += 1
                        continue
                    add.append({**base, "kind": "vanished", "from": None, "confirmed": True, "stretch": None})
                    stats["made_vanished"] += 1
                else:
                    add.append({**base, "kind": "gain", "to": None, "confirmed": True, "stretch": None})
                    stats["made_gain"] += 1
    for a in sales:                                                      # its own price came in, so he had it: what's missing is how it came
        i = row_of[a["frame"]]
        near = (next((snaps[k] for k in range(i - 1, -1, -1) if snaps[k] is not None), ()), next((s for s in snaps[i:] if s is not None), ()))
        if a.get("source") == "sell_panel" and int(a.get("star") or 1) == 1 and all(sum(u[:2] == (a["name"], 1) for u in s) >= 2 for s in near):
            gone.add(id(a))                                              # a third copy would have merged: something else was sold
            add.append({**a, "name": None, "star": None, "from": None, "not": a["name"]})
            stats["sell_misnamed"] += 1
            continue
        loot = any(_pve(r) for r in rows[max(0, i - 1):i + 1] + [r for r in rows[:i] if a["frame"] - r["frame"] <= LOOT])
        add.append({"kind": "gain", "name": a["name"], "star": a.get("star") or 1, "to": None, "state_frame": a["state_frame"], "frame": a["frame"],
                    "source": "loot" if loot else "ledger", "check": "ledger", "confirmed": True, "stretch": None})
        stats["loot" if loot else "made_gain"] += 1
    out, kept = [], {id(a) for x in by.values() for a in x} - {id(a) for a in struck}
    for a in actions:
        if id(a) in gone or left.get(id(a), 1) == 0:
            continue
        if id(a) in kept and not a.get("confirmed"):                     # the gold left it open, the screens before and after don't
            a = {**a, "confirmed": True, "check": "books"}
            stats["by_books"] += 1
        out.append({**a, "gold": left[id(a)]} if id(a) in left and left[id(a)] != a["gold"] else a)
    # what came is listed before what went on the same frame
    return sorted(out + add, key=lambda a: (a["frame"], a.get("source") not in ("loot", "ledger") or a["kind"] != "gain")), stats
