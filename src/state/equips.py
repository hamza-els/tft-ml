"""
Items put on units, as actions (Hamza, 2026-12-24): what left the item column against what the units hold after.

  equip     {"item": what was dropped, "name", "star", "to", "makes": the completed item it turned into, if any}
            name None: the item left the column for good and no unit shows it
  unequip   an item back in the column that the same champion no longer holds (Item Remover, Reforger)
  use_item  a consumable gone from the column (Remover, Reforger, Duplicator, ...)

How:
 1. The column counts on his own board only (scouting shows the other player's). An item in the hand is out of the
    column for a moment, so a set of items counts once two readings in a row show it.
 2. What a champion holds (all its copies together, so moves and star-ups change nothing) is compared from planning
    row to planning row, broken down into components: a unit with a Recurve Bow that shows Titan's Resolve got a
    Chain Vest. An item can only be completed on a unit, never in the column.
 3. Each gain is matched to what left the column between the last look without it and the first one with it (a fight
    can lie between: the column dates the drop). Matched = confirmed ("linked").
 4. A gain with nothing gone from the column: a unit that came with its item (carousel, loot), an item that was only
    out of sight, or, when it stays, an equip whose drop wasn't seen (unconfirmed).
"""

import re
from collections import Counter

from src.state.items import FREE_ITEM_HOLDERS
from src.state.units import sell_panel

SLACK = 8            # frames (4 s) a unit's icons and the column may be apart
LATE = 240           # frames (2 min) a unit's icons may stay out of sight after the drop, when no other unit took that item
GONE = 20            # frames (10 s) an item must stay out of the column to count as gone when no unit shows it
STAYS = 6            # planning rows a gain without a drop must last
UNREAD_RUN = 4       # rows after which a column with an unreadable slot counts (before: an item in the hand)
CONSUMABLE = re.compile(r"Remover|Reforger|Duplicator|Mirrored Persona|Masterwork|Bias Selector|Record Contract"
                        r"|Anvil|Chest|Loaded Dice|Salvager")


def _steady(rows: list[dict]) -> list[tuple[int, int, Counter]]:
    """The column's sets of items that lasted: [(first row, last row, items)] on his own board."""
    runs = []
    for i, r in enumerate(rows):
        if not r.get("home_board") or r.get("bench_items") is None:
            continue
        c = Counter(x or "?" for x in r["bench_items"])
        if runs and runs[-1][2] == c:
            runs[-1][1] = i
            runs[-1][3] += 1
        else:
            runs.append([i, i, c, 1])
    out = []
    for a, b, c, n in runs:
        if n < (UNREAD_RUN if c["?"] else 2):
            continue
        if out and out[-1][2] == c:
            out[-1] = (out[-1][0], b, c)
        else:
            out.append((a, b, c))
    return out


def _glimpses(rows: list[dict], column: list[tuple[int, int, Counter]]) -> list[dict]:
    """Drops of items the column showed for one reading only: in no lasting set around it."""
    own = [i for i, r in enumerate(rows) if r.get("home_board") and r.get("bench_items") is not None]
    out = []
    for i, j in zip(own, own[1:]):
        around = [c for a, b, c in column if a <= i <= b] or (
            [c for a, b, c in column if b < i][-1:] + [c for a, b, c in column if a > i][:1])
        for x in (Counter(x for x in rows[i]["bench_items"] if x) - Counter(x for x in rows[j]["bench_items"] if x)).elements():
            if not any(c[x] for c in around):
                out.append({"item": x, "before": i, "row": j, "had": 1, "glimpse": True})
    return out


def _held(rows: list[dict]) -> dict[str, list[tuple[int, int, Counter | None]]]:
    """Per champion what its copies hold together, [(first row, last row, items; None = not there)], lasting 2+ rows."""
    read = [i for i, r in enumerate(rows) if r.get("home_board") and r.get("planning") and not sell_panel(r)]
    per_row = []
    for i in read:
        now: dict[str, Counter] = {}
        for u in rows[i]["board"] + rows[i]["bench"]:
            now.setdefault(u["name"], Counter()).update(x for x in u.get("items") or [] if x)
        per_row.append(now)
    out = {}
    for name in {n for now in per_row for n in now}:
        runs = []
        for i, now in zip(read, per_row):
            c = now.get(name)
            if runs and runs[-1][2] == c:
                runs[-1][1], runs[-1][3] = i, runs[-1][3] + 1
            else:
                runs.append([i, i, c, 1])
        kept = []
        for a, b, c, n in runs:
            if n < 2:
                continue
            if kept and kept[-1][2] == c:
                kept[-1] = (kept[-1][0], b, c)
            else:
                kept.append((a, b, c))
        out[name] = kept
    return out


def _subset(need: Counter, pool: list[dict], parts) -> list[dict]:
    """The drops of the pool that make up `need` exactly, else as much of it as they can (in the pool's order)."""
    best: list[dict] = []
    size = lambda chosen: sum(sum(parts(d["item"]).values()) for d in chosen)

    def go(k: int, left: Counter, chosen: list[dict]):
        nonlocal best
        if size(chosen) > size(best):
            best = list(chosen)
        if not left or k == len(pool) or size(best) == sum(need.values()):
            return
        p = parts(pool[k]["item"])
        if not (p - left):
            go(k + 1, left - p, chosen + [pool[k]])
        go(k + 1, left, chosen)

    go(0, need, [])
    return best


def equip_actions(rows: list[dict], game) -> tuple[list[dict], Counter]:
    """One game's cleaned rows (frame order) -> (equip / unequip / use_item actions in order, stats)."""
    stats = Counter()

    def parts(item: str) -> Counter:           # a Radiant item counts as its normal one: the shine is easily missed
        item = game.item_base(item)[0]
        return Counter((game.items.get(item) or {}).get("recipe") or [item])

    def flat(items: Counter | None) -> Counter:
        return sum((parts(x) for x in (items or Counter()).elements()), Counter())

    frame = lambda i: rows[i]["frame"]
    column = _steady(rows)
    drops, backs = [], []
    pandora = {i for i, r in enumerate(rows) if any((x or "").startswith("Pandora's Items") for x in r.get("augments") or [])}
    round_of = lambda i: (rows[i].get("stage"), rows[i].get("round_num"))
    for (_, b0, old), (a1, _, new) in zip(column, column[1:]):
        off, came = old - new, new - old
        for x in off.elements():                   # as many of its kind came in the same moment: changed into those
            kind = lambda y: len(list(parts(y).elements()))
            drops.append({"item": x, "before": b0, "row": a1, "had": old[x], "swap": (
                b0 in pandora and round_of(b0) != round_of(a1)) or sum(
                n for y, n in off.items() if kind(y) == kind(x)) <= sum(n for y, n in came.items() if kind(y) == kind(x))})
        for x in (new - old).elements():
            backs.append({"item": x, "before": b0, "row": a1})
    drops = [d for d in drops if d["item"] != "?"] + _glimpses(rows, column)

    changes = []                                   # what each champion gained: name, rows around it, items
    offs = []
    for name, runs in _held(rows).items():
        ever, here = Counter(), None               # items it was seen with before; its last set while there
        for k, (a, b, items) in enumerate(runs):
            if items is None:
                continue
            old = here if here is not None else (runs[k - 1][1] if k else None, Counter())
            new_unit = here is None or (k and runs[k - 1][2] is None)
            free = [{game.item_base(x)[0] for x in c} & FREE_ITEM_HOLDERS for c in (old[1], items)]
            if free[1] and not free[0]:            # Thief's Gloves went on: the items beside them are the gloves'
                items = Counter(sorted(free[1])[:1])
            if k and not free[0]:
                gain = flat(items) - flat(old[1])
                if gain:
                    changes.append({"name": name, "since": old[0], "row": a, "last": b, "gain": gain, "items": items,
                                    "old": old[1], "new_unit": new_unit, "ever": Counter(ever),
                                    "runs": runs[k:], "taken": []})
                off = old[1] - items
                if off and not new_unit and not gain:
                    offs.append({"name": name, "since": old[0], "row": a, "off": off})
            ever |= flat(items)
            here = (b, items)
    changes.sort(key=lambda c: c["row"])

    def near(d: dict, c: dict) -> bool:
        return frame(d["row"]) >= frame(c["since"]) - SLACK and frame(d["before"]) <= frame(c["row"]) + SLACK

    # gains the drops explain completely come first, then partly, then long after the drop
    def back_again(d: dict) -> bool:
        """Whether the item was only out of the column for a moment (in the hand)."""
        return any(c[d["item"]] >= d["had"] for a, b, c in column if a >= d["row"] and frame(a) <= frame(d["row"]) + GONE)

    for whole, late in ((True, False), (False, False), (True, True)):
        for c in changes:
            need = c["gain"] - flat(Counter(d["item"] for d in c["taken"]))
            if not need:
                continue
            shown = {game.item_base(x)[0] for x in c["items"]}
            pool = [d for d in drops if "by" not in d and near(d, c)]
            if late:                               # a drop no unit showed, and no other gain it could be
                pool = [d for d in drops if "by" not in d and not d.get("glimpse") and not d["swap"] and not back_again(d)
                        and 0 <= frame(c["row"]) - frame(d["row"]) <= LATE]
            pool.sort(key=lambda d: (game.item_base(d["item"])[0] not in shown, bool(d.get("glimpse")),
                                     abs(d["row"] - c["row"])))
            hit = _subset(need, pool, parts)
            if hit and (not whole or sum(len(list(parts(d["item"]).elements())) for d in hit) == sum(need.values())):
                for d in hit:
                    d["by"] = c
                c["taken"] += hit

    def unit(name: str, i: int, items: Counter) -> dict:
        same = [u for u in rows[i]["board"] + rows[i]["bench"] if u["name"] == name]
        u = max(same, key=lambda u: sum((Counter(u.get("items") or []) & items).values()))
        return {"name": None if name == "_unknown" else name, "star": u.get("star"), "to": ["h", *u["hex"]] if "hex" in u else ["s", u["slot"]]}

    out = []
    for c in changes:
        made = c["items"] - c["old"]
        who = unit(c["name"], c["row"], made)
        on = Counter(c["old"])
        for d in sorted(c["taken"], key=lambda d: d["row"]):
            e = {"kind": "equip", "item": d["item"], **who, "_row": d["row"], "state_frame": frame(d["before"]),
                 "frame": frame(d["row"]), "unit_frame": frame(c["row"]), "confirmed": True, "check": "linked"}
            on[d["item"]] += 1
            done = next((x for x in made if len(parts(x)) + (max(parts(x).values()) > 1) > 1 and parts(x)[d["item"]]
                         and not (parts(x) - on)), None)
            if done:
                e["makes"] = done
                on -= parts(done)
                made[done] -= 1
                made = +made
            out.append(e)
            stats["equip_linked"] += 1
        left = c["gain"] - flat(Counter(d["item"] for d in c["taken"]))
        if not left:
            continue
        if c["new_unit"]:
            stats["came_with_items"] += 1
            continue
        left -= c["ever"]                          # held before: it was only out of sight
        lasting = sum(1 for a, b, x in c["runs"] if x is not None and not (left - flat(x)) for i in range(a, b + 1)
                      if rows[i].get("planning") and rows[i].get("home_board"))
        if not left or lasting < STAYS:
            continue
        items = [x for x in made if not (parts(x) - left)]
        for x in items:
            left -= parts(x)
        for x in items + list(left.elements()):
            out.append({"kind": "equip", "item": x, **who, "_row": c["row"], "state_frame": frame(c["since"]),
                        "frame": frame(c["row"]), "confirmed": False, "check": "no_drop"})
            stats["equip_unseen"] += 1

    for o in offs:
        hit = [b for b in backs if o["off"][b["item"]] and "by" not in b and near(b, o)]
        for b in hit[:sum(o["off"].values())]:
            b["by"] = o
            who = unit(o["name"], o["since"], o["off"])
            out.append({"kind": "unequip", "item": b["item"], "name": who["name"], "star": who["star"], "from": who["to"],
                        "_row": b["row"], "state_frame": frame(b["before"]), "frame": frame(b["row"]),
                        "confirmed": True, "check": "linked"})
            stats["unequip_linked"] += 1

    for d in drops:
        if "by" in d or d.get("glimpse") or back_again(d):
            continue
        if frame(max(b for a, b, c in column if a >= d["row"])) - frame(d["row"]) < GONE:
            continue
        if d["swap"]:
            stats["changed_by_itself"] += 1
            continue
        used = bool(CONSUMABLE.search(d["item"]))
        out.append({"kind": "use_item" if used else "equip", "item": d["item"], "name": None, "_row": d["row"],
                    "state_frame": frame(d["before"]), "frame": frame(d["row"]), "confirmed": used,
                    "check": "linked" if used else "no_unit"})
        stats["used_up" if used else "equip_nameless"] += 1
    out.sort(key=lambda e: e["_row"])
    for e in out:
        e.pop("_row")
    return out, stats
