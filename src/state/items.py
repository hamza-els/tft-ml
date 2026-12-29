"""
Items on units over time (Hamza, 2026-11-24): what each unit holds, and the
item events the gameplay model needs (equip, combine, remove/reforge, sell).

An item can't come off a unit on its own. It leaves only by
  - a Magnetic Remover or a Reforger (the column's count of them is not
    read: a stack shows as one icon), or by selling the unit: either way the
    unit's items go back to the item column, so the column gains items on
    the same frames (a reforger returns other items than the unit had);
  - combining: a component on the unit and a second one dropped on it become
    a completed item (recipes from the set data).
So when a unit's reading drops an item and the column gains nothing around
that frame, the item was hidden or misread: it is kept on the unit
("items_kept"). Items are compared by base name (Radiant = base + flag).
Exempt: Thief's Gloves holders (their items change every round).

Units are followed from read frame to read frame: same spot and champion,
else the same champion (and star) somewhere else (moved). A unit that
stars up starts a new track (combining moves the copies' items together).

With hindsight (bring_back, 2026-12-29): an item missing on a unit for any time,
that nothing else gained when it went and nothing else lost when it was back,
was on the unit all along, its icon hidden or not found. Seen on kept pictures:
a Lee Sin with three items in plain view whose icons read as none for 280 rows.
"""

from collections import Counter, defaultdict

ITEM_COLUMN_WINDOW = 2      # read frames either side searched for the column gaining items
KEEP_MISSING_FRAMES = 3     # a kept item missing this many read frames in a row is gone after all
FREE_ITEM_HOLDERS = {"Thief's Gloves"}
COLUMN_ROOM = 8             # the column shows 10 items: with more than this in it, one that came off may not show
COLUMN_LAG = 6              # read frames in which an item that came off shows elsewhere, or one put on leaves it
SEEN_AROUND = 8             # readings of the item on the unit before and after together ...
SEEN_EACH = 3               # ... and on each side, unless it was gone for at most GONE_SHORT read frames
GONE_SHORT = 10
FLASH_SEEN = 3              # drop_flashes: single readings that show a misread item, at most ...
FLASH_LONG = 12             # ... on this many planning rows
FLASH_AROUND = 6            # planning rows before and after without it
UNSEEN_SHARE = 0.8          # share of the readings in between without another item in its place


def _pos(u: dict) -> tuple:
    return ("h", *u["hex"]) if "hex" in u else ("s", u["slot"])


def _column(rows: list[dict], read: list[int]) -> list[Counter]:
    """Item column per read frame, steadied: each item counted as in the middle of 3 readings."""
    raw = [Counter(x for x in rows[i].get("bench_items") or [] if x) for i in read]
    out = []
    for k in range(len(raw)):
        near = raw[max(0, k - 1):k + 2]
        names = set().union(*near)
        out.append(Counter({n: sorted(c[n] for c in near)[len(near) // 2] for n in names}))
        out[-1] = +out[-1]
    return out


def _follow(u: dict, units: list[dict]) -> dict:
    """The copy of a unit on the next read frame: on its spot, else the nearest one."""
    def far(v: dict) -> tuple:
        a, b = _pos(u), _pos(v)
        return a != b, a[0] != b[0], v.get("star") != u.get("star"), sum((x - y) ** 2 for x, y in zip(a[1:], b[1:]))
    return min(units, key=far)


def _looks(out: list[dict], rows: list[dict], read: list[int], base) -> tuple:
    """Per planning row: (its index, the column's items, the cleaned units by champion, the items single readings show per copy)."""
    plan = [i for i in read if rows[i].get("units_raw") is not None]
    # single readings: an item may lie in the column for one look only, before he puts it back on
    column = [Counter(base(x) for x in rows[i].get("bench_items") or [] if x) for i in plan]
    units = [defaultdict(list) for _ in plan]
    seen = [defaultdict(list) for _ in plan]                  # None: not told
    for k, i in enumerate(plan):
        for u in out[i]["board"] + out[i]["bench"]:
            units[k][u["name"]].append(u)
        for u in rows[i]["units_raw"]:
            if u.get("name") and u.get("items") is not None:
                seen[k][u["name"]].append([x and base(x) for x in u["items"]])
    return plan, column, units, seen


def bring_back(out: list[dict], rows: list[dict], read: list[int], game, stats: dict) -> None:
    """
    In place: items missing on a unit for a while put back on it, when they can't have been off. Not when anything else
    (column, other champions) gained the item as it went or lost it as it came back, when the column was too full to
    show it, when it was made into another item, or when the readings in between clearly show other items: then the
    readings before and after may be the wrong ones.
    """
    base = (lambda n: game.item_base(n)[0]) if game is not None else (lambda n: n)
    recipe = (lambda n: (game.items.get(n) or {}).get("recipe") or []) if game is not None else (lambda n: [])
    plan, column, units, seen = _looks(out, rows, read, base)

    def count(k: int, name: str, item: str) -> int:
        return sum(base(x) == item for u in units[k][name] for x in u["items"] or [] if x)

    for name in sorted({n for here in units for n in here}):
        at = [k for k in range(len(plan)) if units[k].get(name)]
        for item in sorted({base(x) for k in at for u in units[k][name] for x in u["items"] or [] if x}):
            runs: list[list[int]] = []                        # [copies of the item, first, last] of its count on this champion
            for k in at:
                n = count(k, name, item)
                if runs and runs[-1][0] == n:
                    runs[-1][2] = k
                else:
                    runs.append([n, k, k])
            if len(runs) < 3:
                continue
            else_ = [column[k][item] + sum(count(k, m, item) for m in units[k] if m != name) for k in range(len(plan))]
            j = 1
            while j < len(runs) - 1:
                a, b, d = runs[j - 1:j + 2]
                if a[0] > b[0] < d[0] and _was_there(name, item, a, b, d, at, units, seen, else_, column, base, recipe):
                    if _put_back(name, item, a, b, d, at, units, base, min(a[0], d[0]) - b[0]):
                        stats["items_brought_back"] += b[2] - b[1] + 1
                        runs[j - 1:j + 2] = [[min(a[0], d[0]), a[1], d[2]]]
                        j = max(1, j - 1)
                        continue
                j += 1


def _was_there(name, item, a, b, d, at, units, seen, else_, column, base, recipe) -> bool:
    gone = [k for k in at if b[1] <= k <= b[2]]
    if max(sum(c.values()) for c in column[a[2]:b[1] + COLUMN_LAG]) > COLUMN_ROOM:
        return False
    if max(else_[k] for k in range(b[1], min(b[2] + 1, b[1] + COLUMN_LAG))) > min(else_[max(0, a[2] - 2):a[2] + 1]):
        return False                                          # something else gained it as it went
    if max(else_[k] for k in range(max(b[1], d[1] - COLUMN_LAG), d[1])) > min(else_[d[1]:d[1] + 3]):
        return False                                          # something else lost it as it came back

    def on_him(ks) -> Counter:
        got: Counter = Counter()
        for k in ks:
            got |= Counter(base(x) for u in units[k][name] for x in u["items"] or [] if x)
        return got
    held, now = on_him((a[2], d[1])), on_him(gone)
    if FREE_ITEM_HOLDERS & (set(held) | set(now)) or any(item in recipe(x) for x in now - on_him((a[2],))):
        return False
    came = Counter()
    for c in column[b[1]:min(b[2] + 1, b[1] + COLUMN_LAG)]:
        came |= c
    if (held - now) & (came - column[a[2]]):
        return False                                          # his other items came off: this one is in the hand
    before, after = (sum(any(item in it for it in seen[k][name]) for k in at if r[1] <= k <= r[2]) for r in (a, d))
    if before + after < SEEN_AROUND or min(before, after) < (1 if len(gone) <= GONE_SHORT else SEEN_EACH):
        return False
    looks = [seen[k][name] for k in gone if seen[k][name]]
    nothing_else = sum(all(x is None or x in held for it in look for x in it) for look in looks)
    return nothing_else >= UNSEEN_SHARE * len(looks)


def drop_flashes(out: list[dict], rows: list[dict], read: list[int], game, stats: dict) -> None:
    """
    In place: an item a champion has for a moment only, on at most FLASH_SEEN single readings, that nothing (column,
    other champions) lost as it came or gained as it went, and that wasn't made into another one, is a misread icon:
    taken off again. The readings before and after must show him without it.
    """
    base = (lambda n: game.item_base(n)[0]) if game is not None else (lambda n: n)
    recipe = (lambda n: [base(x) for x in (game.items.get(n) or {}).get("recipe") or []]) if game is not None else (lambda n: [])
    plan, column, units, seen = _looks(out, rows, read, base)

    def on(k: int, name: str) -> Counter:
        return Counter(base(x) for u in units[k][name] for x in u["items"] or [] if x)

    def others(item: str, name: str, ks) -> list[int]:
        return [column[k][item] + sum(on(k, m)[item] for m in list(units[k]) if m != name) for k in ks]

    for name in sorted({n for here in units for n in here}):
        at = [k for k in range(len(plan)) if units[k].get(name)]
        held = {k: on(k, name) for k in at}
        if any(FREE_ITEM_HOLDERS & set(h) for h in held.values()):
            at = [k for k in at if not FREE_ITEM_HOLDERS & set(held[k])]
        for item in sorted({x for k in at for x in held[k]}):
            runs = []
            for n, k in enumerate(at):
                if runs and runs[-1][0] == held[k][item]:
                    runs[-1][2] = n
                else:
                    runs.append([held[k][item], n, n])
            for a, b, d in zip(runs, runs[1:], runs[2:]):
                if not a[0] < b[0] > d[0] or min(a[2] - a[1], d[2] - d[1]) + 1 < FLASH_AROUND:
                    continue
                here, before, after = at[b[1]:b[2] + 1], at[a[2] - FLASH_AROUND + 1:a[2] + 1], at[d[1]:d[1] + FLASH_AROUND]
                shown = lambda ks: sum(any(item in it for it in seen[k][name]) for k in ks)
                if shown(here) > FLASH_SEEN or shown(before) or shown(after) or len(here) > FLASH_LONG:
                    continue
                if min(sum(bool(seen[k][name]) for k in ks) for ks in (before, after)) < FLASH_AROUND // 2:
                    continue
                if len({len(units[k][name]) for k in (before[-1], *here, after[0])}) > 1:
                    continue                                  # another copy, with the item, came or went
                span = range(before[0], after[-1] + 1)
                if max(sum(column[k].values()) for k in span) > COLUMN_ROOM:
                    continue
                if any(max(others(x, name, range(before[0], here[0] + 1))) > min(others(x, name, range(here[0], here[0] + 4)))
                       for x in {item, *recipe(item)}):
                    continue                                  # it came from somewhere
                if max(others(item, name, range(here[-1], after[-1] + 1))) > min(others(item, name, range(max(here[0], here[-1] - 2), here[-1] + 1))):
                    continue                                  # it went somewhere
                if any(item in recipe(x) for x in held[after[0]] - held[before[-1]]):
                    continue
                for k in here:
                    over = held[k][item] - max(a[0], d[0])
                    for u in units[k][name]:
                        while over > 0 and any(x and base(x) == item for x in u["items"] or []):
                            items = list(u["items"])
                            items.remove(next(x for x in items if x and base(x) == item))
                            u["items"], over = items, over - 1
                stats["items_flashed"] += len(here)


def _put_back(name, item, a, b, d, at, units, base, n) -> bool:
    """The item onto the copy that held it, followed from before to after; False when it isn't the copy that holds it then."""
    def has(u: dict) -> list[str]:
        return [x for x in u["items"] or [] if x and base(x) == item]
    unit = max(units[a[2]][name], key=lambda u: len(has(u)))
    whole, way = has(unit)[0], []
    for k in (k for k in at if b[1] <= k <= d[1]):
        unit = _follow(unit, units[k][name])
        way.append(unit)
    if not has(way.pop()):
        return False
    for u in way:
        for _ in range(n):
            items = list(u["items"] or [])
            if None in items:
                items[items.index(None)] = whole
            elif len(items) < 3:
                items.append(whole)
            u["items"] = items
    return True


def track_items(out: list[dict], rows: list[dict], read: list[int], game, stats: dict) -> None:
    """
    In place: units' items in `out` (clean_units' per-row board/bench) kept or
    accepted as above, and out[i]["item_events"] on read rows:
    {"kind": equip | combine | removed | reforged | sold | lost, "name", "at", "items"};
    "lost": missing KEEP_MISSING_FRAMES read frames in a row with nothing back in the column
    (uncertain: by eye often a neighbour's items or a misread icon, not a removal).
    """
    base = (lambda n: game.item_base(n)[0]) if game is not None else (lambda n: n)
    recipe = (lambda n: (game.items.get(n) or {}).get("recipe") or []) if game is not None else (lambda n: [])
    components = {base(p) for v in game.items.values() for p in v.get("recipe") or []} if game is not None else set()
    col = _column(rows, read)

    def column_gain(k: int) -> Counter:
        before = col[max(0, k - ITEM_COLUMN_WINDOW)]
        gain = Counter()
        for j in range(k, min(len(col), k + ITEM_COLUMN_WINDOW + 1)):
            gain |= Counter({base(n): c for n, c in (col[j] - before).items()})
        return gain

    tracks: dict[int, dict] = {}          # id -> {"name", "star", "pos", "items"}
    prev: list[tuple[int, dict]] = []     # (track id, unit) on the previous read frame
    next_id = 0
    for k, i in enumerate(read):
        events = []
        units = out[i]["board"] + out[i]["bench"]
        assigned: dict[int, int] = {}     # index in units -> track id
        free_ids = {tid for tid, _ in prev}
        for n, u in enumerate(units):     # same spot, same champion and star
            tid = next((t for t, v in prev if t in free_ids and _pos(v) == _pos(u)
                        and v["name"] == u["name"] and v.get("star") == u.get("star")), None)
            if tid is not None:
                assigned[n] = tid
                free_ids.discard(tid)
        for n, u in enumerate(units):     # moved: the one copy of that champion and star that moved
            if n in assigned:
                continue
            same = lambda v: v["name"] == u["name"] and v.get("star") == u.get("star")
            olds = [t for t, v in prev if t in free_ids and same(v)]
            news = [m for m, v in enumerate(units) if m not in assigned and same(v)]
            if len(olds) == 1 and len(news) == 1:   # two copies moving: can't tell which is which
                assigned[n] = olds[0]
                free_ids.discard(olds[0])
        gain = column_gain(k)
        for tid in free_ids:              # gone: sold (its items back to the column) or moved off view
            t = tracks[tid]
            held = Counter(base(x) for x in t["items"])
            if held and not (held - gain):
                events.append({"kind": "sold", "name": t["name"], "at": list(t["pos"]), "items": t["items"]})
                stats["item_sold"] += 1
        cur = []
        for n, u in enumerate(units):
            items = [x for x in u.get("items") or [] if x]
            tid = assigned.get(n)
            if tid is None:
                tid, next_id = next_id, next_id + 1
                tracks[tid] = {"name": u["name"], "star": u.get("star"), "pos": _pos(u), "items": items}
                cur.append((tid, u))
                continue
            t = tracks[tid]
            before = t["items"]
            if FREE_ITEM_HOLDERS & {base(x) for x in before + items}:
                t.update(pos=_pos(u), items=items)
                cur.append((tid, u))
                continue
            lost = Counter(base(x) for x in before) - Counter(base(x) for x in items)
            got = Counter(base(x) for x in items) - Counter(base(x) for x in before)
            for x in list(got):           # a component on the unit + one dropped on it = completed item
                parts = recipe(x)
                if parts and any(lost[p] for p in parts):
                    for p in parts:
                        if lost[p]:
                            lost[p] -= 1
                    lost = +lost
                    events.append({"kind": "combine", "name": u["name"], "at": list(_pos(u)), "items": [x]})
                    stats["item_combine"] += 1
                    got[x] -= 1
            got = +got
            if lost:
                if not (lost - gain):
                    kind = "removed"
                elif sum(gain.values()) >= sum(lost.values()):
                    kind = "reforged"
                else:
                    kind = None
                if kind:
                    events.append({"kind": kind, "name": u["name"], "at": list(_pos(u)),
                                   "items": sorted(lost.elements())})
                    stats[f"item_{kind}"] += 1
                else:                     # nothing came back to the column: hidden or misread, kept
                    missing = t.setdefault("missing", Counter())
                    unread = sum(x is None for x in u.get("items") or [])
                    for x in lost:        # an icon there that can't be told is the item missing, but a component may be a new item now
                        if unread < sum(lost.values()) or x in components:
                            missing[x] += 1
                    gone = {x for x in lost if missing[x] >= KEEP_MISSING_FRAMES}
                    if gone:              # missing too long: it did come off (column reading missed it)
                        # "lost", not "removed": checked by eye, these are often a neighbour's
                        # items or a misread icon rather than a real removal
                        events.append({"kind": "lost", "name": u["name"], "at": list(_pos(u)),
                                       "items": sorted(gone)})
                        stats["item_lost"] += 1
                        # it was gone from the first row it was missing on, not only now
                        for x in gone:
                            for u0 in t.get("kept", {}).pop(x, []):
                                here = list(u0["items"])
                                here.remove(next(y for y in here if y and base(y) == x))
                                u0["items"] = here
                    keep, left = [], Counter({x: n for x, n in lost.items() if x not in gone})
                    for x in before:
                        if left[base(x)] > 0:
                            left[base(x)] -= 1
                            keep.append(x)
                    room = 3 - len(items)
                    if keep and room > 0:
                        u["items"] = items + keep[:room]
                        u["items_kept"] = True
                        stats["items_kept"] += min(room, len(keep))
                        for x in keep[:room]:
                            t.setdefault("kept", {}).setdefault(base(x), []).append(u)
                        items = u["items"]
            for x in [x for x in t.get("missing", {}) if x not in lost]:
                del t["missing"][x]
                t.get("kept", {}).pop(x, None)
            for x in got.elements():
                events.append({"kind": "equip", "name": u["name"], "at": list(_pos(u)), "items": [x]})
                stats["item_equip"] += 1
            t.update(pos=_pos(u), items=items)
            cur.append((tid, u))
        prev = cur
        if events:
            out[i]["item_events"] = events
