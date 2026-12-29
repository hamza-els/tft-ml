"""
Items put on units, as actions (Hamza, 2026-12-24): what left the item column against what the units hold after.

  equip     {"item": what was dropped, "name", "star", "to", "makes": the completed item it turned into, if any}
            name None: the item left the column for good and no unit shows it
  unequip   an item back in the column that the same champion no longer holds (Item Remover, Reforger)
  combine   {"item": the completed item, "of": the two components}: put together in the column
  use_item  a consumable gone from the column (Remover, Reforger, Duplicator, a Charm, ...)

"via" marks the rarer ways ("round trip", "seen once", "unread icon", "unread slot", "combined unseen", "sold unit"; "from_unit": straight from
another unit).
Of an unequip: "removed" = back in the column, "reforged" = gone for good (a Reforger gave another item, Gwen's Scissors its components).
"check" says what an equip rests on: "linked" (confirmed), "no_drop" (a unit has it, nothing was seen leaving the column),
"no_unit" (it left, no unit shows it), "no_look" (it left, and his board was not seen any more: a game's last fight).

How:
 1. The column is his own on his board and on away fights (the shop bar shows); while scouting it is the other player's.
    An item in the hand is out of the column for a moment, so a set of items counts once two readings in a row show it.
    A menu over the screen (Team Planner) darkens the column: everything "gone" at once is no reading.
    A look at another player that passed as his own board: the column is afterwards exactly what it was (_without_other_players).
 2. Two components gone and their item in the column right after: combined there. Never seen there, but known by the rules: a unit that still has
    its loose component beside the new item can't have got the two one by one, the first would have joined it (_combined_unseen).
 3. What a champion holds (all its copies together, so moves and star-ups change nothing; clones once) is compared from
    planning row to planning row, broken down into components: a unit with a Recurve Bow that shows Titan's Resolve got a
    Chain Vest.
 4. Each gain is matched to what left the column between the last look without it and the first one with it (a fight
    can lie between: the column dates the drop). Matched = confirmed ("linked").
 5. Drops left over: the units hold as many copies after as were dropped, so all of them came off and went on again
    ("round trip", the sets before and after can be the same); a unit shows the item on one row only (reforged at once);
    a unit has one unreadable icon more.
 6. Gains left over: a unit that came with its item (carousel, loot), an item that was only out of sight, one that
    another unit lost for good ("from_unit"; "sold unit" when that one is gone; not when the column showed it or a Reforger took it), a unit read under another name for a moment (no more of the item on the
    board than before: nothing was put on), an unreadable slot that came and went in the column ("nameless"). What then
    still stays on the unit is an equip whose drop wasn't seen (unconfirmed).
 7. What a unit lost and the column got came off it, except components that went into what it holds now. What the column never showed counts only
    with a Reforger at work, or when another of the unit's items lay there, or the two components of one of them while Gwen's Scissors were at work.
"""

import re
from collections import Counter
from itertools import combinations, permutations

from src.state.items import FREE_ITEM_HOLDERS
from src.state.units import sell_panel

SLACK = 8            # frames (4 s) a unit's icons and the column may be apart
LAG = 2.5            # frames an item can still be read in the column when the unit shows it
STALE = 24           # frames (12 s) icons can still be read on a unit after its items came off
LATE = 240           # frames (2 min) a unit's icons may stay out of sight after the drop, when no other unit took that item
GONE = 20            # frames (10 s) an item must stay out of the column to count as gone when no unit shows it
STAYS = 6            # planning rows a gain without a drop must last
UNREAD_RUN = 4       # rows after which a column with an unreadable slot counts (before: an item in the hand)
COMBINE = 24         # frames (12 s) between a component leaving the column and the combined item lying there
HOVER = 4            # planning rows an item in the hand can seem to be on the unit under it
MOVE = 40            # frames (20 s) between an item leaving one unit and showing on another
AWAY = 120           # frames (1 min) a look at another player can last
LOOK_GAP = 10        # frames without a planning row: a fight (or a long look away) lies between
LOOKS = 12           # planning rows after (before) a moment in which the board must be seen the same twice
CONSUMABLE = re.compile(r"Remover|Reforger|Duplicator|Mirrored Persona|Masterwork|Bias Selector|Record Contract"
                        r"|Anvil|Chest|Loaded Dice|Salvager|Scissors|Charm$")
TAKES_OFF = re.compile("Reforger|Remover")
CUTS = re.compile("Scissors")            # Gwen's: every item of a unit falls into its components
HORN = "Bard's Horn of the Traveler"     # lies in the column while Bard is on the board without it, and leaves with him


def _his_column(r: dict) -> bool:
    return r.get("bench_items") is not None and bool(r.get("home_board") or r.get("shop_visible"))


def _steady(rows: list[dict]) -> list[tuple[int, int, Counter]]:
    """The column's sets of items that lasted: [(first row, last row, items)]."""
    runs, covered = [], False
    for i, r in enumerate(rows):
        if not _his_column(r):
            continue
        c = Counter(x or "?" for x in r["bench_items"])
        if not c and runs:                         # one item leaves at a time: more than one per second is a covered column
            n = sum(runs[-1][2].values())
            covered = covered or n >= 2 and n > (r["frame"] - rows[runs[-1][1]]["frame"]) / 2
            if covered:
                continue
        covered = False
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
    return _without_other_players(out, rows)


def _without_other_players(runs: list[tuple[int, int, Counter]], rows: list[dict]) -> list[tuple[int, int, Counter]]:
    """
    Without the sets seen while he looked at another player in a fight and the frame passed as his own board: no shop bar, two or more of his
    items gone and others there, and within AWAY frames his column is again exactly what it was.
    """
    def other(k: int, c: Counter, was: Counter) -> bool:
        a, b, _ = runs[k]
        return sum((was - c).values()) >= 2 and bool(c - was) and not any(rows[i].get("shop_visible") or rows[i].get("planning") for i in range(a, b + 1))

    out, k = [], 0
    while k < len(runs):
        if out and other(k, runs[k][2], out[-1][2]):
            e = k + 1
            while e < len(runs) and other(e, runs[e][2], out[-1][2]):
                e += 1
            if e < len(runs) and runs[e][2] == out[-1][2] and rows[runs[e][0]]["frame"] - rows[out[-1][1]]["frame"] <= AWAY:
                out[-1] = (out[-1][0], runs[e][1], out[-1][2])
                k = e + 1
                continue
        out.append(runs[k])
        k += 1
    return out


def _glimpses(rows: list[dict], column: list[tuple[int, int, Counter]]) -> list[dict]:
    """Drops of items the column showed for one reading only: in no lasting set around it."""
    own = [i for i, r in enumerate(rows) if _his_column(r)]
    out = []
    for i, j in zip(own, own[1:]):
        around = [c for a, b, c in column if a <= i <= b] or (
            [c for a, b, c in column if b < i][-1:] + [c for a, b, c in column if a > i][:1])
        for x in (Counter(x for x in rows[i]["bench_items"] if x) - Counter(x for x in rows[j]["bench_items"] if x)).elements():
            if not any(c[x] >= rows[i]["bench_items"].count(x) for c in around):
                out.append({"item": x, "before": i, "row": j, "had": 1, "swap": False, "glimpse": True})
    return out


def _nameless(rows: list[dict]) -> list[dict]:
    """Extra slots with an unreadable icon that came and went, every other item being there before and after."""
    own = [i for i, r in enumerate(rows) if _his_column(r)]
    out, k = [], 0
    while k < len(own):
        e = k
        while e < len(own) and None in rows[own[e]]["bench_items"]:
            e += 1
        if 0 < k < e < len(own):
            before, after = rows[own[k - 1]]["bench_items"], rows[own[e]]["bench_items"]
            most = max(len(rows[i]["bench_items"]) for i in own[k:e])
            if Counter(before) == Counter(after) and most > len(before):
                out.append({"before": own[e - 1], "row": own[e]})
        k = e + 1
    return out


def _held(rows: list[dict], looks: list[int], cloned) -> dict[str, list[tuple[int, int, Counter | None]]]:
    """Per champion what its copies hold together, [(first row, last row, items; None = not there)], lasting 2+ looks.
    "?" is an icon that could not be read."""
    per_row = [_by_name(rows[i], cloned) for i in looks]
    out = {}
    for name in dict.fromkeys(n for now in per_row for n in now):
        runs = []
        for i, now in zip(looks, per_row):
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


def _by_name(row: dict, cloned) -> dict[str, Counter]:
    """Champion -> the items of its copies together; a champion's own clones wear what it wears."""
    out: dict[str, Counter] = {}
    for u in row["board"] + row["bench"]:
        c = Counter(x or "?" for x in u.get("items") or [])
        if FREE_ITEM_HOLDERS & set(c):             # what lies beside Thief's Gloves the gloves have made
            c = Counter(sorted(FREE_ITEM_HOLDERS & set(c))[:1])
        had = out.get(u["name"], Counter())
        out[u["name"]] = had | c if u["name"] in cloned else had + c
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
    """One game's cleaned rows (frame order) -> (equip / unequip / combine / use_item actions in order, stats)."""
    return _Equips(rows, game).run()


class _Equips:
    """One game. A drop gets "by" once it is explained; a gain keeps the drops that explain it in "taken"."""

    def __init__(self, rows: list[dict], game):
        self.rows, self.game = rows, game
        self.stats, self.out = Counter(), []
        self.looks = [i for i, r in enumerate(rows) if r.get("home_board") and r.get("planning") and not sell_panel(r)]
        self.column = _steady(rows)
        self.drops, self.backs = self._column_changes()
        self.gains, self.offs, self.losses, self.unread = self._unit_changes()
        self.combined: list[tuple[dict, list[dict]]] = []

    # --- items -------------------------------------------------------------------------------------------------------

    def base(self, item: str) -> str:              # a Radiant item counts as its normal one: the shine is easily missed
        return self.game.item_base(item)[0]

    def bases(self, items: Counter) -> Counter:
        return Counter(self.base(x) for x in items.elements() if x != "?")

    def parts(self, item: str) -> Counter:
        item = self.base(item)
        return Counter((self.game.items.get(item) or {}).get("recipe") or [item])

    def flat(self, items: Counter) -> Counter:
        return sum((self.parts(x) for x in items.elements() if x != "?"), Counter())

    def frame(self, i: int) -> float:
        return self.rows[i]["frame"]

    def holding(self, i: int) -> dict[str, Counter]:
        return {n: self.bases(c) for n, c in _by_name(self.rows[i], self.game.cloned).items()}

    # --- what changed ------------------------------------------------------------------------------------------------

    def _column_changes(self) -> tuple[list[dict], list[dict]]:
        rows, drops, backs = self.rows, [], []
        pandora = {i for i, r in enumerate(rows) if any((x or "").startswith("Pandora's Items") for x in r.get("augments") or [])}
        round_of = lambda i: (rows[i].get("stage"), rows[i].get("round_num"))
        size = lambda x: 0 if CONSUMABLE.search(x) else sum(self.parts(x).values())
        for k, ((_, b0, old), (a1, _, new)) in enumerate(zip(self.column, self.column[1:])):
            off, came = old - new, new - old
            if k + 2 < len(self.column) and not came and round_of(b0) != round_of(self.column[k + 2][0]):      # all of it changes with the round (Pandora)
                a2, _, then = self.column[k + 2]
                sizes = lambda c: Counter(size(x) for x in c.elements())
                came = then - new if self.frame(a2) - self.frame(a1) <= SLACK / 2 and sum(off.values()) > 1 and sizes(off) == sizes(then - new) else came
            for x in off.elements():               # as many of its kind came in the same moment: changed into those
                swap = b0 in pandora and round_of(b0) != round_of(a1) or sum(
                    n for y, n in off.items() if size(y) == size(x)) <= sum(n for y, n in came.items() if size(y) == size(x))
                drops.append({"item": x, "before": b0, "row": a1, "had": old[x], "swap": swap})
            backs += [{"item": x, "before": b0, "row": a1} for x in (new - old).elements() if x != "?"]
        return [d for d in drops if d["item"] != "?"] + _glimpses(rows, self.column), backs

    def _unit_changes(self):
        gains, offs, losses, unread = [], [], [], []
        for name, runs in _held(self.rows, self.looks, self.game.cloned).items():
            ever, here, came = Counter(), None, None     # items it was seen with; its last set while there; since when it is there
            for k, (a, b, items) in enumerate(runs):
                if items is None:
                    if here:
                        losses += [{"name": name, "item": x, "since": here[0], "row": a} for x in self.bases(here[1]).elements()]
                    continue
                old = here if here is not None else (runs[k - 1][1] if k else None, Counter())
                new_unit = here is None or (k and runs[k - 1][2] is None)
                if new_unit and k:
                    came = a
                free = [set(self.bases(c)) & FREE_ITEM_HOLDERS for c in (old[1], items)]
                if free[1] and not free[0]:        # Thief's Gloves went on: the items beside them are the gloves'
                    items = Counter(sorted(free[1])[:1])
                gloves_off = bool(free[0]) and not items
                if gloves_off:                     # the gloves themselves came off; the items they had made are gone
                    old = (old[0], Counter(x for x in old[1] if self.base(x) in free[0]))
                if k and (gloves_off or not free[0]):
                    made, lost = self.bases(items) - self.bases(old[1]), self.bases(old[1]) - self.bases(items)
                    if old[1]["?"] and sum(items.values()) <= sum(old[1].values()):
                        made = Counter()           # an icon that could not be read before
                    # a component gone from it went into what was made; a whole item gone was taken off
                    gain = self.flat(made) - Counter({x: n for x, n in lost.items() if sum(self.parts(x).values()) == 1}) if made else Counter()
                    if gain:
                        gains.append({"name": name, "since": self._since(old, a), "row": a, "gain": gain, "items": items, "old": old[1],
                                      "new_unit": new_unit, "came": came, "ever": ever.copy(), "runs": runs[k:], "taken": []})
                    elif items["?"] > old[1]["?"] and not lost:
                        unread.append({"name": name, "since": old[0], "row": a, "left": items["?"] - old[1]["?"]})
                    losses += [{"name": name, "item": x, "since": old[0], "row": a} for x in lost.elements()]
                    fewer = self.bases(old[1]) - self.bases(items)
                    off = Counter({x: n for x, n in (old[1] - items).items() if x == "?" or fewer[self.base(x)]})      # not Radiant read as normal
                    if off and (not new_unit or self._out_of_sight(name, old[0], a)):
                        offs.append({"name": name, "since": old[0], "row": a, "off": off, "old": old[1], "items": items})
                built = sum((self.parts(x) for x in (self.bases(items) - self.bases(old[1])).elements() if sum(self.parts(x).values()) > 1), Counter())
                for x in self.bases(old[1]) - self.bases(items):
                    if built[x]:                   # part of an item now: one like it that shows later is another one
                        ever[x] = 0
                ever |= self.bases(items)
                here = (b, items)
        return sorted(gains, key=lambda c: c["row"]), offs, losses, unread

    def _out_of_sight(self, name: str, i: int, j: int) -> bool:
        """Whether the copy he had on row i is the one on row j, not read for a moment: a copy sold with its items had more stars than one bought since."""
        best = [max((u.get("star") or 0 for u in self.rows[k]["board"] + self.rows[k]["bench"] if u["name"] == name), default=0) for k in (i, j)]
        return self.frame(j) - self.frame(i) <= SLACK and best[1] >= best[0]

    def _since(self, old: tuple, row: int) -> int:
        """The last look without the gain. In the first seconds after a fight the icons aren't drawn yet: then the last one before it."""
        if old[1]:
            return old[0]
        at = self.looks.index(row)
        for i, j in zip(self.looks[at - 1::-1], self.looks[at:0:-1]):
            if self.frame(j) - self.frame(i) > LOOK_GAP:
                return min(old[0], i) if self.frame(row) - self.frame(j) <= SLACK else old[0]
        return old[0]

    # --- conditions --------------------------------------------------------------------------------------------------

    def near(self, d: dict, c: dict) -> bool:
        return self.frame(d["row"]) >= self.frame(c["since"]) - SLACK and self.frame(d["before"]) <= self.frame(c["row"]) + SLACK

    def back_again(self, d: dict) -> bool:
        """Whether the item was only out of the column for a moment (in the hand)."""
        return any(c[d["item"]] >= d["had"] for a, b, c in self.column if a >= d["row"] and self.frame(a) <= self.frame(d["row"]) + GONE)

    def open(self, glimpses: bool = True) -> list[dict]:
        return [d for d in self.drops if "by" not in d and not d["swap"] and (glimpses or not d.get("glimpse"))]

    def left(self, c: dict) -> Counter:
        return c["gain"] - self.flat(Counter(d["item"] for d in c["taken"]))

    def lasts(self, c: dict, left: Counter) -> bool:
        """Whether the champion holds as much of it for a while (a unit in the hand is drawn twice for a moment)."""
        full = self.flat(c["items"])
        first = [x for a, b, x in c["runs"][:LOOKS] if x is not None for i in self.looks if a <= i <= b][:LOOKS]
        return sum(all(self.flat(x)[k] >= full[k] for k in left) for x in first) >= STAYS

    def after(self, i: int) -> list[int]:
        return [j for j in self.looks if j >= i and self.frame(j) <= self.frame(i) + LATE]

    def _where(self, i: int, name: str, item: str, inside: bool = False) -> list | None:
        """Where the champion's copies with the item (inside: or one made of it) stand; None: the champion isn't there."""
        us = [u for u in self.rows[i]["board"] + self.rows[i]["bench"] if u["name"] == name]
        return [u.get("hex") or [u.get("slot")] for u in us if any(x and (self.base(x) == item or inside and self.parts(x)[item]) for x in u.get("items") or [])] if us else None

    def _copies(self, i: int, name: str) -> int:
        return sum(u["name"] == name for u in self.rows[i]["board"] + self.rows[i]["bench"])

    def _moved(self, item: str, l: dict, c: dict, inside: bool = False) -> str | None:
        """
        Whether the item left the one unit for good and stays on the other: "unit", or "sold" when the one is gone altogether. A unit fewer of the
        one name and the item in the same place, or no copy of the other name before: one unit read under two names.
        """
        at = max(c["row"], l["row"])
        after = [i for k, i in enumerate(self.after(at)) if k < LOOKS or self.frame(i) <= self.frame(at) + MOVE][:MOVE]
        to = [w for i in after if (w := self._where(i, c["name"], item, inside)) is not None]
        fro = [w for i in after if (w := self._where(i, l["name"], item, inside)) is not None]
        if len(to) < STAYS or sum(map(bool, to)) < 0.8 * len(to) or any(fro):
            return None
        there = [i for i in after if self._where(i, l["name"], item) is not None]
        if len(there) < 2 and (there or self._copies(l["since"], c["name"]) < self._copies(c["row"], c["name"])):
            return None
        was, now = self._where(l["since"], l["name"], item) or [], next(w for w in to if w)
        if (not there or self._copies(there[0], l["name"]) < self._copies(l["since"], l["name"])) and any(w in was for w in now):
            return None
        return "unit" if there else "sold"

    # --- steps -------------------------------------------------------------------------------------------------------

    def run(self) -> tuple[list[dict], Counter]:
        self._combine()
        self._match()
        self._undo_combines()
        self._hovers()
        for c in self.gains:
            self._emit_gain(c)
        self._emit_offs()
        self._round_trips()
        self._seen_once()
        self._unread_icons()
        for back, hit in self.combined:
            self.out.append({"kind": "combine", "item": back["item"], "of": [d["item"] for d in hit], "name": None, "_row": back["row"],
                             "state_frame": min(self.frame(d["before"]) for d in hit), "frame": self.frame(back["row"]),
                             "confirmed": True, "check": "linked"})
            self.stats["combined"] += 1
        self._emit_open_drops()
        self.out.sort(key=lambda e: (e["_row"], e["kind"] != "combine"))
        for e in self.out:
            e.pop("_row")
        return self.out, self.stats

    def _combine(self):
        once = [{"item": d["item"], "row": d["before"]} for d in self.drops if d.get("glimpse")]
        for back in sorted(self.backs + once, key=lambda b: b["row"]):
            recipe, at = self.parts(back["item"]), self.frame(back["row"])
            pool = sorted((d for d in self.drops if "by" not in d and d["before"] < back["row"]
                           and self.frame(d["row"]) >= at - COMBINE), key=lambda d: -d["row"])
            hit = []
            for x in recipe.elements():
                hit += [d for d in pool if d["item"] == x and not any(d is h for h in hit)][:1]
            if len(hit) == sum(recipe.values()) == 2 and self._in_place(back, hit) is not False:
                for d in hit:
                    d["by"] = back
                self.combined.append((back, hit))

    def _in_place(self, back: dict, hit: list[dict]) -> bool | None:
        """A combined item lies where the component lay that the other was dropped on, a new one behind everything. None: nothing lay behind it."""
        last = max(d["row"] for d in hit)          # the one dropped went out of the column first
        hit = [d for d in hit if d["row"] == last]
        old = self.rows[min(d["before"] for d in hit)]["bench_items"]
        new = self.rows[back["row"]]["bench_items"]
        if back["item"] not in new:
            return None
        behind = {x for x in old[max((i for i, x in enumerate(old) for d in hit if x == d["item"]), default=len(old)) + 1:] if x} - {back["item"]}
        at = max(i for i, x in enumerate(new) if x == back["item"])
        return bool(behind & set(new[at + 1:])) if behind & set(new) else None

    def _match(self):
        """Gains the drops explain completely come first, then partly, then long after the drop, last by a drop nobody else took that came late."""
        for whole, late, lag in ((True, False, LAG), (False, False, LAG), (True, True, LAG), (True, False, SLACK)):
            for c in self.gains:
                need = self.left(c) - self._hidden(c)
                if not need:
                    continue
                shown = set(self.bases(c["items"]))
                if late:                           # a drop no unit showed, and no other gain it could be
                    pool = [d for d in self.open(glimpses=False) if not self.back_again(d)
                            and 0 <= self.frame(c["row"]) - self.frame(d["row"]) <= LATE]
                else:
                    pool = [d for d in self.drops if "by" not in d and self.near(d, c) and self.frame(d["before"]) <= self.frame(c["row"]) + lag]
                pool.sort(key=lambda d: (self.base(d["item"]) not in shown, bool(d.get("glimpse")), d["before"] > c["row"], abs(d["row"] - c["row"])))
                hit = _subset(need, pool, self.parts)
                if hit and (not whole or sum(sum(self.parts(d["item"]).values()) for d in hit) == sum(need.values())):
                    for d in hit:
                        d["by"] = c
                    c["taken"] += hit

    def _hidden(self, c: dict) -> Counter:
        """What the champion held before and that can't have been built again from what left the column: it was only out of sight."""
        old = self.bases(c["old"])
        near = [d for d in self.drops if self.near(d, c)]
        whole, loose = {self.base(d["item"]) for d in near}, self.flat(Counter(d["item"] for d in near))
        return self.flat(Counter({x: 1 for x in self.bases(c["items"]) - old
                                  if c["ever"][x] > old[x] and x not in whole and (self.parts(x) & c["gain"]) - loose}))

    def _undo_combines(self):
        """A component a unit got at that moment was not combined in the column: the item came from elsewhere (loot, a choice)."""
        undone = False
        for c in self.gains:
            for x in ([] if c["new_unit"] else list(self.left(c).elements())):
                found = next(((pair, d) for pair in self.combined for d in pair[1]
                              if d["item"] == x and self.near(d, c) and not self._in_place(*pair)), None)
                if found and self.lasts(c, self.left(c)):
                    pair, d = found
                    self.combined = [p for p in self.combined if p is not pair]
                    for e in pair[1]:
                        del e["by"]
                    d["by"], undone = c, True
                    c["taken"].append(d)
        if undone:
            self._match()

    def _lost_to(self, x: str, c: dict, inside: bool = False) -> dict | None:
        """The unit that lost this item for good just before the champion showed it (inside: or an item made of it)."""
        if c["name"] == "_unknown":
            return None
        hidden = lambda l: c["ever"][x] > self.bases(c["old"])[x] and not self._went_there(x, c, l)
        fits = [l for l in self.losses if "by" not in l and l["item"] == x and l["name"] != c["name"] and not hidden(l) and not self._elsewhere(x, l, c)
                and self.frame(l["row"]) >= self.frame(c["since"]) - MOVE and self.frame(l["since"]) <= self.frame(c["row"]) + SLACK
                and self._moved(x, l, c, inside)]
        return min(fits, key=lambda l: abs(l["row"] - c["row"]), default=None)      # it can have been out of sight on the other one before

    def _went_there(self, x: str, c: dict, l: dict) -> bool:
        """The champion had held it before, then it was the other unit's for a good while: not out of sight on the champion."""
        last = next((i for i in reversed(self.looks) if i < c["row"] and self.holding(i).get(c["name"], Counter())[x]), None)
        return last is not None and last <= l["since"] and not self.holding(last).get(l["name"], Counter())[x] and sum(
            self.holding(i).get(l["name"], Counter())[x] > 0 for i in self.looks if last < i <= l["since"]) > LOOKS

    def _elsewhere(self, x: str, l: dict, c: dict) -> bool:
        """Whether what the unit lost lay in the column right after, or went into a Reforger long before the other showed it."""
        tools = self._tools(l) if self.frame(c["row"]) - self.frame(l["row"]) > SLACK else []
        return any("Reforger" in t for t in tools) and not any("Remover" in t for t in tools) or any(
            self.base(b["item"]) == x and self.frame(l["since"]) - 1 <= self.frame(b["row"]) <= self.frame(l["row"]) + SLACK for b in self.backs)

    def _tools(self, o: dict, kind=TAKES_OFF) -> list[str]:
        """The Removers and Reforgers (or tools of that kind) that were in his hand or left the column while the unit lost something."""
        out = [d["item"] for d in self.drops if kind.search(d["item"]) and self.near(d, o) and self.frame(d["before"]) <= self.frame(o["row"]) + LAG]
        i = next(i for i in range(o["row"] + 1) if self.frame(i) >= self.frame(o["since"]) - SLACK / 2)
        return out + [t for r in self.rows[i:o["row"] + 1] if (t := r.get("item_in_hand")) and kind.search(t)]

    def _hovers(self):
        """An item in the hand is drawn over a unit for a moment and seems to be on it: the drop is the next holder's."""
        for c in self.gains:
            left = self.left(c)
            for x in (self.bases(c["items"]) - self.bases(c["old"])).elements() if left and not c["new_unit"] else ():
                l = self._lost_to(x, c) if not (self.parts(x) - left) else None
                if not l or self._rows_held(l["name"], x, l["since"]) > HOVER:
                    continue
                d, giver = next(((d, g) for g in self.gains if g["name"] == l["name"] and g["row"] <= l["since"]
                                 for d in g["taken"] if self.base(d["item"]) == x and self.near(d, c)), (None, None))
                built = any(self.parts(e["item"]) - Counter([x]) and not self.parts(e["item"]) - self.parts(x) for g in self.gains
                            if g["name"] == l["name"] and 0 <= self.frame(l["since"]) - self.frame(g["row"]) <= SLACK for e in g["taken"])
                if d or not built:
                    l["by"] = c                    # never on that unit: no move either
                if d:
                    giver["taken"] = [e for e in giver["taken"] if e is not d]
                    c["taken"].append(d)
                    d["by"], left = c, left - self.parts(x)
                    self.stats["hover"] += 1

    def _rows_held(self, name: str, item: str, last: int) -> int:
        """Planning rows up to this one on which the champion holds the item without a break."""
        n = 0
        for i in reversed(self.looks[:self.looks.index(last) + 1]):
            if not self.holding(i).get(name, Counter())[item]:
                break
            n += 1
        return n

    def _unit(self, name: str, i: int, items: Counter) -> dict:
        same = [u for u in self.rows[i]["board"] + self.rows[i]["bench"] if u["name"] == name]
        u = max(same, key=lambda u: sum((Counter(self.base(x) for x in u.get("items") or [] if x) & self.bases(items)).values()))
        return {"name": None if name == "_unknown" else name, "star": u.get("star"), "to": ["h", *u["hex"]] if "hex" in u else ["s", u["slot"]]}

    def _linked(self, d: dict, item: str, who: dict, unit_row: int, **more) -> dict:
        e = {"kind": "equip", "item": item, **who, "_row": d["row"], "state_frame": self.frame(d["before"]), "frame": self.frame(d["row"]),
             "unit_frame": self.frame(unit_row), "confirmed": True, "check": "linked", **more}
        self.out.append(e)
        return e

    def _emit_gain(self, c: dict):
        made = c["items"] - c["old"]
        made.pop("?", None)
        who = self._unit(c["name"], c["row"], made)
        on = Counter(c["old"])
        pairs = self._combined_unseen(c)
        for d in sorted(c["taken"], key=lambda d: d["row"]):
            z = next((z for z, pair in pairs if any(d is p for p in pair)), None)
            if z:                                  # the pair went on as what it makes, when the second one was gone
                pair = next(pair for y, pair in pairs if y is z)
                if d is pair[1]:
                    self.combined.append(({"item": z, "row": d["row"]}, pair))
                    self._linked(d, z, who, c["row"], via="combined unseen")
                    self.stats["equip_linked"] += 1
                on[z] += 1
                made[z] -= d is pair[1]
                made = +made
                continue
            e = self._linked(d, d["item"], who, c["row"])
            on[d["item"]] += 1
            done = next((x for x in made if sum(self.parts(x).values()) > 1 and self.parts(x)[d["item"]] and not (self.parts(x) - on)), None)
            if done:
                e["makes"] = done
                on -= self.parts(done)
                made[done] -= 1
                made = +made
            self.stats["equip_linked"] += 1
        left = self.left(c)
        if left:
            self._emit_unseen(c, left, self.bases(made), who)

    def _combined_unseen(self, c: dict) -> list[tuple[str, list[dict]]]:
        """
        A component dropped on a unit that holds a loose one joins that. Where the unit still has its loose component beside a new item, two of
        the drops were put together before they went on: [(what they make, the two)], as few pairs as explain what the unit shows.
        Drops of one moment are put in an order that leads there.
        """
        drops = sorted(c["taken"], key=lambda d: d["row"])
        copies = [Counter((u.get("star"), tuple(sorted(self.base(x) if x else "?" for x in u.get("items") or [])))
                          for u in self.rows[i]["board"] + self.rows[i]["bench"] if u["name"] == c["name"]) for i in (c["since"], c["row"])]
        was, now = (list((a - b).elements()) for a, b in (copies, copies[::-1]))
        if self.left(c) or not 2 <= len(drops) <= 5 or len(was) != 1 or len(now) != 1 or was[0][0] != now[0][0]:
            return []                              # not all of it explained, a star-up, or more than one copy changed
        if FREE_ITEM_HOLDERS & {*was[0][1], *now[0][1]} or "?" in was[0][1] + now[0][1]:
            return []
        makes = {tuple(sorted(i["recipe"])): n for n, i in self.game.items.items() if i.get("recipe") and self.base(n) == n}

        def put_on(order: list[str]) -> tuple:
            held = list(was[0][1])
            for x in order:
                y = next((y for y in held if tuple(sorted((x, y))) in makes), None)
                if y is None:
                    held.append(x)
                else:
                    held[held.index(y)] = makes[tuple(sorted((x, y)))]
            return tuple(sorted(held))

        def orders(steps: list[tuple]) -> list[tuple]:       # drops of one moment can have gone on in either order
            return [p for p in permutations(steps) if all(a[0] <= b[0] for a, b in zip(p, p[1:]))]

        steps = [(d["row"], self.base(d["item"]), [d]) for d in drops]
        for n in (0, 1, 2):
            for pairs in combinations([(i, j) for i, j in combinations(range(len(drops)), 2) if tuple(sorted((steps[i][1], steps[j][1]))) in makes], n):
                used = [k for p in pairs for k in p]
                if len(set(used)) < len(used):
                    continue
                whole = [(steps[j][0], makes[tuple(sorted((steps[i][1], steps[j][1])))], [drops[i], drops[j]]) for i, j in pairs]
                order = next((o for o in orders([s for k, s in enumerate(steps) if k not in used] + whole) if put_on([x for _, x, _ in o]) == now[0][1]), None)
                if order:
                    c["taken"] = [d for _, _, ds in order for d in ds]
                    return [(z, pair) for _, z, pair in whole]
        return []

    def _emit_unseen(self, c: dict, left: Counter, made: Counter, who: dict):
        """What a champion gained and no drop explains."""
        for x in list(made.elements()):
            l = self._lost_to(x, c) if not (self.parts(x) - left) else None
            if l:
                left, made = left - self.parts(x), made - Counter([x])
                self._emit_moved(x, l, c, who)
        if c["new_unit"] or c["came"] is not None and self.frame(c["row"]) - self.frame(c["came"]) <= SLACK:
            self.stats["came_with_items"] += bool(left)
            return
        since, at = {"state_frame": self.frame(c["since"]), "frame": self.frame(c["row"])}, self.frame(c["row"])
        for x in list(left.elements()):            # a component straight from another unit into an item
            l = self._lost_to(x, c, inside=True) if left[x] else None
            if l:
                left = left - Counter([x])
                self._emit_moved(x, l, c, who, inside=True)
        # no more of it on the board than before: a unit read under another name, nothing was put on
        total = lambda i: sum((self.flat(h) for h in self.holding(i).values()), Counter())
        before, now = Counter(), total(c["row"])
        for i in self.looks:
            if self.frame(c["since"]) - SLACK <= self.frame(i) < at:
                came_off = Counter({x: 1 for o in self.offs if i < o["row"] <= c["row"] for y in o["off"] if y != "?" for x in self.parts(y) if self._lay_there(y, o)})
                before |= Counter({x: n for x, n in total(i).items() if not came_off[x]})      # not what he took off since
        left = Counter({x: n for x, n in left.items() if now[x] > before[x]})
        for x in list(made.elements()):
            if c["ever"][x] > self.bases(c["old"])[x]:                    # it was only out of sight
                left, made = left - self.parts(x), made - Counter([x])
        if not left or not self.lasts(c, left) or self._drawn_twice(c):
            return
        same_phase = at - self.frame(c["since"]) <= MOVE
        for x in list(made.elements()) if same_phase else ():             # an unreadable slot came and went in the column just then
            z = next((z for z in self.nameless() if "by" not in z and self.near(z, c)), None) if not (self.parts(x) - left) else None
            if z:
                z["by"] = c
                left, made = left - self.parts(x), made - Counter([x])
                self._linked(z, x, who, c["row"], via="unread slot")
                self.stats["equip_nameless_slot"] += 1
        items = []
        for x in made.elements():
            if not (self.parts(x) - left):
                items.append(x)
                left = left - self.parts(x)
        for x in items + list(left.elements()):
            self.out.append({"kind": "equip", "item": x, **who, "_row": c["row"], **since, "confirmed": False, "check": "no_drop"})
            self.stats["equip_unseen"] += 1

    def _emit_moved(self, x: str, l: dict, c: dict, who: dict, inside: bool = False):
        """Dated when it left the other unit: the holder can show it only after the fight."""
        l["by"], row = c, min(l["row"], c["row"])
        how = {"from_unit": l["name"]} if self._moved(x, l, c, inside) == "unit" else {"via": "sold unit"}
        self.out.append({"kind": "equip", "item": x, **who, "_row": row, "state_frame": self.frame(min(l["since"], row)), "frame": self.frame(row),
                         "unit_frame": self.frame(c["row"]), "confirmed": True, "check": "linked", **how})
        self.stats["moved"] += 1

    def _drawn_twice(self, c: dict) -> bool:
        """Whether what came is one copy more with exactly the items of another: a unit he carries, seen at two places."""
        worn = [tuple(sorted(x or "?" for x in u.get("items") or [])) for u in self.rows[c["row"]]["board"] + self.rows[c["row"]]["bench"] if u["name"] == c["name"]]
        return self._copies(c["row"], c["name"]) > self._copies(c["since"], c["name"]) and any(
            len(x) > 1 and worn.count(x) > 1 and self.flat(Counter(x)) == self.flat(c["items"] - c["old"]) for x in worn)

    def nameless(self) -> list[dict]:
        if not hasattr(self, "_slots"):
            self._slots = _nameless(self.rows)
        return self._slots

    def _emit_offs(self):
        """What came into the column at that moment, then what no unit explains that came a while before: icons can stay on a unit for seconds."""
        offs = [(o, Counter({x: n for x, n in (o["off"] - self._built_in(o)).items() if not self._never_on(x, o)}), []) for o in sorted(self.offs, key=lambda o: o["row"])]
        for stale in (False, True):
            for o, off, hit in offs:
                for b in sorted(self.backs, key=lambda b: abs(b["row"] - o["row"])):
                    x = self.base(b["item"])
                    if sum(n for y, n in off.items() if self.base(y) == x) > sum(self.base(h["item"]) == x for h in hit) and "by" not in b and not self._put_on_since(b, o) and (
                            self.near(b, o) or stale and self._stale(b, o)) and not self._still_on(b, o):
                        b["by"] = o
                        hit.append(b)
        for o, off, hit in offs:
            who = self._unit(o["name"], o["since"], o["off"])
            for b in sorted(hit, key=lambda b: b["row"]):
                self._off(b, who, o)
                self._on_again(b, who, o)
            self._taken_off(o, who, Counter(b["item"] for b in hit))

    def _still_on(self, b: dict, o: dict) -> bool:
        """Whether the unit lost the item once more before it came into the column: it was only out of sight the first time."""
        return any(p["name"] == o["name"] and any(self.base(x) == self.base(b["item"]) for x in p["off"]) and o["row"] < p["row"] <= b["row"] for p in self.offs)

    def _stale(self, b: dict, o: dict) -> bool:
        """
        Whether the unit held the item before it came into the column and kept showing it until a little later, all within one planning phase;
        or its icon went out of sight a little before and never came back.
        """
        if 0 < self.frame(b["row"]) - self.frame(o["row"]) <= STALE:
            return not any(self.holding(i).get(o["name"], Counter())[self.base(b["item"])] for i in self.after(o["row"]) if i <= b["row"])
        first = next((i for i in reversed(self.looks) if i <= b["before"]), None)
        return first is not None and 0 <= self.frame(o["since"]) - self.frame(b["row"]) <= STALE and all(
            r.get("planning") for r in self.rows[first:o["since"]] if r.get("home_board")) and all(
            self.holding(i).get(o["name"], Counter())[self.base(b["item"])] for i in self.looks if first <= i <= o["since"]) and not any(
            d["item"] == b["item"] and d["row"] <= b["before"] and self.frame(b["row"]) <= self.frame(d["row"]) + GONE for d in self.drops)

    def _on_again(self, b: dict, who: dict, o: dict):
        """A component that came off and is part of what the unit holds now went on again: the one that left the column and no unit took."""
        into = sum((self.parts(x) for x in (self.bases(o["items"]) - self.bases(o["old"])).elements()), Counter())
        d = next((d for d in self.open() if d["item"] == b["item"] and self.near(d, o) and d["row"] > b["row"] and not self.back_again(d)), None) if into[b["item"]] else None
        if d:
            d["by"] = {"name": o["name"], "row": o["row"]}
            self._linked(d, d["item"], who, o["row"], via="round trip")
            self.stats["round_trip"] += 1

    def _never_on(self, x: str, o: dict) -> bool:
        """Whether the item showed on the unit for a moment only and nothing he dropped explains it: another unit's icon, or one in his hand."""
        n, last = self._rows_held(o["name"], self.base(x), o["since"]), self.looks.index(o["since"])
        gap = self.looks[last - n] if last >= n else 0
        before = next((i for i in self.looks[:max(last - n, 0)][::-1] if self._rows_held(o["name"], self.base(x), i)), None)
        if before is not None and self.frame(gap) - self.frame(before) <= SLACK and not any(
                self.base(b["item"]) == self.base(x) and before < b["row"] <= o["since"] and "by" in b for b in self.backs):
            return False                           # it had it a moment before too, and it had not come off
        seen = {**o, "since": gap}
        elsewhere = any(h[self.base(x)] for i in self.looks[max(last - n, 0):last + 2] for u, h in self.holding(i).items() if u != o["name"]) or any(
            self.base(d["item"]) == self.base(x) and self.near(d, seen) for d in self.drops)
        return 0 < n <= HOVER and last >= n and elsewhere and not self._unread(gap, o["name"]) and not any(
            d.get("by", {}).get("name") == o["name"] and self.parts(d["item"]) & self.parts(x) and d["row"] <= o["row"]
            and self.near(d, seen) for d in self.drops)

    def _unread(self, i: int, name: str) -> bool:
        """Whether the unit has an icon on this row that could not be read."""
        return _by_name(self.rows[i], self.game.cloned).get(name, Counter())["?"] > 0

    def _put_on_since(self, b: dict, o: dict) -> bool:
        """Whether what came into the column went onto the unit before this one came off it: it can't be the same."""
        return b["row"] < o["row"] and any(d["item"] == b["item"] and b["row"] < d["row"] <= o["row"] and d.get("by", {}).get("name") == o["name"]
                                              and d["by"].get("row", d["row"]) <= o["since"] for d in self.drops)

    def _shown_again(self, x: str, o: dict) -> bool:
        """Whether the unit holds the item again soon after and none left the column for it: it was only out of sight."""
        again = next((i for i in self.after(o["row"]) if self.frame(i) <= self.frame(o["row"]) + MOVE and self.holding(i).get(o["name"], Counter())[x]), None)
        return again is not None and not any(c["name"] == o["name"] and o["row"] < c["row"] <= again + 1 and any(self.base(d["item"]) == x and d["row"] > o["since"] for d in c["taken"])
                                             for c in self.gains)

    def _built_in(self, o: dict) -> Counter:
        """
        Components that went into what the unit holds now: one of their kind that came into the column then is another one. When one more left the
        column than the units took, it may have been off and on again.
        """
        into = sum((self.parts(x) for x in (self.bases(o["items"]) - self.bases(o["old"])).elements()), Counter())
        spare = Counter(d["item"] for d in self.open() if self.near(d, o) and not self.back_again(d))
        return Counter({x: min(n, into[x]) for x, n in o["off"].items() if into[x] and not spare[x]})

    def _taken_off(self, o: dict, who: dict, listed: Counter):
        """A Remover or a Reforger takes everything off a unit; what the column didn't show as itself went too: back into the
        column unseen ("removed") or into other items ("reforged")."""
        tools = self._tools(o)
        cut = self._cut(o)
        via = "reforged" if cut or any("Reforger" in t for t in tools) else "removed"
        moved = Counter(l["item"] for l in self.losses if "by" in l and l["name"] == o["name"] and l["row"] == o["row"])
        built = sum((self.parts(x) for x in (self.bases(o["items"]) - self.bases(o["old"])).elements()), Counter())
        listed = self.bases(listed)
        for x in o["off"].elements():
            y = self.base(x)
            if x == "?":
                continue
            if listed[y] > 0:
                listed[y] -= 1
                continue
            if not (listed or via == "reforged") and not (tools and moved) and not self._lay_there(x, o):
                continue                           # nothing it held lay in the column: out of sight, also when he had a Remover in the hand
            if moved[y] or built[y]:               # straight to another unit, or a component that went into an item
                (moved if moved[y] else built)[y] -= 1
                continue
            if self._shown_again(y, o):
                continue
            if not cut and not self._reforged(x, o, via) and self._never_on(x, o):
                continue                           # in the hand over the unit, never on it
            self.out.append({"kind": "unequip", "item": x, "name": who["name"], "star": who["star"], "from": who["to"], "_row": o["row"],
                             "state_frame": self.frame(o["since"]), "frame": self.frame(o["row"]), "unit_frame": self.frame(o["row"]),
                             "confirmed": True, "check": "linked", "via": via})
            self.stats["unequip_cut" if cut else f"unequip_{via}"] += 1

    def _cut(self, o: dict) -> bool:
        """Whether Gwen's Scissors were at work, which cut every item of a unit: both components of one of them fell into the column."""
        came = [b for b in self.backs if "by" not in b and self.near(b, o)] if self._tools(o, CUTS) else []
        for x in o["off"]:
            got = _subset(self.parts(x), came, lambda y: Counter([y]))
            if x != "?" and len(got) == 2:
                for b in got:
                    b["by"] = o
                return True
        return False

    def _reforged(self, item: str, o: dict, via: str) -> bool:
        """A Reforger was at work and something else lies in the column that no unit gave back: it was put on only to be reforged."""
        return via == "reforged" and any("by" not in b and b["item"] != item and not CONSUMABLE.search(b["item"]) and self.near(b, o) for b in self.backs)

    def _lay_there(self, item: str, o: dict) -> bool:
        """Whether the item (or a slot that can't be read) was in the column, or the item in his hand, on any row right after."""
        old = self.rows[o["since"]].get("bench_items") or []
        for r in self.rows[o["since"] + 1:]:
            if r["frame"] > self.frame(o["row"]) + SLACK:
                return False
            new = (r.get("bench_items") or []) if _his_column(r) else []
            if r.get("item_in_hand") == item or any(new.count(x) > old.count(x) for x in (item, None)) and len(new) > len(old):
                return True
        return False

    def _off(self, b: dict, who: dict, why: dict):
        b["by"] = why
        self.out.append({"kind": "unequip", "item": b["item"], "name": who["name"], "star": who["star"], "from": who["to"], "_row": b["row"],
                         "state_frame": self.frame(b["before"]), "frame": self.frame(b["row"]), "confirmed": True, "check": "linked",
                         **({"unit_frame": self.frame(why["row"])} if "row" in why else {})})
        self.stats["unequip_linked"] += 1

    def _round_trips(self):
        """Off and on again between two looks. The units hold as many copies after as were dropped: none had stayed on one."""
        for d in self.open(glimpses=False):
            x = self.base(d["item"])
            came = [b for b in self.backs if self.base(b["item"]) == x and b["row"] <= d["before"]]
            if "by" in d or not came or self.back_again(d):
                continue
            i1, h1 = self._same_twice([i for i in self.after(d["row"]) if any(h[x] for h in self.holding(i).values())][:LOOKS])
            i0, h0 = None, None
            for b in reversed(came):               # the last look before the copies came into the column
                i0, h0 = self._same_twice([i for i in self.looks if i <= b["before"] and self.frame(i) >= self.frame(b["before"]) - LATE][-LOOKS:][::-1])
                if h0 is not None:
                    break
            if h0 is None or h1 is None:
                continue
            came = [b for b in came if b["row"] > i0]
            gone = [e for e in self.drops if self.base(e["item"]) == x and i0 < e["row"] <= i1 and not e.get("glimpse")]
            if not sum(h[x] for h in h0.values()) <= len(came) or not came or sum(h[x] for h in h1.values()) != len(gone):
                continue
            got = Counter(e["by"].get("name") for e in gone if "by" in e)
            free = [e for e in gone if "by" not in e]
            to = [n for n, h in sorted(h1.items()) for _ in range(h[x] - got[n])]
            if len(to) != len(free):
                continue
            for b, n in zip(came, [n for n, h in sorted(h0.items()) for _ in range(h[x])]):
                if "by" not in b:
                    self._off(b, self._unit(n, i0, Counter([x])), {"name": n})
            for e, n in zip(free, to):
                e["by"] = {"name": n}
                self._linked(e, e["item"], self._unit(n, i1, Counter([x])), i1, via="round trip")
                self.stats["round_trip"] += 1

    def _same_twice(self, looks: list[int]) -> tuple[int | None, dict | None]:
        """The first of these looks that shows the same items on the same champions as the next one."""
        for i, j in zip(looks, looks[1:]):
            if (h := self.holding(i)) == self.holding(j):
                return i, h
        return None, None

    def _seen_once(self):
        """A unit shows the dropped item on a single row, then it is gone again (reforged, sold)."""
        for d in self.open():
            x = self.base(d["item"])
            if self.back_again(d) and not any(TAKES_OFF.search(r.get("item_in_hand") or "") for r in self.rows[d["row"]:d["row"] + LOOKS]):
                continue                           # only held over the unit
            has = lambda i, n: self.flat(self.holding(i).get(n, Counter()))[x] + self.holding(i).get(n, Counter())[x]
            prior = [i for i in self.looks if i <= d["before"]][-LOOKS:]
            for i in [i for i in self.looks if i >= d["before"] and self.frame(i) <= self.frame(d["row"]) + SLACK] if prior else []:
                if any(l["item"] == x and abs(self.frame(l["row"]) - self.frame(i)) <= 2 for l in self.losses):
                    continue                       # another unit lost it that moment: maybe one unit under two names
                name = next((n for n in self.holding(i) if n in self.holding(prior[-1]) and has(i, n) and not any(has(j, n) for j in prior)), None)
                if name and not any(c["name"] == name and c["since"] <= i and self.near(d, c) and x in map(lambda t: self.base(t["item"]), c["taken"]) for c in self.gains):
                    d["by"] = {"name": name}
                    self._linked(d, d["item"], self._unit(name, i, Counter([x])), i, via="seen once")
                    self.stats["equip_seen_once"] += 1
                    break

    def _unread_icons(self):
        """A unit has one icon more that no template knows: the one item that left the column then."""
        for d in self.open(glimpses=False):
            fits = [z for z in self.unread if z["left"] and self.near(d, z)]
            if len(fits) == 1 and not CONSUMABLE.search(d["item"]) and not self.back_again(d):
                fits[0]["left"] -= 1
                d["by"] = fits[0]
                self._linked(d, d["item"], self._unit(fits[0]["name"], fits[0]["row"], Counter()), fits[0]["row"], via="unread icon")
                self.stats["equip_unread_icon"] += 1

    def _emit_open_drops(self):
        for d in self.drops:
            if "by" in d or d.get("glimpse") or self.back_again(d):
                continue
            if self.frame(max(b for a, b, c in self.column if a >= d["row"])) - self.frame(d["row"]) < GONE:
                continue
            after = self.after(d["row"])
            if d["swap"] or d["item"] == HORN and after and not any(u["name"] == "Bard" for i in after[:2] for u in self.rows[i]["board"]):
                self.stats["changed_by_itself"] += 1
                continue
            used = bool(CONSUMABLE.search(d["item"]))
            self.out.append({"kind": "use_item" if used else "equip", "item": d["item"], "name": None, "_row": d["row"],
                             "state_frame": self.frame(d["before"]), "frame": self.frame(d["row"]), "confirmed": used,
                             "check": "linked" if used else "no_unit" if after else "no_look"})
            self.stats["used_up" if used else "equip_nameless"] += 1
