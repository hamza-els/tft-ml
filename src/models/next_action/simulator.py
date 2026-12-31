"""
One round played by the rules: the state is a cleaned row, an action (as windows.key names it) changes a copy of it.
The next-action model can play a whole round on it, and replaying his own actions shows whether rules and readings fit
(replay.py). Design: docs/superpowers/specs/2026-12-26-round-simulator-design.md

What no rule can know comes from his recording (World): the shops he saw, his choices, and what came from outside
(gold and units from a fight, items he took off, ...), each with the shop it came in.
There is no clock: `planning` and `timer_fill` always say "start of planning".
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

from src.models.next_action.examples import MAX_LEVEL, choices
from src.models.next_action.windows import UNDOES
from src.state.actions import sell_value
from src.state.economy import xp_cost
from src.state.equips import CONSUMABLE

XP_NEEDED = {1: 2, 2: 2, 3: 6, 4: 10, 5: 20, 6: 36, 7: 60, 8: 68, 9: 68}      # as read on Set 19 footage (level 1: 1-1 only, a guess)
BENCH, HOLDS, XP_BUY, REROLL = 9, 3, 4, 2


@dataclass
class World:
    """shops[k]: the cards (name, price) or None per slot of the round's k-th shop, None for one nobody saw; choices: the
    cards of his choices in order; outside: shop number -> what came in it (Round.give).
    more: level -> shops seen at that level elsewhere, dealt where his recording has none (`seed` picks them); without it an
    empty shop, which looks like one bought empty."""
    shops: list = field(default_factory=list)
    choices: list = field(default_factory=list)
    outside: dict = field(default_factory=dict)
    more: dict = field(default_factory=dict)
    seed: int = 0


GLOVES = "Thief's Gloves"       # deals its holder two other items every round


def _held(u: dict) -> list[str]:
    """His items on a unit: of Thief's Gloves the gloves alone, though they fill all three places."""
    held = [i for i in u.get("items") or [] if i]
    return [GLOVES] if GLOVES in held else held


class Round:
    def __init__(self, row: dict, game, world: World):
        items = [i for i in [*(row.get("bench_items") or []), row.get("item_in_hand")] if i]
        self.row = {**row, "planning": True, "timer_fill": 1.0, "item_in_hand": None, "bench_items": items,
                    "shop_slots": list(row.get("shop_slots") or [None] * 5), "shop_prices": list(row.get("shop_prices") or [None] * 5),
                    "augments": list(row.get("augments") or []), "passed": list(row.get("passed") or []), "free_rerolls": row.get("free_rerolls") or 0,
                    **{k: [{**u, "items": _held(u)} for u in row.get(k) or []] for k in ("board", "bench")}}
        self.game, self.world = game, world
        self.shop = self.beyond = self.picked = 0
        self.over, self._done, self._given = False, set(), set()
        self._open(0)

    # what is possible

    def room(self) -> int:
        """Free places on the board (below 0: one too many)."""
        r, seen, used = self.row, Counter(), 0
        for u in r["board"]:
            if not u.get("temporary"):
                used += self.game.slots(u["name"], seen[u["name"]])
                seen[u["name"]] += 1
        return self.game.team_size(int(r.get("level") or 1), r["board"], r["bench_items"] + [i for u in r["bench"] for i in _held(u)], r["augments"]) - used

    @property
    def over_full(self) -> bool:
        return self.room() < 0

    def cards(self) -> list[str]:
        """The cards of the choice that is open."""
        return self.world.choices[self.picked] if self.picked < len(self.world.choices) else []

    def options(self) -> list[tuple]:
        if self.over:
            return []
        possible = [k for k in choices(self.row, self.game, self.cards()) if self._possible(k)]
        can = [k for k in possible if self._undo(k) not in self._done]
        if self.over_full:
            on = {(u["name"], int(u.get("star") or 1)) for u in self.row["board"]}
            off = [k for k in possible if k[0] in ("to_bench", "sell") and k[1:] in on]
            can = [k for k in off if k in can] or off or [("end",)]              # everybody new: then undoing it is the only way out
        return can

    @staticmethod
    def _undo(key: tuple) -> tuple | None:
        return (UNDOES[key[0]], key[1], key[2] if len(key) > 2 else 1) if key[0] in UNDOES else None

    def _possible(self, key: tuple) -> bool:
        kind, r = key[0], self.row
        if kind == "buy":
            return self._slot(key[1]) is not None and (len(r["bench"]) < BENCH or self._completes(key[1]))
        if kind == "to_board":
            return self._find(*key[1:], first="bench", only=True) is not None and self.room() >= 0
        if kind == "to_bench":
            return self._find(*key[1:], first="board", only=True) is not None and len(r["bench"]) < BENCH
        if kind == "sell":
            return self._find(*key[1:]) is not None
        if kind == "equip":
            return key[1] in r["bench_items"] and not CONSUMABLE.search(key[1]) and self._holder(key[1], key[2]) is not None
        if kind == "pick":
            return key[1] in self.cards()
        if kind == "reroll":
            return r["free_rerolls"] > 0 or (r.get("gold") or 0) >= REROLL
        if kind == "buy_xp":
            return (r.get("gold") or 0) >= xp_cost(r["augments"]) and int(r.get("level") or 1) < MAX_LEVEL
        return kind == "end"

    def _slot(self, name: str) -> int | None:
        """The cheapest card of the champion he can pay."""
        price = {i: self._price(i) for i, n in enumerate(self.row["shop_slots"]) if n == name}
        best = min(price, key=price.get, default=None)
        return best if best is not None and price[best] <= (self.row.get("gold") or 0) else None

    def _price(self, slot: int) -> int:
        prices = self.row["shop_prices"]
        price = prices[slot] if slot < len(prices) else None
        return self.game.cost(self.row["shop_slots"][slot]) if price is None else int(price)

    def _completes(self, name: str) -> bool:
        return sum(u["name"] == name and int(u.get("star") or 1) == 1 for u in self.row["board"] + self.row["bench"]) >= 2

    def _find(self, name: str, star: int = 1, first: str = "bench", only: bool = False) -> tuple[str, int] | None:
        """(board / bench, place in the list) of a copy, those on `first` before the others."""
        for where in (first,) if only else (first, "board" if first == "bench" else "bench"):
            for i, u in enumerate(self.row[where]):
                if u["name"] == name and int(u.get("star") or 1) == star:
                    return where, i
        return None

    def owns(self, name: str) -> bool:
        return any(u["name"] == name for u in self.row["board"] + self.row["bench"])

    def _made(self, item: str, held: list[str]) -> tuple[int, str] | None:
        """(place of the component it joins, what they become)."""
        for i, h in enumerate(held):
            for name, about in self.game.items.items():
                if about.get("recipe") and sorted(about["recipe"]) == sorted((h, item)):
                    return i, name
        return None

    def _holder(self, item: str, name: str) -> dict | None:
        """The copy that gets it: on the board before the bench, more stars first."""
        for u in sorted(self.row["board"], key=lambda u: -int(u.get("star") or 1)) + sorted(self.row["bench"], key=lambda u: -int(u.get("star") or 1)):
            if u["name"] == name and GLOVES not in u["items"] and (len(u["items"]) < HOLDS or self._made(item, u["items"])):
                return u
        return None

    # what happens

    def do(self, key: tuple) -> bool:
        """Does it if it is possible, and says whether it was."""
        if self.over or not self._possible(key):
            return False
        r, kind = self.row, key[0]
        if kind == "buy":
            slot = self._slot(key[1])
            price = self._price(slot)
            r["gold"] -= price
            r["shop_slots"][slot] = None
            self._add(key[1], 2 if price >= 3 * self.game.cost(key[1]) else 1)
        elif kind == "sell":
            where, i = self._find(*key[1:])
            self._remove(where, i)
            r["gold"] = (r.get("gold") or 0) + sell_value(self.game.cost(key[1]), key[2])
        elif kind in ("to_board", "to_bench"):
            a, b = ("bench", "board") if kind == "to_board" else ("board", "bench")
            u = r[a].pop(self._find(*key[1:], first=a, only=True)[1])
            r[b].append({**{k: v for k, v in u.items() if k not in ("hex", "slot")}, "hex" if b == "board" else "slot": None})
        elif kind == "equip":
            r["bench_items"].remove(key[1])
            self._put_on(key[1], self._holder(key[1], key[2]))
        elif kind == "pick":
            self.picked += 1
            if self.game.item_base(key[1])[0] in self.game.items or key[1] in self.game.items:
                r["bench_items"].append(key[1])
            else:
                r["augments"].append(key[1])
        elif kind == "reroll":
            if r["free_rerolls"] > 0:
                r["free_rerolls"] -= 1
            else:
                r["gold"] -= REROLL
            self._next_shop()
        elif kind == "buy_xp":
            r["gold"] -= xp_cost(r["augments"])
            self._xp(XP_BUY)
        elif kind == "end":
            for k in sorted(set(self.world.outside) - self._given):
                self._open(k)
            self.over = True
        self._done.add((key[0], key[1], key[2] if len(key) > 2 else 1) if kind in UNDOES else key)
        return True

    def _next_shop(self) -> None:
        self.shop += 1
        self._done.clear()
        self.row["passed"] += [n for n in self.row["shop_slots"] if n]           # cards he saw and left (inputs.py)
        cards = self.world.shops[self.shop] if self.shop < len(self.world.shops) else None
        if cards is None:
            self.beyond += 1
            cards = self._dealt()
        cards = [*(cards or []), *[None] * 5][:5]
        self.row["shop_slots"] = [c and c[0] for c in cards]
        self.row["shop_prices"] = [c and c[1] for c in cards]
        self._open(self.shop)

    def _dealt(self) -> list | None:
        more, level = self.world.more, int(self.row.get("level") or 1)
        if not more:
            return None
        return random.Random(f"{self.world.seed}/{self.shop}").choice(more[min(more, key=lambda n: (abs(n - level), n))])

    def _open(self, shop: int) -> None:
        if shop not in self._given:
            self._given.add(shop)
            for event in self.world.outside.get(shop, []):
                self.give(event)

    def give(self, event: dict) -> bool:
        """
        Something that wasn't his choice: gold, xp, unit (name, star), item, augment; gone (name, star): a unit away;
        off (item, name): an item back in the column; lost (item, name): one gone from the unit for good;
        on (item, name): one on the unit that was never in the column; take_item: one gone from the column. False when it isn't there.
        """
        r = self.row
        for what, v in event.items():
            if what == "gold":
                r["gold"] = max(0, (r.get("gold") or 0) + v)
            elif what == "xp":
                self._xp(v)
            elif what == "unit":
                self._add(*v)
            elif what == "item":
                r["bench_items"].append(v)
            elif what == "augment":
                r["augments"].append(v)
            elif what == "gone":
                at = self._find(*v)
                if at is None:
                    return False
                r[at[0]].pop(at[1])
            elif what in ("off", "lost"):
                u = next((u for u in r["board"] + r["bench"] if u["name"] == v[1] and v[0] in u["items"]), None)
                if u is None:
                    return False
                u["items"].remove(v[0])
                if what == "off":
                    r["bench_items"].append(v[0])
            elif what == "on":
                same = [u for u in r["board"] + r["bench"] if u["name"] == v[1]]
                u = max(same, key=lambda u: (int(u.get("star") or 1), len(u["items"])), default=None)
                if u is None:
                    return False
                self._put_on(v[0], u)
            elif what == "take_item":
                if v not in r["bench_items"]:
                    return False
                r["bench_items"].remove(v)
        return True

    def _put_on(self, item: str, u: dict) -> None:
        made = self._made(item, u["items"])
        if made:
            u["items"].pop(made[0])
        u["items"].append(made[1] if made else item)

    def _remove(self, where: str, i: int) -> None:
        self.row["bench_items"] += self.row[where].pop(i)["items"]

    def _add(self, name: str, star: int = 1, **about) -> None:
        self.row["bench"].append({"name": name, "star": star, "items": [], "slot": None, "p": 1.0, **about})
        while star < 3 and self._merge(name, star):
            star += 1

    def _merge(self, name: str, star: int) -> bool:
        """Three alike become one of a star more, where the first of them stood (the board before the bench)."""
        alike = [(w, u) for w in ("board", "bench") for u in self.row[w] if u["name"] == name and int(u.get("star") or 1) == star]
        if len(alike) < 3:
            return False
        (_, stays), *others = alike[:3]
        stays["star"], left = star + 1, []
        for where, u in others:
            self.row[where] = [x for x in self.row[where] if x is not u]
            left += u["items"]
        for item in left:
            if len(stays["items"]) < HOLDS or self._made(item, stays["items"]):
                self._put_on(item, stays)
            else:
                self.row["bench_items"].append(item)
        return True

    def _xp(self, xp: int) -> None:
        r = self.row
        level, now = int(r.get("level") or 1), int(r.get("xp_current") or 0) + xp
        while level < MAX_LEVEL and now >= XP_NEEDED[level]:
            now -= XP_NEEDED[level]
            level += 1
        r.update(level=level, xp_current=now if level < MAX_LEVEL else 0, xp_needed=XP_NEEDED.get(level, 0))
