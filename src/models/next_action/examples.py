"""
One state of a game as an example for the next-action model: every choice possible in it, described by numbers and IDs,
with those marked that were still to be done (windows.py).

example() returns
    keys    the choices, as windows.key names them
    target  1 where the choice was still to be done
    state   numbers about the whole state (Encoder.STATE)
    cand    one row of numbers per choice (CAND)
    cand_id per choice: kind, champion, item, augment
    tok     the units, shop cards, items and augments: group, champion, star, 3 items, augment
    past    what was done earlier in the round, last first: kind, champion, item, augment
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from src.models.next_action.inputs import Inputs

KINDS = ("buy", "sell", "to_board", "to_bench", "equip", "pick", "reroll", "buy_xp", "end")
BOARD, BENCH, SHOP, ITEM, AUGMENT = 1, 2, 3, 4, 5           # token groups; 0 = padding
CAND = ("cost", "star", "price", "gold_left", "copies", "best_star", "stars_up", "on_board", "on_bench", "traits_shared", "trait_up",
        "trait_down", "unit_items", "item_component", "item_makes", "item_copies", "team_full", "cards", "leaves_interest")
MAX_LEVEL = 10
PAST = 8


def _named(units) -> list[dict]:
    return [u for u in units or [] if u.get("name") and not u["name"].startswith("_")]


def _items(row: dict) -> list[str]:
    return [i for i in [*(row.get("bench_items") or []), row.get("item_in_hand")] if i and not i.startswith(("_", "item_"))]


def _cards(row: dict, game) -> dict[str, tuple[int, int]]:
    """champion -> (cheapest price, number of cards) in the shop."""
    out: dict = {}
    for name, price in zip(row.get("shop_slots") or [], row.get("shop_prices") or [None] * 5):
        if name and not name.startswith("_"):
            price = game.cost(name) if price is None else price
            low, n = out.get(name, (price, 0))
            out[name] = (min(low, price), n + 1)
    return out


def choices(row: dict, game, options: list[str] = ()) -> list[tuple]:
    """Everything the model could name in this state. options: the cards of an open choice."""
    gold = 999 if row.get("gold") is None else row["gold"]
    board, bench = _named(row.get("board")), _named(row.get("bench"))
    out = [("buy", n) for n, (price, _) in _cards(row, game).items() if price <= gold]
    out += [("sell", u["name"], int(u.get("star") or 1)) for u in board + bench]
    out += [("to_bench", u["name"], int(u.get("star") or 1)) for u in board]
    out += [("to_board", u["name"], int(u.get("star") or 1)) for u in bench]
    out += [("equip", i, u["name"]) for i in _items(row) for u in board + bench]
    out += [("pick", c) for c in options if c]
    if gold >= 2 or (row.get("free_rerolls") or 0) > 0:
        out.append(("reroll",))
    if gold >= 4 and (row.get("level") or 1) < MAX_LEVEL:
        out.append(("buy_xp",))
    return list(dict.fromkeys(out)) + [("end",)]


class Encoder:
    ROUNDS = 7
    STATE = tuple(["gold", "interest", "to_interest", "hp", "level", "xp_left", "streak", "planning", "timer", "stage", "round",
                   "board", "bench", "items", "free_rerolls", "team_open", "place", "alive", "rerolls_before", "steps_before",
                   "no_shop", "no_gold"] + [f"stage_{i}" for i in range(1, 8)] + [f"round_{i}" for i in range(1, 8)])

    def __init__(self, game, clock: bool = True, groups: tuple | None = None, know=None):
        """
        clock: False hides the timer and whether it is planning (the simulator has no clock).
        groups: the extra inputs (inputs.GROUPS) that are on; () = room for all of them, but zeros; None = without them, as before 2026-12-28.
        """
        self.game, self.clock, self.CAND = game, clock, CAND
        self.more = None if groups is None else Inputs(game, groups, know)
        if self.more:
            self.STATE, self.CAND = Encoder.STATE + self.more.state_names, CAND + self.more.cand_names
        self.units = {n: i for i, n in enumerate(game.unit_vocab())}
        self.items = {n: i for i, n in enumerate(game.item_vocab())}
        self.augments = {n: i for i, n in enumerate(game.augment_vocab())}
        self.recipes = {n: frozenset(Counter(i["recipe"]).items()) for n, i in game.items.items() if i.get("recipe")}
        self.pairs = set(self.recipes.values())

    def _unit(self, name) -> int:
        return self.units.get(name, self.units["_unknown"]) if name else 0

    def _item(self, name) -> int:
        return self.items.get(self.game.item_base(name)[0], self.items["_unknown"]) if name else 0

    def _augment(self, name) -> int:
        return self.augments.get(self.game.augment_base(name), self.augments["_unknown"]) if name else 0

    def ids(self, key: tuple) -> tuple[int, int, int, int]:
        """(kind, champion, item, augment) of a choice."""
        kind = KINDS.index(key[0]) + 1
        if kind == KINDS.index("equip") + 1:
            return kind, self._unit(key[2]), self._item(key[1]), 0
        if key[0] == "pick":
            item = self.game.item_base(key[1])[0] in self.items
            return kind, 0, self._item(key[1]) if item else 0, 0 if item else self._augment(key[1])
        return kind, self._unit(key[1]) if len(key) > 1 else 0, 0, 0

    def state(self, row: dict, before: list[tuple]) -> np.ndarray:
        gold, hp, level = row.get("gold") or 0, row.get("hp") or 0, row.get("level") or 1
        others = [h for h in row.get("other_hp") or [] if h is not None]
        board, stage, rnd = _named(row.get("board")), int(row.get("stage") or 0), int(row.get("round_num") or 0)
        xp_left = max(0, (row.get("xp_needed") or 0) - (row.get("xp_current") or 0))
        out = [gold / 50, min(gold // 10, 5) / 5, (10 - gold % 10) / 10 if gold < 50 else 0, hp / 100, level / 10, min(xp_left, 100) / 60,
               np.clip(row.get("streak") or 0, -15, 15) / 6, self.clock and bool(row.get("planning")), self.clock and (row.get("timer_fill") or 0), stage / 7, rnd / 7, len(board) / 10,
               len(row.get("bench") or []) / 9, len(_items(row)) / 10, min(row.get("free_rerolls") or 0, 5) / 5,
               np.clip(level - len(board), -3, 5) / 5, sum(h > hp for h in others) / 7, sum(h > 0 for h in others) / 7,
               min(sum(k[0] == "reroll" for k in before), 20) / 20, min(len(before), 30) / 30,
               not any(row.get("shop_slots") or []), row.get("gold") is None]
        out += [stage == i for i in range(1, 8)] + [rnd == i for i in range(1, 8)]
        return np.asarray(out, np.float32)

    def only(self, example: dict, groups: tuple) -> dict:
        """The example with the other groups' inputs set to zero, in place: the same as made with these groups alone."""
        example["state"][len(Encoder.STATE):][~np.isin(self.more.state_of, groups)] = 0
        example["cand"][:, len(CAND):][:, ~np.isin(self.more.cand_of, groups)] = 0
        return example

    def example(self, row: dict, decision: dict) -> dict | None:
        """None when nothing that was done is possible in this state (the row is older than what made it possible)."""
        keys = choices(row, self.game, decision.get("options") or ())
        target = np.array([k in decision["targets"] for k in keys], np.float32)
        if not target.any():
            return None
        return {**self.view(row, keys, decision["before"]), "target": target}

    def view(self, row: dict, keys: list[tuple], before: list[tuple]) -> dict:
        """A state with these choices as the models see it, nothing marked as done."""
        board, bench = _named(row.get("board")), _named(row.get("bench"))
        state, cand = self.state(row, before), self._cand(row, keys, board, bench)
        if self.more:
            state = np.concatenate([state, self.more.state(row, board, bench)])
            cand = np.concatenate([cand, self.more.cand(row, keys, before, board, bench, _cards(row, self.game))], 1)
        return {"keys": keys, "target": np.zeros(len(keys), np.float32), "state": state, "cand": cand,
                "cand_id": np.array([self.ids(k) for k in keys], np.int16), "tok": self._tokens(row, board, bench),
                "past": np.array([self.ids(k) for k in before[::-1][:PAST]], np.int16).reshape(-1, 4)}

    def _tokens(self, row: dict, board: list[dict], bench: list[dict]) -> np.ndarray:
        out = []
        for group, units in ((BOARD, board), (BENCH, bench)):
            for u in units:
                held = [self._item(i) for i in (u.get("items") or []) if i][:3]
                out.append((group, self._unit(u["name"]), int(u.get("star") or 1), *held, *[0] * (3 - len(held)), 0))
        out += [(SHOP, self._unit(n), 1, 0, 0, 0, 0) for n in row.get("shop_slots") or [] if n]
        out += [(ITEM, 0, 0, self._item(i), 0, 0, 0) for i in _items(row)]
        out += [(AUGMENT, 0, 0, 0, 0, 0, self._augment(a)) for a in row.get("augments") or [] if a]
        return np.array(out, np.int16).reshape(-1, 7)

    def _cand(self, row: dict, keys: list[tuple], board: list[dict], bench: list[dict]) -> np.ndarray:
        game, gold, cards, items = self.game, row.get("gold") or 0, _cards(row, self.game), Counter(_items(row))
        copies, single, best = Counter(), Counter(), Counter()
        for u in board + bench:
            star = int(u.get("star") or 1)
            copies[u["name"]] += 3 ** (star - 1)
            single[u["name"]] += star == 1
            best[u["name"]] = max(best[u["name"]], star)
        on_board, on_bench = Counter(u["name"] for u in board), Counter(u["name"] for u in bench)
        held: dict = {}
        for u in board + bench:
            held.setdefault(u["name"], [i for i in u.get("items") or [] if i])
        counts = game.trait_counts([u["name"] for u in board], board)
        full = len(board) >= (row.get("level") or 1)
        out = np.zeros((len(keys), len(CAND)), np.float32)
        for i, key in enumerate(keys):
            kind = key[0]
            name = key[2] if kind == "equip" else key[1] if kind in ("buy", "sell", "to_board", "to_bench") else None
            f = dict.fromkeys(CAND, 0.0)
            price = 0.0
            if name:
                star = key[2] if kind in ("sell", "to_board", "to_bench") else best[name] if kind == "equip" else 1
                traits = game.traits_of(name)
                more = [game.active_tier(t, counts.get(t, 0) + 1) > game.active_tier(t, counts.get(t, 0)) for t in traits]
                less = [game.active_tier(t, counts.get(t, 0) - 1) < game.active_tier(t, counts.get(t, 0)) for t in traits if counts.get(t)]
                f.update(cost=game.cost(name) / 5, star=star / 3, copies=min(copies[name], 9) / 9, best_star=best[name] / 3,
                         on_board=min(on_board[name], 1), on_bench=min(on_bench[name], 3) / 3, unit_items=len(held.get(name, [])) / 3,
                         traits_shared=sum(min(counts.get(t, 0), 6) for t in traits) / 12,
                         trait_up=sum(more) if not on_board[name] else 0, trait_down=sum(less) if on_board[name] == 1 else 0)
            if kind == "buy":
                price, n = cards[name]
                f.update(price=price / 5, cards=n / 3, stars_up=float(single[name] % 3 == 2))
            elif kind == "equip":
                parts = [i for i in held.get(name, []) if game.item_kind(i) == "component"]
                f.update(item_component=game.item_kind(key[1]) == "component", item_copies=items[key[1]] / 3,
                         item_makes=any(frozenset(Counter([p, key[1]]).items()) in self.pairs for p in parts))
            elif kind == "reroll":
                price = 0 if (row.get("free_rerolls") or 0) > 0 else 2
                f["price"] = price / 5
            elif kind == "buy_xp":
                price = 4
                f["price"] = price / 5
            f["gold_left"] = max(gold - price, 0) / 50
            f["leaves_interest"] = min(gold, 50) // 10 > min(max(gold - price, 0), 50) // 10
            f["team_full"] = full
            out[i] = [f[c] for c in CAND]
        return out
