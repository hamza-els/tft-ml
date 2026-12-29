"""
Extra inputs of the next-action model, in groups that can be switched on one by one (Hamza, 2026-12-28).
Design: docs/superpowers/specs/2026-12-26-next-action-design.md, "Income as an input" and "More inputs".

    income    next round's income, what a level costs, bench value; per action the income after it, the sell value, the chance to hit
    traits    per trait the units on the board, how near the next step is, the step reached
    fit       how well a unit goes with the board and an item with a champion, counted on other games (Know)
    history   the last 5 rounds; and of this round the board it began with, what was bought, sold and left in the shops

A row carries its history itself ("past_rounds", "round_start", "passed": with_history), so a recording and a round played
in the simulator look the same. A group that is off leaves zeros: all models have the same size and start from the same weights.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from src.state.actions import sell_value
from src.state.economy import LAST_ROUND, round_income, round_xp, xp_cost

GROUPS = ("income", "traits", "fit", "history")
PAST_ROUNDS, SLOTS, XP_BUY, REROLL = 5, 5, 4, 2
FEW_SHOPS = 30                  # a level with fewer shops seen takes the odds of the nearest level with more
SHRINK = 20                     # rounds: how much a count weighs against "no connection"
CAND_OF = {"income": ("income_after", "income_change", "to_next_after", "sell_value", "hit", "hit_up"), "traits": ("trait_near",),
           "fit": ("unit_fit", "item_fit"), "history": ("began_board", "began_bench", "bought", "sold", "passed")}


def state_names(game) -> dict[str, tuple]:
    return {"income": ("income", "level_gold", "level_free", "bench_value"),
            "traits": tuple(f"{what}_{t}" for t in game.trait_names for what in ("have", "near", "tier")), "fit": (),
            "history": tuple(f"{what}_{i}" for i in range(1, PAST_ROUNDS + 1) for what in ("hp_lost", "gold", "level", "rolls")) + ("gold_since", "left_cards")}


def next_round(rnd: tuple) -> tuple:
    return (rnd[0], rnd[1] + 1) if rnd[1] < LAST_ROUND.get(rnd[0], 7) else (rnd[0] + 1, 1)


class Know:
    """
    Counted on the rounds (replay.his_rounds, with "game") of the training games: shop odds per level, which units stand together,
    which items a champion holds. A game that was counted is looked at without its own boards ("game" on the row), else a rare
    pair of its own would look like a rule, in training only.
    """

    def __init__(self, rounds: list[dict], game):
        self.game, self._seen = game, {}
        self.unit = {n: i for i, n in enumerate([*game.champion_names, *game.extra_units])}
        self.item = {n: i for i, n in enumerate(sorted({game.item_base(n)[0] for n in game.items}))}
        self.makes: dict[str, list] = {}
        for name, about in game.items.items():
            for part in set(about.get("recipe") or ()):
                self.makes.setdefault(part, []).append(name)
        U, I = len(self.unit), len(self.item)
        self.by_game: dict[str, list] = {}
        shops: dict[int, Counter] = {}
        for r in rounds:
            level, bought = int(r["start"].get("level") or 1), any(s.get("key") == ("buy_xp",) for s in r["steps"])
            for s in r["world"].shops[1:] if not bought else ():
                if s and all(s):
                    shops.setdefault(level, Counter()).update(c[0] for c in s if c[0] in game.champions)
            on, pair, held, n = self.by_game.setdefault(r.get("game"), [np.zeros(U, np.float32), np.zeros((U, U), np.float32), np.zeros((U, I), np.float32), 0])
            units: dict[int, set] = {}
            for u in r["last"].get("board") or []:
                if u.get("name") in self.unit:
                    units.setdefault(self.unit[u["name"]], set()).update(self.item[b] for b in (game.item_base(i)[0] for i in u.get("items") or [] if i) if b in self.item)
            at = list(units)
            on[at] += 1
            pair[np.ix_(at, at)] += 1
            for i, its in units.items():
                held[i, list(its)] += 1
            self.by_game[r.get("game")][3] = n + 1
        self.total = [sum(g[k] for g in self.by_game.values()) for k in range(4)] if self.by_game else [np.zeros(U), np.zeros((U, U)), np.zeros((U, I)), 0]
        self.levels = {k: v for k, v in shops.items() if sum(v.values()) >= SLOTS * FEW_SHOPS}
        self.in_shop = {n for v in shops.values() for n in v}
        self._odds: dict[int, dict] = {}

    def slot_chance(self, name: str, level: int) -> float:
        """The chance that one slot of a new shop holds the champion; copies in other hands aren't known."""
        if level not in self._odds:
            self._odds[level] = self._chances(level)
        return self._odds[level].get(name, 0.0)

    def _chances(self, level: int) -> dict[str, float]:
        if not self.levels:
            return {}
        seen, cost = self.levels[min(self.levels, key=lambda n: (abs(n - level), n))], Counter()
        for n, k in seen.items():
            cost[self.game.cost(n)] += k
        can = [n for n in self.in_shop if self.game.required_level.get(n, 0) <= level]
        many = Counter(self.game.cost(n) for n in can)
        return {n: cost[self.game.cost(n)] / sum(cost.values()) / many[self.game.cost(n)] for n in can}

    def lifts(self, game: str | None) -> tuple[np.ndarray, np.ndarray]:
        """(unit beside unit, item on unit): log of how much more often than by chance, about -1 to 1; 0 = nothing known."""
        game = game if game in self.by_game else None
        if game not in self._seen:
            on, pair, held, n = self.total if game is None else [a - b for a, b in zip(self.total, self.by_game[game])]
            by_chance = np.outer(on, on) / max(n, 1)
            units = np.log((pair + SHRINK) / (by_chance + SHRINK)) / 3
            share = held.sum(0) / max(on.sum(), 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                items = np.where(share > 0, np.log((held + SHRINK * share) / ((on[:, None] + SHRINK) * share)) / 3, 0)
            self._seen[game] = units.astype(np.float32), items.astype(np.float32)
        return self._seen[game]

    def unit_fit(self, name: str, board: list[str], game: str | None = None) -> float:
        at, rest = self.unit.get(name), [self.unit[b] for b in set(board) if b != name and b in self.unit]
        return float(self.lifts(game)[0][at, rest].mean()) if at is not None and rest else 0.0

    def item_fit(self, item: str, name: str, held: list[str], game: str | None = None) -> float:
        """A component counts as the best it can become: with the component the unit holds, or with any."""
        at = self.unit.get(name)
        if at is None:
            return 0.0
        makes = self.makes.get(item, [])
        with_held = [m for m in makes if any(sorted(self.game.items[m]["recipe"]) == sorted((item, h)) for h in held)]
        ids = [self.item[b] for b in (self.game.item_base(n)[0] for n in (with_held or makes or [item])) if b in self.item]
        return float(self.lifts(game)[1][at, ids].max()) if ids else 0.0


class Inputs:
    def __init__(self, game, groups: tuple, know: Know | None):
        wrong = set(groups) - set(GROUPS)
        if wrong:
            raise ValueError(f"groups {sorted(wrong)}, not among {GROUPS}")
        if know is None and {"income", "fit"} & set(groups):
            raise ValueError("the groups income and fit need a Know")
        self.game, self.groups, self.know = game, tuple(groups), know
        names = state_names(game)
        self.state_names, self.cand_names = tuple(n for g in GROUPS for n in names[g]), tuple(n for g in GROUPS for n in CAND_OF[g])
        self.state_of = np.array([g for g in GROUPS for _ in names[g]])
        self.cand_of = np.array([g for g in GROUPS for _ in CAND_OF[g]])
        self.at = {n: i for i, n in enumerate(self.cand_names)}

    def state(self, row: dict, board: list[dict], bench: list[dict]) -> np.ndarray:
        parts = [np.zeros(int((self.state_of == g).sum()), np.float32) if g not in self.groups else np.asarray(getattr(self, "_" + g)(row, board, bench), np.float32)
                 for g in GROUPS]
        return np.concatenate(parts)

    def _round(self, row: dict) -> tuple:
        return int(row.get("stage") or 1), int(row.get("round_num") or 1)

    def _pays(self, row: dict, gold: float) -> int:
        return round_income(next_round(self._round(row)), int(gold), row.get("streak"), row.get("augments") or ())

    def _income(self, row, board, bench) -> list:
        left = max(0, (row.get("xp_needed") or 0) - (row.get("xp_current") or 0))
        free = left > 0 and round_xp(next_round(self._round(row)), row.get("augments") or ())[0] >= left
        value = sum(sell_value(self.game.cost(u["name"]), int(u.get("star") or 1)) for u in bench if self.game.cost(u["name"]))
        return [self._pays(row, row.get("gold") or 0) / 15, min(-(-left // XP_BUY) * xp_cost(row.get("augments")), 80) / 80, free, value / 50]

    def _traits(self, row, board, bench) -> list:
        have, out = self.game.trait_counts([u["name"] for u in board], board), []
        for t in self.game.trait_names:
            n = have.get(t, 0)
            out += [min(n, 12) / 10, self._near(t, n), self.game.active_tier(t, n) / 4]
        return out

    def _near(self, trait: str, n: int) -> float:
        """1 when one unit is missing to the next step, 1/2 for two, ...; 0 without a unit of it or on the last step."""
        need = next((b for b in self.game.breakpoints.get(trait, []) if b > n), None)
        return 1 / (need - n) if n and need else 0.0

    def _fit(self, row, board, bench) -> list:
        return []

    def _history(self, row, board, bench) -> list:
        past, out = row.get("past_rounds") or [], []
        for i in range(PAST_ROUNDS):
            p = past[i] if i < len(past) else None
            out += [p["hp_lost"] / 20, p["gold"] / 50, p["level"] / 10, min(p["rolls"], 20) / 10] if p else [0] * 4
        began = (row.get("round_start") or {}).get("gold")
        return out + [0 if began is None else ((row.get("gold") or 0) - began) / 50, min(len(row.get("passed") or []), 60) / 30]

    def cand(self, row: dict, keys: list[tuple], before: list[tuple], board: list[dict], bench: list[dict], cards: dict) -> np.ndarray:
        out, on, at = np.zeros((len(keys), len(self.cand_names)), np.float32), set(self.groups), self.at
        names, level, gold = [u["name"] for u in board], int(row.get("level") or 1), row.get("gold") or 0
        single = Counter(u["name"] for u in board + bench if int(u.get("star") or 1) == 1)
        growing = {u["name"] for u in board + bench if int(u.get("star") or 1) < 3}
        held = {u["name"]: [i for i in u.get("items") or [] if i] for u in bench + board}
        have = self.game.trait_counts(names, board) if "traits" in on else {}
        now = self._pays(row, gold) if "income" in on else 0
        start = row.get("round_start") or {}
        began = [Counter(start.get(k) or []) for k in ("board", "bench")]
        done = {k: Counter(b[1] for b in before if b[0] == k) for k in ("buy", "sell")}
        passed, source = Counter(row.get("passed") or []), row.get("game")
        hit = lambda chance: 1 - (1 - min(chance, 1.0)) ** SLOTS
        for i, key in enumerate(keys):
            kind, name, f = key[0], key[1] if key[0] in ("buy", "sell", "to_board", "to_bench") else key[2] if key[0] == "equip" else None, {}
            if "income" in on:
                gain = sell_value(self.game.cost(name), key[2]) if kind == "sell" and self.game.cost(name) else 0
                pays = {"buy": cards.get(name, (0, 0))[0], "reroll": 0 if (row.get("free_rerolls") or 0) > 0 else REROLL,
                        "buy_xp": xp_cost(row.get("augments"))}.get(kind, 0)
                after = max(gold - pays, 0) + gain
                f.update(income_after=self._pays(row, after) / 15, income_change=(self._pays(row, after) - now) / 5,
                         to_next_after=(10 - after % 10) / 10 if after < 50 else 0, sell_value=gain / 20)
                if name:
                    f["hit"] = hit(self.know.slot_chance(name, level))
                    f["hit_up"] = f["hit"] if single[name] >= 2 else 0
                elif kind == "reroll":
                    f["hit"] = hit(sum(self.know.slot_chance(n, level) for n in growing))
                    f["hit_up"] = hit(sum(self.know.slot_chance(n, level) for n, k in single.items() if k >= 2))
            if "traits" in on and name and name not in names:
                f["trait_near"] = max((self._near(t, have.get(t, 0)) for t in self.game.traits_of(name)), default=0)
            if "fit" in on:
                if kind == "equip":
                    f["item_fit"] = self.know.item_fit(key[1], name, held.get(name, []), source)
                elif kind == "pick" and self.game.item_base(key[1])[0] in self.know.item:
                    f["item_fit"] = max((self.know.item_fit(key[1], n, held.get(n, []), source) for n in names), default=0)
                elif name:
                    f["unit_fit"] = self.know.unit_fit(name, names, source)
            if "history" in on and name:
                f.update(began_board=min(began[0][name], 1), began_bench=min(began[1][name], 3) / 3, bought=min(done["buy"][name], 3) / 3,
                         sold=min(done["sell"][name], 3) / 3, passed=min(passed[name], 3) / 3)
            for k, v in f.items():
                out[i, at[k]] = v
        return out


def with_history(rows: list[dict], actions: list[dict], rounds: list[dict]):
    """
    Puts the history on the start of every round (replay.his_rounds of these rows), and gives a function: decision
    (windows.decisions) -> its row with the history as it was then.
    """
    from src.models.next_action.windows import key
    of, now, mine = {}, None, {}
    for r in rows:
        if r.get("stage") and r.get("round_num"):
            now = (int(r["stage"]), int(r["round_num"]))
        of[r["frame"]] = now
        if now:
            mine.setdefault(now, []).append(r)
    rolls = Counter(of.get(a["state_frame"]) for a in actions if a.get("confirmed") and a["kind"] == "reroll")

    def one(rd, field, last):
        planned = [r[field] for r in mine[rd] if r.get(field) is not None and r.get("planning")] or [r[field] for r in mine[rd] if r.get(field) is not None]
        return (planned[-1] if last else planned[0]) if planned else None
    order, past = list(mine), {}
    about = {rd: {"hp": one(rd, "hp", False), "gold": one(rd, "gold", True), "level": one(rd, "level", True)} for rd in order}
    for i, rd in enumerate(order):
        past[rd] = [{"hp_lost": (about[p]["hp"] or 0) - (about[n]["hp"] or 0) if about[p]["hp"] is not None and about[n]["hp"] is not None else 0,
                     "gold": about[p]["gold"] or 0, "level": about[p]["level"] or 0, "rolls": rolls[p]}
                    for p, n in list(zip(order[:i], order[1:i + 1]))[::-1][:PAST_ROUNDS]]
    began = {}
    for r in rounds:
        s, rd = r["start"], r["round"]
        early = [key(a) for a in sorted(actions, key=lambda a: a["state_frame"]) if a.get("confirmed") and key(a) and of.get(a["state_frame"]) == rd and a["frame"] <= s["frame"]]
        turns = [i for i, k in enumerate(early) if k == ("reroll",)]
        s.update(past_rounds=past[rd], passed=[], round_start={"gold": s.get("gold"), **{k: [u["name"] for u in s.get(k) or [] if u.get("name")] for k in ("board", "bench")}})
        began[rd] = s["round_start"], r["world"].shops, len(turns), Counter(k[1] for k in early[(turns[-1] + 1 if turns else 0):] if k[0] == "buy")

    def at(decision: dict) -> dict:
        rd, row = decision["round"], next(r for r in mine.get(decision["round"], rows) if r["frame"] == decision["frame"])
        if rd not in began:
            return {**row, "past_rounds": past.get(rd, []), "passed": [], "round_start": None}
        start, shops, before_start, bought_early = began[rd]
        k, bought, left = -before_start, Counter({n: -c for n, c in bought_early.items()}), []
        for what in decision["before"]:
            if what[0] == "buy":
                bought[what[1]] += k >= 0
            elif what[0] == "reroll":
                if 0 <= k < len(shops) and shops[k]:
                    cards = Counter(c[0] for c in shops[k] if c and c[0])
                    left += (cards - Counter({n: c for n, c in bought.items() if c > 0})).elements()
                k += 1
                bought = Counter() if k > 0 else bought
        return {**row, "past_rounds": past[rd], "passed": left, "round_start": start}
    return at
