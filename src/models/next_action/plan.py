"""
The plan of a stretch: where every unit, card and item ends up before the next reroll, choice or end of the round
(Hamza, 2026-12-31). Design: docs/superpowers/specs/2026-12-31-plan-model-design.md

    stretches   his round cut into stretches, each state on the way an example with the end of its stretch as target
    look        a state as the model sees it (plan_model.py)
    carry_out   a plan done in the simulator: the moves
"""

from __future__ import annotations

import copy

import numpy as np

from src.models.next_action.examples import AUGMENT, BENCH, BOARD, ITEM, SHOP, _items, _named
from src.models.next_action.simulator import Round

LEFT, GONE = 0, 3                       # places of a card / unit; BOARD = 1 and BENCH = 2 as the token groups
CHOICE = 6                              # token group of an open choice's cards
MOST_XP = 20                            # XP buys in a stretch
END, REROLL = 0, 1                      # how a stretch ends; 2 + token: that card is picked
PAIR = ("item_makes", "item_component", "unit_items", "item_copies", "item_fit")       # what is known of an item on a champion
CREDIT = 1000                           # his gold can be read late: he may always pay (replay.py)
_MOVE = {BOARD: "to_board", BENCH: "to_bench", GONE: "sell"}
_PLACE = {"board": BOARD, "bench": BENCH}


class Tracked(Round):
    """A round whose units keep a number ("id") through moves and merges."""

    def __init__(self, row: dict, game, world, credit: int = 0):
        self._new, self.into, self.on, self.bought, self.xp, self.credit = 0, {}, [], None, 0, credit
        super().__init__(row, game, world)
        self.row["gold"] = (self.row.get("gold") or 0) + credit
        for u in self.row["board"] + self.row["bench"]:
            self._id(u)

    def _id(self, u: dict) -> int:
        if "id" not in u:
            self._new += 1
            u["id"] = self._new
        return u["id"]

    def _add(self, name: str, star: int = 1, **about) -> None:
        self._new += 1
        self.bought = self._new
        super()._add(name, star, id=self._new, **about)

    def _merge(self, name: str, star: int) -> bool:
        alike = [self._id(u) for w in ("board", "bench") for u in self.row[w] if u["name"] == name and int(u.get("star") or 1) == star][:3]
        done = super()._merge(name, star)
        if done:
            self.into.update({i: alike[0] for i in alike[1:]})
        return done

    def root(self, number: int) -> int:
        while number in self.into:
            number = self.into[number]
        return number

    def where(self, number: int) -> tuple[str, dict] | None:
        """(board / bench, the unit) of what the unit became."""
        number = self.root(number)
        return next(((w, u) for w in ("board", "bench") for u in self.row[w] if u.get("id") == number), None)

    def do(self, key: tuple) -> bool:
        holder = self._holder(key[1], key[2]) if key[0] == "equip" else None
        done = super().do(key)
        if done and holder is not None:
            self.on.append((key[1], self._id(holder)))
        self.xp += done and key[0] == "buy_xp"
        return done

    def shown(self) -> dict:
        """The state as he sees it, without the credit."""
        return {**self.row, "gold": max(0, self.row["gold"] - self.credit)}

    def copy(self) -> "Tracked":
        """As it stands, without credit; what is done to it doesn't touch this one."""
        new = copy.copy(self)
        new.row = {k: [{**u, "items": list(u["items"])} for u in v] if k in ("board", "bench") else list(v) if isinstance(v, list) else v
                   for k, v in self.shown().items()}
        new.credit, new._done, new._given, new.into, new.on = 0, set(self._done), set(self._given), dict(self.into), list(self.on)
        return new


def look(r: Tracked, enc, before: list[tuple]) -> dict:
    """
    state, tok (examples.py, then the cards of an open choice), feat (tokens x 2 x CAND: what is known of buying the card, moving the
    unit; of selling it), pair (items x units and cards x PAIR), refs (what each token is: ("unit", id), ("card", slot), ("item", name),
    ("choice", card), None).
    """
    row = r.shown()
    board, bench = _named(row["board"]), _named(row["bench"])
    cards = [(i, n) for i, n in enumerate(row["shop_slots"]) if n]
    items, open_ = _items(row), [c for c in r.cards() if c]
    refs = [("unit", r._id(u)) for u in board + bench] + [("card", i) for i, _ in cards] + [("item", i) for i in items]
    refs += [None] * sum(bool(a) for a in row.get("augments") or []) + [("choice", c) for c in open_]
    names = [u["name"] for u in board + bench] + [n for _, n in cards]
    star = lambda u: int(u.get("star") or 1)
    first = [("to_bench", u["name"], star(u)) for u in board] + [("to_board", u["name"], star(u)) for u in bench]
    first += [("buy", n) if not n.startswith("_") else None for _, n in cards]
    second = [("sell", u["name"], star(u)) for u in board + bench]
    pairs = [("equip", i, n) for i in items for n in names]
    keys = list(dict.fromkeys(k for k in [*first, *second, *pairs, ("end",)] if k))
    seen, at = enc.view(row, keys, before), {k: i for i, k in enumerate(keys)}
    feat = np.zeros((len(refs), 2, len(enc.CAND)), np.float32)
    for side, ks in enumerate((first, second)):
        for t, k in enumerate(ks):
            if k:
                feat[t, side] = seen["cand"][at[k]]
    columns = [enc.CAND.index(c) for c in PAIR]
    pair = np.zeros((len(items), len(names), len(PAIR)), np.float32)
    if pairs:
        pair[:] = seen["cand"][[at[k] for k in pairs]][:, columns].reshape(pair.shape)
    more = np.array([(CHOICE, 0, 0, *(lambda ids: (ids[2], 0, 0, ids[3]))(enc.ids(("pick", c)))) for c in open_], np.int16).reshape(-1, 7)
    return {"state": seen["state"], "tok": np.concatenate([seen["tok"], more]), "feat": feat.astype(np.float16), "pair": pair.astype(np.float16), "refs": refs}


def _mark(seen: dict, r: Tracked, cards: dict, finish: tuple) -> dict:
    """The example of a state seen earlier in the stretch, now that it is over. cards: slot -> the unit it became."""
    n, refs = len(seen["refs"]), seen["refs"]
    units = [i for i, ref in enumerate(refs) if ref and ref[0] in ("unit", "card")]
    became = [ref[1] if ref[0] == "unit" else cards.get(ref[1]) for ref in (refs[i] for i in units)]
    place = np.full(n, -1, np.int8)
    for t, number in zip(units, became):
        at = None if number is None else r.where(number)
        place[t] = LEFT if number is None else GONE if at is None else _PLACE[at[0]]
    given = r.on[seen["on"]:]
    to = []
    for ref in refs:
        if not ref or ref[0] != "item":
            continue
        k = next((k for k, (item, _) in enumerate(given) if item == ref[1]), None)
        if k is None:
            to.append(0)
            continue
        holder = r.root(given.pop(k)[1])
        to.append(next((1 + i for i, number in enumerate(became) if number is not None and r.root(number) == holder), -1))
    end = END if finish[0] == "end" else REROLL if finish[0] == "reroll" else 2 + refs.index(("choice", finish[1]))
    return {**{k: seen[k] for k in ("state", "tok", "feat", "pair")}, "place": place, "to": np.array(to, np.int8),
            "xp": min(r.xp - seen["xp_before"], MOST_XP), "finish": end}


def stretches(rnd: dict, enc, game) -> list[dict]:
    """
    His round (replay.his_rounds) done in the simulator, per stretch {"start": the round as it stood, "before": the keys done
    until then, "end": the row before what ends it, "finish": that key, "moves", "examples"}. What isn't possible waits for
    the rest of its stretch, then it is left out. enc None: without examples.
    """
    r, out, before, waiting = Tracked(rnd["start"], game, rnd["world"], CREDIT), [], [], []
    now: dict = {}

    def begin():
        now.update(start=r.copy(), before=list(before), seen=[], cards={}, moves=0)
        see()

    def see():
        if enc is not None:
            now["seen"].append({**look(r, enc, before), "on": len(r.on), "xp_before": r.xp})

    def does(key) -> bool:
        slot = r._slot(key[1]) if key[0] == "buy" else None
        if not r.do(key):
            return False
        if slot is not None:
            now["cards"][slot] = r.bought
        before.append(key)
        now["moves"] += 1
        see()
        return True

    def close(key):
        while any(does(k) and (waiting.remove(k) or True) for k in list(waiting)):
            pass
        waiting.clear()
        ends = r.copy()
        out.append({"start": now["start"], "before": now["before"], "end": ends.row, "finish": key, "moves": now["moves"],
                    "examples": [_mark(s, r, now["cards"], key) for s in now["seen"]]})
        r.do(key)
        before.append(key)

    begin()
    for key in (s["key"] for s in rnd["steps"] if "key" in s):
        if key[0] in ("reroll", "pick"):
            if r._possible(key):
                close(key)
                begin()
            continue
        if not does(key):
            waiting.append(key)
            continue
        while any(does(k) and (waiting.remove(k) or True) for k in list(waiting)):
            pass
    close(("end",))
    return out


def carry_out(r: Tracked, seen: dict, plan: dict) -> list[tuple]:
    """
    Does what the plan (log-probabilities: place, to, xp, finish) wants changed, the surest first; what isn't possible waits for the rest
    and is left out if it never is. Returns the moves; the board never holds more than it may afterwards.
    """
    keys, refs = [], seen["refs"]
    wants = []                              # [how sure, kind, unit id / card slot, place]
    became: dict[int, int] = {}             # token -> unit id
    for t, ref in enumerate(refs):
        if not ref or ref[0] not in ("unit", "card"):
            continue
        chances = plan["place"][t]
        stays = LEFT if ref[0] == "card" else int(seen["tok"][t][0])
        can = (LEFT, BOARD, BENCH) if ref[0] == "card" else (BOARD, BENCH, GONE)
        best = max(can, key=lambda p: chances[p])
        if ref[0] == "unit":
            became[t] = ref[1]
        if best != stays:
            wants.append([float(chances[best] - chances[stays]), ref[0], ref[1], best, t])
    n = int(np.argmax(plan["xp"]))
    if n:
        wants.append([float(plan["xp"][n] - plan["xp"][0]), "xp", n, None, None])
    wants.sort(key=lambda w: -w[0])

    def does(key) -> bool:
        done = r.do(key)
        if done:
            keys.append(key)
        return done

    def leaver() -> bool:
        return any(w[1] == "unit" and w[3] != BOARD and (r.where(w[2]) or ("",))[0] == "board" for w in wants)

    def step(w, loose: bool) -> bool | None:
        """True: something was done; False: not possible now; None: nothing (more) to do."""
        _, kind, what, place, t = w
        if kind == "xp":
            return any([does(("buy_xp",)) for _ in range(what)]) or False
        if kind == "card":
            name = r.row["shop_slots"][what]
            if name is None:                    # the other card of the same champion went first: there is one more of it
                name = next((n for n in r.row["shop_slots"] if n and n == w_name[id(w)]), None)
                if name is None:
                    return None
            if not does(("buy", name)):
                return False
            became[t] = r.bought
            w[1:3] = ["unit", r.bought]
            return True
        if r.root(what) != what or r.where(what) is None:
            return None                         # merged: the one it became has its own place
        at, u = r.where(what)
        if _PLACE[at] == place:
            return None
        if place == BOARD and not (r.room() > 0 or loose and r.room() == 0 and leaver()):
            return False
        key = (_MOVE[place], u["name"], int(u.get("star") or 1))
        found = r._find(*key[1:], first="bench", only=False) if place == GONE else (at, r._find(*key[1:], first=at, only=True)[1])
        if not r._possible(key):
            return False
        taken = r.row[found[0]][found[1]]       # the simulator takes the first copy: it takes this one's number too
        taken["id"], u["id"] = u["id"], taken["id"]
        return does(key)

    w_name = {id(w): r.row["shop_slots"][w[2]] for w in wants if w[1] == "card"}
    loose = False
    while wants:
        moved = False
        for w in list(wants):
            got = step(w, loose)
            if got is None or got and w[1] == "xp":
                wants.remove(w)
            if got:
                moved = True
                break
        if not moved:
            if loose:
                break
            loose = True
        else:
            loose = False
    while r.over_full:                          # one too many was let on for a swap that didn't work out
        token = {v: k for k, v in became.items()}
        worst = min(r.row["board"], key=lambda u: plan["place"][token[u["id"]]][BOARD] if u.get("id") in token else 0)
        key = ("to_bench" if len(r.row["bench"]) < 9 else "sell", worst["name"], int(worst.get("star") or 1))
        if not does(key):
            break
    units = [t for t, ref in enumerate(refs) if ref and ref[0] in ("unit", "card")]
    its = [ref[1] for ref in refs if ref and ref[0] == "item"]
    for i in np.argsort([-(row.max() - row[0]) for row in plan["to"]]) if its else ():
        best = int(np.argmax(plan["to"][i]))
        number = became.get(units[best - 1]) if best else None
        holder = r.where(number) if number is not None else None
        if holder:
            does(("equip", its[i], holder[1]["name"]))
    return keys
