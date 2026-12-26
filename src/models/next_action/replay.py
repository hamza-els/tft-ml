"""
His rounds, put on the simulator: his_rounds() takes a game apart, replay() does what he did, compare() says whether the
result is what stood there. Where it isn't, an action was misread, a rule is missing, or something came in that nobody saw.

A round begins with the first row of it that shows his own board in planning: before, the stored board can be a round old.
"""

from __future__ import annotations

from collections import Counter

from src.models.next_action.simulator import Round, World
from src.models.next_action.windows import key

ORDER = ("give", "sell", "buy", "to_board", "to_bench", "equip", "pick", "buy_xp", "reroll")      # tried in this order when one frame holds several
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
        return [{"gone": (name, int(a.get("star") or 1))}]
    if kind == "unequip" and a.get("item") and name:
        return [{"off": (a["item"], name)}]
    if kind == "use_item" and a.get("item"):
        return [{"take_item": a["item"]}]
    return []


def _shop(rows: list[dict]) -> list | None:
    """A shop's cards (name, price) per slot, each from the first row that shows it."""
    cards: list = [None] * 5
    for r in rows:
        prices = r.get("shop_prices") or [None] * 5
        for i, name in enumerate((r.get("shop_slots") or [])[:5]):
            if name and cards[i] is None:
                cards[i] = (name, prices[i])
    return cards if any(cards) else None


def his_rounds(rows: list[dict], actions: list[dict], game) -> list[dict]:
    """
    Per round he can be followed in: {"round", "start": the row it begins with, "last": the last row that shows his board
    in planning, "end": the round's last frame, "steps": what happened, "world": what the simulator can't know}.
    """
    out, now, by = [], None, {}
    for r in rows:
        if r.get("stage") and r.get("round_num"):
            now = (int(r["stage"]), int(r["round_num"]))
        by.setdefault(now, []).append(r)
    for rd, mine in by.items():
        seen = [r for r in mine if r.get("planning") and r.get("home_board") and r.get("gold") is not None]
        if rd is None or not seen:
            continue
        start, last, end = seen[0], seen[-1], mine[-1]["frame"]
        acts = sorted((a for a in actions if a.get("confirmed") and start["frame"] < a["frame"] <= end), key=lambda a: a["frame"])
        turns = [a["frame"] for a in acts if a["kind"] == "reroll"]
        edges = [start["frame"], *turns, float("inf")]
        shops = [_shop([r for r in mine if a <= r["frame"] < b]) for a, b in zip(edges, edges[1:])]
        first = [*(shops[0] or []), *[None] * 5][:5]
        start = {**start, "shop_slots": [c and c[0] for c in first], "shop_prices": [c and c[1] for c in first]}
        steps, choices = [], []
        for a in acts:
            shop, k = sum(t < a["frame"] for t in turns), key(a)
            if k:
                steps.append({"frame": a["frame"], "shop": shop, "key": k})
                if k[0] == "pick":
                    choices.append(list(a.get("options") or [k[1]]))
            else:
                steps += [{"frame": a["frame"], "shop": shop, "give": g} for g in _outside(a)]
        got = {"round": rd, "start": start, "last": last, "end": end, "steps": steps, "world": World(shops=shops, choices=choices)}
        found: list = []
        replay(got, game, until=float("inf"), found=found)
        got["steps"] = sorted(steps + found, key=lambda s: s["frame"])
        for s in got["steps"]:
            if "give" in s:
                got["world"].outside.setdefault(s["shop"], []).append(s["give"])
        out.append(got)
    return out


def replay(rnd: dict, game, until: float | None = None, found: list | None = None) -> tuple[Round, list]:
    """
    His round done again up to a frame (rnd["last"] by default), and his actions that weren't possible.
    found: gets the items he put on without having them; they are handed out then.
    """
    until = rnd["last"]["frame"] if until is None else until
    r = Round(rnd["start"], game, World(shops=rnd["world"].shops, choices=rnd["world"].choices))
    r.row["gold"] += CREDIT
    missed, steps = [], [s for s in rnd["steps"] if s["frame"] <= until]
    for frame in sorted({s["frame"] for s in steps}):
        left = sorted((s for s in steps if s["frame"] == frame), key=lambda s: ORDER.index("give" if "give" in s else s["key"][0]))
        while left:
            done = next((s for s in left if (r.give(s["give"]) if "give" in s else r.do(s["key"]))), None)
            if done is None and found is not None:
                k = next((s for s in left if s.get("key", ("",))[0] == "equip" and s["key"][1] not in r.row["bench_items"]), None)
                if k and r.owns(k["key"][2]):
                    found.append({"frame": k["frame"], "shop": k["shop"], "give": {"item": k["key"][1]}})
                    r.give(found[-1]["give"])
                    continue
            if done is None:
                missed += [s.get("key") or ("give", s["give"]) for s in left]
                break
            left.remove(done)
    r.row["gold"] -= CREDIT
    return r, missed


def _units(units) -> Counter:
    return Counter((u["name"], int(u.get("star") or 1)) for u in units or [] if u.get("name"))


def _items(row: dict) -> Counter:
    return Counter((i, u["name"]) for u in (row.get("board") or []) + (row.get("bench") or []) for i in u.get("items") or [] if i)


def compare(row: dict, real: dict) -> dict:
    """What agrees: the board, all units with their stars, the items on them, the level; and the gold too much (+) or too little."""
    return {"board": _units(row["board"]) == _units(real["board"]),
            "units": _units(row["board"] + row["bench"]) == _units((real.get("board") or []) + (real.get("bench") or [])),
            "items": _items(row) == _items(real),
            "gold": None if real.get("gold") is None else row["gold"] - real["gold"],
            "level": real.get("level") is None or int(row["level"]) == int(real["level"])}
