"""
The model plays his rounds by itself, and what stands there afterwards is compared with what he had (Hamza, 2026-12-26).

What counts is the change within the round: most of a board is the same before and after, so doing nothing would score well.
An equally good but different board counts as wrong: this measures playing like him, not playing well.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np

from src.models.next_action.replay import _items, _units, replay
from src.models.next_action.simulator import Round

MOST = 60                       # choices in a round


def dealt_shops(rounds: list[dict]) -> dict[int, list]:
    """level -> the whole shops he rolled to at that level: what a model gets when it rolls on past his last shop."""
    out: dict[int, list] = {}
    for r in rounds:
        if not any(s.get("key") == ("buy_xp",) for s in r["steps"]):
            out.setdefault(int(r["start"].get("level") or 1), []).extend(s for s in r["world"].shops[1:] if s and all(s))
    return {k: v for k, v in out.items() if v}


def play(rounds: list[dict], scores, enc, game, most: int = MOST, more: dict | None = None,
         draw: np.random.Generator | None = None, keep: bool = False, luck: list[int] | None = None,
         share: bool = False) -> list[dict]:
    """
    Every round (replay.his_rounds) played from its start, always the choice with the highest score. scores: examples -> one
    array per example (models.scores_of, scoring.simple_rules). more: dealt_shops of other games. Per round {"round": the simulator, "keys", "capped"}.
    draw: choices are drawn by their probabilities (softmax of the scores) instead. keep: "seen" too, an example per choice with
    the one taken as its target. luck: per round the number that decides which shops are dealt.
    share: plays of the same round and luck that did the same so far are looked at once; the same plays, faster.
    """
    if share and (keep or luck is None):
        raise ValueError("share needs luck, and can't keep what was seen")
    out = [{"round": Round(r["start"], game, replace(r["world"], more=more or {}, seed=luck[i] if luck else i)), "keys": [], "capped": False,
            **({"seen": []} if keep else {})} for i, r in enumerate(rounds)]
    while True:
        open_ = [o for o in out if not o["round"].over]
        if not open_:
            return out
        same = [(id(rounds[i]), luck[i], tuple(o["keys"])) if share else i for i, o in enumerate(out) if not o["round"].over]
        first: dict = {}
        for k, o in zip(same, open_):
            first.setdefault(k, o)
        at_ = {k: n for n, k in enumerate(first)}
        seen = [enc.view(o["round"].row, o["round"].options(), o["keys"]) for o in first.values()]
        got = scores(seen)
        for o, k in zip(open_, same):
            e, s = seen[at_[k]], got[at_[k]]
            at = int(np.argmax(s if draw is None else s + draw.gumbel(size=len(s))))
            key = e["keys"][at]
            if keep:
                e["target"][at] = 1
                o["seen"].append(e)
            if not o["round"].do(key):
                raise RuntimeError(f"{key} was offered but isn't possible")
            o["keys"].append(key)
            if len(o["keys"]) >= most and not o["round"].over:
                o["capped"] = True
                o["round"].do(("end",))


def _change(before: Counter, after: Counter) -> Counter:
    """What came (+) and what went (-), each with how often."""
    return Counter({("+", *k): n for k, n in (after - before).items()}) + Counter({("-", *k): n for k, n in (before - after).items()})


PARTS = {"board": lambda r: _units(r["board"]), "units": lambda r: _units(r["board"] + r["bench"]), "items": _items}


def score(rounds: list[dict], ran: list[dict], game) -> dict[str, float]:
    """
    board / units / items   F1 of the changes in all rounds together       alone     of the rounds whose board he left alone, how many it did too
    gold    left over, on average more (+) or less than he had             level     the same level at the end
    actions / rolls (and his_...)   per round                              capped    rounds stopped after too many choices
    beyond  rolls a round past the last shop he saw
    """
    both, of, alone, gold, level = Counter(), Counter(), [], [], []
    counts = {k: [] for k in ("actions", "his_actions", "rolls", "his_rolls")}
    for rnd, o in zip(rounds, ran):
        start, mine = Round(rnd["start"], game, rnd["world"]).row, o["round"].row
        r, _ = replay(rnd, game, until=float("inf"))
        his = r.row
        for part, of_row in PARTS.items():
            a, b = _change(of_row(start), of_row(mine)), _change(of_row(start), of_row(his))
            both[part] += 2 * sum((a & b).values())
            of[part] += sum(a.values()) + sum(b.values())
            if part == "board" and not b:
                alone.append(not a)
        gold.append(mine["gold"] - his["gold"])
        level.append(int(mine["level"]) == int(his["level"]))
        own = [s["key"] for s in rnd["steps"] if "key" in s]
        keys = [k for k in o["keys"] if k != ("end",)]
        for name, ks in (("", keys), ("his_", own)):
            counts[name + "actions"].append(len(ks))
            counts[name + "rolls"].append(ks.count(("reroll",)))
    return {**{p: both[p] / of[p] if of[p] else 1.0 for p in PARTS}, "alone": float(np.mean(alone)) if alone else float("nan"),
            "gold": float(np.mean(gold)), "level": float(np.mean(level)), **{k: float(np.mean(v)) for k, v in counts.items()},
            "capped": float(np.mean([o["capped"] for o in ran])), "beyond": float(np.mean([o["round"].beyond for o in ran])), "rounds": len(rounds)}
