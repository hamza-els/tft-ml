"""
Names for kept pictures from the cleaned board: a unit no single frame shows clearly is known from the frames around it.

They are proposals for scripts/confirm_units.py --hard, never labels by themselves: the cleaned board can be wrong, and the
picture may show a tooltip or a flash instead of the unit.
"""

from __future__ import annotations

import random
from collections import defaultdict

SPLIT = ("Akali",)                      # champions whose forms are labels of their own (config split_forms)


def name_at(row: dict, at: str) -> str | None:
    """The label of the unit the cleaned row has at "h<row><col>" or "s<slot>", None when it isn't sure of one."""
    for u in row.get("board" if at[0] == "h" else "bench") or []:
        here = f"h{u['hex'][0]}{u['hex'][1]}" if at[0] == "h" and u.get("hex") else f"s{u.get('slot')}"
        if here == at[:3] and u.get("name") and u["name"][0] != "_":
            if u["name"] in SPLIT:
                return u.get("form")            # the form is stored as its whole label
            return u["name"]
    return None


def choose(waiting: dict[str, dict], wanted: dict[str, int]) -> list[str]:
    """Up to wanted[name] pictures per champion, going round the games so that no game fills a page."""
    out, rng = [], random.Random(0)
    for name, most in wanted.items():
        games = defaultdict(list)
        for file in sorted(f for f, q in waiting.items() if q["name"] == name):
            games["__".join(file.split("__")[:2])].append(file)
        for files in games.values():
            rng.shuffle(files)
        order, picked = list(games.values()), []
        rng.shuffle(order)
        while len(picked) < most and any(order):
            picked += [files.pop() for files in order if files]
        out += picked[:most]
    return out
