"""
What was still to be done at each state of a game: the targets of the next-action model.

Order inside a window doesn't matter (Hamza, 2026-12-26): only new information makes what follows a new decision.
Setting `mode`:
    "shared"   everything is interchangeable until the next reroll, new round or choice;
    "own"      buys, sells and XP until then; equips and board / bench moves until the round ends;
    "play"     as "shared", but the round is over right after its last action, not on its last frame, where the clock gives it
               away: for models that play a round by themselves (free_run.py).
Design: docs/superpowers/specs/2026-12-26-next-action-design.md
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict

MODES = ("shared", "own", "play")
END, REROLL, BUY_XP = ("end",), ("reroll",), ("buy_xp",)
CLOSES = ("reroll", "pick")                             # what comes after knows something new
ROUND_LONG = ("equip", "to_board", "to_bench")          # with "own": until the round ends
CARD_GONE = 12                                          # half seconds a bought card may be gone before the gold falls
UNDOES = {"to_board": "to_bench", "to_bench": "to_board", "buy": "sell", "sell": "buy"}


def key(action: dict) -> tuple | None:
    """An action as the model names it, or None for what is no decision of this kind (income, bench order, hexes, ...)."""
    kind, name, star = action["kind"], action.get("name"), int(action.get("star") or 1)
    if kind in ("reroll", "buy_xp"):
        return (kind,)
    if name is None:
        return None
    if kind == "buy":
        return kind, name
    if kind in ("sell", "to_board", "to_bench"):
        return kind, name, star
    if kind == "equip" and action.get("item"):
        return kind, action["item"], name
    if kind in ("pick_augment", "pick_item"):
        return "pick", name
    return None


def _undone(steps: list[dict], window) -> list[dict]:
    """The steps without pairs that undo each other in one window (off the board and on again, bought and sold again)."""
    open_: dict = defaultdict(list)
    gone = set()
    for i, s in enumerate(steps):
        kind, *what = s["key"]
        if kind not in UNDOES:
            continue
        what = (what[0], what[1] if len(what) > 1 else 1)
        waiting = open_[window(s), UNDOES[kind], what]
        if waiting:
            gone |= {waiting.pop(), i}
        else:
            open_[window(s), kind, what].append(i)
    return [s for i, s in enumerate(steps) if i not in gone]


def _shown(rows: list[dict], i: int, name: str, since: float) -> float:
    """The last frame up to row i, after `since` and at most CARD_GONE before, whose shop shows the champion; else row i's."""
    for r in reversed(rows[:i + 1]):
        if r["frame"] <= since or rows[i]["frame"] - r["frame"] > CARD_GONE:
            break
        if name in (r.get("shop_slots") or ()):
            return r["frame"]
    return rows[i]["frame"]


def decisions(rows: list[dict], actions: list[dict], mode: str = "shared") -> list[dict]:
    """
    One entry per state something was done in, and per last state of a round:
    {"frame", "round", "targets": set of keys right there, "done": what was done in it, "options": the cards of a choice, "before": keys done earlier in the round}.
    """
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}, not one of {MODES}")
    frames, rounds, now, seen_board = [], [], None, set()
    for r in rows:
        if r.get("stage") and r.get("round_num"):
            now = (int(r["stage"]), int(r["round_num"]))
        frames.append(r["frame"])
        rounds.append(now)
    last = {rd: f for f, rd in zip(frames, rounds) if rd}
    if mode == "play":
        last = {}
        for r, rd in zip(rows, rounds):
            if rd and (rd not in last or r.get("planning") and r.get("home_board") and rd not in seen_board):
                last[rd] = r["frame"]
            if rd and r.get("planning") and r.get("home_board"):
                seen_board.add(rd)

    sure = sorted((a for a in actions if a.get("confirmed") and key(a)), key=lambda a: a["state_frame"])
    closed = [a["state_frame"] for a in sure if key(a)[0] in CLOSES]
    timed, after, at_frame = [], {}, dict(zip(frames, rounds))
    for a in sure:
        frame = a["state_frame"]
        i = max(0, bisect_right(frames, frame) - 1)
        if a["kind"] == "buy" and rounds[i]:
            k = bisect_right(closed, frame)                 # not from before the last reroll or the round's start
            since = max(closed[k - 1] if k else -1, frames[rounds.index(rounds[i])] - 1)
            frame = min(frame, _shown(rows, i, a["name"], since))
        timed.append((frame, a))
        if mode == "play" and rounds[i] and a.get("frame") in at_frame and at_frame[a["frame"]] == rounds[i]:
            after[rounds[i]] = max(after.get(rounds[i], 0), a["frame"])
    last.update(after)

    steps, shop, before = [], 0, None
    for frame, a in sorted(timed, key=lambda t: t[0]):
        rd = rounds[max(0, bisect_right(frames, frame) - 1)]
        if rd != before:
            shop, before = shop + 1, rd
        steps.append({"key": key(a), "frame": frame, "round": rd, "shop": shop,
                      "options": a.get("options") or []})
        if steps[-1]["key"][0] in CLOSES:
            shop += 1

    def window(s: dict):
        return ("round", s["round"]) if mode == "own" and s["key"][0] in ROUND_LONG else ("shop", s["shop"])
    steps = _undone(steps, window)

    out, seen = [], set()
    for j, s in enumerate(steps):
        if s["frame"] in seen:
            continue
        seen.add(s["frame"])
        here = {("round", s["round"]), ("shop", s["shop"])}
        ahead = [t for t in steps[j:] if window(t) in here]
        plain = [t for t in ahead if t["key"][0] not in CLOSES]
        shop_done = not any(window(t)[0] == "shop" for t in plain)
        targets = {t["key"] for t in plain} | {t["key"] for t in ahead if t["key"][0] in CLOSES and shop_done}
        done = [t["key"] for t in steps[j:] if t["frame"] == s["frame"]]
        out.append({"frame": s["frame"], "round": s["round"], "targets": targets, "done": done,
                    "options": s["options"] if s["key"][0] == "pick" else [],
                    "before": [t["key"] for t in steps[:j] if t["round"] == s["round"]]})
    for rd, frame in last.items():
        if frame not in seen:
            out.append({"frame": frame, "round": rd, "targets": {END}, "done": [END], "options": [], "before": [t["key"] for t in steps if t["round"] == rd]})
    return sorted(out, key=lambda d: d["frame"])
