"""
The bench: nine slots along the bottom of the board.

The slots stay put within a game, so a bench unit can be cut out by position alone —
no detector needed. Between games they can move: some arenas draw the bench further
right or with another spacing (kLX5YxRApcc games 1-3: every bench bar 35 px right of the
calibrated spot, past the bar search's 22 px, so the bench went unread; game 4 +16 px at
the left slot to +2 at the right one). fit_bench() measures a game's offset and spacing
from its own units' health bars (read_units.py, per game, kept in game_XX.bench.json);
BenchSlots.fitted() / game_bench() apply them. This module only knows the geometry;
what stands in a slot is decided by the unit reader.
"""

import numpy as np

from src.utils.config import vision_cfg
from src.vision.board import BAR_WIDTH, anchored

# Objects that sit on the bench without being units (Hamza, 2026-11-25): classes of the model,
# labelled so bar-less bench crops can tell them from champions and from empty slots. They
# have no health bar, so a crop found by its bar is never one (UnitReader leaves them out).
BENCH_OBJECTS = ("Component Anvil", "Completed Item Anvil", "Artifact Anvil", "Support Anvil",
                 "Radiant Anvil", "The Golden Egg", "Bench object (other)")


class BenchSlots:
    def __init__(self, cfg: dict | None = None, offset: float = 0.0, pitch_adjust: float = 0.0,
                 bar_top: float | None = None):
        cfg = cfg or vision_cfg["bench"]
        self.first_center_x = float(cfg["first_center_x"]) + offset
        self.pitch = float(cfg["slot_pitch"]) + pitch_adjust
        self.offset, self.pitch_adjust = offset, pitch_adjust
        self.slots = int(cfg["slots"])
        self.width = int(cfg["crop_width"])
        self.y, self.height = int(cfg["y"]), int(cfg["height"])
        self.win = cfg.get("window") or {}
        # where a bench unit's health bar usually starts (top): the bar-less window's anchor
        self.bar_top = float(bar_top if bar_top is not None else self.win.get("bar_top", 696))

    @classmethod
    def fitted(cls, fit: dict | None, cfg: dict | None = None) -> "BenchSlots":
        """The bench of one game, from fit_bench()'s result (None: the calibrated one)."""
        fit = fit or {}
        return cls(cfg, offset=fit.get("offset", 0.0), pitch_adjust=fit.get("pitch_adjust", 0.0),
                   bar_top=fit.get("bar_top"))

    def center_x(self, i: int) -> float:
        return self.first_center_x + i * self.pitch

    def region(self, i: int) -> tuple[int, int, int, int]:
        cx = self.center_x(i)
        return int(round(cx - self.width / 2)), self.y, self.width, self.height

    def window(self, i: int, bar=None) -> tuple[int, int, int, int]:
        """
        The unit crop. With the unit's health bar it is anchored to it
        (src/vision/board.anchored); without (anvils, hidden bars in combat), the
        same window anchored to the bar a unit in this slot would have: where the
        bar search expects it to start (expected_left) and at the game's usual bar
        height (bar_top). Hamza, 2026-11-26: bar-less crops were cut 15 px higher than
        the bar-anchored ones the classifier learned from, and off by the arena's
        bench offset. Same size either way.
        """
        from src.vision.unit_bar import Bar, expected_left
        x, y, w, h = self.region(i)
        half = int(self.win.get("half_width", w // 2))
        top = int(self.win.get("pad_top", 0))
        if bar is None:
            left = int(round(expected_left(self.center_x(i))))
            bar = Bar(left, left + BAR_WIDTH, int(round(self.bar_top)))
        return anchored(bar, half, h + top)

    def crop(self, frame: np.ndarray, i: int) -> np.ndarray:
        x, y, w, h = self.region(i)
        return frame[y:y + h, x:x + w]

    def slot_changes(self, before: np.ndarray, after: np.ndarray) -> list[float]:
        """Mean absolute pixel change in each slot between two frames."""
        return [
            float(np.abs(self.crop(after, i).astype(np.int16)
                         - self.crop(before, i).astype(np.int16)).mean())
            for i in range(self.slots)
        ]

    def covered(self, frame: np.ndarray) -> list[bool]:
        """
        True for slots hidden behind a tooltip (hovering a shop card or unit
        opens a near-black panel over part of the bench).
        """
        return [
            bool((self.crop(frame, i).max(axis=2) < 45).mean() > 0.35)
            for i in range(self.slots)
        ]

    def has_health_bar(self, frame: np.ndarray, i: int) -> bool:
        """True if the slot shows the green health bar drawn above a bench unit."""
        top = self.crop(frame, i)[:40].astype(np.int16)
        b, g, r = top[..., 0], top[..., 1], top[..., 2]
        return int(((g > 150) & (r < 120) & (b < 120)).sum()) > 40


# Bench health bars' tops lie in this band (board bars end at y 619, bench bars start ~654).
_FIT_BAND = (300, 640, 1320, 120)        # x, y, w, h
FIT_MIN_BARS = 15
# fit_bench stops decoding once it has this many bars, spread over at least FIT_ENOUGH_SLOTS
# slots with 5+ bars each (about 15-25 frames; 40 at most, FIT_FRAMES)
FIT_ENOUGH, FIT_ENOUGH_SLOTS = 80, 5


def bench_bar_offsets(frame: np.ndarray, bench: "BenchSlots | None" = None,
                      tops: list | None = None) -> list[tuple[int, float]]:
    """
    (slot, how far right of where the calibrated geometry expects it) for every unit
    bar in the bench band, in slot-centre pixels: each bar goes to the slot whose
    expected bar start is nearest, within half a slot. tops: gets each such bar's top.
    """
    from src.vision.unit_bar import Bar, _CFG, expected_left, green_bars_at, is_unit_bar, star_scores_many
    bench = bench or BenchSlots()
    want = [expected_left(bench.center_x(i)) for i in range(bench.slots)]
    lo, hi = _CFG["unit_bar_width"]
    out = []
    bars = [Bar(l, r, t) for l, r, t in green_bars_at(frame, _FIT_BAND) if lo - 8 <= r - l <= hi + 8]
    star_scores_many(frame, bars)                     # every badge in one matrix product (cached)
    for bar in bars:
        left, top = bar.left, bar.top
        if not is_unit_bar(frame, bar):
            continue
        k = min(range(bench.slots), key=lambda i: abs(left - want[i]))
        dx = left - want[k]
        if abs(dx) <= bench.pitch / 2:
            out.append((k, dx / (1.0 + _CFG["x_lean"])))
            if tops is not None:
                tops.append(top)
    return out


def fit_bench(frames, cfg: dict | None = None) -> dict:
    """
    A game's bench geometry from its own planning frames (home board): the offset and
    spacing that best line the slots up with where its units' bars are. Per slot the
    median offset (slots with 3+ bars), then a straight line over the slots, weighted by
    bar count; with bars in fewer than 3 slots only the offset. Too few bars (< 15):
    no change. Also the median bar top (where bar-less windows are anchored).
    Returns {"offset", "pitch_adjust", "bar_top", "bars"} for BenchSlots.fitted().
    frames may be a lazy iterable (decoding on demand): it is read only until the fit has
    enough bars (FIT_ENOUGH over FIT_ENOUGH_SLOTS slots), so pass frames in spread_order.
    """
    bench = BenchSlots(cfg)
    by_slot: dict[int, list[float]] = {}
    tops: list[int] = []
    for frame in frames:
        if frame is None:
            continue
        for k, dx in bench_bar_offsets(frame, bench, tops):
            by_slot.setdefault(k, []).append(dx)
        if (len(tops) >= FIT_ENOUGH
                and sum(len(v) >= 5 for v in by_slot.values()) >= FIT_ENOUGH_SLOTS):
            break
    n = sum(len(v) for v in by_slot.values())
    if n < FIT_MIN_BARS:
        return {"offset": 0.0, "pitch_adjust": 0.0, "bar_top": None, "bars": n}
    used = {k: v for k, v in by_slot.items() if len(v) >= 3}
    if len(used) >= 3:
        ks = np.array(sorted(used), dtype=float)
        meds = np.array([np.median(used[int(k)]) for k in ks])
        w = np.sqrt([len(used[int(k)]) for k in ks])
        slope, offset = np.polyfit(ks, meds, 1, w=w)
    else:
        offset, slope = float(np.median([d for v in by_slot.values() for d in v])), 0.0
    return {"offset": round(float(offset), 1), "pitch_adjust": round(float(slope), 2),
            "bar_top": round(float(np.median(tops)), 1), "bars": n}


FIT_FRAMES = 40


def spread_order(items: list, n: int = FIT_FRAMES) -> list:
    """
    Up to n items spread over the whole list, in an order whose every prefix is spread too
    (middle, quarters, eighths...: van der Corput), so that a fit stopping early has still
    seen the whole game.
    """
    if not items:
        return []
    out, seen, j = [], set(), 1
    while len(out) < min(n, len(items)) and j < 64 * n:
        x, f, k = 0.0, 0.5, j
        while k:
            x, k, f = x + f * (k & 1), k >> 1, f / 2
        i = int(x * len(items))
        if i not in seen:
            seen.add(i)
            out.append(items[i])
        j += 1
    return out


def fit_path(states_path) -> "Path":
    """Where a game's bench fit is kept: game_XX.bench.json beside its game_XX.jsonl."""
    from pathlib import Path
    p = Path(states_path)
    return p.with_name(p.name.split(".")[0] + ".bench.json")


def game_bench(states_path) -> BenchSlots:
    """The bench as fitted for this game by read_units.py (the calibrated one if never fitted)."""
    import json
    p = fit_path(states_path)
    return BenchSlots.fitted(json.loads(p.read_text(encoding="utf-8")) if p.exists() else None)
