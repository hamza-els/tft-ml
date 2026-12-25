"""
Read every unit on the player's own board and bench from one frame.

Only meaningful on own-board planning frames (see src/vision/arena.py): during
combat units walk off their hexes, and away/scouting frames show someone
else's board.

For each board hex and bench slot with a unit's health bar over it (occupied()):
  name   the unit classifier's best guess (src/vision/unit_classifier.py);
         a window it calls "_none" (no unit) is left out
  p      the classifier's confidence in that guess, 0-1
  star   1-3 from the badge left of the health bar, None if hidden
  items  item IDs under the bar, left to right (None = an item we have no
         template for)

Positions: "at" is "h<row><col>" for a board hex (row 0 = front row) or
"s<slot>" for a bench slot (0 = leftmost), the same ids as the unit crops.
A unit whose bar no hex claimed (being dragged, off its hex: loose_bars())
gets the nearest free hex; its position is then approximate. A champion
riding the Big Furry Friend has its own bar just above the BFF's
(rider_bars()): it is "h<row><col>r", on the BFF's hex.

A position under a tooltip panel, or whose crop the classifier calls
"_covered", comes back as {"at": ..., "covered": True}: unknown, not empty.
"""

import cv2
import numpy as np

from src.state.game_data import split_form
from src.vision.bench import BenchSlots
from src.vision.board_counter import BoardCounter
from src.vision.tooltip import CFG as TOOLTIP_CFG, covered_share, panel_in_crop, tooltip_boxes
from src.vision.board import BoardHexes
from src.utils.config import vision_cfg
from src.vision.unit_bar import (Bar, UnitItemReader, bench_bar, board_bar, expected_left, frame_cache, green_bars_at,
                                 is_unit_bar, prefetch_star_scores,
                                 star_levels, star_scores)
from src.vision.unit_classifier import BENCH_OBJECTS, SLOT_WEIGHTS, UnitClassifier

NONE = "_none"
COVERED = "_covered"      # label: the crop is hidden behind a tooltip
RIDDEN = "Big Furry Friend"   # the unit a rider ("h<row><col>r") sits on
UNKNOWN = "_unknown"          # label: a unit, but which one can't be told


class UnitReader:
    """
    Two models (Hamza, 2026-12-23): `classifier` reads the units found by their health bar, `slot_classifier`
    every bench slot, bar or not (read_slots; trained with bar-less bench crops, a little worse on units with
    a bar). None when its file isn't there: the bench is then read by the bars alone.
    """

    def __init__(self, classifier: UnitClassifier | None = None):
        self.board, self.bench = BoardHexes(), BenchSlots()
        self.classifier = classifier or UnitClassifier()
        self.slot_classifier = UnitClassifier(SLOT_WEIGHTS) if SLOT_WEIGHTS.exists() else None
        self.items = UnitItemReader()
        self.counter = BoardCounter()

    def with_grown(self, frame: np.ndarray, fixed: list, loose: list) -> tuple[list, list]:
        """Raised bars (raised_bars) whose crop reads as a champion that grows join the hexes' own units."""
        high = raised_bars(frame, self.board, [f for f in fixed if f[0][0] == "h"])
        if not high:
            return fixed, loose
        probs = self.classifier.probabilities([frame[max(0, y):y + h, max(0, x):x + w] for _, (x, y, w, h), _ in high])
        rules = [rule for p in probs for rule in [_rule(self.classifier.classes[int(np.argmax(p))], float(p.max()))]]
        high = [f for f, rule in zip(high, rules) if rule and rule["rise"][0] <= _rise(self.board, f) <= rule["rise"][1]]
        spots = {at for at, _, _ in high}
        return fixed + high, [f for f in loose if f[0] not in spots and not any(_same_bar(f[2], b) for _, _, b in high)]

    def read_counter(self, frame: np.ndarray) -> list[int | None] | None:
        """The game's "units / team size" counter as [units, team size] (None where unreadable)."""
        if not self.counter.available():
            return None
        return list(self.counter.read(frame))

    def covered(self, frame: np.ndarray) -> list[str]:
        """Positions whose window is largely under a tooltip panel (src/vision/tooltip.py)."""
        boxes = _boxes(frame)
        if not boxes:
            return []
        share = TOOLTIP_CFG["covered_share"]
        out = [f"h{r}{c}" for r, c in self.board.hexes()
               if covered_share(boxes, self.board.window(r, c)) >= share]
        out += [f"s{i}" for i in range(self.bench.slots)
                if covered_share(boxes, self.bench.window(i)) >= share]
        return out

    def read_slots(self, frame: np.ndarray, dx: int = 0) -> list[list | None]:
        """
        Every bench slot by its place alone, health bar or not (Hamza, 2026-12-22: the game hides
        most bench bars mid-fight): [name, p] per slot, name a champion, a bench object (anvils),
        "_none" (empty) or "_unknown"; None under a tooltip or panel. dx: align_slots().
        """
        boxes, share = _boxes(frame), TOOLTIP_CFG["covered_share"]
        crops = slot_crops(frame, self.bench, dx)
        windows = [self.bench.window(i) for i in range(self.bench.slots)]
        hidden = [panel_in_crop(c) or bool(boxes) and covered_share(boxes, (x + dx, y, w, h)) >= share
                  for c, (x, y, w, h) in zip(crops, windows)]
        probs = self.slot_classifier.probabilities(crops)
        return [None if hid else [split_form(self.slot_classifier.classes[int(np.argmax(p))])[0], round(float(np.max(p)), 3)]
                for hid, p in zip(hidden, probs)]

    def read(self, frame: np.ndarray, bench_only: bool = False) -> list[dict]:
        """
        Units seen on the board and bench. A position under a tooltip is
        returned as {"at": ..., "covered": True} instead: nothing can be said
        about it (a hidden bar would otherwise read as an empty hex).
        bench_only: the bench slots only (combat frames: Hamza, 2026-11-25, the bench
        still changes in combat, the board is not wanted there).
        """
        covered = {at for at in self.covered(frame) if not bench_only or at[0] == "s"}
        units = [{"at": at, "covered": True} for at in sorted(covered)]
        fixed, loose = occupied_split(frame, self.board, self.bench)
        if bench_only:
            fixed, loose = [f for f in fixed if f[0][0] == "s"], []
        else:
            fixed, loose = self.with_grown(frame, fixed, loose)
        loose_ids = {id(bar) for _, _, bar in loose}
        found = [f for f in fixed + loose if f[0] not in covered]
        if not found:
            return units
        crops = [frame[max(0, y):y + h, max(0, x):x + w] for _, (x, y, w, h), _ in found]
        # a tooltip over the unit's own crop (the bar above it still shows): covered, not read
        panel = [panel_in_crop(c) for c in crops]
        units += [{"at": at, "covered": True} for (at, _, _), p in zip(found, panel) if p]
        found = [f for f, p in zip(found, panel) if not p]
        crops = [c for c, p in zip(crops, panel) if not p]
        if not found:
            return units
        probs = self.classifier.probabilities(crops)
        # a crop found by its health bar is a unit, never a bench object (anvils have no bar)
        objects = [i for i, c in enumerate(self.classifier.classes) if c in BENCH_OBJECTS]
        if objects:
            probs = probs.copy()
            probs[:, objects] = 0.0
            probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-9)
        keep = []
        for (at, _, bar), p in zip(found, probs):
            k = int(np.argmax(p))
            name = self.classifier.classes[k]
            if name == NONE:
                continue
            if name == COVERED:
                units.append({"at": at, "covered": True})
                continue
            keep.append((at, bar, name, float(p[k])))
        # The lower unit of a stacked pair is the BFF (Hamza: bottom bar = BFF): the rider sitting on it
        # often fills its crop (held out, 11 of 18 BFF crops under a Rengar read as Rengar, BFF second),
        # so it is taken as the BFF whenever the BFF is among the model's top 3 for it.
        ridden = self.classifier.classes.index(RIDDEN) if RIDDEN in self.classifier.classes else None
        has_rider = {at[:-1] for at, _, _, _ in keep if at.endswith("r")}
        p_of = {at: p for (at, _, _), p in zip(found, probs)}
        if ridden is not None:
            keep = [(at, bar, RIDDEN, float(p_of[at][ridden]))
                    if at in has_rider and name != RIDDEN and ridden in np.argsort(-p_of[at])[:3]
                    else (at, bar, name, prob) for at, bar, name, prob in keep]
        # A stacked bar is only a rider when the unit under it reads as the BFF; otherwise
        # (a unit dragged over another) it is treated like any loose bar, as before.
        below = {at: name for at, _, name, _ in keep}
        loose_ids |= {id(bar) for at, bar, _, _ in keep if at.endswith("r") and below.get(at[:-1]) != RIDDEN}
        # Hamza (2026-11-23): the BFF always carries a rider. Without a rider bar above it the
        # two bars overlap (or one is hidden) and the crop can't say whose bar it is: a unit, name unknown.
        keep = [(at, bar, UNKNOWN if name == RIDDEN and at + "r" not in below else name, prob)
                for at, bar, name, prob in keep]
        # A unit behind a tall champion has a crop full of him: of two overlapping ones the less sure is some unit.
        for i in behind_tall(keep):
            at, bar, name, prob = keep[i]
            keep[i] = (at, bar, UNKNOWN, prob)
            p_of[at] = np.where(np.array(self.classifier.classes) == name, 0.0, p_of[at])
        # A tall champion stands under its bar, not where a unit of usual height with that bar would.
        for i, (at, bar, name, prob) in enumerate(keep):
            if name in _TALL["names"] and prob >= _TALL["min_p"]:
                spot = under_tall_bar(bar, self.board, self.bench, {k[0][:3] for j, k in enumerate(keep) if j != i} | covered)
                if spot:
                    keep[i] = (spot, bar, name, prob)
                    p_of[spot] = p_of[at]
                    loose_ids.discard(id(bar))
        # Items of every unit in the frame in one batched model call.
        items = self.items.read_many(frame, [bar for _, bar, _, _ in keep])
        stars = star_levels(frame, [bar for _, bar, _, _ in keep])
        for (at, bar, name, prob), held, star in zip(keep, items, stars):
            # the model's next two guesses, for cleaning to fall back on (units.py step 7)
            # (two forms of one champion are one guess: "Akali (K/DA)" / "Akali (True Damage)")
            by_name: dict[str, float] = {}
            for c, v in zip(self.classifier.classes, p_of[at]):
                by_name[split_form(c)[0]] = by_name.get(split_form(c)[0], 0.0) + float(v)
            name, form = split_form(name)
            if form:
                prob = by_name[name]
            alt = [[n, round(v, 3)] for n, v in sorted(by_name.items(), key=lambda t: -t[1])[:3] if n != name and v >= 0.02][:2]
            units.append({
                "at": at,
                "name": name,
                **({"form": form} if form else {}),
                "p": round(prob, 3),
                **({"alt": alt} if alt else {}),
                "star": star,
                "items": held,
                **({"loose": True} if id(bar) in loose_ids else {}),
            })
        return units


def _boxes(frame: np.ndarray) -> list:
    """tooltip_boxes, looked for once per frame."""
    cache = frame_cache(frame)
    if "tooltips" not in cache:
        cache["tooltips"] = tooltip_boxes(frame)
    return cache["tooltips"]


def slot_crops(frame: np.ndarray, bench: BenchSlots, dx: int = 0) -> list[np.ndarray]:
    """The nine bench slots' bar-less windows, moved dx px sideways (another player's arena)."""
    out = []
    for s in range(bench.slots):
        x, y, w, h = bench.window(s)
        out.append(frame[max(0, y):y + h, max(0, x + dx):x + dx + w])
    return out


AWAY_SHIFTS = range(-100, 101, 10)      # px a visitor's bench can sit off on other arenas (seen: ~75)


def align_slots(frames: list[np.ndarray], known: dict[int, str], bench: BenchSlots, classifier,
                shifts=AWAY_SHIFTS) -> tuple[int, float]:
    """
    (shift, share of the known bench units read right at it) over up to 3 frames of one fight.
    known: slot -> champion, his bench before the fight. Of equally good shifts the middle one. A low share
    also means the bench shown is not his (a fight he only watches).
    """
    frames, shares = frames[:3], {}
    if not known or not frames:
        return 0, 0.0
    for dx in sorted(shifts):
        crops = [c for f in frames for c in slot_crops(f, bench, dx)]
        names = [split_form(classifier.classes[int(np.argmax(p))])[0] for p in classifier.probabilities(crops)]
        hit = sum(names[k * bench.slots + s] == n for k in range(len(frames)) for s, n in known.items())
        shares[dx] = hit / (len(known) * len(frames))
    top = max(shares.values())
    good = [dx for dx, v in shares.items() if v == top]
    return (good[len(good) // 2], top) if top else (0, 0.0)


ARENA_BAND = (300, 690, 1300, 180)      # x, y, w, h: the ground around the bench
SAME_ARENA = 12.0        # scenery_change below this is the same arena under the same camera (another one: 20+)


def scenery(frame: np.ndarray) -> np.ndarray:
    """A small picture of the ground around the bench, to tell one arena from another (scenery_change)."""
    x, y, w, h = ARENA_BAND
    return cv2.resize(frame[y:y + h, x:x + w], (26, 6), interpolation=cv2.INTER_AREA).astype(np.int16)


def scenery_change(a: np.ndarray, b: np.ndarray) -> float:
    """How far two sceneries differ: the median over their cells, so units and effects don't count."""
    return float(np.median(np.abs(a - b).max(axis=2)))


def occupied(frame: np.ndarray, board: BoardHexes, bench: BenchSlots) -> list[tuple[str, tuple, Bar]]:
    """All positions with a unit: occupied_split()'s two lists together."""
    fixed, loose = occupied_split(frame, board, bench)
    return fixed + loose


def occupied_split(frame: np.ndarray, board: BoardHexes,
                   bench: BenchSlots) -> tuple[list[tuple[str, tuple, Bar]], list[tuple[str, tuple, Bar]]]:
    """
    (position id, crop window, health bar) for every hex and bench slot with
    an own unit's health bar over it (src/vision/unit_bar.find_bar: the bar
    lined up with the position, with a star badge on its left).

    This replaced a fixed band at the top of each window: short champions
    draw their bar lower and were missed (a quarter of the units on the
    nearest row), while the band picked up the Little Legend's nameplate,
    green spell effects and the cursor.

    Returns (claimed by their own hex or slot, loose_bars()). Loose ones are
    not always board units: a unit dragged from the bench floats over the
    board but is not on it until dropped, so cleaning only keeps a loose
    reading where the board counter says the board is short.
    """
    # every green bar where any hex or slot looks for one, badge-scored in one batch first
    prefetch_star_scores(frame, _search_box(board, bench))
    out = []
    for r, c in board.hexes():
        bar = board_bar(frame, board, r, c)
        if bar is not None:
            out.append((f"h{r}{c}", board.window(r, c, bar), bar))
    out = rider_bars(frame, board, out)
    for i in range(bench.slots):
        bar = bench_bar(frame, bench, i)
        if bar is not None:
            out.append((f"s{i}", bench.window(i, bar), bar))
    return out, loose_bars(frame, board, [o for o in out if o[0][0] == "h"])


_BAR_CFG = vision_cfg["unit_bar"]


def _search_box(board: BoardHexes, bench: BenchSlots) -> tuple[int, int, int, int]:
    """x, y, w, h around every zone unit_bar.find_bar searches (all hexes and slots) and the loose zone."""
    spots = [(board.center(r, c)[0], board.region(r, c)[1]) for r, c in board.hexes()]
    spots += [(bench.center_x(i), bench.region(i)[1]) for i in range(bench.slots)]
    x0 = min(expected_left(cx) for cx, _ in spots) - 40
    x1 = max(expected_left(cx) for cx, _ in spots) + 110
    y0 = min(top for _, top in spots) - _BAR_CFG["search_above"]
    y1 = max(top for _, top in spots) + _BAR_CFG["search_below"]
    lx, ly, lw, lh = _BAR_CFG["loose"]["zone"]
    x0, y0, x1, y1 = min(x0, lx), min(y0, ly), max(x1, lx + lw), max(y1, ly + lh)
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)
_LOOSE = _BAR_CFG["loose"]
_RIDER = _BAR_CFG["rider"]
_GROWN = _BAR_CFG["grown"]
_TALL = _BAR_CFG["tall"]


def _badged_bars(frame: np.ndarray) -> list[Bar]:
    """Every green bar in the board area with a star badge on its left (a unit's, not a nameplate)."""
    x0, y0, w, h = _LOOSE["zone"]
    out = []
    for left, right, top in green_bars_at(frame, (x0, y0, w, h)):
        bar = Bar(left, right, top)
        if is_unit_bar(frame, bar):
            out.append(bar)
    return out


def rider_bars(frame: np.ndarray, board: BoardHexes,
               claimed: list[tuple[str, tuple, Bar]]) -> list[tuple[str, tuple, Bar]]:
    """
    The champion riding a Big Furry Friend (Sprykin) has its own bar just
    above the BFF's (config unit_bar.rider), and the hex claims the BFF's.
    Hamza (2026-11-23): top bar = the rider, bottom bar = Big Furry Friend.
    Before this the hex behind took the rider's bar as its own unit (12 of 39
    pairs) or it went loose to some free hex (27).

    The pair confuses the hexes either way: on 39 labelled pairs the BFF's hex
    took the BFF's bar in 14, another hex took the rider's in 12, and neither
    bar was taken in 13. So pairs are found among all badged bars (claimed or
    not), each pair's lower bar gets the hex it fits best among those no
    other unit holds (as loose bars do), and the two become "h<row><col>"
    (the BFF) and "h<row><col>r" (the rider). Returns the entries, hex claims
    on either bar replaced.
    """
    (dy0, dy1), (dx0, dx1) = _RIDER["dy"], _RIDER["dx"]
    (ty0, ty1), (tx0, tx1) = _RIDER["tight_dy"], _RIDER["tight_dx"]
    hexes = [o for o in claimed if o[0][0] == "h"]
    bars = [b for _, _, b in hexes]
    claimed_bars = list(bars)
    bars += [b for b in _badged_bars(frame) if not any(_same_bar(b, t) for t in bars)]
    # all other green bars: a tightly stacked rider's has no badge of its own (below)
    x0, y0, w, h = _LOOSE["zone"]
    plain = [Bar(*g) for g in green_bars_at(frame, (x0, y0, w, h))]
    plain = [b for b in plain if not any(_same_bar(b, t) for t in bars)]
    pairs, taken, high = [], set(), set()
    for low in sorted(bars, key=lambda b: -b.top):                  # lowest on screen first
        if id(low) in taken:
            continue
        ups = [b for b in bars if b is not low and id(b) not in taken
               and dy0 <= b.top - low.top <= dy1 and dx0 <= b.left - low.left <= dx1]
        if not ups:
            # Tight stack (2026-11-24, Cu-Mg0jpCSs/game_02): the rider's bar only ~5 px over the
            # BFF's, sharing the one badge (by the lower bar), so the upper bar may have none of its own.
            ups = [b for b in bars + plain if b is not low and id(b) not in taken
                   and ty0 <= b.top - low.top <= ty1 and tx0 <= b.left - low.left <= tx1]
        if not ups and "high_dy" in _RIDER and not any(b is low for b in claimed_bars):
            # High stack: the BFF's bar too high for any hex (loose), its rider's far above it, also loose.
            (hy0, hy1), (hx0, hx1) = _RIDER["high_dy"], _RIDER["high_dx"]
            ups = [b for b in bars if b is not low and id(b) not in taken and not any(b is c for c in claimed_bars)
                   and hy0 <= b.top - low.top <= hy1 and hx0 <= b.left - low.left <= hx1]
            if len(ups) == 1:
                high.add(id(low))
        if len(ups) == 1:
            taken |= {id(low), id(ups[0])}
            pairs.append((low, ups[0]))
    if not pairs:
        return claimed
    keep = [o for o in claimed if id(o[2]) not in taken]
    used = {(int(at[1]), int(at[2])) for at, _, _ in keep if at[0] == "h"}
    out = []
    for low, up in pairs:
        # a high stack's BFF bar sits ~85 px over its hex's usual bar spot: find the hex from there
        drop = _RIDER.get("high_drop", 0) if id(low) in high else 0
        spot = _nearest_free_hex(board, Bar(low.left, low.right, low.top + drop), used, _LOOSE)
        if spot is None:            # nowhere to put it: leave the hexes' own claims as they were
            keep += [o for o in claimed if o[2] is low or o[2] is up]
            continue
        used.add(spot)
        r, c = spot
        # A high stack's rider bar floats far above the rider, whose crop would show grass: cut it
        # where a usual rider's bar sits (config dy/dx: ~21 px over and ~6 px left of the BFF's).
        at_bar = up if id(low) not in high else Bar(low.left - 6, low.right - 6, low.top - 21)
        out += [(f"h{r}{c}", board.window(r, c, low), low), (f"h{r}{c}r", board.window(r, c, at_bar), up)]
    return keep + out


def _same_bar(a: Bar, b: Bar) -> bool:
    return abs(a.left - b.left) <= 3 and abs(a.top - b.top) <= 3


def _rule(name: str, p: float) -> dict | None:
    """The config rule under which a champion's bar may hang this high, None if the crop isn't surely one of them."""
    return next((rule for rule in (_GROWN, _TALL) if name in rule["names"] and p >= rule["min_p"]), None)


def _rise(board: BoardHexes, found: tuple[str, tuple, Bar]) -> float:
    """How far a unit's bar is over its hex's usual bar spot."""
    r, c = int(found[0][1]), int(found[0][2])
    return board.region(r, c)[1] + _LOOSE["bar_top"][r] - found[2].top


def raised_bars(frame: np.ndarray, board: BoardHexes,
                claimed: list[tuple[str, tuple, Bar]]) -> list[tuple[str, tuple, Bar]]:
    """
    Bars no hex claimed that hang over a free hex's column, config unit_bar.grown.rise px above its usual bar
    spot: a champion that grows during the game (Dr. Mundo with Record Mogul). Before 2026-12-24 the front
    row's were above the searched area and the second row's went loose to a hex of the front row. The reader
    keeps one only when the crop reads as such a champion.
    """
    rules = [rule for rule in (_GROWN, _TALL) if rule["names"]]
    if not rules:
        return []
    lo, hi = min(rule["rise"][0] for rule in rules), max(rule["rise"][1] for rule in rules)
    taken = [bar for _, _, bar in claimed]
    used = {at[:3] for at, _, _ in claimed}
    out = []
    for left, right, top in green_bars_at(frame, tuple(_GROWN["zone"])):
        bar = Bar(left, right, top)
        if any(_same_bar(bar, t) for t in taken) or not is_unit_bar(frame, bar):
            continue
        for r, c in board.hexes():
            rise = board.region(r, c)[1] + _LOOSE["bar_top"][r] - top
            if (f"h{r}{c}" not in used and lo <= rise <= hi
                    and abs(left - expected_left(board.center(r, c)[0])) <= _BAR_CFG["max_dx"]):
                used.add(f"h{r}{c}")
                out.append((f"h{r}{c}", board.window(r, c, bar), bar))
                break
    return out


def under_tall_bar(bar: Bar, board: BoardHexes, bench: BenchSlots, used: set[str]) -> str | None:
    """The free hex or bench slot a tall champion with this bar stands on (config unit_bar.tall), None if none fits."""
    lo, hi = _TALL["rise"]
    spots = [(f"h{r}{c}", expected_left(board.center(r, c)[0]), board.region(r, c)[1] + _LOOSE["bar_top"][r]) for r, c in board.hexes()]
    spots += [(f"s{i}", expected_left(bench.center_x(i)), bench.bar_top) for i in range(bench.slots)]
    fits = [(abs(bar.left - left), at) for at, left, top in spots
            if lo <= top - bar.top <= hi and abs(bar.left - left) <= _TALL["max_dx"] and at not in used]
    return min(fits)[1] if fits else None


def behind_tall(keep: list[tuple[str, Bar, str, float]]) -> list[int]:
    """Which of these units read as a tall champion only because he stands before them (config unit_bar.tall.overlap)."""
    tall = [(i, bar, prob) for i, (_, bar, name, prob) in enumerate(keep) if name in _TALL["names"]]
    dx, dy = _TALL["overlap"]
    return [i for i, bar, prob in tall
            if any((other, j) > (prob, i) and abs(bar.left - b.left) <= dx and abs(bar.top - b.top) <= dy
                   for j, b, other in tall if j != i)]


def _nearest_free_hex(board: BoardHexes, bar: Bar, used: set, cfg: dict) -> tuple[int, int] | None:
    """The unclaimed hex whose usual bar position is nearest this bar, within cfg["max_distance"] px."""
    best = None
    for r, c in board.hexes():
        if (r, c) in used:
            continue
        cx, _ = board.center(r, c)
        dx = bar.left - expected_left(cx)
        dy = bar.top - (board.region(r, c)[1] + cfg["bar_top"][r])
        d = float(np.hypot(dx, dy))
        if d <= cfg["max_distance"] and (best is None or d < best[0]):
            best = (d, (r, c))
    return best[1] if best else None


def loose_bars(frame: np.ndarray, board: BoardHexes,
               claimed: list[tuple[str, tuple, Bar]]) -> list[tuple[str, tuple, Bar]]:
    """
    Units on the board whose bar no hex claimed: a unit being dragged (it
    floats between hexes, often right over another unit, which kept its own
    bar), or one standing off its hex. Each hex only takes the bar closest to
    where its own bar should be, so these were lost, while the game's board
    counter still counted them: on 200 frames where the counter showed more
    units than were read, 104 had such a bar.

    Every bar with a star badge in the board area that matches no claimed
    bar is given the nearest hex nobody claimed (its position is approximate)
    and a crop anchored to it, so it is classified on its own.
    """
    cfg = _LOOSE
    x0, y0, w, h = cfg["zone"]
    taken = [bar for _, _, bar in claimed]
    used = {(int(at[1]), int(at[2])) for at, _, _ in claimed if at[0] == "h"}
    out = []
    for left, right, top in green_bars_at(frame, (x0, y0, w, h)):
        bar = Bar(left, right, top)
        if any(_same_bar(bar, t) for t in taken):
            continue
        if not is_unit_bar(frame, bar):
            continue
        spot = _nearest_free_hex(board, bar, used, cfg)
        if spot is None:
            continue
        used.add(spot)
        taken.append(bar)
        r, c = spot
        out.append((f"h{r}{c}", board.window(r, c, bar), bar))
    return out
