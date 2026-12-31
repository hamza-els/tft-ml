"""
The health bar drawn above each of the player's units, and what hangs off it:

    [badge][=====green bar=====]
           [item][item][item]

  badge  star level: bronze chevron = 1 star, silver diamond = 2 stars,
         gold double chevron = 3 stars (templates in assets/templates/stars/).
  items  up to three ~25 px icons in a row just under the bar.

The bar is found in the frame rather than assumed from the hex: its height
depends on how tall the unit is, and the camera's perspective pushes it
sideways the further the unit stands from the screen centre. Horizontally it
is predictable (measured on ~3,700 labelled units, within ~9 px):

    bar_left = cx + x_offset + x_lean * (cx - 960)

where cx is the centre of the hex or bench slot. Everything here is in
1920x1080 frame coordinates for the calibrated layout; settings are in
configs/vision_config.yaml under unit_bar.
"""

import functools
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.utils.config import vision_cfg
from src.vision.artifact_art import unit_artifacts

_CFG = vision_cfg["unit_bar"]
_MODEL_PAD = 4            # the item classifier sees the icon with 4 px around it (as the item crops)


@dataclass
class Bar:
    left: int      # x of the first green pixel
    right: int     # x just past the last green pixel
    top: int       # y of the top of the green fill

    def badge_region(self) -> tuple[int, int, int, int]:
        dx, dy, w, h = _CFG["badge"]
        return self.left + dx, self.top + dy, w, h

    def item_regions(self) -> list[tuple[int, int, int, int]]:
        dx, dy, size = _CFG["item_dx"], _CFG["item_dy"], _CFG["item_size"]
        return [(self.left + dx + i * _CFG["item_pitch"], self.top + dy, size, size)
                for i in range(3)]


def expected_left(cx: float) -> float:
    """Where the bar of a unit standing at screen x = cx starts."""
    return cx + _CFG["x_offset"] + _CFG["x_lean"] * (cx - 960)


_GREEN_LO, _GREEN_HI = (0, 151, 0), (129, 255, 129)     # B < 130, G > 150, R < 130


_PURE_HI = (89, 255, 89)    # keeps 94% of a bar's green pixels and 0.5% of the lily pads' (961 bars, one pad)
FULL_WIDTH = 63            # px of a full health bar (961 bars: 59-64, median 63)

_BRIDGE = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))


def _bars_in_mask(mask: np.ndarray, pure=None) -> list[tuple[int, int, int]]:
    """
    Bars in a green mask: (left, right, top). pure(): the same area's mask of
    pure green only, asked for when a blob is too tall for a bar: scenery of
    a duller green (the white lily arena's pads) can touch a bar, and the two
    make one blob. The bar is then looked for in the blob's pure pixels.

    Two things are mended first:
    - gaps of 1-2 px along a row are bridged: tanky units' bars carry dark
      tick marks, and a tick through every row split the bar, so the piece
      left over started ~25 px right of the bar and its badge wasn't found;
    - a blob of two bars stacked a few px apart (a rider's bar over the Big
      Furry Friend's, touching through a half-filled row) is split into its
      bands, each band's own left and top (the badge sits by the lower one).
    """
    if 3 * cv2.countNonZero(mask) < 2 * _CFG["min_width"]:
        return []                          # too few for the area below, even if bridging tripled them (most hexes)
    x0, y0, w0, h0 = cv2.boundingRect(mask)
    # What follows needs no more than that. An even corner: OpenCV numbers the blobs by blocks of two rows, and
    # the bars' order decides which loose bar gets a hex first.
    x0, y0, x1, y1 = max(0, x0 - 2) & ~1, max(0, y0 - 2) & ~1, x0 + w0 + 2, y0 + h0 + 2
    mask = mask[y0:y1, x0:x1]
    strict = None
    if _CFG.get("bridge_gaps", True):
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _BRIDGE)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = []
    for i, (x, y, w, h, area) in enumerate(stats[1:n], start=1):
        if h > 20 and w >= _CFG["min_width"] and pure is not None:      # (a nameplate's green is 12-13 px tall)
            if strict is None:
                strict = pure()[y0:y1, x0:x1]
            inside = np.where(labels[y:y + h, x:x + w] == i, strict[y:y + h, x:x + w], 0).astype(np.uint8)
            out += [(int(x + l), int(x + r), int(y + t)) for l, r, t in _bars_in_mask(inside)]
            continue
        if w < _CFG["min_width"] or h > 12 or area < 2 * w:
            continue
        if h >= 8 and _CFG.get("split_stacked", True):
            bands = _bands(labels[y:y + h, x:x + w] == i)
            if len(bands) > 1:
                out += [(int(x + l), int(x + r), int(y + t)) for l, r, t in bands if r - l >= _CFG["min_width"]]
                continue
        out.append((int(x), int(x + w), int(y)))
    return [(l + x0, r + x0, t + y0) for l, r, t in out]


def _bands(blob: np.ndarray) -> list[tuple[int, int, int]]:
    """
    A blob 8+ rows tall is two bars stacked (one bar is 3-6 rows): split at
    its least filled row, at least 3 rows from either end, when that row is
    clearly emptier than the rest (< 95% of their median fill; the joining
    row was 49-88% filled where the bars were ~91%). A solid block (the
    nameplate's bar) has no such row and stays one. Returns the bands'
    (left, right, top) within the blob; one band: not split.
    """
    fill = blob.sum(1) / blob.shape[1]
    h = len(fill)
    k = 3 + int(np.argmin(fill[3:h - 3])) if h >= 7 else None
    if k is None or fill[k] >= 0.95 * float(np.median(np.delete(fill, k))):
        return [(0, blob.shape[1], 0)]
    out = []
    for lo, hi in ((0, k), (k + 1, h)):
        rows = np.flatnonzero(fill[lo:hi] > 0)
        cols = np.flatnonzero(blob[lo:hi].any(0))
        if len(rows) >= 3 and len(cols):
            out.append((int(cols[0]), int(cols[-1]) + 1, lo + int(rows[0])))
    return out if len(out) == 2 else [(0, blob.shape[1], 0)]


def green_bars(img: np.ndarray) -> list[tuple[int, int, int]]:
    """Own (green) health bars in an image: (left, right, top) in image coordinates."""
    return _bars_in_mask(cv2.inRange(img, _GREEN_LO, _GREEN_HI), lambda: cv2.inRange(img, _GREEN_LO, _PURE_HI))


def green_bars_at(frame: np.ndarray, region: tuple[int, int, int, int]) -> list[tuple[int, int, int]]:
    """
    green_bars(frame[region]), in frame coordinates, from the frame's green
    mask made once per frame (the same pixels, so the same bars): making it
    per hex and bench slot was most of the bar search's time.
    """
    x, y, w, h = region
    x, y = max(0, x), max(0, y)
    cache = frame_cache(frame)
    if cache.get("mask") is None:
        cache["mask"] = cv2.inRange(frame, _GREEN_LO, _GREEN_HI)
    area = frame[y:y + h, x:x + w]
    return [(l + x, r + x, t + y) for l, r, t in
            _bars_in_mask(cache["mask"][y:y + h, x:x + w], lambda: cv2.inRange(area, _GREEN_LO, _PURE_HI))]


def is_unit_bar(frame: np.ndarray, bar: Bar) -> bool:
    """
    A green bar is an own unit's when a star badge sits on its left: the
    Little Legend's nameplate bar has a level box there instead. A badge
    scoring at least badge_min_score is enough. A weaker one (down to
    weak_badge_score: mostly the dark bronze 1-star badge on dark ground, or
    one half behind another unit) counts when the bar itself is a unit's:
    unit bars are 3-6 px tall, 56-68 px wide at full health (planning) and
    pure green; nameplate bars are 12 px tall or mint (blue and red ~65-130).
    On 600 planning frames (2026-11-24), 340 bars scored 0.15-0.35; the
    unit-shaped ones looked at were units, and the three nameplates of that
    shape (scores 0.09-0.14, all mint) fail on both counts.
    """
    score = max(star_scores(frame, bar).values(), default=0.0)
    if score >= _CFG["badge_min_score"]:
        return True
    if score < _CFG["weak_badge_score"]:
        return False
    lo, hi = _CFG["unit_bar_width"]
    return lo <= bar.right - bar.left <= hi and _bar_look(frame, bar)


def _bar_look(frame: np.ndarray, bar: Bar) -> bool:
    """A unit's bar by its height and its pure green (is_unit_bar), whatever its width."""
    strip = frame[max(0, bar.top):bar.top + 13, bar.left:bar.right]
    green = cv2.inRange(strip, _GREEN_LO, _GREEN_HI) > 0
    rows = np.concatenate([[False], green.mean(1) > 0.3, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(rows))                # starts and ends of runs of filled rows
    height = int((edges[1::2] - edges[::2]).max()) if len(edges) else 0   # the longest run (a sparse first row is fine)
    hlo, hhi = _CFG["unit_bar_height"]
    if not hlo <= height <= hhi:
        return False
    px = strip[green]
    limit = _CFG["unit_bar_max_blue_red"]
    return bool(len(px)) and float(px[:, 0].mean()) <= limit and float(px[:, 2].mean()) <= limit


def find_bar(frame: np.ndarray, cx: float, top: int) -> Bar | None:
    """
    The health bar of the unit standing at screen x = cx (centre of its hex or
    bench slot), searching from a little above `top` (the top of the hex/slot
    region) downwards. None if there is no own unit there.

    Only bars starting within max_dx of where this position's bar is expected
    count, which rules out the neighbours' bars. A unit's bar always has its
    star badge on the left; the player's Little Legend has a green bar too
    (under its name, with a level box instead of a badge), so a bar without a
    badge is not taken. On 150 frames, 33 of the 35 badge-less bars were the
    Little Legend's (the other two: an effect and a half-hidden bar); every
    bar with a badge that was looked at was a unit's.
    """
    want = expected_left(cx)
    x0, y0 = max(0, int(want) - 40), max(0, top - _CFG["search_above"])
    zone = (x0, y0, int(want) + 110 - x0, top + _CFG["search_below"] - y0)
    near = sorted((abs(l - want), l, r, t) for l, r, t in green_bars_at(frame, zone)
                  if abs(l - want) <= _CFG["max_dx"])
    for _, left, right, top_y in near:
        bar = Bar(left, right, top_y)
        if is_unit_bar(frame, bar):
            return bar
    return _covered_bar(frame, want, zone)


def _covered_bar(frame: np.ndarray, want: float, zone: tuple[int, int, int, int]) -> Bar | None:
    """
    The bar of a unit whose left end and star badge are under something (the
    Little Legend's nameplate, the cursor, an item in the hand): a piece of a
    unit's bar that ends where this position's bar ends. Full bars are
    FULL_WIDTH wide and end within 12 px of that place (961 bars). Returned
    at its full width, so the crop and the items sit where they should.
    """
    slack = _CFG["covered_end_slack"]
    for left, right, top in green_bars_at(frame, zone):
        if (right - left < _CFG["unit_bar_width"][0] and abs(right - FULL_WIDTH - want) <= slack
                and _bar_look(frame, Bar(left, right, top))):
            return Bar(right - FULL_WIDTH, right, top)
    return None


def board_bar(frame: np.ndarray, board, row: int, col: int) -> Bar | None:
    """find_bar for a board hex (board: src.vision.board.BoardHexes)."""
    x, y, w, h = board.region(row, col)
    return find_bar(frame, board.center(row, col)[0], y)


def bench_bar(frame: np.ndarray, bench, slot: int) -> Bar | None:
    """find_bar for a bench slot (bench: src.vision.bench.BenchSlots)."""
    return find_bar(frame, bench.center_x(slot), bench.region(slot)[1])


def crop(frame: np.ndarray, region: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = region
    return frame[max(0, y):y + h, max(0, x):x + w]


def outline_score(frame: np.ndarray, region: tuple[int, int, int, int]) -> float:
    """
    How much an item slot looks like an icon (0-1). Icons have a dark outline
    about 2 px thick; the score is the share of the left, right and bottom
    edges where that outline is dark, provided the scenery just outside is
    clearly lighter (so a dark patch of arena doesn't count). The top edge is
    skipped: the bar's dark underside runs along it. Best over small shifts.
    Scenery scores ~0, most icons 0.5+.
    """
    x, y, size, _ = region
    sx = _CFG["item_slack_x"]
    pad = 2 + sx
    patch = crop(frame, (x - pad, y - pad, size + 2 * pad, size + 2 * pad))
    if patch.shape[:2] != (size + 2 * pad, size + 2 * pad):
        return 0.0
    lines, outside = _outline_pixels(size, sx, pad)
    g = patch.max(axis=2).reshape(-1)
    pairs = g[lines]                                                    # shift, side, the outline's 2 px, along it
    edge = pairs.min(axis=2)
    share = (edge < _CFG["outline_dark"]).mean(axis=2).min(axis=1)
    if not share.any():
        return 0.0
    contrast = np.percentile(g[outside], 75, axis=1) - np.median(edge.reshape(len(edge), -1), axis=1)
    return float(max(share[contrast > _CFG["outline_contrast"]], default=0.0))


@functools.lru_cache(maxsize=4)
def _outline_pixels(size: int, sx: int, pad: int) -> tuple[np.ndarray, np.ndarray]:
    """outline_score's pixels in the flattened patch, per shift: left, right and bottom outline; just outside it."""
    at = np.arange((size + 2 * pad) ** 2).reshape(size + 2 * pad, -1)
    lines, outside = [], []
    for dx in range(-sx, sx + 1):
        for dy in (-1, 0, 1):
            x0, y0 = pad + dx, pad + dy
            x1, y1 = x0 + size - 1, y0 + size - 1
            rows, cols = slice(y0 + 3, y1 - 2), slice(x0 + 3, x1 - 2)
            lines.append([[at[rows, x0], at[rows, x0 + 1]], [at[rows, x1], at[rows, x1 - 1]], [at[y1, cols], at[y1 - 1, cols]]])
            outside.append(np.concatenate([at[rows, x0 - 2], at[y1 + 2, cols]]))
    return np.array(lines), np.array(outside)


def _item_patch(icon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    The icon without its 2 px border (outline and scenery), and a mask that
    leaves out the bottom-centre patch where stacking items (Guinsoo's
    Rageblade, ...) draw their stack counter.
    """
    m = _CFG["item_margin"]
    patch = icon[m:-m, m:-m]
    h, w = patch.shape[:2]
    mask = np.ones((h, w), bool)
    mask[int(h * 0.62):, int(w * 0.25):int(w * 0.75)] = False
    return patch, mask


def _unit(v: np.ndarray) -> np.ndarray:
    v = v - v.mean()
    n = np.linalg.norm(v)
    return v / n if n else v


def item_vec(icon: np.ndarray) -> np.ndarray:
    """
    Shape of an item icon: each colour channel centred and normalised on its
    own, then joined, as a unit vector for correlation. (Centring all channels
    together let the dark frame every emblem shares dominate: Fae and Sprykin
    Emblem scored 0.81.)
    """
    patch, mask = _item_patch(icon)
    p = patch.astype(np.float32)
    return _unit(np.concatenate([_unit(p[..., c][mask]) for c in range(3)]))


def item_vecs(icons: np.ndarray) -> np.ndarray:
    """item_vec of many icons (N, h, w, 3) at once, one per row."""
    m = _CFG["item_margin"]
    _, mask = _item_patch(icons[0])
    p = icons[:, m:-m, m:-m][:, mask].transpose(0, 2, 1).astype(np.float32)      # icon, channel, pixel

    def unit(v):
        v = v - v.mean(axis=-1, keepdims=True)
        n = np.sqrt(np.einsum("...i,...i->...", v, v))[..., None]
        return v / np.where(n > 0, n, 1)
    return unit(unit(p).reshape(len(p), -1))


def item_hue(icon: np.ndarray) -> np.ndarray:
    """Colour of an item icon: hue x saturation histogram, as a unit vector."""
    patch, mask = _item_patch(icon)
    hsv = cv2.cvtColor(np.ascontiguousarray(patch), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], mask.astype(np.uint8), [18, 4], [0, 180, 0, 256]).reshape(-1)
    return hist / (np.linalg.norm(hist) + 1e-6)


def item_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Shape correlation x colour similarity of two icons, 0-1. Icons that share
    a layout but differ in colour (the emblems) are told apart by the second
    factor. On the footage templates: same-item pairs 0.50-0.75, different
    items at most 0.61 (2 of 2,328 pairs above 0.50).
    """
    return float(item_vec(a) @ item_vec(b)) * float(item_hue(a) @ item_hue(b))


def emblem_icon(art: np.ndarray) -> np.ndarray:
    """An emblem's official art at the size and sharpness the game draws it under a health bar."""
    size = _CFG["item_size"]
    return cv2.GaussianBlur(cv2.resize(art, (size, size), interpolation=cv2.INTER_AREA), (0, 0), 0.5)


def gold_frame(patch: np.ndarray, pad: int, size: int) -> float:
    """
    How much an icon has a Radiant item's gold frame, 0-1: the least gold of its four sides, a
    pixel or three in from the edge, best over small shifts. patch: the icon with pad px around it.
    Below the icon only the ends count (stack counters cover the middle).
    """
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    gold = (hsv[..., 0] >= 14) & (hsv[..., 0] <= 34) & (hsv[..., 1] >= 70) & (hsv[..., 2] >= 110)
    if not gold.any():
        return 0.0
    flat, best = gold.reshape(-1), None
    for sides in _gold_pixels(patch.shape[1], patch.shape[0], pad, size):         # per m: the sides are of one length
        least = np.minimum.reduce([flat[side].mean(axis=1) for side in sides])
        best = least if best is None else np.maximum(best, least)
    return float(best.max())


@functools.lru_cache(maxsize=4)
def _gold_pixels(width: int, height: int, pad: int, size: int) -> list[list[np.ndarray]]:
    """gold_frame's pixels in the flattened patch: per distance m from the edge its four sides, a row per shift."""
    at, sx, out = np.arange(width * height).reshape(height, width), _CFG["item_slack_x"], []
    for m in (1, 2, 3):
        sides = [[], [], [], []]
        for dx in range(-sx, sx + 1):
            for dy in (-1, 0, 1):
                x0, x1 = pad + dx + m, pad + dx + size - 1 - m
                y0, y1 = pad + dy + m, pad + dy + size - 1 - m
                for side, px in zip(sides, (at[y0, x0 + 1:x1], at[y0 + 1:y1, x0], at[y0 + 1:y1, x1],
                                            np.r_[at[y1, x0 + 1:x0 + 5], at[y1, x1 - 4:x1]])):
                    side.append(px)
        out.append([np.array(side) for side in sides])
    return out



class UnitItemReader:
    """
    Items held by a unit: the icons under its health bar, matched against the
    templates in assets/templates/unit_items/ (cut from footage by
    scripts/harvest_unit_item_icons.py, so they are the same pixels the game
    draws). Template names are item names where known, else IDs (uitem_XXX);
    "Name__2.png" is a second picture of the same item.

    Radiant items share their art with the normal item (only the frame
    differs), so at this size the two can be confused.

    Emblems (one tile design, a big plain symbol) are found by the shape of their
    official art instead, so a new set's need no footage: on Set 19, 35 of 35 real
    icons of 14 emblems right at 0.86+, the best of 445 other icons 0.75
    (2026-12-23). Colour doesn't help there: the art's tints aren't the game's.
    """

    def __init__(self, folder: Path | None = None, use_model: bool = True, game=None):
        from src.vision.item_classifier import ItemClassifier
        from src.vision.items import _ROOT
        from src.state.game_data import load_game_data
        self.game = game or load_game_data()          # icons of other sets' items are not used
        self.model = ItemClassifier() if use_model and ItemClassifier.available() else None
        base = _ROOT / _CFG["item_templates"]         # every set's, then this set's own (unit_items_set19)
        folders = [Path(folder)] if folder else [base, base.with_name(
            f"{base.name}_{self.game.set_name.removeprefix('TFT').lower()}")]
        self.names: list[str] = []
        shapes, hues = [], []
        for path in (p for f in folders for p in sorted(f.glob("*.png")) if self.game.has_icon(p.stem)):
            img = cv2.imread(str(path))
            if img is not None and img.shape[:2] == (_CFG["item_size"], _CFG["item_size"]):
                self.names.append(self.game.icon_name(path.stem))   # Name__2.png = another picture of Name
                shapes.append(item_vec(img))
                hues.append(item_hue(img))
        self.matrix = np.stack(shapes) if shapes else None
        self.hue_matrix = np.stack(hues) if hues else None
        self.laurel = cv2.imread(str(_ROOT / "assets" / "templates" / "hud" / "radiant_laurel_unit.png")).astype(np.float32)
        self.gold: dict[str, float] = {}                # gold already in the normal item's picture (Sunfire Cape)
        for f in folders:
            for path in f.glob("*.png"):
                name, img = self.game.icon_name(path.stem), cv2.imread(str(path))
                if img is not None and self.game.radiant_of(name):
                    padded = cv2.copyMakeBorder(img, _MODEL_PAD, _MODEL_PAD, _MODEL_PAD, _MODEL_PAD, cv2.BORDER_CONSTANT)
                    self.gold[name] = max(self.gold.get(name, 0.0), gold_frame(padded, _MODEL_PAD, _CFG["item_size"]))
        self.emblems: list[str] = []
        art = []
        for name in sorted(self.game.emblems):
            img = cv2.imread(str(_ROOT / vision_cfg["template_matching"]["item_dir"] / f"{name.replace('/', '-')}.png"))
            if img is not None:
                self.emblems.append(name)
                art.append(item_vec(emblem_icon(img)))
        self.emblem_matrix = np.stack(art) if art else None
        self.artifacts = unit_artifacts(self.game, _MODEL_PAD)

    def shifted_vecs(self, frame: np.ndarray, regions: list[tuple[int, int, int, int]]) -> list[np.ndarray | None]:
        """
        item_vec of each region's icon at every small shift identify() and emblem() look at, all made at
        once: one array per region, None where a shift would leave the frame.
        """
        sx, size = _CFG["item_slack_x"], _CFG["item_size"]
        shifts = [(dx, dy) for dx in range(-sx, sx + 1) for dy in (-1, 0, 1)]
        H, W = frame.shape[:2]
        fits = [w == h == size and x >= sx and y >= 1 and x + sx + size <= W and y + 1 + size <= H for x, y, w, h in regions]
        icons = [frame[y + dy:y + dy + size, x + dx:x + dx + size]
                 for (x, y, _, _), ok in zip(regions, fits) if ok for dx, dy in shifts]
        if not icons:
            return [None] * len(regions)
        vecs = iter(item_vecs(np.stack(icons)).reshape(-1, len(shifts), self.matrix.shape[1] if self.matrix is not None
                                                       else self.emblem_matrix.shape[1]))
        return [next(vecs) if ok else None for ok in fits]

    def emblem(self, frame: np.ndarray, region: tuple[int, int, int, int], shifted: np.ndarray | None = None) -> str | None:
        """The emblem in a slot, by the shape of its official art; None if it is none. shifted: its shifted_vecs()."""
        if self.emblem_matrix is None:
            return None
        if shifted is not None:
            scores = (shifted @ self.emblem_matrix.T).max(axis=0)
            i = int(np.argmax(scores))
            return self.emblems[i] if scores[i] >= _CFG["emblem_min_score"] else None
        x, y, w, h = region
        sx = _CFG["item_slack_x"]
        icons = [crop(frame, (x + dx, y + dy, w, h)) for dx in range(-sx, sx + 1) for dy in (-1, 0, 1)]
        vecs = [item_vec(i) for i in icons if i.shape[:2] == (h, w)]
        if not vecs:
            return None
        scores = (np.stack(vecs) @ self.emblem_matrix.T).max(axis=0)
        i = int(np.argmax(scores))
        return self.emblems[i] if scores[i] >= _CFG["emblem_min_score"] else None

    def scores(self, icon: np.ndarray) -> np.ndarray:
        """item_similarity of an icon against every template."""
        return (self.matrix @ item_vec(icon)) * (self.hue_matrix @ item_hue(icon))

    def identify(self, frame: np.ndarray, region: tuple[int, int, int, int],
                 shifted: np.ndarray | None = None) -> tuple[str | None, float]:
        """Best-matching template name and score, allowing the icon to sit a little off. shifted: its shifted_vecs()."""
        if self.matrix is None:
            return None, 0.0
        x, y, w, h = region
        sx = _CFG["item_slack_x"]
        if shifted is not None:
            hues = np.stack([item_hue(frame[y + dy:y + dy + h, x + dx:x + dx + w])
                             for dx in range(-sx, sx + 1) for dy in (-1, 0, 1)])
            scores = (shifted @ self.matrix.T) * (hues @ self.hue_matrix.T)
            i = int(np.argmax(scores.max(axis=0)))
            top = float(scores[:, i].max())
            return (self.names[i], top) if top > 0 else (None, 0.0)
        best: tuple[str | None, float] = (None, 0.0)
        for dx in range(-sx, sx + 1):
            for dy in (-1, 0, 1):
                icon = crop(frame, (x + dx, y + dy, w, h))
                if icon.shape[:2] != (h, w):
                    continue
                scores = self.scores(icon)
                i = int(np.argmax(scores))
                if scores[i] > best[1]:
                    best = (self.names[i], float(scores[i]))
        return best

    def slots(self, frame: np.ndarray, bar: Bar) -> list[dict]:
        """
        Evidence for each of the three slots: outline score, best template and
        score, "item" (clearly an icon) and "maybe" (some sign of one).

        With the item classifier available (src/vision/item_classifier.py), a
        slot it is very sure about (>= item_model_confidence) takes its
        answer; the template matcher decides the rest (items the model was
        never trained on, unclear icons).
        """
        return self.slots_many(frame, [bar])[0]

    def model_answers(self, frame: np.ndarray, bars: list[Bar]) -> list[list[str | None]]:
        """
        The item classifier's sure answers for every slot of every bar, in one
        batch (one GPU call per frame instead of one per unit); None where it
        isn't sure or no model is available.
        """
        answers = [[None] * 3 for _ in bars]
        if self.model is None or not bars:
            return answers
        p = _MODEL_PAD
        crops, where = [], []
        for b, bar in enumerate(bars):
            for s, (x, y, w, h) in enumerate(bar.item_regions()):
                c = crop(frame, (x - p, y - p, w + 2 * p, h + 2 * p))
                if c.shape[:2] == (h + 2 * p, w + 2 * p):
                    crops.append(c)
                    where.append((b, s))
        for (b, s), (cls, conf) in zip(where, self.model.predict(crops)):
            if conf >= _CFG["item_model_confidence"] and (cls.startswith("_") or self.game.has_icon(cls)):
                answers[b][s] = cls
        return answers

    def slots_many(self, frame: np.ndarray, bars: list[Bar]) -> list[list[dict]]:
        """slots() for several units of one frame, with one batched model call."""
        answers = self.model_answers(frame, bars)
        regions = [r for bar, says in zip(bars, answers) for r, said in zip(bar.item_regions(), says)
                   if not (said or "").startswith("_")]                      # the others are empty for sure
        shifted = dict(zip(regions, self.shifted_vecs(frame, regions)))
        return [self._slots(frame, bar, said, shifted) for bar, said in zip(bars, answers)]

    def read_many(self, frame: np.ndarray, bars: list[Bar]) -> list[list[str | None]]:
        """read() for several units of one frame, with one batched model call."""
        return [[s["name"] for s in sl[:held_count(sl)]] for sl in self.slots_many(frame, bars)]

    def radiant(self, frame: np.ndarray, region: tuple[int, int, int, int], name: str | None) -> str | None:
        """The name, or its Radiant version when the icon has the gold frame and the laurel in its bottom
        right corner (yellow scenery beside a golden icon looks like the frame). Neither the model nor the
        templates know every Radiant item. On Hamza's labels: 54 of 67 Radiant ones, 0 of 2,163 others."""
        if name not in self.gold:
            return name
        x, y, w, h = region
        p = _MODEL_PAD
        patch = crop(frame, (x - p, y - p, w + 2 * p, h + 2 * p))
        if patch.shape[:2] != (h + 2 * p, w + 2 * p):
            return name
        needed = max(_CFG["gold_frame_min"], self.gold[name] + _CFG["gold_frame_over"])
        if gold_frame(patch, p, w) < needed or self.laurel_score(patch, p, w) < _CFG["laurel_min"]:
            return name
        return self.game.radiant_of(name)

    def laurel_score(self, patch: np.ndarray, pad: int, size: int) -> float:
        """How much an icon's bottom right corner looks like the Radiant laurel, best over 3 px either way. patch:
        the icon with pad px around it."""
        a, b, slack = pad + size - self.laurel.shape[0], pad + size, 3
        corner = patch[a - slack:b + slack, a - slack:b + slack].astype(np.float32)
        return float(cv2.matchTemplate(corner, self.laurel, cv2.TM_CCOEFF_NORMED).max())

    def _slots(self, frame: np.ndarray, bar: Bar, model_says: list[str | None], shifted: dict | None = None) -> list[dict]:
        out = self._matched(frame, bar, model_says, shifted)
        for region, slot in zip(bar.item_regions(), out):
            slot["name"] = self.radiant(frame, region, slot["name"])
        return out

    def _matched(self, frame: np.ndarray, bar: Bar, model_says: list[str | None], shifted: dict | None = None) -> list[dict]:
        regions, shifted = bar.item_regions(), shifted or {}
        out = []
        for region, said in zip(regions, model_says):
            # Before the model: it doesn't know the set's emblems (K/DA's was a sure Red Buff).
            emblem = None if (said or "").startswith("_") else self.emblem(frame, region, shifted.get(region))
            if emblem is not None:
                out.append({"outline": None, "name": emblem, "score": None, "item": True, "maybe": True,
                            "by": "emblem"})
                continue
            if said is not None:
                is_item = not said.startswith("_")
                out.append({"outline": None, "name": said if is_item else None, "score": None,
                            "item": is_item, "maybe": is_item, "by": "model"})
                continue
            outline = outline_score(frame, region)
            name, score = self.identify(frame, region, shifted.get(region))
            named = score >= _CFG["item_sure_score"] or (outline >= _CFG["item_min_outline"]
                                                          and score >= _CFG["item_min_score"])
            if not named and outline >= _CFG["item_min_outline"]:       # an artifact never met in footage
                x, y, w, h = region
                p = _MODEL_PAD
                found = self.artifacts.name(crop(frame, (x - p, y - p, w + 2 * p, h + 2 * p)))
                name, named = (found, True) if found else (name, False)
            # An item is a slot that matches an item template. A strong outline
            # with no match used to count too (an item without a template), but
            # on Hamza's labels that rule found 71 false items (dark scenery
            # framed like an icon, match scores 0.04-0.13) and none of 559 real
            # ones: every item seen has a template now. Outline alone is only
            # "some sign of an icon".
            out.append({"outline": outline, "name": name if named else None, "score": score,
                        "item": named,
                        "maybe": outline >= _CFG["item_maybe_outline"] or score >= _CFG["item_maybe_score"]})
        return out

    def read(self, frame: np.ndarray, bar: Bar) -> list[str | None]:
        """
        One entry per item the unit holds, left to right: the item's template
        name, or None for an icon that is there but matches no template.
        """
        slots = self.slots(frame, bar)
        return [s["name"] for s in slots[:held_count(slots)]]


def held_count(slots: list[dict]) -> int:
    """
    How many items a unit holds, from the evidence per slot (left to right).

    Items fill the slots from the left: a slot can only hold an item if every
    slot before it does. So the count is the run of item slots from the left;
    a slot with only some sign of an icon ("maybe") still counts when the slot
    right after it clearly holds one (a half-hidden first item). Something
    that looks like an item further right, after an empty slot, is scenery.
    """
    count = 0
    for i, s in enumerate(slots):
        nxt = slots[i + 1] if i + 1 < len(slots) else None
        if s["item"] or (s["maybe"] and nxt is not None and nxt["item"]):
            count = i + 1
        else:
            break
    return count


_STARS: dict[int, np.ndarray] | None = None
_STAR_MAT: tuple | None = None
_ROOT = Path(__file__).resolve().parents[2]
# Per frame (the last one seen): badge scores by (bar left, bar top), as one bar is checked by its
# hex, by the loose/rider search and for its star level; and the green mask. The frame is kept
# (identity check), so a frame changed in place after scoring would get stale results. One per
# thread: read_units.py reads several frames at once.
_SCORED = threading.local()


def frame_cache(frame: np.ndarray) -> dict:
    cache = getattr(_SCORED, "cache", None)
    if cache is None or cache["frame"] is not frame:
        cache = _SCORED.cache = {"frame": frame, "scores": {}}
    return cache


def star_templates() -> dict[int, np.ndarray]:
    """
    assets/templates/stars/star_<n>.png: the median of hundreds of badges cut
    from footage at the same offset from the bar, so the scenery behind them
    averages out and only the badge remains.
    """
    global _STARS
    if _STARS is None:
        folder = Path(_CFG["star_templates"])
        if not folder.is_absolute():
            folder = _ROOT / folder      # not the working directory: elsewhere no badge matched, so no units
        _STARS = {int(p.stem.split("_")[1]): cv2.imread(str(p)).astype(np.float32)
                  for p in sorted(folder.glob("star_*.png"))}
        if not _STARS:
            raise FileNotFoundError(f"no star templates in {folder}")
    return _STARS


def _star_matrix() -> tuple[list[int], np.ndarray, tuple[int, int]]:
    """Star levels, templates minus their per-channel mean and scaled to unit length (one row
    each), and the template size (h, w): the TM_CCOEFF_NORMED template side."""
    global _STAR_MAT
    if _STAR_MAT is None:
        tmpl = star_templates()
        keys = sorted(tmpl)
        shape = tmpl[keys[0]].shape
        rows = []
        for k in keys:
            t = tmpl[k] - tmpl[k].reshape(-1, 3).mean(0)
            rows.append((t / max(float(np.linalg.norm(t)), 1e-9)).ravel())
        _STAR_MAT = keys, np.stack(rows).astype(np.float32), shape[:2]
    return _STAR_MAT


def _zone(frame: np.ndarray, bar: Bar) -> np.ndarray:
    dx, dy, w, h = _CFG["badge"]
    sx, sy = _CFG["badge_slack"]
    return crop(frame, (bar.left + dx - sx, bar.top + dy - sy, w + 2 * sx, h + 2 * sy))


def star_scores_many(frame: np.ndarray, bars: list[Bar]) -> list[dict[int, float]]:
    """
    star_scores for several bars of one frame. Every badge position of every
    bar is one row of a single matrix product with the templates (normalised
    correlation as cv2.TM_CCOEFF_NORMED, the same numbers to float precision):
    one cv2.matchTemplate per template and bar was ~40% of reading a frame's units.
    """
    cache = frame_cache(frame)["scores"]
    keys, T, (th, tw) = _star_matrix()
    _, _, w, h = _CFG["badge"]
    sx, sy = _CFG["badge_slack"]
    full = (h + 2 * sy, w + 2 * sx)
    todo, zones = [], []
    for bar in bars:
        key = (bar.left, bar.top)
        if key in cache or key in todo:
            continue
        zone = _zone(frame, bar)
        if zone.shape[0] < th or zone.shape[1] < tw:
            cache[key] = {}                          # badge cut off by the screen edge
        elif zone.shape[:2] != full:                 # partly off screen: fewer positions, one at a time
            cache[key] = _star_scores_cv(zone)
        else:
            todo.append(key)
            zones.append(zone)
    if zones:
        z = np.stack(zones).astype(np.float32)                                   # (n, H, W, 3)
        win = np.lib.stride_tricks.sliding_window_view(z, (th, tw), axis=(1, 2))  # (n, py, px, 3, th, tw)
        n, py, px = win.shape[:3]
        flat = win.transpose(0, 1, 2, 4, 5, 3).reshape(n * py * px, th * tw * 3)
        num = (flat @ T.T).astype(np.float64)            # templates are zero-mean: no window mean needed
        # per window: sum and sum of squares from summed-area tables (float64, as OpenCV)
        z64 = z.astype(np.float64)
        def box(a):
            c = np.zeros((n, a.shape[1] + 1, a.shape[2] + 1, 3))
            c[:, 1:, 1:] = a.cumsum(1).cumsum(2)
            return c[:, th:th + py, tw:tw + px] - c[:, :py, tw:tw + px] - c[:, th:th + py, :px] + c[:, :py, :px]
        s1, s2 = box(z64), box(z64 * z64)                # (n, py, px, 3)
        var = (s2.sum(3) - (s1 * s1).sum(3) / (th * tw)).reshape(-1, 1)
        t = np.sqrt(np.maximum(var, 0))
        # as OpenCV: |num| < t -> num / t; up to 1.125 t -> +-1 (rounding); beyond (a flat window) -> 0
        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.where(np.abs(num) < t, num / t, np.where(np.abs(num) < 1.125 * t, np.sign(num), 0.0))
        best = score.reshape(n, py * px, len(keys)).max(1)
        for key, row in zip(todo, best):
            cache[key] = {k: float(v) for k, v in zip(keys, row)}
    return [cache[(b.left, b.top)] for b in bars]


def _star_scores_cv(zone: np.ndarray) -> dict[int, float]:
    zone = zone.astype(np.float32)
    return {k: float(cv2.matchTemplate(zone, t, cv2.TM_CCOEFF_NORMED).max()) for k, t in star_templates().items()}


def star_scores(frame: np.ndarray, bar: Bar) -> dict[int, float]:
    """Best normalised correlation of each star template around the badge position."""
    return star_scores_many(frame, [bar])[0]


def prefetch_star_scores(frame: np.ndarray, region: tuple[int, int, int, int]) -> None:
    """Score every green bar in a region of the frame in one go (later star_scores calls on the
    same frame are then lookups)."""
    star_scores_many(frame, [Bar(l, r, t) for l, r, t in green_bars_at(frame, region)])


def _star_masks() -> dict[int, np.ndarray]:
    """Per template, the pixels of the badge and bar themselves (colour far from the template's
    border, i.e. the averaged-out scenery), grown by a pixel, as a 3-channel float mask."""
    global _STAR_MASKS
    if _STAR_MASKS is None:
        masks = {}                                   # set whole at the end: other threads may be reading it
        for k, t in star_templates().items():
            border = np.concatenate([t[0], t[-1], t[:, 0], t[:, -1]])
            m = (np.abs(t - np.median(border, 0)).sum(2) > 40).astype(np.uint8)
            m = cv2.dilate(m, np.ones((3, 3), np.uint8))
            masks[k] = np.repeat(m[:, :, None], 3, 2).astype(np.float32)
        _STAR_MASKS = masks
    return _STAR_MASKS


_STAR_MASKS: dict[int, np.ndarray] | None = None


def star_level_scores(frame: np.ndarray, bar: Bar) -> dict[int, float]:
    """
    Normalised correlation of each star template with the badge, over the badge's own pixels
    only (_star_masks). The whole-box scores (star_scores) are mostly scenery: the small
    bronze 1-star chevron on a dark bench or a pink backdrop scored < 0.35 against every
    template and was left unread (Hamza's checker, 2026-11-25). On 2,883 bars of 275 random
    frames of 11 VODs: equal to the whole-box level on all 2,713 it read, and 165 of its 167
    unread badges read (all bronze chevrons, all 1 by eye). Used for the level only; whether a
    bar is a unit's (is_unit_bar, badge_min_score) still uses star_scores.
    """
    return star_level_scores_many(frame, [bar])[0]


def _star_level_scores_cv(zone: np.ndarray) -> dict[int, float]:
    """star_level_scores of one badge zone, by OpenCV."""
    zone = zone.astype(np.float32)
    out = {}
    for k, t in star_templates().items():
        if zone.shape[0] < t.shape[0] or zone.shape[1] < t.shape[1]:
            return {}                                # badge cut off by the screen edge
        r = cv2.matchTemplate(zone, t, cv2.TM_CCOEFF_NORMED, mask=_star_masks()[k])
        r[~np.isfinite(r)] = 0
        out[k] = float(r.max())
    return out


_STAR_LEVEL_MAT: tuple | None = None


def _star_level_matrix() -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray]:
    """Star levels; one column per level: the template under its mask, zero-mean per channel, unit length; one
    column per level and channel: the mask; and the pixels in each mask."""
    global _STAR_LEVEL_MAT
    if _STAR_LEVEL_MAT is None:
        keys, rows, masks = sorted(star_templates()), [], []
        for k in keys:
            t, m = star_templates()[k].astype(np.float64), _star_masks()[k].astype(np.float64)
            mean = (t * m).reshape(-1, 3).sum(0) / m.reshape(-1, 3).sum(0)
            t = (t - mean) * m
            rows.append((t / np.linalg.norm(t)).ravel())
            for c in range(3):
                one = np.zeros_like(m)
                one[..., c] = m[..., c]
                masks.append(one.ravel())
        masks = np.stack(masks, 1)
        _STAR_LEVEL_MAT = keys, np.stack(rows, 1).astype(np.float32), masks.astype(np.float32), masks.sum(0)
    return _STAR_LEVEL_MAT


def star_level_scores_many(frame: np.ndarray, bars: list[Bar]) -> list[dict[int, float]]:
    """
    star_level_scores for several bars of one frame, as matrix products over every badge position (the numbers
    of cv2.matchTemplate with a mask, to float precision): OpenCV took ~6 ms a bar, a fifth of reading a
    frame's units.
    """
    keys, T, masks, area = _star_level_matrix()
    th, tw = star_templates()[keys[0]].shape[:2]
    _, _, w, h = _CFG["badge"]
    sx, sy = _CFG["badge_slack"]
    zones = [_zone(frame, bar) for bar in bars]
    full = [i for i, z in enumerate(zones) if z.shape[:2] == (h + 2 * sy, w + 2 * sx)]
    # partly off screen: fewer positions, one at a time
    out = [{} if i in full else _star_level_scores_cv(z) for i, z in enumerate(zones)]
    if not full:
        return out
    z = np.stack([zones[i] for i in full]).astype(np.float32)
    win = np.lib.stride_tricks.sliding_window_view(z, (th, tw), axis=(1, 2))      # (n, py, px, 3, th, tw)
    n, py, px = win.shape[:3]
    flat = win.transpose(0, 1, 2, 4, 5, 3).reshape(n * py * px, th * tw * 3)
    num = (flat @ T).astype(np.float64)                  # templates are zero-mean: no window mean needed
    s1, s2 = (flat @ masks).astype(np.float64), ((flat * flat) @ masks).astype(np.float64)
    var = (s2 - s1 * s1 / area).reshape(len(flat), len(keys), 3).sum(2)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(var > 0.5, num / np.sqrt(var), 0.0)                      # a flat window: 0
    best = score.reshape(n, py * px, len(keys)).max(1)
    for i, row in zip(full, best):
        out[i] = {k: float(v) for k, v in zip(keys, row)}
    return out


def star_level(frame: np.ndarray, bar: Bar) -> int | None:
    """
    1, 2 or 3 from the badge's shape and colour (bronze chevron, silver
    diamond, gold double chevron), matched on the badge's own pixels
    (star_level_scores). None when no template fits clearly, which mostly
    means the badge is hidden behind a panel or the screen edge.
    """
    return star_levels(frame, [bar])[0]


def star_levels(frame: np.ndarray, bars: list[Bar]) -> list[int | None]:
    """star_level for several bars of one frame."""
    return [_level(scores) for scores in star_level_scores_many(frame, bars)]


def _level(scores: dict[int, float]) -> int | None:
    if not scores:
        return None
    ranked = sorted(scores.values(), reverse=True)
    best = max(scores, key=scores.get)
    if ranked[0] < _CFG["star_level_min_score"] or ranked[0] - ranked[1] < _CFG["star_min_margin"]:
        return None
    return best
