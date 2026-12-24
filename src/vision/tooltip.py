"""
Tooltip panels over the board.

Hovering a unit, an item, a trait or a shop card opens a dark rectangular
panel with text that hides whatever is under it: a unit's health bar (so the
hex looks empty) or its body (so the crop shows text). Readings under a
tooltip are not evidence of anything; src/state/units.py treats them as
unknown and fills them from the frames around.

Detection: very dark pixels inside the board area, closed so the text inside
the panel doesn't break it up, then only components that are big and almost
perfectly rectangular (arena shadows and dark scenery are not). Settings in
configs/vision_config.yaml under tooltip.
"""

import cv2
import numpy as np

from src.utils.config import vision_cfg

CFG = vision_cfg["tooltip"]


def _dark(img: np.ndarray) -> np.ndarray:
    """255 where every channel is under dark_below (a panel's background), else 0."""
    return cv2.inRange(img, (0, 0, 0), (CFG["dark_below"] - 1,) * 3)


def tooltip_boxes(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """(x, y, w, h) of every tooltip panel over the board area, in frame pixels."""
    ax, ay, aw, ah = CFG["area"]
    s = int(CFG["scale"])
    zone = frame[ay:ay + ah, ax:ax + aw]
    small = cv2.resize(zone, (aw // s, ah // s), interpolation=cv2.INTER_AREA)
    dark = _dark(small) & 1
    k = int(CFG["close_px"]) // s * 2 + 1
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark)
    boxes = []
    min_w, min_h = CFG["min_size"]
    for x, y, w, h, area in stats[1:n]:
        if w * s < min_w or h * s < min_h:
            continue
        if area / float(w * h) < CFG["min_fill"]:
            continue
        boxes.append((ax + x * s, ay + y * s, w * s, h * s))
    return boxes


def panel_in_crop(crop: np.ndarray) -> bool:
    """
    A tooltip panel over a unit's own crop: in the crop's lower part (below its health
    bar), at least CFG["crop_panel_rows"] of the rows are mostly near-black (max channel
    under dark_below on 60%+ of the row). Catches what tooltip_boxes misses: panels with
    icons and coloured text are not a clean rectangle after closing (2026-11-20: 81% of
    Hamza's "covered" crops, 1.0% of 1,500 ordinary units; tooltip_boxes found 7 of 37).
    """
    if crop is None or crop.size == 0:
        return False
    low = _dark(crop[int(crop.shape[0] * 0.35):])
    count = cv2.reduce(low, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S)[:, 0] // 255
    return float((count / low.shape[1] > 0.6).mean()) >= float(CFG["crop_panel_rows"])


def covered_share(boxes: list[tuple[int, int, int, int]], region: tuple[int, int, int, int]) -> float:
    """Share of a region (x, y, w, h) that lies under the tooltip boxes."""
    x, y, w, h = region
    if not boxes or w <= 0 or h <= 0:
        return 0.0
    mask = np.zeros((h, w), np.uint8)
    for bx, by, bw, bh in boxes:
        x0, y0 = max(0, bx - x), max(0, by - y)
        x1, y1 = min(w, bx + bw - x), min(h, by + bh - y)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = 1
    return float(mask.mean())
