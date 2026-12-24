"""
The faster ways of reading a frame give what the plain ways gave (2026-12-24).

Usage:
    python -m pytest tests/test_vision/test_faster_reading.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import pytest

from src.vision import unit_bar
from src.vision.board import health_bar_pixels
from src.vision.hud import HudDetector
from src.vision.unit_bar import Bar

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
FRAMES = ["frame_010313.jpg", "frame_030059.jpg"]


@pytest.fixture(scope="module", params=FRAMES)
def frame(request):
    return cv2.imread(str(FIXTURES / request.param))


def test_star_levels_together_are_opencvs_one_by_one(frame):
    bars = [Bar(*b) for b in unit_bar.green_bars_at(frame, (0, 0, 1920, 1080))]
    bars += [Bar(x, x + 60, y) for x in range(100, 1800, 170) for y in (0, 5, 300, 610, 1070)]     # scenery, and off the edge
    many = unit_bar.star_level_scores_many(frame, bars)
    for bar, got in zip(bars, many):
        plain = unit_bar._star_level_scores_cv(unit_bar._zone(frame, bar))
        assert got.keys() == plain.keys()
        assert all(abs(got[k] - plain[k]) < 1e-4 for k in plain)


def test_star_level_scores_of_a_flat_picture_are_zero():
    flat = np.full((1080, 1920, 3), 40, np.uint8)
    assert set(unit_bar.star_level_scores(flat, Bar(900, 960, 500)).values()) == {0.0}


def test_health_bar_pixels_count_the_strict_colour_limits():
    px = np.array([[[119, 151, 119], [120, 151, 119], [119, 150, 119], [119, 151, 120],
                    [89, 89, 171], [90, 89, 171], [89, 90, 171], [89, 89, 170]]], np.uint8)       # B, G, R
    assert health_bar_pixels(px) == (1, 1)


def _bars_whole(mask):
    """Bars found on the whole mask, without leaving out its empty part first."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, unit_bar._BRIDGE)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = []
    for i, (x, y, w, h, area) in enumerate(stats[1:n], start=1):
        if w < unit_bar._CFG["min_width"] or h > 12 or area < 2 * w:
            continue
        bands = unit_bar._bands(labels[y:y + h, x:x + w] == i) if h >= 8 else []
        if len(bands) > 1:
            out += [(int(x + l), int(x + r), int(y + t)) for l, r, t in bands if r - l >= unit_bar._CFG["min_width"]]
        else:
            out.append((int(x), int(x + w), int(y)))
    return out


def test_bars_of_a_mask_come_out_the_same_and_in_the_same_order():
    rng = np.random.default_rng(0)
    for _ in range(300):
        mask = np.zeros((140, 150), np.uint8)
        for _ in range(rng.integers(0, 5)):
            x, y, w, h = rng.integers(-20, 140), rng.integers(-3, 138), rng.integers(8, 70), rng.integers(1, 7)
            mask[max(y, 0):max(y + h, 0), max(x, 0):max(x + w, 0)] = 255
            mask[:, rng.integers(0, 150)] = 0                      # a tick through a bar
        mask[rng.random(mask.shape) < 0.002] = 255
        assert unit_bar._bars_in_mask(mask) == _bars_whole(mask)


def test_badge_scores_are_kept_per_thread(frame):
    """read_units.py reads several frames at once: one frame's green mask must not serve another's."""
    from concurrent.futures import ThreadPoolExecutor
    black = np.zeros_like(frame)
    alone = unit_bar.green_bars_at(frame, (0, 0, 1920, 1080))
    assert alone
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda k: unit_bar.green_bars_at(black if k % 2 else frame, (0, 0, 1920, 1080)), range(80)))
    assert all(g == ([] if k % 2 else alone) for k, g in enumerate(got))


def test_hud_icons_found_where_they_were_last_as_by_the_whole_search():
    """Also when the coin moved, or went and came back."""
    a, b = (cv2.imread(str(FIXTURES / f)) for f in FRAMES)
    moved, black = np.roll(a, -72, axis=1), np.zeros_like(a)
    detector = HudDetector()
    for f in (a, a, b, moved, moved, black, a, b, b):
        assert detector.detect(f) == HudDetector().detect(f)


def test_looking_ahead_gives_the_same_state():
    from src.vision.state_extractor import StateExtractor
    ex = StateExtractor.from_config()
    for name in FRAMES:
        f = cv2.imread(str(FIXTURES / name))
        ex.start_sequence()
        plain = ex.extract(f).to_dict()
        ex.start_sequence()
        assert ex.extract(f, ex.look(f)).to_dict() == plain


def test_frames_looked_at_ahead_come_in_order(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import extract_states
    paths = []
    for k in range(25):
        paths.append(tmp_path / f"frame_{k:06d}.png")
        cv2.imwrite(str(paths[-1]), np.full((8, 8, 3), k, np.uint8))
    paths[7].write_bytes(b"not a picture")
    got = list(extract_states.looked_ahead(paths, lambda f: int(f[0, 0, 0])))
    assert [p for p, _, _ in got] == paths
    assert [v for _, _, v in got] == [None if k == 7 else k for k in range(25)]
    assert got[7][1] is None


def test_the_stage_icon_is_not_taken_for_its_double_in_the_timeline():
    """y9MEXIgsZhw/game_01 5759.5: the timeline's icon at x 892 scored 0.930, the stage's own, under the cursor, less."""
    f = np.zeros((1080, 1920, 3), np.uint8)
    f[0:45, 560:1200] = cv2.imread(str(FIXTURES / "stage_bar_two_icons.png"))
    assert HudDetector().detect(f).stage_icon_xy == (795, 6)
