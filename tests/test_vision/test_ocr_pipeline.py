"""
OCR pipeline tests against two real frames kept in tests/fixtures/.

  frame_030059.jpg — mid game (stage 5-6), shop open, normal stage-bar layout
  frame_010313.jpg — stage 1-3, stage bar in its shifted stage-1 position

Both are from the HUD layout configs/vision_config.yaml is calibrated for.
If these fail after recalibrating for a different stream, replace the
fixtures and expected values with frames from that stream.

Usage:
    python -m pytest tests/test_vision/test_ocr_pipeline.py -v -s
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import pytest

from src.vision.hud import HudDetector
from src.vision.ocr_pipeline import extract_ui_and_lobby, extract_ui_values, pick_hp, read_hp, read_shop

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _load(name: str):
    img = cv2.imread(str(FIXTURES / name))
    assert img is not None, f"fixture missing: {name}"
    return img


@pytest.fixture(scope="session")
def mid_game():
    return _load("frame_030059.jpg")


@pytest.fixture(scope="session")
def stage_one():
    return _load("frame_010313.jpg")


# ── HUD detection ─────────────────────────────────────────────────────────────

def test_hud_found_in_both_layouts(mid_game, stage_one):
    hud = HudDetector()
    mid, early = hud.detect(mid_game), hud.detect(stage_one)
    assert mid.stage_visible and mid.shop_visible and not mid.stage_one_layout
    assert early.stage_visible and early.shop_visible and early.stage_one_layout


def test_hud_absent_on_blank_frame(mid_game):
    blank = mid_game * 0
    state = HudDetector().detect(blank)
    assert not state.stage_visible and not state.shop_visible


# ── Scalar OCR ────────────────────────────────────────────────────────────────

def test_ui_values_mid_game(mid_game):
    values = extract_ui_values(mid_game)
    print(f"\n  {values}")
    assert values == {
        "gold": 1, "hp": 51, "level": 9, "stage": 5, "round": 6,
        "streak": 4, "xp_current": 2, "xp_needed": 68,
    }


def test_ui_values_stage_one_layout(stage_one):
    values = extract_ui_values(stage_one)
    print(f"\n  {values}")
    assert values == {
        "gold": 0, "hp": 100, "level": 2, "stage": 1, "round": 3,
        "streak": 0, "xp_current": 0, "xp_needed": 2,
    }


def test_ui_values_blank_frame_are_none(mid_game):
    values = extract_ui_values(mid_game * 0)
    assert set(values.values()) == {None}


# ── HP ────────────────────────────────────────────────────────────────────────

def test_read_hp_other_players(stage_one):
    own, others = read_hp(stage_one)
    assert own == 100
    assert others == [100.0] * 7


def test_pick_hp_rejects_junk_sharing_a_row():
    boxes = [
        ((1782, 189, 30, 18), "82", 0.69),   # clipped player name on another player's row
        ((1832, 193, 20, 12), "26", 0.73),
        ((1791, 433, 30, 22), "23", 1.0),    # own HP: large, no small number on its row
        ((1832, 523, 20, 13), "20", 0.99),
        ((1770, 601, 30, 16), "510", 0.19),  # junk: not a valid HP, low confidence
    ]
    assert pick_hp(boxes) == (23.0, [26.0, 20.0])


def test_pick_hp_none_when_own_row_missing():
    assert pick_hp([((1832, 193, 20, 12), "26", 0.9)]) == (None, [26.0])


# ── Shop ──────────────────────────────────────────────────────────────────────

def test_read_shop(mid_game, stage_one):
    assert read_shop(mid_game) == ["Morgana", "Malphite", "Shen", "Draven", None]
    assert read_shop(stage_one) == [None, None, "Ornn", "Cinderling", "Pebbles"]


# ── Augment bar ───────────────────────────────────────────────────────────────

def test_augment_bar(mid_game, stage_one):
    from src.vision.augments import AugmentReader
    reader = AugmentReader()
    assert reader.count(mid_game) == 3
    assert [a.tier for a in reader.read(mid_game)] == ["gold", "gold", "gold"]
    assert reader.count(stage_one) == 0          # no augment picked yet in stage 1
    assert reader.count(mid_game * 0) == 0       # an all-black frame is not a bar



def test_bottom_bar_shifted_left_is_followed(mid_game):
    """Later VODs draw the bottom bar ~105 px further left; values must still read the same."""
    import numpy as np
    shifted = mid_game.copy()
    shifted[860:1080, :-105] = mid_game[860:1080, 105:]
    hud = HudDetector().detect(shifted)
    assert hud.shop_visible and hud.bottom_dx == -105
    values = extract_ui_values(shifted)
    assert (values["gold"], values["level"], values["xp_current"], values["streak"]) == (1, 9, 2, 4)
    assert read_shop(shifted) == ["Morgana", "Malphite", "Shen", "Draven", None]


# Player-list crops (frame region x 1640-1920, y 140-830) pasted onto a black
# frame: the dark-arena and black-background lists used to be taken for a
# panel because they are as dark as one.
@pytest.mark.parametrize("name, panel, own, n_others", [
    ("hp_list_dark_arena.png", False, 37.0, 7),
    ("hp_list_black_bg.png", False, 100.0, 7),
    ("hp_damage_recap.png", True, 89.0, 0),
    ("hp_unit_panel.png", True, None, 0),
])
def test_player_list_or_panel(name, panel, own, n_others):
    import numpy as np
    from src.vision.ocr_pipeline import hp_panel_open
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[140:830, 1640:1920] = _load(name)
    assert hp_panel_open(frame) == panel
    got_own, others = read_hp(frame)
    assert got_own == own
    assert len(others) == n_others


def test_pick_hp_one_number_per_row():
    boxes = [
        ((1834, 512, 17, 14), "72", 0.99),
        ((1834, 531, 14, 14), "7", 0.85),    # win/loss mark under the 72
        ((1834, 592, 16, 12), "62", 0.99),
    ]
    assert pick_hp(boxes)[1] == [72.0, 62.0]


def test_ocr_cache_skips_unchanged_regions_once_confirmed():
    from src.vision.ocr_pipeline import OcrCache
    frame = cv2.imread(str(FIXTURES / "frame_030059.jpg"))
    cache = OcrCache()
    # HP counts once two frames agree; rows the digits can't read are OCR'd at most HP_MAX_READS times a round
    first = [extract_ui_and_lobby(frame, cache=cache)[0] for _ in range(OcrCache.HP_MAX_READS)]
    assert first[0]["hp"] is None                       # one reading alone doesn't count
    assert all(f == first[1] for f in first[1:]) and first[1] == extract_ui_and_lobby(frame)[0]
    reads = cache.reads
    extract_ui_and_lobby(frame, cache=cache)
    assert cache.reads == reads          # everything confirmed: nothing read again


def test_hp_value_drops_the_rings_edge_after_100():
    from src.vision.ocr_pipeline import _hp_value
    assert _hp_value("1001") == 100.0 and _hp_value("106") == 106.0 and _hp_value("4536") is None
    assert pick_hp([((1792, 273, 30, 22), "30", 0.9), ((1826, 193, 20, 13), "1001", 0.9)]) == (30.0, [100.0])


def test_parse_xp_slash_read_as_a_digit():
    from src.vision.ocr_pipeline import parse_xp
    assert parse_xp("6720") == (6, 20) and parse_xp("16736") == (16, 36) and parse_xp("4110") == (4, 10)
    assert parse_xp("052") is None and parse_xp("05") is None and parse_xp("13/36") == (13, 36)


def test_ocr_cache_sees_changes_in_dim_text():
    # QLRxiF-_y_4's XP text peaks at grey ~185: at the normal level every frame looked unchanged
    from src.vision.ocr_pipeline import OcrCache
    a = np.zeros((100, 200, 3), np.uint8); b = a.copy()
    a[10:30, 10:40] = 150; b[10:30, 60:90] = 150             # different text, all of it below 170
    cache, calls = OcrCache(), []
    read = lambda v: (lambda: calls.append(v) or v)
    for img, v in ((a, "x"), (a, "x"), (a, "x"), (b, "y")):
        cache.get("xp", img, (0, 0, 200, 100), read(v))
    assert calls == ["x", "x", "y"]


# --- XP: the text's width gives the number of digits, the bar under it the value (2026-12-23) ---

XP_STRIPS = Path(__file__).resolve().parents[1] / "fixtures" / "xp"      # cut at (340, 868), 220 x 52


def _with_xp_strip(name, frame=None, dx=0):
    frame = np.zeros((1080, 1920, 3), np.uint8) if frame is None else frame.copy()
    strip = cv2.imread(str(XP_STRIPS / f"{name}.png"))
    frame[868:868 + strip.shape[0], 340 + dx:340 + dx + strip.shape[1]] = strip
    return frame


@pytest.mark.parametrize("strip, read, settled", [
    ("11of36", "1/36", "11/36"),              # OCR drops one of two thin 1s
    ("11of36", "11/36", "11/36"),
    ("11of68_covered", "1/68", "11/68"),      # a panel hides the bar: the width alone
    ("4of56_dim", "74/56", "4/56"),           # a digit added in front of dim text
    ("4of56_dim", "41/56", "4/56"),           # ... or the slash read twice: the bar says which digit is right
    ("4of56_dim", "4/56", "4/56"),
    ("11of68_covered", "3/68", ""),           # a digit is missing and nothing says which: unread, not guessed
    ("11of36", "1/8", "1/8"),                 # one-digit needs: the widths don't apply
    ("11of36", "", ""),
])
def test_settle_xp(strip, read, settled):
    from src.vision.ocr_pipeline import settle_xp
    assert settle_xp(_with_xp_strip(strip), read) == settled


def test_an_unreadable_width_leaves_the_text_alone():
    from src.vision.ocr_pipeline import settle_xp
    assert settle_xp(np.zeros((1080, 1920, 3), np.uint8), "1/36") == "1/36"


def test_eleven_xp_is_read_as_eleven_on_a_frame(mid_game):
    hud = HudDetector().detect(mid_game)
    values = extract_ui_values(_with_xp_strip("11of36", mid_game, hud.bottom_dx))
    assert (values["xp_current"], values["xp_needed"]) == (11, 36)


# --- HP over a game: two frames that agree. A panel covers the list now and then (y9MEXIgsZhw/game_04 at 3-7: the team
# planner's 9 was taken for his 41), HP drops when a fight ends, seconds before the round counter moves, and it can rise
# within a round (nkFgoUAcU-w/game_05 at 3-2: 75, then 79) ---

LIST = [100, 73, 71, 66, 57, 44, 37]


def _hp_game(monkeypatch, frames, filled=None):
    """read(i, round): HP as the cache gives it when frame i shows frames[i] = (own, others), None = covered."""
    from src.vision import hp_digits, ocr_pipeline
    calls = []
    monkeypatch.setattr(hp_digits, "read", lambda i: frames[min(i, len(frames) - 1)] or (None, []))
    monkeypatch.setattr(ocr_pipeline, "read_hp", lambda i: calls.append(i) or (None, filled or []))
    cache = ocr_pipeline.OcrCache()
    return calls, lambda i, rnd=(3, 7): cache.read_hp(i, rnd)


def test_hp_follows_what_two_frames_show(monkeypatch):
    calls, read = _hp_game(monkeypatch, [(75, LIST)] * 20 + [(79, LIST)] * 5)
    out = [read(i)[0] for i in range(25)]
    assert out == [None] + [75] * 20 + [79] * 4 and not calls          # no OCR


def test_a_number_counting_down_waits_until_it_stands(monkeypatch):
    calls, read = _hp_game(monkeypatch, [(80, LIST)] * 5 + [(80 - k, LIST) for k in range(1, 9)] + [(71, LIST)] * 3)
    assert set(read(i)[0] for i in range(1 + 0, 16)) - {None} == {80, 71}


def test_a_covered_list_changes_nothing(monkeypatch):
    calls, read = _hp_game(monkeypatch, [(75, LIST)] * 3 + [None] * 10 + [(75, LIST)])
    assert [read(i) for i in range(20)][3:] == [(75, LIST)] * 17 and not calls


def test_a_round_that_starts_covered_is_unread_until_the_list_shows(monkeypatch):
    """K9afoFFDdHk/game_03 at 4-1: under a unit's panel, 74 was read off the panel; his 69 was never looked at."""
    calls, read = _hp_game(monkeypatch, [(69, LIST)] * 2 + [None] * 5 + [(54, LIST)] * 3)
    read(0), read(1)
    assert [read(i, (4, 1))[0] for i in range(2, 10)] == [None] * 6 + [54] * 2


def test_the_same_hp_counts_from_a_rounds_first_frame(monkeypatch):
    calls, read = _hp_game(monkeypatch, [(69, LIST)])
    read(0), read(1)
    assert read(2, (4, 1)) == (69, LIST)


def test_a_row_the_digits_cannot_read_is_filled_by_ocr_a_few_times(monkeypatch):
    from src.vision.ocr_pipeline import OcrCache
    part = [100, None, *LIST[2:]]
    calls, read = _hp_game(monkeypatch, [(69, part)], filled=LIST)
    assert [read(i) for i in range(30)][-1] == (69, LIST) and len(calls) == 1
    calls, read = _hp_game(monkeypatch, [(69, part)], filled=[100, *LIST[2:]])
    assert [read(i) for i in range(30)][-1] == (69, [100, *LIST[2:]]) and len(calls) == OcrCache.HP_MAX_READS


def test_the_others_stay_known_under_the_damage_recap(monkeypatch):
    calls, read = _hp_game(monkeypatch, [(89, LIST)] * 5 + [(83, [None] * 7)])
    assert [read(i) for i in range(20)][-1] == (83, LIST) and not calls


def test_rows_sliding_past_each_other_are_no_list(monkeypatch):
    """After a fight the list re-sorts: for a moment the numbers are out of order."""
    calls, read = _hp_game(monkeypatch, [(89, LIST)] * 3 + [(89, [57, 100, 73, 71, 66, 44, 37])] * 4)
    assert [read(i) for i in range(7)][-1] == (89, LIST) and not calls
