"""
Planning-phase rows and the frame classifier's veto (src/vision/arena.py).

Usage:
    python -m pytest tests/test_vision/test_planning.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.vision.arena import combat_vetoed, far_half_bar_pixels, planning_rows

CFG = {"timer_refill": 0.3, "timer_empty": 0.02, "combat_veto": 0.3}


def _row(fill, combat_p=None, counter=None):
    return {"stage": 3, "round_num": 2, "timer_fill": fill, "planning": True,
            "combat_p": combat_p, "board_counter": counter}


def test_veto_needs_the_model_and_no_counter():
    assert combat_vetoed(0.9, None, CFG)
    assert combat_vetoed(0.9, [None, None], CFG)
    assert not combat_vetoed(0.9, [5, 7], CFG)       # the counter is only drawn in planning
    assert not combat_vetoed(0.1, None, CFG)
    assert not combat_vetoed(None, None, CFG)        # model not run: no veto


def test_planning_rows_applies_the_veto():
    # (a vetoed frame before a later counter-read frame of its round is lifted: see below)
    rows = [_row(0.8), _row(0.7, combat_p=0.95, counter=[6, 7]), _row(0.6, combat_p=0.95), _row(0.5, combat_p=0.1)]
    assert planning_rows(rows, CFG) == [True, True, False, True]


FAR = {"grass_green_pixels": 3000, "nameplate_w": [85, 115], "nameplate_h": [9, 15], "nameplate_fill": 0.8}
GREEN = (40, 200, 40)                                   # BGR


def test_nameplate_is_not_an_enemy_bar():
    """The Little Legend's nameplate (a solid ~98x13 green block) standing high on the board
    is left out of the far-half count; a unit's 4 px health bar still counts."""
    crop = np.zeros((150, 1000, 3), np.uint8)
    crop[135:148, 280:378] = GREEN                      # nameplate (Cu-Mg0jpCSs/game_01 6243)
    assert far_half_bar_pixels(crop, FAR) == (0, 0)
    crop[40:44, 500:560] = GREEN                        # a unit's bar
    assert far_half_bar_pixels(crop, FAR) == (240, 0)


def test_wide_thin_or_hollow_green_still_counts():
    """Only the nameplate's shape is dropped: a wide but thin blob (bars run together in a fight)
    or a hollow one counts as before."""
    crop = np.zeros((150, 1000, 3), np.uint8)
    crop[20:25, 100:200] = GREEN                        # 100 x 5: too thin for a nameplate
    assert far_half_bar_pixels(crop, FAR)[0] == 500
    crop2 = np.zeros((150, 1000, 3), np.uint8)
    crop2[60:72, 300:400] = GREEN
    crop2[62:70, 302:398] = 0                           # an outline only, not a solid block
    assert far_half_bar_pixels(crop2, FAR)[0] == int((crop2[..., 1] == 200).sum())


def test_veto_lifted_between_two_counter_read_planning_frames():
    """Hamza's round review (Cu-Mg0jpCSs/game_01 2-3): frames the frame model called combat,
    between two planning frames of the same round with the counter read, are planning."""
    rows = [_row(0.81, 0.0, [4, 4]), _row(0.74, 0.99), _row(0.58, 0.94), _row(0.53, 0.0, [4, 4])]
    assert planning_rows(rows, CFG, landing=False) == [True, True, True, True]
    rows[0]["board_counter"] = [4, None]               # the earlier frame needn't show the team size
    assert planning_rows(rows, CFG, landing=False) == [True, True, True, True]


def test_veto_kept_without_a_later_sure_frame():
    """A vetoed frame after the round's last counter-read frame stays vetoed (the fight may
    have started), and so does one with no sure frame before it."""
    rows = [_row(0.81, 0.0, [4, 4]), _row(0.70, 0.99), _row(0.60, 0.0, [None, None])]
    assert planning_rows(rows, CFG, landing=False) == [True, False, True]
    rows = [_row(0.81, 0.99), _row(0.70, 0.0, [4, 4])]
    assert planning_rows(rows, CFG, landing=False) == [False, True]
