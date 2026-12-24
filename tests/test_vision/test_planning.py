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


def test_each_set_has_its_own_fight_model_and_threshold():
    """Set 19's model is only believed when surer (its 0.3-0.8 were mostly planning on a stage it never saw)."""
    from src.utils.config import vision_cfg
    cfg = {"combat_veto": {"TFTSet18": 0.3, "TFTSet19": 0.8}}
    before = vision_cfg["game_data"]["set"]
    try:
        for name, vetoed in (("TFTSet18", True), ("TFTSet19", False), ("TFTSet20", False)):
            vision_cfg["game_data"]["set"] = name
            assert combat_vetoed(0.6, None, cfg) is vetoed
        vision_cfg["game_data"]["set"] = "TFTSet19"
        assert combat_vetoed(0.85, None, cfg)
    finally:
        vision_cfg["game_data"]["set"] = before


def test_planning_rows_applies_the_veto():
    # (a vetoed frame between two planning frames of its round is lifted: see below)
    rows = [_row(0.8), _row(0.7, combat_p=0.95, counter=[6, 7]), _row(0.6, combat_p=0.1), _row(0.5, combat_p=0.95)]
    assert planning_rows(rows, CFG) == [True, True, True, False]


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


def test_veto_lifted_between_two_planning_frames():
    """Hamza's round review (Cu-Mg0jpCSs/game_01 2-3): frames the frame model called combat,
    between two planning frames of the same round, are planning; the counter needn't show."""
    rows = [_row(0.81, 0.0, [4, 4]), _row(0.74, 0.99), _row(0.58, 0.94), _row(0.53, 0.0, [4, 4])]
    assert planning_rows(rows, CFG, landing=False) == [True, True, True, True]
    rows[0]["board_counter"] = rows[3]["board_counter"] = None
    assert planning_rows(rows, CFG, landing=False) == [True, True, True, True]


def test_lift_covers_the_picture_and_a_hidden_timer():
    """A frame failing the far-half rule, or with the timer read at zero (an augment choice
    covers it), between planning frames of its round is planning."""
    rows = [_row(0.8), _row(0.7), _row(0.0), _row(0.6)]
    rows[1]["planning"] = False
    assert planning_rows(rows, CFG, landing=False) == [True, True, True, True]


def test_veto_kept_without_a_later_planning_frame():
    """A vetoed frame after the round's last planning frame stays vetoed (the fight may
    have started), and so does one with no planning frame before it."""
    rows = [_row(0.81, 0.0, [4, 4]), _row(0.70, 0.99), _row(0.60, 0.99)]
    assert planning_rows(rows, CFG, landing=False) == [True, False, False]
    rows = [_row(0.81, 0.99), _row(0.70, 0.0, [4, 4])]
    assert planning_rows(rows, CFG, landing=False) == [False, True]


def test_no_lift_across_a_timer_refill():
    """Once the timer refilled (the fight), the round has no more planning, so nothing before
    a later frame is lifted either."""
    rows = [_row(0.5), _row(0.3, 0.99), _row(0.9), _row(0.8)]
    assert planning_rows(rows, CFG, landing=False) == [True, False, False, False]


def test_no_lift_across_an_unread_stage():
    """Lg5Nucgkfqo/game_04 4-1: across an unread stage the timer is followed afresh, so a later
    "planning" frame may be mid-fight; frames before it, after the gap, are not lifted."""
    rows = [_row(0.10), _row(0.85), _row(0.6), _row(0.5), _row(0.4)]
    rows[2]["stage"] = rows[2]["round_num"] = None
    rows[3]["planning"] = False                        # bars in the far half: the fight
    assert planning_rows(rows, CFG, landing=False) == [True, False, False, False, True]


def test_a_single_dipping_timer_reading_is_not_a_refill():
    """eUOJYk4MKaY/game_01 2-1 (1.0, 0.48, 0.846): one reading out of line during an augment
    choice, planning all along. Not in stage 1, nor on a frame showing the counter, and a jump up
    followed by a low reading is the fight's fast first countdown, not noise."""
    assert planning_rows([_row(f) for f in (1.0, 0.48, 0.846, 0.80, 0.70)], CFG, landing=False) == [True] * 5
    stage1 = [dict(_row(f), stage=1) for f in (0.699, 0.09, 0.699, 0.579)]
    assert planning_rows(stage1, CFG, landing=False) == [True, True, False, False]
    counted = [_row(0.699), _row(0.09, counter=[2, 2]), _row(0.699), _row(0.579)]
    assert planning_rows(counted, CFG, landing=False) == [True, True, False, False]
    assert planning_rows([_row(f) for f in (0.10, 0.846, 0.053, 0.03)], CFG, landing=False) == [True, False, False, False]


def _timed(sec, fill, stage=3, rnd=3, planning=True, combat_p=None):
    return {"stage": stage, "round_num": rnd, "timer_fill": fill, "planning": planning, "combat_p": combat_p,
            "board_counter": None, "frame": int(sec * 2), "time_sec": sec}


def _round_before():
    """The end of the round before (3-2, mid-fight), so that 3-3 starts with its label changing."""
    return [_timed(90, 0.4, rnd=2), _timed(92, 0.9, rnd=2), _timed(98, 0.6, rnd=2)]


def test_round_start_to_the_fight_is_planning_whatever_the_picture_says():
    """vzUwGQ4GxFQ/game_02 4-3 (11289-11438): his own tall front row reached into the far half, so
    every planning frame failed the far-half rule and the round had none. A round starts with
    planning, and the timer refilling is the fight: everything before it is planning."""
    rows = _round_before() + [_timed(100, 0.95, planning=False), _timed(110, 0.6, planning=False),
                              _timed(120, 0.2, planning=False), _timed(125, 0.95, planning=False),
                              _timed(130, 0.8, planning=False)]
    assert planning_rows(rows, CFG, landing=False)[3:] == [True, True, True, False, False]


def test_round_without_a_refill_is_not_lifted():
    """No refill seen: it can't be told where the fight starts, so the picture's word stands."""
    rows = _round_before() + [_timed(100, 0.95, planning=False), _timed(110, 0.6, planning=False)]
    assert planning_rows(rows, CFG, landing=False)[3:] == [False, False]


def test_empty_timer_right_before_the_fight_stays_out():
    """Timer at zero right before the refill: units are already turning to the enemy."""
    rows = _round_before() + [_timed(100, 0.9, planning=False), _timed(105, 0.0, planning=False),
                              _timed(110, 0.5, planning=False), _timed(125, 0.0, planning=False),
                              _timed(126, 0.95, planning=False)]
    assert planning_rows(rows, CFG, landing=False)[3:] == [True, True, True, False, False]


def test_refill_right_after_the_round_starts_is_the_planning_timer():
    """Cu-Mg0jpCSs/game_02 2-1 (10405): a short countdown runs out just after the round's label
    changes, then the planning timer starts (0.25 -> 0.98): not the fight; the next refill is."""
    rows = _round_before() + [_timed(100, 0.27), _timed(101, 0.25), _timed(103, 0.98), _timed(115, 0.5),
                              _timed(130, 0.1), _timed(132, 0.95)]
    assert planning_rows(rows, CFG, landing=False)[3:] == [True, True, True, True, True, False]


def test_early_refill_counts_as_the_fight_when_the_round_start_was_not_seen():
    """The label appearing after unread frames, or coming back after a misread, may be mid-round."""
    tail = [_timed(100, 0.3), _timed(103, 0.95), _timed(110, 0.7)]
    unread = _round_before() + [_timed(99, 0.5, stage=None, rnd=None)] + tail
    assert planning_rows(unread, CFG, landing=False)[4:] == [True, False, False]
    back = [_timed(80, 0.9), _timed(98, 0.5, rnd=2)] + tail            # 3-3, misread 3-2, 3-3 again
    assert planning_rows(back, CFG, landing=False)[2:] == [True, False, False]


def test_carousel_round_is_never_lifted():
    """x-4 is the carousel: no planning to find."""
    rows = [_timed(98, 0.6)] + [_timed(100, 0.9, rnd=4, planning=False), _timed(120, 0.2, rnd=4, planning=False),
                                _timed(125, 0.95, rnd=4, planning=False)]
    assert planning_rows(rows, CFG, landing=False)[1:] == [False, False, False]


def test_nearly_empty_timer_before_the_fight_is_not_lifted():
    """knB6dE8Rbgg/game_04 21464 (Hamza's wrong-frame label): the timer still read 0.041 on the
    fight's first frame, the frame model said combat. The last moments are left to the picture."""
    rows = _round_before() + [_timed(100, 0.9), _timed(125, 0.12, planning=False), _timed(128, 0.041, combat_p=1.0),
                              _timed(131, 0.8, planning=False)]
    assert planning_rows(rows, CFG, landing=False)[3:] == [True, True, False, False]


# Hamza's wrong-frame labels on Set 19 (2026-12-24)

SET19 = {"timer_refill": 0.12, "timer_empty": 0.02, "combat_veto": 0.3, "landing_s": 0.0}


def test_the_short_countdown_before_the_fight_is_the_fight():
    """The timer runs out, "Combat" shows with a ~3 s countdown drawn at ~0.15, then the fight's own timer
    (LTMieHzCBSw/game_00 4-5: 0.05 -> 0.15 -> 0.10 -> 0.93)."""
    rows = _round_before() + [_timed(100 + s, f, planning=p) for s, f, p in [
        (0, 0.9, True), (10, 0.4, True), (17, 0.09, True), (18, 0.05, True), (19.2, 0.0, False), (24, 0.15, False),
        (24.2, 0.10, False), (26.8, 0.93, False)]]
    assert planning_rows(rows, SET19)[-8:] == [True, True, True, True, False, False, False, False]


def test_a_timer_coming_back_from_behind_the_augment_cards_is_no_countdown():
    """Half covered it reads 0.0, 0.07, 0.17, ...: nothing was draining (y9MEXIgsZhw/game_01 3-2)."""
    rows = _round_before() + [_timed(100 + s, f, planning=True) for s, f in [
        (0, 0.0), (5, 0.0), (10, 0.07), (10.2, 0.17), (10.5, 0.8), (12, 0.75)]]
    assert planning_rows(rows, SET19)[-2:] == [True, True]


def test_a_low_reading_the_clock_explains_is_no_glitch():
    """0.36, five seconds later 0.11, then the fight's countdown at 0.34 (y9MEXIgsZhw/game_00 4-7): the dip is the
    clock running, the rise is the fight."""
    rows = _round_before() + [_timed(100 + s, f, planning=p) for s, f, p in [
        (0, 0.9, True), (13, 0.36, True), (18, 0.11, True), (23, 0.34, True), (23.5, 0.21, True), (26, 0.94, False)]]
    assert planning_rows(rows, SET19)[-6:] == [True, True, True, False, False, False]


def test_a_fight_goes_on_when_the_stage_was_unread_for_a_moment():
    """K9afoFFDdHk/game_02 3-7: one frame without a stage in the fight, and the rest of it passed as planning."""
    fight = [_timed(120, 0.9, planning=True), _timed(121, 0.64, planning=True),
             _timed(123, 0.0, stage=None, rnd=None), _timed(124, 0.97, planning=True), _timed(126, 0.92, planning=True)]
    rows = _round_before() + [_timed(100, 0.7), _timed(110, 0.3), _timed(114, 0.10)] + fight
    assert planning_rows(rows, SET19)[-8:] == [True, True, True, False, False, False, False, False]


def test_a_jump_from_a_high_timer_is_forgotten_at_an_unread_stage():
    """Only a timer that ran down says for sure that the fight began; one jumping around an augment choice doesn't."""
    rows = _round_before() + [_timed(100, 0.7), _timed(113, 0.5), _timed(114, 0.9),
                              _timed(115, 0.0, stage=None, rnd=None), _timed(116, 0.85), _timed(117, 0.8)]
    assert planning_rows(rows, SET19)[-2:] == [True, True]


def test_a_timer_uncovered_in_steps_is_still_the_planning_timer():
    """The augment cards hide it for 15 s, then it reads 0.07, 0.38, 0.40, 0.39 (y9MEXIgsZhw/game_00 3-2, counter 6/6):
    after a countdown it would fall fast."""
    rows = _round_before() + [_timed(100 + s, f) for s, f in [
        (0, 0.9), (5, 0.61), (20, 0.07), (21, 0.38), (22, 0.40), (23, 0.39), (25, 0.33)]]
    assert planning_rows(rows, SET19)[-7:] == [True] * 7


def test_one_reading_too_high_while_the_timer_runs_out_is_no_countdown():
    """y9MEXIgsZhw/game_06 4-1: 0.12, 0.11, 0.17, 0.09, 0.08, his unit in hand over the hex grid."""
    rows = _round_before() + [_timed(100 + s, f) for s, f in [
        (0, 0.9), (17, 0.12), (17.2, 0.11), (17.5, 0.17), (17.8, 0.09), (18.2, 0.08)]]
    assert planning_rows(rows, SET19)[-6:] == [True] * 6


def test_a_fight_countdown_missed_but_for_one_reading_is_the_fight():
    """LTMieHzCBSw/game_03 3-2, frames 5 s apart: 0.08, 0.91 (the fight's countdown), 0.025, 0.89."""
    rows = _round_before() + [_timed(100 + s, f) for s, f in [
        (0, 0.9), (15, 0.18), (20, 0.08), (25, 0.913), (29.2, 0.025), (32, 0.89)]]
    assert planning_rows(rows, SET19)[-6:] == [True, True, True, False, False, False]


def test_a_countdown_seen_on_one_frame_is_the_fight():
    """K9afoFFDdHk/game_04 2-7 ("Combat" up): 0.34, five seconds later 0.09, 0.23, then the fight's 0.98."""
    rows = _round_before() + [_timed(100 + s, f, planning=p) for s, f, p in [
        (0, 0.9, True), (13, 0.34, True), (18, 0.09, True), (21, 0.23, False), (23, 0.98, False)]]
    assert planning_rows(rows, SET19)[-5:] == [True, True, True, False, False]
