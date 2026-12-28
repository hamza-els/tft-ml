"""
Tests for state-sequence cleaning.

Usage:
    python -m pytest tests/test_state/test_sequence.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state.sequence import SCALARS, clean_game, quality_report


def _rows(**columns) -> list[dict]:
    n = len(next(iter(columns.values())))
    rows = []
    for i in range(n):
        row = {"frame": i, "in_game": True, "shop_visible": True, **dict.fromkeys(SCALARS)}
        row.update({k: v[i] for k, v in columns.items()})
        rows.append(row)
    return rows


def _col(rows, key):
    return [r[key] for r in rows]


def test_stage_misread_is_replaced():
    rows = _rows(stage=[2, 2, 2, 8, 2, 2, 3, 3, 3], round_num=[1, 1, 1, 1, 1, 2, 1, 1, 1])
    cleaned = clean_game(rows)
    assert _col(cleaned, "stage") == [2, 2, 2, 2, 2, 2, 3, 3, 3]
    assert "stage" in cleaned[3]["filled"]


def test_stage_never_goes_backwards():
    rows = _rows(stage=[3, 3, 3, 3, 2, 2, 2, 3, 3], round_num=[5] * 9)
    assert _col(clean_game(rows), "stage") == [3] * 9


def test_hp_blip_dropped_and_gaps_filled():
    rows = _rows(hp=[100, 100, 100, 6, None, 6, 100, 100, 100, 90, 90, None, 90])
    assert _col(clean_game(rows), "hp") == [100] * 9 + [90] * 4


def test_hp_can_go_up_when_the_new_value_holds():
    # a heal: HP rises and stays there, so it is not a misread
    rows = _rows(hp=[40, 40, 40, 55, 55, 55, 55, 47, 47, 47])
    assert _col(clean_game(rows), "hp") == [40, 40, 40, 55, 55, 55, 55, 47, 47, 47]


def test_hp_falling_step_by_step_is_kept():
    # the damage count-down animation shows each intermediate value for one frame
    rows = _rows(hp=[80, 80, 76, 71, 69, 69, 69])
    assert _col(clean_game(rows), "hp") == [80, 80, 76, 71, 69, 69, 69]


def test_level_never_goes_down():
    rows = _rows(level=[4, 4, 4, 5, 5, 5, 3, 5, 5, 6, 6, 6])
    assert _col(clean_game(rows), "level") == [4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6, 6]


def test_gold_of_a_sale_spent_at_once_is_kept():
    # a unit sold and a card bought for the same gold on the next frame: 31 of the 32 one-frame readings
    # dropped in 6 games were on the screen (2026-12-23; 4U1ElMhf6m8/game_04 18850: 52, 56, 52)
    rows = _rows(gold=[52, 52, 56, 52, 52, 49, 46, 49, 49])
    assert _col(clean_game(rows), "gold") == [52, 52, 56, 52, 52, 49, 46, 49, 49]


def test_gold_spike_removed_but_real_changes_kept():
    rows = _rows(gold=[10, 10, 70, 10, 10, 14, 14, 4, 6])
    assert _col(clean_game(rows), "gold") == [10, 10, 10, 10, 10, 14, 14, 4, 6]


def test_leading_gap_stays_none():
    rows = _rows(gold=[None, None, 5, 5])
    cleaned = clean_game(rows)
    assert _col(cleaned, "gold") == [None, None, 5, 5]
    assert cleaned[0]["filled"] == []


def test_rows_are_sorted_and_input_untouched():
    rows = _rows(hp=[100, 90, 80])
    shuffled = [rows[2], rows[0], rows[1]]
    cleaned = clean_game(shuffled)
    assert _col(cleaned, "frame") == [0, 1, 2]
    assert "filled" not in rows[0]


def test_quality_report_counts_reads_and_corrections():
    rows = _rows(stage=[2, 2, 2, 8, 2, 2, 2], round_num=[1] * 7, hp=[100] * 6 + [None],
                 gold=[5] * 7)
    rows[0]["shop_visible"] = False
    rows[0]["gold"] = None
    report = quality_report(rows, clean_game(rows))
    assert report["frames"] == 7 and report["bottom_bar_visible"] == 6
    assert report["fields"]["stage"]["misreads_corrected"] == 1
    assert report["fields"]["hp"]["read_rate"] == round(6 / 7, 3)
    assert report["fields"]["gold"]["read_rate"] == 1.0


def test_augments_carry_forward_when_bar_hidden():
    # Augments are decided per game, per bar position: once picked they stay,
    # whatever single frames show (bar hidden, an icon missed).
    rows = _rows(hp=[100] * 7)
    seen = [[], ["a"], [], ["a", "b"], ["a"], ["a", "b"], []]
    for row, augs in zip(rows, seen):
        row["augments"], row["augment_tiers"] = augs, ["gold"] * len(augs)
    cleaned = clean_game(rows)
    assert _col(cleaned, "augments") == [[], ["a"], ["a"], ["a", "b"], ["a", "b"], ["a", "b"], ["a", "b"]]
    assert cleaned[5]["augment_tiers"] == ["gold", "gold"]
    assert "augments" in cleaned[2]["filled"] and "augments" not in cleaned[3]["filled"]


def test_no_augment_before_its_pick_round():
    # Hamza's checks (2026-11-25): a 2nd augment shown at 3-1, a 3rd at 1-4. Picks are at
    # 2-1, 3-2 and 4-2; early misreads must not move a slot's start before its round.
    stages = [(1, 4), (2, 1), (2, 5), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3), (5, 1), (5, 2)]
    rows = _rows(hp=[100] * len(stages), stage=[s for s, _ in stages], round_num=[r for _, r in stages])
    seen = [["a", "b", "c"], ["a"], ["a", "b"], ["a", "b"], ["a", "b"], ["a", "b", "c"],
            ["a", "b", "c"], ["a", "b", "c"], ["a", "b", "c"], ["a", "b", "c"]]
    for row, augs in zip(rows, seen):
        row["augments"], row["augment_tiers"] = augs, ["gold"] * len(augs)
    held = [len(r["augments"]) for r in clean_game(rows)]
    assert held == [0, 1, 1, 1, 2, 2, 3, 3, 3, 3]


def test_augment_name_is_the_most_common_reading_and_labels_win():
    rows = _rows(hp=[100] * 5)
    seen = [["a"], ["a"], ["x"], ["a"], ["a"]]          # one misread
    for row, augs in zip(rows, seen):
        row["augments"], row["augment_tiers"] = augs, ["gold"] * len(augs)
    assert _col(clean_game(rows), "augments") == [["a"]] * 5
    labelled = clean_game(rows, {"augments": ["Cursed Crown"], "tiers": ["gold"]})
    assert _col(labelled, "augments") == [["Cursed Crown"]] * 5


def test_one_phantom_icon_is_not_a_pick():
    rows = _rows(hp=[100] * 4)
    seen = [["a"], ["a", "q"], ["a"], ["a"]]
    for row, augs in zip(rows, seen):
        row["augments"], row["augment_tiers"] = augs, ["gold"] * len(augs)
    assert _col(clean_game(rows), "augments") == [["a"]] * 4


def test_home_board_uses_augment_side_then_arena_colour():
    rows = _rows(hp=[100] * 5)
    own, other = [10.0] * 12, [200.0] * 12
    setup = [
        (["a"], 0, own),     # own bar on the left
        ([], 2, own),        # other player's bar on the right: away, whatever the colours say
        (["a"], 0, other),   # own bar showing on a dimmed arena: still home
        ([], 0, own),        # no bar: arena colour decides -> home
        ([], 0, other),      # no bar: arena colour decides -> away
    ]
    for row, (augs, away, sig) in zip(rows, setup):
        row.update(augments=augs, augment_tiers=["gold"] * len(augs), away_augments=away,
                   arena_sig=sig)
    assert _col(clean_game(rows), "home_board") == [True, False, True, True, False]


def test_augments_seen_while_away_are_not_taken():
    rows = _rows(hp=[100] * 3)
    rows = _rows(hp=[100] * 4)
    for row, (augs, away) in zip(rows, [(["a"], 0), (["x", "y", "z"], 3), ([], 0), (["a"], 0)]):
        row.update(augments=augs, augment_tiers=["gold"] * len(augs), away_augments=away)
    assert _col(clean_game(rows), "augments") == [["a"], ["a"], ["a"], ["a"]]


def test_planning_ends_at_first_timer_refill_in_a_round():
    rows = _rows(stage=[3] * 6 + [3] * 3, round_num=[1] * 6 + [2] * 3)
    fills = [0.9, 0.5, 0.1, 0.95, 0.6, 0.2,    # round 3-1: drains, refills (combat), drains
             0.8, 0.4, 0.1]                    # round 3-2: planning again
    for i, (row, fill) in enumerate(zip(rows, fills)):
        row.update(timer_fill=fill, planning=True, frame=10 * i)    # 5 s apart: past the landing instant
    rows[7]["planning"] = False               # health bars on the far side, but between two planning
    # frames of its round with no refill: planning (arena._lift_bracketed, 2026-12-05)
    # (each round's first planning frame: units landing, test_round_starts_with_units_landing)
    assert _col(clean_game(rows), "planning") == [False, True, True, False, False, False,
                                                  False, True, True]


def test_round_starts_with_units_landing():
    # A round's first planning second: units still flying back from the fight (arena.landing_s 1.0).
    rows = _rows(stage=[3] * 6, round_num=[1, 1, 1, 2, 2, 2], timer_fill=[0.9, 0.85, 0.8, 0.9, 0.85, 0.8])
    for row in rows:
        row["planning"] = True
    rows[0]["units_raw"] = [{"at": "h00", "name": "Ashe", "p": 0.95, "star": 1, "items": []}]
    out = clean_game(rows)
    assert _col(out, "planning") == [False, False, True, False, False, True]


def test_hidden_timer_at_round_start_is_not_a_refill():
    # 3-2: the augment choice hides the timer (reads 0.0); it then shows at 0.85.
    # That is not combat starting; the real refill comes after the drain.
    rows = _rows(stage=[3] * 8, round_num=[2] * 8)
    fills = [0.0, 0.85, 0.0, 0.77, 0.5, 0.1, 0.01, 0.52]
    for i, (row, fill) in enumerate(zip(rows, fills)):
        row.update(timer_fill=fill, planning=True, frame=10 * i)
    # the first planning frame (index 1) is the units landing; 2 (timer hidden, between planning
    # frames) and 3-5 are planning
    assert _col(clean_game(rows), "planning") == [False, False, True, True, True, True, False, False]


# ── own_span: his own game only ───────────────────────────────────────────────

def _hud(n, stage, rnd, hp, level):
    return [{"frame": 0, "stage": stage, "round_num": rnd, "hp": hp, "level": level}] * n


def _framed(rows):
    return [dict(r, frame=i) for i, r in enumerate(rows)]


def test_own_span_cuts_another_players_hud_after_elimination():
    from src.state.sequence import own_span
    # HP 7 at 4-4, the death screen (nothing read), then another player at HP 38, level 8
    rows = _framed(_hud(30, 4, 4, 7, 7) + [{"frame": 0}] * 10 + _hud(40, 5, 5, 38, 8))
    start, end, reason = own_span(rows)
    assert (start, end) == (0, 30) and reason.startswith("HP 7 -> 38")


def test_own_span_ignores_a_short_misread():
    from src.state.sequence import own_span
    # level misread 5 on three frames running at level 8 (--ppQShtXow/game_08)
    rows = _framed(_hud(30, 5, 7, 12, 8) + _hud(3, 5, 7, 12, 5) + _hud(40, 6, 1, 12, 8))
    assert own_span(rows) == (0, len(rows), None)
    # a round or two back is OCR (6-3 settled among 6-5s), not another game
    rows = _framed(_hud(20, 6, 5, 19, 9) + _hud(4, 6, 3, 19, 9) + _hud(20, 6, 5, 19, 9))
    assert own_span(rows) == (0, len(rows), None)


def test_own_span_drops_the_previous_games_tail():
    from src.state.sequence import own_span
    rows = _framed(_hud(10, 6, 5, 4, 9) + _hud(40, 1, 1, 100, 1) + _hud(40, 2, 1, 100, 3))
    start, end, reason = own_span(rows)
    assert (start, end) == (10, len(rows)) and reason is None


def test_own_span_ends_at_zero_hp():
    from src.state.sequence import own_span
    # v2951624825/game_16: out at 5-7, then he shows an older game's 6-5 at 12 HP
    rows = _framed(_hud(40, 5, 6, 8, 9) + _hud(4, 5, 7, 0, 9) + _hud(40, 6, 5, 12, 9))
    assert own_span(rows)[:2] == (0, 44)
    # 0 read for a moment in the middle of a game is a misread
    rows = _framed(_hud(40, 5, 6, 8, 9) + _hud(4, 5, 7, 0, 9) + _hud(40, 5, 7, 8, 9) + _hud(40, 6, 1, 8, 9))
    assert own_span(rows) == (0, len(rows), None)


def test_own_span_is_not_ended_by_a_low_misread_his_own_hp_follows():
    from src.state.sequence import own_span
    # 11q1c-qgT18/game_04 at 3-4: a unit's info panel over the player list read as HP 76, then 97 again
    rows = _framed(_hud(30, 3, 3, 97, 6) + _hud(5, 3, 4, 76, 6) + _hud(40, 3, 5, 97, 6) + _hud(40, 4, 1, 86, 7))
    assert own_span(rows) == (0, len(rows), None)
    # after it, a real change of player still counts
    rows = _framed(rows + _hud(30, 5, 3, 7, 8) + _hud(40, 5, 5, 38, 8))
    assert own_span(rows)[1] == 145


def test_own_span_is_not_ended_by_a_high_misread_of_his_level():
    from src.state.sequence import own_span
    # v2954337946/game_02 at 2-5 and 2-6: "Lvl. 4" read as 8 on up to five frames running, the game was cut there
    rows = _framed(_hud(40, 2, 5, 96, 4) + _hud(5, 2, 5, 96, 8) + _hud(20, 2, 6, 96, 4) + _hud(4, 2, 6, 96, 8)
                   + _hud(40, 3, 1, 90, 5) + _hud(40, 4, 1, 62, 7))
    assert own_span(rows) == (0, len(rows), None)
    # a level he really reached still counts: another player's lower one ends the game
    rows = _framed(_hud(40, 4, 1, 20, 7) + _hud(40, 4, 5, 9, 8) + _hud(40, 4, 6, 9, 6))
    assert own_span(rows)[:2] == (0, 80)


def test_own_span_is_not_ended_by_a_high_misread_of_the_stage():
    from src.state.sequence import own_span
    # v2951624825/game_00: 2-5 read as 3-5 on seven frames running, then 2-5 again and on to 6-5; it was cut at 2-5
    rows = _framed(_hud(40, 2, 4, 83, 4) + _hud(8, 2, 5, 83, 4) + _hud(7, 3, 5, 83, 4) + _hud(40, 2, 5, 83, 4)
                   + _hud(40, 3, 1, 76, 5) + _hud(40, 4, 1, 45, 7) + _hud(40, 6, 5, 12, 9))
    assert own_span(rows) == (0, len(rows), None)
    # the same right at the round's start
    rows = _framed(_hud(40, 2, 4, 83, 4) + _hud(7, 3, 5, 83, 4) + _hud(40, 2, 5, 83, 4) + _hud(40, 3, 1, 76, 5))
    assert own_span(rows) == (0, len(rows), None)
    # his last round read too high for a moment: he goes on playing it, that is no replay
    rows = _framed(_hud(40, 6, 2, 19, 9) + _hud(20, 6, 3, 12, 9) + _hud(6, 6, 5, 12, 9) + _hud(40, 6, 3, 12, 9))
    assert own_span(rows) == (0, len(rows), None)
    # another game a stage back after a round he really reached still ends it
    rows = _framed(_hud(40, 5, 1, 20, 8) + _hud(40, 5, 5, 9, 8) + _hud(40, 3, 2, 9, 8))
    assert own_span(rows)[:2] == (0, 80)


def test_own_span_ends_where_an_earlier_round_is_replayed():
    from src.state.sequence import own_span
    # v2968286197/game_03: out at 4-6 with 6 HP, then a replay of 4-5 (18 HP) and 4-1 to the end of the footage
    rows = _framed(_hud(40, 4, 5, 18, 8) + _hud(40, 4, 6, 6, 8) + _hud(25, 4, 5, 18, 8) + _hud(25, 4, 1, 18, 6))
    assert own_span(rows)[:2] == (0, 80)
    # out within seconds of the last round's start (y9MEXIgsZhw/game_03, 6-3): a short last round is still his
    rows = _framed(_hud(40, 6, 2, 9, 9) + _hud(6, 6, 3, 9, 9) + _hud(40, 6, 2, 12, 9))
    assert own_span(rows)[:2] == (0, 46)
    # a round read wrong for as long, but the game goes on after it: OCR
    rows = _framed(_hud(40, 6, 5, 19, 9) + _hud(30, 6, 3, 19, 9) + _hud(20, 6, 5, 19, 9) + _hud(20, 6, 6, 9, 9))
    assert own_span(rows) == (0, len(rows), None)
    # or it ends a few frames later: too little to tell
    rows = _framed(_hud(40, 6, 5, 19, 9) + _hud(6, 6, 3, 19, 9))
    assert own_span(rows) == (0, len(rows), None)


def test_own_span_keeps_a_normal_game():
    from src.state.sequence import own_span
    rows = _framed(_hud(20, 1, 1, 100, 1) + _hud(20, 2, 1, 90, 4) + _hud(20, 3, 2, 70, 6)
                   + _hud(20, 4, 2, 72, 7) + _hud(20, 5, 1, 40, 8))      # a small heal is fine
    assert own_span(rows) == (0, len(rows), None)


def test_xp_never_falls_within_a_level():
    # QLRxiF-_y_4/game_05 27283-27310: "12/20" read as "1/20" for 20 frames, taken as five XP buys at the level-up
    xp = [(5, 8, 20)] * 6 + [(5, 1, 20)] * 4 + [(6, 1, 20)] + [(6, 0, 36)] * 6
    rows = [{"frame": 100 + i, "stage": 4, "round_num": 2, "level": lv, "xp_current": x, "xp_needed": n, "gold": 30}
            for i, (lv, x, n) in enumerate(xp)]
    got = [(r["level"], r["xp_current"]) for r in clean_game(rows)]
    assert got == [(5, 8)] * 10 + [(6, 0)] * 7          # nor does a level start with the last one's XP


def test_the_icons_level_goes_before_a_typed_one():
    # the overlay is typed by hand: "Jeweled Lotus II" over a gold Jeweled Lotus (2026-12-24)
    rows = _rows(hp=[100] * 30)
    for row in rows:
        row["augments"], row["augment_tiers"] = ["Jeweled Lotus", "Solo Plate"], ["gold", "gold"]
    typed = {"augments": ["Jeweled Lotus II", "Gain 28 Gold"], "tiers": [], "typed": True}
    assert _col(clean_game(rows, typed), "augments")[-1] == ["Jeweled Lotus", "Gain 28 Gold"]
    typed["typed"] = False                                   # Hamza's own label stands
    assert _col(clean_game(rows, typed), "augments")[-1][0] == "Jeweled Lotus II"


def test_a_typed_level_stands_when_the_icons_disagree_among_themselves():
    rows = _rows(hp=[100] * 30)
    for i, row in enumerate(rows):
        row["augments"], row["augment_tiers"] = [["Jeweled Lotus", "Jeweled Lotus II"][i % 5 > 2]], ["gold"]
    assert _col(clean_game(rows, {"augments": ["Jeweled Lotus II"], "typed": True}), "augments")[-1] == ["Jeweled Lotus II"]


def _typed(icons, names, **label):
    rows = _rows(hp=[100] * 30)
    for row in rows:
        row["augments"], row["augment_tiers"] = list(icons), ["gold"] * len(icons)
    return _col(clean_game(rows, {"augments": names, "tiers": [], "typed": True, **label}), "augments")[-1]


def test_a_typed_list_with_a_name_too_many_is_lined_up_by_the_icons():
    # v2951624825/game_09: one line of the overlay came out as two names, every later one slid a slot (2026-12-26)
    bar = ["Pandora's Items III", "Dummify", "Booster Pack"]
    assert _typed(bar, ["Pandora's Items", "Pandora's Items III", "Dummify", "Booster Pack"]) == bar
    # nothing speaks against the left: a last icon that was never read stays out, as before
    assert _typed(bar[:2], bar) == bar[:2]


def test_a_typed_list_leaves_out_an_augment_granted_by_another():
    # 9UQXNhcp0Xc/game_02: the overlay lists the 3 picked, the bar shows 4, the granted one in the middle;
    # lined up from the left the last name came twice and the granted one was lost (2026-12-24)
    bar = ["Iron Assets", "Silver Destiny", "Jeweled Lotus", "Solo Plate"]
    assert _typed(bar, ["Iron Assets", "Silver Destiny", "Solo Plate"]) == bar
    assert _typed(bar, ["Iron Assets", "Jeweled Lotus", "Solo Plate"]) == bar
    assert _typed(bar, ["Silver Destiny", "Jeweled Lotus", "Solo Plate"]) == bar
    assert _typed(bar, ["Iron Assets", "Silver Destiny", "Jeweled Lotus"]) == bar


def test_a_short_typed_list_still_names_its_own_slots():
    # the name typed is kept where the icon was read as something else, on the slot left for it
    bar = ["Iron Assets", "Silver Destiny", "Jeweled Lotus", "Solo Plate"]
    assert _typed(bar, ["Iron Assets", "Gain 28 Gold", "Solo Plate"]) == ["Iron Assets", "Gain 28 Gold", "Jeweled Lotus", "Solo Plate"]
    # the level can differ, the icon's is then taken as before
    assert _typed(bar, ["Iron Assets", "Jeweled Lotus II", "Solo Plate"]) == bar
    # nothing to go by: from the left, as before; Hamza's own label always is
    assert _typed(bar, ["Gain 28 Gold"])[0] == "Gain 28 Gold"
    assert _typed(bar, ["Iron Assets", "Silver Destiny", "Solo Plate"], typed=False)[2] == "Solo Plate"


def test_unit_in_the_hand_survives_cleaning():
    rows = _rows(stage=[2] * 4, round_num=[1] * 4, sell_price=[None, None, 3, 3], grab_slot=[None, None, 4, None])
    rows[1]["bench_slots"] = [["_none", 0.9]] * 4 + [["Azir", 0.95]] + [["_none", 0.9]] * 4
    cleaned = clean_game(rows)
    assert _col(cleaned[2:], "in_hand") == [{"slot": 4, "name": "Azir", "p": 0.95}] * 2
    assert not any("in_hand" in r for r in cleaned[:2]) and not any("grab_slot" in r for r in cleaned)


def test_an_augment_starts_when_its_icon_shows_not_with_the_round():
    """While the choice is open the bar still shows one icon less (9UQXNhcp0Xc/game_04 19698-19740)."""
    from src.state.sequence import wait_for_icon
    rounds = [(2, 7)] * 2 + [(3, 2)] * 6 + [(3, 3)] * 2
    icons = [1, 1, 1, None, 1, 0, 2, 2, 2, 2]
    assert wait_for_icon([0, 2], rounds, icons) == [0, 6]


def test_one_misread_icon_is_not_the_pick():
    from src.state.sequence import wait_for_icon
    rounds = [(3, 2)] * 6
    assert wait_for_icon([0, 0], rounds, [1, 2, 1, 1, 2, 2]) == [0, 4]


def test_a_bar_hidden_all_round_leaves_the_pick_where_it_was():
    from src.state.sequence import wait_for_icon
    rounds = [(3, 2)] * 3 + [(3, 3)] * 3
    assert wait_for_icon([0, 0], rounds, [None, None, None, 2, 2, 2]) == [0, 0]
    assert wait_for_icon([0, None], rounds, [1] * 6) == [0, None]


def test_an_augment_given_before_its_round_stays():
    from src.state.sequence import wait_for_icon
    rounds = [(3, 2)] * 4 + [(4, 2)] * 3
    assert wait_for_icon([0, 0, 1], rounds, [2, 3, 3, 3, 2, 3, 3]) == [0, 0, 1]


def test_the_open_choice_is_in_the_state():
    from src.state.sequence import open_choices
    rounds = [(3, 1)] + [(3, 2)] * 4 + [(5, 1)] * 3
    frames = [10, 11, 12, 13, 14, 20, 21, 22]
    seen = {"offers": [{"round": "3-2", "cards": [["A", "B"], ["C"], ["D"]]}],
            "item_offers": [{"round": "5-1", "first": 20, "last": 21, "cards": ["Bramble Vest", "Quicksilver"]}]}
    got = open_choices(frames, rounds, [0, 3], seen)
    augment = {"kind": "augment", "cards": [["A", "B"], ["C"], ["D"]]}
    item = {"kind": "item", "cards": [["Bramble Vest"], ["Quicksilver"]]}
    assert got == {1: augment, 2: augment, 5: item, 6: item}
    assert open_choices(frames, rounds, [0, 3], None) == {}


def test_items_unread_and_in_the_hand_reach_the_cleaned_row():
    columns = [["Chain Vest", "B.F. Sword"], ["Chain Vest", None], ["Chain Vest"], ["Chain Vest", "B.F. Sword"]]
    rows = _rows(stage=[3] * 4, round_num=[1] * 4, bench_items=columns)
    cleaned = clean_game(rows)
    assert _col(cleaned, "bench_items") == [columns[0], columns[0], ["Chain Vest"], columns[0]]
    assert [r.get("item_in_hand") for r in cleaned] == [None, None, "B.F. Sword", None]


def test_the_board_carried_through_a_fight_is_no_look_at_the_units():
    """Only the bench is read in a fight: an item dropped on the board then isn't in his hand until the next planning."""
    from src.state.sequence import units_items
    unit = lambda *items: {"items": list(items)}
    units = [{"read": True, "board": [unit("B.F. Sword")], "bench": [unit("Chain Vest", None)]},
             {"read": True, "board": [unit("B.F. Sword")], "bench": []}, {"read": False, "board": [], "bench": []}]
    assert units_items(units, planning=[True, False, True]) == [{"B.F. Sword": 1, "Chain Vest": 1}, None, None]


def test_gold_read_through_a_tooltip_is_dropped():
    """
    Card tooltips slide over the gold (2026-12-25, 15 of 16 jumps looked at): the readings either side needn't be equal,
    and it can last three rows. The 16th, 58 -> 14 -> 14, was real.
    """
    from src.state.sequence import _gold_readings
    for before, wrong, after in [(27, [27825], 27), (85, [1], 83), (1, [194], 2), (59, [595], 55), (75, [13], 73),
                                 (27, [335, 886, 3], 27), (46, [3, None, 3], 46)]:
        got = _gold_readings([before, before, *wrong, after, after])
        assert got == [before, before, *[None] * len(wrong), after, after], (before, wrong)
    for real in ([58, 58, 14, 14, 13], [30, 32, 2, 0, 4], [10, 52, 50, 48], [50, 20, 18, 16, 14, 52]):
        assert _gold_readings(real) == real
    assert _gold_readings([27825, 27, 27]) == [None, 27, 27]              # nobody holds a thousand gold


def test_nothing_is_taken_from_a_frame_of_the_games_replayed_start():
    """
    He restarted the game's client at 6-1 (9UQXNhcp0Xc/game_04, 22404): for a frame it shows 1-1 and everybody at 100.
    HP was not read again before he was out, so he "had" 100 for the last 60 seconds.
    """
    rows = _rows(stage=[5, 6, 6, 6, None, 1, 5, 6, 6], round_num=[7, 1, 1, 1, None, 1, 7, 1, 1],
                 hp=[9, 5, 5, 5, None, 100, None, None, None], level=[9, 9, 9, 9, None, 1, 9, 9, 9])
    assert _col(clean_game(rows), "hp") == [9] + [5] * 8


def test_the_bars_colour_tells_the_two_tons_of_stats_apart():
    """One icon, two augments: gold "Tons of Stats!", prismatic "TONS of Stats!" (v2948143748, five games)."""
    from src.state.sequence import augment_name
    for template in ("TONS_of_Stats__0", "TONS_of_Stats__1"):
        assert augment_name(template, "gold") == "Tons of Stats!"
        assert augment_name(template, "prismatic") == augment_name(template, None) == "TONS of Stats!"
    assert augment_name("Capital_Gains_II__0", "silver") == "Capital Gains"          # game_09: silver on the bar and on the card
    assert augment_name("Capital_Gains_II__0", "gold") == "Capital Gains II"


def test_xp_at_or_above_what_the_level_needs_is_a_misread():
    """ "2/6" read as "21/6" on some frames (shoma, v2959917226/game_12): kept, it hid the real XP for the rest of the level."""
    xp = [2, 2, 21, 21, 21, 4, 4]
    rows = [{"frame": 100 + i, "stage": 2, "round_num": 1, "level": 3, "xp_current": x, "xp_needed": 6, "gold": 14}
            for i, x in enumerate(xp)]
    assert [r["xp_current"] for r in clean_game(rows)] == [2, 2, 2, 2, 2, 4, 4]
