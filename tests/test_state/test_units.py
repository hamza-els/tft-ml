"""
Cleaning of board/bench unit readings over time (src/state/units.py).

Usage:
    python -m pytest tests/test_state/test_units.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state.game_data import load_game_data
from src.state.units import _stretch_board, clean_units, frame_weights, smooth


def _unit(at, name, p=0.95, star=1, items=()):
    return {"at": at, "name": name, "p": p, "star": star, "items": list(items)}


def _rows(readings, step=2):
    """One read row per entry (frames `step` apart = 1 s each)."""
    return [{"frame": i * step, "units_raw": units} for i, units in enumerate(readings)]


def test_frame_weight_is_time_until_next_frame_capped():
    # 2 fps: 1 frame apart = 0.5 s, 40 frames apart = 20 s -> capped at 10
    assert frame_weights([0, 1, 41, 43]) == [0.5, 10.0, 1.0, 0.5]


def test_one_frame_disappearance_is_filled():
    assert smooth(["A", "A", None, "A"], [1, 1, 1, 1]) == ["A", "A", "A", "A"]


def test_one_frame_misread_is_fixed():
    assert smooth(["A", "A", "B", "A", "A"], [1] * 5) == ["A"] * 5


def test_lasting_change_is_kept():
    assert smooth(["A", "A", "B", "B", "B"], [1] * 5) == ["A", "A", "B", "B", "B"]
    # a 3-frame stretch is not a flicker, even between two agreeing runs
    assert smooth(["A", "B", "B", "B", "A"], [5, 1, 1, 1, 5]) == ["A", "B", "B", "B", "A"]


def test_stable_frame_outweighs_flickers():
    # the lone B stood still on screen for 10 s; the A's around it were brief
    assert smooth(["A", "B", "A"], [0.5, 10, 0.5]) == ["A", "B", "A"]


def test_clean_units_fills_flicker_and_star():
    rows = _rows([
        [_unit("h03", "Ashe", star=2)],
        [],                                   # bar flickered
        [_unit("h03", "Ashe", star=None)],    # badge hidden
        [_unit("h03", "Ashe", star=2)],
    ])
    out, stats = clean_units(rows, [5] * 4)
    assert [len(o["board"]) for o in out] == [1, 1, 1, 1]
    assert all(o["board"][0]["name"] == "Ashe" and o["board"][0]["star"] == 2 for o in out)
    assert out[1]["board"][0]["hex"] == [0, 3]
    assert stats["units_filled"] == 1


def test_board_capped_at_level_dropping_least_sure():
    rows = _rows([[_unit("h00", "Ashe"), _unit("h01", "Jinx"), _unit("h02", "Sona", p=0.3)]] * 3)
    out, stats = clean_units(rows, [2] * 3)
    assert sorted(u["name"] for u in out[0]["board"]) == ["Ashe", "Jinx"]
    assert stats["over_level_frames"] == 3


def test_trait_units_do_not_count_against_level():
    rows = _rows([[_unit("h00", "Ashe"), _unit("h01", "Taric"), _unit("h02", "Stonebark Tree", p=0.3)]])
    out, stats = clean_units(rows, [2], load_game_data())
    assert len(out[0]["board"]) == 3 and stats["over_level_frames"] == 0


def test_rider_shares_the_bff_hex():
    # a champion riding the Big Furry Friend is read as "h31r" (unit_reader.rider_bars)
    rows = _rows([[_unit("h31", "Big Furry Friend"), _unit("h31r", "Teemo", star=2), _unit("h20", "Veigar")]] * 3)
    out, stats = clean_units(rows, [2] * 3, load_game_data())
    board = {u["name"]: u for u in out[1]["board"]}
    assert set(board) == {"Big Furry Friend", "Teemo", "Veigar"} and stats["over_level_frames"] == 0
    assert board["Teemo"]["hex"] == board["Big Furry Friend"]["hex"] == [3, 1]
    assert board["Teemo"]["star"] == 2


def test_team_size_item_raises_the_cap():
    rows = _rows([[_unit("h00", "Ashe", items=["Tactician's Crown"]), _unit("h01", "Taric"),
                   _unit("h02", "Sona", p=0.3)]])
    out, stats = clean_units(rows, [2], load_game_data())
    assert len(out[0]["board"]) == 3 and stats["over_level_frames"] == 0


def test_elder_dragon_takes_two_slots():
    rows = _rows([[_unit("h00", "Elder Dragon"), _unit("h01", "Taric"), _unit("h02", "Ashe", p=0.3)]])
    out, _ = clean_units(rows, [3], load_game_data())
    assert sorted(u["name"] for u in out[0]["board"]) == ["Elder Dragon", "Taric"]


def test_emblem_adds_trait():
    g = load_game_data()
    trait = g.emblems["Brawler Emblem"]
    plain = g.trait_counts(["Taric"], [{"name": "Taric", "items": []}]).get(trait, 0)
    with_emblem = g.trait_counts(["Taric"], [{"name": "Taric", "items": ["Brawler Emblem"]}]).get(trait, 0)
    assert with_emblem == plain + 1 or "Brawler" in g.champions["Taric"].traits


_TEN = [_unit(f"h0{c}", n) for c, n in enumerate(["Ashe", "Taric", "Sona", "Gnar", "Vi", "Ivern", "Rakan"])] \
    + [_unit("h10", "Lux"), _unit("h11", "Varus"), _unit("h12", "Sivir", p=0.3)]


def test_counter_team_size_overrides_level(monkeypatch):
    # "10/10" at level 9 (an augment): with the counter as the team size, the 10th unit stays
    import src.state.units as U
    monkeypatch.setattr(U, "TEAM_SIZE_FROM", "counter")
    rows = _rows([_TEN] * 3)
    for r in rows:
        r["board_counter"] = [10, 10]
    out, stats = clean_units(rows, [9] * 3, load_game_data(), [(5, 1)] * 3)
    assert len(out[0]["board"]) == 10 and stats["team_size_from_counter"] == 3


def test_team_size_augment_counts():
    # level 9 + New Recruit: 10 units fit, no counter needed; without the augment the least sure goes
    rows = _rows([_TEN] * 3)
    out, _ = clean_units(rows, [9] * 3, load_game_data(), [(5, 1)] * 3, augments=[["New Recruit"]] * 3)
    assert len(out[0]["board"]) == 10
    out, _ = clean_units(rows, [9] * 3, load_game_data(), [(5, 1)] * 3)
    assert len(out[0]["board"]) == 9 and "Sivir" not in [u["name"] for u in out[0]["board"]]


def test_team_size_item_in_the_item_column_counts():
    rows = _rows([_TEN] * 3)
    for r in rows:
        r["bench_items"] = ["Tactician's Cape", "B.F. Sword"]
    out, _ = clean_units(rows, [9] * 3, load_game_data(), [(5, 1)] * 3)
    assert len(out[0]["board"]) == 10


def test_team_size_item_stays_owned_once_seen():
    gd = load_game_data()
    # seen in the column for 3 frames of round 5-1, then not read in 5-2: still +1
    rows = _rows([_TEN] * 6)
    for r in rows[:3]:
        r["bench_items"] = ["Tactician's Crown"]
    out, _ = clean_units(rows, [9] * 6, gd, [(5, 1)] * 3 + [(5, 2)] * 3)
    assert [len(o["board"]) for o in out] == [10] * 6
    assert gd.team_size(9, [], (), ["Coronation"]) == 10      # Coronation hands out a Crown
    assert gd.team_size(8, [], (), ["Cursed Crown"]) == 10


def test_counter_unit_count_needs_agreement():
    units = [_unit("h00", "Ashe"), _unit("h01", "Taric"), _unit("h02", "Sona", p=0.3)]
    rows = _rows([units] * 3)
    rows[1]["board_counter"] = [2, 3]           # one frame alone: not trusted
    out, _ = clean_units(rows, [3] * 3, load_game_data(), [(3, 2)] * 3)
    assert len(out[1]["board"]) == 3
    for r in rows:
        r["board_counter"] = [2, 3]             # all agree: the least sure unit goes
    out, _ = clean_units(rows, [3] * 3, load_game_data(), [(3, 2)] * 3)
    assert sorted(u["name"] for u in out[1]["board"]) == ["Ashe", "Taric"]


def _counted(readings, count):
    rows = _rows(readings)
    for r in rows:
        r["board_counter"] = [count, 9]
    return rows


def test_hidden_unit_carried_when_counter_says_it_is_there():
    a, b, c = _unit("h00", "Ashe"), _unit("h01", "Taric"), _unit("h02", "Sona")
    # Sona's bar hidden for the last 4 frames (longer than a flicker), counter still says 3
    rows = _counted([[a, b, c]] * 3 + [[a, b]] * 4, 3)
    out, stats = clean_units(rows, [9] * 7, load_game_data(), [(4, 1)] * 7)
    assert sorted(u["name"] for u in out[-1]["board"]) == ["Ashe", "Sona", "Taric"]
    assert [u for u in out[-1]["board"] if u["name"] == "Sona"][0]["carried"]
    assert stats["units_carried"] >= 1


def test_moved_unit_not_carried_twice():
    a, b = _unit("h00", "Ashe"), _unit("h01", "Taric")
    moved = _unit("h05", "Taric")
    rows = _counted([[a, b]] * 3 + [[a, moved]] * 4, 3)   # counter misreads 3; Taric only moved
    out, _ = clean_units(rows, [9] * 7, load_game_data(), [(4, 1)] * 7)
    assert sorted(u["name"] for u in out[-1]["board"]) == ["Ashe", "Taric"]


def test_nothing_carried_without_counter_or_level():
    a, b, c = _unit("h00", "Ashe"), _unit("h01", "Taric"), _unit("h02", "Sona")
    rows = _rows([[a, b, c]] * 3 + [[a, b]] * 4)
    out, stats = clean_units(rows, [None] * 7, load_game_data(), [(4, 1)] * 7)
    assert len(out[-1]["board"]) == 2 and stats["units_carried"] == 0


def test_vanished_unit_carried_up_to_the_team_size():
    # no counter, level 3: the board should be full, so Sona (seen a moment ago) is put back
    a, b, c = _unit("h00", "Ashe"), _unit("h01", "Taric"), _unit("h02", "Sona")
    rows = _rows([[a, b, c]] * 3 + [[a, b]] * 4)
    out, stats = clean_units(rows, [3] * 7, load_game_data(), [(4, 1)] * 7)
    assert len(out[3]["board"]) == 3 and out[3]["board"][2].get("carried")
    # ...but not when it went to the bench
    rows = _rows([[a, b, c]] * 3 + [[a, b, _unit("s0", "Sona")]] * 4)
    out, _ = clean_units(rows, [3] * 7, load_game_data(), [(4, 1)] * 7)
    assert [u["name"] for u in out[3]["board"]] == ["Ashe", "Taric"]


def test_tooltip_covered_reading_is_filled_from_neighbours():
    a = _unit("h00", "Ashe", star=2)
    covered = {"at": "h00", "covered": True}
    # 3 covered frames in a row would otherwise read as a lasting empty hex
    rows = _rows([[a], [a], [covered], [covered], [covered], [a]])
    out, stats = clean_units(rows, [5] * 6)
    assert all(o["board"] and o["board"][0]["name"] == "Ashe" and o["board"][0]["star"] == 2 for o in out)
    assert stats["covered_filled"] == 3


def test_all_covered_position_stays_empty():
    rows = _rows([[{"at": "s3", "covered": True}]] * 3)
    out, _ = clean_units(rows, [5] * 3)
    assert all(not o["bench"] for o in out)


def test_board_carried_through_unread_frames():
    rows = _rows([[_unit("h10", "Ashe"), _unit("s4", "Jinx")]]) + [{"frame": 10}, {"frame": 12}]
    out, _ = clean_units(rows, [3] * 3)
    assert out[2]["board"][0]["name"] == "Ashe" and not out[2]["read"]
    assert out[2]["bench"][0]["slot"] == 4


def test_loose_unit_kept_only_when_counter_is_short():
    a, b = _unit("h00", "Ashe"), _unit("h01", "Taric")
    dragged = dict(_unit("h05", "Sona", p=0.8), loose=True)
    rows = _counted([[a, b, dragged]] * 3, 3)        # counter: 3 on the board
    out, _ = clean_units(rows, [9] * 3, load_game_data(), [(4, 1)] * 3)
    assert sorted(u["name"] for u in out[1]["board"]) == ["Ashe", "Sona", "Taric"]
    rows = _counted([[a, b, dragged]] * 3, 2)        # counter: 2, the loose one is from the bench
    out, stats = clean_units(rows, [9] * 3, load_game_data(), [(4, 1)] * 3)
    assert sorted(u["name"] for u in out[1]["board"]) == ["Ashe", "Taric"]
    assert stats["loose_dropped"] == 3


def test_sure_unit_not_erased_between_empty_frames():
    # bar hidden on most frames, but the one reading is sure: the unit was there
    rows = _rows([[], [], [_unit("h10", "Rammus", p=0.96)], [], []])
    out, _ = clean_units(rows, [5] * 5)
    assert [u["name"] for u in out[2]["board"]] == ["Rammus"]
    # an unsure lone reading between empty frames is still taken as noise
    rows = _rows([[], [], [_unit("h10", "Rammus", p=0.4)], [], []])
    out, _ = clean_units(rows, [5] * 5)
    assert out[2]["board"] == []


# --- step 6: stretches with the same gold and bench (Hamza, 2026-11-24) ---

def _stretch_rows(boards, gold, bench=("s0", "Vi")):
    """Read rows of one round: each board plus the same bench unit, with the given gold per row."""
    return [{"frame": i * 2, "units_raw": b + [_unit(*bench)]} for i, b in enumerate(boards)], gold


def test_unit_missing_longer_than_a_flicker_is_filled_when_nothing_else_changed():
    ashe, jinx = _unit("h03", "Ashe"), _unit("h05", "Jinx", p=0.7)
    boards = [[ashe, jinx]] * 3 + [[ashe]] * 4 + [[ashe, jinx]] * 3     # 4 frames: no flicker
    rows, gold = _stretch_rows(boards, [10] * 10)
    out, stats = clean_units(rows, [5] * 10, rounds=[(2, 1)] * 10, gold=gold)
    assert all(sorted(u["name"] for u in o["board"]) == ["Ashe", "Jinx"] for o in out)
    assert out[4]["board"][1]["hex"] == [0, 5] and out[4]["board"][1]["filled"]
    assert stats["stretch_filled"] == 4


def test_gold_change_ends_the_stretch():
    ashe, jinx = _unit("h03", "Ashe"), _unit("h05", "Jinx", p=0.7)
    boards = [[ashe, jinx]] * 3 + [[ashe]] * 4 + [[ashe, jinx]] * 3
    rows, _ = _stretch_rows(boards, None)
    gold = [10] * 3 + [12] * 4 + [10] * 3      # sold then bought back: two changes
    out, _ = clean_units(rows, [None] * 10, rounds=[(2, 1)] * 10, gold=gold)
    assert [len(o["board"]) for o in out] == [2] * 3 + [1] * 4 + [2] * 3


def test_bench_change_ends_the_stretch():
    ashe, jinx = _unit("h03", "Ashe"), _unit("h05", "Jinx", p=0.7)
    rows = [{"frame": i * 2, "units_raw": b} for i, b in enumerate(
        [[ashe, jinx]] * 3 + [[ashe, _unit("s2", "Jinx")]] * 4 + [[ashe, jinx]] * 3)]
    out, _ = clean_units(rows, [None] * 10, rounds=[(2, 1)] * 10, gold=[10] * 10)
    assert [len(o["board"]) for o in out] == [2] * 3 + [1] * 4 + [2] * 3


def test_unread_gold_links_only_when_the_readings_around_agree():
    ashe, jinx = _unit("h03", "Ashe"), _unit("h05", "Jinx", p=0.7)
    boards = [[ashe, jinx]] * 3 + [[ashe]] * 4 + [[ashe, jinx]] * 3
    rows, _ = _stretch_rows(boards, None)
    out, _ = clean_units(rows, [None] * 10, rounds=[(2, 1)] * 10, gold=[10] * 3 + [None] * 4 + [10] * 3)
    assert [len(o["board"]) for o in out] == [2] * 10
    out, _ = clean_units(rows, [None] * 10, rounds=[(2, 1)] * 10, gold=[10] * 3 + [None] * 4 + [13] * 3)
    assert [len(o["board"]) for o in out] == [2] * 3 + [1] * 4 + [2] * 3


def test_stretch_drops_a_lasting_misread_extra_unit():
    ashe = _unit("h03", "Ashe")
    boards = [[ashe]] * 5 + [[ashe, _unit("h12", "Lux", p=0.4)]] * 3 + [[ashe]] * 4
    rows, gold = _stretch_rows(boards, [10] * 12)
    out, stats = clean_units(rows, [5] * 12, rounds=[(2, 1)] * 12, gold=gold)
    assert all([u["name"] for u in o["board"]] == ["Ashe"] for o in out)
    assert stats["stretch_removed"] == 3


def test_stretch_gives_one_star_level():
    boards = [[_unit("h03", "Ashe", star=2)]] * 5 + [[_unit("h03", "Ashe", star=1, p=0.6)]] * 3
    rows, gold = _stretch_rows(boards, [10] * 8)
    out, _ = clean_units(rows, [5] * 8, rounds=[(2, 1)] * 8, gold=gold)
    assert [o["board"][0]["star"] for o in out] == [2] * 8


def test_stretch_takes_the_counters_count():
    ashe, jinx = _unit("h03", "Ashe"), _unit("h05", "Jinx", p=0.9)
    boards = [[ashe, jinx]] * 2 + [[ashe]] * 6                  # Jinx mostly hidden: the vote alone drops it
    rows, gold = _stretch_rows(boards, [10] * 8)
    for r in rows:
        r["board_counter"] = [2, 5]
    out, _ = clean_units(rows, [5] * 8, rounds=[(2, 1)] * 8, gold=gold)
    assert [len(o["board"]) for o in out] == [2] * 8


def test_unit_dragged_over_another_goes_back_to_its_hex():
    ashe, jinx = _unit("h03", "Ashe"), _unit("h05", "Jinx")
    # frames 3-5 (longer than a flicker): Jinx's bar gone from h05, h03 read as Jinx
    # (dragged over Ashe), Ashe missing
    boards = [[ashe, jinx]] * 3 + [[_unit("h03", "Jinx", p=0.5)]] * 3 + [[ashe, jinx]] * 3
    rows, gold = _stretch_rows(boards, [10] * 9)
    out, stats = clean_units(rows, [5] * 9, rounds=[(2, 1)] * 9, gold=gold)
    for o in out[3:6]:
        assert {(u["name"], tuple(u["hex"])) for u in o["board"]} == {("Ashe", (0, 3)), ("Jinx", (0, 5))}
    assert stats["stretch_stacked"] == 3


from src.state.units import accounted, free_unit_round


def test_free_unit_rounds():
    assert free_unit_round((1, 3)) and free_unit_round((3, 4)) and free_unit_round((4, 7))
    assert free_unit_round((2, 1)) and free_unit_round((4, 2)) and free_unit_round(None)
    assert not free_unit_round((3, 3)) and not free_unit_round((5, 1))


def test_accounted_champions():
    rows = [{"shop_slots": ["Ashe", None], "units_raw": []},                   # 3-3: Ashe in the shop
            {"shop_slots": [], "units_raw": [_unit("h00", "Vi", p=0.95)]},     # 3-3: Vi read surely
            {"shop_slots": [], "units_raw": [_unit("h00", "Lux", p=0.6)] * 2},  # 3-4 carousel: Lux arrives
            {"shop_slots": [], "units_raw": []},                               # 3-5
            {"shop_slots": [], "units_raw": []}]                               # 3-6
    ok = accounted(rows, [(3, 3), (3, 3), (3, 4), (3, 5), (3, 6)], {"_unknown"})
    assert {"Ashe", "Vi", "_unknown"} <= ok[0] and ok[2] is None
    assert "Lux" in ok[3] and "Ashe" not in ok[3]          # Lux from the carousel; Ashe's shop is 2 rounds back
    assert ok[4] == {"_unknown"}


def test_doubted_reading_takes_a_next_guess_that_had_a_way_there():
    rows = [{"frame": 0, "shop_slots": ["Ashe"], "units_raw": []},
            {"frame": 2, "units_raw": [dict(_unit("h03", "Jinx", p=0.6), alt=[["Ashe", 0.3], ["Vi", 0.05]])]},
            {"frame": 4, "units_raw": [_unit("h04", "Lux", p=0.8)]}]
    out, stats = clean_units(rows, [5] * 3, rounds=[(3, 3)] * 3)
    assert [u["name"] for u in out[1]["board"]] == ["Ashe"]
    lux = next(u for u in out[2]["board"] if u["name"] == "Lux")
    assert lux["doubted"] and lux["p"] == 0.4
    assert stats["doubted_renamed"] == 1 and stats["doubted"] == 1


from src.state.sequence import special_mode


def test_choncc_game_found_by_a_stage_one_four_cost():
    rows = [{"frame": i, "stage": 1, "round_num": 2, "units_raw": [_unit("s0", "Sett", p=0.95)]} for i in range(3)]
    mode, why = special_mode(rows)
    assert mode == "choncc" and "Sett" in why
    assert special_mode(rows[:2])[0] is None                      # two frames could be misreads
    rows[0]["units_raw"][0]["p"] = 0.5
    assert special_mode(rows)[0] is None                          # unsure readings don't count


def test_choncc_game_found_by_its_items_and_normal_games_pass():
    assert special_mode([{"frame": 0, "stage": 3, "bench_items": ["Choncc's Spork"]}])[0] == "choncc"
    normal = [{"frame": i, "stage": 1, "units_raw": [_unit("s0", "Karma")], "shop_slots": ["Akali", "Leona"]}
              for i in range(5)]
    normal += [{"frame": 9, "stage": 3, "units_raw": [_unit("h00", "Sett")]}]   # a 4-cost later is normal
    assert special_mode(normal) == (None, "")


def test_choncc_items_are_not_set_items():
    assert not any("Choncc" in i for i in load_game_data().team_size_items)


def test_combat_bench_without_bars_keeps_the_bench():
    # mid-fight the game often hides bench health bars: an empty combat reading is no evidence
    plan = [_unit("h03", "Ashe"), _unit("s0", "Vi"), _unit("s1", "Lux")]
    rows = _rows([plan, plan] + [None] * 6 + [plan, plan])
    for r in rows[2:8]:
        r.pop("units_raw")
        r["bench_raw"] = []
    rows[4]["bench_raw"] = [_unit("s1", "Lux")]
    out, stats = clean_units(rows, [5] * 10)
    assert stats["bench_only_frames"] == 6
    assert all(sorted(u["name"] for u in o["bench"]) == ["Lux", "Vi"] for o in out)
    assert all([u["name"] for u in o["board"]] == ["Ashe"] for o in out)


def test_unit_read_on_the_combat_bench_counts():
    rows = _rows([[_unit("s0", "Vi")]] * 2 + [None] * 6 + [[_unit("s0", "Vi"), _unit("s2", "Lux")]] * 2)
    for r in rows[2:8]:
        r.pop("units_raw")
        r["bench_raw"] = [_unit("s0", "Vi"), _unit("s2", "Lux")]     # bought during combat
    out, _ = clean_units(rows, [5] * 10)
    assert [sorted(u["name"] for u in o["bench"]) for o in out[3:]] == [["Lux", "Vi"]] * 7


def test_away_bench_used_only_where_it_is_his():
    from src.state.units import away_bench_rejected
    plan = [_unit("h03", "Ashe"), _unit("s0", "Vi"), _unit("s1", "Lux")]
    rows = _rows([plan, plan] + [None] * 4 + [plan])
    for i, bench in zip(range(2, 6), [[_unit("s0", "Vi"), _unit("s2", "Jinx")],    # his + one bought
                                      [_unit("s0", "Zed"), _unit("s1", "Kai'Sa")],  # someone else's
                                      [],                                           # bars hidden
                                      [_unit("s1", "Lux")]]):
        rows[i].pop("units_raw")
        rows[i].update(bench_raw=bench, bench_away=True)
    assert away_bench_rejected(rows) == {3}
    out, stats = clean_units(rows, [5] * 7)
    assert stats["away_bench_rejected"] == 1 and stats["away_bench_frames"] == 3
    assert all("Zed" not in [u["name"] for u in o["bench"]] for o in out)
    assert sorted(u["name"] for u in out[2]["bench"]) == ["Jinx", "Lux", "Vi"]


def _fight(rows, span, slots):
    """rows[span] become fight frames without bars; slots: {slot: (name, p)}, every other slot a sure empty."""
    for i in span:
        rows[i].pop("units_raw", None)
        rows[i]["bench_raw"] = []
        rows[i]["bench_slots"] = [list(slots.get(s, ("_none", 0.99))) for s in range(9)]


def _names(o):
    return sorted(u["name"] for u in o["bench"])


def test_unit_gone_from_its_slot_mid_fight_leaves_then_and_not_at_the_next_planning():
    before, after = [_unit("s0", "Vi"), _unit("s1", "Lux")], [_unit("s0", "Vi")]
    rows = _rows([before] * 2 + [None] * 8 + [after] * 2)
    _fight(rows, range(2, 5), {0: ("Vi", 0.95), 1: ("Lux", 0.95)})
    _fight(rows, range(5, 10), {0: ("Vi", 0.95)})
    out, _ = clean_units(rows, [5] * 12)
    assert [_names(o) for o in out] == [["Lux", "Vi"]] * 5 + [["Vi"]] * 7


def test_unsure_slot_mid_fight_is_no_evidence():
    plan = [_unit("s0", "Vi"), _unit("s1", "Lux")]
    rows = _rows([plan] * 2 + [None] * 6 + [plan] * 2)
    _fight(rows, range(2, 8), {0: ("Vi", 0.95), 1: ("_none", 0.3)})
    out, _ = clean_units(rows, [5] * 10)
    assert all(_names(o) == ["Lux", "Vi"] for o in out)


def test_unit_bought_mid_fight_is_seen_without_its_bar_and_keeps_the_star_read_later():
    rows = _rows([[_unit("s0", "Vi")]] * 2 + [None] * 6 + [[_unit("s0", "Vi"), _unit("s2", "Lux", star=2)]] * 2)
    _fight(rows, range(2, 5), {0: ("Vi", 0.95)})
    _fight(rows, range(5, 8), {0: ("Vi", 0.95), 2: ("Lux", 0.95)})
    out, _ = clean_units(rows, [5] * 10)
    assert [_names(o) for o in out] == [["Vi"]] * 5 + [["Lux", "Vi"]] * 5
    assert [u["star"] for u in out[6]["bench"] if u["name"] == "Lux"] == [2]


def test_anvil_is_no_unit_and_is_listed_apart():
    plan = [_unit("s0", "Vi")]
    rows = _rows([plan] * 2 + [None] * 4 + [plan] * 2)
    _fight(rows, range(2, 6), {0: ("Vi", 0.95), 3: ("Component Anvil", 0.97)})
    for r in rows[:2] + rows[6:]:
        r["bench_slots"] = [["Component Anvil", 0.97] if s == 3 else ["_none", 0.99] for s in range(9)]
    out, _ = clean_units(rows, [5] * 8)
    assert all(_names(o) == ["Vi"] for o in out)
    assert all(o["bench_objects"] == [{"name": "Component Anvil", "slot": 3}] for o in out)


def test_planning_bench_still_goes_by_the_bars():
    # a planning slot without a bar stays empty whatever the slot reading says
    rows = _rows([[_unit("s0", "Vi")]] * 4)
    for r in rows:
        r["bench_slots"] = [["Vi", 0.95], ["Lux", 0.95]] + [["_none", 0.99]] * 7
    out, _ = clean_units(rows, [5] * 4)
    assert all(_names(o) == ["Vi"] for o in out)


def test_empty_slot_counts_from_a_lower_confidence_than_a_unit():
    # the model says "empty" with ~0.8 at most, champions with 0.9+
    before, after = [_unit("s0", "Vi"), _unit("s1", "Lux")], [_unit("s0", "Vi")]
    rows = _rows([before] * 2 + [None] * 6 + [after] * 2)
    _fight(rows, range(2, 8), {0: ("Vi", 0.95), 1: ("_none", 0.75), 4: ("Zyra", 0.75)})
    out, _ = clean_units(rows, [5] * 10)
    assert [_names(o) for o in out[2:]] == [["Vi"]] * 8


def test_bench_travelling_to_an_away_fight_is_not_empty():
    # his units teleport to the other arena first: his own board stands empty for 2-3 s, then the
    # camera follows, there too before the units land (kLX5YxRApcc/game_02 12322-12325)
    plan = [_unit("s0", "Vi"), _unit("s1", "Lux")]
    rows = _rows([plan] * 2 + [None] * 9 + [plan] * 2)
    _fight(rows, range(2, 7), {})
    _fight(rows, range(7, 11), {0: ("Vi", 0.95), 1: ("Lux", 0.95)})
    for r in rows[5:11]:
        r["bench_away"] = True
    out, _ = clean_units(rows, [5] * 13)
    assert all(_names(o) == ["Lux", "Vi"] for o in out)
    assert [o["bench_read"] for o in out[2:11]] == [False] * 5 + [True] * 4


def test_units_sold_in_an_away_fight_are_gone_once_the_bench_is_home():
    """v2948143748/game_04 at 2-2: five units sold while away stood on his bench for the first rows of the round."""
    plan = [_unit(f"s{k}", n) for k, n in enumerate(["Vi", "Lux", "Ekko", "Sona"])]
    rows = _rows([plan] * 3 + [None] * 6 + [[_unit("s0", "Vi")]] * 3)
    _fight(rows, range(3, 7), {k: (n, 0.95) for k, n in enumerate(["Vi", "Lux", "Ekko", "Sona"])})
    _fight(rows, range(7, 9), {0: ("Vi", 0.95)})
    for r in rows[3:7]:
        r["bench_away"] = True
    out, _ = clean_units(rows, [5] * 12)
    assert [_names(o) for o in out[7:]] == [["Vi"]] * 5


def test_bench_standing_there_right_after_an_away_view_counts():
    # the camera back home with his bench there (one of four just sold): not travelling
    names = ["Vi", "Lux", "Azir", "Diana"]
    before = [_unit(f"s{k}", n) for k, n in enumerate(names)]
    rows = _rows([before] * 2 + [None] * 6 + [before[:3]] * 2)
    _fight(rows, range(2, 5), {k: (n, 0.95) for k, n in enumerate(names)})
    _fight(rows, range(5, 8), {k: (n, 0.95) for k, n in enumerate(names[:3])})
    for r in rows[2:4]:
        r["bench_away"] = True
    out, _ = clean_units(rows, [5] * 10)
    assert [o["bench_read"] for o in out[2:8]] == [True] * 6
    assert [len(_names(o)) for o in out] == [4] * 5 + [3] * 5


def test_unit_sold_during_an_away_fight_is_still_seen():
    before, after = [_unit("s0", "Vi"), _unit("s1", "Lux")], [_unit("s0", "Vi")]
    rows = _rows([before] * 2 + [None] * 8 + [after] * 2)
    _fight(rows, range(2, 6), {0: ("Vi", 0.95), 1: ("Lux", 0.95)})
    _fight(rows, range(6, 10), {0: ("Vi", 0.95)})
    for r in rows[2:10]:
        r["bench_away"] = True
    out, _ = clean_units(rows, [5] * 12)
    assert [_names(o) for o in out] == [["Lux", "Vi"]] * 6 + [["Vi"]] * 6


def test_last_bench_unit_sold_in_a_fight_at_home_is_seen():
    rows = _rows([[_unit("s1", "Lux")]] * 2 + [None] * 6 + [[]] * 2)
    _fight(rows, range(2, 5), {1: ("Lux", 0.95)})
    _fight(rows, range(5, 8), {})
    out, _ = clean_units(rows, [5] * 10)
    assert [_names(o) for o in out] == [["Lux"]] * 5 + [[]] * 5


def test_half_sure_empty_slot_counts_as_empty():
    # eUOJYk4MKaY/game_00 2912: Sett sold, the slot then reads "_none" at ~0.45 for 80 s
    from src.state.units import slot_evidence
    slots = [["_none", 0.45], ["_none", 0.35], ["Sett", 0.6]] + [None] * 6
    units, empty, _ = slot_evidence({"bench_slots": slots})
    assert empty == {"s0"} and units == []
    # on an away board the slots sit slightly off: kLX5YxRApcc/game_02 13781-13794 Hecarim, plainly there, read so
    assert slot_evidence({"bench_slots": slots, "bench_away": True})[1] == set()
    assert slot_evidence({"bench_slots": [["_none", 0.75]] + slots[1:], "bench_away": True})[1] == {"s0"}


def _away(rows, span):
    for i in span:
        rows[i]["bench_away"] = True


def test_slot_a_unit_stood_on_away_and_half_empty_ever_since_is_empty():
    # ev6dfSvJuJ8/game_04 21401-21425: Akali sold on another arena, her slot then "_none" at ~0.5 on every frame
    before, after = [_unit("s0", "Vi"), _unit("s1", "Lux")], [_unit("s0", "Vi")]
    rows = _rows([before] * 2 + [None] * 8 + [after] * 2)
    _fight(rows, range(2, 5), {0: ("Vi", 0.95), 1: ("Lux", 0.95)})
    _fight(rows, range(5, 10), {0: ("Vi", 0.95), 1: ("_none", 0.5)})
    _away(rows, range(2, 10))
    out, _ = clean_units(rows, [5] * 12)
    assert [_names(o) for o in out] == [["Lux", "Vi"]] * 5 + [["Vi"]] * 7


def test_slot_half_empty_away_all_along_or_for_one_frame_is_no_evidence():
    # kLX5YxRApcc/game_02 13781-13794: Hecarim, plainly there, read so on that whole arena
    plan = [_unit("s0", "Vi"), _unit("s1", "Lux")]
    rows = _rows([plan] * 2 + [None] * 6 + [plan] * 2)
    _fight(rows, range(2, 8), {0: ("Vi", 0.95), 1: ("_none", 0.5)})
    _away(rows, range(2, 8))
    assert all(_names(o) == ["Lux", "Vi"] for o in clean_units(rows, [5] * 10)[0])
    _fight(rows, range(2, 8), {0: ("Vi", 0.95), 1: ("Lux", 0.95)})
    _fight(rows, range(4, 5), {0: ("Vi", 0.95), 1: ("_none", 0.5)})
    assert all(_names(o) == ["Lux", "Vi"] for o in clean_units(rows, [5] * 10)[0])


# a unit that can't be told, between readings of one champion on its spot (name_hidden)

def _hidden_case(names, rounds=None, at="h03"):
    rows = _rows([[_unit(at, n, star=2)] if n else [] for n in names])
    out, stats = clean_units(rows, [5] * len(names), rounds=rounds or [(3, 1)] * len(names))
    return [(o["board"] + o["bench"])[0]["name"] if o["board"] + o["bench"] else None for o in out], stats


def test_unit_hidden_between_readings_of_one_champion_is_that_champion():
    # nkFgoUAcU-w/game_00 3422: a flash hides every unit for 11 frames, only the bars show
    for at in ("h03", "s4"):
        names, stats = _hidden_case(["Ashe"] * 3 + ["_unknown"] * 6 + ["Ashe"] * 3, at=at)
        assert names == ["Ashe"] * 12
        assert stats["hidden_named"] == 6


def test_hidden_unit_between_two_champions_stays_open():
    names, _ = _hidden_case(["Ashe"] * 3 + ["_unknown"] * 6 + ["Vi"] * 3)
    assert names[3:9] == ["_unknown"] * 6


def test_hidden_unit_never_seen_before_or_after_stays_open():
    assert _hidden_case(["_unknown"] * 6 + ["Ashe"] * 3)[0][:6] == ["_unknown"] * 6
    assert _hidden_case(["Ashe"] * 3 + ["_unknown"] * 6)[0][3:] == ["_unknown"] * 6


def test_hidden_over_a_fight_counts_over_two_rounds_not():
    names = ["Ashe"] * 3 + ["_unknown"] * 6 + ["Ashe"] * 3
    assert _hidden_case(names, [(3, 1)] * 3 + [(3, 2)] * 9)[0] == ["Ashe"] * 12
    assert _hidden_case(names, [(3, 1)] * 3 + [(3, 2)] * 6 + [(3, 3)] * 3)[0][3:9] == ["_unknown"] * 6


def test_a_spot_empty_in_between_breaks_it():
    from src.state.units import name_hidden
    out = [{"board": [{"name": n, "hex": [0, 3], "star": 1}] if n else [], "bench": []} for n in ("Ashe", None, "_unknown", "Ashe")]
    assert name_hidden(out, [0, 1, 2, 3], [(3, 1)] * 4) == 0
    assert out[2]["board"][0]["name"] == "_unknown"


def _by_spot(per_row):
    return [{"board": [{"name": n, "hex": [int(at[1]), int(at[2])], "star": s} for at, (n, s) in r.items() if at[0] == "h"],
             "bench": [{"name": n, "slot": int(at[1]), "star": s} for at, (n, s) in r.items() if at[0] == "s"]} for r in per_row]


def test_a_unit_that_moved_while_it_could_not_be_told_is_the_one_missing_elsewhere():
    # 11q1c-qgT18/game_04 at 3-4: Jax from the bench onto h12 as a flash begins, h12 not told until the next round
    from src.state.units import name_hidden
    jax, un, vi = ("Jax", 1), ("_unknown", 1), ("Vi", 1)
    out = _by_spot([{"s1": jax, "h00": vi}] * 3 + [{"h00": vi}] + [{"h12": un, "h00": vi}] * 5 + [{"h12": jax, "h00": vi}] * 3)
    assert name_hidden(out, list(range(12)), [(3, 4)] * 7 + [(3, 5)] * 5) == 5
    assert all(o["board"][0]["name"] == "Jax" for o in out[4:9])


def test_two_units_not_told_that_were_moved_after_keep_their_places():
    # 9UQXNhcp0Xc/game_13 at 4-3: Swain h04 and Braum h05 not told through the fight, Braum on h04 after it
    from src.state.units import name_hidden
    swain, braum, un = ("Swain", 2), ("Braum", 2), ("_unknown", 2)
    out = _by_spot([{"h04": swain, "h05": braum}] * 4 + [{"h04": un, "h05": un}] * 5 + [{"h04": braum, "s2": swain}] * 4)
    assert name_hidden(out, list(range(13)), [(4, 3)] * 13) == 10
    assert all([u["name"] for u in o["board"]] == ["Swain", "Braum"] for o in out[4:9])


def test_a_unit_not_told_is_no_champion_that_stands_elsewhere_meanwhile():
    from src.state.units import name_hidden
    jax, un = ("Jax", 1), ("_unknown", 1)
    out = _by_spot([{"s1": jax}] * 3 + [{"s1": jax, "h12": un}] * 5 + [{"h12": jax}] * 3)
    assert name_hidden(out, list(range(11)), [(3, 4)] * 11) == 0
    out = _by_spot([{"s1": jax}] * 3 + [{"h12": ("_unknown", 2)}] * 5 + [{"h12": jax}] * 3)      # another star
    assert name_hidden(out, list(range(11)), [(3, 4)] * 11) == 0


def test_a_champion_read_between_two_looks_at_another_on_one_spot_is_that_one():
    # v2948143748/game_16 at 3-2: Gnar on the last bench slot reads as Kennen for five rows, twice
    from src.state.units import drop_flips
    gnar, ken, vi = ("Gnar", 1), ("Kennen", 1), ("Vi", 1)
    out = _by_spot([{"s8": gnar, "h00": vi}] * 5 + [{"s8": ken, "h00": vi}] * 5 + [{"s8": gnar, "h00": vi}] * 5)
    assert drop_flips(out, list(range(15)), [(3, 2)] * 15) == 5
    assert all(o["bench"][0]["name"] == "Gnar" for o in out)


def test_a_unit_that_made_room_for_another_is_no_misread():
    from src.state.units import drop_flips
    gnar, ken = ("Gnar", 1), ("Kennen", 1)
    for per_row in ([{"s8": gnar}] * 5 + [{"s8": ken, "s2": gnar}] * 5 + [{"s8": gnar}] * 5,          # Gnar elsewhere meanwhile
                    [{"s8": gnar, "s2": ken}] * 5 + [{"s8": ken}] * 5 + [{"s8": gnar, "s2": ken}] * 5,  # Kennen from elsewhere
                    [{"s8": gnar}] * 5 + [{"s8": ken}] * 30 + [{"s8": gnar}] * 5,                       # too long for a misread
                    [{"s8": gnar}] * 5 + [{}] + [{"s8": ken}] * 5 + [{"s8": gnar}] * 5):                # the slot was empty
        out = _by_spot(per_row)
        assert drop_flips(out, list(range(len(out))), [(3, 2)] * len(out)) == 0


# Rakan's clones (Boy Band, Set 19): three Rakans on the board, one team slot

def test_clones_take_no_team_slot():
    from collections import Counter
    game = load_game_data("TFTSet19")
    assert game.cloned == {"Rakan"}
    assert game.slots("Rakan") == 1 and game.slots("Rakan", 1) == 0
    assert game.slots("Ashe", 1) == 1 and game.slots("MEEP!", 1) == 0
    assert load_game_data("TFTSet18").cloned == set()


def test_clones_do_not_push_a_unit_off_the_board():
    # y9MEXIgsZhw/game_03 17771: counter 9/9, three Rakans among eleven bars: Gwen, the least sure, was dropped
    game = load_game_data("TFTSet19")
    names = ["K'Sante", "Elise", "Shyvana", "Rakan", "Rakan", "Rakan", "Annie"]
    units = [_unit(f"h0{c}", n) for c, n in enumerate(names)] + [_unit("h10", "Olaf"), _unit("h12", "Braum"), _unit("h34", "Gwen", p=0.3)]
    rows = [dict(r, board_counter=[8, 8]) for r in _rows([units] * 6)]
    out, _ = clean_units(rows, [8] * 6, game, rounds=[(6, 1)] * 6, gold=[10] * 6)
    for o in out:
        assert sorted(u["name"] for u in o["board"]) == sorted(names + ["Olaf", "Braum", "Gwen"])


def test_a_ninth_champion_is_still_too_many_beside_clones():
    game = load_game_data("TFTSet19")
    names = ["K'Sante", "Elise", "Shyvana", "Rakan", "Rakan", "Rakan", "Annie"]
    units = [_unit(f"h0{c}", n) for c, n in enumerate(names)] + [_unit("h10", "Olaf"), _unit("h12", "Braum"), _unit("h34", "Gwen", p=0.5), _unit("h36", "Jinx", p=0.3)]
    rows = [dict(r, board_counter=[8, 8]) for r in _rows([units] * 6)]
    out, _ = clean_units(rows, [8] * 6, game, rounds=[(6, 1)] * 6)
    assert sorted(u["name"] for u in out[2]["board"]) == sorted(names + ["Olaf", "Braum", "Gwen"])


def test_clones_do_not_make_another_unit_look_temporary():
    # three Rakans beside a counter of 8: nothing over the counter, so a new 2-star is no hired unit
    game = load_game_data("TFTSet19")
    names = ["K'Sante", "Elise", "Shyvana", "Rakan", "Rakan", "Rakan", "Annie"]
    units = [_unit(f"h0{c}", n) for c, n in enumerate(names)] + [_unit("h10", "Olaf"), _unit("h12", "Braum"), _unit("h34", "Gwen", star=2)]
    rows = [dict(r, board_counter=[8, 8]) for r in _rows([units] * 6)]
    out, stats = clean_units(rows, [8] * 6, game, rounds=[(6, 1)] * 6)
    assert stats["temporary_rounds"] == 0


def test_a_counter_far_below_the_units_clearly_read_is_a_misread():
    # Set 19 (y9MEXIgsZhw/game_00): a grown Dr. Mundo stands before the "9/9", read as "2" for 30 frames;
    # the board of eight clearly read units was cut to two
    names = ["Garen", "Sona", "Taric", "Lux", "Ashe"]
    rows = _counted([[_unit(f"h0{c}", n) for c, n in enumerate(names)]] * 4, 2)
    out, _ = clean_units(rows, [9] * 4, load_game_data(), [(4, 1)] * 4)
    assert all(len(o["board"]) == 5 for o in out)


def test_equal_units_are_kept_in_the_order_read_not_at_random():
    # the same game cleaned twice gave two boards: ties went by a set's order, new on every run (2026-12-24)
    names = [f"Unit {c}" for c in "HCAGBFED"]
    board = {f"h0{i}" if i < 7 else "h10": {"name": n, "p": 0.9} for i, n in enumerate(names)}
    chosen = _stretch_board([board, board], [0, 1], [1.0, 1.0], {0: 5, 1: 5}, lambda name, have: 1)
    assert list(chosen) == names[:5]


def _slots(*names):
    """bench_slots of one frame: a name, "" for an empty slot, None for one under a tooltip."""
    return [None if n is None else [n or "_none", 0.8] for n in names]


def test_bench_slots_wholly_under_a_tooltip_keep_their_units():
    """A tooltip over the bars too: no health bar to be marked covered (9UQXNhcp0Xc/game_03 16641.5)."""
    bench = [_unit("s0", "Ashe"), _unit("s1", "Vi", star=2)]
    rows = _rows([bench, bench, bench[:1], bench[:1], bench[:1], bench[:1], bench])
    for k, r in enumerate(rows):
        r["bench_slots"] = _slots("Ashe", None if 2 <= k <= 5 else "Vi", *[""] * 7)
    out, _ = clean_units(rows, [5] * 7)
    assert [[(u["name"], u["star"]) for u in o["bench"]] for o in out] == [[("Ashe", 1), ("Vi", 2)]] * 7


def test_a_slot_beside_the_tooltip_that_cannot_be_told_keeps_its_unit():
    """Half under the tooltip's edge: read as empty, or as a unit nobody can tell."""
    bench = [_unit("s0", "Ashe"), _unit("s1", "Vi")]
    half = [_unit("s1", "_unknown", star=None, p=.7)]
    rows = _rows([bench, bench, [], [], half, half, half, bench])
    for k, r in enumerate(rows):
        r["bench_slots"] = _slots(None, ("_unknown" if k >= 4 else ""), *[""] * 7) if 2 <= k <= 6 else _slots("Ashe", "Vi", *[""] * 7)
    out, _ = clean_units(rows, [5] * 8)
    assert [[u["name"] for u in o["bench"]] for o in out] == [["Ashe", "Vi"]] * 8


def test_a_unit_gone_from_an_open_slot_is_gone():
    bench = [_unit("s0", "Ashe"), _unit("s1", "Vi")]
    rows = _rows([bench, bench] + [bench[:1]] * 4)
    for k, r in enumerate(rows):
        r["bench_slots"] = _slots("Ashe", "Vi" if k < 2 else "", *[""] * 7)
    out, _ = clean_units(rows, [5] * 6)
    assert [[u["name"] for u in o["bench"]] for o in out] == [["Ashe", "Vi"]] * 2 + [["Ashe"]] * 4


def test_a_bench_whose_bars_vanish_keeps_the_units_still_seen_in_their_slots():
    """The last seconds of planning draw no bench bars (v2948418081/game_04 21728): the units stand there all the same."""
    bench = [_unit("s0", "Ashe", star=2), _unit("s1", "Vi")]
    rows = _rows([bench] * 3 + [[]] * 4)
    for r in rows:
        r["bench_slots"] = [["Ashe", 0.96], ["Vi", 0.95]] + [["_none", 0.8]] * 7
    out, _ = clean_units(rows, [5] * 7)
    assert [[(u["name"], u["star"]) for u in o["bench"]] for o in out] == [[("Ashe", 2), ("Vi", 1)]] * 7


def test_a_slot_with_another_champion_than_its_bar_showed_keeps_nobody():
    rows = _rows([[_unit("s0", "Ashe")]] * 3 + [[]] * 4)
    for k, r in enumerate(rows):
        r["bench_slots"] = [["Ashe" if k < 3 else "Vi", 0.96]] + [["_none", 0.8]] * 8
    out, _ = clean_units(rows, [5] * 7)
    assert [_names(o) for o in out] == [["Ashe"]] * 3 + [[]] * 4


def test_copies_merged_into_a_higher_star_are_not_carried():
    """Three 1-stars become a 2-star: the copies gone are in it, though the board now has a free place
    (v2947419635/game_08: two Yunaras 1 beside the new Yunara 2)."""
    def u(at, name, star):
        return {"at": at, "name": name, "star": star, "p": 0.95, "items": []}
    before = [u("h01", "Vi", 1), u("h02", "Vi", 1), u("h03", "Ekko", 1)]
    after = [u("h01", "Vi", 2), u("h03", "Ekko", 1)]
    rows = [{"frame": 2 * k, "units_raw": before if k < 6 else after} for k in range(12)]
    out, _ = clean_units(rows, [3] * 12, load_game_data("TFTSet18"), [(2, 1)] * 12, [10] * 6 + [9] * 6)
    assert [(x["name"], x["star"]) for x in out[8]["board"]] == [("Vi", 2), ("Ekko", 1)]


def _spot(*frames, elsewhere=None):
    """One unit at h03 (name, confidence) per frame; elsewhere: frames -> a second unit's name, surely read at s2."""
    return [{"frame": 2 * k, "units_raw": [{"at": "h03", "name": n, "star": 1, "p": p, "items": []}] + (
        [{"at": "s2", "name": elsewhere[1], "star": 1, "p": 0.95, "items": []}] if elsewhere and k in elsewhere[0] else [])}
        for k, (n, p) in enumerate(frames)]


def test_a_landing_unit_is_read_as_what_it_surely_is_right_after():
    """v2948418081/game_05 at 3-1: Ezreal at 0.26 on the first row, Kayn at 0.97 from the next one on."""
    out, _ = clean_units(_spot(("Ekko", 0.26), *[("Vi", 0.97)] * 6), [None] * 7)
    assert [o["board"][0]["name"] for o in out] == ["Vi"] * 7


def test_an_unsure_unit_that_goes_elsewhere_is_itself():
    out, _ = clean_units(_spot(*[("Ekko", 0.5)] * 4, *[("Vi", 0.97)] * 6, elsewhere=(range(4, 10), "Ekko")), [None] * 10)
    assert [o["board"][0]["name"] for o in out] == ["Ekko"] * 4 + ["Vi"] * 6


def test_an_unsure_unit_is_not_one_that_stands_elsewhere_and_comes_here_later():
    """v2950395716/game_08 at 3-3: something at 0.3 on s8, Swain on s7; it is sold and Swain dropped on s8."""
    rows = _spot(*[("Ekko", 0.3)] * 4, *[("Vi", 0.97)] * 6, elsewhere=(range(0, 4), "Vi"))
    out, stats = clean_units(rows, [None] * 10)
    assert stats["unsure_settled"] == 0


def test_a_fairly_sure_unit_or_one_just_bought_is_itself():
    out, _ = clean_units(_spot(*[("Ekko", 0.7)] * 4, *[("Vi", 0.97)] * 6), [None] * 10)
    assert [o["board"][0]["name"] for o in out] == ["Ekko"] * 4 + ["Vi"] * 6


def _u(at, name, star=1):
    return {"at": at, "name": name, "star": star, "p": 0.95, "items": []}


def test_a_moved_higher_star_is_not_carried_beside_itself():
    """11q1c-qgT18/game_00 at 2-1: two Zoes 1 become a Zoe 2, who then changes hex: no second Zoe 2 on the old one."""
    frames = [[_u("h01", "Vi"), _u("h02", "Vi"), _u("h03", "Ekko")]] * 5 + [[_u("h01", "Vi", 2), _u("h03", "Ekko")]] * 3 + [
        [_u("h11", "Vi", 2), _u("h03", "Ekko")]] * 5
    rows = [{"frame": 2 * k, "units_raw": f} for k, f in enumerate(frames)]
    out, _ = clean_units(rows, [3] * 13, load_game_data("TFTSet18"), [(2, 1)] * 13, list(range(13)))
    assert [(x["name"], x["star"], x["hex"]) for x in out[9]["board"]] == [("Ekko", 1, [0, 3]), ("Vi", 2, [1, 1])]


def test_a_unit_hidden_as_it_changes_places_is_on_the_other_hex():
    """nkFgoUAcU-w/game_00 at 5-7: Thresh dropped on Olaf's hex, Olaf hidden on Thresh's old one for ten seconds."""
    frames = [[_u("h01", "Vi"), _u("h04", "Sona"), _u("h30", "Ekko")]] * 5 + [[_u("h01", "Sona"), _u("h30", "Ekko")]] * 5 + [
        [_u("h01", "Sona"), _u("h04", "Vi"), _u("h30", "Ekko")]] * 3
    rows = [{"frame": 2 * k, "units_raw": f} for k, f in enumerate(frames)]
    out, _ = clean_units(rows, [3] * 13, load_game_data("TFTSet18"), [(2, 1)] * 13, list(range(13)))
    assert [(x["name"], x["hex"]) for x in out[7]["board"]] == [("Sona", [0, 1]), ("Vi", [0, 4]), ("Ekko", [3, 0])]


def test_a_unit_missing_from_its_own_hex_comes_before_one_that_may_have_changed_places():
    """v2951624825/game_04 at 2-7: Tristana went to the bench, the Ziggs hidden on h36 was still there."""
    ekko, olaf = _u("h30", "Ekko"), _u("h33", "Olaf")
    frames = [[_u("h01", "Vi"), _u("h04", "Sona"), ekko, _u("h20", "Zoe")]] * 5 + [[_u("h01", "Vi"), _u("h04", "Sona"), ekko, olaf]] * 3 + [
        [_u("h01", "Sona"), ekko, olaf]] * 3
    rows = [{"frame": 2 * k, "units_raw": f} for k, f in enumerate(frames)]
    out, _ = clean_units(rows, [4] * 11, load_game_data("TFTSet18"), [(2, 1)] * 11, list(range(11)))
    assert sorted(x["name"] for x in out[9]["board"]) == ["Ekko", "Olaf", "Sona", "Zoe"]
