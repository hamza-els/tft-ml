"""
Field list, sampling and report of the state checker (scripts/check_states.py); no window opened.

Usage:
    python -m pytest tests/test_state/test_check_states.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.check_states import fields_of, group_of, of_vods, raw_at, report, sample

ROW = {
    "frame": 100, "stage": 3.0, "round_num": 2.0, "gold": 23.0, "hp": 88.0, "level": 6.0,
    "xp_current": 6.0, "xp_needed": 20.0, "streak": -1.0, "planning": True, "home_board": True,
    "shop_slots": [None, "Pebbles", "Kobuko", None, "Lux"], "bench_items": ["Item Remover"],
    "augments": ["Silver Destiny", "Iron Assets"], "augment_tiers": ["silver", "unknown"],
    "other_hp": [100.0, 95.0],
    "board": [{"name": "Leona", "star": 2, "items": ["Sunfire Cape"], "hex": [0, 4], "p": 0.96},
              {"name": "Rengar", "star": 1, "items": [], "hex": [1, 6], "p": 0.9, "carried": True}],
    "bench": [{"name": "Karma", "star": 1, "items": [], "slot": 3, "p": 0.95}],
}


def test_fields_cover_every_cleaned_value():
    f = {k: (g, label, v) for k, g, label, v in fields_of(ROW)}
    assert f["stage"][2] == "3-2" and f["xp"][2] == "6/20" and f["streak"][2] == "-1"
    assert f["shop.1"][2] == "Pebbles" and f["shop.0"][2] == "empty / not read"
    assert f["augment.0"][2] == "Silver Destiny (silver)" and f["augment.1"][2] == "Iron Assets"
    assert f["board.h04.name"][2] == "Leona" and f["board.h04.star"][2] == "2 star"
    assert f["board.h04.items"][2] == "Sunfire Cape" and f["bench.s3.items"][2] == "no items"
    assert "carried" in f["board.h16.name"][1]               # flags shown in the unit's label
    assert f["lobby_hp"][2] == "100 95"
    assert len([k for k in f if k.startswith("board.")]) == 8   # 4 chips per unit


def test_group_of_matches_fields_of():
    for key, group, _, _ in fields_of(ROW):
        assert group_of(key) == group


def test_report_counts_wrong_and_leaves_out_unsure():
    keys = [k for k, _, _, _ in fields_of(ROW)]
    checks = {
        "a/game_00/1": {"shown": keys, "wrong": {"gold": {"value": "23", "note": "28"},
                                                 "board.h04.star": {"value": "2 star", "note": "3"}},
                        "unsure": ["hp"]},
        "a/game_00/2": {"shown": keys, "wrong": {}, "unsure": []},
    }
    rep = {g: (n, w) for g, n, w in report(checks)}
    assert rep["gold"] == (2, 1)
    assert rep["hp"] == (1, 0)                                # the unsure one left out
    assert rep["unit star"] == (6, 1)                         # 3 units x 2 frames
    assert rep["unit there"] == (6, 0)


def test_report_can_be_kept_to_some_vods():
    checks = {"a/game_00/1": {"shown": ["gold"], "wrong": {"gold": {}}}, "-b_c/game_00/2.5": {"shown": ["gold"]}}
    assert list(of_vods(checks, ["-b_c"])) == ["-b_c/game_00/2.5"]
    assert report(of_vods(checks, ["-b_c"])) == [("gold", 1, 0)]
    assert of_vods(checks, None) == checks


def test_sample_spreads_over_games_and_skips_checked():
    rows = {("v", "game_00"): [{"frame": i, "planning": i % 2 == 0} for i in range(50)],
            ("v", "game_01"): [{"frame": i, "planning": True} for i in range(100, 150)]}
    done = {f"v/game_00/{i}" for i in range(10)}
    q = sample(rows, 20, done, planning_only=False, seed=1)
    assert len(q) == 20 and len(set(q)) == 20
    assert sum(1 for _, g, _ in q if g == "game_00") == 10      # even split
    assert not any(f"{v}/{g}/{f}" in done for v, g, f in q)
    q = sample(rows, 100, set(), planning_only=True, seed=1)
    assert all(f % 2 == 0 for _, g, f in q if g == "game_00")


def test_raw_hint():
    raw = {"units_raw": [{"at": "h04", "name": "Leona", "p": 0.93}, {"at": "s3", "covered": True},
                         {"at": "h16", "name": "Rengar", "p": 0.81, "loose": True}]}
    assert raw_at(raw, "board", "h04") == "frame: Leona 0.93"
    assert raw_at(raw, "bench", "s3") == "frame: under a tooltip"
    assert raw_at(raw, "board", "h16") == "frame: Rengar 0.81 loose"
    assert raw_at(raw, "board", "h00") == "frame: nothing here"
    assert raw_at({"units_raw": None}, "board", "h00") == "frame not read"


def test_hover_spots_give_state_and_frame_reading():
    from types import SimpleNamespace
    from scripts.check_states import hover_spots, spot_at
    from src.vision.bench import BenchSlots
    from src.vision.board import BoardHexes
    board, bench = BoardHexes(), BenchSlots()
    raw = dict(ROW, gold=28.0, units_raw=[{"at": "h04", "name": "Leona", "p": 0.96, "star": 2, "items": ["Sunfire Cape"]},
                                          {"at": "h22", "name": "Ashe", "p": 0.91, "star": 1, "items": []}])
    hud = SimpleNamespace(bottom_dx=0, gold_x=1002, stage_icon_xy=(740, 8))
    spots = hover_spots(ROW, raw, hud, board, bench)
    by = {s["title"]: s for s in spots}
    assert by["Gold"]["state"] == "23" and by["Gold"]["frame"] == "28" and by["Gold"]["click"] == "gold"
    assert by["Stage"]["state"] == "3-2"
    assert by["Shop 2"]["state"] == "Pebbles"
    assert by["board h04"]["click"] == "board.h04.name" and "Leona" in by["board h04"]["frame"]
    # a unit the state left out: nothing to cycle, a click notes it as missed
    assert by["board h22"]["state"] == "empty" and "Ashe" in by["board h22"]["frame"]
    assert by["board h22"]["click"] is None and by["board h22"]["missed"] == ("board", "h22")
    # the gold box wins over anything under it; a point on the board finds a hex
    gx, gy, gw, gh = by["Gold"]["box"]
    assert spot_at(spots, gx + gw / 2, gy + gh / 2)["title"] == "Gold"
    cx, cy = board.center(0, 4)
    assert spot_at(spots, cx, cy - 40)["title"].startswith("board ")


def test_hover_spots_on_a_combat_frame_read_the_bench_only():
    from types import SimpleNamespace
    from scripts.check_states import hover_spots
    from src.vision.bench import BenchSlots
    from src.vision.board import BoardHexes
    raw = dict(ROW, bench_raw=[{"at": "s3", "name": "Karma", "p": 0.95, "star": 1, "items": []}])
    spots = hover_spots(ROW, raw, SimpleNamespace(bottom_dx=0, gold_x=None, stage_icon_xy=None),
                        BoardHexes(), BenchSlots())
    by = {s["title"]: s for s in spots}
    assert by["board h04"]["frame"] == "board not read (combat)"
    assert "Karma" in by["bench s3"]["frame"]


def test_anvils_the_item_in_hand_and_the_choice_are_shown():
    row = dict(ROW, bench_objects=[{"name": "Component Anvil", "slot": 0}], item_in_hand="B.F. Sword",
               choice={"kind": "augment", "cards": [["A", "B"], ["C"]]})
    f = {k: (g, v) for k, g, _, v in fields_of(row)}
    assert f["object.s0"] == ("anvils", "Component Anvil")
    assert f["hand_item"] == ("item in hand", "B.F. Sword")
    assert f["choice"] == ("choice", "augment: A > B | C")
    assert all(group_of(k) == g for k, (g, _) in f.items())


def test_hovering_an_anvil_names_it():
    from types import SimpleNamespace
    from scripts.check_states import hover_spots
    from src.vision.bench import BenchSlots
    from src.vision.board import BoardHexes
    row = dict(ROW, bench_objects=[{"name": "Component Anvil", "slot": 0}])
    raw = dict(ROW, units_raw=[], bench_slots=[["Component Anvil", 0.94]] + [["_none", 0.8]] * 8)
    spots = hover_spots(row, raw, SimpleNamespace(bottom_dx=0, gold_x=None, stage_icon_xy=None), BoardHexes(), BenchSlots())
    s = {s["title"]: s for s in spots}["bench s0"]
    assert s["state"] == "Component Anvil" and s["click"] == "object.s0" and "Component Anvil" in s["frame"]


def test_the_bench_is_drawn_where_the_away_arena_has_it():
    from types import SimpleNamespace
    from scripts.check_states import hover_spots
    from src.vision.bench import BenchSlots
    from src.vision.board import BoardHexes
    hud = SimpleNamespace(bottom_dx=0, gold_x=None, stage_icon_xy=None)
    at = lambda raw: next(s["box"][0] for s in hover_spots(ROW, raw, hud, BoardHexes(), BenchSlots()) if s["title"] == "bench s3")
    assert at(dict(ROW, bench_raw=[], bench_dx=-30)) == at(dict(ROW, bench_raw=[])) - 30


def test_a_frames_augment_is_written_like_the_states():
    from scripts.check_states import _aug_raw
    assert _aug_raw("art__Axe_Crescendo__0") == "Axe Crescendo"
    assert _aug_raw("Silver_Destiny__3") == "Silver Destiny" and _aug_raw(None) == "-"


def test_of_a_thinned_video_only_the_random_frames_are_asked(tmp_path, monkeypatch):
    """The other frames kept are the ones the reader found hardest: they would make the score look worse than it is."""
    import json
    from scripts import check_states as cs
    monkeypatch.setattr(cs.paths, "STATES", tmp_path / "states"), monkeypatch.setattr(cs.paths, "FRAMES", tmp_path / "frames")
    (tmp_path / "states" / "v").mkdir(parents=True), (tmp_path / "frames" / "v" / "game_00").mkdir(parents=True)
    rows = "".join(json.dumps({"frame": f}) + "\n" for f in (10, 11, 12.5, 13))
    for name in ("game_00.jsonl", "game_00.clean.jsonl"):
        (tmp_path / "states" / "v" / name).write_text(rows)
    assert sorted(cs.load_states(None)[0]["v", "game_00"]) == [10, 11, 12.5, 13]
    (tmp_path / "frames" / "v" / "thinned.json").write_text(json.dumps({"game_00": {"random": [11, 12.5], "hard": [13]}}))
    assert sorted(cs.load_states(None)[0]["v", "game_00"]) == [11, 12.5]
