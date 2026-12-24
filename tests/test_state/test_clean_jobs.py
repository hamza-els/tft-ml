"""clean_states.py with several games at once writes what it writes one by one."""
import json
import sys

from scripts import clean_states


def _states(folder):
    folder.mkdir()
    for g in range(3):
        rows = [{"frame": f, "time_sec": f / 2, "in_game": True, "shop_visible": True, "stage": 2, "round_num": 1 + f // 20,
                 "gold": 10 + g, "hp": 90 - g, "level": 4, "xp_current": 2, "xp_needed": 10, "streak": 1, "home_board": True,
                 "planning": True, "timer_fill": 0.5, "augments": [], "augment_tiers": [], "away_augments": 0, "bench_items": [],
                 "shop": [], "shop_slots": [None] * 5, "other_hp": [80] * 7, "board": [], "bench": []} for f in range(1, 41)]
        (folder / f"game_{g:02d}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return folder


def test_games_cleaned_side_by_side_are_the_same(tmp_path, monkeypatch, capsys):
    out = {}
    for jobs in ("1", "3"):
        folder = _states(tmp_path / jobs)
        monkeypatch.setattr(sys, "argv", ["clean_states.py", "--states", str(folder), "--jobs", jobs])
        clean_states.main()
        out[jobs] = ({p.name: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.clean.jsonl"))}, capsys.readouterr().out)
    assert len(out["1"][0]) == 3 and out["1"] == out["3"]
