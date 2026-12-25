"""Deleting a finished VOD's frames but a small sample (src/data_collection/thin.py)."""
import json

import pytest

from src.data_collection import thin
from src.utils.frames import frame_name


def _rows(n, hard=()):
    raw = [{"frame": 100 + k, "units_raw": [{"at": "h00", "name": "Zac", "p": .3 if k in hard else .95, "items": []}]} for k in range(n)]
    return [{"frame": r["frame"], "planning": True} for r in raw], raw


def test_the_sample_holds_the_least_sure_frames_and_random_ones():
    clean, raw = _rows(2000, hard=(300, 900))
    got = thin.choose(clean, raw, n_random=12, n_hard=2)
    assert set(got["hard"]) == {400, 1000} and len(got["random"]) == 12
    assert got == thin.choose(clean, raw, n_random=12, n_hard=2)            # the same every time


def test_hard_frames_are_not_all_of_one_moment():
    clean, raw = _rows(2000, hard=range(500, 520))
    got = thin.choose(clean, raw, n_random=0, n_hard=5)
    assert len(got["hard"]) == 1 and got["random"] == []


def test_an_icon_without_a_name_is_hard_too():
    clean, raw = _rows(500)
    raw[250]["bench_items"] = ["B.F. Sword", None]
    assert thin.choose(clean, raw, n_random=0, n_hard=3)["hard"] == [350]


def _vod(tmp_path, n=100, clean=True):
    frames, states = tmp_path / "frames" / "vod", tmp_path / "states" / "vod"
    (frames / "game_00").mkdir(parents=True), states.mkdir(parents=True)
    c, raw = _rows(n)
    for r in raw:
        (frames / "game_00" / frame_name(r["frame"])).write_bytes(b"x")
    (states / "game_00.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))
    if clean:
        (states / "game_00.clean.jsonl").write_text("".join(json.dumps(r) + "\n" for r in c))
    return frames, states


def test_only_the_sample_is_left(tmp_path):
    frames, states = _vod(tmp_path)
    (states / ".done").write_text("x")
    assert thin.thin_vod(frames, states, dry=True) == {"game_00": (100, 12)}
    assert len(list(frames.rglob("*.jpg"))) == 100
    thin.thin_vod(frames, states)
    left = list(frames.rglob("*.jpg"))
    assert len(left) == 12
    thin.thin_vod(frames, states)                                          # again: nothing more goes
    assert list(frames.rglob("*.jpg")) == left


def test_nothing_goes_before_the_games_are_read_and_cleaned(tmp_path):
    frames, states = _vod(tmp_path)
    with pytest.raises(thin.NotFinished):                                   # no .done
        thin.thin_vod(frames, states)
    (states / ".done").write_text("x")
    (states / "game_00.clean.jsonl").unlink()
    with pytest.raises(thin.NotFinished):                                   # a game without cleaned states
        thin.thin_vod(frames, states)
    (states / "game_00.excluded.json").write_text("{}")                     # left out on purpose (another game mode)
    thin.thin_vod(frames, states)
    assert not list(frames.rglob("*.jpg"))


def test_a_game_missing_rows_keeps_its_frames(tmp_path):
    """Reading stopped halfway: the frames it never read are all that's left of them."""
    frames, states = _vod(tmp_path)
    (states / ".done").write_text("x")
    lines = (states / "game_00.jsonl").read_text().splitlines(True)
    (states / "game_00.jsonl").write_text("".join(lines[:60]))
    with pytest.raises(thin.NotFinished):
        thin.thin_vod(frames, states)
    assert len(list(frames.rglob("*.jpg"))) == 100


def test_a_trait_nobody_can_read_yet_keeps_a_frame():
    """No template for it: a row of the panel stays unread all round. Two rows hidden for a moment are no reason."""
    clean = [{"frame": float(f)} for f in range(400)]
    raw = [{"frame": float(f), "stage": 4.0, "round_num": float(f // 100), "units_raw": [{"at": "h30", "p": .5}] * 9 if f < 100 else [],
            "traits_raw": {"traits": {}, "more": 0, "unread": int(f // 100 == 2 or f in (310, 311))}} for f in range(400)]
    hard = thin.choose(clean, raw, n_random=0, n_hard=2)["hard"]
    assert len(hard) == 2 and sum(200 <= f < 300 for f in hard) == 1


def test_an_augment_without_a_name_keeps_a_frame():
    clean = [{"frame": float(f), "home_board": f != 399, "augments": ["Flexible"] + ([None] if f >= 300 else [])} for f in range(400)]
    raw = [{"frame": float(f), "augments": ["aug"] * (1 + (f >= 300 and f % 2 == 0))} for f in range(400)]
    hard = thin.choose(clean, raw, n_random=0)["hard"]
    assert len(hard) == 1 and hard[0] >= 300 and hard[0] % 2 == 0
