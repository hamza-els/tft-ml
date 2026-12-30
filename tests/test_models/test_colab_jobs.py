"""The job list for Colab: what is finished is not done again, and a save cut off while writing is passed over."""

import json

import torch

from colab.run_jobs import main, missing, newest_save

JOBS = {"train": [{"size": "256x8", "epochs": 20, "seed": 0}, {"size": "128x4", "epochs": 20}],
        "score": {"deeper": ["256x8", "a.pt"], "smaller": ["128x4", "b.pt"]}}


def test_everything_is_missing_at_first(tmp_path):
    assert missing(JOBS, tmp_path) == (JOBS["train"], JOBS["score"])


def test_finished_ones_are_left_out(tmp_path):
    (tmp_path / "play_v4_copy_256x8e20_0.pt").touch()
    (tmp_path / "copy4_test.jsonl").write_text(json.dumps({"name": "smaller", "weights": "b.pt"}) + "\n")
    assert missing(JOBS, tmp_path) == ([JOBS["train"][1]], {"deeper": ["256x8", "a.pt"]})


def test_the_same_name_with_other_weights_is_scored(tmp_path):
    (tmp_path / "copy4_test.jsonl").write_text(json.dumps({"name": "smaller", "weights": "old.pt"}) + "\n")
    assert "smaller" in missing(JOBS, tmp_path)[1]


def test_the_newest_readable_save_counts(tmp_path):
    assert newest_save(tmp_path, "x") is None
    torch.save({"epoch": 6}, tmp_path / "x.save0")
    (tmp_path / "x.save1").write_bytes(b"cut off")
    assert newest_save(tmp_path, "x") == tmp_path / "x.save0"
    torch.save({"epoch": 7}, tmp_path / "x.save1")
    assert newest_save(tmp_path, "x") == tmp_path / "x.save1"


def test_a_list_without_scorings_ends_quietly(tmp_path, capsys):
    (tmp_path / "jobs.json").write_text('{"train": []}')
    (tmp_path / "results").mkdir()
    main(tmp_path, tmp_path / "results")
    assert "Error" not in capsys.readouterr().out
