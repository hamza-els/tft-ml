"""The job list for Colab: what is finished is not done again, and a save cut off while writing is passed over."""

import json

import numpy as np
import torch

from colab.run_jobs import chunks, found_first, games_for, judges_missing, main, missing, newest_save, open_chunks, part_of, run_name, space_name, weights_name

JOBS = {"train": [{"size": "256x8", "epochs": 20, "seed": 0}, {"size": "128x4", "epochs": 20}],
        "score": {"deeper": ["256x8", "a.pt"], "smaller": ["128x4", "b.pt"]}}


def test_everything_is_missing_at_first(tmp_path):
    assert missing(JOBS, tmp_path) == (JOBS["train"], JOBS["score"], [])


def test_finished_ones_are_left_out(tmp_path):
    (tmp_path / "play_v4_copy_256x8e20_0.pt").touch()
    (tmp_path / "copy4_test.jsonl").write_text(json.dumps({"name": "smaller", "weights": "b.pt"}) + "\n")
    assert missing(JOBS, tmp_path) == ([JOBS["train"][1]], {"deeper": ["256x8", "a.pt"]}, [])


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


def test_a_board_space_is_trained_once(tmp_path):
    jobs = {"space": [{"seed": 0}, {"seed": 1}]}
    assert missing(jobs, tmp_path) == ([], {}, jobs["space"])
    (tmp_path / "space_v4_0.pt").touch()
    assert missing(jobs, tmp_path) == ([], {}, [{"seed": 1}])


def test_embeddings_with_other_lessons_have_their_own_files(tmp_path):
    jobs = {"space": [{"seed": 0}, {"name": "rebuild"}, {"name": "graded", "graded": True, "seed": 2}]}
    assert [space_name(j) for j in jobs["space"]] == ["space_v4_0", "space_v4_rebuild_0", "space_v4_graded_2"]
    (tmp_path / "space_v4_rebuild_0.pt").touch()
    assert missing(jobs, tmp_path)[2] == [jobs["space"][0], jobs["space"][2]]


# two games of three rounds each; the vector says which game and, a little, which round
AT = [("a", 10), ("a", 11), ("a", 20), ("b", 10), ("b", 11), ("b", 20)]


def _distance(value):
    return lambda i, others: np.array([abs(value[i] - value[j]) for j in others])


def test_a_measure_that_knows_the_game_finds_the_neighbour():
    assert found_first(_distance([0, .1, .2, 5, 5.1, 5.2]), AT, range(6)) == 1.0


def test_a_measure_that_only_knows_the_round_does_not():
    assert found_first(_distance([10, 11, 20, 10, 11, 20]), AT, range(6)) == 0.0


def test_other_rounds_of_the_same_game_are_no_wrong_answers():
    # for the first round of a its own far round is the nearest of all: left out, so the neighbour counts
    assert found_first(_distance([0, .5, .1, 5, 5.1, 9]), AT, [0]) == 1.0


def test_only_boards_from_the_same_time_can_be_asked_for():
    # a wrong board from ten rounds later is nearer than the neighbour, but doesn't take part
    value = [0, .5, 0, 5, 5.1, .1]
    assert found_first(_distance(value), AT, [0]) == 0.0
    assert found_first(_distance(value), AT, [0], within=2) == 1.0


def test_a_judge_is_trained_once_and_its_ends_are_made_first(tmp_path):
    jobs = {"ends": {"val": {"plays": 32}}, "judge": [{"kind": "cross"}, {"kind": "end", "seed": 1}]}
    assert judges_missing(jobs, tmp_path) == jobs["judge"]
    (tmp_path / "judge_v4_cross_0.pt").touch()
    assert judges_missing(jobs, tmp_path) == [jobs["judge"][1]]


def test_chunks_are_shared_out_and_finished_ones_left_out(tmp_path):
    files = chunks(tmp_path, "train", 12, 250)
    assert [(a, b) for _, a, b in files] == [(0, 100), (100, 200), (200, 250)]
    files[1][0].parent.mkdir()
    files[1][0].touch()
    assert [a for _, a, _ in open_chunks(files, 0, 2)] == [0, 200] and open_chunks(files, 1, 2) == []


def test_part_of_the_games_is_whole_games_and_the_smaller_part_lies_in_the_larger():
    data = [{"game": f"g{i % 20}", "n": i} for i in range(100)]
    quarter, half = part_of(data, 0.25), part_of(data, 0.5)
    assert (len({d["game"] for d in quarter}), len({d["game"] for d in half})) == (5, 10)
    assert len(quarter) == 25 and {d["n"] for d in quarter} < {d["n"] for d in half}
    assert part_of(data, 1) == data


def test_a_copying_model_of_half_the_games_has_its_own_files(tmp_path):
    full, half = {"size": "256x4", "epochs": 20}, {"size": "256x4", "epochs": 20, "name": "half", "share": 0.5}
    assert run_name(full) == "256x4e20_0" and run_name(half) == "256x4e20_half_0"
    (tmp_path / weights_name(full)).touch()
    assert missing({"train": [full, half]}, tmp_path)[0] == [half]


def test_a_copying_model_learns_from_its_share_of_the_games():
    names = [f"g{i}" for i in range(20)]
    half = games_for({"share": 0.5}, names)
    assert len(half) == 10 and set(half) < set(names)
    assert games_for({}, names) == names
