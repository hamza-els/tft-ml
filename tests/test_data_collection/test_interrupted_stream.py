"""A streaming pass that was stopped leaves frames under working names (s00_run_00): they are not a finished extraction (2026-12-28, v2961688740)."""
from scripts.run_pipeline import STEPS_FILE, clear_stopped_stream, extracted_untracked


def frames(folder, *runs):
    for run in runs:
        (folder / run).mkdir(parents=True)
        (folder / run / "frame_000001.jpg").write_bytes(b"x")
    return folder


def test_frames_of_a_stopped_stream_do_not_count_as_extracted(tmp_path):
    assert not extracted_untracked(frames(tmp_path, "s00_run_00", "s01_run_00"))


def test_frames_from_before_step_tracking_still_count(tmp_path):
    assert extracted_untracked(frames(tmp_path, "game_00", "lobby"))


def test_a_folder_with_a_step_record_is_judged_by_it(tmp_path):
    frames(tmp_path, "game_00")
    (tmp_path / STEPS_FILE).write_text("")
    assert not extracted_untracked(tmp_path)


def test_no_folder_is_not_extracted(tmp_path):
    assert not extracted_untracked(tmp_path / "none")


def test_only_the_stopped_runs_are_cleared(tmp_path):
    frames(tmp_path, "s00_run_00", "s01_run_02", "game_00")
    assert clear_stopped_stream(tmp_path) == 2
    assert [p.name for p in tmp_path.iterdir()] == ["game_00"]
    assert clear_stopped_stream(tmp_path / "none") == 0
