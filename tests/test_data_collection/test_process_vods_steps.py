"""Which step scripts process_vods.py runs for a VOD."""
import pytest

from scripts import process_vods


@pytest.fixture(autouse=True)
def copied(monkeypatch, tmp_path):
    """No test copies the whole repo."""
    monkeypatch.setattr(process_vods.local_copy, "refresh", lambda: tmp_path / "copy")


def _names(**opts):
    return [name for name, _ in process_vods.steps_after("VOD", opts.pop("read", False), dict(process_vods.OPTS, **opts))]


def test_the_item_step_runs_only_to_collect_new_pictures():
    # the states step names the item column with the same templates (1,600 of 1,600 frames the same, 2026-12-24)
    assert "item icons" not in _names()
    assert "item icons" in _names(harvest_items=True)


def test_games_read_while_streaming_are_not_read_again():
    left = _names(read=True)
    assert not {"read states", "augment overlay", "read units"} & set(left)
    assert left[:2] == ["clean states", "encode dataset"]
    assert {"read states", "augment overlay", "read units"} <= set(_names())


def test_the_next_video_downloads_while_this_one_is_read(monkeypatch, tmp_path):
    did = []
    monkeypatch.setattr(process_vods, "FRAMES", tmp_path / "frames")
    monkeypatch.setattr(process_vods, "STATES", tmp_path / "states")

    def run(step, args, root=None):
        did.append((step, "--download-only" in args))
        if step == "split + dedup + read":
            (tmp_path / "frames" / "one" / "game_00").mkdir(parents=True)
            (tmp_path / "states" / "one").mkdir(parents=True)
        return True
    monkeypatch.setattr(process_vods, "run", run)
    monkeypatch.setattr(process_vods, "start_prefetch", lambda url: did.append(("next", url)))
    assert process_vods.process("https://x/watch?v=one", "https://x/watch?v=two")
    assert did[:3] == [("download", True), ("next", "https://x/watch?v=two"), ("split + dedup + read", False)]


def test_a_failed_download_goes_no_further(monkeypatch, tmp_path):
    did = []
    monkeypatch.setattr(process_vods, "FRAMES", tmp_path / "frames")
    monkeypatch.setattr(process_vods, "STATES", tmp_path / "states")
    monkeypatch.setattr(process_vods, "run", lambda step, args, root=None: did.append(step) and False)
    monkeypatch.setattr(process_vods, "_log_tail", lambda: "")
    monkeypatch.setattr(process_vods, "start_prefetch", lambda url: did.append("next"))
    assert process_vods.process("https://x/watch?v=one", "https://x/watch?v=two") is False
    assert did == ["download"]


def _finished(monkeypatch, tmp_path, thin):
    did = []
    monkeypatch.setattr(process_vods, "FRAMES", tmp_path / "frames")
    monkeypatch.setattr(process_vods, "STATES", tmp_path / "states")
    monkeypatch.setitem(process_vods.OPTS, "thin", thin)

    def run(step, args, root=None):
        did.append((step, (tmp_path / "states" / "one" / ".done").exists()))
        (tmp_path / "frames" / "one" / "game_00").mkdir(parents=True, exist_ok=True)
        (tmp_path / "states" / "one").mkdir(parents=True, exist_ok=True)
        return True
    monkeypatch.setattr(process_vods, "run", run)
    monkeypatch.setattr(process_vods, "start_prefetch", lambda url: None)
    assert process_vods.process("https://x/watch?v=one")
    return did


def test_frames_go_last_once_everything_is_saved(monkeypatch, tmp_path):
    did = _finished(monkeypatch, tmp_path, thin=True)
    assert did[-1] == ("thin frames", True) and did[-2][0] == "upload states"
    assert "unit crops" not in [s for s, _ in did]                          # the frames kept show the unsure units


def test_frames_stay_without_the_option(monkeypatch, tmp_path):
    assert "thin frames" not in [s for s, _ in _finished(monkeypatch, tmp_path, thin=False)]


def test_only_the_reading_step_runs_from_the_local_copy(monkeypatch, tmp_path):
    """The other steps write into the repo (labels, templates): in the copy that would be lost."""
    roots = {}
    monkeypatch.setattr(process_vods, "FRAMES", tmp_path / "frames")
    monkeypatch.setattr(process_vods, "STATES", tmp_path / "states")

    def run(step, args, root=None):
        roots[step] = root
        (tmp_path / "frames" / "one" / "game_00").mkdir(parents=True, exist_ok=True)
        (tmp_path / "states" / "one").mkdir(parents=True, exist_ok=True)
        return True
    monkeypatch.setattr(process_vods, "run", run)
    assert process_vods.process("https://x/watch?v=one")
    assert {step for step, root in roots.items() if root == tmp_path / "copy"} == {"split + dedup + read"}
    assert len(roots) > 4
