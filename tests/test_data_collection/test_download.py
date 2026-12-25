"""
VOD download command (scripts/run_pipeline.download): video only, no audio
merge (2026-11-24). Nothing is downloaded: subprocess.run is replaced.

Usage:
    python -m pytest tests/test_data_collection/test_download.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest

import scripts.download_vods as download_vods
import scripts.run_pipeline as rp


class _Run:
    """Stands in for subprocess.run: records the command, 'downloads' by writing the output file."""
    def __init__(self, returncode=0):
        self.cmds, self.returncode = [], returncode

    def __call__(self, cmd, *a, **k):
        self.cmds.append(cmd)
        if self.returncode == 0:
            out = Path(cmd[cmd.index("--output") + 1].replace("%(id)s", "abc123XYZ_-"))
            out.write_bytes(b"video")
        return type("Done", (), {"returncode": self.returncode})()


def _format(cmd):
    return cmd[cmd.index("--format") + 1]


@pytest.mark.parametrize("fmt", [rp.FORMAT, download_vods.FORMAT])
def test_format_is_video_only(fmt):
    # every alternative of the selector: no audio stream, so no merge
    assert "audio" not in fmt
    for alt in fmt.split("/"):
        assert "+" not in alt
        assert "height<=1080" in alt
    assert fmt.split("/")[0].startswith("bestvideo") and "vcodec^=avc" in fmt.split("/")[0]


def test_download_asks_for_video_only(tmp_path, monkeypatch):
    run = _Run()
    monkeypatch.setattr(rp.subprocess, "run", run)
    out = rp.download("https://www.youtube.com/watch?v=abc123XYZ_-", tmp_path, "ffmpeg", 4)
    assert out == tmp_path / "abc123XYZ_-.mp4" and out.exists()
    (cmd,) = run.cmds
    assert _format(cmd) == rp.FORMAT
    assert cmd[cmd.index("--js-runtimes") + 1] == "node"


def test_existing_file_is_not_downloaded_again(tmp_path, monkeypatch):
    (tmp_path / "abc123XYZ_-.mp4").write_bytes(b"video")
    run = _Run()
    monkeypatch.setattr(rp.subprocess, "run", run)
    assert rp.download("https://youtu.be/abc123XYZ_-", tmp_path, "ffmpeg", 4) == tmp_path / "abc123XYZ_-.mp4"
    assert run.cmds == []


def test_failed_download_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(rp.subprocess, "run", _Run(returncode=1))
    assert rp.download("https://www.youtube.com/watch?v=abc123XYZ_-", tmp_path, "ffmpeg", 4) is None


# ── Twitch (2026-12-25) ─────────────────────────────────────────────────────

TWITCH = "https://www.twitch.tv/videos/2967263197"


@pytest.mark.parametrize("url, name", [
    (TWITCH, "v2967263197"), (TWITCH + "?filter=archives", "v2967263197"),
    ("https://www.youtube.com/watch?v=abc123XYZ_-", "abc123XYZ_-"), ("https://www.youtube.com/watch?v=abc123XYZ_-&t=5s", "abc123XYZ_-"),
    ("https://youtu.be/abc123XYZ_-", "abc123XYZ_-")])
def test_a_video_has_one_name(url, name):
    from src.utils.videos import video_id
    assert video_id(url) == name


class _TwitchRun(_Run):
    def __init__(self, seconds):
        super().__init__()
        self.seconds = seconds

    def __call__(self, cmd, *a, **k):
        self.cmds.append(cmd)
        Path(cmd[cmd.index("--output") + 1]).write_bytes(b"video")
        Path(cmd[cmd.index("--print-to-file") + 2]).write_text(f"{self.seconds}\n")
        return type("Done", (), {"returncode": 0})()


def test_twitch_is_written_straight_to_one_file(tmp_path, monkeypatch):
    """ffmpeg joins the pieces while they come in; yt-dlp's own way joins them after, with two copies on disk."""
    run = _TwitchRun(3600)
    monkeypatch.setattr(rp.subprocess, "run", run)
    monkeypatch.setattr(rp, "video_seconds", lambda path: 3598.0)
    assert rp.download(TWITCH, tmp_path, "ffmpeg", 4) == tmp_path / "v2967263197.mp4"
    assert run.cmds[0][run.cmds[0].index("--downloader") + 1] == "ffmpeg"
    assert [p.name for p in tmp_path.iterdir()] == ["v2967263197.mp4"]


def test_a_download_cut_short_is_no_download(tmp_path, monkeypatch):
    run = _TwitchRun(3600)
    monkeypatch.setattr(rp.subprocess, "run", run)
    monkeypatch.setattr(rp, "video_seconds", lambda path: 3000.0)
    assert rp.download(TWITCH, tmp_path, "ffmpeg", 4) is None
    assert not (tmp_path / "v2967263197.mp4").exists()                     # or the next run would take it for whole
