"""
Decoding, looking ahead and writing in threads (src/data_collection/stream_extract.py), and the region difference.

Usage:
    python -m pytest tests/test_data_collection/test_stream_frames.py -v
"""

import subprocess
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pytest

from src.data_collection import stream_extract as se
from src.data_collection.frame_dedup import _region_diff

SIZE = se.W * se.H * 3


def test_region_diff_is_the_mean_absolute_difference_exactly():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 256, (2, 60, 90, 3), dtype=np.uint8)
    for region in ((0, 0, 90, 60), (7, 3, 41, 29), (80, 50, 30, 30)):
        x, y, w, h = region
        plain = float(np.mean(np.abs(a[y:y + h, x:x + w].astype(float) - b[y:y + h, x:x + w].astype(float))))
        assert _region_diff(a, b, region) == plain


def test_ahead_keeps_the_order_and_what_was_seen():
    got = list(se._ahead(((n, n * 10) for n in range(40)), lambda f: f + 1))
    assert got == [(n, n * 10, n * 10 + 1) for n in range(40)]


def test_ahead_passes_errors_on():
    def frames():
        yield 0, 0
        raise OSError("ffmpeg")
    with pytest.raises(OSError):
        list(se._ahead(frames(), lambda f: f))
    with pytest.raises(ZeroDivisionError):
        list(se._ahead(((n, n) for n in range(5)), lambda f: 1 // (f - 3)))


def test_ahead_ends_its_thread_when_the_caller_stops_early():
    closed = []

    def frames():
        try:
            for n in range(1000):
                yield n, n
        finally:
            closed.append(True)
    ahead = se._ahead(frames(), lambda f: f)
    next(ahead)
    ahead.close()
    assert closed == [True]


def test_every_frame_is_written_once_finished(tmp_path):
    writer = se._Writer()
    for k in range(20):
        writer.write(tmp_path / f"{k}.jpg", np.full((40, 40, 3), k, np.uint8))
    writer.finish()
    assert len(list(tmp_path.iterdir())) == 20
    writer.pool.shutdown()


class _Ffmpeg:
    """Stands in for ffmpeg: `frames` whole frames, then the end, with an exit code."""
    calls: list = []

    def __init__(self, cmd, **_):
        import io
        gpu = "-hwaccel" in cmd
        start = float(cmd[cmd.index("-ss") + 1])
        type(self).calls.append((gpu, start))
        first = round(start * se.EXTRACT_FPS)
        n = 2 if gpu else 5 - first
        self.stdout = io.BytesIO(b"".join(bytes([first + k]) * SIZE for k in range(n)))
        self.returncode = None
        self._code = 1 if gpu else 0

    def wait(self):
        self.returncode = self._code


def test_the_cpu_goes_on_where_the_graphics_card_stops(monkeypatch):
    _Ffmpeg.calls = []
    monkeypatch.setattr(se.imageio_ffmpeg, "get_ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(se.subprocess, "Popen", _Ffmpeg)
    got = [(n, int(f[0, 0, 0])) for n, f in se._ffmpeg_frames("v.mp4", 0.0, 1.25, gpu=True)]
    assert got == [(1, 0), (1.5, 1), (2, 2), (2.5, 3), (3, 4)]
    assert _Ffmpeg.calls == [(True, 0.0), (False, 0.5)]


@pytest.mark.parametrize("cpu, gpu, code, trusted", [(b"abc", b"abc", 0, True), (b"abc", b"abd", 0, False),
                                                    (b"abc", b"", 1, False), (b"", b"", 0, False)])
def test_the_graphics_card_is_used_only_for_the_same_pixels(monkeypatch, cpu, gpu, code, trusted):
    def run(cmd, **_):
        on_gpu = "-hwaccel" in cmd
        return subprocess.CompletedProcess(cmd, code if on_gpu else 0, stdout=gpu if on_gpu else cpu)
    monkeypatch.setattr(se.imageio_ffmpeg, "get_ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(se.subprocess, "run", run)
    assert se.gpu_decodes("v.mp4", 0.0) is trusted
