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


def _hud(shop=True):
    from types import SimpleNamespace
    return SimpleNamespace(shop_visible=shop, bottom_dx=0, stage_visible=True)


def test_the_board_looked_at_ahead_decides_like_the_board_looked_at_then(monkeypatch, tmp_path):
    boards = {k: tuple(i < k for i in range(28)) for k in range(4)}
    monkeypatch.setattr(se, "_has_changed", lambda *a: False)
    looked = []
    monkeypatch.setattr(se, "board_signature", lambda f: looked.append(1) or boards[int(f[0, 0, 0])])
    monkeypatch.setattr(se.choice, "titles", lambda f: None)
    monkeypatch.setattr(se.item_offers, "shown", lambda f: False)
    seen = [(0, True), (0, True), (1, True), (1, False), (2, True), (2, True), (3, True)]        # units on the board, planning?
    kept = []
    for ahead in (False, True):
        run = se._Run(folder=tmp_path, start=1, lo=1)
        kept.append([run.dedup_keep(np.full((4, 4, 3), k, np.uint8), n, _hud(), planning,
                                    *([boards[k] if planning else None] if ahead else []))
                     for n, (k, planning) in enumerate(seen, 1)])
    assert kept[0] == kept[1] == [True, False, True, False, True, False, True]
    assert len(looked) == sum(p for _, p in seen)             # not again when it was given


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """100 s of video whose brightness tells the second, a key picture every 5 s."""
    out = tmp_path_factory.mktemp("v") / "v.mp4"
    subprocess.run([se.imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i",
                    f"color=black:s={se.W}x{se.H}:r=10:d=100,geq=lum='16+2*floor(T)':cb=128:cr=128:enable=1", "-frames:v", "1000",
                    "-preset", "ultrafast", "-g", "50", "-keyint_min", "50", "-sc_threshold", "0", "-pix_fmt", "yuv420p", str(out)],
                   check=True)
    return str(out)


def _second(frame):
    return float(frame[..., 1].mean()) / 255 * 219 / 2        # brightness -> the second it was shown at


def test_key_pictures_are_the_last_ones_before_each_time(video):
    times = [0.0, 20.0, 40.0, 60.0, 80.0]
    got = list(se._key_frames(video, times))
    assert [t for t, _ in got] == times
    for t, frame in got:
        assert t - 5.6 <= _second(frame) <= t + 0.6
    assert [t for t, _ in se._key_frames(video, [40.0, 60.0])] == [40.0, 60.0]                # a later piece of the video


def test_probe_uses_the_plain_way_when_key_pictures_are_too_far_apart(video, monkeypatch):
    monkeypatch.setattr(se, "KEY_GAP_SEC", 3.0)
    with pytest.raises(se.NoKeyFrames):
        list(se._key_frames(video, [0.0, 20.0, 40.0]))
    samples, duration = se.probe(video, workers=1)
    assert [s.frame_number for s in samples] == [1, 41, 81, 121, 161] and duration == pytest.approx(100, abs=0.5)


def test_a_frame_is_put_together_from_the_pipes_pieces():
    import io

    class Pieces(io.RawIOBase):
        """A pipe that hands out at most 7 bytes at a time."""
        def __init__(self, data):
            self.data = data

        def readinto(self, into):
            n = min(7, len(into), len(self.data))
            into[:n], self.data = self.data[:n], self.data[n:]
            return n
    data = bytes(range(200)) * 3
    pipe = Pieces(data + b"left over")
    first, second = se._read_frame(pipe, (10, 20, 3)), se._read_frame(pipe, (10, 20, 3))
    assert first.shape == (10, 20, 3) and first.tobytes() == data
    assert second is None                                      # the video ended inside a frame


@pytest.mark.parametrize("ram, commit, jobs, readers", [
    (5.6, 29.0, 3, 2),          # this PC on 2026-12-24, VS Code and a browser open
    (12.0, 40.0, 3, 3),         # never more than asked for
    (5.6, 9.0, 3, 1),           # the page file is what runs out (2026-11-19, 2026-11-24)
    (1.0, 2.0, 3, 1),           # one always
    (7.5, None, 3, 3),
])
def test_readers_beside_the_decoders_fit_in_ram_and_in_the_page_file(ram, commit, jobs, readers):
    assert se.readers_that_fit(ram, commit, jobs) == readers
