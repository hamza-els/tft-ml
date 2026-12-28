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


def _clip(path, seconds=3):
    """A small H.264 video whose brightness rises by the frame, with pictures no other picture needs (B-frames)."""
    subprocess.run([se.imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"color=black:s=1920x1080:r=60:d={seconds},format=yuv420p,geq=lum='16+N':cb=128:cr=128",
                    "-c:v", "libx264", "-preset", "ultrafast", "-bf", "3", "-g", "60", str(path)], check=True)
    return str(path)


def test_only_the_pictures_other_pictures_need_are_decoded(tmp_path):
    cmd = se._ffmpeg_cmd("v.mp4", 10.0, 5.0)
    assert cmd[cmd.index("-skip_frame") + 1] == "noref"
    assert cmd.index("-skip_frame") < cmd.index("-i")            # a decoder option: before the input


def test_no_frame_is_missing_and_each_is_from_its_own_moment(tmp_path):
    got = [(n, int(f[540, 960, 0])) for n, f in se._ffmpeg_frames(_clip(tmp_path / "v.mp4"), 0.5, 2.5)]
    assert [n for n, _ in got] == [2 + k / 2 for k in range(8)]
    for k, (_, grey) in enumerate(got):
        assert abs(grey * 219 / 255 - (37 + 15 * k)) <= 4        # ffmpeg takes a frame time's last picture, 1/8 s on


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


def test_a_games_bench_fit_gets_the_games_name_too(tmp_path):
    for kind in (".jsonl", ".bench.json"):
        (tmp_path / f"s00_run_01{kind}").write_text(kind)
    (tmp_path / "s00_run_00.bench.json").write_text("of a stretch that was no game")
    se._name_reading(tmp_path, "s00_run_01", "game_00")
    se._drop_unnamed(tmp_path)
    assert {p.name: p.read_text() for p in tmp_path.iterdir()} == {"game_00.jsonl": ".jsonl", "game_00.bench.json": ".bench.json"}


@pytest.mark.parametrize("running, ram, commit, may", [
    (0, 0.5, 0.4, True),           # one always reads, or the pass would never end
    (2, 4.0, 3.6, False),          # 2026-12-26 02:38: the third reader left 0.4 GB of commit free
    (2, 4.0, 5.1, True),
    (2, 2.0, 9.0, False),          # RAM short
    (1, 4.0, None, True),          # commit unknown
])
def test_another_reader_starts_only_with_room_for_it(running, ram, commit, may):
    assert se.room_for_reader(running, ram, commit) is may


@pytest.mark.parametrize("commit, most", [(20.0, 3), (4.0, 1)])
def test_every_game_is_read_with_as_many_readers_as_fit(tmp_path, monkeypatch, commit, most):
    """The loop around decoding and reading, with threads for its processes and stand-ins for both jobs."""
    import queue
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    lock, now, seen = threading.Lock(), [0], []

    def decode(video, a, b, out, tag, done):
        runs = []
        for k in range(3):
            folder = Path(out) / f"{tag}_run_{k:02d}"
            folder.mkdir()
            start = int(a) + 10_000 * k
            runs.append({"start": start, "end": start + 5_000, "lo": 0, "hi": 1, "folder": str(folder), "kept": 1, "board_kept": 0})
            done.put(str(folder))
        return runs

    def read(folder, states):
        with lock:
            now[0] += 1
            seen.append(now[0])
        time.sleep(1.5)
        with lock:
            now[0] -= 1
        (Path(states) / f"{Path(folder).name}.jsonl").write_text("{}")
        return {"states_s": 1, "overlay_s": 1, "units_s": 1, "overlay": {}}
    monkeypatch.setattr(se, "ProcessPoolExecutor", lambda max_workers, initializer, initargs=(): ThreadPoolExecutor(max_workers))
    monkeypatch.setattr(se.multiprocessing, "Manager", lambda: SimpleNamespace(Queue=queue.Queue, shutdown=lambda: None))
    monkeypatch.setattr(se, "probe", lambda video, workers: ([], 100.0))
    monkeypatch.setattr(se, "decode_ranges", lambda samples, duration: [(0, 40_000), (40_000, 80_000)])
    monkeypatch.setattr(se, "stream_range", decode)
    monkeypatch.setattr(se, "read_run", read)
    monkeypatch.setattr(se, "card_decodes", lambda video: False)
    monkeypatch.setattr(se, "free_memory", lambda: (10.0, commit))
    got = se.stream_extract("v.mp4", str(tmp_path / "f"), log=lambda *_: None, states_dir=str(tmp_path / "s"), read_jobs=3)
    assert got["read"] and len(got["games"]) == 6
    assert sorted(p.name for p in (tmp_path / "s").glob("game_??.jsonl")) == [f"game_{i:02d}.jsonl" for i in range(6)]
    assert max(seen) == most


# ── decoding on the graphics card ───────────────────────────────────────────

def test_the_card_hands_its_pictures_over_in_the_processors_format():
    """Straight from nv12 to bgr24 every picture differs from the processor's; by way of yuv420p none does."""
    cmd = se._ffmpeg_cmd("v.mp4", 10.0, 5.0, card=True)
    assert cmd[cmd.index("-hwaccel") + 1] == "cuda" and cmd.index("-hwaccel") < cmd.index("-i")
    assert cmd[cmd.index("-vf") + 1] == "fps=4.0,hwdownload,format=nv12,format=yuv420p"
    assert cmd[cmd.index("-skip_frame") + 1] == "noref"
    assert "-hwaccel" not in se._ffmpeg_cmd("v.mp4", 10.0, 5.0)


def test_where_the_card_stops_the_processor_goes_on(tmp_path, monkeypatch):
    video = _clip(tmp_path / "v.mp4")
    whole = [(n, int(f[540, 960, 0])) for n, f in se._ffmpeg_frames(video, 0.5, 2.5)]
    plain = se._ffmpeg_cmd

    def broken(v, start, seconds, card=False):          # a card that gives up after 3 pictures
        cmd = plain(v, start, seconds)
        return cmd[:-1] + ["-frames:v", "3", cmd[-1]] if card else cmd

    monkeypatch.setattr(se, "_ffmpeg_cmd", broken)
    assert [(n, int(f[540, 960, 0])) for n, f in se._ffmpeg_frames(video, 0.5, 2.5, card=True)] == whole


def test_a_worker_decodes_where_it_was_told_to(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(se, "_decoded", lambda v, a, b, card: asked.append(card) or iter(()))
    monkeypatch.setattr(se, "_CARD", False)
    before = se.cv2.getNumThreads()
    try:
        for card in (True, False):
            asked.clear()
            se._start_decoder(card)
            list(se._ffmpeg_frames("v.mp4", 0.0, 1.0))
            assert asked[0] is card
    finally:
        se.cv2.setNumThreads(before)


def test_a_run_told_to_leave_the_card_alone_does_not_decode_on_it(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert not se.card_decodes("v.mp4")
