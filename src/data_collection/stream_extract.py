"""
Extract, split into games and dedup in one streaming pass, without writing
every frame to disk first.

The old first step (run_pipeline.py) wrote every 2-fps frame of the whole
stream as a JPEG (~43k files, ~22 GB for 6 h), read a fifth of them back to
find the games, moved the lobby out, then read every game frame back to drop
~3/4 of them as duplicates. Here:

  1. probe(): one frame every PROBE_SEC seconds, straight from the video
     (OpenCV seeking), to find roughly where games are. About 22% of stream
     time is outside games (9-42% per VOD, 2026-11-20); it is never decoded.
  2. Each stretch with a game (plus margins) is decoded by ffmpeg at EXTRACT_FPS (4 since 2026-12-23) and
     piped in as raw frames; stretches are done in parallel.
  3. As frames arrive, the old rules run on them unchanged:
       games: segment_games() logic over every 5th frame number (the same
              frames the old scan sampled): a run of stage-icon frames with no
              gap over 90 s, or a return to the stage-1 layout after 5 min of
              normal layout; it ends at its last gold-icon frame; padded one
              scan step each side, never past the midpoint to a neighbour;
              under 10 min dropped.
       dedup: frame_dedup's rules (HUD-aware, combat-aware, board-aware,
              keep-alive every 5 s), restarted at each game's first frame.
     Only kept frames are written, as JPEG, into <out>/game_XX/ with the same
     frame numbers as before (frame N is at (N-1)/2 s).

Differences from the old step, by design small: dedup compares the decoded
frames rather than JPEG re-reads (no compression noise), and a game's start
is found at the first stage-icon frame as it streams past (a 5-frame buffer
gives the old padding). Frames written after a game's end (it is only known
90 s later) are deleted when it closes.

With states_dir (part 2), each game is also read as soon as its last frame is
written, while other stretches are still decoding: states (OCR etc.), the
augment overlay and the units, by the same per-game functions the step
scripts use (extract_states.process_game, read_augment_overlay.read_game,
read_units.process_game), on the JPEGs just written, so the readings are
those of the step scripts and the models see the input they were trained on.
A reading worker holds ~1.5 GB of RAM and ~3 GB of commit (EasyOCR + classifiers), so
while decoding only as many run as fit (readers_while_decoding), read_jobs after. Checked 2026-11-22 on a 90-min clip of OGLPl4JkAmQ (scripts/test_stream_read.py):
kept frames, all 5,280 state rows and the overlay identical to the step scripts';
18.2 -> 16.6 min there (its long last game is read after decoding either way),
~25-45% estimated for a whole VOD (1 or 2 readers while decoding), unmeasured.
When every game was read, <states_dir>/.stream_read marks it; process_vods.py
then skips those three steps. The item step (harvest_item_icons.py) still runs
after: it grows the templates in game order across the whole VOD.
"""

import json
import logging
import multiprocessing
import os
import queue as queue_mod
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from src.utils.fast_cores import use_fast_cores
from src.data_collection.frame_dedup import CHANGE_THRESHOLD, COMBAT_REGIONS, _has_changed, board_signature
from src.data_collection.frame_game_splitter import HudSample, segment_games
from src.vision import choice, item_offers
from src.vision.arena import is_planning
from src.vision.hud import HudDetector
from src.utils.frames import frame_name

FPS = 2.0                    # frame numbers count half seconds, whatever the rate (src/utils/frames.py)
EXTRACT_FPS = 4.0            # frames taken a second (Hamza, 2026-12-23; 2 before): in-between ones are numbered x.5
W, H = 1920, 1080
PROBE_SEC = 20.0
STEP = 5                     # scan step in frame numbers: 2.5 s
MAX_GAP_SEC, MIN_GAME_SEC, RESTART_SEC = 90.0, 600.0, 300.0
KEEP_GAP_SEC = 5.0
JPEG_QUALITY = 88            # same size as the old extractor's ffmpeg -q:v 2 (~355 KB a frame; 95 was ~575)


def frame_no(t: float) -> int | float:
    """Number of the frame at t seconds (starts at 1), on the grid of the frames taken."""
    n = round(t * EXTRACT_FPS) * FPS / EXTRACT_FPS + 1
    return int(n) if n == int(n) else n


def frame_time(n: float) -> float:
    return (n - 1) / FPS


# ── 1. probing ──────────────────────────────────────────────────────────────

def _read_frame(pipe, shape: tuple[int, int, int] = (H, W, 3)) -> np.ndarray | None:
    """
    The next raw frame off ffmpeg's pipe (opened with bufsize=0), None at its end. Read straight into the
    frame: through Python's buffered reader the same bytes took as long as decoding them.
    """
    frame = np.empty(shape, np.uint8)
    into, n = memoryview(frame).cast("B"), 0
    while n < len(into):
        got = pipe.readinto(into[n:])
        if not got:
            return None
        n += got
    return frame


KEY_GAP_SEC = 8.0            # key pictures further apart than this (YouTube's: ~5 s) are no use for probing


class NoKeyFrames(Exception):
    """The video's key pictures can't stand in for frames at given times."""


def _key_frames(video: str, times: list[float]):
    """
    (time, frame) for evenly spaced times: the last key picture shown by then (up to KEY_GAP_SEC old). Key
    pictures are whole, so nothing else is read or decoded: 26 min of video in 2.4 s, where a seek per frame
    decodes on from the key picture before it (~0.8 s each). Raises NoKeyFrames, possibly only at the end.
    """
    step = times[1] - times[0]
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "info", "-nostats", "-discard", "nokey",
           "-skip_frame", "nokey", "-noaccurate_seek", "-ss", f"{times[0]:.3f}", "-i", video, "-map", "0:v:0",
           "-vf", f"showinfo=checksum=0,fps=1/{step:g}:round=up:start_time=0", "-frames:v", str(len(times)),
           "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    n = 0
    with tempfile.TemporaryFile() as told:                    # a pipe nobody reads would fill up and stop ffmpeg
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=told, bufsize=0)
        use_fast_cores(proc.pid)
        try:
            while n < len(times) and (frame := _read_frame(proc.stdout)) is not None:
                yield times[n], frame
                n += 1
        finally:
            proc.stdout.close()
            proc.wait()
        told.seek(0)
        shown = [float(x) for x in re.findall(rb"pts_time:\s*(-?[\d.]+)", told.read())]
    gap = max((b - a for a, b in zip(shown, shown[1:])), default=0.0)
    if n < len(times) - 1 or gap > KEY_GAP_SEC:               # the very last one can lie past the last picture
        raise NoKeyFrames(f"{n} of {len(times)} frames, key pictures up to {gap:.1f} s apart")


def _sample(detector: HudDetector, t: float, frame: np.ndarray) -> HudSample:
    hud = detector.detect(frame)
    return HudSample(frame_no(t), hud.stage_visible, hud.shop_visible, hud.stage_one_layout)


def _probe_times(video: str, times: list[float], keys: bool = True) -> list[HudSample]:
    """A HUD sample per time, off the key pictures where they will do (keys), else by seeking to each frame."""
    detector = HudDetector()
    if keys and len(times) > 1:
        try:
            return [_sample(detector, t, frame) for t, frame in _key_frames(video, times)]
        except (NoKeyFrames, OSError) as e:
            logging.warning("probing %s frame by frame: %s", video, e)
    cap = cv2.VideoCapture(video)
    samples = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok and frame is not None and frame.shape[:2] == (H, W):
            samples.append(_sample(detector, t, frame))
    cap.release()
    return samples


def probe(video: str, step_sec: float = PROBE_SEC, workers: int = 4) -> tuple[list[HudSample], float]:
    """
    HUD samples every step_sec seconds, and the video's length in seconds.

    Read off the video's key pictures (_key_frames): a sample can show up to ~5 s before its time, well inside
    decode_ranges' margins. Where that fails each frame is sought (~0.8 s a probe, ~200 s for 5.7 h in 4 processes).
    """
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    keys = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (W, H)
    cap.release()
    times, t = [], 0.0
    while t < duration:
        times.append(t)
        t += step_sec
    workers = max(1, min(workers, len(times) // 20 or 1))
    chunks = [times[i * len(times) // workers:(i + 1) * len(times) // workers] for i in range(workers)]
    if workers == 1:
        return _probe_times(video, times, keys), duration
    with ProcessPoolExecutor(max_workers=workers, initializer=use_fast_cores) as pool:
        parts = list(pool.map(_probe_times, [video] * workers, chunks, [keys] * workers))
    return [s for part in parts for s in part], duration


def decode_ranges(samples: list[HudSample], duration: float, step_sec: float = PROBE_SEC) -> list[tuple[float, float]]:
    """Stretches of video (start s, end s) that hold games, with margins, merged where they touch."""
    coarse = segment_games(samples, FPS, MAX_GAP_SEC, 0.0, RESTART_SEC)
    pad = 2 * step_sec + STEP / FPS
    out: list[list[float]] = []
    for start, end in coarse:
        lo = max(0.0, frame_time(start) - pad)
        hi = min(duration, frame_time(end) + pad + MAX_GAP_SEC)       # room to see the run close
        lo = round(lo * 2) / 2                                        # on whole frame numbers
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(a, b) for a, b in out]


# ── 2-3. one stretch: decode, find games, dedup, write kept frames ──────────

@dataclass
class _Run:
    """A game being read: the old segment_games run plus that folder's dedup state."""
    folder: Path
    start: int                      # first stage-icon sample
    lo: int                         # first frame in the game folder
    end: int | None = None          # last gold-icon sample so far
    last_stage: int = 0
    normal_since: int | None = None
    written: list[int] = field(default_factory=list)
    # dedup state (frame_dedup.deduplicate_frames)
    reference: np.ndarray | None = None
    ref_number: int = 0
    ref_bar: bool | None = None
    ref_board: tuple | None = None
    kept_board: int = 0
    ref_offer: list | None = None   # the names on the augment choice at the last kept frame showing one

    ref_items: bool = False         # whether an item choice was open on the last frame looked at

    def dedup_keep(self, frame: np.ndarray, number: int, hud, planning: bool | None = None,
                   board: tuple | None = None) -> bool:
        """Is this frame kept? planning, board: is_planning() and board_signature() of the frame, where looked at already."""
        bar, dx = hud.shop_visible, hud.bottom_dx
        if planning is None:                        # not looked at yet
            planning = is_planning(frame)
        if bar is False and self.ref_bar is False:
            regions = ["stage"]
        elif not planning:
            regions = COMBAT_REGIONS
        else:
            regions = None
        keep = (self.reference is None or bar != self.ref_bar
                or number - self.ref_number >= KEEP_GAP_SEC * FPS
                or _has_changed(frame, self.reference, CHANGE_THRESHOLD, regions, dx))
        board_now = None
        if planning and bar is not False:
            board_now = board or board_signature(frame)
            if self.ref_board is None:
                self.ref_board = board_now
            elif not keep and board_now != self.ref_board:
                keep = True
                self.kept_board += 1
        # an augment choice: every set of names offered keeps a frame (he may reroll or pick within a second or two;
        # until 2026-12-24 only the 5 s keep-alive caught them)
        offer = choice.titles(frame) if bar is False else None
        keep = keep or choice.changed(self.ref_offer, offer)
        items = bar is False and item_offers.shown(frame)       # an item choice that just opened (its cards don't change)
        keep, self.ref_items = keep or (items and not self.ref_items), items
        if keep:
            self.ref_offer = offer
            self.reference, self.ref_number, self.ref_bar = frame, number, bar
            self.ref_board = board_now if board_now is not None else (self.ref_board if planning else None)
        return keep


# Only the pictures other pictures are built from get decoded (about half of a stream's): twice as fast, and each
# frame is then from up to ~1/60 s before or after. 2026-12-24, 1,992 kept frames: read as well as with every picture
# (board = counter 552 of 645 against 548 of 643). The graphics card decodes to the
# same files, but the CPU does 31x real time and leaves the card to the unit reading.
_DECODE = ["-skip_frame", "noref"]
# The card's own decoder beside the processor's (2026-12-27): it takes a third of the processor time, and its pictures
# are byte for byte the same by way of yuv420p (400 of 400 at four places of v2951534354; from nv12 straight to bgr24
# none is). All stretches go to the card, so that the processor is left to the readers: with three of each, 40 s a mix,
# none / one / all three on the card saved 19 / 25 / 28x real time while 10 / 11 / 27 frames a second were read.
_ON_CARD = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-extra_hw_frames", "4"]
_CARD = False                # does this process decode on the card?


def _ffmpeg_cmd(video: str, start: float, seconds: float, card: bool = False) -> list[str]:
    return [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", *(_ON_CARD if card else []), *_DECODE,
            "-ss", f"{start:.3f}", "-i", video, "-t", f"{seconds:.3f}",
            "-vf", f"fps={EXTRACT_FPS}" + (",hwdownload,format=nv12,format=yuv420p" if card else ""),
            "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]


def card_decodes(video: str) -> bool:
    """Whether the graphics card can decode this video (never when the run was told to leave the card alone)."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
        return False
    cmd = _ffmpeg_cmd(video, 0.0, 1.0, card=True)
    try:
        done = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0 and len(done.stdout) >= W * H * 3


def _start_decoder(card: bool) -> None:
    """First thing in a decoding worker. card: decode on the graphics card."""
    global _CARD
    use_fast_cores()
    cv2.setNumThreads(1)                     # the workers side by side fill the processor; more threads only get in each other's way
    _CARD = card


def _start_reader() -> None:
    """First thing in a reading worker."""
    use_fast_cores()
    cv2.setNumThreads(1)                     # three readers: 25.8 -> 22.8 ms a frame (2026-12-27)


def _ffmpeg_frames(video: str, start: float, end: float, card: bool | None = None):
    """
    Raw BGR frames at EXTRACT_FPS from start to end seconds, with their frame numbers. card: decode on the graphics
    card (None: as this worker was told); should it stop early, the processor goes on from there.
    """
    card = _CARD if card is None else card
    n = 0
    for n, frame in enumerate(_decoded(video, start, end, card), 1):
        yield frame_no(start + (n - 1) / EXTRACT_FPS), frame
    if card and n < round((end - start) * EXTRACT_FPS) - 1:              # also at the video's end, where nothing follows
        for k, frame in enumerate(_decoded(video, start + n / EXTRACT_FPS, end, False), n):
            yield frame_no(start + k / EXTRACT_FPS), frame


def _decoded(video: str, start: float, end: float, card: bool):
    """The frames of one ffmpeg."""
    proc = subprocess.Popen(_ffmpeg_cmd(video, start, end - start, card), stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, bufsize=0)
    use_fast_cores(proc.pid)
    try:
        while (frame := _read_frame(proc.stdout)) is not None:
            yield frame
    finally:
        proc.stdout.close()
        proc.wait()


LOOKERS, AHEAD = 2, 6        # threads looking at frames ahead of the dedup, and frames waiting at most (6 MB each)


def _ahead(frames, look):
    """(number, frame, look(frame)) in order: decoding and looking go on while the caller works on earlier frames."""
    ready: queue_mod.Queue = queue_mod.Queue(maxsize=AHEAD)
    stop = threading.Event()

    def put(item) -> bool:
        while not stop.is_set():
            try:
                ready.put(item, timeout=0.5)
                return True
            except queue_mod.Full:
                continue
        return False

    def feed():
        try:
            for number, frame in frames:
                if not put((number, frame, pool.submit(look, frame))):
                    break
            put(None)
        except BaseException as e:      # noqa: BLE001 - raised again below, in the caller's thread
            put(e)
        finally:
            frames.close()

    with ThreadPoolExecutor(max_workers=LOOKERS) as pool:
        feeder = threading.Thread(target=feed, daemon=True)
        feeder.start()
        try:
            while (item := ready.get()) is not None:
                if isinstance(item, BaseException):
                    raise item
                yield item[0], item[1], item[2].result()
        finally:
            stop.set()
            feeder.join()


class _Writer:
    """Kept frames written as JPEG by a thread of its own (~10 ms each, outside Python's lock)."""
    WAITING = 8                         # frames in memory at most

    def __init__(self):
        self.pool, self.waiting = ThreadPoolExecutor(max_workers=1), deque()

    def write(self, path: Path, frame: np.ndarray) -> None:
        while len(self.waiting) >= self.WAITING:
            self.waiting.popleft().result()
        self.waiting.append(self.pool.submit(cv2.imwrite, str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]))

    def finish(self) -> None:
        """Every frame given so far is on disk."""
        while self.waiting:
            self.waiting.popleft().result()


def _is_game(start: int, end: int | None) -> bool:
    """The caller's rule for keeping a run as a game (a gold icon seen, at least MIN_GAME_SEC long)."""
    return end is not None and (end - start) / FPS >= MIN_GAME_SEC


def stream_range(video: str, start: float, end: float, out_dir: str, tag: str, done_queue=None) -> list[dict]:
    """
    Decode one stretch and leave its games' kept frames in out_dir/<tag>_run_NN/.
    Returns one dict per run (start, end, lo, hi, folder, kept, board-kept); the caller drops
    short games and numbers the folders. With done_queue, each run that will be kept as a game
    is put on it (its folder) the moment its last frame is written, so it can be read meanwhile.
    """
    out = Path(out_dir)
    detector, writer = HudDetector(), _Writer()
    runs: list[_Run] = []
    closed: list[_Run] = []
    current: _Run | None = None
    recent: deque = deque(maxlen=int(STEP * EXTRACT_FPS / FPS))   # (number, frame, hud, planning, board) of the last STEP, for the start padding

    def close(run: _Run, next_start: int | None):
        """End a run: trim frames past its end (+ padding, never past the midpoint to the next game)."""
        writer.finish()
        if run.end is None:
            hi = run.lo - 1                                       # no gold icon ever: nothing to keep
        else:
            hi = run.end + STEP
            if next_start is not None:
                hi = min(hi, (run.end + next_start) // 2)
        for n in [n for n in run.written if n > hi]:
            (run.folder / frame_name(n)).unlink(missing_ok=True)
        run.written = [n for n in run.written if n <= hi]
        run.hi = hi
        closed.append(run)
        if done_queue is not None and _is_game(run.start, run.end):
            done_queue.put(str(run.folder))

    def look(frame):
        hud, planning = detector.detect(frame), is_planning(frame)
        return hud, planning, board_signature(frame) if planning and hud.shop_visible is not False else None

    frames = _ffmpeg_frames(video, start, end)
    for number, frame, (hud, planning, board) in _ahead(frames, look):
        sampled = (number - 1) % STEP == 0
        if sampled and hud.stage_visible:
            gap = current is not None and number - current.last_stage > MAX_GAP_SEC * FPS
            restarted = (current is not None and hud.stage_one_layout and current.normal_since is not None
                         and number - current.normal_since > RESTART_SEC * FPS)
            if current is not None and (gap or restarted):
                prev_end = current.end
                close(current, number)
                current = None
                lo_floor = (prev_end + number) // 2 + 1 if prev_end is not None else None
            else:
                lo_floor = None
            if current is None:
                lo = number - STEP
                if lo_floor is not None:
                    lo = max(lo, lo_floor)
                folder = out / f"{tag}_run_{len(runs):02d}"
                folder.mkdir(parents=True, exist_ok=True)
                current = _Run(folder=folder, start=number, lo=lo)
                runs.append(current)
                # frames already streamed past that belong to the game (the padding)
                for n, f, h, p, b in recent:
                    if n >= lo and current.dedup_keep(f, n, h, p, b):
                        writer.write(folder / frame_name(n), f)
                        current.written.append(n)
            current.last_stage = number
            if not hud.stage_one_layout and current.normal_since is None:
                current.normal_since = number
            if hud.shop_visible:
                current.end = number
        if current is not None:
            if current.dedup_keep(frame, number, hud, planning, board):
                writer.write(current.folder / frame_name(number), frame)
                current.written.append(number)
        recent.append((number, frame, hud, planning, board))
    if current is not None:
        close(current, None)
    writer.pool.shutdown()
    return [{"start": r.start, "end": r.end, "lo": r.lo, "hi": r.hi, "folder": str(r.folder),
             "kept": len(r.written), "board_kept": r.kept_board} for r in closed]


# ── part 2: read a finished game (in a reading worker) ─────────────────────

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def read_run(folder: str, states_dir: str, overlay_frames: int = 25) -> dict:
    """
    Read one game's kept frames the way the step scripts do: states
    (extract_states.py), augment overlay (read_augment_overlay.py), units
    (read_units.py). Writes <states_dir>/<folder name>.jsonl; returns the overlay
    reading and timings. Models load once per worker process (the scripts' globals).
    """
    if str(_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS))
    import extract_states
    import read_augment_overlay
    import read_units
    from src.vision.ocr_pipeline import _get_reader

    frames = Path(folder)
    states = Path(states_dir) / f"{frames.name}.jsonl"
    t0 = time.time()
    states_msg = extract_states.process_game(str(frames), str(states), FPS, None, progress=False)
    t1 = time.time()
    overlay = read_augment_overlay.read_game(states, frames, _get_reader(), overlay_frames)
    t2 = time.time()
    units_msg = read_units.process_game(str(states), str(frames.parent), False, progress=False)
    t3 = time.time()
    return {"run": frames.name, "overlay": overlay, "states_s": round(t1 - t0, 1),
            "overlay_s": round(t2 - t1, 1), "units_s": round(t3 - t2, 1),
            "msg": f"{states_msg.strip()} | {units_msg.strip()}"}


# ── whole video ─────────────────────────────────────────────────────────────

STREAM_READ_MARK = ".stream_read"
# (RAM, commit) in GB, measured 2026-12-24: 3 decode workers with their ffmpegs, one reading worker, and what stays free
DECODING_GB, READER_GB, SPARE_GB = (1.6, 3.6), (1.5, 3.0), (0.7, 2.0)


def _name_reading(states: Path, run: str, game: str) -> None:
    """A run read under its working name gets its game's: the states and the bench fit (game_XX.bench.json)."""
    for kind in (".jsonl", ".bench.json"):
        if (states / f"{run}{kind}").exists():
            (states / f"{run}{kind}").replace(states / f"{game}{kind}")


def _drop_unnamed(states: Path) -> None:
    """Readings still under a working name: of runs that were no game, or of a pass that was stopped."""
    for stale in states.glob("s??_run_*"):
        stale.unlink()


def readers_that_fit(ram: float, commit: float | None, jobs: int) -> int:
    """Reading workers (1 to jobs) with room beside the decoders, in RAM and in commit (page file; None: unknown)."""
    fit = [int((free - used - spare + 1e-9) // each) for free, used, spare, each
           in zip((ram, commit), DECODING_GB, SPARE_GB, READER_GB) if free is not None]
    return max(1, min(jobs, *fit))


def room_for_reader(running: int, ram: float, commit: float | None) -> bool:
    """Whether one more reading worker fits in what is free now (GB); with none running one always starts."""
    return running == 0 or all(free is None or free >= each + spare
                               for free, each, spare in zip((ram, commit), READER_GB, SPARE_GB))



def free_memory() -> tuple[float, float | None]:
    """Free RAM and free commit (page file; None: unknown), in GB."""
    import psutil
    phys = psutil.virtual_memory().available / 1e9
    commit = None
    try:
        import ctypes

        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = _MS()
        ms.dwLength = ctypes.sizeof(_MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            commit = ms.ullAvailPageFile / 1e9
    except (AttributeError, OSError):
        pass
    return phys, commit


def readers_while_decoding(read_jobs: int) -> tuple[int, str]:
    """
    Reading workers that fit next to the decoders, from free RAM and free commit (page file)
    before decoding starts (readers_that_fit). RAM is 15.6 GB and VS Code,
    browsers and Claude sessions take ~10 GB; the page file is on C:, and running out of
    commit is what killed a run on 2026-11-19 ("paging file is too small").
    """
    phys, commit = free_memory()
    n = readers_that_fit(phys, commit, read_jobs)
    why = f"{phys:.1f} GB RAM free" + (f", {commit:.1f} GB commit free" if commit is not None else "")
    return n, why


def stream_extract(video: str, out_dir: str, workers: int = 3, log=print, states_dir: str | None = None,
                   read_jobs: int = 2, read_jobs_decoding: int | None = None, probe_workers: int = 4) -> dict:
    """
    Probe, decode the game stretches in parallel, and leave <out_dir>/game_XX/ with kept frames.
    With states_dir, also read every game into <states_dir>/game_XX.jsonl (+ augment_overlay.json)
    as it finishes (see the module docstring); read_jobs_decoding None = decided from free memory.
    Returns timings and per-game counts.
    """
    t0 = time.time()
    samples, duration = probe(video, workers=probe_workers)
    ranges = decode_ranges(samples, duration)
    t_probe = time.time() - t0
    covered = sum(b - a for a, b in ranges)
    log(f"  probed {len(samples)} frames in {t_probe:.0f} s; decoding {len(ranges)} stretch(es), "
        f"{covered / 3600:.1f} of {duration / 3600:.1f} h")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    reading = states_dir is not None
    sdir = Path(states_dir) if reading else None
    if reading:
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / STREAM_READ_MARK).unlink(missing_ok=True)
        _drop_unnamed(sdir)
        # state files of an earlier attempt belong to frames that are being replaced
        old = sorted(sdir.glob("game_??.jsonl")) + sorted(sdir.glob("game_??.clean.jsonl"))
        if old:
            aside = sdir / f"replaced_{time.strftime('%Y%m%d_%H%M%S')}"
            aside.mkdir()
            for p in old:
                p.replace(aside / p.name)
            log(f"  moved {len(old)} earlier state file(s) to {aside}")

    if reading and read_jobs_decoding is None:
        read_jobs_decoding, why = readers_while_decoding(read_jobs)
        log(f"  reading {read_jobs_decoding} game(s) at a time while decoding ({why}), {read_jobs} after")
    t1 = time.time()
    manager = multiprocessing.Manager() if reading else None
    done_q = manager.Queue() if reading else None
    n_decode = max(1, min(workers, len(ranges)))
    card = card_decodes(video)
    log(f"  decoding on the {'graphics card' if card else 'processor'}")
    decode_pool = ProcessPoolExecutor(max_workers=n_decode, initializer=_start_decoder, initargs=(card,))
    read_pool = ProcessPoolExecutor(max_workers=max(read_jobs, read_jobs_decoding), initializer=_start_reader) if reading else None
    reads: dict = {}                       # run name -> result dict, or an exception
    t_decode = t_read_tail = None
    try:
        dfuts = [decode_pool.submit(stream_range, video, a, b, str(out), f"s{i:02d}", done_q)
                 for i, (a, b) in enumerate(ranges)]
        if not reading:
            parts = [f.result() for f in dfuts]
            t_decode = time.time() - t1
        else:
            waiting: list[str] = []
            running: dict = {}             # future -> run folder
            started = 0                    # reading workers there are: an idle one takes no new memory
            while True:
                decoding = not all(f.done() for f in dfuts)
                if not decoding and t_decode is None:
                    t_decode = time.time() - t1
                    decode_pool.shutdown(wait=False)        # its idle workers hold ~2 GB of commit
                while True:
                    try:
                        waiting.append(done_q.get_nowait())
                    except queue_mod.Empty:
                        break
                for f in [f for f in running if f.done()]:
                    name = Path(running.pop(f)).name
                    try:
                        r = f.result()
                        reads[name] = r
                        log(f"  read {name}: states {r['states_s']:.0f} s, overlay {r['overlay_s']:.0f} s, "
                            f"units {r['units_s']:.0f} s")
                    except Exception as e:      # noqa: BLE001 - left to the step scripts (no mark)
                        reads[name] = e
                        log(f"  reading {name} FAILED: {e!r} (the step scripts will read it)")
                limit = read_jobs_decoding if decoding else read_jobs
                while waiting and len(running) < limit and (
                        len(running) < started or room_for_reader(len(running), *free_memory())):
                    folder = waiting.pop(0)
                    running[read_pool.submit(read_run, folder, str(sdir))] = folder
                    started = max(started, len(running))
                if not decoding and not waiting and not running:
                    break
                time.sleep(1.0)
            t_read_tail = time.time() - t1 - t_decode
            parts = [f.result() for f in dfuts]
    finally:
        decode_pool.shutdown(wait=True)
        if read_pool is not None:
            read_pool.shutdown(wait=True)
        if manager is not None:
            manager.shutdown()

    runs = sorted((r for part in parts for r in part), key=lambda r: r["start"])
    games, overlay = [], {}
    for r in runs:
        folder = Path(r["folder"])
        if not _is_game(r["start"], r["end"]):
            shutil.rmtree(folder, ignore_errors=True)
            continue
        name = f"game_{len(games):02d}"
        dest = out / name
        if dest.exists():
            shutil.rmtree(dest)
        folder.rename(dest)
        if reading and isinstance(reads.get(folder.name), dict):
            _name_reading(sdir, folder.name, name)
            overlay[name] = reads[folder.name]["overlay"]
        games.append({**r, "folder": str(dest)})
        log(f"  {name}: frames {r['lo']}-{r['hi']} "
            f"({frame_time(r['start']) / 60:.1f}-{frame_time(r['end']) / 60:.1f} min), {r['kept']} kept "
            f"({r['board_kept']} for a board change)")
    for leftover in out.glob("s??_run_*"):
        shutil.rmtree(leftover, ignore_errors=True)
    read_ok = reading and bool(games) and len(overlay) == len(games)
    if reading:
        _drop_unnamed(sdir)
        if read_ok:
            (sdir / "augment_overlay.json").write_text(json.dumps(overlay, indent=1), encoding="utf-8")
            (sdir / STREAM_READ_MARK).write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
        else:
            log(f"  read {len(overlay)} of {len(games)} games while streaming: the step scripts read the rest")
    summary = {"duration_h": round(duration / 3600, 2), "decoded_h": round(covered / 3600, 2),
               "probe_s": round(t_probe, 1), "decode_s": round(t_decode or 0.0, 1),
               "read_tail_s": round(t_read_tail, 1) if t_read_tail is not None else None,
               "read": read_ok, "games": games,
               "reads": {k: {x: v[x] for x in ("states_s", "overlay_s", "units_s")}
                         for k, v in reads.items() if isinstance(v, dict)}}
    (out / "stream_extract.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary
