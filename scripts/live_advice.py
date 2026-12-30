"""
The next-action model's best moves for a game as it is played, from pictures of the screen alone.

    python scripts/live_advice.py --screen                                     while playing: one line left of the round's timer; Ctrl+C here ends it
    python scripts/live_advice.py --video FILE [--start 600 --seconds 60]      a recording, as fast as it can be read
    python scripts/live_advice.py --video FILE --save-dir DIR                  also the pictures with the line drawn on

It only looks and shows: no clicks, no keys, nothing read from the game's memory.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.live.advice import Advisor, Steady, line  # noqa: E402
from src.live.reader import LiveReader  # noqa: E402
from src.live.screen import as_stream  # noqa: E402
from src.live.state import LiveGame  # noqa: E402
from src.state.game_data import load_game_data  # noqa: E402
from src.utils.paths import LOCAL  # noqa: E402

DATA, WEIGHTS = LOCAL / "datasets/next_action_v4/know.pkl", LOCAL / "experiments/next_action/play_v4_state_0.pt"


def frames(video: str, start: float, seconds: float, fps: float):
    """(second, picture) of a recording."""
    size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", video],
                          capture_output=True, text=True, check=True).stdout.strip().split(",")
    wide, high = int(size[0]), int(size[1])
    pipe = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-ss", str(start), "-t", str(seconds), "-i", video, "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                            stdout=subprocess.PIPE, bufsize=wide * high * 3)
    n = 0
    while len(raw := pipe.stdout.read(wide * high * 3)) == wide * high * 3:
        yield start + n / fps, np.frombuffer(raw, np.uint8).reshape(high, wide, 3)
        n += 1


class Live:
    """A picture in, the line to show out."""

    def __init__(self, weights: Path):
        game = load_game_data()
        self.reader, self.game, self.advisor, self.steady = LiveReader(), LiveGame(game), Advisor(game, DATA, weights), Steady()
        self.took = []

    def look(self, picture: np.ndarray, number: float) -> tuple[str, dict, tuple | None, list]:
        """(line, raw row, (state, done so far), best moves)"""
        a = time.perf_counter()
        row = self.reader.read(as_stream(picture), number, self.game.rows)
        b = time.perf_counter()
        self.game.add(row)
        got = self.game.now() if row["in_game"] else None
        c = time.perf_counter()
        moves = self.advisor.moves(*got) if got and got[0].get("shop_visible") else []
        self.took.append((b - a, c - b, time.perf_counter() - c))
        return line(self.steady(moves, self.advisor.open if moves else None)), row, got, moves

    def speed(self) -> str:
        t = np.array(self.took[3:]).reshape(-1, 3) * 1000
        return "" if not len(t) else "milliseconds a frame (middle / slowest tenth): " + ", ".join(
            f"{n} {np.median(x):.0f} / {np.percentile(x, 90):.0f}" for n, x in zip(("read", "state", "model"), t.T))


def told(second: float, state: dict, text: str) -> str:
    return f"{second:7.1f}s  {state['stage']:.0f}-{state['round_num']:.0f}  {state['gold'] or 0:.0f} gold  level {state['level'] or 0:.0f}   {text}"


def on_screen(weights: Path, fps: float) -> None:
    """Reads the main screen in the background; the window only shows the newest line."""
    from src.live.capture import Newest, screen_command
    from src.live.window import LineWindow
    ctypes.windll.shcore.SetProcessDpiAwareness(2)                      # real pixels, not scaled ones
    wide, high = (ctypes.windll.user32.GetSystemMetrics(i) for i in (0, 1))
    window, now, over = LineWindow(), {"text": "loading"}, threading.Event()

    def work():
        try:
            live, began, said = Live(weights), time.time(), None
            now["text"] = "waiting for a game"
            print(f"reading a {wide}x{high} screen; Ctrl+C ends it", flush=True)
            with Newest(screen_command(fps), wide, high) as source:
                while not over.is_set():
                    when, picture = source.next(30)
                    text, _, got, _ = live.look(picture, 1 + 2 * (when - began))
                    now["text"] = text
                    if text and text != said:
                        print(told(when - began, got[0], text), flush=True)
                        said = text
            print(live.speed())
        except Exception as e:
            now["text"], now["error"] = "", e
            over.set()

    worker = threading.Thread(target=work, daemon=True)
    worker.start()

    def turn():
        window.show(now["text"])
        window.root.destroy() if over.is_set() else window.root.after(100, turn)
    turn()
    try:
        window.root.mainloop()
    except KeyboardInterrupt:
        over.set()
        worker.join(5)
    if "error" in now:
        raise now["error"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--screen", action="store_true")
    where.add_argument("--video")
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--fps", type=float, default=2)
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--save-dir", type=Path)
    args = ap.parse_args()
    if args.screen:
        return on_screen(args.weights, args.fps)
    live, said = Live(args.weights), None
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        log = (args.save_dir / "rows.jsonl").open("w", encoding="utf-8")
    for second, picture in frames(args.video, args.start, args.seconds, args.fps):
        text, row, got, moves = live.look(picture, 1 + second * 2)
        if text and text != said:
            print(told(second, got[0], text), flush=True)
            said = text
            if args.save_dir:
                shown = picture.copy()
                cv2.putText(shown, text.replace("★", "*"), (66, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imwrite(str(args.save_dir / f"{second:07.1f}.jpg"), shown)
        if args.save_dir:
            log.write(json.dumps({"second": second, "row": row, "state": got and got[0], "moves": moves}) + "\n")
    print(live.speed())


if __name__ == "__main__":
    main()
