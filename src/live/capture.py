"""The newest picture of a running ffmpeg: the screen while playing, anything else in tests. Pictures nobody took in time are dropped."""

from __future__ import annotations

import subprocess
import threading
import time

import numpy as np


def screen_command(fps: float, screen: int = 0) -> list[str]:
    """ffmpeg reading the screen through Windows' own desktop duplication."""
    return ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"ddagrab=output_idx={screen}:framerate={fps}:draw_mouse=0,hwdownload,format=bgra",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]


class Newest:
    def __init__(self, command: list[str], wide: int, high: int):
        self.size, self.shape = wide * high * 3, (high, wide, 3)
        self.pipe = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=self.size)
        self.new, self.picture, self.over = threading.Condition(), None, False
        threading.Thread(target=self._take, daemon=True).start()

    def _take(self) -> None:
        while len(raw := self.pipe.stdout.read(self.size)) == self.size:
            with self.new:
                self.picture = time.time(), raw
                self.new.notify()
        with self.new:
            self.over = True
            self.new.notify()

    def next(self, wait: float = 10) -> tuple[float, np.ndarray]:
        """(when it came, picture), each picture once."""
        with self.new:
            self.new.wait_for(lambda: self.picture or self.over, wait)
            if self.picture is None:
                raise RuntimeError("no picture: " + (self.pipe.stderr.read().decode(errors="replace").strip() if self.over else "the capture is silent") or "the capture ended")
            (when, raw), self.picture = self.picture, None
        return when, np.frombuffer(raw, np.uint8).reshape(self.shape)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pipe.kill()
