"""Pictures from a running ffmpeg, the newest only (src/live/capture.py), and the window that shows the line (src/live/window.py)."""
import ctypes
import time

import pytest

from src.live.capture import Newest, screen_command

RUNS = ["ffmpeg", "-loglevel", "error", "-re", "-f", "lavfi", "-i", "testsrc2=size=320x200:rate=20", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]


def test_only_the_newest_picture_is_handed_out():
    with Newest(RUNS, 320, 200) as source:
        first = source.next(5)
        time.sleep(1.0)
        second = source.next(5)
        assert first[1].shape == (200, 320, 3)
        assert second[0] - first[0] > 0.8                       # what came in between is gone, not queued
        assert (first[1] != second[1]).any()


def test_a_capture_that_ends_says_so():
    with Newest(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=320x200:rate=20:duration=0.1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], 320, 200) as source:
        with pytest.raises(RuntimeError):
            for _ in range(20):
                source.next(5)


def test_the_screen_is_taken_without_the_mouse_and_at_the_asked_rate():
    command = " ".join(screen_command(fps=3))
    assert "ddagrab" in command and "framerate=3" in command and "draw_mouse=0" in command


def test_the_window_lets_clicks_through_and_never_takes_the_keyboard():
    from src.live.window import CLICKS_THROUGH, NO_FOCUS, LineWindow
    window = LineWindow(at=(-3000, -3000))                      # outside the screen
    try:
        window.show("Buy Vi 70%")
        window.root.update()
        style = ctypes.windll.user32.GetWindowLongW(window.handle, -20)
        assert style & CLICKS_THROUGH and style & NO_FOCUS
        assert window.label.cget("text") == "Buy Vi 70%"
    finally:
        window.root.destroy()
