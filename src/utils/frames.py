"""
Frame numbers and file names.

A frame number counts half seconds into the VOD: (n - 1) / 2 s. That was the frame index
while frames were taken at 2 fps, and every timing rule is written in it. Since 2026-12-23
frames are taken at 4 fps: the frames in between get numbers ending in .5 and names ending
in _5, so old and new VODs share one clock.

    41556    frame_041556.jpg
    41556.5  frame_041556_5.jpg
"""

import re
from pathlib import Path


def frame_tag(n: float) -> str:
    """The number as written in file names: 041556, or 041556_5 for the frame a quarter second later."""
    whole = int(n)
    return f"{whole:06d}" if n == whole else f"{whole:06d}_5"


def frame_name(n: float) -> str:
    return f"frame_{frame_tag(n)}.jpg"


def frame_number(path: str | Path) -> int | float:
    """The number in a frame's file name (a whole one as int)."""
    whole, half = re.search(r"(\d+)(_5)?$", Path(path).stem).groups()
    return int(whole) + 0.5 if half else int(whole)
