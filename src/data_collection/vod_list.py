"""
Which of the streamer's recordings to collect next. Twitch keeps about two months of them; his YouTube channel has the
same streams one second longer (2026-12-25: title and length of 14 streams), so the length tells that we have one.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

SAME_SEC = 3               # lengths this close are the same stream
MIN_SEC = 20 * 60          # shorter pieces (a stream that dropped at its start) hold no game
SETTLED_SEC = 20 * 60      # Twitch updates a running stream's length only every few minutes


@dataclass
class Video:
    id: str
    url: str
    seconds: float
    title: str
    thumbnail: str = ""


def same_stream(a: float, b: float) -> bool:
    return abs(a - b) <= SAME_SEC


def still_running(video: Video, start: float, now: float) -> bool:
    """
    A stream still live, or over for less than 20 minutes: taken now it would be cut off. Twitch lists it as finished
    all the same, with a "processing" picture. start, now: seconds since 1970.
    """
    return "404_processing" in video.thumbnail or now - (start + video.seconds) < SETTLED_SEC


def to_collect(videos: list[Video], have: dict[str, float], running: Callable[[Video], bool],
               leave_out: tuple[str, ...] = ()) -> list[Video]:
    """
    The videos not collected yet, in the order given. have: id -> seconds of those we have, from either site.
    running(video): asked only for videos that would be taken. leave_out: patterns for titles, any case.
    """
    out = []
    for v in videos:
        if v.seconds < MIN_SEC or v.id in have or any(same_stream(v.seconds, s) for s in have.values()):
            continue
        if any(re.search(p, v.title, re.IGNORECASE) for p in leave_out):
            continue
        if running(v):
            continue
        out.append(v)
    return out
