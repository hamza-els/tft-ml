"""
Another screen's picture as the 1920x1080 stream the readers are calibrated to.

A 16:10 screen shows the same interface 10/9 the size: what is in the middle keeps its distance from the middle, the side
panels theirs from the edges (Hamza's recording of 2026-12-27, ten pieces of the interface matched).
"""

from __future__ import annotations

import cv2
import numpy as np

STREAM = (1080, 1920)
LEFT, RIGHT, TOP, BOTTOM = 270, 1640, 225, 835          # the side panels in the stream's picture
LIST_DOWN, CORNER = 60, 1500                            # the player list starts below, the buttons sit right of it


def as_stream(frame: np.ndarray) -> np.ndarray:
    high, wide = frame.shape[:2]
    if (high, wide) == STREAM:
        return frame
    if wide * 9 == high * 16:
        return cv2.resize(frame, STREAM[::-1], interpolation=cv2.INTER_AREA)
    if wide * 10 != high * 16:
        raise ValueError(f"a {wide}x{high} screen is not measured yet (16:9 and 16:10 are)")
    small = cv2.resize(frame, (1728, 1080), interpolation=cv2.INTER_AREA)
    side = (STREAM[1] - small.shape[1]) // 2
    out = np.empty((*STREAM, 3), np.uint8)
    out[:, side:-side] = small
    out[:, :side], out[:, -side:] = small[:, :side], small[:, -side:]
    out[TOP:BOTTOM, :LEFT] = small[TOP:BOTTOM, :LEFT]
    out[LIST_DOWN:BOTTOM + 60, RIGHT:] = small[LIST_DOWN:BOTTOM + 60, RIGHT - 2 * side:]
    out[:LIST_DOWN, CORNER:] = small[:LIST_DOWN, CORNER - 2 * side:]
    return out
