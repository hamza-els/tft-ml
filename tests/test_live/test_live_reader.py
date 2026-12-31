"""
The reader the overlay and the round-start reading use (src/live/reader.py), with the models stubbed out.

Usage:
    python -m pytest tests/test_live/test_live_reader.py -v
"""

import numpy as np
import pytest

import scripts.read_units as read_units
from src.live.reader import LiveReader
from src.utils.config import vision_cfg


class _State:
    def __init__(self, fields):
        self.fields = fields

    def extract(self, frame):
        return self

    def to_dict(self):
        return dict(self.fields)


class _Units:
    bench = slot_classifier = None

    def read(self, frame, bench_only=False):
        return ["bench"] if bench_only else ["board", "bench"]

    def read_counter(self, frame):
        return None


@pytest.fixture
def tall_unit():
    """A frame whose far half shows bars, as with a tall front row."""
    frame = np.zeros((1080, 1920, 3), np.uint8)
    x, y, w, h = vision_cfg["arena"]["enemy_half"]
    frame[y + 20:y + 26, x + 200:x + 260] = (40, 210, 40)
    return frame


def _read(monkeypatch, frame, before, **fields):
    monkeypatch.setattr(read_units, "_traits", lambda frame: {"traits_raw": {}})
    monkeypatch.setattr(read_units, "_frame_clf", lambda: None)
    reader = LiveReader.__new__(LiveReader)
    reader.units, reader.usual, reader.for_fit, reader.from_starts = _Units(), None, None, False
    reader.state = _State({"in_game": True, "stage": 4, "round_num": 6, "planning": False, "augments": ["a"], **fields})
    return reader.read(frame, 220, before)


BEFORE = [{"frame": 216, "time_sec": 108, "stage": 4, "round_num": 5, "timer_fill": 0.5, "planning": False, "augments": ["a"]},
          {"frame": 218, "time_sec": 109, "stage": 4, "round_num": 6, "timer_fill": 0.93, "planning": False, "augments": ["a"]}]


def test_a_tall_front_row_does_not_hide_the_board_right_after_the_round_starts(monkeypatch, tall_unit):
    row = _read(monkeypatch, tall_unit, BEFORE, timer_fill=0.9)
    assert row["units_raw"] == ["board", "bench"] and "bench_raw" not in row


def test_the_board_stays_unread_when_the_round_start_was_not_seen(monkeypatch, tall_unit):
    row = _read(monkeypatch, tall_unit, [], timer_fill=0.9)
    assert row.get("units_raw") is None and row["bench_raw"] == ["bench"]
