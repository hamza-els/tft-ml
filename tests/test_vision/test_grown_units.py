"""Champions that grow during the game (Dr. Mundo, Record Mogul) carry their bar 70-115 px over its usual spot."""

import cv2
import numpy as np
import pytest

from src.vision import unit_reader
from src.vision.bench import BenchSlots
from src.vision.board import BoardHexes
from src.vision.unit_bar import star_templates
from src.vision.unit_reader import UnitReader, raised_bars

GREEN = (40, 220, 40)


@pytest.fixture(autouse=True)
def mundo_grows(monkeypatch):
    monkeypatch.setitem(unit_reader._GROWN, "names", ["Dr. Mundo"])


def draw(frame, left, top):
    """A unit's health bar with a 1-star badge on its left (config unit_bar.badge)."""
    t = star_templates()[1].astype(np.uint8)
    h, w = t.shape[:2]
    frame[top - 12:top - 12 + h, left - 26:left - 26 + w] = t
    cv2.rectangle(frame, (left, top), (left + 61, top + 4), GREEN, -1)


def frame_with(*bars):
    frame = np.full((1080, 1920, 3), 60, np.uint8)
    for left, top in bars:
        draw(frame, left, top)
    return frame


def positions(frame, claimed=()):
    return [at for at, _, _ in raised_bars(frame, BoardHexes(), list(claimed))]


def test_a_bar_high_over_its_column_belongs_to_that_hex():
    assert positions(frame_with((997, 250))) == ["h04"]       # front row, usual top 340
    assert positions(frame_with((937, 304))) == ["h13"]       # second row, usual top 413


def test_a_bar_between_columns_or_too_high_is_no_unit_of_a_hex():
    assert positions(frame_with((1033, 250))) == []
    assert positions(frame_with((997, 205))) == []


def test_a_hex_with_a_unit_of_its_own_takes_no_raised_bar():
    frame = frame_with((997, 250), (997, 340))
    fixed, _ = unit_reader.occupied_split(frame, BoardHexes(), BenchSlots())
    assert [at for at, _, _ in fixed] == ["h04"]
    assert positions(frame, fixed) == []


class Model:
    """Says one name for every crop."""
    classes = ["Dr. Mundo", "Leona", "_none", "_unknown"]

    def __init__(self, name):
        self.k = self.classes.index(name)

    def probabilities(self, crops):
        return np.tile(np.eye(4, dtype=np.float32)[self.k], (len(crops), 1))


@pytest.mark.parametrize("top", [250, 304])
def test_only_a_champion_that_grows_is_read_from_a_raised_bar(top):
    left, at = (997, "h04") if top == 250 else (937, "h13")
    units = UnitReader(Model("Dr. Mundo")).read(frame_with((left, top)))
    assert [(u["at"], u["name"], u.get("loose")) for u in units] == [(at, "Dr. Mundo", None)]
    others = UnitReader(Model("Leona")).read(frame_with((left, top)))
    assert all(u.get("loose") for u in others) and len(others) == (top == 304)      # as before: a loose bar or nothing
