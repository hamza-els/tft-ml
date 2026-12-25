"""Champions that grow during the game (Dr. Mundo, Record Mogul) carry their bar 70-115 px over its usual spot."""

import cv2
import numpy as np
import pytest

from src.vision import unit_reader
from src.vision.bench import BenchSlots
from src.vision.board import BoardHexes
from src.vision.unit_bar import expected_left, star_templates
from src.vision.unit_reader import UnitReader, raised_bars

GREEN = (40, 220, 40)


@pytest.fixture(autouse=True)
def mundo_grows(monkeypatch):
    monkeypatch.setitem(unit_reader._GROWN, "names", ["Dr. Mundo"])
    monkeypatch.setitem(unit_reader._TALL, "names", [])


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


# ── Baron Nashor (Set 19): stands two rows tall, his bar 76-133 px over its usual spot (52 pictures of 4 games) ──

class Tall(Model):
    classes = ["Baron Nashor", "Leona", "_none", "_unknown"]


@pytest.fixture
def baron_is_tall(monkeypatch):
    monkeypatch.setitem(unit_reader._TALL, "names", ["Baron Nashor"])


@pytest.mark.parametrize("left, top, at", [(665, 479, "h31"), (743, 364, "h22"), (1370, 602, "s8"), (997, 222, "h04")])
def test_a_tall_champion_stands_under_its_bar(baron_is_tall, left, top, at):
    units = UnitReader(Tall("Baron Nashor")).read(frame_with((left, top)))
    assert [(u["at"], u["name"], u.get("loose")) for u in units] == [(at, "Baron Nashor", None)]


def test_other_champions_stay_where_their_bar_puts_them(baron_is_tall):
    units = UnitReader(Tall("Leona")).read(frame_with((665, 479)))
    assert [u["at"] for u in units] != ["h31"] and all(u.get("loose") for u in units)


def test_a_tall_champion_never_takes_the_place_of_a_unit_seen_there(baron_is_tall):
    bench = BenchSlots()
    own = (int(expected_left(bench.center_x(8))), int(bench.bar_top))
    units = UnitReader(Tall("Baron Nashor")).read(frame_with((1370, 602), own))
    assert len(units) == 2 and {u["at"] for u in units} > {"s8"}


def test_a_dragged_tall_champion_over_no_place_is_left_as_it_was(baron_is_tall):
    before = UnitReader(Tall("Leona")).read(frame_with((620, 520)))
    units = UnitReader(Tall("Baron Nashor")).read(frame_with((620, 520)))
    assert [(u["at"], u.get("loose")) for u in units] == [(u["at"], u.get("loose")) for u in before]


class Surer(Tall):
    """Every crop reads as Baron; the ones listed by order of reading with these certainties."""

    def __init__(self, *sure):
        super().__init__("Baron Nashor")
        self.sure = list(sure)

    def probabilities(self, crops):
        out = np.zeros((len(crops), len(self.classes)), np.float32)
        for row, p in zip(out, (self.sure * len(crops))[:len(crops)]):
            row[0], row[1] = p, 1 - p
        return out


def test_a_unit_behind_a_tall_champion_is_not_a_second_one(baron_is_tall):
    """Its crop is full of him (OkWvv8sa9hw 2951): bars 23 px apart and 43 px over each other, the true one surer."""
    for sure in ([0.81, 0.98], [0.98, 0.81]):
        units = UnitReader(Surer(*sure)).read(frame_with((632, 332), (609, 375)))
        assert sorted(u["name"] for u in units) == ["Baron Nashor", "_unknown"]
        hidden = next(u for u in units if u["name"] == "_unknown")
        assert "Baron Nashor" not in [n for n, _ in hidden.get("alt", [])]


def test_two_tall_champions_side_by_side_are_both_kept(baron_is_tall):
    """TOY3Yfu3wQ0 3941: 138 px apart."""
    units = UnitReader(Surer(0.97, 0.98)).read(frame_with((527, 455), (665, 479)))
    assert [(u["at"], u["name"]) for u in sorted(units, key=lambda u: u["at"])] == [("h30", "Baron Nashor"), ("h31", "Baron Nashor")]
