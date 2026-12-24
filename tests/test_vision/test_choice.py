"""The augment choice screen: seen by its "Choose One" header, and whether the offered cards changed (a reroll)."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.vision import choice  # noqa: E402

FOLDER = Path(__file__).resolve().parents[1] / "fixtures" / "choice_set19"


def _frame(name):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[180:570, 380:1540] = cv2.imread(str(FOLDER / f"{name}.jpg"))
    return frame


@pytest.mark.parametrize("name", ["offer_1", "offer_2_rerolled", "offer_other_arena"])
def test_choice_is_seen(name):
    assert choice.titles(_frame(name)) is not None


def test_no_choice_on_other_frames():
    assert choice.titles(np.zeros((1080, 1920, 3), np.uint8)) is None
    noise = np.random.RandomState(0).randint(0, 255, (1080, 1920, 3), np.uint8)
    assert choice.titles(noise) is None


def test_a_rerolled_card_is_a_change():
    a, b = choice.titles(_frame("offer_1")), choice.titles(_frame("offer_2_rerolled"))
    assert choice.changed(a, b) and choice.changed(None, a)


def test_the_same_cards_are_no_change():
    frame = _frame("offer_1")
    later = np.clip(frame.astype(int) + np.random.RandomState(1).randint(-12, 12, frame.shape), 0, 255).astype(np.uint8)
    assert not choice.changed(choice.titles(frame), choice.titles(later))
    assert not choice.changed(choice.titles(frame), None)


def test_streaming_extraction_keeps_every_offer(monkeypatch):
    from types import SimpleNamespace

    from src.data_collection import stream_extract
    monkeypatch.setattr(stream_extract, "is_planning", lambda f: False)
    monkeypatch.setattr(stream_extract, "_has_changed", lambda *a: False)
    run = stream_extract._Run(folder=Path("."), start=0, lo=0)
    hud = SimpleNamespace(shop_visible=False, bottom_dx=0)
    shots = ["offer_1", "offer_1", "offer_2_rerolled", "offer_2_rerolled"]
    assert [run.dedup_keep(_frame(s), k * 0.5, hud) for k, s in enumerate(shots)] == [True, False, True, False]
