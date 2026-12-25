"""The item choices over the shop bar (anvils, chests, Pandora-like augments), on real Set 19 panels."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state.game_data import load_game_data  # noqa: E402
from src.vision import item_offers as io  # noqa: E402

FOLDER = Path(__file__).resolve().parents[1] / "fixtures" / "item_choice"
GAME = load_game_data("TFTSet19")


def frame(name):
    crop = cv2.imread(str(FOLDER / f"{name}.png"))
    out = np.zeros((1080, 1920, 3), np.uint8)
    out[820:820 + crop.shape[0], 400:400 + crop.shape[1]] = crop
    return out


@pytest.fixture(scope="module")
def reader():
    from src.vision.ocr_pipeline import _get_reader
    return _get_reader()


CARDS = {"four": ["Radiant Hand of Justice", "Radiant Last Whisper", "Radiant Titan's Resolve", "Radiant Bloodthirster"],
         "five": ["Void Staff", "Bramble Vest", "Titan's Resolve", "Adaptive Helm", "Striker's Flail"],
         "three": ["Recurve Bow", "Needlessly Large Rod", "Negatron Cloak"],
         "dragged": ["Needlessly Large Rod", "Chain Vest", "Recurve Bow"]}      # the first card is in his hand


@pytest.mark.parametrize("name", CARDS)
def test_the_names_on_the_cards(reader, name):
    assert io.read_cards(frame(name), reader, GAME.items) == CARDS[name]


def test_nothing_without_the_panel():
    assert not io.shown(np.zeros((1080, 1920, 3), np.uint8))
    assert io.read_cards(np.zeros((1080, 1920, 3), np.uint8), None, GAME.items) is None


def test_frames_of_one_choice_belong_together():
    """A card in his hand or under a tooltip is missing on some frames; other cards, or a long pause, are another choice."""
    a, b = ["Chain Vest", "B.F. Sword", "Giant's Belt", "Recurve Bow"], ["Recurve Bow", "Needlessly Large Rod", "Negatron Cloak"]
    seen = [((5, 1), 100, a), ((5, 1), 110, a[1:]), ((5, 1), 122, b), ((5, 1), 400, b), ((5, 1), 402, [])]
    assert io.offers(seen) == [{"round": "5-1", "first": 100, "last": 110, "cards": a, "gone": "Chain Vest"}, {"round": "5-1", "first": 122, "last": 122, "cards": b},
                               {"round": "5-1", "first": 400, "last": 400, "cards": b}]
    put_back = io.offers([((5, 1), 100, a[1:]), ((5, 1), 104, a)])[0]
    assert put_back["cards"] == a and "gone" not in put_back


def test_an_item_the_set_data_spells_twice_gets_the_spelling_of_the_recipes():
    """The set data has "Tear of the Goddess" and "Tear Of The Goddess"; recipes and the item column use the second."""
    names = io.one_spelling(GAME.items)
    assert "Tear Of The Goddess" in names and "Tear of the Goddess" not in names
    assert "Chain Vest" in names and len(names) == len({n.lower() for n in GAME.items})


def test_streaming_extraction_keeps_a_frame_of_every_item_choice(monkeypatch):
    from types import SimpleNamespace

    from src.data_collection import stream_extract
    monkeypatch.setattr(stream_extract, "is_planning", lambda f: False)
    monkeypatch.setattr(stream_extract, "_has_changed", lambda *a: False)
    run = stream_extract._Run(folder=Path("."), start=0, lo=0)
    hud = SimpleNamespace(shop_visible=False, bottom_dx=0)
    blank = np.zeros((1080, 1920, 3), np.uint8)
    shots = [blank, blank, frame("five"), frame("five"), blank, frame("three")]
    assert [run.dedup_keep(s, k * 0.5, hud) for k, s in enumerate(shots)] == [True, False, True, False, False, True]
