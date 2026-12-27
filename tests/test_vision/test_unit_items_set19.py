"""
Set 19 items under units' health bars: emblems found by their official art (no footage
picture needed), new items by footage pictures of the set's own folder.

Fixtures: 33 px crops of real icons (25 px icon, 4 px around it), one per item, none of
them a template.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import pytest

from src.state.game_data import load_game_data
from src.vision.unit_bar import Bar, UnitItemReader

G18, G19 = load_game_data("TFTSet18"), load_game_data("TFTSet19")
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "unit_items_set19"
ICONS = sorted(p for p in FIXTURES.glob("*.png") if p.stem not in ("not_an_emblem", "Radiant Warmog's Armor"))
BAR = Bar(left=600, right=660, top=400)


def _frame(*icons: Path) -> np.ndarray:
    frame = np.zeros((1080, 1920, 3), np.uint8)
    for path, (x, y, w, h) in zip(icons, BAR.item_regions()):
        icon = cv2.imread(str(path))[4:-4, 4:-4]
        frame[y:y + h, x:x + w] = icon
    return frame


@pytest.fixture(scope="module")
def reader():
    return UnitItemReader(use_model=False, game=G19)


def test_file_names_without_a_slash_give_the_items_real_name():
    assert G19.icon_name("K-DA Emblem__2") == "K/DA Emblem" and G19.has_icon("K-DA Emblem")
    assert G19.icon_name("Reforger~2") == "Reforger"


@pytest.mark.parametrize("icon", ICONS, ids=lambda p: p.stem)
def test_item_is_named(reader, icon):
    assert reader.read(_frame(icon), BAR) == [G19.icon_name(icon.stem)]


def test_every_emblem_of_the_set_has_a_picture(reader):
    assert set(reader.emblems) == set(G19.emblems)


def test_other_items_are_no_emblem(reader):
    region = BAR.item_regions()[0]
    assert reader.emblem(_frame(FIXTURES / "not_an_emblem.png"), region) is None
    for icon in ICONS:
        if G19.icon_name(icon.stem) not in G19.emblems:
            assert reader.emblem(_frame(icon), region) is None


def test_an_emblem_goes_before_the_item_models_answer(reader):
    # the model never saw Set 19's emblems: it was sure K/DA's red tile is a Red Buff
    frame = _frame(FIXTURES / "K-DA Emblem.png")
    assert reader._slots(frame, BAR, ["Red Buff", None, None])[0]["name"] == "K/DA Emblem"
    assert reader._slots(frame, BAR, ["_none", None, None])[0]["name"] is None


def test_the_gold_frame_makes_it_the_radiant_version(reader):
    # the model knows no Radiant Warmog's: it reads the normal one
    said = ["Warmog's Armor", None, None]
    assert reader._slots(_frame(FIXTURES / "Radiant Warmog's Armor.png"), BAR, said)[0]["name"] == "Radiant Warmog's Armor"
    assert reader._slots(_frame(FIXTURES / "Warmog's Armor.png"), BAR, said)[0]["name"] == "Warmog's Armor"


def _patch(path: Path) -> np.ndarray:
    """A frame with a 33 px crop, its surroundings included, at the first item slot."""
    frame = np.zeros((1080, 1920, 3), np.uint8)
    x, y, w, h = BAR.item_regions()[0]
    frame[y - 4:y + h + 4, x - 4:x + w + 4] = cv2.imread(str(path))
    return frame


@pytest.mark.parametrize("icon", sorted((FIXTURES / "gold_scenery").glob("*.png")), ids=lambda p: p.stem)
def test_golden_scenery_beside_a_golden_icon_is_no_radiant_frame(reader, icon):
    """Hamza's item check, 2026-12-27: normal Hands of Justice (11q1c-qgT18/game_03 16682, v2948418081/game_11 55834.5)."""
    assert reader.radiant(_patch(icon), BAR.item_regions()[0], "Hand Of Justice") == "Hand Of Justice"


def test_a_radiant_icon_has_its_laurel_with_its_surroundings_too(reader):
    region = BAR.item_regions()[0]
    assert reader.radiant(_patch(FIXTURES / "Radiant Warmog's Armor.png"), region, "Warmog's Armor") == "Radiant Warmog's Armor"


def test_another_sets_new_items_are_not_loaded():
    r = UnitItemReader(use_model=False, game=G18)
    assert "Gold Collector" not in r.names and "Heartsteel Emblem" not in r.emblems
