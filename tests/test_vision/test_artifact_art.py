"""Artifacts are named by their official art, the swirl in the icon's corner left out (no footage needed)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state.game_data import load_game_data  # noqa: E402
from src.vision.artifact_art import column_artifacts, unit_artifacts  # noqa: E402

ICONS = Path(__file__).resolve().parents[1] / "fixtures" / "artifacts"
GAME = load_game_data("TFTSet19")


@pytest.mark.parametrize("name", ["Hullcrusher", "Infinity Force", "Lich Bane", "Statikk Shiv"])
def test_artifacts_under_a_unit(name):
    icon = cv2.imread(str(ICONS / f"unit_{name}.png"))          # 25 px with 4 px around it
    assert unit_artifacts(GAME).name(icon) == name


@pytest.mark.parametrize("name", ["other_1", "other_2", "other_3"])
def test_scenery_framed_like_an_icon_is_no_artifact(name):
    assert unit_artifacts(GAME).name(cv2.imread(str(ICONS / f"unit_{name}.png"))) is None


@pytest.mark.parametrize("name", ["Infinity Force", "Void Gauntlet", "Silvermere Dawn"])
def test_artifacts_in_the_item_column(name):
    assert column_artifacts(GAME).name(cv2.imread(str(ICONS / f"column_{name}.png"))) == name


def test_an_ordinary_item_with_the_cursor_on_it_is_no_artifact():
    assert column_artifacts(GAME).name(cv2.imread(str(ICONS / "column_B.F. Sword.png"))) is None


def test_the_column_reader_uses_it_when_nothing_else_fits():
    from src.vision.items import ItemColumnReader
    reader = ItemColumnReader(game=GAME)
    assert reader.identify(cv2.imread(str(ICONS / "column_Infinity Force.png"))) == "Infinity Force"


def test_the_unit_reader_uses_it_when_nothing_else_fits():
    from src.vision.unit_bar import Bar, UnitItemReader
    icon = cv2.imread(str(ICONS / "unit_Infinity Force.png"))
    frame = np.full((200, 300, 3), 170, np.uint8)
    bar = Bar(100, 160, 80)
    x, y, w, h = bar.item_regions()[0]
    frame[y - 4:y + h + 4, x - 4:x + w + 4] = icon
    assert UnitItemReader(use_model=False, game=GAME).read(frame, bar) == ["Infinity Force"]


def test_a_set_without_artifact_art_names_nothing():
    class Bare:
        items = {}
    assert unit_artifacts(Bare()).name(np.zeros((33, 33, 3), np.uint8)) is None
