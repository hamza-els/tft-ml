"""Icons of the item column cut from Set 19 footage: Radiant or not (the laurel in the corner), emblems by name."""

import sys
from pathlib import Path

import cv2
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state import game_data  # noqa: E402
from src.vision.items import ItemColumnReader  # noqa: E402

FOLDER = Path(__file__).resolve().parents[1] / "fixtures" / "item_column_set19"


@pytest.fixture(scope="module")
def reader():
    game = game_data.load_game_data("TFTSet19")
    return ItemColumnReader(game=game)


@pytest.mark.parametrize("name", sorted(p.stem for p in FOLDER.glob("*.png")))
def test_icon_is_read_by_its_name(reader, name):
    assert reader.identify(cv2.imread(str(FOLDER / f"{name}.png"))).split("~")[0] == name
