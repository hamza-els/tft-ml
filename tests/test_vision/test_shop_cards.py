"""What each shop slot holds and its printed price (src/vision/shop_cards.py)."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.vision.shop_cards import X0, read_cards  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "shop_cards"


def _frame(name: str, dx: int = 0) -> np.ndarray:
    crop = cv2.imread(str(FIXTURES / f"{name}.png"))
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[920:1080, X0 + dx:X0 + dx + crop.shape[1]] = crop
    return frame


@pytest.mark.parametrize("dx", [0, -105])
def test_bought_out_shop_is_five_empty_slots(dx):
    assert read_cards(_frame("all_empty", dx), dx) == (["empty"] * 5, [None] * 5)


def test_special_cards_and_their_prices():
    # Plated Shields 2, Nature's Ally 2, Homing Fireflies 2, Blaze 3, Combust 3 (kLX5YxRApcc/game_02 15502)
    assert read_cards(_frame("all_special")) == (["special"] * 5, [2, 2, 2, 3, 3])


def test_sell_panel_is_neither():
    assert read_cards(_frame("panel")) == ([None] * 5, [None] * 5)


@pytest.mark.parametrize("name, slot, kind, price", [
    ("price_1", 0, "champion", 1), ("price_5", 2, "champion", 5),
    ("price_6", 0, "champion", 6),                                 # a 2-star 2-cost card
    ("price_7", 4, "special", 7),
    ("wisp_pink", 4, "special", 2),                                # Resistant, a pink card (kLX5YxRApcc/game_02 13884)
    ("wisp_text", 4, "special", 2),                                # Solitude's Cloak, long text (4U1ElMhf6m8/game_04 20273)
    ("wisp_plain", 4, "special", 2),                               # Cu-Mg0jpCSs/game_02 10306
    ("dim_1cost", 1, "champion", 1)])                              # the darkest champion's strip seen
def test_printed_price(name, slot, kind, price):
    kinds, prices = read_cards(_frame(name))
    assert (kinds[slot], prices[slot]) == (kind, price)


def test_shop_bar_fields():
    from src.vision.shop_cards import shop_bar
    got = shop_bar(_frame("price_7"))
    assert got["shop_kinds"][4] == "special" and got["shop_prices"][4] == 7 and got["sell_price"] is None
    assert set(got) == {"free_rerolls", "shop_kinds", "shop_prices", "sell_price"}


def test_shop_bar_reads_the_sell_panels_price(monkeypatch):
    # the panel covers the cards, so its price is only looked for when no slot shows anything
    import src.vision.shop_cards as S
    monkeypatch.setattr(S, "sell_price", lambda frame: 10)
    assert S.shop_bar(_frame("panel"))["sell_price"] == 10
    assert S.shop_bar(_frame("all_empty"))["sell_price"] is None
