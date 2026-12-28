"""Augment offers: names from the choice cards' text, the offers put together per pick, and the icon named among them."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.state.game_data import load_game_data  # noqa: E402
from src.vision import augment_offers as ao  # noqa: E402

FOLDER = Path(__file__).resolve().parents[1] / "fixtures" / "choice_set19"
GAME = load_game_data("TFTSet19")


@pytest.mark.parametrize("text, name", [
    ("Baron'$ Lair", "Baron's Lair"), ("Band of Thieves Il++", "Band of Thieves II++"), ("Level Upl", "Level Up!"),
    ("SmeIl Grab Bag", "Small Grab Bag"), ("Healing Orbs Il", "Healing Orbs II"), ("Pinata", "Piñata")])
def test_ocr_slips(text, name):
    assert ao.name_of(text, GAME.augments) == name


def test_a_half_drawn_name_is_none():
    assert ao.name_of("Solo Big", GAME.augments) is None
    assert ao.name_of("", GAME.augments) is None


def test_words_are_put_left_to_right():
    """OCR gives the boxes in any order ("Me A River", "Cry")."""
    box = lambda x: [[x, 0], [x + 40, 0], [x + 40, 20], [x, 20]]
    assert ao.in_order([(box(90), "Me A River", .9), (box(10), "Cry", .9)]) == "Cry Me A River"


def test_offers_per_pick():
    """Rerolls stay as earlier names of the card; the choice opens while the label still says 1-4; unread cards are skipped."""
    seen = [((1, 4), ["A", None, None]), ((2, 1), ["A", "B", "C"]), ((2, 1), ["A", "D", "C"]), ((2, 1), [None, None, None]),
            ((3, 2), ["E", "F", None])]
    picks = ao.picks(seen)
    assert picks == [{"round": "2-1", "cards": [["A"], ["B", "D"], ["C"]]}, {"round": "3-2", "cards": [["E"], ["F"], []]}]
    assert ao.last_offer(picks[0]) == ["A", "D", "C"] and ao.last_offer(picks[1]) == ["E", "F", None]


def test_the_icon_is_named_among_the_offered():
    """Per bar slot the offered name that fits best; a name is taken once, and only when it clearly leads."""
    scores = {0: {"A": .9, "D": .3, "C": .2}, 1: {"E": .55, "F": .5, "G": .45}, 2: {"A": .8, "H": .75, "I": .3}}
    offers = [["A", "D", "C"], ["E", "F", "G"], ["H", "I", "J"]]
    assert ao.taken(offers, scores) == {0: "A", 2: "H"}


def test_read_cards_on_a_real_choice():
    from src.vision.ocr_pipeline import _get_reader
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[180:570, 380:1540] = cv2.imread(str(FOLDER / "offer_other_arena.jpg"))
    assert ao.read_cards(frame, _get_reader(), GAME.augments) == ["Build A Bud", "Comeback Story", "Trait Ladder"]
    assert ao.read_cards(np.zeros((1080, 1920, 3), np.uint8), _get_reader(), GAME.augments) is None


def test_a_name_that_comes_back_was_never_rerolled():
    # nkFgoUAcU-w/game_06 3-2: "III" lost on some looks; a rerolled augment is not offered again in the same pick
    from src.vision.augment_offers import on_card
    three, bare = "Pandora's Items III", "Pandora's Items"
    assert on_card([three, bare, three, "Pandora's Items II", three]) == [three]
    assert on_card(["Golden Gamble+", three, bare, three]) == ["Golden Gamble+", three]
    assert on_card(["Golden Gamble+", "Giant and Mighty"]) == ["Golden Gamble+", "Giant and Mighty"]
    assert on_card([]) == []


def test_two_augments_spelled_alike_are_told_apart_by_the_other_cards():
    """"TONS of Stats!" is prismatic, "Tons of Stats!" gold; the card's text can't show which, the cards beside it can."""
    pick = lambda *cards: [{"round": "3-2", "cards": [list(c) for c in cards]}]
    prismatic = pick(["Classical Circlet", "Golden Gamble+"], ["Giant and Mighty", "Tons of Stats!"], ["Sword Overflow"])    # v2948143748/game_08
    gold = pick(["Gilded Steel"], ["Beltsmith II", "TONS of Stats!"], ["Espresso"])                                         # v2948143748/game_06
    assert ao.by_tier(prismatic, GAME.augments)[0]["cards"][1] == ["Giant and Mighty", "TONS of Stats!"]
    assert ao.by_tier(gold, GAME.augments)[0]["cards"][1] == ["Beltsmith II", "Tons of Stats!"]
    alone = pick(["Tons of Stats!"], [], [])
    assert ao.by_tier(alone, GAME.augments) == alone                    # nothing beside it: left as read
    assert ao.by_tier(pick(["Gilded Steel"], ["Espresso"], []), GAME.augments) == pick(["Gilded Steel"], ["Espresso"], [])
