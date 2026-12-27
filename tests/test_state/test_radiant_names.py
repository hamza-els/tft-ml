"""The set data writes "Radiant Hand of Justice" but "Hand Of Justice" (found on Hamza's item check page, 2026-12-26:
the column's Radiant ones were all named as the normal item)."""

from src.state.game_data import load_game_data

SET19 = load_game_data("TFTSet19")


def test_every_radiant_item_finds_its_normal_one():
    for name in SET19.items:
        if name.startswith("Radiant ") and name != "Radiant Item":
            base, radiant = SET19.item_base(name)
            assert radiant and base in SET19.items and SET19.radiant_of(base) == name


def test_hand_of_justice():
    assert SET19.item_base("Radiant Hand of Justice") == ("Hand Of Justice", True)
    assert SET19.radiant_of("Hand Of Justice") == "Radiant Hand of Justice"
    assert "Radiant Hand of Justice" not in SET19.item_vocab()


def test_items_without_a_radiant_version():
    assert SET19.radiant_of("Item Remover") is None and SET19.radiant_of(None) is None
