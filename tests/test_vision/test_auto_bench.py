"""Automatic bench-slot labels (scripts/build_auto_bench_labels.py)."""

from scripts.build_auto_bench_labels import shows_bench, slot_label


def test_a_known_unit_is_its_label():
    assert slot_label("Ashe", ("Component Anvil", 0.0)) == "Ashe"


def test_an_empty_slot_is_none():
    assert slot_label(None, ("Component Anvil", 0.05)) == "_none"


def test_an_anvil_read_for_sure_is_labelled_as_one():
    # no health bar, so the cleaned bench calls its slot empty; last set's slot model names it (64 of 64 right by eye)
    assert slot_label(None, ("Artifact Anvil", 0.97)) == "Artifact Anvil"


def test_perhaps_an_anvil_is_no_label():
    assert slot_label(None, ("Component Anvil", 0.5)) is None


def test_no_model_knows_the_anvils():
    assert slot_label(None, None) == "_none"


def test_a_frame_whose_bench_has_flown_off_is_left_out():
    # nkFgoUAcU-w/game_07 35815: an away fight starts on his own arena, the units already gone: "Lux" on an empty slot
    known = {0: "Olaf", 1: "Sett", 3: "Lux"}
    assert shows_bench(["Olaf", "Sett", "_none", "Zoe"], known)
    assert not shows_bench(["Ashe", "Vi", "_none", "Zoe"], known)
    assert shows_bench(["Ashe"] * 4, {})                       # an empty bench: nothing to check it by
