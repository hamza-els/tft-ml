"""Adding a new set's augment icons to the templates (scripts/add_set_augment_templates.py)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from scripts.add_set_augment_templates import OUT_DIR, merge, spread, uncovered


def icon(seed):
    return np.random.default_rng(seed).integers(0, 255, (38, 37, 3), np.uint8)


A, B, C = icon(1), icon(2), icon(3)


def test_footage_replaces_the_rendered_art():
    out, dropped, refused = merge({"art__Flexible__0": ("Flexible", B), "Solo_Plate__0": ("Solo Plate", C)}, {"Flexible": [A]}, {"Flexible": A})
    assert dropped == ["art__Flexible__0"] and set(out) == {"Flexible__0", "Solo_Plate__0"} and not refused


def test_another_augments_template_showing_this_icon_goes():
    old = {"Radiant_Relics__0": ("Radiant Relics", B), "Radiant_Relics__2": ("Radiant Relics", A)}
    out, dropped, _ = merge(old, {"Flexible": [A]}, {"Flexible": A, "Radiant Relics": B})
    assert dropped == ["Radiant_Relics__2"] and out["Flexible__0"][0] == "Flexible" and "Radiant_Relics__0" in out


def test_an_icon_the_art_gives_to_another_augment_is_refused():
    old = {"Radiant_Relics__0": ("Radiant Relics", B)}
    out, dropped, refused = merge(old, {"Flexible": [B]}, {"Flexible": A, "Radiant Relics": B})
    assert out == old and not dropped and refused == {"Flexible": "Radiant Relics"}


def test_levels_of_one_augment_never_push_each_other_out():
    out, dropped, _ = merge({"Beltsmith__0": ("Beltsmith", A)}, {"Beltsmith II": [A]}, {"Beltsmith": A, "Beltsmith II": A})
    assert not dropped and len(out) == 2


def test_the_same_picture_in_another_colour_stays():
    # Silver / Gold Destiny: one drawing, told apart by colour (real templates)
    read = lambda stem: cv2.imread(str(OUT_DIR / f"{stem}.png"))
    silver, gold = [read(f"Silver_Destiny__{k}") for k in range(4)], [read(f"Gold_Destiny__{k}") for k in range(4)]
    old = {f"Gold_Destiny__{k}": ("Gold Destiny", g) for k, g in enumerate(gold)}
    out, dropped, _ = merge(old, {"Silver Destiny": silver}, {"Silver Destiny": silver[0], "Gold Destiny": icon(9)})
    assert not dropped and len(out) == 8


def test_icons_are_taken_from_the_frames_still_on_disk(tmp_path):
    """A finished VOD keeps ~25 frames a game: picking evenly over all rows would mostly hit deleted ones."""
    for n in ("frame_000010.jpg", "frame_000500_5.jpg", "frame_000900.jpg"):
        (tmp_path / n).touch()
    rows = [{"frame": f / 2} for f in range(2, 2000)]
    assert [r["frame"] for r in spread(rows, tmp_path, 12)] == [10, 500.5, 900]
    assert [r["frame"] for r in spread(rows, tmp_path, 2)] == [10, 900]
    assert spread(rows, tmp_path / "gone", 12) == []


def test_an_icon_partly_under_a_panel_is_no_template():
    """2026-12-25: seven new templates were cut with a dark panel over half the icon, some of them picked first."""
    half = A.copy()
    half[16:, :26] = 12
    again = np.clip(A.astype(int) + np.random.default_rng(9).integers(-9, 9, A.shape), 0, 255).astype(np.uint8)
    assert [i is half for i in uncovered([half, again], [], A)] == [False]
    assert uncovered([half], [again], A) == []                     # the whole one is known already
    assert len(uncovered([again, A], [half], A)) == 2
    assert len(uncovered([again, half], [], None)) == 1            # no official art: the most typical icon comes first
    assert len(uncovered([half], [], A)) == 1                      # better than nothing


def test_the_name_of_a_drawn_picture_outlives_the_picture():
    """Stored readings keep its ID ("art__Axe_Crescendo__0" had no name any more once a picture from footage replaced it, 2026-12-26)."""
    from scripts.add_set_augment_templates import names_to_keep
    names = {"art__Axe_Crescendo__0": "Axe Crescendo", "Flexible__1": "Flexible", "Destiny__0@gold": "Gold Destiny", "Old__0": "Old"}
    assert names_to_keep(names, {"Flexible__1", "Destiny__0"}) == {k: v for k, v in names.items() if k != "Old__0"}
