"""The trait panel read from real Set 19 panels (contents read by eye, 2026-12-23)."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.vision.trait_panel import TraitPanel, X0, Y0

FIX = Path(__file__).parents[1] / "fixtures" / "trait_panel"
SET19 = Path(__file__).parents[2] / "assets" / "templates" / "trait_panel_set19"


@pytest.fixture(scope="module")
def panel():
    return TraitPanel(SET19)


def frame(name):
    """The panel put back in its place on an otherwise black frame."""
    crop = cv2.imread(str(FIX / f"{name}.png"), 0)
    out = np.zeros((1080, 1920), np.uint8)
    out[Y0:Y0 + crop.shape[0], X0:X0 + crop.shape[1]] = crop
    return out


PANELS = {
    "p0": ({"Jazz": 3, "Choreographer": 2, "Frontman": 2, "Slayer": 2, "Arcanist": 1, "Encore": 1, "Hitmaker": 1, "Beach Pop": 1, "Ionic Spark": 1}, 3),
    "p1": ({"Frontman": 3, "K/DA": 3, "Heartsteel": 2, "Illbeats": 2, "Jazz": 2, "Bodyguard": 2, "Encore": 2, "Choreographer": 1, "Hitmaker": 1}, 2),
    "p2": ({"Synthwave": 1, "K/DA": 5, "Choreographer": 2, "Illbeats": 2, "Jazz": 2, "Bodyguard": 2, "Encore": 2, "Frontman": 2, "Heartsteel": 1}, 2),
    "p3": ({"Slayer": 6, "Emo": 1, "Heartsteel": 2, "Choreographer": 1, "Classical": 1, "Collab": 1, "Ionic Spark": 1, "Pentakill": 1, "Rock": 1}, 0),
    "p4": ({"Ionic Spark": 7, "Emo": 1, "Arcanist": 1, "Bodyguard": 1, "Frontman": 1, "Hitmaker": 1, "Juggernaut": 1, "Slayer": 1, "Swiftstriker": 1}, 1),
    "p5": ({"Pentakill": 7, "Heartsteel": 3, "Swiftstriker": 2, "Bodyguard": 2, "Juggernaut": 2, "Slayer": 2, "Rock": 2, "Choreographer": 1}, 0),
    "p6": ({"Composer": 1, "Country": 1, "Prodigy": 3, "Juggernaut": 3, "Heartsteel": 1, "Manager": 1, "Beach Pop": 1, "Collab": 1, "K/DA": 1}, 1),
    "p7": ({"EDM": 2, "Disco": 1, "Goth": 1, "Producer": 1, "Record Mogul": 1, "Jazz": 3, "Swiftstriker": 3, "K/DA": 3, "Manager": 2}, 5),
    # 2026-12-26: K/DA counts stars, so it goes past 7; Hype Man and Freestyle
    "p8": ({"Rising Star": 1, "K/DA": 9, "Prodigy": 2, "Juggernaut": 2, "Bodyguard": 1, "Encore": 1, "Renegade": 1, "True Damage": 1}, 0),
    "p9": ({"Superstar": 1, "K/DA": 11, "Prodigy": 2, "Juggernaut": 2, "Bodyguard": 1, "Encore": 1, "Renegade": 1, "True Damage": 1}, 0),
    "p10": ({"Superstar": 1, "K/DA": 13, "Prodigy": 2, "Juggernaut": 2, "Bodyguard": 1, "Encore": 1, "Renegade": 1, "Trickshot": 1, "True Damage": 1}, 0),
    "p11": ({"Hyperpop": 5, "Hype Man": 1, "Arcanist": 2, "Frontman": 2, "Choreographer": 1, "Hitmaker": 1, "Swiftstriker": 1, "Rock": 1}, 0),
    "p12": ({"True Damage": 5, "Emo": 1, "Freestyle": 1, "Hitmaker": 2, "Slayer": 2, "Heartsteel": 1, "Bodyguard": 1, "Juggernaut": 1, "Prodigy": 1}, 0),
    "p13": ({"Rising Star": 1, "K/DA": 12, "Prodigy": 2, "Bodyguard": 2, "Juggernaut": 2, "Encore": 1, "Manager": 1, "Collab": 1, "True Damage": 1}, 0),
    # 2026-12-28: v2966342014/game_10, where the whole left side sits 4 px further left
    "p14": ({"Juggernaut": 4, "Beach Pop": 3, "Trickshot": 2, "Arcanist": 2, "Pentakill": 2, "Rock": 2, "Collab": 1, "Ionic Spark": 1}, 0),
}


@pytest.mark.parametrize("name", PANELS)
def test_counts_of_active_and_inactive_traits_and_how_many_are_not_shown(panel, name):
    traits, more = PANELS[name]
    assert panel.read(frame(name)) == {"traits": traits, "more": more, "unread": 0}


@pytest.mark.parametrize("digit", (4, 5))
def test_a_count_without_a_picture_is_unread_not_the_nearest_one(panel, digit):
    """There is no picture of 14 or 15; made up from 13's "1" and the known digit they are 0.83-0.85 like 13."""
    z = np.load(SET19 / "templates.npz")
    known, made = z["on"][list(z["on_n"]).index(digit)], z["on"][list(z["on_n"]).index(13)].copy()
    ink = np.flatnonzero(known.max(0) > 60)
    made[:, 10:] = 0
    glyph = known[:, ink[0] - 1:ink[-1] + 2]
    for x in range(11, 31 - glyph.shape[1]):
        one = made.copy()
        one[:, x:x + glyph.shape[1]] = glyph
        assert panel._count(one, "on") is None


def test_a_colour_frame_reads_the_same(panel):
    assert panel.read(cv2.cvtColor(frame("p0"), cv2.COLOR_GRAY2BGR)) == panel.read(frame("p0"))


def test_a_second_item_column_moves_the_panel(panel):
    assert panel.read(frame("shifted")) == {
        "traits": {"Pentakill": 4, "Heartsteel": 2, "Swiftstriker": 2, "Bodyguard": 2, "Juggernaut": 2, "Rock": 2, "Arcanist": 1, "Choreographer": 1, "Slayer": 1},
        "more": 2, "unread": 0}


def test_rows_under_a_tooltip_are_counted_as_unread(panel):
    assert panel.read(frame("tooltip")) == {"traits": {"Classical": 4, "Jazz": 3, "R&B": 1, "Heartsteel": 1}, "more": 1, "unread": 5}


def test_no_panel_reads_nothing(panel):
    assert panel.read(np.zeros((1080, 1920), np.uint8)) is None


def test_a_set_without_templates_has_no_reader(tmp_path):
    assert not TraitPanel.available(tmp_path)
