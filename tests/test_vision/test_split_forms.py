"""Two looks of one champion as two labels (Set 19's Akalis, Hamza, 2026-12-24): the unit model tells them apart, the
shop and everything that follows a unit know one name, and her traits are those of the one he has."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))         # the stand-in models of the tests beside this one

from scripts.train_unit_classifier import training_labels
from src.state.game_data import load_game_data, split_form
from src.state.tokens import INT_FIELDS, TokenEncoder
from src.state.units import clean_units
from src.vision.bench import BenchSlots
from src.vision.unit_reader import align_slots
from test_bench_slots import _frame, _reader
from test_grown_units import frame_with

KDA, TD = "Akali (K/DA)", "Akali (True Damage)"


@pytest.fixture(scope="module")
def game():
    return load_game_data("TFTSet19")


def test_her_two_looks_are_labels_but_one_unit(game):
    assert {KDA, TD} <= set(game.label_names) and "Akali" not in game.label_names
    assert "Akali" in game.unit_names and TD not in game.unit_names and TD not in game.unit_vocab()
    assert set(game.label_names) - {KDA, TD} == set(game.unit_names) - {"Akali"}
    assert game.cost(TD) == game.cost("Akali") == 5


def test_luxes_nine_looks_stay_one_label():
    old = load_game_data("TFTSet18")
    assert old.label_names == old.unit_names and old.forms == {}


def test_a_label_is_a_name_and_a_form():
    assert split_form(TD) == ("Akali", TD) and split_form("Lee Sin") == ("Lee Sin", None)


def test_traits_are_those_of_the_one_on_the_board(game):
    def traits(form):
        u = {"name": "Akali", "items": [], **({"form": form} if form else {})}
        return game.trait_counts(["Akali"], [u])
    assert traits(TD) == {"True Damage": 1, "Freestyle": 1} and traits(KDA) == {"K/DA": 1}


def test_an_emblem_of_a_trait_she_has_adds_nothing(game):
    u = {"name": "Akali", "items": ["True Damage Emblem"], "form": TD}
    assert game.trait_counts(["Akali"], [u])["True Damage"] == 1


def test_token_traits(game):
    enc = TokenEncoder(game)
    _, floats, _ = enc.encode({"board": [{"name": "Akali", "star": 1, "items": [], "hex": [0, 1], "p": 1.0, "form": TD}]})
    on = {t for t in enc.traits if floats[0][enc.float_fields.index(f"trait_{t}")]}
    assert on == {"True Damage", "Freestyle"}


class Model:
    classes = [KDA, TD, "Lulu", "_none", "_unknown"]

    def __init__(self, p):
        self.p = np.array(p, np.float32)

    def probabilities(self, crops):
        return np.tile(self.p, (len(crops), 1))


def test_reader_gives_name_and_form(monkeypatch):
    from src.vision.unit_reader import UnitReader
    u, = [x for x in UnitReader(Model([.1, .7, .15, .03, .02])).read(frame_with((997, 340))) if x["at"] == "h04"]
    assert (u["name"], u["form"]) == ("Akali", TD)
    assert u["p"] == 0.8                                      # sure it is Akali, whichever of the two
    assert u["alt"] == [["Lulu", 0.15], ["_none", 0.03]]      # her other look is no other unit
    u, = [x for x in UnitReader(Model([.1, .05, .8, .03, .02])).read(frame_with((997, 340))) if x["at"] == "h04"]
    assert u["name"] == "Lulu" and "form" not in u and u["alt"][0] == ["Akali", 0.15]


class SlotModel:
    classes = [TD, "Vi", "Component Anvil", "Artifact Anvil", "_none", "_unknown"]       # by colour, as ColourModel

    def probabilities(self, crops):
        from test_bench_slots import ColourModel
        return ColourModel().probabilities(crops)


def test_bench_slots_know_the_plain_name():
    frame, r = _frame(["Ashe", "_none", "Vi"] + ["_none"] * 6), _reader()      # Ashe's colour is her place in the list
    r.slot_classifier = SlotModel()
    assert r.read_slots(frame)[0] == ["Akali", 0.9]
    assert align_slots([frame], {0: "Akali", 2: "Vi"}, BenchSlots(), SlotModel(), [0]) == (0, 1.0)


def test_one_game_has_one_of_them(game):
    """Never both in one game: one misread look doesn't change her traits for a while."""
    def row(i, form, p):
        return {"frame": 2 * i, "units_raw": [{"at": "h01", "name": "Akali", "p": p, "star": 1, "items": [], "form": form}]}
    rows = [row(0, TD, .9), row(1, KDA, .6), row(2, TD, .9), {"frame": 6}]
    out, _ = clean_units(rows, [6] * 4, game, [(4, 1)] * 4)
    assert [[(u["name"], u["form"]) for u in o["board"]] for o in out] == [[("Akali", TD)]] * 4      # also carried on


def test_older_readings_have_no_form(game):
    out, _ = clean_units([{"frame": 0, "units_raw": [{"at": "h01", "name": "Akali", "p": .9, "star": 1, "items": []}]}], [6], game, [(4, 1)])
    assert out[0]["board"][0]["name"] == "Akali" and "form" not in out[0]["board"][0]


def test_plain_akali_is_no_class_of_its_own(game, capsys):
    got = training_labels({"a.jpg": "Akali", "b.jpg": TD, "c.jpg": "Lulu"}, {}, {}, None, game)
    assert got == {"b.jpg": TD, "c.jpg": "Lulu"} and "Akali" in capsys.readouterr().out
