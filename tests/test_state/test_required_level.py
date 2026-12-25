"""Champions that can't be there below a level (Hamza, 2026-12-25: "you can't have a unit on your board if the level requirement is not met yet")."""
import pytest

from src.state.game_data import load_game_data
from src.state.required_level import too_early, without_too_early
from src.state.trait_fit import TraitFit
from src.state.units import clean_units


@pytest.fixture(scope="module")
def fit():
    return TraitFit(load_game_data("TFTSet19"))


def u(name, p=0.95, alt=()):
    return {"at": f"h{name}", "name": name, "p": p, "alt": [list(a) for a in alt], "star": 1, "items": []}


def panel(fit, names):
    return {"traits": fit.counts([u(n) for n in names]), "more": 0, "unread": 0}


def test_the_set_knows_its_required_levels(fit):
    levels = fit.game.required_level
    assert levels == {**dict.fromkeys(["Alistar", "Alune", "Jinx", "Kayle", "Pyke", "Vayne", "Yasuo", "Zac"], 7),
                      "Vladimir": 8, "Rakan": 8, "Smeech": 9, "Sona": 10}
    assert load_game_data("TFTSet18").required_level == {}


def test_too_early_is_below_the_highest_level_reached(fit):
    early = too_early([None, 6, 7, None, 6, 9], fit.game)
    assert early[0] == frozenset()                               # level never read yet: nothing is said
    assert {"Yasuo", "Vladimir", "Smeech", "Sona"} <= early[1]
    assert "Yasuo" not in early[2] and "Vladimir" in early[2]
    assert early[3] == early[4] == early[2]                      # a level is never lost again
    assert early[5] == {"Sona"}


def test_a_reading_too_early_takes_the_next_guess(fit):
    row = {"frame": 1, "units_raw": [u("Zac", 0.6, [("Yasuo", 0.2), ("Taric", 0.15)]), u("Smeech", 0.3, [("Nasus", 0.03)]), u("Lulu")],
           "bench_raw": [u("Vayne", 0.9)], "bench_slots": [["Zac", 0.8], None, ["Lulu", 0.9], ["_none", 1.0]]}
    got = without_too_early([row], [6], fit.game)[0]
    assert [x["name"] for x in got["units_raw"]] == ["Taric", "_unknown", "Lulu"]
    assert got["units_raw"][0]["p"] == 0.15 and got["units_raw"][0]["renamed"] == "Zac"
    assert not any(a[0] in ("Zac", "Yasuo") for x in got["units_raw"] for a in x["alt"])
    assert got["bench_raw"][0]["name"] == "_unknown"
    assert got["bench_slots"] == [["_unknown", 0.8], None, ["Lulu", 0.9], ["_none", 1.0]]
    assert row["units_raw"][0]["name"] == "Zac"                  # the stored reading stays as it was
    assert without_too_early([row], [9], fit.game)[0] is row


def test_covered_readings_without_a_name_pass(fit):
    row = {"frame": 1, "units_raw": [{"at": "h00", "covered": True}]}
    assert without_too_early([row], [5], fit.game)[0]["units_raw"] == row["units_raw"]


def test_the_panel_never_names_a_champion_too_early(fit):
    """Taric and Zac have the same traits: below level 7 it can only be Taric."""
    units, shown = [u("Lucian"), u("Jhin", 0.4)], panel(fit, ["Lucian", "Taric"])
    assert fit.fit(units, shown).status == "ambiguous"
    got = fit.fit(units, shown, barred=frozenset({"Zac"}))
    assert got.status == "changed" and got.names == ["Lucian", "Taric"]


def test_cleaning_keeps_the_required_level(fit):
    board = [{**u("Lucian"), "at": "h00"}, {**u("Zac", 0.9), "at": "h01"}]
    rows = [{"frame": i, "units_raw": board, "traits_raw": panel(fit, ["Lucian", "Taric"])} for i in range(4)]
    names = lambda level: {x["name"] for o in clean_units(rows, [level] * 4, fit.game, [(4, 1)] * 4)[0] for x in o["board"]}
    assert names(6) == {"Lucian", "Taric"}
    assert names(7) == {"Lucian", "Zac"}
