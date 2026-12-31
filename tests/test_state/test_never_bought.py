"""A champion never bought whose readings waver towards one that was (src/state/never_bought.py)."""
import pytest

from src.state.never_bought import name_never_bought
from src.state.units import P_SURE, clean_units


def _never_bought(alt, n=24, bought=("Evelynn",), p=.66, name="Akali"):
    """n read frames with one unit on h31 read as `name`, its next guess `alt`; Evelynn bought on the first."""
    rows = [{"frame": i, "units_raw": [{"at": "h31", "name": name, "p": p, "star": 1, "items": [], "form": "K/DA",
                                        "alt": [[alt, .3]] if alt else []}]} for i in range(n)]
    return rows, [list(bought)] + [[] for _ in range(n - 1)]


def test_a_champion_never_bought_whose_next_guess_was_is_that_one():
    # v2969765358/game_00: Evelynn bought 8 times and read as Akali, never bought, in 405 readings, 363 of them with
    # Evelynn as the next guess.
    rows, bought = _never_bought("Evelynn")
    out, n = name_never_bought(rows, bought, None)
    assert n == 24 and {r["units_raw"][0]["name"] for r in out} == {"Evelynn"}
    u = out[0]["units_raw"][0]
    assert "form" not in u and u["p"] < P_SURE and u["renamed"] == "Akali"
    assert rows[0]["units_raw"][0]["name"] == "Akali"                    # the rows given are left as they were


@pytest.mark.parametrize("why, rows, bought", [
    ("the champion was bought too", *_never_bought("Evelynn", bought=("Evelynn", "Akali"))),
    ("the next guess was never bought", *_never_bought("Rakan")),
    ("the model had no other idea: a champion handed out by the game", *_never_bought(None, p=.97)),
    ("too few readings to tell", *_never_bought("Evelynn", n=8)),
    # v2949270678/game_05: faint "Akali" readings (0.17) of units behind effects; the cleaning is right to pass over
    # them, and given a bought champion's name they pushed the real one off its hex
    ("the readings are only flickers", *_never_bought("Evelynn", p=.2)),
])
def test_a_champion_never_bought_stays_when(why, rows, bought):
    out, n = name_never_bought(rows, bought, None)
    assert n == 0 and out == rows


def test_a_reading_with_its_own_bought_next_guess_takes_that_one():
    rows, bought = _never_bought("Evelynn", bought=("Evelynn", "Pyke"))
    rows[3]["units_raw"][0]["alt"] = [["Vi", .2], ["Pyke", .1]]
    rows[4]["units_raw"][0]["alt"] = [["Vi", .2]]
    out, _ = name_never_bought(rows, bought, None)
    assert [out[i]["units_raw"][0]["name"] for i in (2, 3, 4)] == ["Evelynn", "Pyke", "Evelynn"]


def test_the_cleaning_uses_it():
    rows, bought = _never_bought("Evelynn")
    out, stats = clean_units(rows, [5] * len(rows), bought=bought)
    assert {u["name"] for r in out for u in r["board"]} == {"Evelynn"} and stats["never_bought_renamed"] == 24
