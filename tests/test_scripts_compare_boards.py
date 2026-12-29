"""The page on which Hamza says which of two boards is more like a third (scripts/compare_boards.py)."""
import numpy as np
import pytest

from scripts.compare_boards import agreement, board_after, pick, shown
from src.state.game_data import load_game_data


@pytest.fixture(scope="module")
def game():
    return load_game_data("TFTSet19")


def b(*names, star=1):
    return [{"name": n, "star": star, "items": []} for n in names]


def test_a_played_board_is_the_start_plus_its_changes():
    before = {"board": {("Vi", 1): 2, ("Jinx", 2): 1}, "items": {("Red Buff", "Jinx"): 1, ("Giant Slayer", "Zac"): 1}}
    got = board_after(before, {"board": {("-", "Vi", 1): 2, ("+", "Vi", 2): 1}, "items": {("+", "Last Whisper", "Vi"): 1, ("-", "Red Buff", "Jinx"): 1}})
    assert sorted((u["name"], u["star"], tuple(u["items"])) for u in got) == [("Jinx", 2, ()), ("Vi", 2, ("Last Whisper",))]      # Zac is on the bench: his item isn't shown


def test_items_go_to_the_best_copy_and_three_at_most():
    before = {"board": {("Vi", 1): 1, ("Vi", 2): 1}, "items": {(i, "Vi"): 1 for i in ("a", "b", "c", "d")}}
    got = {u["star"]: len(u["items"]) for u in board_after(before, {"board": {}, "items": {}})}
    assert got == {2: 3, 1: 1}


def rounds(rng):
    names = [n for n in load_game_data("TFTSet19").unit_vocab() if not n.startswith(("_", "<"))][:24]
    out = []
    for g in range(30):
        for r in range(4):
            real = list(rng.choice(names, 6, replace=False))
            plays = [b(*[n if rng.random() > .3 else str(rng.choice(names)) for n in real], star=int(rng.integers(1, 3))) for _ in range(12)]
            out.append({"game": f"g{g}", "round": (3, r + 1), "level": 6, "real": [{**u, "star": int(rng.integers(1, 3))} for u in b(*real)], "plays": plays})
    return out


def test_sets_are_half_random_half_disputed_and_never_trivial(game):
    from src.models.next_action.board_space import exact_distance, paired_distance
    got = pick(rounds(np.random.default_rng(0)), game, n=24, seed=1)
    assert [sum(s["why"] == w for s in got) for w in ("random", "disputed")] == [12, 12]
    assert {s["from"] for s in got} == {"same round", "other games"}
    for s in got:
        k = [exact_distance(x, y) for x, y in ((s["A"], s["B"]), (s["A"], s["C"]), (s["B"], s["C"]))]
        assert min(k) > 0                                                                    # three different boards
        if s["why"] == "disputed":
            e, p = (d(s["A"], s["B"], game) - d(s["A"], s["C"], game) for d in (exact_distance, paired_distance))
            assert e * p < 0
    assert max(np.unique([s["game"] for s in got], return_counts=True)[1]) <= 3
    assert got == pick(rounds(np.random.default_rng(0)), game, n=24, seed=1)


def test_some_are_shown_twice_with_the_sides_turned():
    sets = [{"id": i, "A": [i], "B": ["b"], "C": ["c"]} for i in range(60)]
    s = shown(sets, twice=10, seed=0)
    assert len(s) == 70 and len({x["set"] for x in s}) == 60
    again = [i for i in range(60) if sum(x["set"] == i for x in s) == 2]
    assert len(again) == 10 and all(len({x["turned"] for x in s if x["set"] == i}) == 2 for i in again)
    at = [[k for k, x in enumerate(s) if x["set"] == i] for i in again]
    assert min(q - p for p, q in at) >= 10                                                   # not straight after one another
    assert 20 < sum(x["turned"] for x in s) < 50


def test_agreement_counts_clear_differences_only():
    d = {0: (.1, .5), 1: (.5, .1), 2: (.3, .31), 3: (.2, .2), 4: (.1, .9)}                    # set -> distance of B and C from A
    answers = {0: ["B"], 1: ["B"], 2: ["C"], 3: ["C"], 4: ["?"]}
    got = agreement(answers, d, clear=.05)
    assert (got["right"], got["of"], got["unclear"]) == (1, 2, 2)                            # can't tell: no answer to compare with
    assert agreement({0: ["B", "C"]}, d)["of"] == 0                                          # answered both ways: no answer
