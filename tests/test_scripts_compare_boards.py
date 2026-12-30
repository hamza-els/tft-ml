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


def differences(a, b, traits=((), ())):
    """The page's own function, run by node."""
    import json
    import re
    import shutil
    import subprocess
    from pathlib import Path
    if not shutil.which("node"):
        pytest.skip("no node")
    page = next(p / "scripts/compare_boards.html" for p in Path(__file__).resolve().parents if (p / "scripts/compare_boards.html").exists()).read_text(encoding="utf-8")
    code = re.search(r"/\*DIFF\*/(.*?)/\*END\*/", page, re.S).group(1)
    boards = [{"units": u, "traits": list(t)} for u, t in zip((a, b), traits)]
    out = subprocess.run(["node", "-e", f"{code};console.log(JSON.stringify(diff({json.dumps(boards[0])},{json.dumps(boards[1])})))"], capture_output=True, encoding="utf-8", check=True)
    return json.loads(out.stdout)


def u(name, star=1, *items):
    return {"name": name, "star": star, "items": list(items)}


def test_the_page_lists_gone_new_and_changed_units():
    d = differences([u("Vi", 2), u("Jinx", 1, "Red Buff"), u("Zac")], [u("Vi", 2), u("Jinx", 2, "Last Whisper"), u("Ekko")])
    assert [x["name"] for x in d["gone"]] == ["Zac"] and [x["name"] for x in d["new"]] == ["Ekko"]
    assert [(c["unit"]["name"], c["from"], c["unit"]["star"], c["less"], c["more"]) for c in d["changed"]] == [("Jinx", 1, 2, ["Red Buff"], ["Last Whisper"])]
    assert d["same"] == [0]                                                                  # Vi's place on the second board


def test_the_page_pairs_equal_copies_first():
    d = differences([u("Vi", 1), u("Vi", 2, "Red Buff")], [u("Vi", 2, "Red Buff")])
    assert [x["star"] for x in d["gone"]] == [1] and d["changed"] == [] and d["new"] == []


def test_the_page_counts_an_item_held_twice():
    d = differences([u("Vi", 1, "Red Buff", "Red Buff")], [u("Vi", 1, "Red Buff")])
    assert d["changed"][0]["less"] == ["Red Buff"] and d["changed"][0]["more"] == []


def test_the_page_lists_trait_changes():
    d = differences([u("Vi")], [u("Vi")], (["4 Rock", "2 Renegade"], ["2 Rock", "3 Beach Pop"]))
    assert sorted(d["traits"]) == ["Beach Pop 0 → 3", "Renegade 2 → 0", "Rock 4 → 2"]
