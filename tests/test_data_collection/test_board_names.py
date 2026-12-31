"""Kept pictures named by the cleaned board, the most needed first (src/data_collection/board_names.py)."""
from src.data_collection.board_names import choose, name_at


def test_the_cleaned_board_names_the_spot():
    row = {"board": [{"name": "Vi", "hex": [0, 3]}, {"name": "Akali", "form": "Akali (K/DA)", "hex": [1, 1]}, {"name": "Akali", "hex": [2, 2]}, {"name": "_unknown", "hex": [3, 0]}],
           "bench": [{"name": "Jax", "slot": 4}]}
    assert [name_at(row, at) for at in ("h03", "s4", "h11", "h00", "h22", "h30")] == ["Vi", "Jax", "Akali (K/DA)", None, None, None]


def waiting(name, games, each):
    return {f"v__game_{g:02}__f{i:06}__h0{i % 7}.jpg": {"name": name, "p": 0.2} for g in range(games) for i in range(each)}


def test_a_page_is_spread_over_games():
    got = choose(waiting("Vi", 10, 20), {"Vi": 30})
    games = [f.split("__")[1] for f in got]
    assert len(got) == 30 and max(games.count(g) for g in games) == 3


def test_only_champions_that_are_asked_for():
    assert choose(waiting("Vi", 3, 2) | {"v__game_09__f000001__h01.jpg": {"name": "Jax", "p": 0.2}}, {"Jax": 5}) == ["v__game_09__f000001__h01.jpg"]
