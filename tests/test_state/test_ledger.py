"""The books of a game: copies he had, plus what came, less what went, are the copies on the screen."""

import pytest

from src.state.actions import sell_value
from src.state.game_data import load_game_data
from src.state.ledger import balance, course


@pytest.fixture(scope="module")
def game():
    return load_game_data("TFTSet19")


def _game_rows(shown: list[dict], stage="3.0", rnd=2.0, planning=True):
    """One row a second; shown: per row {name: star} of what stands there, None = units not in view."""
    rows, snaps = [], []
    for i, units in enumerate(shown):
        rows.append({"frame": 100.0 + 2 * i, "planning": planning, "stage": float(stage), "round_num": rnd,
                     "board": [{"name": n, "star": s} for n, s in (units or {}).items()], "bench": []})
        snaps.append(None if units is None else [(n, s, "h11") for n, s in units.items()])
    return rows, snaps


def _act(kind, row, **kw):
    return {"kind": kind, "frame": 100.0 + 2 * row, "state_frame": 98.0 + 2 * row, "confirmed": True, "stretch": 1, **kw}


def _kinds(actions):
    return [(a["kind"], a.get("name")) for a in actions]


def test_books_that_balance_are_left_alone(game):
    rows, snaps = _game_rows([{}] * 4 + [{"Jax": 1}] * 4)
    acts = [_act("buy", 4, name="Jax", cost=game.cost("Jax"))]
    assert balance(acts, rows, snaps, game, sell_value)[0] == acts


def test_a_purchase_paid_with_made_up_gold_and_never_seen_is_struck_with_that_gold(game):
    c = game.cost("Jax")
    rows, snaps = _game_rows([{}] * 4 + [{"Jax": 1}] * 8)
    acts = [_act("buy", 4, name="Jax", cost=c), _act("income", 5, gold=c), _act("buy", 5, name="Jax", cost=c)]
    out, stats = balance(acts, rows, snaps, game, sell_value)
    assert _kinds(out) == [("buy", "Jax")] and stats["struck_buy"] == 1


def test_a_sale_goes_to_the_unit_of_that_price_that_left(game):
    cost = game.cost("Jax")
    other = next(n for n in game.champions if n != "Jax" and game.cost(n) == cost)
    rows, snaps = _game_rows([{"Jax": 1, other: 1}] * 6 + [{"Jax": 1}] * 6)
    acts = [_act("sell", 6, name="Jax", star=1, value=sell_value(cost, 1))]
    out, _ = balance(acts, rows, snaps, game, sell_value)
    assert _kinds(out) == [("sell", other)]


def test_loot_sold_at_once_came_before_it_was_sold(game):
    """The sell panel names a unit he never had on the screen: it dropped in the PvE round and was sold within a second."""
    rows, snaps = _game_rows([{"Jax": 1}] * 12, rnd=7.0)
    sale = _act("sell", 6, name="Annie", star=1, value=sell_value(game.cost("Annie"), 1), source="sell_panel", check="linked")
    out, stats = balance([sale], rows, snaps, game, sell_value)
    assert _kinds(out) == [("gain", "Annie"), ("sell", "Annie")]
    assert out[0]["source"] == "loot" and out[0]["confirmed"] and out[0]["star"] == 1 and out[0]["frame"] <= sale["frame"]
    assert stats["loot"] == 1 and stats["sell_kept"] == 0


def test_outside_pve_rounds_the_unseen_arrival_stays_unexplained(game):
    rows, snaps = _game_rows([{"Jax": 1}] * 12, rnd=2.0)
    sale = _act("sell", 6, name="Annie", star=1, value=sell_value(game.cost("Annie"), 1), source="sell_panel", check="linked")
    out, _ = balance([sale], rows, snaps, game, sell_value)
    assert _kinds(out) == [("gain", "Annie"), ("sell", "Annie")] and out[0]["source"] == "ledger"


def test_course_ignores_a_screen_that_disagrees_for_a_moment():
    seen = [(1, 1, 2.0)] * 5 + [(0, 0, 0.25)] + [(1, 1, 2.0)] * 5
    assert course(seen, []) == ([1] * 11, [], [])


def test_course_corrects_what_the_screens_show_for_good():
    path, struck, made = course([(1, 1, 2.0)] * 5 + [(0, 0, 2.0)] * 5, [])
    assert path == [1] * 5 + [0] * 5 and not struck and made == [(5, -1)]


def test_a_change_the_screens_show_counts_though_the_gold_was_never_settled(game):
    rows, snaps = _game_rows([{"Jax": 1}] * 6 + [{}] * 6)
    sale = _act("sell", 6, name="Jax", star=1, value=None, check="open")
    sale["confirmed"] = False
    out, stats = balance([sale], rows, snaps, game, sell_value)
    assert _kinds(out) == [("sell", "Jax")] and out[0]["confirmed"] and out[0]["check"] == "books" and stats["by_books"] == 1


def test_a_purchase_the_shop_rules_out_goes_with_the_sale_that_paid_for_it(game):
    """Jax read as another unit of his price for a while: sold and bought back, the gold closes, no card."""
    c = game.cost("Jax")
    rows, snaps = _game_rows([{"Jax": 1}] * 12)
    acts = [_act("sell", 4, name="Jax", star=1, value=c), _act("buy", 6, name="Jax", cost=c, no_card=True)]
    out, _ = balance(acts, rows, snaps, game, sell_value)
    assert out == []


def test_a_third_copy_would_have_merged_so_the_sale_was_something_else(game):
    # v2949346794/game_09 63714: a unit was sold for 1 mid-fight, the panel's guess was Gnar, whose two copies both stayed
    snaps = [[("Gnar", 1, "h11"), ("Gnar", 1, "s0")]] * 12
    rows, _ = _game_rows([{"Gnar": 1}] * 12)
    sale = _act("sell", 6, name="Gnar", star=1, value=sell_value(game.cost("Gnar"), 1), source="sell_panel", check="linked")
    out, stats = balance([sale], rows, snaps, game, sell_value)
    assert _kinds(out) == [("sell", None)] and out[0]["value"] == sale["value"] and stats["sell_misnamed"] == 1


def test_what_he_bought_before_the_first_screen_is_what_it_shows():
    # LTMieHzCBSw/game_04 22193: two Zoes bought in stage 1, before his units were ever read; the first screen shows two
    assert course([None, None, None] + [(2, 2, 2.0)] * 5, [(0, 1, 12.0), (1, 1, 12.0)]) == ([1, 2, 2, 2, 2, 2, 2, 2], [], [])
    assert course([(1, 1, 2.0)] * 5, []) == ([1] * 5, [], [])


def test_a_nameless_sale_is_the_unit_that_left(game):
    # v2950395716/game_00 2478: sold for 1 in a fight, the panel tells no name; on the next screen one Elise is gone
    rows, snaps = _game_rows([{"Jax": 1, "Elise": 1}] * 6 + [None] * 6 + [{"Jax": 1}] * 6)
    v = sell_value(game.cost("Elise"), 1)
    out, stats = balance([_act("sell", 9, name=None, star=None, value=v, source="sell_panel", check="linked")], rows, snaps, game, sell_value)
    assert _kinds(out) == [("sell", "Elise")] and stats["sell_named"] == 1
