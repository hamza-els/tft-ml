"""Where everything ends up before the next reroll: examples from his rounds, and moves from a plan (src/models/next_action/plan.py)."""
import numpy as np
import pytest

from src.models.next_action.examples import Encoder
from src.models.next_action.inputs import GROUPS, Know
from src.models.next_action.plan import BENCH, BOARD, GONE, LEFT, Tracked, carry_out, look, stretches
from src.models.next_action.simulator import World
from src.state.game_data import load_game_data


@pytest.fixture(scope="module")
def game():
    return load_game_data("TFTSet19")


@pytest.fixture(scope="module")
def enc(game):
    return Encoder(game, clock=False, groups=GROUPS, know=Know([], game))


def unit(name, star=1, items=(), **at):
    return {"name": name, "star": star, "items": list(items), "p": 0.95, **at}


def start(cards=(), **kw):
    cards = [*cards, *[None] * 5][:5]
    return {"frame": 1, "stage": 3, "round_num": 2, "gold": 20, "hp": 80, "level": 3, "xp_current": 0, "xp_needed": 6, "streak": 2, "other_hp": [],
            "free_rerolls": 0, "augments": [], "item_in_hand": None, "bench_items": [], "board": [], "bench": [],
            "shop_slots": [c and c[0] for c in cards], "shop_prices": [c and c[1] for c in cards], **kw}


def his(row, *keys, world=None):
    return {"start": row, "world": world or World(), "steps": [{"key": k, "frame": i, "shop": 0} for i, k in enumerate(keys)]}


def fate(example, group, name, game):
    """The marked place of the first token of the group with this name."""
    vocab = {n: i for i, n in enumerate(game.unit_vocab())}
    return next(int(p) for t, p in zip(example["tok"], example["place"]) if t[0] == group and t[1] == vocab[name])


def test_every_unit_and_card_is_marked_with_where_it_ends_up(game, enc):
    row = start([("Vi", 5), ("Jax", 2)], board=[unit("Ekko")], bench=[unit("Swain")])
    (s,) = stretches(his(row, ("buy", "Vi"), ("to_board", "Vi", 1), ("sell", "Swain", 1), ("to_bench", "Ekko", 1)), enc, game)
    e = s["examples"][0]
    assert [fate(e, g, n, game) for g, n in ((1, "Ekko"), (2, "Swain"), (3, "Vi"), (3, "Jax"))] == [BENCH, GONE, BOARD, LEFT]
    assert e["finish"] == 0 and e["xp"] == 0
    after = s["examples"][1]                                        # Vi bought: now a unit on the bench, that goes to the board
    assert fate(after, 2, "Vi", game) == BOARD and len(s["examples"]) == 5
    assert all(p in (-1, t[0]) for t, p in zip(s["examples"][-1]["tok"], s["examples"][-1]["place"]) if t[0] < 3)       # at the end all stays


def test_a_stretch_ends_at_the_reroll_and_the_next_begins_with_the_new_shop(game, enc):
    world = World(shops=[None, [("Jax", 2), None, None, None, None]])
    a, b = stretches(his(start([("Vi", 5)]), ("buy_xp",), ("buy_xp",), ("reroll",), ("buy", "Jax"), world=world), enc, game)
    assert [e["xp"] for e in a["examples"]] == [2, 1, 0] and {e["finish"] for e in a["examples"]} == {1}
    assert a["end"]["gold"] == 12 and b["start"].row["shop_slots"][0] == "Jax" and b["start"].row["gold"] == 10
    assert fate(b["examples"][0], 3, "Jax", game) == BENCH and b["finish"] == ("end",)


def test_three_that_merge_end_where_the_merged_one_stands(game, enc):
    row = start([("Vi", 1)], board=[unit("Vi")], bench=[unit("Vi")])
    e = stretches(his(row, ("buy", "Vi")), enc, game)[0]["examples"][0]
    assert [fate(e, g, "Vi", game) for g in (1, 2, 3)] == [BOARD] * 3


def test_items_are_marked_with_the_unit_that_gets_them(game, enc):
    row = start([("Vi", 5)], board=[unit("Ekko")], bench_items=["Chain Vest", "Recurve Bow"])
    e = stretches(his(row, ("buy", "Vi"), ("equip", "Recurve Bow", "Vi")), enc, game)[0]["examples"][0]
    assert e["to"].tolist() == [0, 2]                               # the vest stays; the bow goes on the 2nd of (Ekko, Vi)


def test_the_card_he_picks_is_how_the_stretch_ends(game, enc):
    a, b = stretches(his(start(), ("pick", "Recurve Bow"), world=World(choices=[["Chain Vest", "Recurve Bow"]])), enc, game)
    e = a["examples"][0]
    assert e["tok"][e["finish"] - 2][0] == 6 and e["finish"] == 3 and a["finish"] == ("pick", "Recurve Bow")
    assert b["start"].row["bench_items"] == ["Recurve Bow"]


def _plan(seen, places=None, to=None, xp=0, finish=0):
    """A model's answer that is sure of these places ({token: place}); everything else stays."""
    n = len(seen["tok"])
    place = np.full((n, 4), -9.0)
    for i, t in enumerate(seen["tok"]):
        place[i, (places or {}).get(i, {1: BOARD, 2: BENCH, 3: LEFT}.get(int(t[0]), 0))] = 0
    items = np.full((len(seen["pair"]), 1 + seen["pair"].shape[1]), -9.0)
    for i in range(len(items)):
        items[i, (to or {}).get(i, 0)] = 0
    chances = np.full(21, -9.0)
    chances[xp] = 0
    end = np.full(2 + n, -9.0)
    end[finish] = 0
    return {"place": place, "to": items, "xp": chances, "finish": end}


def test_a_plan_is_carried_out_in_an_order_that_works(game, enc):
    """Full board, no gold: the sale pays the card, the old unit makes room for the new one, the item goes on it."""
    r = Tracked(start([("Vi", 5)], gold=4, level=1, board=[unit("Ekko")], bench=[unit("Swain", 2)], bench_items=["Recurve Bow"]), game, World())
    seen = look(r, enc, [])
    keys = carry_out(r, seen, _plan(seen, {0: BENCH, 1: GONE, 2: BOARD}, {0: 3}))
    assert [u["name"] for u in r.row["board"]] == ["Vi"] and [u["name"] for u in r.row["bench"]] == ["Ekko"]
    assert r.row["board"][0]["items"] == ["Recurve Bow"] and len(keys) == 5 and not r.over_full


def test_what_a_plan_asks_too_much_is_left_out(game, enc):
    r = Tracked(start([("Vi", 5), ("Jax", 2)], gold=5, level=1, board=[unit("Ekko")]), game, World())
    seen = look(r, enc, [])
    plan = _plan(seen, {1: BOARD, 2: BENCH})
    plan["place"][2, LEFT] = -1                                     # less sure of Jax than of Vi
    carry_out(r, seen, plan)
    assert [u["name"] for u in r.row["bench"]] == ["Vi"] and [u["name"] for u in r.row["board"]] == ["Ekko"] and not r.over_full


def test_as_much_xp_as_he_can_pay(game, enc):
    r = Tracked(start(gold=9), game, World())
    seen = look(r, enc, [])
    assert carry_out(r, seen, _plan(seen, xp=4)) == [("buy_xp",)] * 2
