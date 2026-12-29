"""The extra inputs of the next-action model (src/models/next_action/inputs.py)."""
import math

import numpy as np
import pytest

from src.models.next_action.examples import CAND, Encoder
from src.models.next_action.free_run import play
from src.models.next_action.inputs import GROUPS, Know, with_history
from src.models.next_action.replay import his_rounds
from src.models.next_action.simulator import Round, World
from src.models.next_action.windows import decisions
from src.state.game_data import load_game_data


@pytest.fixture(scope="module")
def game():
    return load_game_data("TFTSet19")


def unit(name, star=1, items=(), **at):
    return {"name": name, "star": star, "items": list(items), "p": 0.95, **at}


def row(frame=1, **kw):
    return {"frame": frame, "stage": 3, "round_num": 2, "gold": 46, "hp": 80, "level": 6, "xp_current": 4, "xp_needed": 36, "streak": 3, "other_hp": [90, 70],
            "planning": True, "home_board": True, "timer_fill": 0.5, "free_rerolls": 0, "augments": [], "item_in_hand": None, "bench_items": [],
            "shop_slots": ["Zac", None, "Vi", "Vi", "Jinx"], "shop_prices": [1, None, 2, 2, 4], "board": [], "bench": [], **kw}


def shops(names, n):
    return [{"start": {"level": 6}, "steps": [], "world": World(shops=[None] + [[(x, 1) for x in names]] * n), "game": "a/game_00", "last": {"board": []}}]


@pytest.fixture(scope="module")
def know(game):
    """Game a always has Vi beside Jax with a Red Buff on Jax, game b Vi beside Zac."""
    rs = [{"start": {"level": 6}, "steps": [], "world": World(shops=[None, [("Vi", 2), ("Jax", 2), ("Zac", 1), ("Vi", 2), ("Jax", 2)]]), "game": g,
           "last": {"board": b}} for g, b, n in (("a/game_00", [unit("Vi"), unit("Jax", 1, ["Red Buff"])], 30), ("b/game_00", [unit("Vi"), unit("Zac")], 30),
                                                ("c/game_00", [unit("Jinx"), unit("Lulu", 1, ["Giant Slayer"])], 60)) for _ in range(n)]
    return Know(rs, game)


def view(g19, know, groups=GROUPS, keys=(("reroll",), ("buy_xp",), ("end",)), before=(), **kw):
    enc = Encoder(g19, clock=False, groups=groups, know=know)
    e = enc.view(row(**kw), list(keys), list(before))
    return dict(zip(enc.STATE, e["state"].tolist())), [dict(zip(enc.CAND, c.tolist())) for c in e["cand"]]


def test_without_groups_the_input_is_as_it_was(game):
    old = Encoder(game, clock=False)
    assert old.CAND == CAND and len(old.view(row(), [("end",)], [])["state"]) == len(Encoder.STATE)


def test_groups_left_out_are_zero_and_the_size_stays(game, know):
    full, none = (Encoder(game, clock=False, groups=g, know=know) for g in (GROUPS, ()))
    assert full.STATE == none.STATE and full.CAND == none.CAND
    a, b = (enc.view(row(board=[unit("Vi")]), [("sell", "Vi", 1), ("reroll",)], []) for enc in (full, none))
    n, m = len(Encoder.STATE), len(CAND)
    assert not b["state"][n:].any() and not b["cand"][:, m:].any()
    assert a["state"][n:].any() and a["cand"][:, m:].any() and np.array_equal(a["state"][:n], b["state"][:n]) and np.array_equal(a["cand"][:, :m], b["cand"][:, :m])
    for g in GROUPS:                                                       # masking the full input = asking for the group alone
        one = Encoder(game, clock=False, groups=(g,), know=know).view(row(board=[unit("Vi")]), [("sell", "Vi", 1), ("reroll",)], [])
        cut = full.only({k: a[k].copy() for k in ("state", "cand")}, (g,))
        assert np.array_equal(cut["state"], one["state"]) and np.array_equal(cut["cand"], one["cand"])


# income and leveling

def test_income_of_the_next_round(game, know):
    s, _ = view(game, know)
    assert s["income"] * 15 == pytest.approx(5 + 4 + 1)                     # 46 gold, streak 3
    assert view(game, know, round_num=4)[0]["income"] == 0                 # nothing comes after the carousel
    assert view(game, know, round_num=7)[0]["income"] * 15 == pytest.approx(10)      # 4-1 follows


def test_each_action_knows_the_income_after_it(game, know):
    jax4 = next(n for n in game.champion_names if game.cost(n) == 4)
    _, c = view(game, know, keys=[("sell", jax4, 1), ("buy_xp",), ("reroll",), ("end",)], bench=[unit(jax4)])
    assert c[0]["sell_value"] * 20 == pytest.approx(4) and c[0]["income_after"] * 15 == pytest.approx(11) and c[0]["income_change"] * 5 == pytest.approx(1)
    assert c[1]["income_change"] == 0 and c[1]["to_next_after"] * 10 == pytest.approx(8)            # 42 gold: 8 to 50
    assert c[2]["to_next_after"] * 10 == pytest.approx(6) and c[3]["to_next_after"] * 10 == pytest.approx(4)
    _, c = view(game, know, keys=[("reroll",)], gold=50)
    assert c[0]["income_change"] * 5 == pytest.approx(-1)
    _, c = view(game, know, keys=[("reroll",)], gold=50, free_rerolls=1)
    assert c[0]["income_change"] == 0


def test_what_the_next_level_costs(game, know):
    s, _ = view(game, know)
    assert s["level_gold"] * 80 == pytest.approx(32) and s["level_free"] == 0                     # 32 XP: 8 buys
    s, _ = view(game, know, xp_current=34)
    assert s["level_gold"] * 80 == pytest.approx(4) and s["level_free"] == 1                      # the round's 2 XP do it
    assert view(game, know, level=10, xp_current=0, xp_needed=0)[0]["level_gold"] == 0


def test_bench_value(game, know):
    s, _ = view(game, know, bench=[unit("Vi"), unit("Vi", 2)])
    from src.state.actions import sell_value
    assert s["bench_value"] * 50 == pytest.approx(sell_value(game.cost("Vi"), 1) + sell_value(game.cost("Vi"), 2))


def test_the_chance_to_hit_follows_the_shops_seen_at_the_level(game):
    k = Know(shops(["Vi", "Vi", "Vi", "Vi", "Zac"], 100), game)
    same = [n for n in ("Vi", "Zac") if game.cost(n) == game.cost("Vi")]
    p = k.slot_chance("Vi", 6)
    assert p == pytest.approx((1.0 if len(same) == 2 else 0.8) / len(same), abs=0.02)
    assert k.slot_chance("_unknown", 6) == 0
    _, c = view(game, k, keys=[("reroll",), ("sell", "Vi", 1)], bench=[unit("Vi"), unit("Vi")])
    hit = 1 - (1 - p) ** 5
    assert c[0]["hit"] == pytest.approx(hit) and c[0]["hit_up"] == pytest.approx(hit) and c[1]["hit"] == pytest.approx(hit)
    _, c = view(game, k, keys=[("reroll",)], bench=[unit("Vi")])
    assert c[0]["hit"] == pytest.approx(hit) and c[0]["hit_up"] == 0       # one copy: a card doesn't make 2 stars


def test_a_unit_that_needs_a_level_cant_be_hit_below_it(game):
    k = Know(shops(["Zac", "Zac", "Zac", "Zac", "Zac"], 100), game)
    assert game.required_level["Zac"] == 7 and k.slot_chance("Zac", 6) == 0 and k.slot_chance("Zac", 7) > 0


# traits

def test_trait_progress(game, know):
    name = "Vi"
    trait = next(t for t in game.traits_of(name) if game.breakpoints[t][0] > 1)
    s, c = view(game, know, keys=[("sell", name, 1), ("end",)], board=[unit(name)])
    need = game.breakpoints[trait][0] - 1
    assert s[f"have_{trait}"] * 10 == pytest.approx(1) and s[f"near_{trait}"] == pytest.approx(1 / need) and s[f"tier_{trait}"] == 0
    other = next(t for t in game.trait_names if t not in game.traits_of(name))
    assert s[f"have_{other}"] == s[f"near_{other}"] == 0
    assert c[1]["trait_near"] == 0


# fit

def test_units_seen_together_fit(game, know):
    _, c = view(game, know, groups=("fit",), keys=[("buy", "Vi"), ("buy", "Jinx"), ("end",)], board=[unit("Jax")])
    assert c[0]["unit_fit"] > 0.1 > -0.1 > c[1]["unit_fit"] and c[2]["unit_fit"] == 0


def test_items_seen_on_a_champion_fit(game, know):
    keys = [("equip", "Red Buff", "Jax"), ("equip", "Red Buff", "Lulu"), ("equip", "Giant Slayer", "Lulu")]
    _, c = view(game, know, groups=("fit",), keys=keys, board=[unit("Jax"), unit("Lulu")], bench_items=["Red Buff", "Giant Slayer"])
    assert c[0]["item_fit"] > 0.1 and c[1]["item_fit"] < 0 and c[2]["item_fit"] > 0.1
    part = game.items["Red Buff"]["recipe"][0]
    _, c = view(game, know, groups=("fit",), keys=[("equip", part, "Jax"), ("pick", "Red Buff")], board=[unit("Jax")], bench_items=[part])
    assert c[0]["item_fit"] > 0.1 and c[1]["item_fit"] > 0.1                # a component: the best it can become


def test_a_training_game_doesnt_see_its_own_boards(game, know):
    """Else a rare pair of its own would look like a rule, in training only."""
    kw = dict(groups=("fit",), keys=[("buy", "Vi"), ("equip", "Red Buff", "Jax")], board=[unit("Jax")], bench_items=["Red Buff"])
    _, out = view(game, know, **kw)
    _, own = view(game, know, game="a/game_00", **kw)
    assert own[0]["unit_fit"] <= 0 < out[0]["unit_fit"] and own[1]["item_fit"] <= 0 < out[1]["item_fit"]
    assert view(game, know, game="z/game_00", **kw)[1] == out               # a game that wasn't counted


# history

def play_two_rounds(game):
    """3-1: 100 HP, one reroll, 30 gold left. 3-2: 88 HP; the first shop had Zac, Vi, Vi; he buys a Vi and rolls."""
    first = dict(round_num=1, hp=100, gold=32, level=5)
    rows = [row(1, **first), row(2, **first), row(3, **{**first, "gold": 30}), row(4, **{**first, "gold": 30})]
    a = dict(gold=46, hp=88, board=[unit("Jax", hex=[0, 1])], shop_slots=["Zac", "Vi", "Vi", None, None], shop_prices=[1, 2, 2, None, None])
    b = {**a, "gold": 44, "bench": [unit("Vi", slot=0)], "shop_slots": ["Zac", None, "Vi", None, None]}
    c = {**b, "gold": 42, "shop_slots": ["Jinx", "Jinx", "Jinx", "Jinx", "Jinx"], "shop_prices": [4] * 5}
    rows += [row(5, **a), row(6, **a), row(7, **b), row(8, **b), row(9, **c), row(10, **c)]
    acts = [{"kind": "reroll", "state_frame": 2, "frame": 3, "confirmed": True}, {"kind": "buy", "name": "Vi", "cost": 2, "state_frame": 6, "frame": 7, "confirmed": True},
            {"kind": "reroll", "state_frame": 8, "frame": 9, "confirmed": True}]
    return rows, acts


def test_history_of_the_rounds_before_and_of_this_one(game, know):
    rows, acts = play_two_rounds(game)
    rounds = his_rounds(rows, acts, game)
    at = with_history(rows, acts, rounds)
    d = decisions(rows, acts, "play")[-1]
    r = at(d)
    assert r["past_rounds"] == [{"hp_lost": 12, "gold": 30, "level": 5, "rolls": 1}]
    assert sorted(r["passed"]) == ["Vi", "Zac"] and r["round_start"]["gold"] == 46                # the Vi he bought isn't one he left
    enc = Encoder(game, clock=False, groups=("history",), know=know)
    e = enc.view(r, [("sell", "Vi", 1), ("buy", "Jinx"), ("sell", "Jax", 1)], d["before"])
    s, c = dict(zip(enc.STATE, e["state"].tolist())), [dict(zip(enc.CAND, x.tolist())) for x in e["cand"]]
    assert s["hp_lost_1"] * 20 == pytest.approx(12) and s["rolls_1"] * 10 == pytest.approx(1) and s["hp_lost_2"] == s["gold_2"] == 0
    assert c[0]["passed"] * 3 == pytest.approx(1) and c[0]["bought"] * 3 == pytest.approx(1) and c[1]["passed"] == 0
    assert c[2]["began_board"] == 1 and c[0]["began_board"] == 0


def test_a_played_round_carries_the_same_history_as_the_recording(game, know):
    rows, acts = play_two_rounds(game)
    rounds = his_rounds(rows, acts, game)
    at = with_history(rows, acts, rounds)
    enc = Encoder(game, clock=False, groups=("history",), know=know)
    r = Round(rounds[1]["start"], game, rounds[1]["world"])
    n, m, done = len(Encoder.STATE), len(CAND), []
    for d in [d for d in decisions(rows, acts, "play") if d["round"] == (3, 2)]:
        keys = [("sell", "Jax", 1), ("reroll",), ("sell", "Vi", 1)]
        mine, his = enc.view(r.row, keys, done), enc.view(at(d), keys, d["before"])
        assert np.allclose(mine["state"][n:], his["state"][n:]) and np.allclose(mine["cand"][:, m:], his["cand"][:, m:])
        for k in d["done"]:
            if k != ("end",):
                assert r.do(k)
                done.append(k)
    assert sorted(r.row["passed"]) == ["Vi", "Zac"]


def test_a_try_doesnt_change_the_history_of_the_next_one(game, know):
    rows, acts = play_two_rounds(game)
    rounds = his_rounds(rows, acts, game)
    with_history(rows, acts, rounds)
    for _ in range(2):
        r = Round(rounds[1]["start"], game, rounds[1]["world"])
        assert r.row["passed"] == []
        r.do(("reroll",))
        assert sorted(r.row["passed"]) == ["Vi", "Vi", "Zac"]


def test_a_model_with_all_inputs_plays_a_round(game, know):
    from src.models.next_action.models import Transformer, scores_of
    rows, acts = play_two_rounds(game)
    rounds = his_rounds(rows, acts, game)
    with_history(rows, acts, rounds)
    enc = Encoder(game, clock=False, groups=GROUPS, know=know)
    m = Transformer(enc, width=16, heads=2, layers=1)
    ran = play(rounds, lambda e: scores_of(m, e), enc, game, most=5)
    assert len(ran) == 2 and all(o["round"].over for o in ran) and math.isfinite(sum(float(p.detach().sum()) for p in m.parameters()))
