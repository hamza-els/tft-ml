"""The network that predicts a stretch's end, its training and its playing (src/models/next_action/plan_model.py)."""
import numpy as np
import pytest
import torch

from src.models.next_action.examples import Encoder
from src.models.next_action.inputs import GROUPS, Know
from src.models.next_action.plan import Tracked, look, stretches
from src.models.next_action.plan_model import PlanModel, collate_plans, loss_of_plans, plans_of, play_plans, surprise
from src.models.next_action.simulator import World
from src.models.next_action.training import fit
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


@pytest.fixture(scope="module")
def rounds():
    """Buys Vi and fields her with the bow when Vi is there, else rolls once for her; the vest stays."""
    now = his(start([("Vi", 5), ("Jax", 2)], board=[unit("Ekko")], bench_items=["Chain Vest", "Recurve Bow"]),
              ("buy", "Vi"), ("to_board", "Vi", 1), ("equip", "Recurve Bow", "Vi"))
    later = his(start([("Jax", 2)], board=[unit("Ekko")]), ("reroll",), ("buy", "Vi"), ("to_board", "Vi", 1),
                world=World(shops=[None, [("Vi", 5), None, None, None, None]]))
    pick = his(start(), ("pick", "Recurve Bow"), ("buy_xp",), world=World(choices=[["Chain Vest", "Recurve Bow"]]))
    return [now, later, pick]


@pytest.fixture(scope="module")
def trained(game, enc, rounds):
    examples = [e for r in rounds for s in stretches(r, enc, game) for e in s["examples"]]
    torch.manual_seed(0)
    model = PlanModel(enc, width=32, heads=2, layers=1, drop=0.0)
    return fit(model, examples, examples, epochs=150, patience=150, batch=4, lr=5e-3, device="cpu", to_batch=collate_plans, loss=loss_of_plans), examples


def test_answers_are_sums_of_chances_to_one_and_nothing_impossible(game, enc, rounds):
    model = PlanModel(enc, width=32, heads=2, layers=1)
    seen = [look(Tracked(r["start"], game, r["world"]), enc, []) for r in rounds]
    for s, plan in zip(seen, plans_of(model, seen)):
        n = len(s["tok"])
        assert plan["place"].shape == (n, 4) and plan["to"].shape == (len(s["pair"]), 1 + s["pair"].shape[1]) and plan["finish"].shape == (2 + n,)
        group = s["tok"][:, 0]
        assert np.allclose(np.exp(plan["place"][np.isin(group, (1, 2, 3))]).sum(1), 1, atol=1e-4)
        assert np.allclose(np.exp(plan["finish"]).sum(), 1, atol=1e-4) and (plan["place"][np.isin(group, (1, 2)), 0] < -20).all()
        assert (plan["finish"][2:][group != 6] < -20).all()


def test_it_learns_his_ends(trained):
    model, examples = trained
    assert surprise(model, examples).mean() < 0.2


def test_a_state_is_judged_the_same_alone_and_beside_a_bigger_one(trained):
    model, examples = trained
    assert np.allclose(surprise(model, examples), [surprise(model, [e])[0] for e in examples], atol=1e-3)


def test_it_plays_the_rounds_as_he_did(trained, game, enc, rounds):
    ran = play_plans(rounds, trained[0], enc, game)
    assert [o["keys"] for o in ran] == [[s["key"] for s in r["steps"]] + [("end",)] for r in rounds]
    assert all(o["round"].over and not o["capped"] for o in ran)


def test_playing_stops(game, enc, rounds):
    ran = play_plans(rounds, PlanModel(enc, width=32, heads=2, layers=1), enc, game, most=5)
    assert all(o["round"].over for o in ran)
