import numpy as np
import pytest
import torch

from src.models.next_action.examples import CAND, KINDS, Encoder
from src.models.next_action.models import KINDS_OF_MODEL, build, collate, loss_of, scores_of
from src.models.next_action.scoring import kind_prior, measure
from src.models.next_action.training import fit, lr_factor
from src.state.game_data import load_game_data


@pytest.fixture(scope="module")
def enc():
    return Encoder(load_game_data("TFTSet19"))


def example(enc, rng, n=6, n_tok=5):
    """Random; the right choice is always the one with the most copies."""
    cand = rng.random((n, len(CAND))).astype(np.float32)
    kinds = rng.integers(1, len(KINDS) + 1, n)
    target = (np.arange(n) == cand[:, CAND.index("copies")].argmax()).astype(np.float32)
    ids = np.stack([kinds, rng.integers(0, 50, n), rng.integers(0, 50, n), np.zeros(n, int)], 1).astype(np.int16)
    tok = np.stack([rng.integers(1, 5, n_tok), rng.integers(1, 50, n_tok), np.ones(n_tok, int), *np.zeros((4, n_tok), int)], 1).astype(np.int16)
    return {"keys": [(KINDS[k - 1], i) for i, k in enumerate(kinds)], "target": target, "cand": cand, "cand_id": ids, "tok": tok,
            "state": rng.random(len(enc.STATE)).astype(np.float32), "past": ids[:2]}


@pytest.mark.parametrize("kind", KINDS_OF_MODEL)
def test_padding_and_the_order_of_units_change_nothing(enc, kind):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    small, big = example(enc, rng), example(enc, rng, n=15, n_tok=12)
    model = build(kind, enc).eval()
    alone = scores_of(model, [small])[0]
    beside = scores_of(model, [small, big])[0]
    assert len(beside) == 6 and np.allclose(alone, beside, atol=1e-4)
    turned = {**small, "tok": small["tok"][::-1].copy()}
    assert np.allclose(alone, scores_of(model, [turned])[0], atol=1e-4)


def test_any_action_of_the_window_satisfies_the_loss():
    scores = torch.tensor([[9.0, 9.0, -9.0]])
    pad = torch.zeros(1, 3, dtype=torch.bool)
    both, one = torch.tensor([[1.0, 1.0, 0.0]]), torch.tensor([[1.0, 0.0, 0.0]])
    assert loss_of(scores, both, pad).item() == pytest.approx(0, abs=1e-3)
    assert loss_of(scores, one, pad).item() == pytest.approx(np.log(2), abs=1e-3)


def marked(enc, rng, n=6):
    """The right choice is the only one with a copy; everything else is noise."""
    e, right = example(enc, rng, n), rng.integers(0, n)
    e["target"] = (np.arange(n) == right).astype(np.float32)
    e["cand"][:, CAND.index("copies")] = e["target"]
    return e


@pytest.mark.parametrize("kind", KINDS_OF_MODEL)
def test_every_model_learns_a_simple_rule(enc, kind):
    rng = np.random.default_rng(1)
    train, val, test = ([marked(enc, rng) for _ in range(n)] for n in (600, 100, 200))
    model = fit(build(kind, enc, seed=0), train, val, epochs=20, device="cpu")
    assert measure(test, scores_of(model, test))["action"] > 0.9            # chance 0.17


def test_scores_count_what_is_right():
    ex = {"keys": [("buy", "Zac"), ("buy", "Vi"), ("reroll",), ("end",)], "target": np.array([1, 0, 1, 0], np.float32),
          "cand_id": np.array([[1, 1, 0, 0], [1, 2, 0, 0], [7, 0, 0, 0], [9, 0, 0, 0]]), "opens": True}
    got = measure([ex], [np.array([0.1, 3.0, 2.0, 0.0])])
    assert got["action"] == 0 and got["type"] == 1 and got["top3"] == 1      # Vi first: a buy, but the wrong one
    assert got["window"] == 0.5                                             # of his two, the two best guesses hold one
    assert measure([ex], [np.array([5.0, 3.0, 2.0, 0.0])])["action"] == 1


def test_the_commonest_action_is_the_floor(enc):
    rng = np.random.default_rng(2)
    train = [example(enc, rng) for _ in range(50)]
    prior = kind_prior(train)
    assert len(prior) == len(KINDS) + 1 and prior[1:].max() <= 1 and prior.min() >= 0


def test_the_learning_rate_warms_up_then_falls_to_nothing():
    rate = [lr_factor(s, total=100, warmup=10) for s in range(100)]
    assert rate[0] == pytest.approx(0.1) and rate[9] == pytest.approx(1.0)
    assert all(a > b for a, b in zip(rate[10:], rate[11:]))
    assert rate[55] == pytest.approx(0.5, abs=0.02) and rate[-1] < 0.01


def test_big_batches_with_a_falling_rate_learn_the_rule_too(enc):
    rng = np.random.default_rng(1)
    train, val = [marked(enc, rng) for _ in range(300)], [marked(enc, rng) for _ in range(100)]
    model = fit(build("mlp", enc, seed=0), train, val, epochs=20, batch=64, lr=3e-3, decay=True, device="cpu")
    assert measure(val, scores_of(model, val))["action"] > 0.8
    assert model.best["val_loss"] < 1.0 and 1 <= model.best["epoch"] <= 20
