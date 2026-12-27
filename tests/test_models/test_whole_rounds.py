"""Learning from how whole rounds end (src/models/next_action/whole_rounds.py)."""
import numpy as np
import pytest
import torch

from src.models.next_action.examples import Encoder
from src.models.next_action.free_run import play
from src.models.next_action.models import Transformer, collate, loss_of, scores_of
from src.models.next_action.replay import his_rounds
from src.models.next_action.whole_rounds import advantages, copying_push, learn, reward, tries, tries_loss, with_goal
from test_models.test_free_run import likes, row, rounds


@pytest.fixture(scope="module")
def game():
    from src.state.game_data import load_game_data
    return load_game_data("TFTSet19")


@pytest.fixture(scope="module")
def enc(game):
    return Encoder(game, clock=False)


def small(enc, seed=0):
    torch.manual_seed(seed)
    return Transformer(enc, width=16, heads=2, layers=1)


def flat(examples):
    return [np.zeros(len(e["keys"])) for e in examples]


def ran(rs, game, enc, *wanted):
    return play(rs, likes(*wanted), enc, game)[0]


def test_reward_is_highest_for_his_own_round(game, enc):
    rs = with_goal(rounds(game), game)
    his = reward(rs[0], ran(rs, game, enc, ("buy", "Vi"), "to_board", "end"))
    more = reward(rs[0], ran(rs, game, enc, "buy", "to_board", "end"))          # Jax too: one change too many, 2 gold less
    nothing = reward(rs[0], ran(rs, game, enc, "end"))
    assert his == pytest.approx(1.0)
    assert more == pytest.approx((2 * 1 + 1) / (2 + 1 + 1) - 2 * 0.02)
    assert nothing == pytest.approx(1 / 2)                                       # gold saved earns nothing


def test_reward_for_leaving_a_round_alone(game, enc):
    rs = with_goal(his_rounds([row(1), row(2)], [], game), game)
    assert reward(rs[0], ran(rs, game, enc, "end")) == pytest.approx(1.0)
    assert reward(rs[0], ran(rs, game, enc, ("buy", "Vi"), "to_board", "end")) == pytest.approx(1 / 2 - 5 * 0.02)


def test_a_try_is_compared_with_the_others():
    a = advantages(np.array([[1.0, 0.0, 0.5], [0.3, 0.3, 0.3]]))
    assert a[0] == pytest.approx([0.75, -0.75, 0.0]) and a[1] == pytest.approx([0, 0, 0])


def test_drawn_choices_follow_the_scores_and_are_kept(game, enc):
    rs = rounds(game)
    out = play(rs * 200, flat, enc, game, draw=np.random.default_rng(0), keep=True)
    first = [o["keys"][0] for o in out]
    options = out[0]["seen"][0]["keys"]
    assert {k: first.count(k) for k in options} == pytest.approx({k: 200 / len(options) for k in options}, abs=35)
    o = out[0]
    assert [e["keys"][int(e["target"].argmax())] for e in o["seen"]] == o["keys"] and all(e["target"].sum() == 1 for e in o["seen"])
    assert "seen" not in play(rs, flat, enc, game)[0]


def test_tries_of_one_round_get_the_same_shops(game, enc):
    more = {4: [[(n, 2)] * 5 for n in ("Jax", "Vi", "Zac", "Pyke", "Taric", "Sona")]}
    got = tries(rounds(game) * 2, likes("reroll", "end"), enc, game, 3, np.random.default_rng(1), more=more, sharp=100.0)
    shops = [[o["round"].row["shop_slots"][0] for o in g] for g in got]
    assert [len(g) for g in got] == [3, 3] and all(len(set(s)) == 1 for s in shops)
    later = [tries(rounds(game), likes("reroll", "end"), enc, game, 1, np.random.default_rng(s), more=more, sharp=100.0)[0][0]["round"].row["shop_slots"][0] for s in range(8)]
    assert len(set(later)) > 1                                                   # another time others


def test_loss_pushes_towards_the_better_try(game, enc):
    rs, model = with_goal(rounds(game), game), small(enc)
    good, bad = (play(rs, likes(*w), enc, game, keep=True)[0] for w in ((("buy", "Vi"), "to_board", "end"), ("end",)))
    def sure(o):
        S = scores_of(model, o["seen"])
        return sum(float(s[e["target"].argmax()] - np.logaddexp.reduce(s)) for s, e in zip(S, o["seen"]))
    before = sure(good), sure(bad)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    model.eval()
    tries_loss(model, [good, bad], np.array([0.5, -0.5])).backward()
    opt.step()
    assert sure(good) > before[0] and sure(bad) < before[1]


def test_loss_in_parts_gives_the_same_push(game, enc):
    rs, a, b = with_goal(rounds(game), game), small(enc), small(enc)
    two = [play(rs, likes(*w), enc, game, keep=True)[0] for w in ((("buy", "Vi"), "to_board", "end"), ("end",))]
    adv = np.array([0.5, -0.5])
    a.eval(), b.eval()
    tries_loss(a, two, adv).backward()
    tries_loss(b, two, adv, batch=1, backward=True)
    for p, q in zip(a.parameters(), b.parameters()):
        assert (p.grad is None) == (q.grad is None) and (p.grad is None or torch.allclose(p.grad, q.grad, atol=1e-5))


def test_copying_in_parts_gives_the_same_push(game, enc):
    a, b = small(enc), small(enc)
    seen = [e for w in ((("buy", "Vi"), "to_board", "end"), ("buy", "to_board", "end")) for e in play(rounds(game), likes(*w), enc, game, keep=True)[0]["seen"]]
    a.eval(), b.eval()
    whole = collate(seen)
    (0.3 * loss_of(a(whole), whole["target"], whole["cand_pad"])).backward()
    copying_push(b, seen, 0.3, batch=3)
    for p, q in zip(a.parameters(), b.parameters()):
        assert (p.grad is None) == (q.grad is None) and (p.grad is None or torch.allclose(p.grad, q.grad, atol=1e-5))


def test_learns_to_play_his_round(game, enc):
    rs, model = with_goal(rounds(game), game), small(enc)
    got = learn(model, rs, [], enc, game, updates=60, per=4, n=8, lr=3e-3, copy=0.0, seed=0, device="cpu")
    out = play(rs, lambda E: scores_of(model, E), enc, game)[0]
    assert reward(rs[0], out) == pytest.approx(1.0) and np.mean(got["reward"][-5:]) > np.mean(got["reward"][:5]) + 0.2
