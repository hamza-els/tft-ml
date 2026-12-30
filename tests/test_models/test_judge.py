"""Which of many ends of a round is most like what the player would do (src/models/next_action/judge.py)."""

import numpy as np
import pytest
import torch

from src.models.next_action.board_edits import board_tokens
from src.models.next_action.examples import Encoder
from src.models.next_action.judge import CAME, KINDS, Judge, changes, end_view, groups_of, learn, picks, ranks_first, scores, soft_loss, start_view, ends_of
from src.models.next_action.whole_rounds import with_goal
from src.state.game_data import load_game_data
from test_models.test_free_run import likes, rounds, row, unit


@pytest.fixture(scope="module")
def game():
    return load_game_data("TFTSet19")


@pytest.fixture(scope="module")
def enc(game):
    return Encoder(game, clock=False)


def test_an_end_shows_nothing_that_only_the_recording_knows(enc):
    a, b = row(1, board=[unit("Vi", hex=[0, 1])]), row(2, board=[unit("Vi", hex=[2, 3])], hp=40, other_hp=[90, 80], shop_slots=["Zac"] * 5, augments=["Epoch"])
    x, y = end_view(a, enc), end_view(b, enc)
    assert all(np.array_equal(x[k], y[k]) for k in ("tok", "num", "has"))


def test_equal_ends_are_one_group_whatever_the_order(enc):
    a = end_view(row(1, board=[unit("Vi"), unit("Jax", 2)]), enc)
    b = end_view(row(1, board=[unit("Jax", 2), unit("Vi")]), enc)
    c = end_view(row(1, board=[unit("Jax", 2), unit("Vi")], gold=3), enc)
    assert groups_of([a, b, c]).tolist() == [0, 0, 1]


def test_an_end_reached_often_outweighs_a_lucky_one():
    # as often drawn as it is likely by the proposing model: three copies at 1.0 beat one at 1.5
    assert picks(np.array([1.0, 1.0, 1.0, 1.5]), np.array([0, 0, 0, 1])) in (0, 1, 2)
    assert picks(np.array([1.0, 1.0, 1.0, 3.5]), np.array([0, 0, 0, 1])) == 3


def test_the_real_end_first_counts_ties_by_their_share():
    assert ranks_first(np.array([2.0, 1.0, 0.0]), np.array([0, 1, 2])) == 1.0
    assert ranks_first(np.array([2.0, 2.0, 0.0]), np.array([0, 1, 2])) == 0.5
    assert ranks_first(np.array([2.0, 2.0, 0.0]), np.array([0, 0, 2])) == 1.0          # the same end is right as well
    assert ranks_first(np.array([0.0, 2.0, 0.0]), np.array([0, 1, 2])) == 0.0


def test_a_near_miss_gets_part_of_the_credit():
    s = torch.tensor([[0.0, 5.0, 0.0]])
    near, far = soft_loss(s, torch.tensor([[0.0, 0.1, 1.0]])), soft_loss(s, torch.tensor([[0.0, 1.0, 0.1]]))
    assert near < far


def test_ends_of_a_round_have_his_first_and_right(game, enc):
    got = ends_of(with_goal([{**r, "game": "g"} for r in rounds(game)], game), likes(("buy", "Vi"), "to_board", "end"), enc, enc, game, plays=3, more={}, draw=np.random.default_rng(0), luck=0)
    assert len(got) == 1
    r = got[0]
    assert len(r["ends"]) == 5 and r["counts"].shape[0] == 5                          # his, the likeliest play, three by chance
    assert r["apart"][0] == 0 and r["apart"][1] == 0                                  # the likeliest play did what he did
    assert r["counts"][0][:3].tolist() == [1, 1, 1]
    assert groups_of(r["ends"])[1] == 0


def data(enc, n, rng, names=("Vi", "Jax", "Zac", "Ekko")):
    """He always ends with two copies of what he starts with; the others end with something else."""
    out = []
    for i in range(n):
        mine = rng.integers(len(names))
        others = [k for k in range(len(names)) if k != mine]
        boards = [[unit(names[k]), unit(names[k])] for k in (mine, *others)]
        out.append({"game": f"g{i}", "round": (3, 2), "start": start_view(row(1, board=[unit(names[mine])]), enc), "begin": end_view(row(1, board=[unit(names[mine])]), enc), "ends": [end_view(row(1, board=b), enc) for b in boards],
                    "boards": [board_tokens({"board": b}, enc) for b in boards], "apart": np.array([0, 1, 1, 1.0])})
    return out


@pytest.mark.parametrize("kind", KINDS)
def test_a_judge_learns_what_fits_the_start(enc, kind):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = Judge(enc, enc, kind, width=32, layers=1, end_width=32, end_layers=1, drop=0)
    model = learn(model, data(enc, 96, rng), data(enc, 32, rng), epochs=12, batch=16, lr=2e-3, slow=1.0, device="cpu")
    first = np.mean([ranks_first(s, np.arange(4)) for s in scores(model, data(enc, 32, rng))])
    assert first > 0.9 if kind != "end" else first < 0.6                              # without the start it can't know


def changed(a, b, enc):
    """{(+1 came / -1 gone, board or bench, champion, star)}"""
    tok, num = changes(end_view(a, enc), end_view(b, enc))
    name = {i: n for n, i in enc.units.items()}
    return sorted((1 if t[-1] == CAME else -1, int(t[0]), name[int(t[1])], int(t[2])) for t in tok), num


def test_the_same_screen_has_no_changes(enc):
    a = row(1, board=[unit("Vi"), unit("Jax", 2)])
    got, num = changed(a, row(2, board=[unit("Jax", 2), unit("Vi")]), enc)
    assert got == [] and not num.any()


def test_a_star_up_is_the_copies_gone_and_the_better_one_come(enc):
    got, num = changed(row(1, board=[unit("Vi")], bench=[unit("Vi"), unit("Vi"), unit("Zac")]), row(1, board=[unit("Vi", 2)], bench=[unit("Zac")], gold=10), enc)
    assert got == [(-1, 1, "Vi", 1), (-1, 2, "Vi", 1), (-1, 2, "Vi", 1), (1, 1, "Vi", 2)]
    assert num[0] == pytest.approx(-0.1)                                              # ten gold less, in hundreds


def test_an_item_put_on_a_unit_shows(enc):
    a, b = row(1, board=[unit("Vi")], bench_items=["Red Buff"]), row(1, board=[unit("Vi", 1, ["Red Buff"])])
    tok, _ = changes(end_view(a, enc), end_view(b, enc))
    assert len(tok) == 3 and sum(t[-1] == CAME for t in tok) == 1                     # the item and the bare Vi gone, Vi with it come
