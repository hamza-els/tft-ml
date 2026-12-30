"""Changed copies of a board, and the lessons that make the 64 board numbers keep details (src/models/next_action/board_edits.py)."""

import numpy as np
import pytest
import torch

from src.models.next_action.board_edits import Company, Lessons, board_tokens, chain, edit, swaps, to_board
from src.models.next_action.board_space import Space, exact_distance, learn, view
from src.models.next_action.examples import Encoder
from src.state.game_data import load_game_data

ONE = ["Vi", "Jinx", "Zac", "Swain", "Leona", "Garen"]
TWO = ["Ahri", "Ekko", "Kennen", "Nasus", "Jax", "Lillia"]


@pytest.fixture(scope="module")
def game():
    return load_game_data("TFTSet19")


@pytest.fixture(scope="module")
def enc(game):
    return Encoder(game, clock=False)


def board(names, star=2, items=()):
    return [{"name": n, "star": star, "items": list(items) if i == 0 else [], "hex": [0, i]} for i, n in enumerate(names)]


def row(names, **kw):
    return {"stage": 3, "round_num": 2, "gold": 46, "hp": 80, "level": 6, "board": board(names, **kw), "bench": []}


@pytest.fixture(scope="module")
def company(enc):
    return Company([board_tokens(row(x), enc) for x in (ONE, TWO) for _ in range(20)], enc)


def test_there_and_back(enc):
    a = board(ONE, items=["Red Buff"])
    assert exact_distance(to_board(board_tokens(row(ONE, items=["Red Buff"]), enc), enc), a) == 0
    assert to_board(board_tokens(row(ONE, items=["Red Buff"]), enc), enc)[0]["items"] == ["Red Buff"]


def test_where_a_unit_stands_is_left_out(enc):
    assert not board_tokens(row(ONE), enc)[:, 7].any()


def test_an_edit_changes_one_unit_and_leaves_the_original(enc, company):
    tok = board_tokens(row(ONE, items=["Red Buff"]), enc)
    kept = tok.copy()
    for seed in range(60):
        new, at = edit(tok, company, np.random.default_rng(seed), set())
        assert (tok == kept).all()
        if len(new) == len(tok):
            assert [i for i in range(len(tok)) if (new[i] != tok[i]).any()] == [at]
        else:
            assert abs(len(new) - len(tok)) == 1


def test_a_chain_changes_more_and_more_units(enc, company):
    tok = board_tokens(row(ONE), enc)
    for seed in range(30):
        far = [exact_distance(to_board(tok, enc), to_board(t, enc)) for t in chain(tok, company, np.random.default_rng(seed))]
        assert far == sorted(far) and len(far) == 3


def test_a_fitting_swap_comes_from_the_same_comp(enc, company):
    rest = ONE[:-1]
    names = {i: n for n, i in enc.units.items()}
    for seed in range(20):
        fit, strange = swaps(board_tokens(row([*rest, "Ahri"]), enc), company, np.random.default_rng(seed), at=5)
        assert names[fit[5, 1]] == "Garen"
        assert names[strange[5, 1]] not in (*ONE, "Ahri")
        assert (fit[:5] == strange[:5]).all() and (fit[5, 2:] == strange[5, 2:]).all()


def _views(enc, n=48):
    rng, out = np.random.default_rng(0), []
    for g in range(n // 4):
        names = [*rng.permutation(ONE if g % 2 else TWO)[:5]]
        for r in range(4):
            x = row(names, star=1 + int(rng.integers(3)))
            out.append({"game": f"g{g}", "at": 10 + r, "board": x["board"], **view(x, enc)})
    return out


@pytest.mark.parametrize("graded", [False, True])
def test_the_board_can_be_rebuilt_from_its_numbers_after_training(enc, company, graded):
    torch.manual_seed(0)
    model, views = Space(enc, width=32, heads=4, layers=1, drop=0, rebuild=True), _views(enc)
    lessons = Lessons(enc, company, graded=graded)
    first = lessons.stats(model, views, "cpu")
    learn(model, views, views, epochs=25, batch=16, lr=5e-3, device="cpu", board_weight=0.3, lessons=lessons)
    last = lessons.stats(model, views, "cpu")
    assert last["units"] > max(0.8, first["units"])
    assert last["stars"] > 0.6


def test_ends_from_one_start_are_put_in_order(enc, company):
    """The end nearer to the real one gets the smaller loss when its vector is nearer."""
    real, near, far = (board_tokens(row(x), enc) for x in (ONE, [*ONE[:5], "Ahri"], [*ONE[:2], *TWO[:4]]))
    torch.manual_seed(0)
    model = Space(enc, width=32, heads=4, layers=1, drop=0, rebuild=True)
    lessons = Lessons(enc, company, graded=True, ends=[(real, near, far)] * 8)
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    before = lessons.order_loss(model, lessons.ends, np.random.default_rng(0), "cpu", 8).item()
    for _ in range(30):
        loss = lessons.order_loss(model, lessons.ends, np.random.default_rng(0), "cpu", 8)
        opt.zero_grad(), loss.backward(), opt.step()
    assert loss.item() < before / 2


def test_where_units_stand_does_not_change_a_rebuildable_boards_numbers(enc):
    from src.models.next_action.board_space import vectors
    model = Space(enc, width=32, heads=4, layers=1, rebuild=True)
    a, b = row(ONE), row(ONE)
    for u in b["board"]:
        u["hex"] = [3, u["hex"][1]]
    x = vectors(model, [view(a, enc), view(b, enc)])[0]
    assert np.allclose(x[0], x[1], atol=1e-5)
