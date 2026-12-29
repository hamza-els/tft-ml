"""How alike two boards or states are (src/models/next_action/board_space.py)."""
import numpy as np
import pytest
import torch

from src.models.next_action.board_space import (NUMBERS, Space, exact_distance, hide, learn, paired_distance, partners, view, vectors)
from src.models.next_action.examples import AUGMENT, BOARD, ITEM, SHOP, Encoder
from src.state.game_data import load_game_data


@pytest.fixture(scope="module")
def game():
    return load_game_data("TFTSet19")


@pytest.fixture(scope="module")
def enc(game):
    return Encoder(game, clock=False)


def unit(name, star=1, items=(), **at):
    return {"name": name, "star": star, "items": list(items), **at}


def row(**kw):
    return {"stage": 3, "round_num": 2, "gold": 46, "hp": 80, "level": 6, "xp_current": 4, "xp_needed": 36, "streak": 3, "other_hp": [70, None, 90],
            "augments": ["Pandora's Items"], "bench_items": ["Recurve Bow"], "shop_slots": ["Zac", None], "bench": [unit("Vi")],
            "board": [unit("Jinx", 2, ["Red Buff"], hex=[3, 6]), unit("Zac", hex=[0, 0])], **kw}


# --- the two distances that need no training

@pytest.mark.parametrize("distance", [exact_distance, paired_distance])
def test_a_board_against_itself_is_0_and_order_does_not_matter(game, distance):
    a, b = [unit("Vi", 2), unit("Jinx"), unit("Zac")], [unit("Vi", 2), unit("Swain")]
    assert distance(a, a[::-1], game) == 0
    assert distance(a, b, game) == distance(b, a, game) == distance(a[::-1], b[::-1], game)
    assert 0 < distance(a, b, game) < 1


def test_empty_boards(game):
    for d in (exact_distance, paired_distance):
        assert d([], [], game) == 0 and d([], [unit("Vi")], game) == 1


def test_a_star_less_is_nearer_than_another_champion_but_not_the_same(game):
    two, one, other = [unit("Akali", 2)], [unit("Akali", 1)], [unit("Swain", 2)]
    assert 0 < paired_distance(two, one, game) < paired_distance(two, other, game)
    assert paired_distance(two, one, game) < paired_distance([unit("Akali", 3)], one, game)
    assert exact_distance(two, one, game) == exact_distance(two, other, game) == 1      # the exact count can't tell


def test_items_count_a_little(game):
    a, b = [unit("Jinx", 2, ["Red Buff"])], [unit("Jinx", 2, [])]
    assert 0 < paired_distance(a, b, game) < paired_distance(a, [unit("Jinx", 1, ["Red Buff"])], game)


def test_a_unit_that_shares_a_trait_is_nearer(game):
    vi = game.traits_of("Vi")
    others = [n for n in game.unit_vocab() if game.traits_of(n) and n != "Vi"]
    near = max(others, key=lambda n: len(set(game.traits_of(n)) & set(vi)) / len(set(game.traits_of(n)) | set(vi)))
    far = next(n for n in others if not set(game.traits_of(n)) & set(vi))
    assert paired_distance([unit("Vi")], [unit(near)], game) < paired_distance([unit("Vi")], [unit(far)], game) == 1


# --- what the network sees

def test_everything_collected_goes_in(enc):
    v = view(row(), enc)
    assert [int((v["tok"][:, 0] == g).sum()) for g in (BOARD, SHOP, ITEM, AUGMENT)] == [2, 1, 1, 1]
    num = dict(zip(NUMBERS, v["num"].tolist()))
    assert num["gold"] == pytest.approx(.46) and num["hp"] == pytest.approx(.8) and num["level"] == pytest.approx(.6)
    assert num["other_1"] == pytest.approx(.9) and num["other_2"] == pytest.approx(.7)         # highest first
    has = dict(zip(NUMBERS, v["has"].tolist()))
    assert has["other_2"] and not has["other_3"]                                            # not read: missing, not 0
    assert sorted(v["tok"][v["tok"][:, 0] == BOARD][:, 7]) == [1, 28]                       # hexes, 0 = none


def test_what_was_not_read_is_missing(enc):
    has = dict(zip(NUMBERS, view(row(gold=None, hp=None, streak=None), enc)["has"]))
    assert not has["gold"] and not has["hp"] and not has["streak"] and has["level"]


def test_ends_leave_out_what_the_simulator_cannot_make(enc):
    v = view(row(), enc, without=("hp", "others", "shop", "hex"))
    has = dict(zip(NUMBERS, v["has"]))
    assert not has["hp"] and not has["other_1"] and has["gold"]
    assert not (v["tok"][:, 0] == SHOP).any() and not v["tok"][:, 7].any() and (v["tok"][:, 0] == BOARD).sum() == 2
    with pytest.raises(ValueError):
        view(row(), enc, without=("hpp",))


def test_hidden_things_are_gone_and_are_the_answers(enc):
    v = view(row(), enc)
    h, ids, nums = hide(v, np.random.default_rng(0), share=1.0)
    assert not h["has"].any() and {int(i) for i in nums[:, 0]} == set(np.flatnonzero(v["has"]))
    assert all(h["tok"][t, f] == 0 and v["tok"][t, f] == a for t, f, a in ids)
    kept = v["tok"][:, 0] == SHOP
    assert (h["tok"][kept] == v["tok"][kept]).all()                                         # shop cards are chance: nothing to learn
    assert (1 in ids[:, 1]) and (2 in ids[:, 1]) and (6 in ids[:, 1])                       # champion, star, augment
    assert v["has"].any() and (v["tok"][:, 1] > 0).any()                                    # the original stays


# --- partners and learning

def test_partners_are_near_rounds_of_the_same_game():
    at = [("a", 10), ("a", 11), ("a", 13), ("a", 20), ("b", 11)]
    got = partners(at)
    assert got[0] == [1] and set(got[1]) == {0, 2} and got[3] == [] and got[4] == []


def test_vectors_have_length_1_and_the_board_sees_only_the_board(enc):
    torch.manual_seed(0)
    m = Space(enc, width=16, heads=2, layers=1)
    a, b = view(row(), enc), view(row(gold=3, bench=[], augments=[]), enc)
    board, state = vectors(m, [a, b])
    assert board.shape == state.shape == (2, 64) and np.allclose(np.linalg.norm(state, axis=1), 1, atol=1e-5)
    assert np.allclose(board[0], board[1], atol=1e-5) and not np.allclose(state[0], state[1], atol=1e-3)
    turned = {**a, "tok": a["tok"][::-1].copy()}
    assert np.allclose(vectors(m, [turned])[1][0], state[0], atol=1e-5)                     # the order doesn't matter


def test_an_empty_board_has_a_vector(enc):
    board, state = vectors(Space(enc, width=16, heads=2, layers=1), [view(row(board=[], bench=[], shop_slots=[], bench_items=[], augments=[]), enc)])
    assert np.isfinite(board).all() and np.isfinite(state).all()


def test_it_learns_which_boards_belong_together(enc, game):
    rng, comps = np.random.default_rng(0), [["Vi", "Jinx", "Zac"], ["Swain", "Zoe", "Taric"], ["Akali", "Ahri", "Yasuo"], ["Annie", "Bard", "Braum"]]
    def make(names):
        out = []
        for g in names:
            comp = comps[rng.integers(4)]
            for r in range(6):
                out.append({"game": g, "at": r, **view(row(augments=[], other_hp=[], stage=2, round_num=r + 1, board=[unit(n) for n in comp if rng.random() < .8] or [unit(comp[0])]), enc)})
        return out
    train, val = make([f"g{i}" for i in range(40)]), make([f"v{i}" for i in range(12)])
    torch.manual_seed(0)
    log = []
    m = learn(Space(enc, width=32, heads=2, layers=1, drop=0.), train, val, epochs=12, batch=48, lr=3e-3, device="cpu", log=log.append)
    assert len(log) == 12 and m.best["val_loss"] < float(log[0].split("val loss ")[1].split()[0]) * .85
    a, b, c = ([{**view({"board": [unit(n) for n in names]}, enc)} for names in (comps[0], comps[0][:2], comps[1])])
    v = vectors(m, [a, b, c])[0]
    assert v[0] @ v[1] > v[0] @ v[2] + .3
