"""Filling in hidden units, items and augments before learning actions (src/models/next_action/pretrain.py)."""
import numpy as np
import pytest
import torch

from src.models.next_action.examples import AUGMENT, BENCH, BOARD, CAND, ITEM, SHOP, Encoder
from src.models.next_action.models import Transformer
from src.models.next_action.pretrain import FillIn, encoder_of, hide, pretrain, screens, without_augments
from src.models.next_action.training import fit
from src.state.game_data import load_game_data


@pytest.fixture(scope="module")
def enc():
    return Encoder(load_game_data())


TOK = np.array([[BOARD, 5, 2, 7, 8, 0, 0], [BENCH, 6, 1, 0, 0, 0, 0], [SHOP, 9, 1, 0, 0, 0, 0], [ITEM, 0, 0, 3, 0, 0, 0],
                [AUGMENT, 0, 0, 0, 0, 0, 4]], np.int16)


def test_what_is_hidden_is_gone_and_is_the_answer():
    tok, answers = hide(TOK, np.random.default_rng(0), share=1.0)
    assert sorted(map(tuple, answers)) == [(0, 1, 5), (0, 3, 7), (0, 4, 8), (1, 1, 6), (3, 3, 3), (4, 6, 4)]       # token, field, what stood there
    assert all(tok[t, f] == 0 for t, f, _ in answers)
    assert tok[2, 1] == 9 and tok[0, 2] == 2            # the shop is drawn by chance: nothing to learn; stars stay


def test_at_least_one_thing_is_hidden_and_the_original_stays():
    before = TOK.copy()
    for seed in range(20):
        tok, answers = hide(TOK, np.random.default_rng(seed), share=0.01)
        assert len(answers) >= 1 and (tok != TOK).any()
    assert (TOK == before).all()


def test_augments_are_left_out_of_some_screens():
    # a game's augments tell which game it is: with them the model learns its comp by heart
    rng = np.random.default_rng(0)
    got = [without_augments(TOK, rng, share=0.8) for _ in range(500)]
    assert {len(t) for t in got} == {4, 5}
    assert 0.75 < np.mean([len(t) == 4 for t in got]) < 0.85
    assert all((t == TOK[:len(t)]).all() for t in got)
    only = TOK[4:]
    assert (without_augments(only, rng, share=1.0) == only).all()       # nothing else could be hidden


def test_training_hides_as_much_as_asked_and_checking_always_the_same(enc, monkeypatch):
    import src.models.next_action.pretrain as P
    asked, real = [], P.hide
    monkeypatch.setattr(P, "hide", lambda tok, rng, share=P.SHARE: asked.append((len(tok), share)) or real(tok, rng, share))
    data = [{"state": np.zeros(len(enc.STATE), np.float32), "tok": TOK} for _ in range(8)]
    pretrain(FillIn(Transformer(enc, width=16, heads=2, layers=1), enc), data[:6], data[6:], epochs=1, batch=6, device="cpu", share=0.5, no_augments=1.0)
    assert asked == [(4, 0.5)] * 6 + [(5, P.SHARE)] * 2


def _row(frame, names, **more):
    return {"frame": frame, "stage": 2, "round_num": 1, "gold": 10, "level": 4, "hp": 100, "board": [{"name": n, "star": 1, "items": []} for n in names],
            "bench": [], "shop_slots": [], "bench_items": [], "augments": [], **more}


def test_the_same_screen_counts_once(enc):
    a, b = [n for n, i in enc.units.items() if i and not n.startswith("_")][:2]
    got = screens([_row(1, [a]), _row(2, [a], gold=20), _row(3, [a, b]), _row(4, [a]), _row(5, [])], enc)
    assert [len(s["tok"]) for s in got] == [1, 2]                        # an empty screen has nothing to hide
    assert set(got[0]) == {"tok", "state"}


def test_it_learns_who_stands_with_whom_and_hands_its_encoder_on(enc):
    rng = np.random.default_rng(0)
    pairs = [(3, 13), (4, 14), (5, 15), (6, 16)]
    data = [{"state": np.zeros(len(enc.STATE), np.float32), "tok": np.array([[BOARD, u, 1, 0, 0, 0, 0] for u in pairs[rng.integers(4)]], np.int16)} for _ in range(400)]
    base = Transformer(enc, width=32, heads=2, layers=1, drop=0.0)
    log = []
    model = pretrain(FillIn(base, enc), data[:320], data[320:], epochs=15, batch=32, lr=5e-3, device="cpu", log=log.append)
    assert model.best["right"] > 0.8                                    # its partner tells, unless that one is hidden too
    new = Transformer(enc, width=32, heads=2, layers=1)
    new.load_state_dict(encoder_of(model), strict=False)
    assert torch.equal(new.names.unit.weight, base.names.unit.weight)
    assert not any(k.startswith(("cand", "look", "out")) for k in encoder_of(model))


def test_the_pretrained_part_can_learn_slower(enc):
    def example(i):
        return {"state": np.ones(len(enc.STATE), np.float32), "tok": TOK, "cand": np.eye(2, len(CAND), dtype=np.float32), "past": np.zeros((0, 4), np.int16),
                "cand_id": np.array([[1, 5, 0, 0], [7, 0, 0, 0]], np.int16), "target": np.array([i % 2, 1 - i % 2], np.float32)}
    train, val = [example(i) for i in range(64)], [example(i) for i in range(32)]
    model = Transformer(enc, width=16, heads=2, layers=1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    fit(model, train, val, epochs=1, device="cpu", slow=0.0)
    after = model.state_dict()
    assert torch.equal(after["names.unit.weight"], before["names.unit.weight"]) and torch.equal(after["screen_norm.weight"], before["screen_norm.weight"])
    assert not torch.equal(after["out.1.weight"], before["out.1.weight"])
