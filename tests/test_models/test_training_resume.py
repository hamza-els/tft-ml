"""A training cut off in the middle goes on from its last finished epoch as if nothing had happened (Colab sessions end)."""

import numpy as np
import pytest
import torch

from src.models.next_action.examples import CAND, Encoder
from src.models.next_action.models import Transformer
from src.models.next_action.training import fit
from src.state.game_data import load_game_data


class Cut(Exception):
    pass


@pytest.fixture(scope="module")
def enc():
    return Encoder(load_game_data("TFTSet18"))


def _examples(enc, n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        cand = rng.normal(size=(4, len(enc.CAND))).astype(np.float32)
        out.append({"state": rng.normal(size=len(enc.STATE)).astype(np.float32), "cand": cand, "cand_id": np.zeros((4, 4), np.int16),
                    "tok": np.zeros((0, 7), np.int16), "past": np.zeros((0, 4), np.int16),
                    "target": (np.arange(4) == cand[:, 0].argmax()).astype(np.float32)})
    return out


def _train(enc, path, stop_after=None, epochs=4):
    torch.manual_seed(3)
    seen = []

    def log(line):
        seen.append(line)

    def saved(epoch):
        if epoch == stop_after:
            raise Cut

    model = Transformer(enc, width=16, heads=2, layers=1)
    model = fit(model, _examples(enc, 40, 0), _examples(enc, 16, 1), epochs=epochs, batch=8, device="cpu", lr=1e-2, decay=True,
                log=log, save=path, saved=saved)
    return model, seen


def test_goes_on_after_a_cut_exactly_as_without_one(enc, tmp_path):
    whole, all_lines = _train(enc, tmp_path / "whole.pt")
    with pytest.raises(Cut):
        _train(enc, tmp_path / "cut.pt", stop_after=2)
    again, lines = _train(enc, tmp_path / "cut.pt")
    assert lines == all_lines[2:]
    assert again.best == whole.best
    for a, b in zip(whole.state_dict().values(), again.state_dict().values()):
        assert torch.equal(a, b)


def test_a_finished_training_is_not_trained_again(enc, tmp_path):
    first, _ = _train(enc, tmp_path / "done.pt")
    second, lines = _train(enc, tmp_path / "done.pt")
    assert lines == []
    assert second.best == first.best
    assert all(torch.equal(a, b) for a, b in zip(first.state_dict().values(), second.state_dict().values()))


def test_a_half_written_save_does_not_replace_the_good_one(enc, tmp_path):
    with pytest.raises(Cut):
        _train(enc, tmp_path / "run.pt", stop_after=2)
    (tmp_path / "run.pt.new").write_bytes(b"cut off while writing")
    model, lines = _train(enc, tmp_path / "run.pt")
    assert len(lines) == 2 and model.best


def test_a_save_of_another_training_is_refused(enc, tmp_path):
    with pytest.raises(Cut):
        _train(enc, tmp_path / "run.pt", stop_after=2)
    with pytest.raises(ValueError, match="another training"):
        _train(enc, tmp_path / "run.pt", epochs=9)


def test_weight_decay_can_be_set_and_is_a_hundredth_otherwise(enc):
    def size(**k):
        torch.manual_seed(3)
        model = fit(Transformer(enc, width=16, heads=2, layers=1), _examples(enc, 40, 0), _examples(enc, 16, 1), epochs=2, batch=8, device="cpu", lr=1e-2, **k)
        return sum(p.square().sum().item() for p in model.parameters())
    assert size() == size(wd=0.01)
    assert size(wd=5.0) < size()
