"""Which crops scripts/train_unit_classifier.py keeps out of training."""

from scripts.train_unit_classifier import held_out


def test_holdout_by_game_number_or_by_named_games():
    crop, auto = "Cu-Mg0jpCSs__game_02__f000100__s3__slot.jpg", "kLX5YxRApcc__game_01__000100__s3__home+0.jpg"
    assert held_out(crop, "game_02", None) and not held_out(auto, "game_02", None)
    games = ["kLX5YxRApcc/game_01"]
    assert held_out(auto, "game_02", games) and not held_out(crop, "game_02", games)


def test_vod_ids_with_underscores():
    assert held_out("QLRxiF-_y_4__game_01__f1__s0.jpg", "game_02", ["QLRxiF-_y_4/game_01"])
    assert held_out("--ppQShtXow__game_02__f1__s0.jpg", "game_02", None)


def test_batches_prepared_ahead_come_out_in_the_same_order():
    import random
    import pytest
    from scripts.train_unit_classifier import prefetch

    def numbers(seed):
        rng = random.Random(seed)
        yield from (rng.random() for _ in range(200))

    assert list(prefetch(numbers(3), 4)) == list(numbers(3))

    def broken():
        yield 1
        raise ValueError("bad crop")

    with pytest.raises(ValueError):
        list(prefetch(broken(), 4))


def test_bench_slot_model_never_replaces_the_unit_model():
    # trained with the bar-less bench crops the model is worse on units with a health bar (95.2 -> 94.2% on
    # 7 unseen games): it reads the bench by slot only and has a file of its own
    from pathlib import Path
    from scripts.train_unit_classifier import final_path
    from src.vision.unit_classifier import SLOT_WEIGHTS, WEIGHTS
    assert final_path(auto_bench=False, out=None) == WEIGHTS
    assert final_path(auto_bench=True, out=None) == SLOT_WEIGHTS != WEIGHTS
    assert final_path(auto_bench=True, out=Path("x.pt")) == Path("x.pt")
