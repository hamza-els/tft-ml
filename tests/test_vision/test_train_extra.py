"""Extra crop folders (--extra): machine-made labels kept apart from Hamza's, learnt by the unit model too."""

import json

import cv2
import numpy as np

from scripts.train_unit_classifier import load_extra


def folder(tmp_path, name, labels):
    d = tmp_path / name
    (d / "images").mkdir(parents=True)
    for f in labels:
        cv2.imwrite(str(d / "images" / f), np.zeros((8, 6, 3), np.uint8))
    (d / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    return d


def test_extra_folders_are_split_into_training_and_the_games_kept_out(tmp_path):
    a = folder(tmp_path, "a", {"V__game_00__000001__h11.png": "Jax", "V__game_02__000002__h11.png": "Vi"})
    b = folder(tmp_path, "b", {"V__game_01__000003__h12.png": "Dr. Mundo"})
    learn, held = load_extra([a, b], lambda f: "__game_02__" in f)
    assert [(e[1], e[2]) for e in learn] == [("Jax", "game_00"), ("Dr. Mundo", "game_01")]
    assert [e[1] for e in held] == ["Vi"]


def test_no_extra_folder_changes_nothing():
    assert load_extra([], lambda f: False) == ([], [])
