"""The item check: a random sample of slots shown with the reader's own answer (label_items.py --check)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.label_items import check_queue, check_score, reading_first

INDEX = {"old": {"guess": "Red Buff"}, "a": {"read": "Red Buff"}, "b": {"read": "_none"}, "c": {"read": "K/DA Emblem"}}


def test_only_the_samples_open_crops_are_shown():
    assert check_queue(INDEX, {"b": "_none"}) == ["a", "c"]


def test_the_readers_answer_is_the_first_guess():
    g = [("Red Buff", .7), ("Void Staff", .5), ("K/DA Emblem", .4)]
    assert [n for n, _ in reading_first(g, INDEX["c"], 3)] == ["K/DA Emblem", "Red Buff", "Void Staff"]
    assert reading_first(g, INDEX["old"], 3) == g


def test_score_counts_right_wrong_missed_and_made_up_items():
    index = {**INDEX, "d": {"read": "_none"}, "e": {"read": "Void Staff"}, "f": {"read": "Void Staff"}, "g": {"read": "Void Staff"}}
    labels = {"old": "x", "a": "Red Buff", "b": "_none", "c": "Heartsteel Emblem", "d": "Red Buff", "e": "_none", "f": "_covered", "g": "_unknown"}
    s = check_score(index, labels)
    assert (s["items"], s["right"], s["missed"], s["empty"], s["made up"]) == (3, 1, 1, 2, 1)
    assert s["wrong"] == [("c", "K/DA Emblem", "Heartsteel Emblem"), ("d", "_none", "Red Buff"), ("e", "Void Staff", "_none")]
