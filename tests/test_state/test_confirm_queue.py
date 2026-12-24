"""The pages of scripts/confirm_units.py (no window involved)."""
import json

from scripts.confirm_units import NONE, Session


def queue(**names):
    return {f"{n}{i}.jpg": {"name": n, "how": "bought" if i < 2 else "learned", "p": 1 - i / 100, "alt": ["Jax"], "unit": i}
            for n, k in names.items() for i in range(k)}


def session(tmp_path, q, per_page=4):
    return Session(q, tmp_path / "labels.json", per_page=per_page)


def test_a_page_is_one_champion_and_bought_ones_come_first(tmp_path):
    s = session(tmp_path, queue(Lulu=6, Ahri=2))
    page = s.page()
    assert len({s.queue[f]["name"] for f in page}) == 1
    lulu = page if s.queue[page[0]]["name"] == "Lulu" else s.pages[1]
    assert [s.queue[f]["how"] for f in lulu[:3]] == ["bought", "bought", "learned"]


def test_confirming_saves_the_unmarked_and_keeps_the_marked_for_later(tmp_path):
    s = session(tmp_path, queue(Lulu=4))
    s.mark("Lulu2.jpg")
    s.confirm()
    assert json.loads((tmp_path / "labels.json").read_text()) == {"Lulu0.jpg": "Lulu", "Lulu1.jpg": "Lulu", "Lulu3.jpg": "Lulu"}
    assert s.page() is None and s.to_fix() == "Lulu2.jpg"
    s.fix("Lulu2.jpg", "Jax")
    assert json.loads((tmp_path / "labels.json").read_text())["Lulu2.jpg"] == "Jax" and s.to_fix() is None


def test_marks_survive_a_restart_and_other_labels_stay(tmp_path):
    (tmp_path / "labels.json").write_text(json.dumps({"old.jpg": "Vi"}))
    s = session(tmp_path, queue(Lulu=4))
    s.mark("Lulu1.jpg")
    s.confirm()
    again = session(tmp_path, queue(Lulu=4))
    assert again.page() is None and again.to_fix() == "Lulu1.jpg"
    assert json.loads((tmp_path / "labels.json").read_text())["old.jpg"] == "Vi"


def test_going_back_takes_the_page_back(tmp_path):
    s = session(tmp_path, queue(Lulu=4))
    s.mark("Lulu0.jpg")
    first = s.page()
    s.confirm()
    s.back()
    assert s.page() == first and s.marked == {"Lulu0.jpg"}
    assert json.loads((tmp_path / "labels.json").read_text()) == {}


def test_not_a_unit_is_a_label(tmp_path):
    s = session(tmp_path, queue(Lulu=1))
    s.mark("Lulu0.jpg")
    s.confirm()
    s.fix("Lulu0.jpg", NONE)
    assert json.loads((tmp_path / "labels.json").read_text()) == {"Lulu0.jpg": "_none"}


def _cand(name, unit, game, how="learned", n=0, seen=9):
    return {"name": name, "unit": unit, "g": game, "how": how, "n": n, "seen": seen, "p": 0.9}


def test_the_queue_holds_a_few_pages_per_champion_from_all_games():
    """20 games give thousands of pictures; the first look of every unit and all games come first."""
    from scripts.infer_unit_labels import choose
    cands = [_cand("Lulu", u, g, n=n) for g in range(3) for u in range(g * 100, g * 100 + 40) for n in range(4)]
    kept = choose(cands, per_champion=60)
    assert len(kept) == 60
    assert {k["g"] for k in kept} == {0, 1, 2} and all(k["n"] == 0 for k in kept)
    assert max(sum(k["g"] == g for k in kept) for g in range(3)) == 20


def test_bought_units_come_first_and_a_unit_seen_once_is_left_out():
    from scripts.infer_unit_labels import choose
    cands = [_cand("Lulu", u, 0) for u in range(50)] + [_cand("Lulu", 99, 1, how="bought"), _cand("Lulu", 98, 1, seen=1), _cand("Jax", 97, 1, how="bought", seen=1)]
    kept = choose(cands, per_champion=10)
    assert 99 in {k["unit"] for k in kept} and 97 in {k["unit"] for k in kept} and 98 not in {k["unit"] for k in kept}


def test_unsure_guesses_wait_for_a_later_round():
    """First Set 19 VOD: guesses under ~0.7 were mostly wrong by eye."""
    from scripts.infer_unit_labels import choose
    unsure = [_cand("Lulu", 1, 0) | {"p": 0.4}, _cand("Lulu", 2, 0, how="bought") | {"p": 0.1}, _cand("Lulu", 3, 0)]
    assert {k["unit"] for k in choose(unsure)} == {2, 3}


def test_confirmed_pictures_name_their_unit():
    """What Hamza confirmed beats the purchase, and is learned from; "not a unit" and "can't tell" name nothing."""
    from scripts.infer_unit_labels import confirmed_name
    assert confirmed_name(["Jax", "Jax", None]) == "Jax"
    assert confirmed_name([None, "_none", "_unknown"]) is None
    assert confirmed_name(["Jax", "Lulu"]) is None          # two champions in one unit: the following slipped
