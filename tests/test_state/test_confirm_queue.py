"""The pages of scripts/confirm_units.py (no window involved)."""
import json
import re

import pytest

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


# the marked pictures, one by one

def marked(tmp_path, units, index=None):
    """A session whose pages are done and whose pictures p0, p1, ... (of these units) are all marked wrong."""
    q = {f"p{i}.jpg": {"name": "Lulu", "how": "learned", "p": 0.9, "alt": ["Jax", "Vi", "Ahri"], "unit": u} for i, u in enumerate(units)}
    s = Session(q, tmp_path / "labels.json", index=index)
    for f in s.page():
        s.mark(f)
    s.confirm()
    return s


def saved(tmp_path):
    return json.loads((tmp_path / "labels.json").read_text())


def test_pictures_of_one_unit_follow_each_other(tmp_path):
    marked(tmp_path, [1, 2, 1, 3, 2])
    s = Session(_reload(tmp_path, [1, 2, 1, 3, 2]), tmp_path / "labels.json")
    assert s.fixes == ["p0.jpg", "p2.jpg", "p1.jpg", "p4.jpg", "p3.jpg"]


def _reload(tmp_path, units):
    return {f"p{i}.jpg": {"name": "Lulu", "how": "learned", "p": 0.9, "alt": ["Jax", "Vi", "Ahri"], "unit": u} for i, u in enumerate(units)}


def test_the_name_given_to_a_unit_is_suggested_first_for_its_other_pictures(tmp_path):
    s = marked(tmp_path, [1, 1, 2])
    assert s.suggestions("p1.jpg") == ["Jax", "Vi", "Ahri"]
    s.fix("p0.jpg", "Zoe")
    assert s.suggestions("p1.jpg") == ["Zoe", "Jax", "Vi", "Ahri"]
    assert s.suggestions("p2.jpg") == ["Jax", "Vi", "Ahri"]
    s.unfix()
    s.fix("p0.jpg", "Vi")
    assert s.suggestions("p1.jpg") == ["Vi", "Jax", "Ahri"]


def test_not_a_unit_is_not_suggested(tmp_path):
    s = marked(tmp_path, [1, 1])
    s.fix("p0.jpg", NONE)
    assert s.suggestions("p1.jpg") == ["Jax", "Vi", "Ahri"]


def test_a_skipped_picture_comes_last(tmp_path):
    s = marked(tmp_path, [1, 2, 3])
    s.skip_fix()
    assert s.fixes == ["p1.jpg", "p2.jpg", "p0.jpg"]


def test_wrong_frame_marks_every_unlabelled_picture_of_the_frame_and_is_one_undo(tmp_path):
    index = {"p0.jpg": {"frame_path": "a"}, "p1.jpg": {"frame_path": "b"}, "p2.jpg": {"frame_path": "a"},
             "other.jpg": {"frame_path": "a"}, "named.jpg": {"frame_path": "a"}}
    (tmp_path / "labels.json").write_text(json.dumps({"named.jpg": "Vi"}))
    s = marked(tmp_path, [1, 2, 3], index)
    s.wrong_frame()
    assert saved(tmp_path) == {"named.jpg": "Vi", "p0.jpg": "_wrong_frame", "p2.jpg": "_wrong_frame", "other.jpg": "_wrong_frame"}
    assert s.fixes == ["p1.jpg"]
    s.unfix()
    assert saved(tmp_path) == {"named.jpg": "Vi"} and s.fixes == ["p0.jpg", "p1.jpg", "p2.jpg"]


@pytest.fixture
def window(tmp_path):
    import tkinter as tk
    from scripts.confirm_units import Window
    s = marked(tmp_path, [1, 1, 2])
    for left in (2, 1, 0):          # Windows now and then fails to open a second Tk in one process
        try:
            w = Window(s, hidden=True)
            break
        except tk.TclError:
            if not left:
                raise
    yield w
    w.root.destroy()


def test_typing_lists_the_closest_names_and_enter_takes_the_first(window, tmp_path):
    window.query.set("nidale")
    assert window.results[0] == "Nidalee"
    window.enter()
    assert saved(tmp_path) == {"p0.jpg": "Nidalee"} and window.query.get() == ""


def test_a_number_takes_that_result_or_that_guess_when_nothing_is_typed(window, tmp_path):
    window.query.set("lu")
    second = window.results[1]
    window.pick(2)
    window.pick(3)                          # nothing typed: Lulu's unit is `second`, then Jax, Vi
    assert saved(tmp_path) == {"p0.jpg": second, "p1.jpg": "Vi"}


def test_enter_on_an_empty_box_takes_the_first_guess(window, tmp_path):
    window.enter()
    assert saved(tmp_path) == {"p0.jpg": "Jax"}


def test_enter_on_nonsense_names_nothing(window, tmp_path):
    window.query.set("qqqqqqxx")
    window.enter()
    assert saved(tmp_path) == {}


def _press(window, key):
    """
    What Tk does for a key pressed in the search box: the box's own binding, then Entry's, the window's and
    everybody's, until one says break. A hidden window gets no real key events, and a shown one would take
    the keyboard from whoever is at the computer.
    """
    tk, box = window.root.tk, window.entry
    char = key if len(key) == 1 else "\b" if key == "<BackSpace>" else "{}"
    for tag in box.bindtags():
        for seq in (key, f"<Key-{key}>", "<Key>") if len(key) == 1 else (key,):
            script = str(tk.call("bind", tag, seq))
            if script:
                script = re.sub("%(.)", lambda m: {"W": str(box), "A": char, "K": key.strip("<>")}.get(m[1], "0"), script)
                if tk.eval("catch {%s}" % script) == "3":      # break
                    return
                break
    window.root.update_idletasks()


def test_the_keys(window, tmp_path):
    def press(*keys):
        for k in keys:
            _press(window, k)
    press("l", "u")
    assert window.query.get() == "lu"
    second = window.results[1]
    press("2")                         # takes the second name, isn't typed
    assert saved(tmp_path) == {"p0.jpg": second} and window.query.get() == ""
    press("s", "<BackSpace>")          # deletes the letter only
    assert saved(tmp_path) == {"p0.jpg": second} and window.query.get() == ""
    press("<BackSpace>")
    assert saved(tmp_path) == {}
    press("<F2>")
    assert saved(tmp_path) == {"p0.jpg": "Vi"}
    press("<Control-z>")
    press("<Escape>")
    assert saved(tmp_path) == {} and window.s.fixes == ["p1.jpg", "p2.jpg", "p0.jpg"]
    press("<Tab>")
    press("<Shift-Tab>")
    press("<Return>")
    assert saved(tmp_path) == {"p1.jpg": "_none", "p2.jpg": "_unknown", "p0.jpg": "Jax"}


# a finished champion once more (--again NAME)

def again(tmp_path):
    """Two confirmed Rakans, one Lucian named Rakan by hand, one Jax, and one Vi marked wrong, still without a name."""
    q = {f"{n}{i}.jpg": {"name": n, "how": "learned", "p": 0.9, "alt": ["Zoe"], "unit": f"{n}{i}"}
         for n, k in {"Rakan": 2, "Lucian": 1, "Jax": 1, "Vi": 1}.items() for i in range(k)}
    (tmp_path / "labels.json").write_text(json.dumps({"Rakan0.jpg": "Rakan", "Rakan1.jpg": "Rakan", "Lucian0.jpg": "Rakan", "Jax0.jpg": "Jax"}))
    (tmp_path / "marked_wrong.json").write_text(json.dumps({"Lucian0.jpg": "Lucian", "Vi0.jpg": "Vi"}))
    return q, Session(q, tmp_path / "labels.json", again="Rakan")


def test_again_shows_every_picture_with_that_name_and_opening_it_changes_nothing(tmp_path):
    before = tmp_path / "labels.json"
    _, s = again(tmp_path)
    assert len(s.pages) == 1 and set(s.page()) == {"Rakan0.jpg", "Rakan1.jpg", "Lucian0.jpg"}
    assert {s.queue[f]["name"] for f in s.page()} == {"Rakan"}
    assert len(json.loads(before.read_text())) == 4


def test_again_marked_pictures_lose_the_name_and_are_named_first(tmp_path):
    q, s = again(tmp_path)
    s.mark("Rakan1.jpg"), s.mark("Lucian0.jpg")
    s.confirm()
    assert saved(tmp_path) == {"Rakan0.jpg": "Rakan", "Jax0.jpg": "Jax"}
    assert set(s.fixes[:2]) == {"Rakan1.jpg", "Lucian0.jpg"} and s.fixes[2:] == ["Vi0.jpg"]
    later = Session(q, tmp_path / "labels.json")         # closed before naming them: still to name, on no page
    assert later.page() is None and set(later.fixes) == {"Rakan1.jpg", "Lucian0.jpg", "Vi0.jpg"}


def test_again_going_back_puts_the_names_back(tmp_path):
    _, s = again(tmp_path)
    labels, wrong = saved(tmp_path), json.loads((tmp_path / "marked_wrong.json").read_text())
    s.mark("Rakan1.jpg")
    s.confirm()
    s.back()
    assert saved(tmp_path) == labels and json.loads((tmp_path / "marked_wrong.json").read_text()) == wrong
    assert s.marked == {"Rakan1.jpg"} and s.fixes == ["Vi0.jpg"]


def test_without_naming_the_marked_ones_are_only_left_out(tmp_path):
    s = Session(queue(Lulu=4), tmp_path / "labels.json", per_page=4, naming=False)
    s.mark("Lulu2.jpg")
    s.confirm()
    assert "Lulu2.jpg" not in json.loads((tmp_path / "labels.json").read_text()) and s.to_fix() is None
    again = Session(queue(Lulu=4), tmp_path / "labels.json", per_page=4, naming=False)
    assert again.page() is None and again.to_fix() is None
