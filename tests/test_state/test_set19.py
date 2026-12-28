"""What Set 19 changed for the state code (the set's data: scripts/fetch_metatft_set.py)."""
from src.state.encoder import StateEncoder
from src.state.game_data import load_game_data
from src.state.sequence import special_mode

G18, G19 = load_game_data("TFTSet18"), load_game_data("TFTSet19")


def test_each_set_has_its_own_extra_units():
    assert "Stonebark Tree" in G18.extra_units and "Stonebark Tree" not in G19.extra_units
    assert "Infernal Idol" in G19.extra_units and "Infernal Idol" not in G18.extra_units
    assert "Alpha Mark" in G18.items and "Alpha Mark" not in G19.items
    assert G18.canonical_unit("Small Furry Friend") == "Big Furry Friend"
    assert G19.canonical_unit("Small Furry Friend") == "Small Furry Friend"


def test_seven_costs_and_level_eleven_fit_the_vector():
    assert (G18.max_cost, G19.max_cost) == (5, 7) and (G18.max_level, G19.max_level) == (10, 11)
    enc = StateEncoder(G19)
    row = {"level": 11, "shop_slots": ["Baron Nashor", None, None, None, None],
           "board": [{"name": "Baron Nashor", "star": 1, "items": []}], "bench": []}
    v = dict(zip(enc.feature_names, enc.encode(row, has_board=True)))
    assert v["level"] == 1.0 and v["shop_slot_0_cost"] == 1.0 and v["board_cost_7"] > 0
    assert G19.slots("Baron Nashor") == 2


def test_set18_vector_keeps_its_size():
    assert StateEncoder(G18).size == 374


def test_star_attraction_is_a_normal_game():
    # Set 19's opening gives one 5-cost at 1-1 that can't be fielded until 4-6
    def rows(*names):
        return [{"frame": i, "stage": 1, "round_num": 2, "units_raw": [{"pos": f"s{k}", "name": n, "p": 0.95, "items": []}
                                                                     for k, n in enumerate(names)]} for i in range(5)]
    five = [n for n in G19.champion_names if G19.cost(n) == 5]
    four = [n for n in G19.champion_names if G19.cost(n) == 4]
    assert special_mode(rows(five[0]), G19) == (None, "")
    assert special_mode(rows(five[0], five[1]), G19)[0] == "choncc"
    assert special_mode(rows(four[0]), G19)[0] == "choncc"


def test_icon_names_of_another_set_are_not_used():
    assert G18.has_icon("Fae Emblem__2") and not G19.has_icon("Fae Emblem__2")
    assert G19.has_icon("Bloodthirster__2") and G19.has_icon("Reforger~2") and G19.has_icon("Jazz Emblem")
    assert G19.has_icon("item_031") and G19.has_icon("uitem_004")          # not named yet: kept


def test_a_costly_name_on_a_half_covered_shop_card_is_no_other_mode():
    """v2947419635/game_05: Olaf's card while he bought it read as Locke (4-cost) on 5 stage-1 frames; no price, no whole card."""
    def rows(kind, price):
        return [{"frame": f, "stage": 1, "round_num": 3, "shop_slots": ["Locke", None, "Varus", "Yunara", "Neeko"],
                 "shop_kinds": [kind, "champion", "champion", "champion", "champion"], "shop_prices": [price, 1, 1, 1, 1]} for f in range(5)]
    assert special_mode(rows(None, None), G19) == (None, "")
    assert special_mode(rows("champion", 4), G19)[0] == "choncc"                  # the card itself, seen whole


KDA = "Akali (K/DA)"


def test_a_form_belongs_to_its_own_champion_only():
    """Ekko carrying Akali's form (a misread renamed since) had her traits in 170 of 330 games (2026-12-28)."""
    ekko, akali = G19.champions["Ekko"].traits, G19.forms[KDA]
    assert set(ekko) != set(akali)
    assert G19.traits_of("Ekko", KDA) == tuple(ekko)
    assert G19.traits_of("Akali", KDA) == akali and G19.traits_of(KDA, KDA) == akali
    board = [{"name": "Ekko", "star": 1, "items": [], "form": KDA}]
    assert G19.trait_counts(["Ekko"], board) == {t: 1 for t in ekko}


def test_a_renamed_misread_gives_no_other_champion_its_form():
    from src.state.units import clean_units
    def unit(name, at, **k): return {"at": at, "name": name, "p": 0.95, "star": 1, "items": [], **k}
    rows = [{"frame": i, "time_sec": i / 2, "stage": 3, "round_num": 2, "home_board": True, "in_game": True, "timer_fill": 0.9 - i / 50,
             "units_raw": [unit("Ekko", "h03", **({"form": KDA} if i == 4 else {})), unit("Akali", "h05", form=KDA)]} for i in range(12)]
    out, _ = clean_units(rows, [6] * 12, G19)
    seen = {(u["name"], u.get("form")) for o in out for u in o["board"]}
    assert seen == {("Ekko", None), ("Akali", KDA)}
