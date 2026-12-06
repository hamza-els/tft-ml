# Action Reader Tests Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One test per untested rule of the action reader (`src/state/actions.py`), from hand-made rows.

**Architecture:** All tests go in `tests/test_state/test_actions.py`, built with its `_row(frame, gold, shop, bench=(), board=(), level=4, xp=0, need=10, planning=True, round_num=3)` helper (stage 2) and `GAME = load_game_data()`. Costs used: Yorick, Karma, Rakan, Akali, Kobuko, Varus, Leona 1g; Shen 2g; Azir, Diana 3g. Every unit set must stand on 2+ consecutive rows to count (the "settled" rule).

**Tech Stack:** Python 3.11, pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-action-reader-tests-design.md`

## Global Constraints

- Hand-made rows only; no frames, stored states or files outside git.
- No change to `actions.py` unless a test exposes a bug. A failing test is first checked against the game rule: if the test's expectation is wrong, fix the test; if the code is wrong, fix `actions.py` (only), re-run `python scripts/derive_actions.py` on the 11 full-frame VODs, and record the summary counts before/after for Hamza.
- Commits straight to `main`. Full suite green: `python -m pytest tests -q` (set `PYTHONIOENCODING=utf-8`).
- Each test's comment names the rule and, where one exists, the footage case it came from.

## Review Focus

1. A burst of rerolls bigger than the shop changes seen allow (more than 3 per change) must not be accepted as rerolls -> Task 2 `test_rerolls_capped_per_shop_change_seen`.
2. Gold rising while the shop turned over is not income (a sale or a free reroll) -> Task 2 `test_new_shop_with_gold_up_is_not_income`.
3. A level-up read across two levels must count the XP of the level in between -> Task 1 `test_xp_gain_across_levels`.
4. A unit appearing between rounds whose card the shop showed bought keeps `buy` with its slot -> Task 4 `test_between_rounds_unit_with_shop_card_is_a_buy`.
5. A re-read champion with gold moving is not a reread -> Task 3 `test_champion_change_with_gold_is_sell_and_buy`.

---

### Task 1: Helpers — XP gain, trusted gold, sell values of higher stars

**Files:**
- Test: `tests/test_state/test_actions.py` (import `_xp_gain` too)

**Interfaces:**
- Consumes: `_xp_gain(a: dict, b: dict, need: dict[int, int]) -> int | None`, `steady_gold(rows) -> list[int | None]`, `sell_value(cost, star) -> int`.

- [ ] **Step 1: Write the tests**

```python
NEED = {3: 6, 4: 10, 5: 20}
def test_xp_gain_same_level():          # same level: the XP difference
    assert _xp_gain({"level": 4, "xp_current": 2}, {"level": 4, "xp_current": 6}, NEED) == 4
def test_xp_gain_across_levels():       # 4 (2/10) -> 6 (3/..): 8 to finish 4, 20 for 5, 3 into 6
    assert _xp_gain({"level": 4, "xp_current": 2}, {"level": 6, "xp_current": 3}, NEED) == 31
def test_xp_gain_unknown_cases():
    assert _xp_gain({"level": 10, "xp_current": None}, {"level": 10, "xp_current": None}, NEED) == 0
    assert _xp_gain({"level": 5, "xp_current": 1}, {"level": 4, "xp_current": 1}, NEED) is None   # level read lower
    assert _xp_gain({"level": 3, "xp_current": 0}, {"level": 7, "xp_current": 0}, NEED) is None   # more than 3 up
    assert _xp_gain({"level": 4, "xp_current": None}, {"level": 4, "xp_current": 6}, NEED) is None
def test_steady_gold_distrusts_hidden_shop_and_huge_values():
    # rows: gold 20 shop shown; 400 shown; 20 with shop_visible False -> [20, None, None]
def test_sell_value_of_two_and_three_star_units():
    # selling a 2-star Shen (2g) gives 5, a 3-star Azir (3g) 26: through derive_actions (sell of a
    # 2-star Shen confirmed with gold +5), plus sell_value(2, 2) == 5 and sell_value(3, 3) == 26
```

- [ ] **Step 2: Run** `python -m pytest tests/test_state/test_actions.py -q` — expected: all pass (rules already in the code); a failure follows Global Constraints.
- [ ] **Step 3: Commit** `git commit -m "Tests: action reader helpers (XP gain, trusted gold, sell values)"`

### Task 2: Gold-check outcomes — rerolls, free rerolls, income, unexplained

**Files:**
- Test: `tests/test_state/test_actions.py`

**Interfaces:**
- Consumes: `derive_actions(rows, game) -> (actions: list[dict], stats: Counter)`; each action has `kind`, `confirmed`, `check` (the stretch status), and kind fields (`free`, `burst`, `gold`).

- [ ] **Step 1: Write the tests**

```python
def test_three_rerolls_between_two_readings():
    # gold 20 -> 14 with the shop changed once between the two readings (fast rolling):
    # kinds == [reroll]*3, all confirmed, at least two with "burst"
def test_rerolls_capped_per_shop_change_seen():
    # gold 20 -> 12 (4 rerolls) with one shop change seen: no 4 rerolls; the stretch is not "confirmed"
def test_gold_down_two_with_same_shop_is_no_reroll():
    # gold 20 -> 18, shop identical: no reroll action; stretch check == "unexplained"
def test_free_reroll_when_shop_turns_over_without_gold():
    # SHOP_A -> SHOP_B, gold 20 -> 20: one reroll with free True, check == "free_reroll"
def test_income_within_a_round():
    # gold 10 -> 13, shop and units unchanged: one action kind "income", gold == 3, confirmed
def test_new_shop_with_gold_up_is_not_income():
    # SHOP_A -> SHOP_B and gold 10 -> 13: no "income" action
```

- [ ] **Step 2: Run** the file — expected pass; failures follow Global Constraints.
- [ ] **Step 3: Commit** `git commit -m "Tests: action reader gold check (rerolls, free rerolls, income, unexplained)"`

### Task 3: Fixes and unit-set rules — gain, vanished, reread, swaps, skipped units, 3-stars

**Files:**
- Test: `tests/test_state/test_actions.py`

**Interfaces:**
- Consumes: `derive_actions` as in Task 2; `buy` actions carry `slot` when the shop showed the card, `check == "confirmed_fixed"` when a fix closed the stretch.

- [ ] **Step 1: Write the tests**

```python
def test_unit_that_came_free_is_a_gain():
    # Azir (3g) appears on the bench, no card of it in the shop, gold unchanged:
    # kind "gain" for Azir, check "confirmed_fixed"
def test_buy_seen_in_the_shop_is_never_made_free():
    # ZXj0GIXDaV0/game_03 7409: Karma bought from slot 1 (card empties) and gold rises 6 (a sale unseen):
    # the Karma action stays kind "buy" with slot 1
def test_unit_gone_without_gold_is_vanished():
    # Azir leaves the bench, gold unchanged: kind "vanished"
def test_champion_change_at_one_spot_without_gold_is_reread():
    # Lg5Nucgkfqo/game_04 18154: bench slot 0 Leona -> Rakan, gold unchanged: both actions kind "reread", unconfirmed
def test_champion_change_with_gold_is_sell_and_buy():
    # bench slot 0 Azir -> Karma (Karma's card empties), gold 10 -> 12 (+3 -1): [sell Azir, buy Karma], confirmed
def test_two_units_trading_places_are_swaps():
    # Azir h(3,3) <-> Karma h(3,4): two move_board actions, both swap True
def test_temporary_unknown_and_trait_units_make_no_actions():
    # appearing then gone: a unit with "temporary": True, "_unknown", "Lifebloom" (trait unit): actions == []
def test_three_two_stars_become_a_three_star():
    # two 2-star Yorick on the bench + one Yorick card bought + 2 one-stars standing: 3-star appears,
    # star_up star 3, buys of Yorick confirmed, no sell
```

- [ ] **Step 2: Run** the file — expected pass; failures follow Global Constraints.
- [ ] **Step 3: Commit** `git commit -m "Tests: action reader fixes and unit-set rules"`

### Task 4: Round boundaries, XP level-ups, special cards with XP

**Files:**
- Test: `tests/test_state/test_actions.py`

**Interfaces:**
- Consumes: `derive_actions`; `gain` actions between rounds carry `source == "between_rounds"`; `buy_special` carries `cost`, `slot`, `xp`.

- [ ] **Step 1: Write the tests**

```python
def test_between_rounds_unit_without_shop_card_is_a_gain():
    # round_num 3 -> 4, Azir appears, no card bought: kind "gain", source "between_rounds"
def test_between_rounds_unit_with_shop_card_is_a_buy():
    # round_num 3 -> 4, Karma's card empties and Karma appears: kind "buy", slot set
def test_xp_buy_that_levels_up():
    # level 4 xp 8/10 -> level 5 xp 2/20, gold 20 -> 16: one buy_xp with level 5, confirmed
def test_special_card_that_gives_xp():
    # Bronze Spoon (3g = 4 XP): slot 4 empty, gold 10 -> 7 with XP +4, then the slot refills:
    # one buy_special cost 3 xp 4, no buy_xp
def test_gold_drop_over_four_is_not_a_special_card():
    # same as test_special_shop_card_bought but gold 9 -> 3: no buy_special
```

- [ ] **Step 2: Run** the file — expected pass; failures follow Global Constraints.
- [ ] **Step 3: Commit** `git commit -m "Tests: action reader round boundaries, XP level-ups, special cards"`

### Task 5: Superpowers note in CLAUDE.md and the full suite

**Files:**
- Modify: `CLAUDE.md` (new short section after "Owner: Hamza ...": "## Working method (superpowers plugin, 2026-12-05)")

- [ ] **Step 1:** Add the section, 5 lines: specs in `docs/superpowers/specs/`, plans in `docs/superpowers/plans/`; tests first for changes, a failing test for every bug found; evidence before "done" (counts, by-eye checks, what wasn't verified); commits stay on `main` (this file overrides the plugin's branch workflow); the coverage pass goes module by module, each with a short design (action reader done 2026-12-05; next: items over time, cleaning rules, purchases, augment timing).
- [ ] **Step 2: Run** `python -m pytest tests -q` — expected: all pass.
- [ ] **Step 3: Commit** `git add CLAUDE.md docs/superpowers && git commit -m "Superpowers working method; action reader test spec and plan"`
