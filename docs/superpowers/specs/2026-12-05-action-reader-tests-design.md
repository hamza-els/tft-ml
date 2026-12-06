# Action reader tests (test-coverage pass, part 1)

2026-12-05. Hamza: bring the project to the superpowers plugin's way of working, including a
test-coverage pass, built from hand-made rows, starting with the action reader.

## Intent

The action reader (`src/state/actions.py`, the current priority) has been checked mostly by eye and by
the gold-check counts on 79 games. Pin each of its rules with a small test so later accuracy work
can change it safely and any rule that is wrong shows up as a failing test.

## Goals

- One test per rule of `derive_actions` and its helpers that has no test today (list below).
- Built from hand-made cleaned rows with the existing `_row` helper in
  `tests/test_state/test_actions.py`, like the 11 tests already there. No frames or stored states.
- Each test's name says the rule; the comment cites the footage case where the rule came from.

## Non-goals

- No change to what the reader does unless a test exposes a bug (then see Constraints).
- Other modules (items over time, cleaning, purchases, augment timing) come later, each with its own
  short design.
- No coverage tool or threshold.

## Anti-goals

- Tests that copy the code's arithmetic instead of stating the game's rule (a test that would still pass
  if the rule were wrong).
- Slow tests or tests needing files outside git.

## Rules to pin (untested today)

1. `_xp_gain`: same level; a level-up across one or more levels with the read XP table; level 10 = 0;
   level read lower, or more than 3 up = unknown.
2. An XP buy that levels up (XP wraps) is one `buy_xp` with the level reached.
3. Rerolls: several between two readings (a burst, up to 3 per shop change seen); gold down 2 with the
   same shop is no reroll.
4. Free reroll: the shop turns over and the gold doesn't move -> `reroll` with `free`, stretch
   `free_reroll`.
5. Income: gold up within a round with no action -> `income` with the amount.
6. Fixes: a bought unit that came for free -> `gain` (stretch `confirmed_fixed`); a buy whose shop card
   was seen bought is never made free.
7. A unit gone with no gold back -> `vanished`.
8. Gold that no fix can close -> stretch `unexplained`.
9. Between rounds: a new unit with no shop card bought -> `gain` (`between_rounds`); with one -> `buy`.
10. A champion turning into another at the same spot, no gold moving -> both `reread`.
11. Rows with the sell panel (unit in the hand) are no evidence for units.
12. Temporary units, `_unknown` / `_none` and trait units are left out of the unit sets.
13. Two units trading places -> both moves marked `swap`.
14. `steady_gold`: gold above 300, gold with the shop bar hidden -> not trusted.
15. Special cards: one that gives 4 XP for a price other than 4 is a card with `xp`; a drop over 4 gold is not.
16. A 3-star from three 2-stars (weights 1/3/9); selling a 2-star gives its sell value.

## Constraints

- Test first where a test can fail: write it, run it, see it fail or pass. A test that fails on today's
  code is a found bug: confirm by reasoning and, if possible, a footage case, then fix
  (`actions.py` only), re-run `derive_actions.py` on the 11 full-frame VODs and report the counts
  before/after. Hamza sees every behaviour change.
- Commits straight to `main` (CLAUDE.md rule overrides the plugin's branch workflow).
- Full suite stays green (`python -m pytest tests -q`).

## Approaches

- **Hand-made rows** (picked by Hamza): small made-up rows per rule, in git, fast, run anywhere.
- Real rounds from the Round Review: truer to footage, but states/frames are not in git, so the tests
  would be skipped elsewhere or once frames are deleted. Not picked.
- Mix: not picked; real-data checks stay what they are (the gold-check counts, the review page).

## Left to the builder

- Exact row sequences per test; whether to split the file (keep one file unless it passes ~600 lines).
