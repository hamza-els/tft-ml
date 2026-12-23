# Bench read by slot, without health bars (and anvils)

2026-12-22. Hamza: "Do the new bench reading, including the anvil stuff I had started on, and see how
that affects the sell numbers, as well as how it holds up to the old stuff."

## Intent

Units are found by their health bar. Mid-fight the game hides most bench bars, so a unit sold during a
fight is only missed at the next planning phase, where its gold can't be told from income. The slots stand
still, so each can be read by position: champion, bench object (anvil) or empty.

## Goals

- Every bench slot read on every own-board or away-fight frame, bar or no bar.
- An empty slot in a fight becomes evidence (a unit left), which it is not today.
- Anvils recognised as such, never as a champion or as an empty slot.
- The action reader sees bench units leave and arrive during fights.
- Measured on the 6 sample games and the 2 fps clip only, with a model that never saw those games.

## Non-goals

- No re-read of the stored VODs and no change to the saved model until Hamza accepts the result.
- The board mid-fight stays unread.

## Approaches

1. **Classify the fixed slot window (picked).** Labels, anvil classes and per-game bench fit exist already.
2. A separate empty / unit / anvil model first, then the champion model: two models to train, and the
   one model already knows these classes.
3. Picture change per slot, no model: tells that a slot changed, not what stands there; walking Little
   Legends and effects change it too.

## Parts

1. **Training crops** (`build_auto_bench_labels.py`): cut again with each game's fitted bench (the 2026-11-25
   crops predate it, ~15 px off), into a new folder. An "empty" slot the model takes for an anvil is left out
   (the bar reader can't see anvils, so "empty" there is not known).
2. **Trainer**: `--holdout-games VOD/game_XX ...` keeps whole games out, and `--out` saves elsewhere.
3. **Reader** (`UnitReader.read_slots`): `bench_slots` per row, nine `[name, p]` or None (tooltip or panel).
   Bar readings stay as they are: where a bar is found it wins (it also gives star and items).
4. **Cleaning**: in a fight, a slot without a bar takes its slot reading: a sure champion is a unit there, a
   sure `_none` or anvil is an empty slot, anything else stays "no evidence" as today. Away fights only where
   the bench matches his own, as today. Anvils go to `bench_objects`.
5. **Action reader**: fight frames count for the bench when it was read by slot; the board is carried.

## Checks

- Held-out crops: bar crops (old model's test) must not get worse; bar-less units, empty slots, anvils.
- 6 games: actions before / after as total and exact; bench read per frame; planning bench unchanged.
- New sells looked at on the frames; whatever is wrong is reported.
