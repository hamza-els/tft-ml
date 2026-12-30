# Live overlay: the model's best moves while playing

Hamza, 2026-12-26 ("one line at the top", one screen) and 2026-12-30 ("start on the overlay").

**Run it:** `python scripts/live_advice.py --screen`, before or during a game; Ctrl+C in that terminal ends it. On a recording: `--video FILE --start 600 --seconds 60 [--save-dir DIR]`.

## How it works

| Part | File |
|---|---|
| Newest picture of the screen (ffmpeg, Windows' desktop duplication), late ones dropped | `src/live/capture.py` |
| A 1920x1200 screen as the 1920x1080 stream the readers know | `src/live/screen.py` |
| Picture -> raw row, with the pipeline's own readers | `src/live/reader.py` (`read_units.read_row_units`) |
| Raw rows so far -> cleaned state and its history, with the pipeline's own cleaning, over the last 300 rows | `src/live/state.py` |
| State -> likeliest moves -> one line | `src/live/advice.py` |
| The line, left of the round's timer (56, 6) | `src/live/window.py` |

- Model: `play_v4_state_0.pt` (whole-round learning on the distance). `--weights` for another.
- In a fight nothing goes on or off the board. Another best move is shown once two frames agree; one that can't be done any more goes at once.
- It only looks and shows: no clicks, no keys, no game memory. The window is an ordinary one and is hidden from nothing, so it also shows in screenshots and recordings.

## Checked (2026-12-30)

- **Knowing only the past costs nothing measurable:** 72 decisions of 6 validation games, first guess 51% live against 50% with the finished game's states; the same best move on 85%. Board equal 85%, bench 96%, gold and level 100%.
- **The history has to be there:** without it the first guess falls from 62 to 49% (1,500 decisions).
- **Hamza's recording:** one planning frame compared by eye (3-2): board, items, bench, shop, gold, HP, XP and augments as in the picture.
- **The line doesn't disturb the reading:** 84 frames read with and without it, no field differs.
- **Speed:** ~100 ms a frame (slowest tenth ~200) with a training on the same card, so 2 pictures a second leave room.
- `--screen` from start to end with the recording in place of the screen.

## Not checked

- A real game: whether the line shows over the game in full screen, and what it costs in frames per second.
- Rounds before 3-1 and late boards on his screen; other arenas. The trait panel was weak on his screen on 2026-12-27.

## Next

1. A real game by Hamza.
2. Augment and item choices (`augment_offers.py`, `item_offers.py` read the cards; the line is empty during a choice).
3. The bench in away fights (now remembered from before the fight).
4. The whole plan up to the next reroll instead of single moves, then the judge's choice.
