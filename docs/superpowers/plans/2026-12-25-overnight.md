# Overnight run, 2026-12-25 (Hamza's order, 03:00)

Goal: by morning everything ready to delete all frames and collect only data. The last accuracy round before the full
collection run. Also: are Twitch downloads better than YouTube's?

1. Twitch: speed, quality, how far back, same reading as YouTube's copy of the same stream.
2. Accuracy without labels: the same moments read from two encodings (Twitch and YouTube); trait panel; proven actions.
3. Better models from the machine's own evidence (panel, purchases, tracks), tested on whole VODs held out.
4. A collection mode that keeps no frames: each game's frames go once it is read; a small store of pictures stays
   (unit, item and augment crops, a few whole frames), enough to check, label and retrain.
5. Try that mode on one new VOD end to end, timed.
6. Reread the 53 games with the final models while their frames exist, clean, fill the picture store.
7. Report. **Nothing is deleted tonight**: Hamza decides on the frames in the morning.

Not covered: pushing to GitHub, YouTube cookies, deleting anything of Set 19.

## Progress
- Twitch: no login, no bot check, ~12.5 MB/s (YouTube ~4), 1080p60 at 6.4 Mbit/s (22 GB for 8.5 h; YouTube 14.5 GB). 55 recordings,
  327 h, about two months back. v2967263197 is 9UQXNhcp0Xc, same start to within 0.25 s.
- Twitch against YouTube, the same stream read from both: of 9,102 sure unit names none differs. A 5.4 h recording (15 GB) took 19 min.
- `scripts/list_vods.py` lists the channel's recordings not collected yet; `process_vods.py` takes Twitch links as they are.
- `scripts/thin_frames.py` / `process_vods.py --thin-frames`: a finished VOD keeps ~25 frames a game. Dry run on the six VODs:
  156,153 frames -> ~1,324. Nothing deleted.
- HP is read digit by digit on every frame (`src/vision/hp_digits.py`), no longer by OCR once a round. Six games: 9 rounds known
  wrong before instead of 82, the full list of seven others on 94-99.6% of frames in five games, 84% in one (64-88% before).
- Planning: a round's fight starts at its "Combat" countdown (the timer refills and drains in ~4 s), at a set time in the round
  (`arena.FIGHT_STARTS`). About 1,000 own-board frames freed over the 53 games; 42 of 42 looked at are planning, none of Hamza's
  8 wrong-frame labels passes. The first version, without the time window, freed ~5,500, about half of them real fights
  (overtime looks the same): caught by eye.
- 19 of Hamza's 7,297 unit labels were wrong (mostly Kennen labelled Nasus, and Jax labelled Kayn or Viego), found by three models that never saw
  the game they judged, each compared by eye with clean pictures. Corrected, with 61 machine labels and 16 bench labels
  (old: `~/tft_data/backup/unit_labels_set19_2026-12-25_before_fix`).
- Unit model retrained on them. Held out 853 of 881 (858 before: normal variation between runs), machine labels 94.9% (92.1%).
  The 229 bench pictures of LTMieHzCBSw that flipped between Nasus and Kennen: 229 Kennen now, at 0.93 (before 197, at 0.73).
  These are in-sample for part of that VOD.
- Test suite: 1,026 passed, 2 skipped.
- Afternoon: level rule, picture keeper, 310 pictures of Tristana / Baron Nashor / Teemo / Akali (K/DA) from other players' videos, both
  models retrained and installed, Baron's place on the board, pipeline off Windows' efficiency cores, 62 games re-read and re-cleaned.
  Numbers: CLAUDE.md.
