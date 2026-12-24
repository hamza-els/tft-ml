# Overnight run, 2026-12-24 (Hamza's order, given just after midnight)

1. Finish the items work.
2. Augments: whatever can be improved.
3. Two hours of research on making the pipeline faster without losing accuracy (a separate agent is allowed).
4. Download new BoxBox games, most recent first, for as long as at least 70 GB stays free on C:.
5. Reread everything (the full pass is approved) with the new item and augment reading.
6. Anything else that can improve performance without him (no labelling needed): try it.
7. Report: final status, and what is needed from him.

Added by Hamza a little later: item equips in the action reader (recipes: what left the item column, what the unit
holds now). The action reader is run on test games only; its full pass is for later.

Not covered: pushing to GitHub, deleting the Set 18 augment-only copies in `~/tft_frames_augments`.

## Progress

Times are the night of 2026-12-24. Nothing pushed.

- **Items (done, b3943ac), augments (done, 9c53183), equips (done, 196b0de), counter (8d6c1ee), augment XP / interest (a5bb185, da39cd5).**
- **Choice screen (6193c9c, b20a5f2):** frame extraction keeps a frame for every set of augments offered;
  `src/vision/augment_offers.py` reads the three names (68 of 72 picks of the 24 games, rerolls included) into
  `augment_overlay.json` ("offers"). The bar's icons named among the offered ones only: 66 named, all as the overlay
  has them; used where there is no overlay ("taken"). In two picks the augment held was not on any kept frame (a reroll
  between two frames kept 5 s apart: LTMieHzCBSw/game_03 3-2, probably y9MEXIgsZhw/game_00 2-1).
- **Hamza's wrong-frame labels (861393d):** all 8 Set 19 frames rejected. Causes: the short "Combat" countdown (a rise of
  ~0.1 before the fight's timer) and a fight forgotten when the stage went unread for one frame. 24 games: 676 frames to
  fight, 210 back to planning (one misread timer had cost the round). Known loss: the last ~2 s of planning in two rounds.
- **Shop cards checked:** 221,770 of 221,783 cards named, name = printed price on 215,621 of 215,651.
- **Speed (separate agent, 00:10-02:18; 299abd7, 73f3788, fda9c8b, fa9e92b, c4a4f3c):** extraction 1.9x, state reading 2.2x, unit
  reading ~2.2x, cleaning 2.1x, same output on every sample but one frame (now right). Scripts and copies in
  `~/tft_data/experiments/speed` (2 GB). Not yet timed: a whole VOD with graphics-card decoding while readers run.
- **Downloads:** nkFgoUAcU-w (8 games) in. 11q1c-qgT18 and icCsY5NYmgk were stopped by YouTube's bot check, then by the 70 GB
  rule: the Windows page file grew to 30 GB overnight (72.7 GB free at 02:51).
- **Fight model for Set 19 (c480191, 4d4a14c):** learns from the timer, with shifted colours and the last seconds of planning. On
  the new VOD, held out: 99.7% of planning kept, 98.6% of fights caught at 0.8 (`arena.combat_veto` per set). His 8 wrong frames all
  caught. It found a whole fight at 2-2 (nkFgoUAcU-w/game_01) the timer rules missed: a player's bar covered the refill.
- **Trait panel (4d4a14c):** Country and Producer added; no count of 8+ exists in 32 games.
- **Item choices (0e1e064):** `src/vision/item_offers.py` reads the cards of anvils and chests; `src/state/picks.py` makes `pick_item`
  and `pick_augment` actions with the options. Extraction keeps a frame of every item choice from now on.

- **Reread of all 32 games:** first pass 02:21-04:03, bench slots 04:28-05:11, units with the new model 05:32-07:15.
- **Bench slots (011ea4a, 7494430):** slot model held out, 4 games: sells 205/242 -> 245/257 proven, all actions 1531/1582 -> 1661/1684.
- **Hidden names, clones, grown Mundo, machine labels (a6069c4, ee0cc51, 4674f62, 31113f2).**
- **Morning check of the reread:** the new unit model called the Infernal Idol "Dr. Mundo" (never labelled, so no test showed it). 413 pictures
  of it cut by its shirt under its own bar, 90 of 90 looked at right; retrained, the 5 Rock games read again.
- **Board fixes (428ab87, 6e56ea7, 51d2df9):** misread counter, units carried forever, the clones' emblem. Boards equal to the panel: 90.2%
  after the first pass, 93.0% with the new model, 97.0% now; worst game nkFgoUAcU-w/game_00 60 -> 89%.
- **Full tests 08:10:** 846 passed, 2 skipped.

## To do (Hamza asked for the list, 2026-12-24)

1. ~~Fight model for Set 19~~ done.
2. ~~Reread the 24 games + the new VOD~~ done.
3. ~~Bench-slot model for Set 19, then the slots~~ done.
4. ~~Trait panel: Country, Producer~~ done; Freestyle, Hype Man, One Monster Band never seen yet.
5. Augments still without a rule: Level Up!, Solo Leveling (1 XP a kill), Investment Strategy, Hustler's pay (none taken so far).
6. ~~Anvil choices~~ done; carousel: what was on it.
7. ~~Text bank with Set 19's shop names~~ done (speed agent).
8. Labels: Akali, Evelynn, Pyke, Taliyah, Teemo, Zac, most instruments (Hamza).
