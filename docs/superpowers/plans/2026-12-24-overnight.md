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

## To do (Hamza asked for the list, 2026-12-24)

1. Fight model for Set 19 (Set 18's says "fight" on 431 of 1,044 and 451 of 782 frames showing the counter; the weights are
   per set now, without the set's file there is no veto).
2. Reread the 24 games + the new VODs (units, items, traits, counter, offers), clean, encode.
3. Bench-slot model for Set 19, then the slots.
4. Trait panel: Country, Freestyle, Hype Man, One Monster Band, Producer, counts of 8+.
5. Augments still without a rule: Level Up!, Solo Leveling (1 XP a kill), Investment Strategy, Hustler's pay.
6. Anvil and carousel choices: what was offered.
7. Text bank with Set 19's shop names (speed only).
8. Labels: Akali, Evelynn, Pyke, Taliyah, Teemo, Zac, most instruments (Hamza).
