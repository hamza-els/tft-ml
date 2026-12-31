# Planning a round: proposals, simulator, judge

Hamza's idea, 2026-12-28: find the board worth having at the end of the round, then find the way there by simulating. Worked out with him the same
day: the next-action model proposes plans, the simulator plays them, a judge picks. **One round only** (his decision). Status: waiting for his approval.
Nothing is built or run before the collection run is over, the laptop has rested and he says so.

## Why

The next-action model picks one action at a time and never looks where it leads. On the mixed test (20 BoxBox + 14 shoma games) the best one gets 42.8% of the
board changes, rolls 3.3 times a round (players 1.7) and changes the board in 25% of the rounds the player left alone.
Whole-round reinforcement learning added 4-5 points and seems to level off (15 validation games were too few to be sure).

Not in it: several rounds, fights, opponents, hexes, winning. It learns to play like the player, not to play well; placements could be added to the judge later.

## Approaches

1. **Proposals + judge (chosen).** Plans come from a model that already plays roughly like the player; the judge only has to tell good ends from bad ones.
2. Predict the end board, search the simulator for the nearest one. The nearest single guess lies between two comps when both are open, a board
   nobody plays; and the search has to be written and tuned from scratch.
3. More reinforcement learning on the next-action model. Stays possible, and is what this has to beat.

## What counts as the end: the start of the next round (Hamza, 2026-12-28)

Players don't always finish in planning and go on during the fight. In 60 random games 21% of the buys, 33% of the sells and 46% of the items put on units have a frame outside planning
(rerolls and board moves ~1%, as the board is locked). Between the last planning frame and the next round's start the units (board and bench) differ in 983 of 1,514 rounds (65%),
the board alone in 183 (12%); gifts and misreads are in these numbers too. So a round runs from its start to the **start of the next one**, and a play is compared with what stands there.

What the game itself does in between is not the player's doing: income, streak gold, 2 XP, loot, carousel and augment gifts. It is taken from the recording
and given to **every** end alike, the real one and the 31 others; given to the real one only it would be a giveaway. A star-up that such a gift completes counts for all of them too.
Where the replayed actions don't lead to the next start that was read, the round is left out of the judge's training. How many rounds that costs is counted first.
In the simulator, actions during the fight are played with the last shop, without board moves.

**Done (2026-12-28 night).** Until then the code did not follow this: a round's target was his own actions replayed to its end, and the replay was checked against the last planning frame.
47% of the items put on units belonged to no round (they leave the item column in a fight and show on the unit in the next planning phase). Now `replay.his_rounds` counts them in the round
they were placed in, and `replay.leads_on` checks a round against the next round's start (his actions + 2 XP + gifts in between). 90 games, before -> after, equal to the next start:
board 80 -> 90%, all units 57 -> 88%, items 64 -> 86%, level 99%; 97% of the items put on units are now in a round (3,246 of 3,331).
All 461 games: 12,426 rounds, 9,635 lead to the next start (78%), 8,685 with items (70%). `datasets/next_action_v3/rounds_next.pkl`; `rounds.pkl` = the old targets, only for the comparison page.

Same models, same plays, old -> new target (974 test rounds right by both rules; items on 877): board and units don't move (all those actions were counted before), item changes to get right 869 -> 1,274.
Items: old inputs (2 runs) 39.8 / 37.9 -> 36.0 / 36.5%, all inputs (2 runs) 40.3 / 40.5 -> 36.8 / 37.7%, whole2 (1 run) 36.4 -> 29.8%. Nothing was trained for this.
Best of 60 plays, all inputs, 190 validation rounds: best for each part on its own board 83.8, units 85.7, items 85.6 -> 80.7%; **one** play that is best over all three: board 77.6, units 80.9,
items 70.7% (likeliest play 45.1 / 52.6 / 44.6; plays drawn from a random model 44.9 / 52.3 / 34.7). The last is what a judge of the whole state can reach at best.

**Action reader against the next start (2026-12-29, Hamza: "I want our action accuracy to go up").** "All right" = board, units, items, level, and nothing he did was impossible.
All 461 games: 8,685 -> 9,138 of 12,426 rounds (69.9 -> 73.5%; without items 77.5 -> 81.0%), 472 fixed, 19 broken. 45 tuning games 72.0 -> 75.7%; 45 others 67.6 -> 71.7% (47 fixed, 1 broken;
70.1% before their 7 broken rounds were looked at, two causes of which were fixed). Same check as the day before, except that a consumable used without having been seen in the column is now handed out.
- `actions.phantoms`: a unit gained and vanished within 10 s was drawn twice (~2 a game), or moved. Kept as "phantom" with its spot and time, so a round's start leaves it out.
- `replay._agreeing`: a round's start is another steady picture taken before his first change, when the round before leads to that one and not to the first. So a start is partly chosen by
  the check itself; the picture has to have been seen. Taking what most pictures show was tried and dropped (73.9 -> 73.2%).
- `actions.carried`: a move seen in his hand is no longer booked again when it is read. `equips`: a component straight from one unit into an item on another.
Left (tuning games, before the last steps, 265 rounds): units 112, items 87, board alone 28, level 10; no large repeating cause found. Proven shares hardly moved (equip 89%).
Tools `~/tft_data/set19/judge/{acteval,left,unconf,imposs,startdiff,dbg,utl,itl,pairs}.py`; old actions `~/tft_data/backup/set19_actions_2026-12-29_before_phantoms`.
Not done: the examples for single actions (`play/*.pkl`) are still from the old actions; rebuild them before the next training.

**Early steps and the second pass (2026-12-29, Hamza: turn the accuracy up further, items too, and don't ignore early buys).** Three agents in parallel (units, items, cleaning), merged and scored together.
Three sets of games: 116 to tune on, 115 looked at now and then, 115 ("final") only scored. "All right" as above.

| rounds, % | tuning games, before -> after | final games |
|---|---|---|
| all right | 73.8 -> 87.7 | 71.3 -> 85.9 |
| without items | 81.2 -> 90.7 | 78.4 -> 89.9 |
| board | 90.4 -> 96.3 | 88.7 -> 95.5 |
| units | 88.7 -> 94.9 | 87.3 -> 94.7 |
| items | 87.9 -> 95.5 | 86.5 -> 93.8 |
| nothing impossible | 92.1 -> 96.2 | 90.9 -> 95.7 |

The set looked at now and then: 86.2% now (73.7% after the first version of the early steps; not scored before that).

Final set: 429 rounds fixed, 27 broken. All 461 games: 9,138 -> 10,760 of 12,426 rounds (73.5 -> 86.6%; without items 81.0 -> 90.2%).
- *Early steps* (`replay._with_early`): the start picture is taken back action by action, and the earlier start counts only if playing the actions from it gives the picture again.
  Decisions left out of the rounds 7.5 -> 0.8%, buys 13.9 -> 1.5% (tuning games).
- *"misread" notes* (`actions.misreads`, `put_right`): where the action reader settles on other units than a picture shows, a note says what was read and what it is. No action, no decision (`name` is None);
  `his_rounds` uses the corrected pictures, and falls back to the picture as read when only that one follows from the round before. Against the trait panel (14 games) 57 boards wrong -> right, 16 the other way; that kind is vetoed since.
- *Units:* copies still drawn after a merge, units drawn twice or carried, one rise of gold = one sale, a third copy would have merged, a copy bought in a fight stays his.
- *Items:* components seen on one row, items put on in a fight and moved on at once, several drops in one look, Gwen's Scissors, Thief's Gloves' own items, Radiant read as normal.
- *Cleaning:* items hidden for a while put back when nothing else gained them, the straw dummy of some augments, units under another name for a moment.
- *Hand labels:* 7,504 unit labels, cleaned states right on 7,454 before, 7,450 now. Of the five new misses three are wrong labels (a "Field in Combat" tooltip over the unit: K9afoFFDdHk game_01 f010022 s8 and
  game_04 f022758_5 s8 say Kennen, it is Ziggs; y9MEXIgsZhw game_08 f036813_5 s8 says Leona, it is Neeko), one can't be right (Zeri / Vi), one is a real miss (Pyke, one frame while landing). The unit model has learnt "tooltip = Kennen"
  from them (p 0.93): correct them before it is trained again. So single pictures are read no better; the gain is over time.
- Not checked: hardly any video frames by eye for the new rules, and the check itself (replay against the next start) can't see an action that is wrong but leads to the same board. Part of the gain is that the starts are chosen to fit.
- Left (tuning games, 345 rounds): items only 98, units only 68, something impossible 49, board and units 48, board 35, level 16; mostly single cases.
Tools `~/tft_data/set19/judge/{acteval,reclean_all,handlabels,install}.py`; states before `~/tft_data/backup/set19_2026-12-29_before_swarm`.

## How one decision is made

1. **Propose:** the next-action model plays the rest of the round ~60 times from here, drawing its actions by chance.
2. **Group by choice.** A choice = everything done before the next reroll or the end, in any order. The ~8 most frequent are kept, and "end now" always.
3. **Play each choice on** ~16 times with other shops, the next-action model going on after it.
4. **Judge** every end; a choice is worth the average over its plays plus how likely the next-action model finds it (see "ratio"). Never the best single play: that is luck.
5. **Do the best choice, up to the next shop.** Then all of it again with the shop that really came.

**It must not see the future.** The recording holds the shops that came next. Plays inside a decision get shops from other games of the same level only (`dealt_shops`).
Copies other players hold are unknown, so contested units look easier to hit than they are.

## The judge (`src/models/next_action/judge.py`)

- **State encoder:** the transformer of the next-action model, starting from its weights. Tried once without them too, to see whether they help.
- **End encoder:** the whole state at the next round's start (the state embedding below).
- **Score:** dot product of the two (fast), or one transformer reading both (cross-encoder, slower, usually better). Both are tried; validation decides.
- **Training:** contrastive (InfoNCE). For a state the player's real end and 31 ends of plays by the next-action model from the same state;
  softmax over the 32 scores, cross-entropy on the real one. One example per shop the player saw, from clean rounds only.

What can go wrong:

- **Giveaways.** The real end is made by replaying the player's actions in the same simulator, and the 31 others get the same shops the player saw. Control: a judge
  that sees only the end and not the state. If it does nearly as well, it is reading a giveaway, and that is fixed first.
- **Near misses.** An end equal to the real one is right as well. Ends close to it get part of the credit, by the board distance below.
- **Ratio.** With such negatives the score tends to log(player's chance / next-action model's chance) of an end. So the next-action model's own chance has to be put
  back in, else rare plans win. Two ways of averaging are compared on validation games: the mean score, and the log of the mean of e^score, which is the exact one for playing like the player.
- **Stale negatives.** After the next-action model is trained again, the 31 ends are made again.
- **Little data.** ~8,000 rounds, several examples each that are close relatives. Training, validation and test are split by game; early stopping on validation.

## The state embedding (`src/models/next_action/board_space.py`)

Similar states get similar numbers, as words do in a language model. **Everything we collect goes in** (Hamza, 2026-12-28): board and bench units with star, items and hex, unequipped items,
gold, level, XP, HP, the others' HP, streak, augments, shop, stage and round. Out come 64 numbers for the board and 64 for the whole state. Trained on all games but validation and test ones, by

- **fill in the blank:** hide any part (a unit, an item, the gold, the level, ...), guess it from the rest;
- **same game:** states one or two rounds apart close together, those of other games far apart.

A useless field is not simply ignored by the model; it can be a shortcut. Augments and the others' HP alone say which game a state is from, so "same game" could be solved without looking at a unit. Therefore:

- every field is hidden at random in training, in "same game" the ones that give the game away most of the time;
- in the judge's *ends*, fields the simulator can't make for all 32 alike (HP after the fight, the next shop, hexes) are left out. The *situation* gets everything, his HP at the round's start included;
  the HP after the fight can't go into the ends: it is known for the real one only, and would give it away;
- each group of fields is also taken out once on validation games: what doesn't help goes.

Star is an input of its own and part of the guess: by company alone, Akali at 1 and 2 stars would look the same.

It has two uses: the judge's end encoder starts from it, and it gives the distance for near misses. For the second, three measures are compared: exact count (name and star), matching the
units of two boards in pairs, and the distance between the 64 numbers of the board. **Hamza decides which is right:** 60 sets of three boards, "is A closer to B or to C, or can't tell?", 30 at random
and 30 where the measures disagree, 10 of all shown twice. Only clear differences count; on a tie matching in pairs, which can be explained.

The **reported board score stays the exact count of changes**, comparable with everything so far and not to be fooled by odd boards.

## Extra data: round starts only (Hamza, 2026-12-28)

For the state embedding, and for a first training of the judge's encoders, no actions are needed, only the state at each round's start. So a recording can be read by jumping
from round start to round start: a few frames each (3-5, as cleaning compares neighbouring frames), and only the pieces of the stream around them downloaded, as `sample_vods.py` does.

It gives start -> next start for many more games and players. It doesn't give the shops in between, rolls, the order of actions or the gold check, so it can't train the next-action model
or be replayed in the simulator, and its readings are less safe. An addition to full reading, not a replacement.
Test before using it: 3 recordings already read in full, read this way too; time taken, and share of round starts with the same units, items, gold and level. Not part of the current run.

**First timing (2026-12-30, one collected game, v2968286197/game_03, 20 rounds, 24.6 min; the starts were known):** 28 pieces of 10 s fetched in 9.5 s (223 MB), only their complete pictures (keyframes) decoded in 4.0 s
(all pictures: 17-26 s), 66 frames read in 5.5 s. Full reading took ~3.0 min a game on shoma's last eight recordings (116 games).
**Finding the starts (Hamza's idea: jump the usual gap):** 1,720 rounds of other recordings than the gaps were taken from: ~1.9 pieces a round, against ~7 for the whole game. Gaps: 69-77 s, x-4 37 s, x-7 41 s; x-2 varies most (64-95 s).
Together ~32 s an average game one step after the other, less when fetching, decoding and reading overlap: 6 to 10 times faster (worked out, not run as a whole).
**Not good enough yet:** against the full reading of the same moment: level 20 of 20, unused items 19, bench 16, gold 14, board 8 (mostly one unit off). To be solved before collecting. Scripts `~/tft_data/set19/overlay/{rounds_only_time,skip_check}.py`.

## Order, and when to stop

1. **Are good plans in there? (no training)** 60 plays a round of ~40 validation games with `whole2_g0.005` and with the copying model, on the player's shops.
   Reported: board score of a plain play, of the best of 8 / 16 / 60, each the closest to the player's real end. Best of 60 at 60% or more: go on. Below that the proposals are the problem, not the choosing.
   The best of 60 is a ceiling, no judge reaches it.
2. **Embedding**, and the 60 sets for Hamza. The test of reading round starts only fits here.
3. **Judge**, trained with the big retraining. Before it plays: how often does it put the real end first of 32, against chance (3%), against the next-action model's own ranking and against the end-only control.
4. **Playing** validation games for all settings; then one look at the mixed test games. Kept if the board score beats the best next-action model of that retraining by more than the
   margin of error, and rounds left alone and rolls don't get worse.

Speed: a decision within ~2 s on the laptop, for the overlay. ~60 + 8 x 16 plays; the numbers go down if it is slower. Measured in step 1.

## Tests

Hand-made rounds, each failing before the code exists: "end now" is always among the choices; the same actions in another order are one choice; the recording's later shops
don't change the decision; the same seed gives the same decision; one lucky play doesn't outweigh fifteen bad ones; the real end is replayed in the simulator; income and gifts between rounds are in all 32 ends or in none; a purchase in the fight counts for the round before it; a board against itself has distance 0,
the order of units doesn't matter, Akali at 1 star is closer to Akali at 2 than to another champion, but not at 0.

## Step 1, result (2026-12-28 evening)

240 clean rounds of the 40 validation games, 60 plays each drawn by chance, the player's shops; "best" = closest to the player's real board, so a ceiling. Board score (pooled F1, %):

| Player | Likeliest actions | One by chance | Best of 8 | Best of 16 | Best of 60 | Exact board, rounds with a change (likeliest -> best of 60) |
|---|---|---|---|---|---|---|
| new inputs, copying (`play_v3_copy_all_1`) | 44.0 | 41.0 | 71.3 | 79.6 | **84.9** (80.7..88.4) | 18 -> 53 |
| second whole-round reward (`play_whole2_g0.005_0`) | 48.1 | 42.0 | 68.0 | 73.2 | 82.4 (78.5..85.5) | 18 -> 50 |
| random actions | 11.4 | 12.9 | 37.0 | 47.4 | 62.1 (59.5..64.3) | 0 -> 7 |

- The line set beforehand (60%) is passed, but random play passes it too: it was too low to say anything by itself. What counts is the distance to random play (+23) and the exact boards (53 against 7%).
- The play most like the other 59 (needs no training) is no better than the likeliest actions: 46.2 (36.8..54.0) against 44.0. Choosing has to be learnt.
- The new model's plays are at least as good to choose from (shoma's rounds only, which neither trained on: 87.6 against 82.8), so it proposes.
- ~12 different end boards among 60. 1.4 s a round for 60 plays when 40 rounds run at once; one round alone was not timed.
- Not in it: the plays saw the player's own next shops. A live planner doesn't know them.
Scripts `~/tft_data/set19/judge/best60{,_report}.py`, plays `experiments/next_action/best60_*.pkl`.

## Step 2, state (2026-12-28 night)

Built, not trained (the laptop's cooling is to be looked at first): `src/models/next_action/board_space.py` (exact count, matching in pairs, the embedding `Space`), training script
`~/tft_data/set19/judge/space.py [SEED]` (round starts of the 372 training games; dry run on 12 games only). Hamza's page: `python scripts/compare_boards.py` -> `data/raw/review/compare_boards.html`,
answers read with `--report compare_boards.json`.

Changed: the 30 disputed sets are those where the two measures **without training** disagree, as there is no trained embedding yet; the answers judge all three. Half of the sets are a real board
against two plays from the same start (what the judge has to tell apart), half boards of other games at the same level. Validation games only.

## Step 2, result (2026-12-29): knows the comp, hardly sees one change

Trained on Colab (4 min): 10,100 round starts of the 372 training games (`next_action_v4`), 1,084 of the 40 validation games to check, one run, 0.59M parameters, best epoch 27 of 30.
Contrastive (a round one or two away in the same game against the other games of the batch) + filling in hidden parts. Weights `experiments/next_action/space_v4_0.pt`.

| Validation games | Board, 64 numbers | State, 64 numbers | Exact count | In pairs |
|---|---|---|---|---|
| nearest board from the same time of the game is a neighbouring round | 92% | 97-98% | 90-91% | 93% |
| the same game 5-9 rounds later is nearer than another game (400 cases) | 97.5% | 98.2% (without augments and the others' HP) | 89.6% | 93.6% |

- No shortcut in use: without augments and the others' HP the state still finds its neighbour in 97.4%. They would give it away, though: a state with no units at all finds it in 83%, 38% without those two.
- Distances (1 - dot product; another late board is 0.93 away): carry with a star more or less 0.012, weakest unit missing 0.012, weakest unit swapped for a random champion 0.019, one item less on the carry 0.035,
  carry swapped 0.060, carry missing 0.176. It was taught that rounds one or two apart are the same, so it ignores exactly what one round changes.

So it is a start for the judge's end encoder, and a measure of "same comp". It is no measure for near misses between two ends of one round: that stays exact count or matching in pairs (Hamza's 60 sets decide).
Telling such ends apart has to come from the judge's own contrastive training, whose 31 wrong answers start from the same state.
Scripts: `colab/run_jobs.py` (job "space"), `~/tft_data/set19/judge/space_check.py`.

## Step 2, second try (2026-12-29 evening): the board rebuilt from its numbers, graded changes

Why the first one was blind: "rounds one or two apart are alike" teaches it to ignore what one round changes, and the fill-in lesson never touched the board's 64 numbers. Now (`board_edits.py`; neighbour lesson for the board at weight 0.3, hexes left out): `rebuild` = champions, stars and items must be readable from the numbers; `graded` = that plus 1 < 2 < 4 changed units, a fitting swap (by who stands with whom in the training games) nearer than a stranger, and of two ends the copying model reached from one start the one more like his real end nearer. One run each, 30 epochs, validation games (`board_checks.py`):

| Which board is nearer? | first | rebuild | graded | exact count | pairing units |
|---|---|---|---|---|---|
| 1 change / 2 changes | not asked | 95.6 | 97.1 | 85.1 | 98.8 |
| fitting swap / stranger | not asked | 77.7 | 99.3 | 50.0 | 62.9 |
| *real games:* same comp 5-9 rounds later / another game (708) | 97.5 (400 asked) | 96.9 | 97.2 | 90.2 (400 asked) | 93.4 |
| *real games:* next round / three rounds later (675) | not asked | 88.3 | 88.6 | 84.6 (600 asked) | 89.6 |

- One change as a share of the distance to an unrelated late board, first -> graded (pairing): weakest unit missing 0.9 -> 3.9% (14.1), weakest unit a random champion 2.1 -> 13.7% (13.9), weakest unit another star 0.8 -> 3.2% (3.5), carry missing 16.8 -> 7.8% (14.1).
- Read back from graded's numbers: 91% of champions, 75% of stars, 55% of items.
- The first two rows ask what the lessons taught (on unseen boards), and "fitting" is our own definition. "End more like his" is left out: pairing defines it.
- Against pairing on real games, 95% interval over 40 games: same comp +3.7 (+1.2 to +6.7), next round -1.0 (-2.8 to +0.6): better at the comp, no better at small steps. **Both added up** (each divided by its distance to an unrelated board, no weight tuned): 96.9 and 90.2%, i.e. +3.5 (+1.6 to +5.5) and +0.7 (-0.5 to +1.9). Proposed as the measure for targets: graded + pairing.
- Not checked: Hamza's own answers (`compare_boards.html`), other seeds, the test games.
- Weights `space_v4_{rebuild,graded}_0.pt`; the ends played for it, 800 training and 200 validation rounds x 4: `ends_{train_800,val_200}.pkl` (the judge can use them). Speed: the processor was the limit (building the changed boards), the T4 39% busy at 6 of 15 GB with two runs at once.

## Step 3, first training (2026-12-30): doesn't choose better than the likeliest play yet

`judge.py`; Colab. Per round 12 plays drawn by chance from `play_v4_copy_256x4e20_0` (8,723 training rounds of 372 games), 32 on 480 validation rounds (about 22 different ends). Near misses share the credit by
graded embedding + pairing on the board, pairing on board + bench, and gold. Kinds: `cross` reads start and end together, `dot` compares two vectors, `end` = control that never sees the start. One seed each.

| | his end first, quarter / half / all games (chance 13.6) | validation loss | board score of its choice |
|---|---|---|---|
| dot | 21.7 / 24.0 / 25.8% | 3.405 / 3.354 / 3.287 | 38.1 / 39.2 / 37.1% |
| cross | 21.2 / 25.0 / 27.3% | 3.391 / 3.343 / 3.299 | 38.0 / 39.1 / 38.0% |
| end (control) | 22.5 / 26.7 / 29.6% | 3.399 / 3.318 / 3.249 | 37.8 / 39.9 / 40.5% |

Likeliest play 40.2%, one by chance 37.3%, best there is 69.9%.
- More games help to recognise his end (quarter -> all: +4.2 / +6.0 / +7.1 points, 95% intervals above 0; half -> all +1.9 to +2.9, about at the edge of chance). The board score of the choice doesn't move clearly for any kind.
- Seeing the start doesn't help at any size: cross minus control -1.2 / -1.7 / -2.3 points. `dot` and `cross` overfit after 4-10 passes, the control hardly.
- Shops after a reroll are not the cause: in the 364 rounds he never rerolled in, the judges are no clearer ahead (32.8 / 31.4 / 34.4% against the likeliest play's 31.1%).
- The plays saw his own next shops, which a live game doesn't have: "best there is" is too good for rounds with rerolls.
- Hamza (2026-12-30): future shops must never be an input; he doesn't want the judge cut down to one shop at a time. His idea: more games by reading round starts only; the action model can play them with dealt shops
  (gold and XP hidden, rounds with loot or a carousel left out, as those would give the real end away), the last training and all tests on the fully read games.
Plays in Drive `TFT Colab/results/judge`; checks `~/tft_data/set19/judge/{norolls,share}.py`; weights `judge_v4_*`.

## Step 3, with the list of changes (2026-12-30, laptop, 7 min): the first judge that gains from the start

Kind `change`: besides start and end it gets what differs between the two (`judge.changes`: units and items gone / come, the numbers' differences). Same plays, rounds and settings; 480 validation rounds of the same 40 games, one seed.

| | his end first | loss | -log chance given to his end | board score of its choice |
|---|---|---|---|---|
| change | 30.0% | 3.211 | 2.420 | 42.7% |
| control (never sees the start) | 29.6% | 3.249 | 2.496 | 40.5% |
| cross (start and end, no list) | 27.3% | 3.299 | 2.575 | 38.0% |
| likeliest play | | | | 40.2% |

- 95% intervals over games. Against cross: board +4.7 (+1.7 to +8.0), -log chance -0.155 (-0.238 to -0.079): the list helps. Against the control: -log chance -0.076 (-0.153 to -0.004), just clear of 0; his end first +0.4 (-3.6 to +4.6) and board +2.2 (-0.5 to +5.4) could be chance. Against the likeliest play: board +2.5 (-1.0 to +6.1), could be chance.
- It overfits from pass 7 on (best pass 6; training loss keeps falling), as `dot` and `cross` did. Whether more games help this kind has not been tested (no quarter / half run).
- Items and units of its choice are not better than the likeliest play's (42.0 / 53.2 against 44.1 / 54.2%).
Scripts `~/tft_data/set19/judge/change_run.py`, `change_cmp.py`; weights `judge_v4_change_0.pt`; plays also in `~/tft_data/experiments/next_action/judge_ends`.

## Who proposes the plays: the model learnt on the distance alone? (2026-12-30, laptop)

160 validation rounds, 60 plays each, the player's shops; best = nearest to his end by the whole-state distance (a ceiling). Distance / board score:

| | likeliest | one by chance | best of 8 | 16 | 32 | 60 | different plays of 60 |
|---|---|---|---|---|---|---|---|
| flagship | 0.803 / 43.9 | 0.926 / 38.7 | 0.535 / 57.6 | 0.473 / 61.2 | 0.428 / 66.8 | 0.387 / 69.3 | 42 |
| `play_v4_state_0` | 0.746 / 43.7 | 0.797 / 43.7 | 0.553 / 55.9 | 0.506 / 61.3 | 0.450 / 63.8 | 0.404 / 67.9 | 30 |

Its plays are more alike, its usual play is nearer to his (-0.058, -0.109 to -0.010), and its best plays are about as good (best of 60 +0.017, -0.015 to +0.049). So it can propose, but the ceiling doesn't rise. The judge has to learn its plays anew before it can be used with it.
Script `~/tft_data/set19/judge/best_state.py`.

## More games (2026-12-30): the copying model on half of the games

49 test games, half -> all: first guess 58.1 -> 61.2% (+3.1, +2.0 to +4.1), board 40.0 -> 41.6 (+1.6, -0.8 to +3.8), items 39.0 -> 40.5 (+1.5, -1.5 to +4.4). More games still help. Weights `~/tft_data/experiments/half/results`, script `half_cmp.py`.
