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
- **End encoder:** the board as a set of units (name, star, items; the board embedding below), the bench the same way, level and gold.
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

## The board embedding (`src/models/next_action/board_space.py`)

Similar boards get similar numbers, as words do in a language model: a board as a set of units -> 64 numbers. Trained on all games but validation and test ones, by

- **fill in the blank:** hide a unit, guess its name and star from the rest;
- **same game:** boards one or two rounds apart close together, those of other games far apart.

Star is an input of its own and part of the guess: by company alone, Akali at 1 and 2 stars would look the same.

It has two uses: the judge's end encoder starts from it, and it gives the distance for near misses. For the second, three measures are compared: exact count (name and star), matching the
units of two boards in pairs, and the distance between the 64 numbers. **Hamza decides which is right:** 60 sets of three boards, "is A closer to B or to C, or can't tell?", 30 at random
and 30 where the measures disagree, 10 of all shown twice. Only clear differences count; on a tie matching in pairs, which can be explained.

The **reported board score stays the exact count of changes**, comparable with everything so far and not to be fooled by odd boards.

## Order, and when to stop

1. **Are good plans in there? (no training)** 60 plays a round of ~40 validation games with `whole2_g0.005` and with the copying model, on the player's shops.
   Reported: board score of a plain play, of the best of 8 / 16 / 60, each the closest to the player's real end. Best of 60 at 60% or more: go on. Below that the proposals are the problem, not the choosing.
   The best of 60 is a ceiling, no judge reaches it.
2. **Embedding**, and the 60 sets for Hamza.
3. **Judge**, trained with the big retraining. Before it plays: how often does it put the real end first of 32, against chance (3%), against the next-action model's own ranking and against the end-only control.
4. **Playing** validation games for all settings; then one look at the mixed test games. Kept if the board score beats the best next-action model of that retraining by more than the
   margin of error, and rounds left alone and rolls don't get worse.

Speed: a decision within ~2 s on the laptop, for the overlay. ~60 + 8 x 16 plays; the numbers go down if it is slower. Measured in step 1.

## Tests

Hand-made rounds, each failing before the code exists: "end now" is always among the choices; the same actions in another order are one choice; the recording's later shops
don't change the decision; the same seed gives the same decision; one lucky play doesn't outweigh fifteen bad ones; the real end is replayed in the simulator; a board against itself has distance 0,
the order of units doesn't matter, Akali at 1 star is closer to Akali at 2 than to another champion, but not at 0.
