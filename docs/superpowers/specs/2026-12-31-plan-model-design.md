# Plan model: predict the state before the next reroll, not the next action

Hamza, 2026-12-31: "train the next step model to actually predict the next change in a state, rather than an action itself, and from
there we can decipher what action to do"; approved with "Yeah let's do it" (one training run on the laptop).

## Idea
A single next change is the same thing as an action. So the target lies further: the state right before the next reroll, choice
or end of the round (a *stretch*). Up to there everything the player can use is on the screen. The simulator finds the moves.

## Approaches
- **Per thing on the screen, where it ends up (taken).** One look, every unit, card and item gets its place. Simple, order-free.
  It can mix two plans (each thing is judged by itself).
- One thing after the other, each knowing those before: no mixing, but that is the action model again.
- The state's numbers as a regression: averages plans into states that don't exist.

## What is predicted
- unit on board / bench: board, bench, gone (sold). Three alike that merge: where the merged one ends up.
- shop card: left, board, bench, gone.
- item in the column: stays, or on which unit or card.
- how often XP is bought (0-20), and how the stretch ends: end of round, reroll, or which card of an open choice.

Loss: minus the log of the probability of his end (sum over all of these). No position on the board, as in the action model.

## Data
`replay.his_rounds` of the same games and split as `next_action_v4`. His actions are done in the simulator, every unit and card
with a number that follows it through moves and merges; each state on the way is an example (the end of its stretch is the target).
Same inputs as the action model; what it knew per choice (fit, trait steps, income after it, ...) goes on the unit, card or item.

## From plan to moves
Things whose likeliest place isn't where they are, surest first; what isn't possible yet waits for the rest (a sale pays, a unit
leaves the board). Then the model looks again until it changes nothing more, then it rerolls, picks or ends.

## Test, set beforehand
Against `play_v4_copy_256x4e20_0.pt`, 256x4 as well, same 49 test games, looked at once.
1. Single stretches from his real states: how far the end is from his (board, bench, unused items, gold, XP; `state_distance`),
   how many ends are exactly his, whether the way it ends (reroll / end / pick) is his.
2. Whole rounds as before (`free_run.score`, whole-state distance).
Better = nearer in 1 by more than chance (interval over games), and not further in 2.

**What the scores leave out:** an equally good other play counts as wrong, for both models. Where units stand isn't looked at.
They say how much it plays like the players, not how well.

## First training, result (2026-12-31, one run, laptop, 4:51 min, card up to 78 C)
`play_v4_plan_256x4e20_0.pt`, same settings as the flagship. Best pass 2 of 7, then the validation loss climbs (8.19 -> 10.5; flagship's best
pass: 8). **Validation games only (40 games, 980 clean rounds); the test games were not looked at.** Interval over games in brackets.

| | doing nothing | flagship | plan |
|---|---|---|---|
| 2,743 single stretches: distance (lower = nearer) | 1.029 | 0.962 | 0.974 (+0.012; -0.039 to +0.064) |
| exactly his state | 33.4% | 37.6% | 37.0% (-0.6; -1.9 to +0.8) |
| exactly his state where he did something | 0.3% | 14.5% | 11.4% |
| ends the same way (reroll / pick / end) | 35.7% | 75.8% | 80.1% (+4.3; +0.2 to +8.3) |
| whole rounds: distance | | 0.902 | 0.938 (+0.037; -0.009 to +0.086) |
| board score | | 42.0% | 44.5% |
| item score | | 41.6% | 38.7% |
| rolls a round (he 1.6) | | 4.0 | 3.3 |
| gold under his | | 6.3 | 3.6 |

By the rule set beforehand (nearer on single stretches by more than chance): **no gain, a tie.**
Likely why: 111,425 examples but only ~29,800 different answers, as every state of a stretch has the same end as its target. After two passes the
loss is 6.1 on 40 training games against 8.2 on validation games. Weakest: which unit an item goes on (24% right; 43% on training games).
Not tried: one random state per stretch and pass, a lower learning rate, choosing the pass by nearness of play instead of the loss.
Tools: `~/tft_data/set19/plan/` (`prep_plan.py`, `run_plan.py`, `score_plan.py WEIGHTS val|test`, `why.py`).
