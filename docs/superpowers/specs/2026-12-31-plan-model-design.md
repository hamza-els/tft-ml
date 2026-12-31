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
