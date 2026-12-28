# Target board and planner, one round

Asked for by Hamza, 2026-12-28: predict the board worth having, then find the way there by simulating. Targets are the
**end of the current round only** (his decision, same day). Status: waiting for his approval. Nothing runs before the
laptop has rested and he says so.

## Why

The model picks one action at a time and never says what it is working towards. On the mixed test it rolls 3.3 times a round (players 1.7)
and changes the board in 25-34% of the rounds the player left alone. With a target, no difference means nothing to do, and rolling
is only worth it for something that is missing. It also gives the live overlay a reason to show ("roll: one Akali short of 2 stars").

Not in it: several rounds, income, fights, winning, hexes, opponents' boards. It still measures playing like the player, not playing well.

## Approaches

1. **Chances per unit + search in the simulator (chosen).** A model gives, for the end of this round, the chance of each unit (name, star)
   being on the board and being owned, the level and the gold left. The planner looks for the actions whose end fits best.
   Unit chances are enough for this: the expected number of right units is just their sum.
2. One whole target board, written unit by unit. Keeps units that belong together, but commits to one board while the shops are still unknown.
3. Try many rounds with today's model and let a second model judge the ends. Needs no target, but can only find what today's model already plays.

## Part 0: how far apart two boards are (Hamza's idea, 2026-12-28)

The exact count (same name and star, or wrong) can't tell a near miss from a bad one. So similar boards should get similar numbers,
as words do in a language model. One small network (`src/models/next_action/board_space.py`) reads a board as a set of units (name, star, items)
and gives 64 numbers for the board; inside it each unit has its own numbers too. Trained on the boards of all games but the validation and test ones:

- **fill in the blank:** hide a unit, guess its name and star from the rest;
- **same game:** boards one or two rounds apart close together, boards of other games far apart.

Star is an input of its own and part of the guess: by company alone, Akali at 1 and 2 stars would look the same.
Champion numbers themselves are labels, a distance between them means nothing.

Three measures are compared:

| Measure | Difference between two boards |
|---|---|
| exact count | as today |
| unit matching | the cheapest way to pair up their units, a pair costing the distance of the two units' numbers and stars; a unit left over costs a full miss |
| whole board | the distance between the two boards' 64 numbers |

**Which one is right is Hamza's call, not the model's:** a page with 60 sets of three boards, "is A closer to B or to C, or can't tell?".
30 sets at random, 30 where the measures disagree, 10 of all shown twice to see how steady the answers are. The measure that agrees with him most is used;
with so few sets only clear differences count, and a tie goes to unit matching, which can be explained pair by pair. If neither beats the exact count, that stays.

**What it is used for:** what the planner aims at, and later the reward. The reported board score stays the exact count: a learned distance can be fooled by odd boards
that happen to score well. If the learned measure rises while the exact count falls, that is taken as such cheating until looked at by eye.

## Part 1: the target model

- Same network and encoder as `whole2_g0.005`, starting from the copying weights; new outputs instead of the action score.
- One example per state he decided in, with what the round really ended on (the replay of his actions, clean rounds only) as the answer.
- With the whole-board measure it also predicts the average of the 64 numbers of the end: the board closest to that average is the one with the
  smallest expected squared distance to where the player ends up, so no single target board has to be picked.
- Asked again after every shop, because what he ends on depends on what he is offered.
- Units he already has and usually keeps are easy, so it is judged on the **changes**, like the board score.

## Part 2: the planner (`src/models/next_action/planner.py`)

`plan(round, target) -> key`, the next action, asked again after each one.

1. **Without rolling:** search over buys, sells, moves, items and XP. Their order doesn't matter, so states with the same content count once (beam search).
   Worth of an end = how close its board is to the target by the measure chosen in part 0 (each unit counting by its chance), plus a smaller part for owned units,
   items and level, minus 0.005 per gold away from the target's gold.
2. **Rolling:** deal N shops of this level, plan each as in 1, take the average, minus the gold. Roll only if that beats the best end without rolling.
3. **Leaving it alone:** ending now is always one of the choices and wins ties.

**It must not see the future.** The simulator holds the recording's next shops. The planner's copies get shops from other games only
(`dealt_shops`), never the round's own. A test checks that changing the recording's later shops doesn't change the plan.

Shop odds: real shops of other games at the same level, as today. Copies other players hold are unknown, so chances for contested units come out too high.

## Order, and when to stop

0. **The measure.** Train part 0 (small, minutes on the card), Hamza answers the 60 sets, one measure is chosen.
1. **Known target (no training).** The planner gets the board, level and gold the player really ended with, and plays the round with the player's shops.
   On validation games. It should reach a board score of 80% or more (replaying the player's own actions gives about 94% boards right), with rolls within
   0.5 a round of the player's. Below that, the planner or simulator is what to fix, and part 1 waits.
2. **Predicted target.** Train part 1 with the big retraining. Settings are chosen on ~40 validation games, then one look at the mixed test games.
   Kept if the board score beats the best action model of that retraining by more than the margin of error, and rounds left alone don't get worse.
3. **After that, his call:** use the planner as it is, or let the action model learn from its plans.

Speed: an answer within a second on the laptop, for the overlay. Measured in step 1; fewer shops or a smaller beam if it is slower.

## Tests

The measure: a board against itself is 0; the order of units doesn't matter; Akali at 1 star is closer to Akali at 2 than to another champion, but not at 0; A to B is B to A.
Hand-made rounds first, each failing before the code exists: target already met -> end; one buy away -> buys it; a pair and gold to spare -> rolls;
the same without the gold -> ends; board full -> the right unit goes; the recording's later shops don't matter; the same seed gives the same plan.
