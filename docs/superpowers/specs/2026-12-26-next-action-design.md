# Next action from one frame: how many games do we need?

Decided with Hamza, 2026-12-26. One model: given a frame (the cleaned state, not pixels), predict the next action with
its details. No HP, placement or shop models for now.

**Targets.** Order inside a window doesn't matter, so the target at a state is the set of actions still to come:
- setting `shared` (Hamza): everything is interchangeable until the next reroll, new shop or choice;
- setting `own`: buys, sells and XP until then; equips and board / bench moves until the round ends.

Only net changes count (off the board and on again, bought and sold again: nothing). A reroll is a target only when
nothing of its shop is left to do, `end` only when nothing is left in the round. A target must be possible in that state.

**Choices scored.** buy (each shop card), sell / to_board / to_bench (each unit), equip (each item on each unit), pick
(each card offered), reroll, buy_xp, end. Left out for now: which hex, bench order, taking items off, using consumables.

**Models.** A linear model on hand-made features, a small network (MLP), a transformer over units / shop / items; the
best one also with the actions done before in the round. All give one score per choice; the networks' loss is minus the
log of the probability on the target set.

**Test.** ~30 held-out games from whole recordings never trained on. 25 / 50 / 100 / ~150 training games, several draws each.
Scores: first guess right (type, full action), a right one in the top 3, and per window how much of the set is found.
Compared with the commonest action and simple rules.
