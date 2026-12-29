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

## Income as an input (Hamza, 2026-12-28; for the big retraining, not built)

Already in the state: gold, interest, gold to the next interest step (46 -> 4; 0 from 50 on), streak, stage and round. Per action: gold left, and whether it costs an interest step.
Missing, to be added:

- **state:** expected income at the next round's start, `economy.round_income` with the gold held now (base + interest + streak gold, no income at x-5, interest caps of augments).
  Without the +1 for a won fight and loot, which nobody knows yet;
- **per action:** the income after it, the change against now, and the gold to the next step after it;
- **selling:** it counts as price 0 today, so a sale that reaches the next interest step isn't shown. The unit's sell value goes in.

It changes the input size, so the stored models can't use it. Checked by training the copying model with and without it on the same games and seeds.

## More inputs (Hamza agreed 2026-12-28; for the big retraining, not built)

Exact rules, from the current screen:

1. **Chance to hit:** per champion he holds or could buy, the chance that one reroll shows it at this level. Odds per cost counted from the shops of the training games.
   Copies other players hold are unknown, so it is a little too high for contested units.
2. **Trait progress:** per trait units on the board, units missing to the next step, step reached.
3. **Leveling:** gold the next level costs now, and whether the free XP of the next round gets there anyway.
4. **Bench value:** what the bench would sell for.

Knowledge from other games, counted on the training games only (else the test games leak in):

5. **Unit fits the board:** how often players have it beside the units already there; later from the state embedding.
6. **Item fits the unit:** how often that item is on that champion; and the full items his components can make.

History. Today the model sees the current screen only, plus two counts for this round (rerolls and actions so far). The setting `past` adds the round's last 8 actions; it raised the first guess
and not the board score. To be added, as a short summary and not as whole earlier screens:

7. **The last 5 rounds:** HP lost, gold, level and rerolls of each.
8. **This round so far:** the board it began with against now, champions bought and sold, cards seen in this round's shops and left.

Tested in groups, same games and seeds, each kept only if it helps on validation games: income and leveling (1, 3, 4 and the section above), traits (2), fit (5, 6), history (7, 8).
Order of the games in training doesn't change; the simulator has to carry 7 and 8 along in played rounds, with a test that they equal what the recording gives.
