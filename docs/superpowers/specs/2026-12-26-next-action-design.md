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

### Result of the extra inputs (2026-12-28)

Copying only, 372 training / 40 validation / 49 test games (29 shoma, 20 BoxBox), 256x4 model; the off groups are zeros. Old inputs and all four groups twice (two seeds), single groups once (Hamza). Minus the old inputs of the same seed, 95% interval over the test games:

| Inputs | First guess | Board score |
|---|---|---|
| old | 58.7% | 39.3% |
| + income | +0.2 (-0.6..+1.0) | +0.0 (-1.6..+1.6) |
| + traits | -0.6 (-1.4..+0.3) | -0.3 (-2.5..+2.0) |
| + fit | +0.7 (-0.2..+1.6) | +0.4 (-1.6..+2.6) |
| + history | +2.5 (+1.6..+3.3) | -0.1 (-1.8..+1.9) |
| all four | +2.7 (+1.8..+3.6), 61.4% | +1.1 (-0.7..+2.7), 40.4% |

History carries nearly the whole gain; the board score is not clearly better with any. Rerolls stay too many (4.2 a round, the players 1.8). How often quiet rounds are left alone and how much it rolls differ a lot between two runs of the same version, so single runs say little about them. All four stay on for the next models.
Scripts `~/tft_data/set19/inputs/{prep3,run3,queue3,report3}.py`, weights `play_v3_copy_{base,all}_{0,1}.pt`.

### Does noise in the actions hold the model back? (Hamza, 2026-12-28): hardly

90 random games (45 per player), 2,412 rounds: the actions replayed from a round's start give the board read at its end in 92%, all units 91%, items 89%, level 99%, everything 77%. Proven actions 95.4% (equip 88.3%).
All new inputs, copying, one run each, 49 test games:

| Trained on | Examples | First guess | Board score |
|---|---|---|---|
| rounds whose replay matches the screen | 68,341 | 60.6% | 39.5% |
| as many examples from rounds at random | ~68,300 | 59.9% | 39.9% |
| everything (`all_0`) | 94,197 | 61.6% | 40.4% |

Matching minus random: first guess +0.7 (-0.4..+1.9), board -0.4 (-2.7..+2.1); validation +0.2 and -2.4. Everything minus random: first guess +1.7 (+0.9..+2.5). So the noisy rounds are worth keeping, and more games help more than cleaner ones.
The finished models guess no worse on test rounds whose replay does not match (63.6 against 60.9%). Not covered: misreads that are the same at a round's start and end.
Scripts `~/tft_data/set19/inputs/{queue_noise,noise_free}.py` (`run3.py 0 all@clean all@random`), `~/tft_data/set19/judge/noise.py`.
