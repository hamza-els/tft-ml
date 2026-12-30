# Round simulator and free-run score

Asked for by Hamza, 2026-12-26: let the model play a whole round by itself and compare what stands at its end with
what he had. Stopping is then really tested, order stops mattering, and it says more about playing than how often one
guess is right. First as a score; as a training signal (reinforcement learning, starting from the trained model) only
after he has seen the score. Not in it: fights, other players, a whole game in one go (every round starts from his real state).

## Approaches

1. **Rules on the cleaned row (chosen).** The state is a cleaned row (a dict), an action changes a copy of it. The model's
   encoder reads it as it is, and replaying his actions checks simulator and readings in one go.
2. A full TFT engine with shared pool and fights: far more work, and nothing in the score needs it.
3. No simulator, comparing sets of guessed actions: that is today's `window` score; it never tests stopping or follow-ups.

## Step 1: "end" and the clock

- "end" is right on the state his last action of the round leaves, no longer only on the round's last frame (timer ~0,
  98% of them mid-fight, so the clock gave the answer away). Rounds without an action: the round's first state.
- The encoder gets a setting that hides `timer` and `planning`. The simulator has no clock.
- Models are trained again on these examples. Their first-guess numbers can't be compared with the ones before.

## Step 2: the simulator (`src/models/next_action/simulator.py`)

`Round(start row, world)`; `options()`; `do(key)`; `state` (a row); `over`. Keys are those of `windows.key`.
**World**, from his recording: his shops of this round in order, his open choices, and what came from outside, each in the
shop it came in.

| Action | What happens |
|---|---|
| buy | the slot's price is paid, the slot empties, the unit goes to the first free bench slot; bench full: only when it completes a star-up |
| star-up | three alike of one star become one, where a copy on the board stood, else the first; items are kept, more than three go to the column |
| sell | `sell_value`; its items go to the column |
| to_board / to_bench | over the team size by one is allowed for a swap; then only to_bench or selling from the board, until it fits |
| equip | the item leaves the column; two components become their recipe; at most three items |
| pick | an item goes to the column, an augment to the augments |
| reroll | free ones first, else 2 gold; **his next shop**; beyond his last one an empty shop, counted as "beyond" |
| buy_xp | 4 XP for `xp_cost`; levels from the XP table seen on footage (2, 6, 10, 20, 36, 60, 68 for levels 2-8 up) |
| end | the round is over; outside events not yet given are given now |

Hexes, bench order, taking items off and consumables are not chosen by the model, as before. What he did of these is
an outside event in both replay and free run, when it can still be done. No choice twice in a loop: an action that undoes one
of the same shop isn't offered again; 60 actions at most. How often either limit is hit is reported.

**Check: replaying his own actions** must give his real end of the round (last row of the round): board, all units with
stars, items on units, gold, level. Reported per part, with the causes of the misses. A miss is a misread action, a
missing rule or an outside event nobody saw. Rules are tuned on training games only. The replay's score is the ceiling
the free run is read against. Rounds without an own-board planning frame are left out and counted.

## Step 3: the score (`scoring.free_run`)

On the 34 held-out games, always taking the likeliest action. What counts is the **change** in the round (end minus start),
since doing nothing already gets much of the board right (in 12 training games the board of 122 of 296 rounds was the same
at start and end):

- board change: F1 of units (name, star) that came on and went off; the same for all units owned, and for items on units;
- rounds he left alone: the share the model leaves alone too;
- gold left (mean difference), level equal, rerolls (difference);
- beside it: do nothing, the simple rules, his own replay.

An equally good but different board counts as wrong: this measures playing like him, not playing well.

## Tests

Hand-made rows, one per rule in the table, then the replay on real games. Every bug found gets a test that fails first.

## Step 4: training on whole rounds, a small test (Hamza's go, 2026-12-26 evening)

`src/models/next_action/whole_rounds.py`. The trained big model plays rounds of the training games in the simulator and learns from how they end.

- **Tries:** each round is played 8 times, every choice drawn by its probability. All tries of a round are dealt the same shops past
  his last one, so luck doesn't decide which try was better; the next time the round comes up they are others.
- **Reward:** how well the board changes match his (F1 with 1 added above and below, so a round he left alone scores too), minus 0.02
  for each gold less than he had left. What he had = the replay of his own actions, so it can always be reached. Only rounds whose replay is clean.
- **Learning:** REINFORCE; each try against the mean of the round's other tries. Dropout is off for this part, as while playing.
  The normal copying loss on his examples runs beside it and holds the model near his play.
- **Choosing:** settings and when to stop only by the validation games of each run. The 34 held-out games are scored once, at the end.
- **Worth going on** if the held-out board score rises in all three runs by more than runs differ among themselves; else dropped.
- Not in it: learning to win (no fights, no placement), a second network that guesses the reward.
- **Result (same night): dropped.** Held-out board score 33.6 -> 29.9%, down in all three runs; it stops overspending but does too little. Numbers in CLAUDE.md.

### Second try (Hamza, 2026-12-26 night): a reward that is the score

- Board: the score pools all changes, F = 2 x right / (made + his). Its slope per round is `2 x right - F x (made + his)`, F being
  what the drawn tries score at the moment; divided by the changes of a usual round (his, twice). Large rounds weigh what they weigh in the score.
- Gold: off for every gold away from what he had left, more or less.
- Chosen on validation games, all three runs: how much a gold counts (0.02 or 0.005), by board F1 minus that times the mean distance in gold;
  then one look at the held-out games. They have been looked at once for the first reward, so they are a little less untouched.
- Worth going on: as before, the held-out board score up in all three runs by more than runs differ.
- **Result (same night): kept.** Held-out board score 33.6 -> 39.6%, up in all three runs. Items got slightly worse, as the reward doesn't see them. Numbers in CLAUDE.md.

### Third try (Hamza, 2026-12-26 night): items, bench and quiet rounds

The second reward lifted the board F1 (33.6 -> 39.6%) but not the share of perfect boards (43.5 -> 42.8%: better where he changed something, 11.5 -> 14.5%,
worse where he left it alone, 81 -> 76%), and items fell.

- Reward: the slopes of three pooled scores, board + 0.5 x all units + 0.5 x items, each over the changes of a usual round; minus 0.005 for each gold
  away from his; minus a flat `quiet` for touching the board in a round he left it alone (0.2 or 0.5).
- From the second round's weights (same validation games per seed), 300 updates.
- Chosen on validation games, mean of the last three checks: board F1 + perfect boards + 0.5 x (units + items) - 0.005 x distance in gold.
- Kept if on the held-out games perfect boards rise in all three runs and the mean board F1 doesn't fall. Third look at those games for this method.

Result: dropped by the rule. Perfect boards rose in all three runs (42.8 -> 46.1%), the mean board F1 fell (39.6 -> 36.8%). The second reward's model stays, so
the data-size test below uses the second reward, and its row C is that model.

### How much do more games help? (Hamza, 2026-12-26 night; `~/tft_data/set19/datasize.py`)

Everything from scratch on fewer games, as the model in use already copied from all of them. Three runs per row; the first 40 / 80 of each seed's training games,
so the sizes are nested. The 15 validation games per seed are the same for every row, which leaves 138 games to train on in the row "all 153".

| | Copying | Whole rounds |
|---|---|---|
| A | 40 | same 40 |
| B | 80 | same 80 |
| C | 138 | 138 |
| D | 40 | 138 |

- Same model, updates, learning rate and reward (the one that wins the third try). Shops dealt past his last one come from the row's own training games
  while training; validation and the held-out games use the pool of all 153 for every row.
- Read as: only a gap of about 2 points of board F1 that shows in all three runs counts. A -> B -> C is the curve; D near C would mean that whole rounds
  need the games and copying doesn't.

## A round goes on to the next round's start (Hamza, 2026-12-28)

Target and check are the start of the next round, not the last planning frame; numbers in `2026-12-28-round-judge-design.md`. Item scores from before are against the old, incomplete targets: don't compare across.

## How many rounds and tries per update (2026-12-30, measured on the flagship, nothing trained)

Each of 512 training rounds played 32 times (reward 2); its own gradient made with its first 4 / 8 / 16 / 32 tries. Expected agreement (cosine) of two independent updates, from what different rounds' gradients share; checked directly on random halves of 256 rounds (0.25 / 0.41 / 0.63 / 0.72 against 0.23 / 0.40 / 0.61 / 0.70 expected):

| tries | 32 rounds | 64 | 128 | 256 |
|---|---|---|---|---|
| 8 | 0.08 | 0.14 | 0.25 | 0.40 |
| 16 | 0.16 | 0.28 | 0.44 | 0.61 |
| 32 | 0.22 | 0.37 | 0.54 | 0.70 |

- 32 x 8 (all runs so far) is almost only noise per update; those runs lived off the average over many updates. 90% ranges are wide (32 x 8: 0.03-0.13, 128 x 16: 0.31-0.55).
- For the same number of plays, more rounds or more tries come out about even (32 x 32: 0.22, 128 x 8: 0.25). Plays needed for an agreement of 0.5: 3,082 / 2,630 / 3,543 with 8 / 16 / 32 tries, not told apart.
- A tenth of the rounds makes ~70% of the noise.
- 19 ms a play on the laptop, playing takes ~5x as long as the gradients. Policy part only, raw gradient, every 16th weight.
Scripts `~/tft_data/set19/judge/rl_noise.py`, `rl_noise2.py`.

## Whole rounds on the flagship, combined reward (2026-12-30, laptop, 2 h 12 min)

`learn(..., apart=boards_apart, far=2)`: board score's slope - 2 x distance to his board (half pairing units, half embedding; board units with stars and items only) - 0.005 a gold; 128 rounds x 16 tries, ended by its rule after 180 updates, best at 120 (chosen on 500 other validation rounds: 43.6 -> 52.2%, flattered by the choice). The judge's 480 validation rounds, one run, 95% intervals over 40 games:

| | board | units | items | first guess | perfect boards | perfect where he changed something | left alone when he did | gold / rolls |
|---|---|---|---|---|---|---|---|---|
| flagship | 40.2% | 54.2% | 44.1% | 60.4% | 47.1% | 16.4% | 83.9% | -7.0 / 4.0 |
| new (`play_v4_combined_0.pt`) | 44.1% | 54.9% | 43.0% | 60.4% | 45.8% | 19.1% | 78.0% | -5.8 / 3.7 |

- Board +4.0 (+1.1 to +6.7); units +0.8 (-1.0 to +2.6) and items -1.1 (-5.2 to +3.0) could be chance. Against the judge's choice (42.7%): +1.4 (-1.6 to +4.7), could be chance.
- The distance to his board did not get smaller (0.142 -> 0.143), so nothing shows that the embedding part helped; there was no run with the old reward beside it.
- Test games not used. Scripts `~/tft_data/set19/judge/rl_run.py`, `rl_cmp.py`.
- **The aim (Hamza, 2026-12-30): play well by copying these players' rounds.** Losing a round can be right or the only option, and placement depends on luck; the players know that, and it can't be coded in without copying them. So no reward from HP lost or placement. Faults of the scores so far as measures of copying: only one of several good rounds counts as right, and bench and unused items are left out of the reward used here.

## The distance alone (Hamza, 2026-12-30)

Reward = minus the distance to the player's round, nothing else; the distance covers the whole state (`state_distance.py`). His idea: distance only, with bench and game state in it, and more or fewer moves than his punished alike.

- **Parts:** units wrong on the board and on the bench (paired up; stars and items on them count), unused items, gold, XP over all levels, number of moves. Each over what he changes in a usual round (0.8 units, 2.1 units, 0.9 items, 10 gold, 4.5 XP, 10 moves), so 1 = as far as a usual round goes. Weights 2, 1, 1, 0.5, 0.5, 1: gold and XP swing the most and are mostly one decision.
- **Computed, not learnt:** the embedding tells the ends of one round apart no better than pairing. HP, streak and opponents are the same in every try, so they can't count.
- **Checked before (160 training rounds, flagship):** doing nothing 1.06, likeliest play 0.84, best of 16 tries 0.46; the best try by this distance also has the better board (72.5 against 45.7%).
- **Known faults:** a wrong extra move costs a bit more than a missing one, so it leans towards fewer moves; only his way of playing the round counts as right; tries past his last shop see other shops than he would have.
- **Run:** `~/tft_data/set19/judge/rl_state.py`, 128 rounds x 16 tries, 100 to 200 updates, copying loss beside it as before.

**Result (2026-12-30, one run, 100 updates in 66 min, card up to 66 C; ended by its rule, though its last check was the best).** 480 validation rounds not used for choosing, flagship -> new, 95% interval over the 40 games:

| | Flagship | Combined reward (night before) | Distance alone |
|---|---|---|---|
| Distance | 0.880 | - | **0.795** (-0.114 to -0.056) |
| Board F1 | 40.2 | **44.1** | 41.7 (-1.3 to +4.2 points) |
| Units F1 | 54.2 | 54.9 | 56.1 (-0.1 to +4.1) |
| Items F1 | 44.1 | 43.0 | 45.4 (-1.8 to +4.7) |
| Gold against his | -7.0 | -5.8 | -2.1 |
| Left alone when he did | 83.9 | 78.0 | 86.2 |

Rolls 4.0 -> 2.6 (he 1.5), moves 10.1 -> 7.8 (he 9.5: now too few), first guess 60.4 -> 59.5%. Nearer in every part but unused items; most in gold and XP. Against the combined reward no board, units or items difference is beyond chance. Most of the gain came in the first 30 updates. Weights `play_v4_state_0.pt`, `rl_state.{json,npz}`, `rl_state_cmp.py`.
