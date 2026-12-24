"""
Gold the game pays by rule: round income and the gold for a won fight.

Checked on footage 2026-12-23 (6 sample games, then 51 others of the stored ones): the income of a
round lands on the very frame the stage text changes to it, and is
    base + 1 per 10 gold held (at most 5) + streak bonus
exactly in 79 of 83 readable round changes (525 on the other games, where most of the misses are the
known gold misreads). The +1 for a fight won against a player lands on the frame the streak counter
goes up (71 of 76). The carousel round x-4 is paid when it starts; nothing comes at x-5.
Set 18's numbers (wiki.leagueoflegends.com/en-us/TFT:Gold has the streak bonus from 3 on; the footage
shows it from 2 on): check them on a new set's footage.
"""

FIRST_ROUNDS = {(1, 1): 0, (1, 2): 0, (1, 3): 2, (1, 4): 2, (2, 1): 3, (2, 2): 4}
BASE, MAX_INTEREST, WIN_GOLD, ROUND_XP = 5, 5, 1, 2
LAST_ROUND = {1: 4}                        # stage -> its last round (7 for every other stage)
CAROUSEL = 4                               # the round of a stage (from 2 on) that is a carousel


def is_next(a: tuple, b: tuple) -> bool:
    """Whether round b follows round a directly ((stage, round) each)."""
    return b == ((a[0] + 1, 1) if a[1] >= LAST_ROUND.get(a[0], 7) else (a[0], a[1] + 1))


def is_pve(rnd: tuple) -> bool:
    """Rounds against monsters, whose orbs drop gold and units: stage 1 and x-7."""
    return rnd[0] == 1 or rnd[1] == 7


def streak_gold(streak) -> int:
    n = abs(int(streak or 0))
    return 3 if n >= 6 else 2 if n == 5 else 1 if n >= 2 else 0


def paid(rnd: tuple) -> bool:
    """Whether a round pays income when it starts (not the one after a carousel, nor 1-1 / 1-2)."""
    return FIRST_ROUNDS.get(rnd, BASE) > 0 and not (rnd[0] >= 2 and rnd[1] == CAROUSEL + 1)


# Augments that change the interest (from their texts; none seen on footage yet). What Hustler and Investment Strategy
# pay instead or on top isn't in the texts we have.
INTEREST = {"Hedge Fund": 10, "Hustler": 0, "Going Long": 0}


def round_income(rnd: tuple, held: int, streak, augments=()) -> int:
    """Gold paid when round rnd starts, holding `held` gold with this streak."""
    if not paid(rnd):
        return 0
    cap = next((INTEREST[a] for a in augments or () if a in INTEREST), MAX_INTEREST)
    return FIRST_ROUNDS.get(rnd, BASE) + min(cap, max(0, held) // 10) + streak_gold(streak)


def is_fight(rnd: tuple) -> bool:
    """Rounds against another player."""
    return not is_pve(rnd) and rnd[1] != CAROUSEL


STUDY = (2, 3)                             # Patient Study: XP after a player fight, won or lost
EPOCH, CLEAR_MIND, TIME_SKIP = (4, 8), 3, 32


def round_xp(rnd: tuple, augments=()) -> tuple[int, ...]:
    """
    XP that can come as round rnd starts, likeliest first: 2 every round. Seen on footage (2026-12-24, every round
    change of 3 games): Late Game Scaling 4 in all at the start of a round against a player (LTMieHzCBSw/game_07),
    Patient Study 2 for a win and 3 for a loss once such a round is over, a moment before the next or with it.
    From the texts on the choice cards: Epoch (and Epoch+, one name here) 4 / 8 at every stage start, Clear Mind 3 after
    a player fight with an empty bench, Time Skip 32 once, three rounds after its pick.
    """
    had = augments or ()
    before = (rnd[0], rnd[1] - 1) if rnd[1] > 1 else (rnd[0] - 1, LAST_ROUND.get(rnd[0] - 1, 7))
    if "Late Game Scaling" in had and is_fight(rnd):
        out = [2 * ROUND_XP, ROUND_XP]
    elif "Patient Study" in had and is_fight(before):
        out = [ROUND_XP + x for x in STUDY] + [ROUND_XP, STUDY[1]]
    else:
        out = [ROUND_XP]
    if "Epoch" in had and rnd[1] == 1 and rnd[0] >= 2:
        out = [out[0] + x for x in EPOCH] + out
    if "Clear Mind" in had and is_fight(before):
        out += [out[0] + CLEAR_MIND, CLEAR_MIND]
    if "Time Skip" in had:
        out.append(out[0] + TIME_SKIP)
    return tuple(dict.fromkeys(out))


def xp_cost(augments=()) -> int:
    """Gold for one XP buy (4 XP)."""
    return 3 if "Upward Mobility" in (augments or ()) else 4


def win_rows(rows: list[dict]) -> set[int]:
    """Rows at which a won fight's gold came in: the streak counter goes up to a win streak."""
    out, last = set(), None
    for i, r in enumerate(rows):
        s = r.get("streak")
        if s is None:
            continue
        if last is not None and s > last and s > 0:
            out.add(i)
        last = s
    return out
