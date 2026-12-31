"""
Tells whether a frame shows the player's own board, and whether it is the
planning phase.

Own board: every player has a different arena skin, and the camera leaves the
player's own arena whenever they fight on an opponent's board or scout. The
HUD (gold, shop, HP) stays the player's own the whole time, but the units on
screen are then somebody else's. Each frame gets a small colour signature from
patches of scenery around the board; within one game the most common signature
is the player's own arena, and frames far from it are away or scouting.
(Round-transition frames, where the arena is dimmed, also come out as "not
home" — they are not useful for reading units either.)

The augment bar is a stronger sign when it is showing (see
src/vision/augments.py): on the left it is the player's own board, on the
right it is someone else's. In combat both players' bars show at once, the
board owner's on the left and the visitor's on the right. `home_board_rows`
uses the bar first and falls back to the arena colour when no bar is on
screen (early game, or the bar hidden) or both are (combat).

Planning phase, signs that must all agree (`planning_rows`):
  - The round timer bar under the stage bar drains during planning and
    refills when combat starts. Within one round, frames before the first
    refill are planning; everything after is combat. A frame with the timer
    empty is the instant combat starts and does not count.
  - A player can only place units on their own half, so during planning the
    far part of the board has no health bars (`is_planning`). This covers
    rounds whose planning frames were not captured, where the timer alone
    would mistake the whole round for planning.
  - The "Combat" banner is not up (`combat_banner`, also in `is_planning`):
    it shows for the first second or two of a fight, when units already face
    the enemy but enemy health bars may not be drawn yet.
"""

from bisect import bisect_left
from pathlib import Path

import cv2
import numpy as np

from src.utils.config import vision_cfg

_ROOT = Path(__file__).resolve().parents[2]
from src.vision.board import green_mask, health_bar_pixels


def arena_signature(frame: np.ndarray, cfg: dict | None = None) -> list[float]:
    """Mean colour of each scenery patch, flattened (3 numbers per patch)."""
    cfg = cfg or vision_cfg["arena"]
    sig: list[float] = []
    for x, y, w, h in cfg["patches"]:
        sig.extend(float(v) for v in frame[y:y + h, x:x + w].reshape(-1, 3).mean(axis=0))
    return [round(v, 1) for v in sig]


def home_board_mask(signatures: list, cfg: dict | None = None) -> list[bool]:
    """True where a frame's signature is close to the game's most common arena."""
    cfg = cfg or vision_cfg["arena"]
    known = [s for s in signatures if s]
    if not known:
        return [False] * len(signatures)
    median = np.median(np.array(known, dtype=np.float32), axis=0)
    limit = float(cfg["max_distance"])
    return [bool(s) and float(np.abs(np.array(s) - median).mean()) <= limit for s in signatures]


NEAR_OWN = 40          # own-board frames either side of a frame that say how his arena looks at that time
MIN_OWN = 20           # fewer than this in the whole game: the game's commonest arena decides


def _home_by_colour(rows: list[dict], cfg: dict | None = None) -> list[bool]:
    """
    True where the arena looks like his own at that point of the game. In Set 19 an arena can change
    during the game (a street in stages 1-2, a concert stage from 3-1; one look per game made all of
    stage 1 someone else's board, 2026-12-23), so the look comes from the nearest frames that are surely
    his own: only his augment bar on screen, before and after.
    """
    cfg = cfg or vision_cfg["arena"]
    sigs = [r.get("arena_sig") for r in rows]
    own = [i for i, r in enumerate(rows) if sigs[i] and r.get("stage") != 1 and r.get("augments") and not r.get("away_augments")]
    if len(own) < MIN_OWN:
        return home_board_mask(sigs, cfg)
    looks = np.array([sigs[i] for i in own], dtype=np.float32)
    limit = float(cfg["max_distance"])
    medians: dict[tuple[int, int], np.ndarray] = {}
    out = []
    for i, sig in enumerate(sigs):
        k = bisect_left(own, i)
        near = [(a, b) for a, b in ((max(0, k - NEAR_OWN), k), (k, min(len(own), k + NEAR_OWN))) if b > a]
        for ab in near:
            if ab not in medians:
                medians[ab] = np.median(looks[ab[0]:ab[1]], axis=0)
        out.append(bool(sig) and any(float(np.abs(np.array(sig) - medians[ab]).mean()) <= limit for ab in near))
    return out


def pve_round(stage, round_num) -> bool:
    """
    Rounds against monsters: stage 1 from 1-2 on, and x-7. The monsters stand on the far half
    with their health bars all through planning, so is_planning's far-half rule can't be used
    there (2026-11-24: no stage-1 frame of TRYn_hEfx7Y had passed it, so stage-1 units were never read).
    """
    if stage is None or round_num is None:
        return False
    return (int(stage) == 1 and int(round_num) >= 2) or (int(stage) >= 2 and int(round_num) == 7)


def home_board_rows(rows: list[dict], cfg: dict | None = None) -> list[bool]:
    """
    For one game's state rows: True where the player's own board is on screen.

    Rows need `augments` / `away_augments` (augment bar) and `arena_sig`.
    Rows from before those fields existed count as home.
    """
    sigs = [r.get("arena_sig") for r in rows]
    by_colour = _home_by_colour(rows, cfg) if any(sigs) else [True] * len(rows)
    out = []
    for row, colour in zip(rows, by_colour):
        if row.get("stage") == 1:
            # No augments exist before 2-1: a bar read then is something else (2026-11-24: in
            # wszJroIjlMs and 4U1ElMhf6m8 a "bar" on the right marked most of stage 1 as someone
            # else's board, so its units were never read).
            out.append(colour)
        elif row.get("away_augments") and row.get("augments"):
            # In combat both players' bars show (the board owner's on the left, the
            # visitor's on the right), so the bars don't say whose board it is.
            out.append(colour)
        elif row.get("away_augments"):
            out.append(False)
        elif row.get("augments"):
            out.append(True)
        else:
            out.append(colour)
    return out


def timer_fill(frame: np.ndarray, cfg: dict | None = None) -> float:
    """How full the round timer bar is, 0-1 (turquoise pixels along the bar)."""
    cfg = cfg or vision_cfg["arena"]
    x, y, w, h = cfg["timer_bar"]
    px = frame[y:y + h, x:x + w].astype(np.int16)
    b, g, r = px[..., 0], px[..., 1], px[..., 2]
    lit = ((g > 170) & (b > 160) & (r < 150)).mean(axis=0) > 0.5   # per column
    return round(min(1.0, float(lit.sum()) / float(cfg["timer_bar_length"])), 3)


def planning_rows(rows: list[dict], cfg: dict | None = None, pve_candidates: bool = False,
                  landing: bool = True, fights: list | None = None, from_starts: bool = False) -> list[bool]:
    """
    For one game's state rows in frame order: True where the frame is in the
    planning phase (timer not yet refilled this round, and no health bars on
    the far part of the board).

    PvE rounds (pve_round): the far-half rule fails where the monsters stand
    in the far half, and the timer misses fights whose round kept no planning
    frame before them, so a frame there that fails the far-half rule counts
    only with the game's "units / team size" counter read on it (drawn in
    planning only; stored by read_units.py). One that passes it counts as
    usual (knB6dE8Rbgg's x-7 monsters stand outside the band; requiring the
    counter there lost 77 of Hamza's labelled crops, the monster covering it). pve_candidates:
    every PvE frame the timer allows, for read_units.py to check the counter on.
    landing: leave out each round's first instant of planning (landing_rows).
    fights: a list to fill with, per row, whether the round's timer has refilled (the fight for sure; not every
    frame that isn't planning is one).
    from_starts: the rows come from a reader that jumps from round start to round start, so each round's first
    row is its start (else only one read right after the round before is). It skips the landing second itself.
    """
    cfg = cfg or vision_cfg["arena"]
    refill = float(cfg["timer_refill"])
    empty = float(cfg["timer_empty"])
    out, vetoes, stretches = [], [], []
    fights = [] if fights is None else fights
    current_round, last_fill, in_combat, stretch = None, None, False, 0
    hidden = False                                    # the row before had no timer to see (read at zero)
    started, seen_rounds, whole = None, set(), set()  # the round's start (s); stretches seen from their start
    begun, early, before = None, [], None             # the round's start when surely seen (s); rows of its first seconds
    noise = _timer_noise(rows, refill, empty)
    drained, fought, last_sec = False, set(), None   # the last fill was reached by draining; rounds whose fight surely began
    for row, noisy in zip(rows, noise):
        key = (row.get("stage"), row.get("round_num"))
        fill = row.get("timer_fill")
        # a new round, or the stage unread: the timer is followed afresh. (Following rounds on the
        # filtered stage sequence instead, across unread stages, was tried 2026-12-05: it caught a
        # few fights whose stage went unread for a moment (Lg5Nucgkfqo/game_04 4-1) but lost
        # planning in ~15 rounds to timer noise, most around augment choices.)
        if key != current_round:
            started = _row_sec(row) if _next_round(current_round, key) and key not in seen_rounds else None
            current_round, last_fill, in_combat, stretch, drained = key, None, key in fought, stretch + 1, False
            hidden = False
            seen_rounds.add(key)
            if started is not None:
                whole.add(stretch)
            sure = from_starts or (started is not None and before is not None and started - before <= START_GAP_S)
            begun = _row_sec(row) if sure and None not in key else None
        before = _row_sec(row)
        early.append(None not in (begun, before) and before - begun < MIN_PLANNING_S)
        # An empty timer is the instant planning ends: units are already
        # turning to face the enemy.
        ending = fill is not None and fill <= empty
        # A reading at (near) zero is also what a hidden timer looks like: the
        # augment choice covers it at the start of 3-2 and 4-2. Such a reading
        # must not be the "before" of a refill, or the timer reappearing
        # (0.0 -> 0.85) reads as combat starting and the whole round's planning
        # is lost (86 of 254 x-2 rounds had no planning frame). A real combat
        # start still shows: the timer drains gradually, so the jump from its
        # last visible value (e.g. 0.10 -> 0.52) is a refill.
        # The first reading after a hidden timer can be half covered still (cards fading: 0.0, 0.126, 0.517 in
        # 11q1c-qgT18/game_04 at 4-2): it is no "before" of a refill until the next one agrees.
        half_covered, hidden = hidden and last_fill is None and not ending, ending
        if fill is not None and not ending and not noisy and not half_covered:
            ran_out = drained and last_fill <= RAN_OUT
            if last_fill is not None and fill - last_fill >= (min(refill, COUNTDOWN_RISE) if ran_out else refill):
                # just after the round changed, a short countdown runs out and the planning timer
                # starts: not the fight (see _lift_from_round_start)
                if started is None or _row_sec(row) - started >= MIN_PLANNING_S:
                    in_combat = True
                    if ran_out and (key[0] or 0) >= 2:
                        fought.add(key)
            sec = _row_sec(row)
            drained = last_fill is not None and (0 < last_fill - fill <= _clock(last_sec, sec) + 0.05
                                                 or (drained and fill == last_fill))
            last_fill, last_sec = fill, sec
        # the frame classifier's veto (src/vision/frame_classifier.py, stored by read_units.py):
        # a fight that passed the rules for an instant
        vetoed = combat_vetoed(row.get("combat_p"), row.get("board_counter"), cfg)
        # PvE rounds: the stored flag fails on the monsters' bars (pve_round); timer and veto decide
        counter = row.get("board_counter")
        counted = isinstance(counter, (list, tuple)) and len(counter) > 1 and counter[1] is not None
        flag = bool(row.get("planning")) or (pve_round(*key) and (pve_candidates or counted))
        out.append(flag and not in_combat and not ending and None not in key and not vetoed)
        # failed only on the frame itself (far-half bars, banner, veto, or the timer hidden at
        # zero), not on a timer refill
        vetoes.append(not out[-1] and not in_combat and None not in key)
        stretches.append(stretch)
        fights.append(in_combat)
    for i, row in enumerate(rows):                    # no fight starts this soon, whatever the picture says
        if early[i] and vetoes[i] and (row.get("timer_fill") or 0) > max(empty, LAST_PLANNING_FILL):
            out[i] = True
    _lift_before_countdown(rows, out, fights, empty)
    _lift_from_round_start(rows, stretches, whole, fights, out, vetoes, empty)
    _lift_bracketed(rows, stretches, out, vetoes)
    if not landing or from_starts:
        return out
    return [p and not land for p, land in zip(out, landing_rows(rows, out, cfg))]


# A fight never starts this soon after its round does: on the 11 full-frame VODs (2026-12-22) the
# timer's first refill comes 14 s+ after the label changes in 1,862 of 2,035 rounds; the earlier
# ones are the countdown before planning running out (Cu-Mg0jpCSs/game_02 2-1: 0.25 -> 0.98).
MIN_PLANNING_S = 12.0
START_GAP_S = 3.0            # a round's first row is its start when the round before was read this short before
# At or below this fill (~2.5 s left) before the refill, a frame is left to the picture: the fight's
# first frames can still read 0.04-0.05 (6 of Hamza's 19 wrong-frame labels, e.g. knB6dE8Rbgg/game_04 21464).
LAST_PLANNING_FILL = 0.08


# A timer seen running down to this is at planning's end; the "Combat" countdown then shows as a rise of only
# ~0.10-0.12 before the fight's own refill (Hamza's wrong-frame labels on Set 19, 2026-12-24: 0.05 -> 0.15 -> 0.10
# -> 0.93). Such a rise is the fight for sure, also across an unread stage later in the round (`fought`:
# K9afoFFDdHk/game_02 3-7, the stage unread on one frame mid-fight, the fight after it passed as planning).
RAN_OUT = 0.15
COUNTDOWN_RISE = 0.05
# The planning timer drains ~0.03-0.05 a second: a lower reading that the time since the one before explains is no dip.
DRAIN_PER_S = 0.06
# The "Combat" countdown drains ~0.25 a second.
FAST_DRAIN_PER_S = 0.12
FULL_REFILL = 0.4                    # the fight's own timer appearing (it starts at ~0.97)


def _clock(before: float | None, now: float | None) -> float:
    """How far the planning timer can have run between two times (s); 0 when a time is unknown."""
    return DRAIN_PER_S * (now - before) if before is not None and now is not None else 0.0


def _row_sec(row: dict) -> float | None:
    return row.get("time_sec", row["frame"] / 2 if "frame" in row else None)


def _next_round(a: tuple | None, b: tuple) -> bool:
    """b is the round right after a, both read, from stage 2 on, and not a carousel (x-4: no planning)."""
    if a is None or None in a or None in b or b[0] < 2 or b[1] == 4:
        return False
    return (b[0] == a[0] and b[1] == a[1] + 1) or (b[0] == a[0] + 1 and b[1] == 1)


COUNTDOWN_S = (2.0, 8.0)             # how long the "Combat" countdown stands between its two refills (it runs ~4-5 s)
# When a fight starts, in seconds from the last sight of the round before (53 Set 19 games, 2026-12-25: 525 of 636
# countdowns found in ordinary rounds at 27-42, the others at 57-80, which is overtime; 104 of 127 in augment rounds
# at 48-56). x-7: the monsters' rounds.
SECOND_REFILL = 0.3                  # the countdown's last second can fall between two kept frames
FIGHT_STARTS = {"augment": (45.0, 58.0), "pve": (16.0, 26.0), "other": (26.0, 44.0)}
AUGMENT_ROUNDS = ((2, 1), (3, 2), (4, 2))


def _countdown(rows: list[dict], group: list[int], since: float | None, window: tuple[float, float]) -> int | None:
    """
    Where a round's fight starts, by its timer: it runs out (to RAN_OUT), refills, drains fast (the "Combat"
    countdown) and refills again within COUNTDOWN_S, `window` seconds after `since` (the round's start; overtime
    looks the same but comes later). The row of the first refill; None when it wasn't seen.
    """
    seen = [(i, _row_sec(rows[i]), rows[i]["timer_fill"]) for i in group if rows[i].get("timer_fill") is not None]
    for k in range(1, len(seen)):
        i, sec, fill = seen[k]
        if sec is None or since is None or not window[0] <= sec - since <= window[1] \
                or seen[k - 1][2] > RAN_OUT or fill - seen[k - 1][2] < FULL_REFILL:
            continue
        low = fill
        for (_, before, _), (_, now, value) in zip(seen[k:], seen[k + 1:]):
            if now - sec > COUNTDOWN_S[1]:
                break
            if value - low >= SECOND_REFILL and now - sec >= COUNTDOWN_S[0] \
                    and fill - low >= FAST_DRAIN_PER_S * (before - sec):
                return i
            low = min(low, value)
    return None


def _lift_before_countdown(rows: list[dict], out: list[bool], fights: list[bool], empty: float) -> None:
    """
    Everything in a round before its fight's countdown (_countdown) is planning, whatever the picture or the timer said
    until then: augment cards sliding over the timer looked like a refill, and an unread stage kept the round from
    counting as seen from its start. In 14 of 1,295 rounds of the 53 Set 19 games no planning frame was left, nearly
    all augment rounds (2-1, 3-2, 4-2: 9UQXNhcp0Xc/game_06 4-2, LTMieHzCBSw/game_02 2-1; 2026-12-25). Only for a round
    whose label came right after the round before's: one first seen mid-fight can show overtime, which looks alike. In
    place.
    """
    groups: list[tuple[tuple, list[int]]] = []
    for i, row in enumerate(rows):
        key = (row.get("stage"), row.get("round_num"))
        if None in key:
            continue
        if not groups or groups[-1][0] != key:
            groups.append((key, []))
        groups[-1][1].append(i)
    for (before, last), (key, group) in zip(groups, groups[1:]):
        if key[0] < 2 or key[1] == 4 or key not in ((before[0], before[1] + 1), (before[0] + 1, 1)):
            continue
        kind = "augment" if key in AUGMENT_ROUNDS else "pve" if pve_round(*key) else "other"
        fight = _countdown(rows, group, _row_sec(rows[last[-1]]), FIGHT_STARTS[kind])
        if fight is None:
            continue
        early = [i for i in group if i < fight]
        running = [i for i in early if (rows[i].get("timer_fill") or 0) > max(empty, LAST_PLANNING_FILL)]
        for i in early:
            fights[i] = False
            if running and i <= running[-1]:
                out[i] = True


def _lift_from_round_start(rows: list[dict], stretches: list[int], whole: set, fights: list[bool],
                           out: list[bool], vetoes: list[bool], empty: float) -> None:
    """
    A round is planning, then the fight, and the timer refills in between: in a round seen from
    its start (`whole`: its label came right after the round before's) and whose refill was seen,
    every frame before the refill is planning, whatever the picture says. The far-half rule fails
    on his own late boards, whose tall front-row units (Big Furry Friend) reach into the far half,
    for the whole round, so _lift_bracketed had no planning frame to start from: on the 11
    full-frame VODs (2026-12-22) 210 of 1,918 rounds (carousels aside) had no planning frame, 800
    of his actions in the ones lost to the picture (vzUwGQ4GxFQ/game_02 4-3, Lg5Nucgkfqo/game_07
    4-7). Not the frames with the timer (nearly) run out right before the refill
    (LAST_PLANNING_FILL): units are turning to fight. In place.
    """
    by_stretch: dict[int, list[int]] = {}
    for i, stretch in enumerate(stretches):
        if stretch in whole:
            by_stretch.setdefault(stretch, []).append(i)
    for idx in by_stretch.values():
        before = [i for i in idx if not fights[i]]
        if len(before) == len(idx):
            continue                                       # no refill seen
        running = [i for i in before if (rows[i].get("timer_fill") or 0) > max(empty, LAST_PLANNING_FILL)]
        for i in before:
            if running and i <= running[-1] and vetoes[i]:
                out[i] = True


def _timer_noise(rows: list[dict], refill: float, empty: float) -> list[bool]:
    """
    True on a timer reading that dips by a refill below the readings either side of it (same
    round), so that the next one would look like a refill. Seen while an augment choice covers
    the HUD: eUOJYk4MKaY/game_01 2-1 1.0, 0.48, 0.846, planning throughout (counter 3/3). The
    reading after must still be below the one before (the timer kept draining across the dip);
    at a fight start it is above (last planning 0.5, 0.1, then the fight's 0.52). And the dip must
    be more than the clock running since the reading before, when what follows drains as fast as
    only the fight's countdown does (kept frames can be 5 s apart: y9MEXIgsZhw/game_00 4-7 0.36,
    0.11, then 0.34, 0.21; but 0.61, 0.07, 0.38, 0.40 in 3-2 is the augment cards going away).
    Also True on one reading above both its neighbours while the timer runs on below it at the
    planning timer's speed (y9MEXIgsZhw/game_06 4-1: 0.11, 0.17, 0.09, 0.087; the fight's
    countdown runs out and refills instead: LTMieHzCBSw/game_03 3-2 0.08, 0.91, 0.03, 0.89). On the
    11 full-frame VODs (2026-12-05) ~950 planning frames freed, most checked by eye planning
    (counter shown, units dragged). Not in stage 1, where kept frames are 5 s apart and planning
    is short: a real last reading (ev6dfSvJuJ8/game_00 1-2: 0.699, 0.09, 0.699 = the fight)
    looks the same. Not on a frame showing the counter (drawn in planning only). A jump up
    followed by a low reading is not noise either: the fight's first countdown drains in a few
    seconds (ev6dfSvJuJ8/game_00 3-5: "Combat" at 0.846, 0.053 four seconds later).
    """
    read = [i for i, r in enumerate(rows) if r.get("timer_fill") is not None and r["timer_fill"] > empty]
    key = lambda i: (rows[i].get("stage"), rows[i].get("round_num"))
    out = [False] * len(rows)
    for a, i, b, c in zip(read, read[1:], read[2:], read[3:] + [None]):
        if key(a) == key(i) == key(b) and (rows[i].get("stage") or 0) >= 2 and not _sure_planning(rows[i], True):
            before, fill, after = (rows[k]["timer_fill"] for k in (a, i, b))
            ta, ti, tb = (_row_sec(rows[k]) for k in (a, i, b))
            speed = None                                 # how fast the timer drains right after (per s)
            if c is not None and key(c) == key(b) and tb is not None and _row_sec(rows[c]) > tb:
                speed = (after - rows[c]["timer_fill"]) / (_row_sec(rows[c]) - tb)
            countdown = speed is not None and (speed >= FAST_DRAIN_PER_S or rows[c]["timer_fill"] - after >= FULL_REFILL)
            explained = countdown and before - fill < refill + _clock(ta, ti)
            dip = before - fill >= refill and after - fill >= refill and after < before and not explained
            spike = (fill > before and 0 <= before - after <= _clock(ta, tb) + 0.05
                     and speed is not None and 0 <= speed <= DRAIN_PER_S)
            out[i] = dip or spike
    return out


def _lift_bracketed(rows: list[dict], stretches: list[int], out: list[bool], vetoes: list[bool]) -> None:
    """
    A frame that failed only on the picture (the far-half bar rule, the "Combat" banner, the
    frame model's veto) or on a timer read at zero, not on a timer refill, between two planning
    frames of one stretch of the same round (stage read throughout, `stretches`) is planning: a
    round is planning, then the fight, never planning again, and a later planning frame of the
    round means the timer did not refill in between. (Across an unread stage the timer is
    followed afresh, so a fight's frames after it could pass as planning: Lg5Nucgkfqo/game_04
    4-1, frames 20190-20214. Across one, only a later planning frame showing the counter (drawn
    in planning only) lifts: augment choices hide the stage at 2-1, 3-2 and 4-2.)
    Hamza's round review (2026-12-05, Cu-Mg0jpCSs/game_01 2-3, frames 6243-6259: his Little
    Legend's nameplate over the counter, the frame model saying combat; a buy's sparkle on the
    far bench pads). On the 11 full-frame VODs (2026-12-05) 273 such runs were one or two frames
    inside planning, every one of 16 looked at planning by eye: units dragged (hex grid shown),
    the sell panel, augment cards (the timer hidden: read 0), emotes and spell effects. Until
    then the later frame also had to show the counter, which it did for 38 of 298 runs.
    In place.
    """
    key = lambda i: (rows[i].get("stage"), rows[i].get("round_num"))
    planned, planned_rounds = set(), set()           # stretches / rounds with a planning frame so far
    pending = []
    for i, stretch in enumerate(stretches):
        if out[i]:
            sure = _sure_planning(rows[i], True)
            for j, after_planning in pending:
                if (after_planning and stretches[j] == stretch) or (sure and key(j) == key(i)):
                    out[j] = True
            pending = []
            planned.add(stretch)
            planned_rounds.add(key(i))
        elif vetoes[i] and (stretch in planned or key(i) in planned_rounds):
            pending.append((i, stretch in planned))


def _sure_planning(row: dict, planning: bool) -> bool:
    """A planning frame showing the "units / team size" counter, drawn only in planning."""
    counter = row.get("board_counter")
    return planning and isinstance(counter, (list, tuple)) and len(counter) > 1 and counter[1] is not None


def landing_rows(rows: list[dict], planning: list[bool], cfg: dict | None = None) -> list[bool]:
    """
    True on planning frames within arena.landing_s seconds of their round's first planning
    frame: the units are still flying back from the fight (first the board is empty, then
    their bars float over empty hexes and read as `_unknown`). Hamza's checker, 2026-11-25.
    """
    cfg = cfg or vision_cfg["arena"]
    landing = float(cfg.get("landing_s", 0.0))
    out, current, start = [], None, None
    for row, plan in zip(rows, planning):
        key = (row.get("stage"), row.get("round_num"))
        t = row.get("time_sec", row["frame"] / 2 if "frame" in row else None)
        if t is None:                                  # no time on the row: nothing to measure
            out.append(False)
            continue
        if plan and key != current:
            current, start = key, t
        out.append(bool(plan and landing > 0 and t - start < landing))
    return out


def veto_at(cfg: dict | None = None) -> float:
    """The set's fight-model threshold (arena.combat_veto: one number, or one per set); above 1, no veto, when it has none."""
    at = (cfg or vision_cfg["arena"]).get("combat_veto", 1.1)
    return float(at.get(vision_cfg["game_data"]["set"], 1.1) if isinstance(at, dict) else at)


def combat_vetoed(combat_p: float | None, counter: list | None, cfg: dict | None = None) -> bool:
    """
    A frame that passed the planning rules is a fight after all: the frame classifier
    says combat (>= arena.combat_veto) and the game's "units / team size" counter, drawn
    only in planning, was not read. On Hamza's labels (2026-11-23, model trained on the
    timer): his 28 wrong frames, 22 vetoed at 0.3 (the counter was read on 2 of them,
    both units flying back at the first instant of planning); his 2,355 unit-labelled
    frames, 108 vetoed (4.6%; the model alone at 0.3 would veto more, the counter is read
    on 65% of them). Without the counter rule the same catch rate cost 6-15%.
    """
    cfg = cfg or vision_cfg["arena"]
    team_size = counter[1] if isinstance(counter, (list, tuple)) and len(counter) > 1 else None
    return (combat_p or 0.0) >= veto_at(cfg) and not team_size


_COMBAT_WORD: np.ndarray | None = None


def combat_banner(frame: np.ndarray, cfg: dict | None = None) -> bool:
    """
    True while the "Combat" banner (crossed swords over the word "Combat") is
    shown under the stage bar: the first second or two of a fight, when the
    units have turned to face the enemy but no enemy bars are up yet.

    Matched on the word only (greyscale, median of 117 banners): the swords
    animate in, and a "Planning" banner with a different icon appears at the
    same spot when planning starts. Measured on 1,638 frames with a banner or
    bright text there: "Combat" banners score 0.6-1.0 (0.8+ unless fading),
    "Planning" banners 0.5-0.6, everything else lower.
    """
    global _COMBAT_WORD
    cfg = cfg or vision_cfg["arena"]
    if _COMBAT_WORD is None:
        _COMBAT_WORD = cv2.imread(str(_ROOT / cfg["combat_word"]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    x, y, w, h = cfg["combat_banner_zone"]
    zone = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY).astype(np.float32)
    score = float(cv2.matchTemplate(zone, _COMBAT_WORD, cv2.TM_CCOEFF_NORMED).max())
    return score >= float(cfg["combat_banner_score"])


_PLANNING_WORD: np.ndarray | None = None


def planning_banner_score(frame: np.ndarray, cfg: dict | None = None) -> float:
    """
    How well the "Planning" banner's word matches at the Combat banner's spot (the
    first ~2 s of planning). Greyscale median of 629 banners (2026-11-23): banners
    score ~0.99; everything else, "Combat" banners included, below 0.55.
    Units can still be flying back to their hexes at the banner's first instant
    (3 of Hamza's 28 wrong frames), but most banner frames are fine (123 of his
    2,355 unit-labelled frames show it), so it is no rule on its own.
    """
    global _PLANNING_WORD
    cfg = cfg or vision_cfg["arena"]
    if _PLANNING_WORD is None:
        _PLANNING_WORD = cv2.imread(str(_ROOT / cfg["planning_word"]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    x, y, w, h = cfg["combat_banner_zone"]
    zone = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(cv2.matchTemplate(zone, _PLANNING_WORD, cv2.TM_CCOEFF_NORMED).max())


PURE_GREEN = 90      # blue and red of a health bar's green stay below this (94% of 961 bars' pixels; a lily pad's 0.5%)
ENEMY_RED = 20       # red pixels of the far half from which an enemy's bar is there (planning frames: 0-19)


def far_half_bar_pixels(crop: np.ndarray, cfg: dict | None = None) -> tuple[int, int]:
    """
    (green, red) health-bar pixels in the far half, grass-proof: when the green count reaches
    arena.grass_green_pixels (a grass arena: TRYn_hEfx7Y had planning on 24% of frames and units
    read on 4.4%, other VODs 28-46%), only green in bar-shaped blobs counts. On 150 frames each
    of 5 normal games 0-4 changed; on TRYn's 41-53% changed, all checked by eye planning.
    The Little Legend's nameplate bar is never counted (Hamza's round review, 2026-12-05:
    Cu-Mg0jpCSs/game_01 2-3, frames 6243-6255 lost as planning while his Little Legend stood
    high on the board, its nameplate's 98x13 solid green block in the far half): a green blob of
    its shape (arena.nameplate_w / nameplate_h, >= nameplate_fill solid). Unit bars are 3-6 px
    tall and at most ~68 wide, each with its star badge (not green) on the left.
    """
    cfg = cfg or vision_cfg["arena"]
    green, red = health_bar_pixels(crop)
    if not green:
        return green, red
    mask = green_mask(crop)
    _, labels, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    # with no enemy bar in sight only a bar's own green counts: a lily pad's leaf is nearly it (~1,700 px, 25 of them
    # pure). With one it is a fight, whose bars, dimmed by effects, all count (59 kept frames looked at, 2026-12-31).
    pure = np.bincount(labels[(mask > 0) & (crop[..., 0] < PURE_GREEN) & (crop[..., 2] < PURE_GREEN)],
                       minlength=len(st))[1:]
    st = st[1:]
    w, h, area = st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT], st[:, cv2.CC_STAT_AREA]
    count = area if red >= ENEMY_RED else pure
    (wlo, whi), (hlo, hhi) = cfg.get("nameplate_w", (85, 115)), cfg.get("nameplate_h", (9, 15))
    plate = ((w >= wlo) & (w <= whi) & (h >= hlo) & (h <= hhi)
             & (area >= float(cfg.get("nameplate_fill", 0.8)) * w * h))
    if green >= int(cfg.get("grass_green_pixels", 10 ** 9)):
        keep = (h <= 8) & (w >= 15)
        return int(count[keep & ~plate].sum()), red
    return int(count[~plate].sum()), red


def is_planning(frame: np.ndarray, cfg: dict | None = None, pve: bool = False) -> bool:
    """
    True if no health bars are drawn on the far (enemy) half of the board and
    the "Combat" banner is not up. pve: a round against monsters (pve_round),
    whose bars stand on the far half during planning: only the banner counts.
    """
    cfg = cfg or vision_cfg["arena"]
    if pve:
        return not combat_banner(frame, cfg)
    x, y, w, h = cfg["enemy_half"]
    green, red = far_half_bar_pixels(frame[y:y + h, x:x + w], cfg)
    return green + red < int(cfg["max_bar_pixels"]) and not combat_banner(frame, cfg)
