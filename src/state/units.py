"""
Turn single-frame unit readings (units_raw, from scripts/read_units.py) into
a cleaned board and bench for every frame of a game.

Single frames are noisy: a unit's health bar flickers behind an effect, the
classifier swaps two look-alikes for one frame, the star badge is hidden by
a tooltip. The sequence fixes most of it:

1. Frame weight. Dedup deleted every frame that looked the same as the one
   before it (gold, shop, bench, item column and stage text), so a kept frame
   stands for all the seconds until the next kept one. A frame that stood for
   10 s was on screen, unchanged, for 20 captured frames: nothing was moving,
   so it is the most trustworthy kind of reading. Each frame's weight is that
   time, capped at MAX_STABLE_SECONDS. (The board itself is not one of the
   watched regions: moving a unit between hexes alone does not keep a frame.)

2. Per position (each hex and bench slot), the readings over the planning
   frames form a sequence: "Ashe, Ashe, (empty), Ashe" or "Ashe, Jinx, Ashe".
   A short run that interrupts two longer runs agreeing with each other is
   noise and takes their value: the unit never left, or was never something
   else. "Longer" is by weight (time x classifier confidence), and only runs
   of up to MAX_BLIP_FRAMES frames are overwritten, so a real swap that
   lasted a while stays. A unit read with confidence >= P_SURE is never
   overwritten by "empty": a sure reading is strong evidence the unit was
   there, a missing bar is weak (2026-11-24: on 1,596 held-out labelled
   crops, emptying such readings removed 34 correctly read units; many sat
   between frames where the same unit's bar was hidden, and the empty
   frames outweighed it).

3. Star level and items are smoothed the same way within each stretch of the
   same unit standing on the same spot, and missing readings (badge hidden)
   are filled from the rest of that stretch.

4. Team size check. The game's own counter ("units / team size" in the
   arena, src/vision/board_counter.py) is used first: the team size per
   round (two agreeing readings, between level and level + 3), and the unit
   count per frame (agreeing with nearby frames). Where it can't be read,
   the board can hold at most level + bonus team slots from the set's own
   data (GameData):
     - trait and augment units (Stonebark Tree, Training Dummy, ...) take no
       slot (on knB6dE8Rbgg, counting them put the board over the level on
       68 frames, leaving them out on 2); Elder Dragon takes 2;
     - the bonus comes from active traits (Riftbeast 10: +2) and team-size
       items held by units (Tactician's Crown/Cape/Shield: +1).
   Augments that add team size (New Recruit, Cursed Crown, ...) are not
   known (augment icons only have IDs), so their extra unit gets dropped:
   ev6dfSvJuJ8 game_03 shows "10/10" at level 9 from stage 5 on. When more
   is read than fits, the least supported units are dropped; the count of
   such frames goes into the quality report.

5. Carry forward. When the counter (agreeing over nearby frames) shows more
   units than were read, units seen on the board in the last CARRY_LOOKBACK
   read frames that have since vanished are put back, most recently seen
   first, until the count matches. Not a unit that just moved (its champion
   is already counted on its new hex), and never more than the counter says.
   Carried units have "carried": true.

6. Stretches where the board can't change (Hamza, 2026-11-24). Between two
   read frames of one round with the same gold and the same bench (by name),
   no unit can have joined or left the board: a unit goes on or off the
   board through the bench, and a sale or a purchase changes gold. (Units
   can still swap hexes and take items.) Such frames form a stretch, and
   after step 2 each stretch gets one set of board units: every copy of a
   champion is voted over the stretch's frames (weight x confidence for,
   EMPTY_WEIGHT x weight against), and where the counter was read in the
   stretch (two agreeing readings) the best supported copies are taken up
   to its count. Each frame then drops the copies it has too many of (least
   supported first) and gets the missing ones at the hex they stood on in
   the nearest frame of the stretch ("filled"). A champion with one copy
   gets one star level over the stretch (stars only change by buying the
   third copy, which costs gold). Gold unread (shop bar hidden) counts as
   unchanged only when the readings around agree. On 7 re-read games: the
   board changed between such frames in 14.9% of pairs before, 2.3% after;
   with the counter hidden on a quarter of frames, the board count matched
   it on 60.2% -> 68.8% there; held-out labelled crops 89.6% -> 89.8%.

   Stacks (Hamza): when a frame of a stretch lacks a unit whose hex holds
   another unit read there, and that other unit's own hex is empty, one was
   dragged over the other: both go back to their own hexes ("filled").

7. Doubted champions (Hamza, 2026-11-24). A champion gets onto the board or
   bench by being bought, so in a round where it was neither in the shop
   (this round or the last) nor read surely (p >= SKEPTIC_SURE, this round
   or the last), a reading of it is probably a misread: its confidence is
   multiplied by SKEPTIC, so steps 2-6 trust it less ("doubted"). When the
   reading carries the model's next guesses (`alt`, read_units.py since
   2026-11-24), it takes the first one that could be there instead. Not in
   rounds that hand out units (free_unit_round: stage 1, carousels, PvE
   orb rounds, augment rounds), and never for trait/augment units or
   `_unknown`.

8. One spot over time (2026-12-29). Before smoothing, a reading unsure
   throughout beside a sure one of the same star on the same spot takes its
   name (settle_unsure). On the finished rows, a champion read between two
   looks at another one there is that one (drop_flips), and a unit that
   can't be told gets the name of the champion missing for just as long
   (name_hidden). Copies are counted over board and bench each time, so a
   unit that really came or went keeps its own name.

Frames that were not read (combat, away fights, scouting) carry the last
planning board forward: the units only move during combat and come back.
"""

from bisect import bisect_left
from collections import Counter, defaultdict

from src.state.never_bought import name_never_bought
from src.state.game_data import split_form
from src.state.items import bring_back, drop_flashes, track_items
from src.state.required_level import too_early, without_too_early
from src.state.trait_fit import fitter
from src.vision.bench import BENCH_OBJECTS

MAX_STABLE_SECONDS = 10.0
MAX_BLIP_FRAMES = 2
FPS = 2.0                      # frame numbers are at 2 fps (frame / 2 = seconds)
EMPTY = None
DUMMY = "Training Dummy"
# "Nothing here" is weaker evidence than a unit seen: spell effects and
# overlapping units hide health bars for a frame far more often than a
# unit appears from nowhere. An empty reading counts this much of a sure one.
EMPTY_WEIGHT = 0.5
# A unit reading at least this sure is not erased as a flicker of "empty"
# (it can still be renamed by agreeing neighbours). 0.5-0.8 scored the same.
P_SURE = 0.8


def frame_weights(frames: list[int], max_seconds: float = MAX_STABLE_SECONDS) -> list[float]:
    """Seconds each kept frame stood for (until the next kept frame), capped."""
    out = []
    for i, f in enumerate(frames):
        gap = (frames[i + 1] - f) / FPS if i + 1 < len(frames) else 1 / FPS
        out.append(min(max(gap, 1 / FPS), max_seconds))
    return out


def smooth(labels: list, weights: list[float], max_blip: int = MAX_BLIP_FRAMES,
           sure: list[bool] | None = None) -> list:
    """
    Overwrite short runs that interrupt two longer runs of the same label.

    labels: one label per reading (any hashable; None is a label too, e.g. "empty").
    weights: how much each reading counts. A run is overwritten when it has at
    most `max_blip` readings and no more total weight than each neighbour run.
    sure: per reading, True where it may not be overwritten by EMPTY (a sure unit reading).
    """
    runs: list[list] = []          # [label, [indices], weight]
    for i, (lab, w) in enumerate(zip(labels, weights)):
        if runs and runs[-1][0] == lab:
            runs[-1][1].append(i)
            runs[-1][2] += w
        else:
            runs.append([lab, [i], w])

    out = list(labels)
    changed = True
    while changed:
        changed = False
        # Weakest blip first, so one flicker doesn't decide its neighbour's fate.
        candidates = sorted(range(1, len(runs) - 1), key=lambda j: runs[j][2])
        for j in candidates:
            before, blip, after = runs[j - 1], runs[j], runs[j + 1]
            if (before[0] == after[0] and len(blip[1]) <= max_blip
                    and blip[2] <= min(before[2], after[2])
                    and not (before[0] is EMPTY and sure is not None and any(sure[i] for i in blip[1]))):
                for i in blip[1]:
                    out[i] = before[0]
                before[1].extend(blip[1] + after[1])
                before[2] += blip[2] + after[2]
                del runs[j:j + 2]
                changed = True
                break
    return out


def _fill_within(values: list, groups: list) -> list:
    """Fill None from the nearest earlier (else later) value in the same group."""
    out = list(values)
    by_group = defaultdict(list)
    for i, g in enumerate(groups):
        by_group[g].append(i)
    for idx in by_group.values():
        last = None
        for i in idx:
            last = out[i] if out[i] is not None else last
            out[i] = last
        last = None
        for i in reversed(idx):
            last = out[i] if out[i] is not None else last
            out[i] = last
    return out


def _stretches(names: list) -> list:
    """An id per stretch of the same name (consecutive readings), so stars/items are smoothed within it."""
    ids, k = [], 0
    for i, n in enumerate(names):
        if i and n != names[i - 1]:
            k += 1
        ids.append(k)
    return ids


def _smooth_within(values: list, weights: list[float], groups: list) -> list:
    """smooth() inside each stretch of one unit (_stretches) only. Smoothed over the whole
    position, a star read on a unit's only frame (between empty frames, whose star is None)
    was a blip between two None runs and erased (Hamza's checker, 2026-11-25: a bench Akali
    read 1-star on its one frame there, cleaned to no star)."""
    out = list(values)
    by_group = defaultdict(list)
    for i, g in enumerate(groups):
        by_group[g].append(i)
    for idx in by_group.values():
        for i, v in zip(idx, smooth([values[i] for i in idx], [weights[i] for i in idx])):
            out[i] = v
    return out


SKEPTIC = 0.5             # confidence factor of a champion that had no way onto the board (step 7)
SKEPTIC_SURE = 0.9        # a reading this sure shows the champion is there (board 541/543 right at 0.9)
ALT_MIN = 0.1             # a next guess this likely may replace a doubted reading
STACKS = True             # step 6: put a unit dragged over another back on its hex
ACROSS_COMBAT = False     # step 6: carry a stretch into the next round when the bench is unchanged (worse: crops broken 28 -> 35 with it)
STANDING_LOOSE = True     # keep a loose unit standing still (no sell panel) without the counter
TRAIT_FIT = True          # board readings checked against the trait panel first (trait_fit.py)
ITEM_TRACKS = True        # follow units' items: keep a dropped item unless the column got items back (items.py)


def free_unit_round(key) -> bool:
    """Rounds that can hand out units without a purchase: all of stage 1 (carousel,
    PvE drops), carousels (x-4), PvE orb rounds (x-7) and augment rounds (2-1, 3-2, 4-2).
    An unknown round counts as one (nothing is doubted then)."""
    if key is None or key[0] is None or key[1] is None:
        return True
    s, r = int(key[0]), int(key[1])
    return s == 1 or r in (4, 7) or (s, r) in ((2, 1), (3, 2), (4, 2))


def accounted(rows: list[dict], rounds: list, always: set) -> list[set | None]:
    """
    Per row (step 7): the champions that had a way onto the board or bench:
    in the shop this round or the last, read with p >= SKEPTIC_SURE this
    round or the last (from a round handing out units: read with p >= 0.5 on
    2+ frames there), or in `always`. None in a round handing out units
    (anything could be there). On 1,596 held-out labelled crops (2026-11-24):
    outside those rounds 26 readings doubted, 22 of them misreads (of 100
    misreads there); exempting the round after each such round as well left
    two thirds of all readings undoubted.
    """
    order, shop, sure, seen = [], defaultdict(set), defaultdict(set), defaultdict(Counter)
    for r, key in zip(rows, rounds):
        if not order or order[-1] != key:
            order.append(key)
        shop[key] |= {n for n in (r.get("shop_slots") or []) if n}
        for u in (r.get("units_raw") or []) + (r.get("bench_raw") or []):
            if u.get("name"):
                if u.get("p", 0) >= SKEPTIC_SURE:
                    sure[key].add(u["name"])
                if u.get("p", 0) >= 0.5:
                    seen[key][u["name"]] += 1
    ok, prev = {}, None
    for key in order:
        if key in ok:
            continue
        if free_unit_round(key):
            ok[key] = None
        else:
            ok[key] = shop[key] | sure[key] | always
            if prev is not None:
                ok[key] |= shop[prev] | sure[prev]
                if free_unit_round(prev):
                    ok[key] |= {n for n, c in seen[prev].items() if c >= 2}
        prev = key
    return [ok[key] for key in rounds]


BUY_FRAMES = 3            # read frames after a purchase where the bought unit is looked for on the bench


def _on_bench(rows: list[dict], raws: list[list[dict]]) -> list[dict[int, tuple]]:
    """Per read frame what is on each bench slot, as (name, star): a unit, an anvil, or what stood there before a
    tooltip covered it."""
    out, last = [], {}
    for row, units in zip(rows, raws):
        got = row.get("bench_slots") or []
        now = {j: last.get(j) if (last.get(j) or [None])[0] == g[0] else (g[0], None)
               for j, g in enumerate(got) if g and g[0] != "_none" and g[1] >= 0.5}
        for u in units:
            if u["at"][0] == "s":                    # a covered one has no name: who it was before
                j = int(u["at"][1:])
                now[j] = (u["name"], u.get("star")) if u.get("name") else last.get(j) or (None, None)
        unseen = {int(at[1:]) for at in slots_hidden(row)} if row.get("units_raw") is not None else {
            j for j in range(9) if j >= len(got) or got[j] is None}
        last = {**{j: v for j, v in last.items() if j in unseen}, **now}
        out.append(last)
    return out


def _apply_purchases(raws: list[list[dict]], read: list[int], bought: list, stats: dict, rows: list[dict]) -> list[list[dict]]:
    """
    Readings per read frame with purchases (events.purchases) applied: in the BUY_FRAMES read
    frames from a purchase of C, a bench slot that was empty on the read frame before and now
    holds something read as another champion becomes C when the model's next guesses include
    C or the reading is unsure (p < P_SURE). With no new bench reading at all, and no copies
    of C it could combine with (2 one-stars), C is put in the leftmost empty bench slot, where
    the game puts a bought unit ("bought": True on such units).
    """
    raws = [list(r) for r in raws]
    on = _on_bench([rows[i] for i in read], raws)
    for k, i in enumerate(read):
        names = bought[i] if bought else []
        for c in names:
            before = raws[k - 1] if k else []
            empty_before = set(range(9)) - {int(u["at"][1:]) for u in before if u["at"][0] == "s" and u.get("name")} - set(
                on[k - 1] if k else ())
            for k2 in range(k, min(len(read), k + BUY_FRAMES)):
                units = raws[k2]
                if any(u.get("name") == c for u in units):
                    break
                new = [u for u in units if u["at"][0] == "s" and u.get("name")
                       and int(u["at"][1:]) in empty_before]
                swap = next((u for u in new if any(n == c for n, q in u.get("alt") or [])
                             or u.get("p", 0) < P_SURE), None)
                if swap is not None:
                    q = next((q for n, q in swap.get("alt") or [] if n == c), 0.5)
                    raws[k2] = [dict(u, name=c, p=round(max(q, 0.5), 3), bought=True, renamed=u["name"])
                                if u is swap else u for u in units]
                    stats["bought_renamed"] += 1
                    continue
                if new:
                    continue
                ones = sum(1 for u in before if u["at"][0] != "s" and u.get("name") == c and (u.get("star") or 1) == 1) + sum(
                    name == c and (star or 1) == 1 for name, star in (on[k - 1].values() if k else ()))
                taken = {int(u["at"][1:]) for u in units if u["at"][0] == "s"} | set(on[k2])
                free = [j for j in range(9) if j not in taken]
                if ones < 2 and free:
                    raws[k2] = units + [{"at": f"s{free[0]}", "name": c, "p": 0.5, "star": 1, "items": [],
                                         "bought": True}]
                    stats["bought_filled"] += 1
    return raws


def _doubt(units: list[dict], ok: set | None, stats: dict) -> list[dict]:
    """A frame's readings with champions that had no way there renamed to a next guess that
    had one (if the reading carries `alt`), else trusted SKEPTIC times less."""
    if ok is None:
        return units
    out = []
    for u in units:
        if u.get("name") is None or u["name"] in ok:
            out.append(u)
            continue
        alt = next(((n, q) for n, q in u.get("alt") or [] if n in ok and q >= ALT_MIN), None)
        if alt:
            out.append(dict(u, name=alt[0], p=round(alt[1], 3), renamed=u["name"]))
            stats["doubted_renamed"] += 1
        else:
            out.append(dict(u, p=round(u["p"] * SKEPTIC, 3), doubted=True))
            stats["doubted"] += 1
    return out


# Team size for the cap (step 4): "computed" from the state (GameData.team_size: level, traits,
# augments, team-size items; Hamza, 2026-11-24), "counter" (the arena's number per round, else
# level + traits + board-held items: before 2026-11-24), "counter_first" (counter where read).
TEAM_SIZE_FROM = "computed"
KEEP_ITEM_FRAMES = 3      # a team-size item seen on this many frames of a round is owned from then on
# Where the counter's unit count isn't read, carry vanished units back up to the computed team size
# (the board is full on 84% of frames with a trusted counter, one short on 15%). On 7 re-read games
# with the counter hidden on a quarter of frames, the board count matched it there 71.2% -> 95.3%
# (4.5% one too many); held-out crops 90.0% -> 90.3%.
FILL_TO_TEAM_SIZE = True
COUNTER_MAX_BONUS = 3     # team size read above level + this is a misread
CARRY_LOOKBACK = 6        # read frames back a vanished unit may be carried from (counter permitting)
COUNTER_WINDOW = 2        # unit count: read frames either side that are compared
COUNTER_AGREE = 2         # ...and how many readings (incl. the frame's own) must agree
COUNTER_SHORT = 2         # a count this far under the units clearly read (p >= P_SURE, on their hex) is a misread


def _counter_team_sizes(rows, read, levels, rounds) -> dict[int, int]:
    """
    Team size per read frame from the board counter: per round, the most
    common reading, if at least two readings agree and it is between the
    level and level + COUNTER_MAX_BONUS (a reading below the level is
    impossible). The team size only changes between rounds.
    """
    votes: dict = defaultdict(list)
    for k, i in enumerate(read):
        c, level = rows[i].get("board_counter"), levels[i]
        if c and c[1] is not None and level and level <= c[1] <= level + COUNTER_MAX_BONUS:
            votes[rounds[i]].append(c[1])
    best = {}
    for key, vs in votes.items():
        value = max(set(vs), key=vs.count)
        if key is not None and vs.count(value) >= 2:
            best[key] = value
    return {k: best[rounds[i]] for k, i in enumerate(read) if rounds[i] in best}


def _clear_units(row: dict, game=None) -> int:
    """Team slots of the board units surely read on their own hex (no loose bar) on this frame."""
    names, used = Counter(), 0
    for u in row.get("units_raw") or ():
        if u["at"][0] == "h" and u.get("name") and not u.get("loose") and (u.get("p") or 0) >= P_SURE:
            used += game.slots(u["name"], names[u["name"]]) if game is not None else 1
            names[u["name"]] += 1
    return used


def _counter_units(rows, read, rounds, game=None) -> dict[int, int]:
    """
    Units on the board from the counter, per read frame: only when the
    reading agrees with at least COUNTER_AGREE readings (its own included)
    among the nearby read frames of the same round. One frame alone is not
    trusted: monsters' health bars and effects can cover a digit. A reading COUNTER_SHORT or
    more under the units clearly read on the frame is none: a grown Dr. Mundo standing before
    the "9/9" reads as "2" for as long as he stands there (2026-12-24: 89 frames of 32 games,
    258 clearly read units cut from the board).
    """
    full = [k for k, i in enumerate(read) if rows[i].get("units_raw") is not None]   # not bench-only frames
    if len(full) < len(read):
        sub = _counter_units(rows, [read[k] for k in full], rounds, game)
        return {full[j]: v for j, v in sub.items()}
    vals = [(rows[i].get("board_counter") or [None])[0] for i in read]
    vals = [v if v is None or _clear_units(rows[i], game) - v < COUNTER_SHORT else None for v, i in zip(vals, read)]
    out = {}
    for k, i in enumerate(read):
        v = vals[k]
        if v is None:
            continue
        near = [vals[j] for j in range(max(0, k - COUNTER_WINDOW), min(len(read), k + COUNTER_WINDOW + 1))
                if rounds[read[j]] == rounds[i]]
        if near.count(v) >= COUNTER_AGREE:
            out[k] = v
    return out


def _units_of(row: dict) -> list[dict]:
    """A read frame's readings: units_raw (board and bench, planning), else bench_raw (bench only, combat)."""
    return row["units_raw"] if row.get("units_raw") is not None else row["bench_raw"]


SLOT_SURE = 0.8           # a champion or anvil read by its bench slot alone counts from this confidence on
SLOT_SEEN = 0.9           # in planning: the champion last seen there by its bar still stands in its slot, bar or not
SLOT_EMPTY = 0.4          # ...and an empty slot from this one (the model says "empty" with ~0.8 at most, a just
SLOT_EMPTY_AWAY = 0.7     # emptied slot often ~0.45); higher on away boards, where the slots sit slightly off.
                          # 6 unseen games' fights, "empty" at 0.4-0.7: at home said on 6 of 3,651 readings of
                          # slots with a unit and 441 of 9,129 empty ones; away 21 of 1,836 and 186 of 4,233


STANDING_MISS = 0.2        # ... unless at most this share of his last known bench (or one unit) is missing on it
TRAVEL_S = 6              # own-board fight frames this close to an away-fight frame: the bench is on its way


def drop_travelling(rows: list[dict]) -> list[dict]:
    """
    Rows without the slot readings (bench_slots) that show an empty place, not an empty bench: when he
    is the visitor his army and bench teleport to the other arena, so his own board stands empty for
    2-3 s before the camera follows, and the bench there until they land (4U1ElMhf6m8/game_04 18563: six
    units "sold" and back 2 s later). Left out: own-board fight frames within TRAVEL_S of an away-fight
    frame that don't show his last known bench standing (one unit may be missing, or a fifth), and away frames on which no slot shows a unit.
    Back home after the fight the bench lands as one: as soon as a unit stands there, what is empty is empty (units sold
    in the fight used to stay on the bench until his first planning seconds were over).
    """
    away = [r["frame"] for r in rows if r.get("bench_away")]
    out, known = [], {}

    def standing(slots: list) -> dict[int, str]:
        return {k: s[0] for k, s in enumerate(slots) if s and s[0] != "_none" and s[0] not in BENCH_OBJECTS}
    for r in rows:
        if r.get("units_raw") is not None:                     # planning: his bench by its bars
            known = {int(u["at"][1:]): u["name"] for u in r["units_raw"] if u["at"][0] == "s" and u.get("name")}
        slots = r.get("bench_slots")
        if slots is not None and r.get("units_raw") is None:
            if r.get("bench_away"):
                gone = not any(s and s[0] != "_none" and s[0] not in BENCH_OBJECTS for s in slots)
            else:
                k = bisect_left(away, r["frame"])
                here = standing(slots)
                there = sum(here.get(k) == nm for k, nm in known.items())
                back = bool(here) and not any(f - r["frame"] <= TRAVEL_S * FPS for f in away[k:k + 1])
                gone = (any(abs(f - r["frame"]) <= TRAVEL_S * FPS for f in away[max(0, k - 1):k + 1]) and not back
                        and not (there >= 2 and there >= len(known) - max(1, STANDING_MISS * len(known))))
            if gone:
                r = {k: v for k, v in r.items() if k != "bench_slots"}
            else:
                known = standing(slots)
        out.append(r)
    return out


def slot_evidence(row: dict) -> tuple[list[dict], set[str], dict[int, str]]:
    """
    What a frame's bar-less bench reading (bench_slots, UnitReader.read_slots) says for sure:
    (units standing there, on fight frames only; positions empty for sure; slot -> anvil or other
    bench object). In planning the health bars decide about units, as before.
    """
    units, empty, objects = [], set(), {}
    empty_from = SLOT_EMPTY_AWAY if row.get("bench_away") else SLOT_EMPTY
    for s, got in enumerate(row.get("bench_slots") or []):
        if got is None or got[1] < (empty_from if got[0] == "_none" else SLOT_SURE):
            continue
        if got[0] in BENCH_OBJECTS:
            objects[s] = got[0]
        if got[0] in BENCH_OBJECTS or got[0] == "_none":
            empty.add(f"s{s}")
        elif got[0] != "_unknown" and row.get("units_raw") is None:
            units.append({"at": f"s{s}", "name": got[0], "p": got[1], "star": None, "items": None})
    return units, empty, objects


def slots_hidden(row: dict) -> set[str]:
    """
    Bench positions a frame says nothing about: under a tooltip (None in bench_slots), and right beside one, where its
    edge makes a unit read as an empty slot or as one nobody can tell. A tooltip over the bars too left no covered bar
    behind, and the slots counted as empty for as long as it was open (Hamza's checks, 2026-12-25).
    """
    if row.get("units_raw") is None:
        return set()                                 # a fight: no bar is no evidence there anyway
    covered = {s for s, got in enumerate(row.get("bench_slots") or []) if got is None}
    return {f"s{s + d}" for s in covered for d in (-1, 0, 1)}


def emptied_away(rows: list[dict]) -> dict[int, set[str]]:
    """
    Row -> bench positions a unit left during that away fight although no single reading is sure of it: a unit was
    surely read on the slot on that arena, and from then on it reads "_none", only half sure, frame after frame (2+).
    """
    out, stood, half = {}, set(), {}
    for i, r in enumerate(rows):
        slots = r.get("bench_slots")
        if slots is None:
            continue
        if not r.get("bench_away"):
            stood, half = set(), {}
            continue
        for s, got in enumerate(slots):
            if got is None:
                continue
            if got[0] == "_none" and got[1] >= SLOT_EMPTY:
                if s in stood:
                    half.setdefault(s, []).append(i)
                    if len(half[s]) >= 2:
                        for j in half[s]:
                            out.setdefault(j, set()).add(f"s{s}")
            else:
                half.pop(s, None)
                if got[0] != "_none" and got[1] >= SLOT_SURE:
                    stood.add(s)
    return out


def _bench_objects(seen: list[dict[int, str]], weights: list[float]) -> list[dict[int, str]]:
    """Anvils per read frame, flickers smoothed out per slot (smooth)."""
    out = [{} for _ in seen]
    for s in {s for o in seen for s in o}:
        for o, name in zip(out, smooth([x.get(s) for x in seen], weights)):
            if name is not None:
                o[s] = name
    return out


AWAY_AGREE = 0.5          # an away fight's bench: share of its units that must match his own bench


def away_bench_rejected(rows: list[dict]) -> set[int]:
    """
    Rows whose away-fight bench (bench_away) is not the player's: on someone else's board the
    bench at the bottom is his only when he is the visitor; a fight he is only watching shows
    another player's. Kept when at least AWAY_AGREE of its units (and at least one) stand in the
    same slot as the same champion on his last own-board bench reading. Empty readings are kept:
    the bars are often hidden mid-fight, and cleaning takes an empty combat slot as no evidence.
    """
    out, own = set(), {}
    for i, r in enumerate(rows):
        if r.get("bench_away"):
            units = [u for u in r.get("bench_raw") or [] if u.get("name")]
            if units and sum(own.get(u["at"]) == u["name"] for u in units) < max(1, AWAY_AGREE * len(units)):
                out.add(i)
            continue
        units = r.get("units_raw") if r.get("units_raw") is not None else r.get("bench_raw")
        if units is not None:
            seen = {u["at"]: u.get("name") for u in units if u.get("name") and u["at"][0] == "s"}
            if seen or r.get("units_raw") is not None:   # an empty combat reading says nothing
                own = seen
    return out


TEMP_MIN_FRAMES = 3       # temporary_units: frames of evidence needed (over the counter, and the unit seen)


def temporary_units(rows: list[dict], read: list[int], rounds: list, counts: dict,
                    extra=(), cloned=()) -> set[tuple]:
    """
    (round, champion) of temporary units: Set 18's Hireling / Late Bloomer ("a temporary
    3-star 1-cost with recommended items joins your team"), bought for a few gold, on the
    board for one round, outside the team size (the game's counter doesn't count it) and
    adding no traits (QLRxiF-_y_4/game_01 4-5: a 3-star Cinderling with a clock-marked item,
    counter 6/6 with 7 units, no Riftbeast/Hunter in the trait panel; Hamza's checker,
    2026-11-25). The cap took the counter's word and dropped a real unit (a 3-star Yunara).
    A round has one when the sure (p >= SKEPTIC_SURE), not loose board readings outnumber the
    counter (agreeing readings, `counts`) on TEMP_MIN_FRAMES+ frames, and a 2- or 3-star
    board unit read surely on TEMP_MIN_FRAMES+ frames of it was seen (that champion at that
    star, board or bench) in no earlier round and not in the next one. In the 202 stored
    games: 6 such rounds (3-star Camille, Varus, Kobuko, Akali, Cinderling, Veigar, all
    from 4-5 on); the counter is one short on 3+ frames in 102 rounds.
    """
    by_round = defaultdict(list)
    for k, i in enumerate(read):
        if rounds[i] is not None and None not in rounds[i]:
            by_round[rounds[i]].append(k)
    keys = sorted(by_round)
    seen = [set() for _ in keys]
    sure = [Counter() for _ in keys]
    over = [0] * len(keys)
    for j, key in enumerate(keys):
        for k in by_round[key]:
            units = [u for u in _units_of(rows[read[k]]) if u.get("name")]
            seen[j] |= {(u["name"], u.get("star")) for u in units}
            board = [u for u in units if u["at"][0] == "h" and not u.get("loose")
                     and u.get("p", 0) >= SKEPTIC_SURE]
            sure[j].update((u["name"], u.get("star")) for u in board)
            names = [u["name"] for u in board if u["name"] not in extra]
            n = len(names) - sum(max(0, names.count(c) - 1) for c in cloned)
            over[j] += counts.get(k) is not None and n > counts[k]
    out, before = set(), set()
    for j, key in enumerate(keys):
        if over[j] >= TEMP_MIN_FRAMES:
            after = seen[j + 1] if j + 1 < len(keys) else set()
            for (name, star), c in sure[j].items():
                if (c >= TEMP_MIN_FRAMES and (star or 0) >= 2 and name not in extra and name != "_unknown"
                        and (name, star) not in before and (name, star) not in after):
                    out.add((key, name))
        before |= seen[j]
    return out


def _flags(u: dict) -> dict:
    """How sure a cleaned unit is, kept only when set: carried (put back on the
    counter's word), filled (not read as this unit on this frame), loose (its
    bar was not over its hex), doubted (no way there, step 7), temporary (a Hireling /
    Late Bloomer unit: on the board for one round, takes no team slot, adds no traits)."""
    return {k: True for k in ("carried", "filled", "loose", "doubted", "temporary") if u.get(k)}


def sell_panel(row: dict) -> bool:
    """
    The shop bar is up but shows no card: the sell panel, shown while a unit is held. A slot known to be
    empty or to hold a Wisp (shop_kinds) is a shop.
    """
    if any(row.get("shop_kinds") or ()):
        return False
    return bool(row.get("shop_visible")) and len(row.get("shop_slots") or []) == 5 and not any(row["shop_slots"])


def _keep_loose(units: list[dict], counter: int | None, stats: dict, still: set | None = None) -> list[dict]:
    """
    A frame's readings with its loose ones (bars no hex claimed: a unit being
    dragged, or one off its hex) kept only as far as the board counter says
    the board is short: a unit dragged from the bench floats over the board
    but the game doesn't count it until it is dropped. Most confident first.
    Without a trusted count, a loose reading is kept when the unit stands
    still (`still`: (name, position) also loose there on the read frames
    before and after) and no unit is being held (no sell panel; the caller
    passes an empty set then): a dragged unit moves and shows the sell panel,
    a unit standing off its hex (a Big Furry Friend's high bar, ...) doesn't.
    """
    loose = [u for u in units if u.get("loose")]
    if not loose:
        return units
    fixed = [u for u in units if not u.get("loose")]
    short = 0
    if counter is not None:
        on_board = sum(1 for u in fixed if u["at"][0] == "h" and not u.get("covered"))
        short = max(0, counter - on_board)
        keep = sorted(loose, key=lambda u: -u.get("p", 0))[:short]
    else:
        keep = [u for u in loose if STANDING_LOOSE and (u.get("name"), u["at"]) in (still or set())]
        stats["loose_standing"] += len(keep)
    stats["loose_kept"] += len(keep)
    stats["loose_dropped"] += len(loose) - len(keep)
    return fixed + keep


_UNREAD = object()


def _bracket(values: list) -> list:
    """
    An unread value (None) takes the value read around it when the readings
    before and after agree; otherwise a marker equal to nothing, so a change
    somewhere in an unread stretch is not missed (no telling where it was).
    """
    out = list(values)
    for i, v in enumerate(values):
        if v is None:
            a = next((values[j] for j in range(i - 1, -1, -1) if values[j] is not None), _UNREAD)
            b = next((values[j] for j in range(i + 1, len(values)) if values[j] is not None), _UNREAD)
            out[i] = a if (a is not _UNREAD and a == b) else object()
    return out


def board_stretches(cleaned: list[dict], read: list[int], rounds: list, gold: list) -> list[int]:
    """
    A stretch id per read frame (step 6): consecutive read frames of one
    round with the same gold and the same bench (champion names) share one.
    cleaned: per read frame {position: unit}; rounds and gold per row.
    """
    g = _bracket([gold[i] for i in read])
    bench = [tuple(sorted(u["name"] for at, u in c.items() if at[0] == "s")) for c in cleaned]
    out, s = [], 0
    for k in range(len(read)):
        if k:
            a, b = rounds[read[k - 1]], rounds[read[k]]
            same = a == b and g[k] == g[k - 1]
            # Across combat (ACROSS_COMBAT): the board is locked in combat and units come back to
            # their hexes; it changes between rounds only through the bench (the game fills an
            # unfull board from the bench at combat start). Gold changes then (income) anyway.
            nxt = ACROSS_COMBAT and a is not None and b is not None and a != b
            if not ((same or nxt) and bench[k] == bench[k - 1]):
                s += 1
        out.append(s)
    return out


PANEL_AGREE = 2           # a stretch's fuller board counts when it adds up to the trait panel on this many frames


def _slots_used(names: list[str], slots) -> int:
    """Team slots these units take together (a champion's clones none)."""
    have, used = Counter(), 0
    for name in names:
        used += slots(name, have[name])
        have[name] += 1
    return used


def _stretch_board(cleaned: list[dict], ks: list[int], w: list[float], counts: dict, slots, adds_up=None) -> Counter:
    """The champions (with copies) on the board throughout one stretch of read frames ks.
    adds_up(k): does frame k's board give the trait panel's counts there (None: no panel)."""
    per = {k: defaultdict(list) for k in ks}          # frame -> champion -> confidences, best first
    for k in ks:
        for at, u in cleaned[k].items():
            if at[0] == "h":
                per[k][u["name"]].append(u["p"])
        for c in per[k]:
            per[k][c].sort(reverse=True)
    cand = []
    for c in dict.fromkeys(c for k in ks for c in per[k]):        # as read, never a set's order: ties must fall the same way every run
        for n in range(1, 1 + max(len(per[k][c]) for k in ks)):
            yes = sum(w[k] * per[k][c][n - 1] for k in ks if len(per[k][c]) >= n)
            no = sum(w[k] * EMPTY_WEIGHT for k in ks if len(per[k][c]) < n)
            cand.append((yes - no, c))
    cand.sort(key=lambda t: -t[0])
    target = None
    read_counts = [counts[k] for k in ks if counts.get(k) is not None]
    if read_counts:
        value, n = Counter(read_counts).most_common(1)[0]
        target = value if n >= 2 else None
    chosen, used = Counter(), 0
    for score, c in cand:
        need = slots(c, chosen[c])
        if target is None or need == 0:
            ok = score > 0
        else:                       # up to the counter's count, seen copies only
            ok = used + need <= target and (score > 0 or used < target)
        if ok:
            chosen[c] += 1
            used += need
    # A unit read under one wrong name after another gets no votes. The board most frames agree on with their trait
    # panels is the stretch's; one that has all the chosen units and more is not outvoted by the frames that miss some.
    if adds_up is not None:
        boards = {k: Counter(u["name"] for at, u in cleaned[k].items() if at[0] == "h") for k in ks}
        votes: Counter = Counter()
        for k in ks:
            more = boards[k] - chosen                   # a second copy, a unit without traits: the panel says nothing about them
            if more and chosen <= boards[k] and not any(chosen[c] or not slots(c, 0) for c in more):
                votes[frozenset(boards[k].items())] += bool(adds_up(k))
        for board, n in votes.most_common(1):
            fuller = Counter(dict(board))
            # two misreads of the counter ("7" for 8) don't outweigh the panels of many frames
            fits = target is None or _slots_used(list(fuller.elements()), slots) <= target or n > 2 * read_counts.count(target)
            if n >= PANEL_AGREE and fits and n > sum(1 for k in ks if boards[k] == chosen and adds_up(k)):
                return fuller
    return chosen


def _reconcile_stretches(cleaned: list[dict], stretch: list[int], w: list[float], counts: dict,
                         slots, stats: dict, slots_for=None, adds_up=None) -> None:
    """Step 6: give every frame of a stretch the stretch's board units (in place).
    slots_for(k): the slot count function for read frame k (temporary units take none)."""
    by = defaultdict(list)
    for k, s in enumerate(stretch):
        by[s].append(k)
    for ks in by.values():
        if len(ks) < 2:
            continue
        before = {k: [(at, u) for at, u in cleaned[k].items() if at[0] == "h"] for k in ks}
        chosen = _stretch_board(cleaned, ks, w, counts, slots_for(ks[0]) if slots_for else slots, adds_up)
        for k in ks:
            units = cleaned[k]
            have = defaultdict(list)
            for at, u in before[k]:
                have[u["name"]].append(at)
            for c, ats in have.items():
                for at in sorted(ats, key=lambda a: units[a]["support"])[:max(len(ats) - chosen[c], 0)]:
                    del units[at]
                    stats["stretch_removed"] += 1
            for c, n in chosen.items():
                miss = n - sum(1 for at in units if at[0] == "h" and units[at]["name"] == c)
                for j in sorted(ks, key=lambda j: abs(j - k)):
                    if miss <= 0:
                        break
                    for at, u in before[j]:
                        if miss <= 0 or u["name"] != c or u.get("filled"):
                            continue
                        if at not in units:
                            units[at] = dict(u, filled=True, support=u["support"] * EMPTY_WEIGHT)
                            miss -= 1
                            stats["stretch_filled"] += 1
                        elif STACKS and units[at]["name"] != c:
                            # another unit on c's hex whose own hex (in frame j) is empty: one
                            # dragged over the other (Hamza); both back to their own hexes
                            d = units[at]
                            homes = [a for a, v in before[j] if v["name"] == d["name"] and a not in units]
                            if homes:
                                units[homes[0]] = dict(d, filled=True)
                                units[at] = dict(u, filled=True, support=u["support"] * EMPTY_WEIGHT)
                                miss -= 1
                                stats["stretch_stacked"] += 1
        for c, n in chosen.items():
            if n != 1:
                continue
            votes = Counter()
            for k in ks:
                for at, u in before[k]:
                    if u["name"] == c and u["star"] and not u.get("filled"):
                        votes[u["star"]] += w[k] * u["p"]
            if not votes:
                continue
            star = votes.most_common(1)[0][0]
            for k in ks:
                for at, u in cleaned[k].items():
                    if at[0] == "h" and u["name"] == c and u["star"] != star:
                        cleaned[k][at] = dict(u, star=star)
                        stats["stretch_stars"] += 1


def name_hidden(out: list[dict], read: list[int], rounds: list) -> int:
    """
    A unit that can't be told (a flash, an effect or the Little Legend in front of it) is the champion read on its
    spot before and after, when both are the same one, the spot was never empty in between and at most one round
    began. Else it is the champion that stood there before, or the one there after, when a copy of it was there
    shortly before and is after, and is missing for just as long (moved while it couldn't be told).
    Changes `out` in place, returns how many readings got a name.
    """
    last, waiting, n, turn = {}, {}, 0, 0
    runs: dict[tuple, list] = {}              # (spot, row it ends on) -> the readings nobody could name
    for k, i in enumerate(read):
        turn += k > 0 and rounds[i] != rounds[read[k - 1]]
        here = {**{("h", *u["hex"]): u for u in out[i]["board"]}, **{("s", u["slot"]): u for u in out[i]["bench"]}}
        for at in [a for a in last if a not in here]:
            del last[at]
        for at in [a for a in waiting if a not in here]:
            runs[at, k - 1] = waiting.pop(at)
        for at, u in here.items():
            if u["name"] == "_unknown":
                waiting.setdefault(at, []).append(u)
                continue
            held = waiting.pop(at, [])
            if held and at in last and last[at][0]["name"] == u["name"] and turn - last[at][1] <= 1:
                for h in held:
                    h["name"] = u["name"]
                    if h.get("star") is None and last[at][0].get("star") == u.get("star"):
                        h["star"] = u.get("star")
                n += len(held)
            elif held:
                runs[at, k - 1] = held
            last[at] = (u, turn)
    return n + _name_moved(out, read, rounds, runs)


MOVED_BEFORE = 6          # _name_moved: read frames before a unit couldn't be told in which the champion must have been seen


def _name_moved(out: list[dict], read: list[int], rounds: list, runs: dict) -> int:
    def units(k: int) -> dict:
        return {**{("h", *u["hex"]): u for u in out[read[k]]["board"]}, **{("s", u["slot"]): u for u in out[read[k]]["bench"]}}

    def copies(k: int, u: dict) -> int:
        return sum(v["name"] == u["name"] and v.get("star") == u.get("star") for v in units(k).values())
    n = 0
    for (at, end), held in runs.items():
        first = end - len(held) + 1
        if not 0 < first or end + 1 >= len(read) or len({rounds[i] for i in read[first - 1:end + 2]}) > 2:
            continue
        for u in (units(first - 1).get(at), units(end + 1).get(at)):         # who stood there before, who does after
            if u is None or u["name"] == "_unknown" or any(h.get("star") not in (None, u.get("star")) for h in held):
                continue
            if u is units(end + 1).get(at) and any(units(k).get(at, {}).get("name") == u["name"] for k in range(max(0, first - MOVED_BEFORE), first)):
                continue                                  # it stood here and left: this may be the next one
            now = copies(end + 1, u)
            if now and min(max(copies(k, u) for k in range(max(0, first - MOVED_BEFORE), first)), now) > max(copies(k, u) for k in range(first, end + 1)):
                for h in held:
                    h["name"], h["star"] = u["name"], u.get("star")
                n += len(held)
                break
    return n


FLIP_LONG = 20            # drop_flips: read frames one champion may be read as another between two looks at it


def drop_flips(out: list[dict], read: list[int], rounds: list) -> int:
    """
    A champion read on a spot between two looks at another one there of the same star, while that one is nowhere else
    and this one is on the team neither before nor after: a misread, however sure. In place, returns the readings renamed.
    """
    spots = [{**{("h", *u["hex"]): u for u in out[i]["board"]}, **{("s", u["slot"]): u for u in out[i]["bench"]}} for i in read]
    key = lambda u: (u["name"], u.get("star"))
    count = [Counter(map(key, here.values())) for here in spots]
    n = 0
    for at in sorted({a for here in spots for a in here}):
        runs: list[list] = []                                  # [champion and star (None: empty), first, last]
        for k, here in enumerate(spots):
            what = key(here[at]) if at in here else None
            if runs and runs[-1][0] == what:
                runs[-1][2] = k
            else:
                runs.append([what, k, k])
        j = 1
        while j < len(runs) - 1:
            (a, a0, a1), (b, b0, b1), (c, c0, c1) = runs[j - 1:j + 2]
            j += 1
            if a != c or a is None or b is None or "_unknown" in (a[0], b[0]) or a[1] != b[1] or b1 - b0 >= FLIP_LONG:
                continue
            if len({rounds[i] for i in read[a1:c0 + 1]}) > 2:
                continue
            during = range(b0, b1 + 1)
            if max(count[k][a] for k in during) >= min(count[a1][a], count[c0][a]) or max(count[a1][b], count[c0][b]) >= min(count[k][b] for k in during):
                continue
            for k in during:
                spots[k][at]["name"] = a[0]
                count[k][a] += 1
                count[k][b] -= 1
            n += b1 - b0 + 1
            runs[j - 2:j + 1] = [[a, a0, c1]]
            j = max(1, j - 2)
    return n


DUMMY_P = 0.6             # a dummy's readings: half of them are less sure than this (a champion he labelled reads at 0.9+)
DUMMY_SEEN = 3            # ... on this many frames of a round at one spot


def name_dummies(rows: list[dict], rounds: list, augments: list | None, game) -> tuple[list[dict], int]:
    """
    The straw dummy some augments put on the board (config `dummy`): the unit model never saw one and calls it one of
    the same few champions, unsure of all of them. With such an augment held, a spot that reads like that through a
    round holds the dummy, not a champion: no team slot, no traits.
    Returns (rows, the readings renamed); rows that change are copies.
    """
    look = game.dummy.get("read_as") or [] if game is not None else []
    if not look or not augments:
        return rows, 0
    spots: dict[tuple, list] = defaultdict(list)
    for i, row in enumerate(rows):
        if any(a in game.dummy["augments"] for a in augments[i] or ()):
            for k, u in enumerate(row.get("units_raw") or ()):
                if u.get("name"):
                    spots[rounds[i], u["at"]].append((i, k, u))
    renamed: dict[int, set] = defaultdict(set)
    for seen in spots.values():
        alike = [(i, k, u) for i, k, u in seen if u["name"] in look and (u.get("p") or 0) < P_SURE]
        if len(alike) < DUMMY_SEEN or 2 * len(alike) < len(seen) or not any(u["name"] == look[0] for *_, u in alike):
            continue
        if sorted(u.get("p") or 0 for *_, u in seen if u["name"] in look)[len(alike) // 2] < DUMMY_P:
            for i, k, _ in alike:
                renamed[i].add(k)
    rows = [dict(r, units_raw=[{**{x: v for x, v in u.items() if x not in ("alt", "form")}, "name": DUMMY, "p": 0.99, "renamed": u["name"]}
                               if k in renamed[i] else u for k, u in enumerate(r["units_raw"])]) if i in renamed else r
            for i, r in enumerate(rows)]
    return rows, sum(map(len, renamed.values()))


UNSURE_P = 0.6            # settle_unsure: a run of readings with none this sure ...
UNSURE_GAP = 6            # ... at most this many read frames from a sure run at the same spot
UNSURE_NEAR = 12          # read frames either side where the unsure champion would show, had it come from or gone elsewhere


def settle_unsure(rows: list[dict], bought: list | None = None) -> tuple[list[dict], int]:
    """
    A unit read as some champion for a moment, unsure throughout, right before or after the same spot is surely read as
    another one of the same star (it is still landing, dragged, behind an effect): it was that one. Not when the unsure
    champion was just bought, or is read surely elsewhere around then but not at that moment (it may have moved here),
    nor when the sure one stood elsewhere meanwhile.
    Returns (rows, the readings renamed); rows that change are copies.
    """
    lists = ["units_raw" if r.get("units_raw") is not None else "bench_raw" for r in rows]
    read = [i for i, r in enumerate(rows) if r.get(lists[i]) is not None]
    spots: dict[str, list] = defaultdict(list)       # spot -> runs [name, [(read frame, index in the row, unit)]]
    sure: list[Counter] = []
    for k, i in enumerate(read):
        sure.append(Counter(u["name"] for u in rows[i][lists[i]] if u.get("name") and u["p"] >= P_SURE))
        for j, u in enumerate(rows[i][lists[i]]):
            if u.get("name") and u["name"][0] != "_" and not u.get("covered") and not u.get("loose"):
                runs = spots[u["at"]]
                if runs and runs[-1][0] == u["name"] and k - runs[-1][1][-1][0] <= UNSURE_GAP:
                    runs[-1][1].append((k, j, u))
                else:
                    runs.append((u["name"], [(k, j, u)]))
    star = lambda run: Counter(u["star"] for *_, u in run).most_common(1)[0][0]
    names: dict[int, dict] = defaultdict(dict)
    for runs in spots.values():
        for n, (name, run) in enumerate(runs):
            if max(u["p"] for *_, u in run) >= UNSURE_P:
                continue
            a, b = run[0][0], run[-1][0]
            beside = [(other, near) for other, near, gap in (
                *((*runs[m], runs[m][1][0][0] - b) for m in (n + 1,) if m < len(runs)),
                *((*runs[m], a - runs[m][1][-1][0]) for m in (n - 1,) if m >= 0))
                if other != name and gap <= UNSURE_GAP and star(near) == star(run) and max(u["p"] for *_, u in near) >= SKEPTIC_SURE]
            # as many copies of that one read surely meanwhile as at the sure run: it stood elsewhere and came here later
            beside = [(other, near) for other, near in beside if max(sure[k][other] for k, *_ in run) < max(
                sure[k][other] for k, *_ in (near[:UNSURE_GAP] if near[0][0] > b else near[-UNSURE_GAP:]))]
            if not beside:
                continue
            around = range(max(0, a - UNSURE_NEAR), min(len(read), b + UNSURE_NEAR + 1))
            if bought and any(name in (bought[i] or ()) for i in range(read[around[0]], read[around[-1]] + 1)):
                continue
            if max(sure[k][name] for k in around) > min(sure[k][name] for k, *_ in run):
                continue
            thought = {x[0] for *_, u in run for x in u.get("alt") or ()}
            to = next((other for other, _ in beside if other in thought), beside[0][0])
            for k, j, _ in run:
                names[read[k]][j] = to
    rows = [dict(r, **{lists[i]: [{**{x: v for x, v in u.items() if x not in ("alt", "form")}, "name": names[i][j], "p": P_SURE, "renamed": u["name"]}
                                  if j in names[i] else u for j, u in enumerate(r[lists[i]])]}) if i in names else r
            for i, r in enumerate(rows)]
    return rows, sum(map(len, names.values()))


def _still_unread(row: dict, board: list[dict], game) -> list:
    """The emblems only the trait panel showed on a frame (traits_extra), without those cleaning has put back on a unit since."""
    def emblems(units) -> Counter:
        return Counter(game.emblems[x] for u in units for x in set(u.get("items") or []) if x in game.emblems)
    back = emblems(board) - emblems(u for u in row.get("units_raw") or [] if u["at"][0] == "h") if game is not None else Counter()
    out = []
    for t in row["traits_extra"]:
        if back[t] > 0:
            back[t] -= 1
        else:
            out.append(t)
    return out


def clean_units(rows: list[dict], levels: list, game=None, rounds: list | None = None,
                gold: list | None = None, augments: list | None = None,
                bought: list | None = None) -> tuple[list[dict], dict]:
    """
    Cleaned board and bench for one game's rows (in frame order).

    Args:
        rows: raw state rows, sorted by frame; read frames have `units_raw`
            (and `board_counter`, the game's own "units / team size").
        levels: the cleaned player level for each row (None when unknown).
        game: GameData, for team slots and team-size bonuses (see step 4).
            Without it every unit takes one slot and there are no bonuses.
        rounds: the cleaned (stage, round) of each row, to group counter
            readings by round. Without it the counter is not used.
        gold: the gold read on each row (None where unread; not carried
            forward), for step 6. Without it step 6 is skipped.
        augments: the augment names held on each row (cleaned), for the
            team size (team-size augments). Without it none are counted.
        bought: per row, champions bought on it (events.purchases), to find
            the bought unit on the bench. Without it not used.

    Returns:
        (per-row {"board": [...], "bench": [...], "read": bool}, stats)
        Board units: {"name", "star", "items", "hex": [row, col], "p"};
        bench units: {"name", "star", "items", "slot", "p"}.
        `p` is the classifier's confidence on that frame, or the mean over the
        unit's stretch when the reading was filled in.
    """
    weights_all = frame_weights([r["frame"] for r in rows])
    # First the champions his level rules out (required_level.py): read, or on a shop card bought
    barred = too_early(levels, game) if game is not None else None
    if barred is not None:
        rows = without_too_early(rows, levels, game)
        bought = bought and [[n for n in names or [] if n not in no] for names, no in zip(bought, barred)]
    rows, dummies = name_dummies(rows, rounds or [None] * len(rows), augments, game)
    rows, never = name_never_bought(rows, bought, game)
    # Board readings set right by the trait panel's counts (trait_fit.py), before anything else looks at them
    fitted: Counter = Counter()
    if game is not None and TRAIT_FIT and any(r.get("traits_raw") for r in rows):
        rows, fitted = fitter(game).apply(rows, barred)
    rows, settled = settle_unsure(rows, bought)
    # Bench-only readings (bench_raw, combat frames; Hamza, 2026-11-25) count for the bench;
    # the board there is hidden (no evidence), filled from the nearest planning reading.
    # Away fights' benches only where they match his own (away_bench_rejected).
    rejected = away_bench_rejected(rows)
    rows = [{k: v for k, v in r.items() if k not in ("bench_raw", "bench_away", "bench_slots")} if i in rejected else r
            for i, r in enumerate(rows)]
    # Fight frames: the slots without a health bar, read by their place (a bar's own reading wins)
    rows = drop_travelling(rows)
    left = emptied_away(rows)
    evidence = [(more, empty | left.get(i, set()), objects)
                for i, (more, empty, objects) in enumerate(map(slot_evidence, rows))]
    rows = [dict(r, bench_raw=r["bench_raw"] + [u for u in more if u["at"] not in {x["at"] for x in r["bench_raw"]}])
            if more and r.get("bench_raw") is not None else r for r, (more, _, _) in zip(rows, evidence)]
    read = [i for i, r in enumerate(rows) if r.get("units_raw") is not None or r.get("bench_raw") is not None]
    bench_only = [rows[i].get("units_raw") is None for i in read]
    stats = {"frames_read": len(read), "bench_only_frames": sum(bench_only),
             "away_bench_frames": sum(1 for i in read if rows[i].get("bench_away")),
             "away_bench_rejected": len(rejected), "units_filled": 0, "units_removed": 0,
             "names_changed": 0, "over_level_frames": 0, "units_dropped_level": 0,
             "team_size_bonus_frames": 0, "team_size_from_counter": 0, "units_from_counter": 0,
             "counter_more_than_read": 0, "units_carried": 0, "not_carried_panel": 0, "covered_filled": 0,
             "loose_kept": 0, "loose_dropped": 0,
             "stretch_removed": 0, "stretch_filled": 0, "stretch_stars": 0, "stretch_stacked": 0,
             "doubted": 0, "doubted_renamed": 0, "loose_standing": 0,
             "items_kept": 0, "items_brought_back": 0, "items_flashed": 0, "dummies_named": dummies, "never_bought_renamed": never, "unsure_settled": settled, "item_equip": 0, "item_combine": 0, "item_removed": 0, "item_reforged": 0,
             "item_sold": 0, "item_lost": 0, "bought_renamed": 0, "bought_filled": 0,
             **{"trait_" + k: fitted["trait_" + k] for k in ("confirmed", "changed", "ambiguous", "unexplained", "renamed",
                                                             "dropped", "placed", "missing")}}
    rounds = rounds or [None] * len(rows)
    out = [{"board": [], "bench": [], "read": False, "bench_objects": [], "bench_read": False} for _ in rows]
    if not read:
        return out, stats

    w = [weights_all[i] for i in read]
    counts = _counter_units(rows, read, rounds, game)
    always = {"_unknown"} | set(game.extra_units if game is not None else ())
    ok = accounted(rows, rounds, always) if SKEPTIC < 1 and rounds[0] is not None else [None] * len(rows)
    loose_at = [{(u.get("name"), u["at"]) for u in _units_of(rows[i]) if u.get("loose")} for i in read]
    still = [set() if sell_panel(rows[i]) or k == 0 or k == len(read) - 1
             else loose_at[k - 1] & loose_at[k] & loose_at[k + 1] for k, i in enumerate(read)]
    readings = _apply_purchases([_units_of(rows[i]) for i in read], read, bought, stats, rows) if bought \
        else [_units_of(rows[i]) for i in read]
    raw = [{u["at"]: u for u in _keep_loose(_doubt(units, ok[i], stats), counts.get(k), stats, still[k])}
           for k, (i, units) in enumerate(zip(read, readings))]
    positions = sorted({at for frame in raw for at in frame})
    under = [slots_hidden(rows[i]) for i in read]

    # Smoothed reading per (read frame, position).
    cleaned: list[dict] = [{} for _ in read]
    for at in positions:
        seen = [frame.get(at) for frame in raw]
        # Under a tooltip: no evidence either way. Left out of the smoothing
        # and given the value of the nearest reading before (else after).
        # Bench-only frames (combat): the board is hidden, and so is an empty bench slot: the game
        # often hides bench health bars mid-fight, so no bar there is no evidence of no unit,
        # unless the slot itself was read as empty (slot_evidence).
        # A bench slot under a tooltip, bar and all, isn't marked by a covered bar: slots_hidden.
        hidden = [bool(u and u.get("covered")) or (bench_only[k] and (at[0] == "h" or (u is None and at not in evidence[read[k]][1])))
                  or (at in under[k] and (u is None or u.get("name") == "_unknown")) for k, u in enumerate(seen)]
        if at[0] == "s":                             # no bar, but the slot itself still shows who the bars showed there last
            last = None
            for k, u in enumerate(seen):
                if u:
                    last = u.get("name") or last
                elif last and not bench_only[k]:
                    got = (rows[read[k]].get("bench_slots") or [None] * 9)[int(at[1:])]
                    if got and got[0] == last and got[1] >= SLOT_SEEN:
                        hidden[k] = True
                    else:
                        last = None
        known = [k for k in range(len(seen)) if not hidden[k]]
        names = [seen[k]["name"] if seen[k] else EMPTY for k in known]
        conf_known = [w[k] * (seen[k]["p"] if seen[k] else EMPTY_WEIGHT) for k in known]
        smoothed = smooth(names, conf_known,
                          sure=[bool(seen[k]) and seen[k].get("p", 0) >= P_SURE for k in known])
        names2: list = [EMPTY] * len(seen)
        source = list(range(len(seen)))          # which reading each frame's value comes from
        for j, k in enumerate(known):
            names2[k] = smoothed[j]
        for k in range(len(seen)):
            if hidden[k]:
                q = bisect_left(known, k)            # known is in order and k not in it
                src = known[q - 1] if q else (known[0] if known else None)
                if src is not None:
                    names2[k], source[k] = names2[src], src
                stats["covered_filled"] += names2[k] is not EMPTY
        seen = [(seen[source[k]] if source[k] != k else None) if hidden[k] else seen[k]
                for k in range(len(seen))]
        conf = [w[k] * (seen[k]["p"] if seen[k] and "p" in seen[k] else EMPTY_WEIGHT) for k in range(len(seen))]
        groups = _stretches(names2)
        stars = [u["star"] if u and u["name"] == n else None for u, n in zip(seen, names2)]
        items = [tuple(u["items"]) if u and u["name"] == n and u["items"] is not None else None for u, n in zip(seen, names2)]
        stars = _fill_within(_smooth_within(stars, conf, groups), groups)
        items = _fill_within(_smooth_within(items, conf, groups), groups)
        ps: dict[int, list[float]] = defaultdict(list)
        for u, n, g in zip(seen, names2, groups):
            if u and u["name"] == n:
                ps[g].append(u["p"])
        for k, (u, n) in enumerate(zip(seen, names2)):
            if n is EMPTY:
                if u:
                    stats["units_removed"] += 1
                continue
            if u is None:
                stats["units_filled"] += 1
            elif u["name"] != n:
                stats["names_changed"] += 1
            p = u["p"] if u and u["name"] == n else round(sum(ps[groups[k]]) / max(len(ps[groups[k]]), 1), 3)
            cleaned[k][at] = {"name": n, "star": stars[k], "items": list(items[k] or []), "p": p,
                              "support": conf[k],
                              # not read on this frame as this unit: a flicker, a misread
                              # overwritten, or hidden under a tooltip
                              "filled": u is None or hidden[k] or u["name"] != n,
                              "loose": bool(u and u.get("loose") and not hidden[k]),
                              "doubted": bool(u and u.get("doubted") and u["name"] == n)}

    slots = base_slots = game.slots if game is not None else (lambda name, have=0: 1)
    temps = temporary_units(rows, read, rounds, counts, always - {"_unknown"}, game.cloned if game is not None else ()) if rounds[0] is not None else set()
    stats["temporary_rounds"] = len({r for r, _ in temps})

    def slots_for(k):
        here = {name for r, name in temps if r == rounds[read[k]]}
        return (lambda name, have=0: 0 if name in here else base_slots(name, have)) if here else base_slots

    for k, i in enumerate(read):
        for u in cleaned[k].values():
            if (rounds[i], u["name"]) in temps:
                u["temporary"] = True
    if gold is not None and rounds[0] is not None:
        stretch = board_stretches(cleaned, read, rounds, gold)
        # bench-only frames (combat) say nothing about the board: each its own stretch, left alone
        stretch = [-1 - k if bench_only[k] else s for k, s in enumerate(stretch)]

        def adds_up(k):
            row = rows[read[k]]
            there = [u for at, u in cleaned[k].items() if at[0] == "h" and not u.get("temporary")]
            return row.get("traits_raw") and fitter(game).adds_up(there, row["traits_raw"], tuple(row.get("traits_extra") or ()))

        _reconcile_stretches(cleaned, stretch, w, counts, slots, stats, slots_for, adds_up if game is not None and TRAIT_FIT else None)
    team_sizes = _counter_team_sizes(rows, read, levels, rounds)
    counts = _counter_units(rows, read, rounds, game)
    last_seen: dict[str, tuple[dict, int]] = {}      # board hex -> (unit, read-frame index last seen)
    recent_counts: list[Counter] = []                 # champion copies on the board, per read frame
    recent_bench: list[Counter] = []                  # ...and on the bench
    recent_stars: list[Counter] = []                  # (champion, star) -> units on board and bench
    recent_board_stars: list[Counter] = []            # ...and on the board alone
    kept_items: Counter = Counter()                   # team-size items known to be owned
    round_items: Counter = Counter()                  # (item, copies) -> frames this round
    this_round = None
    for k, i in enumerate(read):
        units = cleaned[k]
        slots = slots_for(k)
        board = sorted((at for at in units if at[0] == "h"), key=lambda at: -units[at]["support"])
        level = levels[i]
        cap = None
        computed = None
        if level and game is not None:
            if rounds[i] != this_round:
                for (item, n), frames in round_items.items():
                    if frames >= KEEP_ITEM_FRAMES:
                        kept_items[item] = max(kept_items[item], n)
                round_items.clear()
                this_round = rounds[i]
            board_units = [units[at] for at in board if not units[at].get("temporary")]   # no traits
            elsewhere = [x for at, u in units.items() if at[0] == "s" for x in u["items"] or []]
            elsewhere += [x for x in rows[i].get("bench_items") or [] if x]
            here = Counter(x for x in [x for u in board_units for x in u["items"] or []] + elsewhere
                           if x in game.team_size_items)
            for item, n in here.items():
                for m in range(1, n + 1):
                    round_items[(item, m)] += 1
            computed = game.team_size(level, board_units, elsewhere, augments[i] if augments else (), kept_items)
        elif level:
            computed = int(level)
        if TEAM_SIZE_FROM != "computed" and team_sizes.get(k) is not None:
            cap = team_sizes[k]
            stats["team_size_from_counter"] += 1
        elif TEAM_SIZE_FROM == "counter" and level:
            bonus = game.team_size_bonus([units[at] for at in board]) if game is not None else 0
            cap = int(level) + bonus
            stats["team_size_bonus_frames"] += bonus > 0
        elif computed is not None:
            cap = computed
            stats["team_size_bonus_frames"] += computed > int(level)
        if counts.get(k) is not None and (cap is None or counts[k] <= cap):
            cap = counts[k]                          # the game's own unit count is tighter
            stats["units_from_counter"] += 1
            used_now = _slots_used([units[at]["name"] for at in board], slots)
            stats["counter_more_than_read"] += used_now < cap
        if cap is not None and _slots_used([units[at]["name"] for at in board], slots) > cap:
            stats["over_level_frames"] += 1
            used, have = 0, Counter()
            for at in board:                         # best supported first
                name = units[at]["name"]
                need = slots(name, have[name])
                if used + need > cap:
                    del units[at]
                    stats["units_dropped_level"] += 1
                else:
                    used += need
                    have[name] += 1

        # The counter shows more units than were read: carry forward units seen
        # on the board in the last few read frames that have since vanished
        # (their bar hidden behind a tooltip, a short unit's bar not found).
        target = counts.get(k)
        if target is None and FILL_TO_TEAM_SIZE and computed is not None:
            target = computed
        bench_now = Counter(u["name"] for at, u in units.items() if at[0] == "s")
        stars_now = Counter((u["name"], u["star"]) for u in units.values() if u["star"])
        # A copy gone just as a higher star of its champion turns up went into it: not hidden, never carried.
        for at in [at for at, (u, k0) in last_seen.items() if at not in units and u["star"] and any(
                stars_now[u["name"], s] > recent_stars[k0][u["name"], s] for s in range(u["star"] + 1, 5))]:
            del last_seen[at]
        recent_stars.append(stars_now)
        if target is not None:
            board_now = [at for at in units if at[0] == "h"]
            used = _slots_used([units[at]["name"] for at in board_now], slots)
            if used < target:
                window = {at: (u, k0) for at, (u, k0) in last_seen.items() if k - k0 <= CARRY_LOOKBACK}
                # Most copies of each champion on the board in any one recent
                # frame: a unit that just moved hexes is in the window twice
                # (old and new hex) but must not be carried as a second copy.
                before, bench_before = Counter(), Counter()
                for c in recent_counts[-CARRY_LOOKBACK:]:
                    before |= c
                for c in recent_bench[-CARRY_LOOKBACK:]:
                    bench_before |= c
                now = Counter(units[at]["name"] for at in board_now)
                stars_there = Counter((units[at]["name"], units[at]["star"]) for at in board_now)
                gone = [(at, u, k0, False) for at, (u, k0) in window.items() if at not in units]
                # One missing whose hex another unit now stands on, that unit's own hex free: they were swapped (a unit
                # dropped on another trades places with it), so the missing one is on the free hex.
                for at, (u, k0) in window.items():
                    if at in units and units[at]["name"] != u["name"]:
                        homes = [h for h, (v, k1) in window.items() if h not in units and v["name"] == units[at]["name"] and k1 >= k0 - 1]
                        if len(homes) == 1:
                            gone.append((homes[0], u, k0, True))
                # A board that adds up to the trait panel as it is misses nobody the panel would show.
                panel, extra = rows[i].get("traits_raw"), tuple(rows[i].get("traits_extra") or ())
                there = [units[at] for at in board_now]
                whole = bool(gone and panel and game is not None and TRAIT_FIT and fitter(game).adds_up(there, panel, extra))
                for at, u, k0, _ in sorted(gone, key=lambda t: (t[3], -t[2], -t[1]["support"])):
                    need = slots(u["name"], now[u["name"]])
                    if need == 0 or used + need > target or now[u["name"]] >= before[u["name"]] or at in units:
                        continue
                    if u["star"] and stars_there[u["name"], u["star"]] >= max((c[u["name"], u["star"]] for c in recent_board_stars[-CARRY_LOOKBACK:]), default=0):
                        continue                     # as many of that star as before: it only moved
                    if counts.get(k) is None and bench_now[u["name"]] > bench_before[u["name"]]:
                        continue                     # moved to the bench, not hidden
                    if whole and not fitter(game).adds_up(there + [u], panel, extra):
                        stats["not_carried_panel"] += 1
                        continue
                    units[at] = dict(u, carried=True)
                    now[u["name"]] += 1
                    stars_there[u["name"], u["star"]] += 1
                    used += need
                    stats["units_carried"] += 1
                    if used >= target:
                        break
        recent_counts.append(Counter(u["name"] for at, u in units.items() if at[0] == "h"))
        recent_board_stars.append(Counter((u["name"], u["star"]) for at, u in units.items() if at[0] == "h"))
        recent_bench.append(bench_now)
        for at, u in units.items():
            if at[0] == "h":
                last_seen[at] = (u, k)
        for at in [a for a in last_seen if a not in units and k - last_seen[a][1] > CARRY_LOOKBACK]:
            del last_seen[at]

        out[i] = {
            "board": [{"name": u["name"], "star": u["star"], "items": u["items"],
                       "hex": [int(at[1]), int(at[2])], "p": u["p"], **_flags(u)}
                      for at, u in sorted(units.items()) if at[0] == "h"],
            "bench": [{"name": u["name"], "star": u["star"], "items": u["items"],
                       "slot": int(at[1:]), "p": u["p"], **_flags(u)}
                      for at, u in sorted(units.items(), key=lambda kv: int(kv[0][1:]) if kv[0][0] == "s" else -1)
                      if at[0] == "s"],
            "read": True,
        }

    stats["hidden_named"] = name_hidden(out, read, rounds)
    stats["flips_named"] = drop_flips(out, read, rounds)

    if ITEM_TRACKS:
        bring_back(out, rows, read, game, stats)
        drop_flashes(out, rows, read, game, stats)
        track_items(out, rows, read, game, stats)

    objects = _bench_objects([evidence[i][2] for i in read], w)
    for k, i in enumerate(read):
        out[i]["bench_objects"] = [{"name": n, "slot": s} for s, n in sorted(objects[k].items())]
        out[i]["bench_read"] = rows[i].get("bench_slots") is not None
        extra = _still_unread(rows[i], out[i]["board"], game) if rows[i].get("traits_extra") else None
        if extra:
            out[i]["traits_extra"] = extra

    # A game has one form of a champion (config split_forms): the one read most surely over the game.
    votes: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        for u in (row.get("units_raw") or []) + (row.get("bench_raw") or []):
            if u.get("form") and split_form(u["form"])[0] == u["name"]:      # not a reading renamed since
                votes[u["name"]][u["form"]] += u["p"]
    for o in out if votes else ():
        for u in o["board"] + o["bench"]:
            if u["name"] in votes:
                u["form"] = votes[u["name"]].most_common(1)[0][0]

    # Carry the last planning board through combat and away frames.
    last = None
    for i in range(len(rows)):
        if out[i]["read"]:
            last = out[i]
        elif last is not None:
            out[i] = {"board": last["board"], "bench": last["bench"], "read": False,
                      "bench_objects": last["bench_objects"], "bench_read": False}
    return out, stats
