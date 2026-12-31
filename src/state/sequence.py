"""
Clean one game's sequence of per-frame states (rows from scripts/extract_states.py).

Per-frame OCR is occasionally wrong or missing (bottom bar hidden, a tooltip
over a number). A single frame can't tell, but the sequence can, because the
game constrains how values move:

  stage/round  never go backwards
  level        never goes down
  hp           usually falls but can rise (some augments heal), so no
               direction is assumed; a reading is dropped only when it is a
               short blip between two longer stretches that agree with each other
  gold         moves freely, but a value that differs from two agreeing
               neighbours for a single frame is a misread

It also marks which frames show the player's own board (`home_board`): the
HUD numbers are the player's own while he is in the game, but while scouting or
fighting away the units and augment bar on screen belong to someone else.

After he is knocked out the stream often keeps showing another player's game
with a full HUD (spectating), and a game folder can start with the previous
game's last frames; `own_span` finds the stretch that is his one game.

Board and bench units (`units_raw` from scripts/read_units.py) are cleaned in
src/state/units.py: one-frame flickers and misreads smoothed out, the board
checked against the level, and the last planning board carried through combat.

Cleaning replaces values that break these rules and forward-fills gaps, so the
Macro Engine sees a complete, consistent sequence. The raw rows are not
modified; `filled` on each cleaned row lists which fields were not read
directly from that frame.
"""


import json
import re
from collections import Counter
from functools import lru_cache
from itertools import combinations, groupby
from pathlib import Path

from src.state.events import bought_by_row
from src.state.in_hand import in_hand, keep_held
from src.state.item_column import fill_column, items_in_hand
from src.state.game_data import load_game_data
from src.state.units import clean_units
from src.vision.arena import home_board_rows, landing_rows, planning_rows
from src.vision.augments import MAX_AUGMENTS

SCALARS = ("stage", "round_num", "gold", "hp", "level", "xp_current", "xp_needed", "streak")


def units_items(units: list[dict], planning: list[bool]) -> list[Counter | None]:
    """Per row all items on his units; None where the board wasn't read (in fights only the bench is, the board is carried)."""
    return [Counter(x for u in o["board"] + o["bench"] for x in u["items"] or [] if x) if o["read"] and planning[i] else None
            for i, o in enumerate(units)]


def _monotonic(values: list, increasing: bool) -> list:
    """
    Keep the readings that form the best-supported monotonic sequence; drop the rest.

    A greedy "never go backwards" rule fails as soon as one misread is too
    extreme (HP read as 6 early on would reject every true reading after it).
    Instead, consecutive equal readings are grouped into runs, and the chain of
    runs that moves only in the allowed direction and covers the most frames
    wins. Misreads are short runs that don't fit the chain.
    """
    runs: list[list] = []   # [value, indices]
    for i, v in enumerate(values):
        if v is None:
            continue
        if runs and runs[-1][0] == v:
            runs[-1][1].append(i)
        else:
            runs.append([v, [i]])

    def fits(a, b) -> bool:
        return a <= b if increasing else a >= b

    # Heaviest chain ending at each run (weight = frames covered).
    best = [len(idx) for _, idx in runs]
    prev = [-1] * len(runs)
    for j in range(len(runs)):
        for i in range(j):
            if fits(runs[i][0], runs[j][0]) and best[i] + len(runs[j][1]) > best[j]:
                best[j] = best[i] + len(runs[j][1])
                prev[j] = i

    out = [None] * len(values)
    j = max(range(len(runs)), key=best.__getitem__) if runs else -1
    while j != -1:
        for i in runs[j][1]:
            out[i] = values[i]
        j = prev[j]
    return out


def _xp_readings(xp: list, levels: list) -> list:
    """
    XP never falls within a level: the best-supported rising sequence of (level, XP) is kept, the rest are
    misreads ("12/20" read as "1/20" for 20 frames, QLRxiF-_y_4/game_05 27283; 82 falls in 79 games). A level
    whose first reading was dropped or missing starts at its first kept one, not at the last level's XP.
    """
    pairs = _monotonic([None if x is None or lv is None else (lv, x) for x, lv in zip(xp, levels)], increasing=True)
    out = [p[1] if p else None if lv is not None else x for p, x, lv in zip(pairs, xp, levels)]
    for i in range(1, len(out)):
        if levels[i - 1] is not None and levels[i] != levels[i - 1] and out[i] is None:
            end = next((j for j in range(i, len(out)) if levels[j] != levels[i]), len(out))
            out[i] = next((v for v in out[i:end] if v is not None), None)
    return out


GOLD_ROWS = 3          # a tooltip over the gold for this many rows at most
GOLD_MAX = 400
GOLD_SPIKE = 15        # a one-frame gold reading this far off is a misread; less is a sale spent on the next frame


def _despike(values: list, least: float = 0) -> list:
    """Drop a value that differs (by at least `least`) from two agreeing neighbours."""
    out = list(values)
    for i in range(1, len(values) - 1):
        a, v, b = values[i - 1], values[i], values[i + 1]
        if v is not None and a is not None and a == b and v != a and (not least or abs(v - a) >= least):
            out[i] = None
    return out


def _gold_readings(values: list) -> list:
    """
    Gold without the numbers read through a tooltip (its text slides over the gold: 27 -> 27825 -> 27, 85 -> 1 -> 83).
    Up to GOLD_ROWS readings in a row are dropped when gold jumps by GOLD_SPIKE going in and again coming out, back to
    about what it was; small one-frame changes stay (a sale spent at once).
    """
    out = [None if v is not None and v > GOLD_MAX else v for v in _despike(values, GOLD_SPIKE)]
    read = [i for i, v in enumerate(out) if v is not None]
    j = 1
    while j < len(read):
        a = out[read[j - 1]]
        for n in range(1, GOLD_ROWS + 1):
            if abs(out[read[j]] - a) < GOLD_SPIKE or j + n >= len(read):
                break
            run, b = [out[k] for k in read[j:j + n]], out[read[j + n]]
            if abs(a - b) < GOLD_SPIKE and all(min(abs(v - a), abs(v - b)) >= GOLD_SPIKE for v in run):
                for k in read[j:j + n]:
                    out[k] = None
                del read[j:j + n]
                break
        j += 1
    return out


def _despike_read(values: list) -> list:
    """
    _despike between the nearest readings either side, skipping unread rows: a one-frame
    misread next to an unread frame slipped through _despike (Hamza's checker, 2026-11-25:
    streak -4 for one frame under the "My Teams" panel, between -1s with an unread row
    before it). For fields that change rarely (streak); gold can change on one frame.
    """
    out = list(values)
    read = [i for i, v in enumerate(values) if v is not None]
    for j in range(1, len(read) - 1):
        a, v, b = values[read[j - 1]], values[read[j]], values[read[j + 1]]
        if a == b and v != a:
            out[read[j]] = None
    return out


def _drop_blips(values: list) -> list:
    """
    Drop short runs of a value that interrupt a longer stretch of another value.

    HP read as 6 for a few frames in the middle of a long run of 100s is a
    misread: the readings before and after agree with each other and both
    last longer. A real change (damage or a heal) is followed by the new
    value, not by a return to the old one.
    """
    runs: list[list] = []   # [value, indices]
    for i, v in enumerate(values):
        if v is None:
            continue
        if runs and runs[-1][0] == v:
            runs[-1][1].append(i)
        else:
            runs.append([v, [i]])

    out = list(values)
    changed = True
    while changed:
        changed = False
        for j in range(1, len(runs) - 1):
            before, blip, after = runs[j - 1], runs[j], runs[j + 1]
            if before[0] == after[0] and len(blip[1]) < min(len(before[1]), len(after[1])):
                for i in blip[1]:
                    out[i] = None
                before[1].extend(after[1])
                del runs[j:j + 2]
                changed = True
                break
    return out


def _forward_fill(values: list) -> list:
    out, last = [], None
    for v in values:
        last = v if v is not None else last
        out.append(last)
    return out


AUGMENT_NAMES = Path(__file__).resolve().parents[2] / "assets" / "templates" / "augments_v2" / "names.json"
AUGMENT_ALIASES = AUGMENT_NAMES.with_name("aliases.json")   # same icon, two names -> one (build_augment_templates.py)


@lru_cache(maxsize=1)
def _augment_names() -> dict:
    try:
        return json.loads(AUGMENT_NAMES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=1)
def _augment_aliases() -> dict:
    try:
        return json.loads(AUGMENT_ALIASES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def canonical_augment(name: str | None) -> str | None:
    """One name for augments that share an icon in the game (Spreading Roots / Max Build, ...)."""
    if not name:
        return name
    from src.state.game_data import GameData
    folded = GameData.augment_label(name)
    return _augment_aliases().get(folded, folded)


def augment_name(template: str | None, tier: str | None) -> str | None:
    """
    An augment template's name from scripts/name_augment_templates.py: by template, or by
    template and tier where one template stands for two augments that differ only by tier
    colour (Silver / Gold Destiny). Unnamed templates keep their ID.
    """
    names = _augment_names()
    return canonical_augment(names.get(f"{template}@{tier}") or names.get(template) or template)


AUGMENT_SLOTS = MAX_AUGMENTS   # 3 picks, and a 4th seen in some games
AUGMENT_PRESENT = 0.5     # a slot counts as picked from the first frame after which at least this
AUGMENT_CONFIRM = 2       # share of the readings that show the bar show the slot, and at least
                          # this many readings show it (one phantom icon is not a pick)


PICK_ROUNDS = [(2, 1), (3, 2), (4, 2)]   # the three augment picks; a 4th (from effects) comes after the 3rd


EARLY_SHARE = 0.8      # an augment slot may start before its pick round when this share of the bar readings
EARLY_MIN = 10         # (at least this many) from its start to the pick round show it (floor_picks)


def floor_picks(picked: list, rounds: list[tuple], icons: list | None = None) -> list:
    """
    No augment slot shows before its pick round (Hamza's checks, 2026-11-25: a 2nd augment
    at 3-1, a 3rd at 1-4). game_augments() starts a slot where the readings from then to
    the game's end mostly show it, and the long late game outweighs early misreads, so a
    start can slide far too early (35,700 of 337,069 cleaned rows on 2026-11-25). Slot k
    starts at the earliest at the first row of its pick round (cleaned stage and round);
    a 4th slot not before the 3rd. Without any stage reading the picks are kept as found.

    Except an augment handed out by another (Prismatic Destiny gave Jeweled Lotus II at once,
    at 3-2: ZXj0GIXDaV0/game_08, Hamza's checker): slot k (after the first) keeps an earlier
    start, not before slot k-1's, when from there to its pick round at least EARLY_SHARE of
    the own-board bar readings (`icons`: icons counted per row, None where no bar was read;
    at least EARLY_MIN of them) show k+1 icons or more.
    """
    if all(None in r for r in rounds):
        return list(picked)
    out = []
    for k, p in enumerate(picked):
        if p is None:
            out.append(None)
            continue
        if k < len(PICK_ROUNDS):
            first = next((i for i, r in enumerate(rounds) if None not in r and r >= PICK_ROUNDS[k]), len(rounds))
        else:
            first = out[-1] if out and out[-1] is not None else len(rounds)
        if 0 < k and p < first and icons is not None and out[-1] is not None and p >= out[-1]:
            seen = [n for n in icons[p:first] if n]
            if len(seen) >= EARLY_MIN and sum(n >= k + 1 for n in seen) >= EARLY_SHARE * len(seen):
                first = p
        out.append(max(p, first))
    return out


def wait_for_icon(picked: list, rounds: list[tuple], icons: list) -> list:
    """
    A slot starts when the bar first shows its icon in its pick round, not with the round: until then the choice is
    still open (Hamza's checks, 2026-12-25). Two bar readings in a row must show it, as one can be a misread. Left as it
    was where the bar isn't read in that round, or for an augment handed out earlier (floor_picks).
    icons: icons counted per row, None where no own-board bar was read.
    """
    out = list(picked)
    for k, p in enumerate(picked[:len(PICK_ROUNDS)]):
        if p is None or p >= len(rounds) or rounds[p] != PICK_ROUNDS[k]:
            continue
        read = [i for i in range(p, len(rounds)) if rounds[i] == PICK_ROUNDS[k] and icons[i]]
        out[k] = next((i for i, after in zip(read, read[1:]) if icons[i] > k and icons[after] > k), p)
    return out


def open_choices(frames: list, rounds: list[tuple], picked: list, seen: dict | None) -> dict[int, dict]:
    """
    Row -> the choice on the screen: {"kind": "augment" | "item", "cards": per card the names shown on it, a rerolled
    one's first}. seen: the game's entry in augment_overlay.json. An augment choice is open from its round's start until
    the pick; on which frame a card was rerolled isn't known.
    """
    out: dict[int, dict] = {}
    for offer in (seen or {}).get("offers") or []:
        rnd = tuple(int(x) for x in offer["round"].split("-"))
        k = PICK_ROUNDS.index(rnd) if rnd in PICK_ROUNDS else None
        if k is None or k >= len(picked) or picked[k] is None:
            continue
        out.update({i: {"kind": "augment", "cards": offer["cards"]} for i in range(picked[k]) if rounds[i] == rnd})
    for offer in (seen or {}).get("item_offers") or []:
        out.update({i: {"kind": "item", "cards": [[c] for c in offer["cards"]]}
                    for i, f in enumerate(frames) if offer["first"] <= f <= offer["last"]})
    return out


LEVEL_SHARE = 0.8      # share of a slot's readings that must agree on another level than the typed one
LEVEL_MIN = 10         # ... out of at least this many


def _icon_level(typed: str | None, icon: str | None, votes: Counter, tier: str | None) -> str | None:
    """
    The typed name, or the icon's where both are one augment at different levels ("Jeweled Lotus II"
    typed over a gold Jeweled Lotus): the level is what gets mistyped. Not when the colour read is
    the typed level's own. "X I" and "X" are one level. In the Set 18 games Hamza labelled, the icon
    was right in 4 of 5 such slots, the fifth the colour's exception; in Set 19's first 24 games it
    changed 6 of 75 names, all right by eye (2026-12-24).
    """
    from src.state.game_data import load_game_data
    game = load_game_data()
    if not typed or not icon or re.sub(r" I$", "", typed) == re.sub(r" I$", "", icon):
        return typed
    if game.augment_base(typed) != game.augment_base(icon):
        return typed
    if sum(votes.values()) < LEVEL_MIN or votes[icon] < LEVEL_SHARE * sum(votes.values()):
        return typed
    return typed if tier and tier in (game.augments.get(typed) or {}).get("tiers", []) else icon


def _typed_slots(typed: list, icons: list) -> list[int]:
    """
    The bar slot of each name of a typed list. The overlay lists the augments picked; one granted by
    another (a Destiny, Blind Box) sits between them in the bar and isn't on it, so a list shorter
    than the bar goes where most of its names match the icons, in order (the level aside); from the
    left when nothing speaks against it. A list longer than the bar (one line read as two names)
    loses the names that fit worst: they get a slot past the bar.
    """
    if not typed or not icons or len(typed) == len(icons):
        return list(range(len(typed)))
    from src.state.game_data import load_game_data
    base = load_game_data().augment_base
    want = [base(canonical_augment(n)) if n else None for n in typed]
    have = [base(n) if n else None for n in icons]
    if len(typed) > len(icons):
        keep = max(combinations(range(len(typed)), len(icons)),       # of equals the one with the level right too, then the leftmost
                   key=lambda at: (sum(h is not None and h == want[i] for i, h in zip(at, have)),
                                   sum(n is not None and n == typed[i] for i, n in zip(at, icons))))
        return [keep.index(i) if i in keep else len(icons) for i in range(len(typed))]
    return list(max(combinations(range(len(icons)), len(typed)),       # the first of equals: leftmost
                    key=lambda at: sum(w is not None and w == have[k] for w, k in zip(want, at))))


def game_augments(rows: list[dict], home: list[bool], label: dict | None = None) -> tuple[list, list, list]:
    """
    The game's augments, decided once per game instead of per frame.

    A game has three picks, at 2-1, 3-2 and 4-2, sometimes a fourth augment
    from elsewhere; none ever changes, and each keeps its own place in the
    bar (left to right in the order received). Per bar
    position: the slot is picked from the first own-board frame after which
    at least AUGMENT_PRESENT of the readings that show the bar (an empty
    reading is a hidden bar, not a lost augment) show an icon there, with
    at least AUGMENT_CONFIRM readings in all; its name and tier are the most
    common readings from then on. A per-game label from
    scripts/label_augments.py (data/processed/augment_labels.json) replaces the
    names and tiers. A list typed by the streamer's team ("typed": the overlay) gives
    the augment, but the icon can correct its level (_icon_level), and a list shorter than the
    bar is lined up by the icons (_typed_slots).

    Returns (names, tiers, picked_at): picked_at is the row index from which
    each slot shows, or None if it was never seen.
    """
    readings = [(i, r.get("augments") or [], r.get("augment_tiers") or [])
                for i, r in enumerate(rows) if home[i]]
    names, tiers, picked, name_votes_of = [], [], [], []
    for k in range(AUGMENT_SLOTS):
        has = [len(a) > k for _, a, _ in readings]
        bar = [len(a) > 0 for _, a, _ in readings]
        start = None
        # From the end backwards: share of bar-showing readings that show slot k.
        total, shown = 0, 0
        for j in range(len(readings) - 1, -1, -1):
            total += bar[j]
            shown += has[j]
            if has[j] and shown >= AUGMENT_CONFIRM and shown / total >= AUGMENT_PRESENT:
                start = j
        if start is None:
            break
        after = [(augment_name(a[k], t[k] if k < len(t) else None), t[k] if k < len(t) else None)
                 for _, a, t in readings[start:] if len(a) > k]
        name_votes = Counter(n for n, _ in after if n)
        tier_votes = Counter(t for _, t in after if t)
        names.append(name_votes.most_common(1)[0][0] if name_votes else None)
        name_votes_of.append(name_votes)
        tiers.append(tier_votes.most_common(1)[0][0] if tier_votes else None)
        picked.append(readings[start][0])
    if label:
        given = label.get("augments") or []
        slots = _typed_slots(given, names) if label.get("typed") else range(len(given))
        for i, (k, n) in enumerate(zip(slots, given)):
            # "_unknown": an augment Hamza saw but couldn't read - keep the reader's guess
            if k < len(names) and n != "_unknown":
                n = canonical_augment(n)
                if label.get("typed"):
                    n = _icon_level(n, names[k], name_votes_of[k], tiers[k])
                names[k] = n
                if label.get("tiers") and i < len(label["tiers"]) and label["tiers"][i]:
                    tiers[k] = label["tiers"][i]
    return names, tiers, picked


SETTLE = 3          # a reading counts for own_span once it repeats this many times in a row
HP_JUMP = 15        # settled HP this far above his lowest settled HP so far = another player's HUD
LASTING = 20        # a change must hold for most of the next this-many readings of that field
STAGE_BACK = 10     # settled round counter (stage*10 + round) this far below its highest: a whole stage back
                    # (OCR swaps 3/5 and settles a 6-3 among 6-5s: SZZrxLQq_gI/game_04, wszJroIjlMs/game_06)


def _settled(rows: list[dict], get) -> list[tuple[int, object]]:
    """(row index, value) of readings that repeat SETTLE times in a row (None skipped):
    a single misread never counts."""
    out, run, last = [], 0, object()
    for i, r in enumerate(rows):
        v = get(r)
        if v is None:
            continue
        run = run + 1 if v == last else 1
        last = v
        if run >= SETTLE:
            out.append((i, v))
    return out


def _round(r: dict) -> float | None:
    s, n = r.get("stage"), r.get("round_num")
    return s * 10 + n if s and n else None


def own_span(rows: list[dict]) -> tuple[int, int, str | None]:
    """
    (start, end, reason): rows[start:end] are his own game (rows in frame order).

    Start: after the last reset to stage 1 (a folder can begin with the previous
    game's last frames: stage 6-5 then 1-1, HP back to 100).
    End: before the HUD stops being his, the first of (settled readings only)
      - HP 15+ above his lowest HP so far (another player's HUD; heals are a few HP a round), or any HP after 0,
      - the stage going back a whole stage (a replay or another game; a round or two back is OCR),
      - the round going back at all and never reaching his last one again (a replay he watches after his game),
      - the level going down (levels 1-10 only: a misread 326 is not a level).
    A change must last (most of the next LASTING readings): a misread can settle for 3 frames.
    The cut is after his last settled reading of that value before the change.
    Found on 2026-11-23 in 17 of 202 games (TRYn_hEfx7Y/game_10: HP 7 at 4-4, then 38 at
    level 8 from 5-5 to 6-5, another player's augments on the bar).
    """
    start = 0
    rounds = _settled(rows, _round)
    hi = None
    for i, v in rounds:
        if hi is not None and v <= 13 < hi:              # back to stage 1 after a later stage
            start = i - SETTLE + 1
            while start > 0 and _round(rows[start - 1]) in (None, v):
                start -= 1
            hi = None
        hi = v if hi is None else max(hi, v)
    own = rows[start:]
    # HP that dips for a while and comes back to the very same number was misread, not another
    # player's (a unit's info panel over the list, 11q1c-qgT18/game_04: 97, 76, 97)
    own = [{**r, "hp": h} for r, h in zip(own, _drop_blips([r.get("hp") for r in own]))]

    cuts = []

    def holds(get, i, test):
        """Most of the next LASTING readings from row i on pass the test."""
        after = [x for x in (get(r) for r in own[i:]) if x is not None][:LASTING]
        return sum(map(test, after)) >= 0.6 * len(after)

    def first_change(get, changed, update, label, rise_lasts=False):
        """The first settled reading that `changed` from the reference, where the change lasts
        (most of the next LASTING readings agree); a passing misread is skipped, not taken as
        the new reference (--ppQShtXow/game_08 read level 5 three frames running at level 8).
        rise_lasts: a higher value must last too before it is the reference (level 4 read as 8 on
        five frames running cut v2954337946/game_02 at 2-5, 2-5 read as 3-5 on seven v2951624825/game_00)."""
        ref, seq = None, _settled(own, get)
        for k, (i, v) in enumerate(seq):
            if ref is not None and changed(v, ref):
                if holds(get, i, lambda x: changed(x, ref)):
                    prev = max((j for j, w in seq[:k] if not changed(w, ref)), default=i - 1)
                    cuts.append((prev + 1, label(ref, v)))
                    return
                continue
            if rise_lasts and (ref is None or v > ref) and not holds(get, i, lambda x: x >= v):
                continue
            ref = update(ref, v)

    first_change(lambda r: r.get("hp"), lambda v, low: v >= low + (HP_JUMP if low else 1),
                 lambda low, v: v if low is None else min(low, v), lambda a, b: f"HP {a:.0f} -> {b:.0f}")
    first_change(_round, lambda v, hi: v <= hi - STAGE_BACK,
                 lambda hi, v: v if hi is None else max(hi, v), lambda a, b: f"stage {a / 10:.1f} -> {b / 10:.1f}",
                 rise_lasts=True)
    first_change(lambda r: r.get("level") if r.get("level") and r["level"] <= 10 else None,
                 lambda v, hi: v < hi, lambda hi, v: v if hi is None else max(hi, v),
                 lambda a, b: f"level {a:.0f} -> {b:.0f}", rise_lasts=True)
    runs = [list(g) for _, g in groupby(((i, v) for i, v in enumerate(map(_round, own)) if v is not None), key=lambda x: x[1])]
    # A few readings of a round that isn't the next one, while the round before them goes on, or the next one comes, after
    # them: misread (6-3, 6-5 x6, 6-3). The next one is real: out at 6-3, then a replay of 6-2 (y9MEXIgsZhw/game_03).
    misread = set()
    for k in range(1, len(runs) - 1):
        before, v, after = (runs[j][0][1] for j in (k - 1, k, k + 1))
        following = (before + 1, (before // 10 + 1) * 10 + 1)              # 2-5 -> 2-6, or 3-1
        if len(runs[k]) < LASTING // 2 and v not in following and after in (before, *following):
            misread.add(k)
    seen = [x for k, run in enumerate(runs) if k not in misread for x in run[SETTLE - 1:]]
    if seen:
        top = max(v for _, v in seen)
        last = max(i for i, v in seen if v == top)
        after = [v for v in map(_round, own[last + 1:]) if v is not None]
        if len(after) >= LASTING and max(after) < top:
            cuts.append((last + 1, f"round {top / 10:.1f} not reached again"))
    if not cuts:
        return start, len(rows), None
    end, reason = min(cuts)
    return start, start + end, reason


SPECIAL_SURE = 0.9      # a unit reading this sure counts as evidence of a special mode
SPECIAL_FRAMES = 3      # ...on this many frames (one misread frame proves nothing)


def special_mode(rows: list[dict], game=None) -> tuple[str | None, str]:
    """
    (mode, evidence) when a game is not a normal Set game, else (None, "").
    Choncc's Treasure (Hamza, 2026-11-24: different rules, never to be used):
      - it starts with a 4- or 5-cost champion in stage 1, impossible otherwise
        (shop odds at levels 1-3 have no 4- or 5-costs; no portal hands one out):
        a 4/5-cost read with p >= SPECIAL_SURE on SPECIAL_FRAMES+ stage-1 frames,
        or a whole card of one in the stage-1 shop on SPECIAL_FRAMES+ frames. A lone 5-cost doesn't
        count: Set 19's Star Attraction opening hands one out;
      - its items (Choncc's Chalice, Crown, Spork, ...) exist only in that mode
        (Community Dragon lists them under the event sets TFTSetEventCT/ER, not
        TFTSet18): any one read on a unit or in the item column, or "Choncc" in
        the portal text.
    On 2026-11-24 none of the 202 stored games was flagged (no sure 4/5-cost
    before 2-3; 48 games have no stage-1 unit readings, 34 of them read from
    2-1, where no 4/5-cost showed either).
    """
    game = game or load_game_data()

    def cost(name):
        try:
            return game.cost(name) if name else 0
        except (KeyError, ValueError):
            return 0

    units, shop = Counter(), Counter()
    for r in rows:
        if "honcc" in str(r.get("portal") or ""):
            return "choncc", f"portal {r.get('portal')!r}"
        items = [i for i in r.get("bench_items") or [] if i]
        items += [i for u in r.get("units_raw") or [] for i in u.get("items") or [] if i]
        hit = next((i for i in items if "Choncc" in i), None)
        if hit:
            return "choncc", f"{hit} at frame {r.get('frame')}"
        if r.get("stage") != 1:
            continue
        for u in r.get("units_raw") or []:
            if u.get("name") and u.get("p", 0) >= SPECIAL_SURE and cost(u["name"]) >= 4:
                units[u["name"]] += 1
        slots = r.get("shop_slots") or []
        kinds = r.get("shop_kinds") or ["champion"] * len(slots)      # a half covered card is None: its name proves nothing
        for n in {n for n, k in zip(slots, kinds) if k == "champion"}:
            if n and cost(n) >= 4:
                shop[n] += 1
    if len(units) == 1 and cost(next(iter(units))) == 5:
        units.clear()                          # Set 19's Star Attraction opening: one 5-cost on the bench
    for what, seen in (("on the board/bench", units), ("in the shop", shop)):
        name, n = (seen.most_common(1) or [(None, 0)])[0]
        if n >= SPECIAL_FRAMES:
            return "choncc", f"{name} ({cost(name)}-cost) {what} on {n} stage-1 frames"
    return None, ""


def clean_game(rows: list[dict], augment_label: dict | None = None, seen: dict | None = None,
               from_starts: bool = False) -> list[dict]:
    """
    Return cleaned copies of one game's rows, in frame order.

    Each cleaned row has every SCALARS field filled where any earlier frame
    provided it, plus `filled`: the fields that were corrected or carried
    forward rather than read from that frame. augment_label: Hamza's labels
    for this game's augments (scripts/label_augments.py), if any. seen: the game's entry
    in augment_overlay.json, for the choices on offer. from_starts: only the rounds' first seconds were read
    (arena.planning_rows).
    """
    rows = sorted(rows, key=lambda r: r["frame"])
    raw = {k: [r.get(k) for r in rows] for k in SCALARS}

    # Stage and round are one counter: filter and order them together.
    progress = [(s, r) if s is not None and r is not None else None
                for s, r in zip(raw["stage"], raw["round_num"])]
    progress = _monotonic(progress, increasing=True)

    # restarting the game's client replays the game from 1-1: such a frame's HP is that of the start
    hp, latest = [], 0
    for h, s, p in zip(raw["hp"], raw["stage"], progress):
        hp.append(None if s is not None and p is None and s < latest else h)
        latest = max(latest, p[0]) if p else latest

    checked = {
        "stage": [p[0] if p else None for p in progress],
        "round_num": [p[1] if p else None for p in progress],
        "level": _monotonic(raw["level"], increasing=True),
        "hp": _drop_blips(hp),
        "gold": _gold_readings(raw["gold"]),
        "xp_needed": _monotonic(raw["xp_needed"], increasing=True),
        "streak": _despike_read(raw["streak"]),
    }
    # as much XP as the level needs would be the next level: a misread ("2/6" read as "21/6")
    xp = [None if x is not None and need is not None and x >= need else x
          for x, need in zip(raw["xp_current"], raw["xp_needed"])]
    checked["xp_current"] = _xp_readings(_despike(xp), _forward_fill(checked["level"]))
    final = {k: _forward_fill(v) for k, v in checked.items()}

    home = home_board_rows(rows)
    # Units read on a round's first instant of planning (units still flying back) are not used.
    planning = planning_rows(rows, landing=False, from_starts=from_starts)
    landing = [False] * len(rows) if from_starts else landing_rows(rows, planning)
    planning = [p and not l for p, l in zip(planning, landing)]
    rows = [{k: v for k, v in r.items() if k not in ("units_raw", "board_counter")} if l else r
            for r, l in zip(rows, landing)]           # (their bench_raw, if read, is kept)
    rounds = list(zip(final["stage"], final["round_num"]))
    # Augments: decided once per game, per bar position (game_augments);
    # readings off someone else's board are ignored.
    aug_names, aug_tiers, aug_picked = game_augments(rows, home, augment_label)
    icons = [len([a for a in r.get("augments") or [] if a]) if h else None for r, h in zip(rows, home)]
    aug_picked = wait_for_icon(floor_picks(aug_picked, rounds, icons), rounds, icons)
    frames = [r["frame"] for r in rows]
    choices = open_choices(frames, rounds, aug_picked, seen)
    held_augments = [[a for a, p in zip(aug_names, aug_picked) if i >= p] for i in range(len(rows))]
    bought = bought_by_row(rows, load_game_data())              # src/state/events.py
    hands = in_hand(rows, load_game_data())                     # src/state/in_hand.py
    units, _ = clean_units(rows, final["level"], load_game_data(), rounds, checked["gold"], held_augments, bought)
    keep_held(units, hands)
    columns = fill_column(rows, load_game_data())                                  # src/state/item_column.py
    held_items = items_in_hand(frames, columns, units_items(units, planning), load_game_data())

    cleaned = []
    for i, row in enumerate(rows):
        new = dict(row)
        filled = []
        new["home_board"] = home[i]
        new["planning"] = planning[i]
        new.pop("arena_sig", None)
        new.pop("units_raw", None)
        new.pop("bench_raw", None)
        new.pop("bench_away", None)
        new.pop("bench_slots", None), new.pop("bench_dx", None)
        new.pop("grab_slot", None)
        if i in hands:
            new["in_hand"] = hands[i]
        if columns[i] is not None:
            new["bench_items"] = columns[i]
        if i in held_items:
            new["item_in_hand"] = held_items[i]
        if i in choices:
            new["choice"] = choices[i]
        new["bench_objects"], new["bench_read"] = units[i]["bench_objects"], units[i]["bench_read"]   # anvils; slots read
        new.pop("board_counter", None)
        new["board"], new["bench"] = units[i]["board"], units[i]["bench"]
        if units[i].get("traits_extra"):
            new["traits_extra"] = units[i]["traits_extra"]       # emblems the trait panel shows, not read as items
        new["item_events"] = units[i].get("item_events", [])     # src/state/items.py
        new["bought"] = bought[i]                                  # champions bought on this frame
        if not units[i]["read"] and (new["board"] or new["bench"]):
            filled.append("board")
        held = sum(1 for p in aug_picked if i >= p)
        new["augments"], new["augment_tiers"] = aug_names[:held], aug_tiers[:held]
        if new["augments"] != (row.get("augments") or []):
            filled.append("augments")
        for k in SCALARS:
            new[k] = final[k][i]
            if final[k][i] is not None and final[k][i] != raw[k][i]:
                filled.append(k)
        new["filled"] = filled
        cleaned.append(new)
    return cleaned


def quality_report(rows: list[dict], cleaned: list[dict]) -> dict:
    """Per-field read rate and correction counts for one game."""
    n = len(rows)
    with_bar = [r for r in rows if r.get("shop_visible")]
    report = {"frames": n, "bottom_bar_visible": len(with_bar), "fields": {}}
    by_frame = {r["frame"]: r for r in rows}
    for k in SCALARS:
        # stage and hp are readable whenever the stage bar is up; the rest need the bottom bar
        base = rows if k in ("stage", "round_num", "hp") else with_bar
        read = sum(1 for r in base if r.get(k) is not None)
        changed = sum(1 for c in cleaned
                      if by_frame[c["frame"]].get(k) is not None and c[k] != by_frame[c["frame"]][k])
        report["fields"][k] = {
            "read_rate": round(read / len(base), 3) if base else None,
            "misreads_corrected": changed,
        }
    ordered = sorted(rows, key=lambda r: r["frame"])
    _, report["units"] = clean_units(ordered, [c["level"] for c in cleaned],
                                     load_game_data(), [(c["stage"], c["round_num"]) for c in cleaned],
                                     _gold_readings([r.get("gold") for r in ordered]),
                                     [c.get("augments") or [] for c in cleaned])
    first, last = cleaned[0], cleaned[-1]
    report["first"] = {k: first[k] for k in ("stage", "round_num", "hp", "level")}
    report["last"] = {k: last[k] for k in ("stage", "round_num", "hp", "level")}
    return report
