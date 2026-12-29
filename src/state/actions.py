"""
The player's actions, step by step, from the cleaned states (Hamza, 2026-11-30):
(state frame, action) pairs for the gameplay model. Carousel picks
are out of scope for now.

  buy        a champion from the shop (slot when the shop showed it)
  sell       a unit (champion, star, where it stood, gold back)
  reroll     the shop
  buy_xp     4 XP for 4 gold (level reached)
  to_board / to_bench / move_board / move_bench   a unit moved (from, to; swaps marked)
  equip / unequip / combine / use_item   items onto and off units, two components made one in the column,
             consumables used (src/state/equips.py)
  pick_item / pick_augment   an item off an anvil, an augment, with everything that was offered (src/state/picks.py)
  gain       a unit that came for free (loot, augment, trait); not his choice
  star_up    copies combined into a higher star; follows a buy, not an action itself. A bought
             copy that merged has "into" (the star-up's spot) instead of "to" (Hamza 2026-12-04:
             it never stands anywhere; with copies on the board the merged unit stands there)
  buy_special  a shop card that isn't a champion (Set 18: Wisps, e.g. Bronze Spoon 3g = 4 XP,
             All Twos 1g = a shop of 2-costs); not read by name: the slot reads empty, gold drops,
             the slot refills with a champion (cost = the gold drop; "xp": 4 when XP rose with it)
  income     gold from no action of his (round-win gold, orbs, augments, traits), within a round
  vanished   a unit gone from the readings with no gold back: not sold (misread, hidden)
  reread     a champion read as another at the same spot, no gold to show a sale and buy (not an action)

How:
 1. Units: each row's board + bench as a set of (champion, star, position).
    A row's set counts only when the next row shows the same ("settled"):
    a unit held in the hand or a one-row misread doesn't make actions.
    Consecutive settled sets are compared: same champion and star at the same
    spot = unchanged; the rest of each champion+star is matched old -> new
    spot with the fewest, shortest moves; left over = vanished / appeared.
    An appeared unit of a higher star absorbs vanished lower-star copies
    (weights 1 / 3 / 9 one-star copies): what it needs beyond them was bought;
    a vanished unit no higher star absorbed was sold. Bought copies go first to the new
    one-star units that appeared; the rest merged into the star-up.
    A change whose window spans frames where units aren't read (a fight, scouting) is
    matched to the shop's purchases inside it: the purchase dates the buy (Hamza 2026-12-04:
    he bought two Gromps mid-fight and the 2-star showed at the next planning frame; it was
    counted from the shop and again from the units), and a star-up all of whose buys the shop
    dated is dated at the last of them.
 2. Gold check: between two gold readings of the same round where the units
    are settled, the gold change must be
        sells - buys - 2 x rerolls - 4 x XP buys
    with the XP buys from the XP gained (no XP arrives mid-round) and at least
    one reroll exactly when the shop was replaced. If it doesn't close, a
    bought unit may have come for free (gain), or a vanished one may not have
    been sold (misread); the fewest such changes that close it are taken.
    Stretches that close are "confirmed"; ones that can't be checked (gold,
    XP or shop unread, or spanning two rounds) keep their unit actions
    unconfirmed; ones that can't be closed are "unexplained".
 3. The state frame of an action is the last row before its result showed
    (the input the model gets); frame is the first row showing it.
 4. What the gold alone can't settle is settled by other evidence where there is some ("linked"): a unit's own
    price coming in as it leaves, the sell panel's and the cards' printed prices, the round income by the
    game's rules (src/state/economy.py), the carousel round (x-4), champions the shop never offered.
    The trait panel is a witness for units going onto or off the board (trait_witness, `traits` on the action).
    proven() is the strict count: no assumed income, no sale without a name.
"""

from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.state.economy import STUDY, WIN_GOLD, is_fight, is_next, is_pve, round_income, round_xp, win_rows, xp_cost
from src.state.equips import equip_actions
from src.state.ledger import balance
from src.state.picks import pick_actions
from src.state.events import purchases, read_shops
from src.state.trait_fit import fitter
from src.state.units import sell_panel

REROLL_COST, XP_COST, XP_PER_BUY = 2, 4, 4
WEIGHT = {1: 1, 2: 3, 3: 9, 4: 27}
NOT_UNITS = {"_unknown", "_none", "_wrong_frame"}
MAX_FIX = 2                    # most buys turned gains / sells dropped to close a stretch
MAX_EXTEND = 6                 # a stretch that does not close may run over this many more gold readings
LAG_S = 8                      # ... within this many seconds (2026-12-04: 4 s / 4 readings -> 8 s / 6: the counter
                               # can lag a buy 4 s+ mid-fight; unexplained stretches 527 -> 448 on 79 games,
                               # confirmed buys +73, sells +72, while rerolls, gains and "vanished" fell)
MAX_ROLLS_PER_TURN = 3         # rerolls per shop change seen (fast rolling: several between two frames)
SEEN_TWICE = 4                 # half seconds between a purchase's gold and its card leaving the shop
MAX_GOLD = 300                 # gold above this is a misread (digits from beside the number)
SPIKE = 15                     # a gold reading this far from both neighbours that agree with each other


def sell_value(cost: int, star: int) -> int:
    """
    Gold back for a unit: full cost at 1 star; 2 and 3 stars one less than their copies'
    cost, except 1-costs (full). By cost 1-5: 1 star 1/2/3/4/5, 2 stars 3/5/8/11/14,
    3 stars 9/17/26/35/44. Public (wiki.leagueoflegends.com/en-us/TFT:Gold, the fandom TFT
    champion page) and checked on footage 2026-12-01: the game's own "Sell for Ng" panel,
    read on 345 drags of known units in the 11 re-read VODs, gave these prices for every
    cost/star seen (1-5 cost 1-2 stars, 1-3 cost 3 stars; 2-cost 2 stars and 5-costs only
    1-2 readings each; 4-5 cost 3 stars never seen).
    """
    n = WEIGHT.get(star or 1, 1)
    return cost * n - (1 if n > 1 and cost > 1 else 0)


USUAL_PRICES = {sell_value(cost, star) for cost in range(1, 6) for star in (1, 2, 3)}


def _pos(u: dict) -> tuple:
    return ("h", int(u["hex"][0]), int(u["hex"][1])) if u.get("hex") is not None else ("s", int(u["slot"]))


def _not_units(game) -> set:
    skip = NOT_UNITS | set(game.extra_units)
    try:
        from src.vision.bench import BENCH_OBJECTS
        skip |= set(BENCH_OBJECTS)
    except Exception:
        pass
    return skip


def _snapshot(row: dict, skip: set) -> tuple:
    out = []
    for u in (row.get("board") or []) + (row.get("bench") or []):
        name = u.get("name")
        if not name or name in skip or u.get("temporary"):
            continue
        out.append((name, int(u.get("star") or 1), _pos(u)))
    return tuple(sorted(out))


def _dist(a: tuple, b: tuple) -> float:
    if a[0] != b[0]:
        return 5.0
    if a[0] == "s":
        return abs(a[1] - b[1])
    return abs(a[1] - b[1]) + abs(a[2] - b[2])


def diff_units(a: tuple, b: tuple) -> tuple[list, list, list]:
    """(moves [(name, star, from, to)], vanished [(name, star, pos)], appeared [...]) from set a to set b."""
    ca, cb = Counter(a), Counter(b)
    va, vb = list((ca - cb).elements()), list((cb - ca).elements())
    moves, vanished, appeared = [], [], []
    keys = {(n, s) for n, s, _ in va} | {(n, s) for n, s, _ in vb}
    for key in sorted(keys):
        old = [p for n, s, p in va if (n, s) == key]
        new = [p for n, s, p in vb if (n, s) == key]
        if old and new:
            cost = np.array([[_dist(o, q) for q in new] for o in old])
            r, c = linear_sum_assignment(cost)
            pairs = list(zip(r, c))
            moves += [(key[0], key[1], old[i], new[j]) for i, j in pairs]
            used_o, used_n = {i for i, _ in pairs}, {j for _, j in pairs}
            vanished += [(key[0], key[1], old[i]) for i in range(len(old)) if i not in used_o]
            appeared += [(key[0], key[1], new[j]) for j in range(len(new)) if j not in used_n]
        else:
            vanished += [(key[0], key[1], p) for p in old]
            appeared += [(key[0], key[1], p) for p in new]
    return moves, vanished, appeared


SELL_FROM_LAST_SEEN = True     # 79 games: confirmed sells 2,705 -> 2,760, unconfirmed 920 -> 850 (with every
                               # cleaned sighting, filled-in ones too: 2,206, mid-fight sales misdated)


def _stands(row: dict, name: str, pos: list) -> bool:
    """The cleaned row shows this champion at this spot as read there (not filled in or carried by cleaning)."""
    us = ([u for u in row.get("board") or [] if list(u.get("hex") or []) == [pos[1], pos[2]]] if pos[0] == "h"
          else [u for u in row.get("bench") or [] if u.get("slot") == pos[1]])
    return any(u.get("name") == name and not u.get("filled") and not u.get("carried") for u in us)


def _move_kind(a: tuple, b: tuple) -> str:
    return {("s", "h"): "to_board", ("h", "s"): "to_bench", ("h", "h"): "move_board",
            ("s", "s"): "move_bench"}[(a[0], b[0])]


def _first_shown(e: dict, snaps: list, between: list[int], settled: int) -> int:
    """
    The first of the rows `between` two settled sets from which on every row shows what this unit event did: other units may
    still have been moving when it was over. The settled row when none does.
    """
    def there(i: int) -> bool:
        if e["kind"] in ("buy", "gain", "sell", "vanished"):
            return sum(WEIGHT.get(s, 1) for n, s, _ in snaps[i] if n == e["name"]) == want
        # another copy may stand where this one goes: the move is over once its old spot is free
        return bool(e.get("to") and e.get("star")) and (e["name"], e["star"], tuple(e["to"])) in snaps[i] and not (
            e.get("from") and (e["name"], e["star"], tuple(e["from"])) in snaps[i])
    want = sum(WEIGHT.get(s, 1) for n, s, _ in snaps[settled] if n == e["name"])
    first = settled
    for i in reversed(between):
        if not there(i):
            break
        first = i
    return first


def _xp_table(rows: list[dict]) -> dict[int, int]:
    """XP needed per level, as read (most common reading)."""
    seen = defaultdict(Counter)
    for r in rows:
        if r.get("level") and r.get("xp_needed"):
            seen[int(r["level"])][int(r["xp_needed"])] += 1
    return {lv: c.most_common(1)[0][0] for lv, c in seen.items()}


def _xp_gain(a: dict, b: dict, need: dict) -> int | None:
    la, lb, xa, xb = a.get("level"), b.get("level"), a.get("xp_current"), b.get("xp_current")
    if la is None or lb is None:
        return None
    la, lb = int(la), int(lb)
    if lb < la or lb - la > 3:
        return None
    if la == lb:
        if la >= 10:
            return 0
        return None if xa is None or xb is None else int(xb - xa)
    if xa is None or xb is None and lb < 10:
        return None
    gain = need.get(la, 0) - int(xa) + (int(xb) if xb is not None else 0)
    for lv in range(la + 1, lb):
        if lv not in need:
            return None
        gain += need[lv]
    return gain if need.get(la) else None


CARD_LOOK = 4                    # rows after a unit shows up within which the shop must be readable (card_stayed)
UNIT_LATE = 8                    # frames (4 s): a bought unit shows up at most this long after its card left the shop
SPECIAL_MAX_COST = 10            # the dearest special card seen (Set 18's Three Me)
SPECIAL_MAX_SPENT = 15           # ... and the most spent through one (Curio Cart opens a store, items up to 15 gold)
SPECIAL_SLOT = 4                 # the shop slot they are sold in, the last one (26 games: it fills by itself 442 times,
                                 # each other slot ~30, the cursor covering a card)
SPECIAL_LOOK = 12                # frames (6 s) back from the slot's refill to its gold drop


def wisps_bought(rows: list[dict], shops: list, gold: list, need: dict, bought: tuple = ()) -> list[dict]:
    """
    special_cards where the slots' kinds are read (shop_kinds): a Wisp's card with a price turned into a
    champion's or an empty slot while the other cards stayed. It cost what the card said; dated by the gold
    fall that leaves that much after the champions bought there, else by the first fall, else by the card's going.
    """
    out, card = [], None                                     # card: (last row it showed its price, slot, price)
    for i, r in enumerate(rows):
        kinds, sh = r.get("shop_kinds"), shops[i]
        if not kinds or sh is None:
            continue
        k = SPECIAL_SLOT
        if card is not None:
            was = shops[card[0]]
            if any(x and sh[q] and x != sh[q] or (sh[q] and not x) for q, x in enumerate(was) if q != k):
                card = None                                  # another shop
        if kinds[k] == "special":
            price = (r.get("shop_prices") or [None] * 5)[k]
            if price is not None:
                card = (i, k, price)
        elif card is not None and kinds[k] in ("champion", "empty"):
            i0, _, price = card
            near = [j for j in range(i0, len(rows)) if rows[j]["frame"] <= r["frame"] + SPECIAL_LOOK and gold[j] is not None]
            falls = [(y, gold[x] - gold[y] - sum(c for q, c in bought if x < q <= y)) for x, y in zip(near, near[1:])]
            j = next((y for y, g in falls if g == price), next((y for y, g in falls if g > 0 and y <= i), None))
            if j is None and not r.get("planning"):
                card = None                                  # unsold Wisps leave when the fight starts
                continue
            j = i if j is None else j
            xp = _xp_gain(rows[i0], rows[max(i, j)], need)
            out.append({"row": j, "slot": k, "cost": price, "xp": xp if xp == XP_PER_BUY and price != XP_COST else 0})
            card = None
    return out


def special_cards(rows: list[dict], shops: list, gold: list, need: dict, bought: tuple = ()) -> list[dict]:
    """
    Non-champion shop cards bought (Set 18's Wisps; Hamza 2026-12-04: a generic rule, not read by
    name, since the next set has none). The shop reader knows only champion names, so such a card
    reads as an empty slot; bought, gold drops and the slot refills with a champion while the other
    cards stay (ZXj0GIXDaV0/game_08 40216: Petrified Dummy 2g, gold 4 -> 2, then Caitlyn). The gold
    drop is the last steady-gold fall within SPECIAL_LOOK frames before the refill that champions bought
    there (bought: (row, cost) of events.purchases) don't account for: the card cost the rest of it
    (4U1ElMhf6m8/game_04 18653: 7 gold for Aphelios and a 3g card). The other cards and XP are unchanged
    across it (not a reroll or an XP buy); XP rising by exactly 4 with a price other than 4 is a card
    that gives XP (Bronze Spoon).
    [{"row", "slot", "cost", "xp"}]
    """
    if any(r.get("shop_kinds") for r in rows):
        return wisps_bought(rows, shops, gold, need, bought)
    out, used = [], set()
    k = SPECIAL_SLOT
    others = [q for q in range(5) if q != k]
    seen = [i for i in range(len(rows)) if shops[i] is not None]
    for i0, i1 in zip(seen, seen[1:]):
        a, b = shops[i0], shops[i1]
        both = [q for q in others if a[q] and b[q]]
        if a[k] is not None or not b[k] or not both or any(a[q] != b[q] for q in both):
            continue
        f1 = rows[i1]["frame"]
        back = [j for j in range(i1, -1, -1) if f1 - rows[j]["frame"] <= SPECIAL_LOOK and gold[j] is not None]
        # gold falls going back from the refill, less the champions bought there; one that is all
        # champions is not the card's (SZZrxLQq_gI/game_01 7845: a 2g Wisp, then Alune for 5g just as
        # the slot refilled)
        falls = ((j, jp, gold[jp] - gold[j] - sum(c for q, c in bought if jp < q <= j))
                 for j, jp in zip(back, back[1:]) if gold[jp] > gold[j])
        j, jp, c = next(((j, jp, c) for j, jp, c in falls if c > 0), (None, None, 0))
        if j is None or j in used or c > SPECIAL_MAX_COST:
            continue
        between = [shops[q] for q in range(jp, i1 + 1) if shops[q] is not None]
        if any(sh[k] is not None for sh in between[:-1]) or any(
                sh[q] != b[q] for sh in between for q in others if sh[q] and b[q]):
            continue
        xp = _xp_gain(rows[jp], rows[j], need)
        if xp and (xp != XP_PER_BUY or c == XP_COST):
            continue                                             # XP bought, not a card
        used.add(j)
        out.append({"row": j, "slot": k, "cost": c, "xp": xp or 0})
    return out


def slot_memory(rows: list[dict], shops: list) -> list:
    """Per row, the card each slot of the shop standing there last showed (None where the shop isn't readable)."""
    out, held, rnd = [None] * len(shops), None, None
    for i, sh in enumerate(shops):
        if sh is None:
            continue
        now = _round(rows[i])
        if held is None or (now is not None and rnd is not None and now != rnd) or _rerolled(held, sh):
            held = list(sh)
        else:
            held = [y or x for x, y in zip(held, sh)]
        rnd = now or rnd
        out[i] = held
    return out


def special_gone(shops: list, a: int, b: int, game) -> tuple[str | None, int] | None:
    """
    Whether the last slot may have lost a special card between rows a and b, the other cards staying: (the
    champion its name was read as or None, that champion's cost). It must have read as empty since the shop
    came (a champion's slot stays empty once bought), or as a champion now gone: special cards' names can read
    as one ("Tremors" as Teemo, "Resistant" as Tristana, "Revenge" as Rengar), at another price.
    """
    k = SPECIAL_SLOT
    x, y = shops[a], shops[b]
    if x is None or y is None or (x[k] and x[k] == y[k]):
        return None
    both = [q for q in range(5) if q != k and x[q] and y[q]]
    if not both or any(x[q] != y[q] for q in both):
        return None
    if x[k]:
        return x[k], game.cost(x[k])
    for i in range(a - 1, -1, -1):
        if shops[i] is None:
            continue
        if _rerolled(shops[i], x) or not any(p and p == q for p, q in zip(shops[i], x)):
            break
        if shops[i][k]:
            return None
    return None, 0


def card_left(shops: list, name: str, a: int, b: int) -> tuple[int, int] | None:
    """
    (row, slot) where a card of this champion left the standing shop between rows a and b and did not come
    back while that shop stood; None when there is none. For a unit that arrived in the same rows: the two
    together are a purchase whatever the gold reads (4U1ElMhf6m8/game_04 17330: the win's gold came at the
    same moment). A shop bought empty can't be told from the sell panel: no answer then.
    """
    seen = [i for i, s in enumerate(shops) if s is not None and i <= b]
    first = max((q for q, i in enumerate(seen) if i <= a), default=0)
    for i, j in zip(seen[first:], seen[first + 1:]):
        for k in range(5):
            if shops[i][k] != name or shops[j][k] is not None:
                continue
            if any(x and y and x != y for x, y in zip(shops[i], shops[j])):
                continue                                       # another shop
            for s in (s for s in shops[j + 1:] if s is not None):
                if any(x and y and x != y for x, y in zip(shops[j], s)):
                    return j, k
                if s[k] is not None:
                    if k == SPECIAL_SLOT and s[k] != name:
                        return j, k
                    break
            else:
                return j, k
    return None


def card_stayed(shops: list, name: str, a: int, b: int) -> bool:
    """
    Whether the shop shows that no card of this champion was bought between rows a and b: one shop
    throughout, and every slot it was last seen in still shows it. False when that can't be told: a slot
    empty all along may have been covered (the cursor), except the last one (special cards read as empty).
    """
    start = next((i for i in range(a, -1, -1) if shops[i] is not None), None)
    end = next((i for i in range(b, min(len(shops), b + CARD_LOOK)) if shops[i] is not None), None)
    if start is None or end is None:
        return False
    card = list(shops[end])                                  # what each slot held, last seen, going back in time
    for i in range(end, -1, -1):
        sh = shops[i]
        if sh is None:
            continue
        changed = sum(1 for x, y in zip(sh, card) if x and y and x != y)
        if changed:                                          # an older shop (or the special card's slot refilled)
            if i >= start or changed > 1:
                break
            continue
        card = [y or x for x, y in zip(sh, card)]
    if any(_rerolled(shops[i], shops[end]) for i in range(start, end) if shops[i] is not None):
        return False
    now = shops[end]
    return all((c is not None or k == SPECIAL_SLOT) and (c != name or now[k] == name) for k, c in enumerate(card))


def card_star(rows: list[dict], shops: list, row: int, slot: int, cost: int) -> int | None:
    """
    The star level of the card that left this slot at `row`, by the price it showed: a champion's cost is one
    copy, three times that a 2-star card. None when no price was read or it is neither (a misread).
    """
    name = None
    for i in range(row - 1, -1, -1):
        if shops[i] is None:
            continue
        if name is None:
            name = shops[i][slot]
        if name is None or shops[i][slot] != name or rows[row]["frame"] - rows[i]["frame"] > PRICE_LOOK:
            return None
        price = (rows[i].get("shop_prices") or [None] * 5)[slot]
        if price in (cost, WEIGHT[2] * cost):
            return 1 if price == cost else 2
    return None


def carousel(row: dict) -> bool:
    """A frame of a carousel round: x-4 from stage 2 on."""
    return (row.get("stage") or 0) >= 2 and row.get("round_num") == 4


def never_offered(rows: list[dict], shops: list, name: str, a: int, b: int) -> bool:
    """
    Whether the shop, its slots read all along from row a to row b, shows that no card of this champion can
    have been bought: none was there, or each one stayed. False when a shop holding one was replaced, or
    another shop came within a time it was out of view for longer than SHOP_GAP. The carousel's round (x-4) doesn't
    count: the shop is closed and he picks a unit there.
    """
    def open_time(i: int, j: int) -> int:
        """Frames from row i to row j, without those of a carousel."""
        return sum(rows[q + 1]["frame"] - rows[q]["frame"] for q in range(i, j) if not carousel(rows[q]) and not carousel(rows[q + 1]))

    start = next((i for i in range(a, -1, -1) if shops[i] is not None), None)
    if start is None:
        return False
    seen = [i for i in range(start, b + 1) if shops[i] is not None]
    if not all(rows[i].get("shop_kinds") for i in seen):
        return False
    for i, j in zip(seen, seen[1:]):
        if shops[i].count(name) > shops[j].count(name):
            return False
        stands = all(x == y for x, y in zip(shops[i], shops[j]) if x and y) and any(x and x == y for x, y in zip(shops[i], shops[j]))
        if not stands and open_time(i, j) > SHOP_GAP:
            return False
    if name in shops[seen[-1]] and rows[b]["frame"] - rows[seen[-1]]["frame"] > SHOP_GAP:
        return False                                         # may have been bought as the shop closed
    return open_time(seen[-1], b) <= SHOP_GAP


def steady_gold(rows: list[dict]) -> list[int | None]:
    """Gold per row where it can be trusted: read with the shop bar, plausible, not a one-row spike."""
    g = [int(r["gold"]) if r.get("gold") is not None and r.get("shop_visible") and 0 <= r["gold"] <= MAX_GOLD
         else None for r in rows]
    read = [i for i, v in enumerate(g) if v is not None]
    out = list(g)
    for k in range(1, len(read) - 1):
        a, i, b = g[read[k - 1]], g[read[k]], g[read[k + 1]]
        if abs(i - a) >= SPIKE and abs(i - b) >= SPIKE and abs(a - b) < SPIKE:
            out[read[k]] = None
    return out


def _round(r: dict):
    s, n = r.get("stage"), r.get("round_num")
    return None if s is None or n is None else (int(s), int(n))


def _rerolled(a: list | None, b: list | None) -> bool | None:
    """
    True when shop b is a new shop, None if either is unread: 2+ cards changed into other cards, or
    one did and 3+ cards are new counting the empty slots that filled (kLX5YxRApcc/game_01 10172:
    three cards bought, then a reroll). Filled slots alone are not enough: a covered shop coming back.
    """
    if a is None or b is None:
        return None
    changed = sum(1 for x, y in zip(a, b) if x and y and x != y)
    return changed >= 2 or (changed == 1 and sum(1 for x, y in zip(a, b) if y and x != y) >= 3)


ANIMATE_EVERY = 4              # frames (2 s) between the shops the Wisp "Animate Shop" brings
ANIMATE_SHOPS = 9              # how many it brings (18 s)
ANIMATE_LEAST = 4              # this many on the beat, two thirds with no gold gone (he may buy cards), show it at work


def unasked_shops(rows: list[dict], shops: list, gold: list, button: list) -> set[int]:
    """
    Rows with a new shop the player did not roll for (Set 18's Wisps): one of a run on Animate Shop's beat
    ("for 18 seconds, your shop rerolls for free every 2 seconds"), or one that cost nothing while the reroll
    button shows the same count before and after ("All Fives", "Flash Fire": the shop is swapped).
    """
    seen = [i for i, s in enumerate(shops) if s is not None]
    turns = [(i, j) for i, j in zip(seen, seen[1:])
             if _round(rows[i]) == _round(rows[j]) and _rerolled(shops[i], shops[j])]
    read = [i for i, g in enumerate(gold) if g is not None]
    out = set()

    def still(i, j):
        return gold[i] is not None and gold[j] is not None and gold[j] >= gold[i]

    for i, j in turns:                                  # nothing paid now nor at the next reading, no free one used
        k = next((q for q in read if q > j), None)
        if (button[i] is not None and button[i] == button[j] and k is not None and gold[i] is not None
                and gold[i] == gold[j] == gold[k] and _round(rows[k]) == _round(rows[j])):
            out.add(j)
    for q, (i0, j0) in enumerate(turns):
        beats, start = {}, rows[j0]["frame"]
        for i, j in turns[q:]:
            m = (rows[j]["frame"] - start) // ANIMATE_EVERY         # the last beat up to j, if i was before it
            if m >= ANIMATE_SHOPS:
                break
            if start + m * ANIMATE_EVERY > rows[i]["frame"] or (i, j) == (i0, j0):
                beats[m] = (i, j)
        if (len(beats) >= ANIMATE_LEAST and len(beats) >= max(beats) and 3 * sum(still(*t) for t in beats.values()) >= 2 * len(beats)
                and not any(button[i] is not None and button[j] is not None and button[j] < button[i] for i, j in beats.values())):
            out |= {j for _, j in beats.values()}
    return out


LEDGER = True                  # balance each champion's copies at the end (ledger.py)
FIGHT_BENCH = True             # use the bench read by slot during fights (fight_snaps)
MOVES = ("move_board", "move_bench", "to_board", "to_bench")
CARRY = 20                     # frames (10 s): how long a unit may hang from the cursor before it is sold
PRICE_LOOK = 120               # frames (60 s): how far back a bought card's printed price is looked for
SHOP_GAP = 12                  # frames (6 s): a shop out of view longer than this may have been another one meanwhile
GOLD_FIRST = 2                 # frames a sold unit can still be read on the bench after its gold came in
PANEL_LOOK = 8                 # frames (4 s) after the sell panel within which its price must come in
LEFT_LOOK = 8                  # frames (4 s) either side of a gold rise searched for the unit leaving the bench
SALES_AT_ONCE = 4              # most units sold between two gold readings of a fight
STARS = (1, 2, 3, 4)
STAR_DIP_ROWS = 20             # a star reading lower than before for longer than twice this many rows, to the end of
                               # the unit's stay, is taken as real
BENCHED_AT_START = 6             # frames (3 s) after the last planning frame within which a board unit now read on the
                                 # bench was put there before the fight
HIDDEN_S = 4                   # a unit out of view at most this long and back at its spot never left


def fill_hidden(snaps: list, rows: list[dict], shops: list) -> int:
    """
    A unit gone from its spot and back there within HIDDEN_S, with none of its cards leaving the shop meanwhile,
    was hidden (a shop card's tooltip covers half the bench: ZXj0GIXDaV0/game_09 42935, Alistar and
    Ezreal "sold" and "bought back" in a second), not sold: put it back in the sets in between.
    Not when a copy stood elsewhere meanwhile (moved there and back) or another unit took the spot.
    Changes snaps in place; returns how many were put back.
    """
    ok = [i for i, s in enumerate(snaps) if s is not None]
    count = 0
    for k, i in enumerate(ok[:-1]):
        for u in set(snaps[i]) - set(snaps[ok[k + 1]]):
            gap = []
            for j in ok[k + 1:]:
                if rows[j]["frame"] - rows[i]["frame"] > 2 * HIDDEN_S:
                    gap = []
                    break
                if u in snaps[j]:
                    break
                gap.append(j)
            else:
                gap = []
            cards = [sum(1 for c in shops[q] if c == u[0]) for q in range(i, j + 1) if shops[q] is not None]
            if not gap or any(b < a for a, b in zip(cards, cards[1:])):
                continue
            others = sum(1 for x in snaps[i] if x[0] == u[0]) - 1
            if any(x[2] == u[2] for q in gap for x in snaps[q]) or any(
                    sum(1 for x in snaps[q] if x[0] == u[0]) > others for q in gap):
                continue
            for q in gap:
                snaps[q] = tuple(sorted(snaps[q] + (u,)))
            count += 1
    return count


def fill_unread(snaps: list, rows: list[dict]) -> int:
    """
    A unit whose spot reads _unknown for a while and shows it again after never left: an effect or a panel
    covered it (kLX5YxRApcc/game_02 15498-15514: Draven "sold" and "bought back" as a reroll brought his
    card). Changes snaps in place; returns how many were put back.
    """
    ok, count = [i for i, s in enumerate(snaps) if s is not None], 0
    unread = {i: {_pos(u) for u in (rows[i].get("board") or []) + (rows[i].get("bench") or [])
                  if u.get("name") == "_unknown" and (u.get("hex") is not None or u.get("slot") is not None)}
              for i in ok}
    for k, i in enumerate(ok[:-1]):
        for u in snaps[i]:
            gap = []
            for j in ok[k + 1:]:
                if u[2] not in unread[j] or any(x[2] == u[2] for x in snaps[j]):
                    break
                gap.append(j)
            else:
                continue
            others = sum(x[0] == u[0] for x in snaps[i]) - 1
            if gap and u in snaps[j] and all(sum(x[0] == u[0] for x in snaps[q]) <= others for q in gap):
                for q in gap:
                    snaps[q] = tuple(sorted(snaps[q] + (u,)))
                count += 1
    return count


def drop_doubles(snaps: list, rows: list[dict], shops: list) -> list[dict]:
    """
    A unit pushed about is read at one spot while the cleaning still fills it in at the other: one copy more for a moment,
    never read together with the rest, none of its cards gone, and as many as before within PHANTOM. In between it stands
    where it stood. So does a unit already gone that the cleaning carries on for a moment (LTMieHzCBSw/game_04 24849: Ekko and
    Taric sold, on the board once more, gone). Changes snaps in place; returns what was drawn as phantoms (as `phantoms` does).
    """
    ok, ghosts = [i for i, s in enumerate(snaps) if s is not None], []
    filled = {i: {(u["name"], int(u.get("star") or 1), _pos(u)) for u in (rows[i].get("board") or []) + (rows[i].get("bench") or [])
                  if u.get("filled") or u.get("carried")}
              for i in ok}
    at = lambda i, key: {x for x in snaps[i] if x[:2] == key}
    read = lambda r, key: sum((u.get("name"), int(u.get("star") or 1)) == key and not u.get("filled") and not u.get("carried")
                              for u in (r.get("board") or []) + (r.get("bench") or []))
    for k in range(1, len(ok)):
        for key in sorted({x[:2] for x in filled[ok[k]]}):
            had = at(ok[k - 1], key)
            if len(at(ok[k], key)) <= len(had):
                continue
            run = []
            for i in ok[k:]:
                if len(at(i, key)) <= len(had) or rows[i]["frame"] - rows[ok[k]]["frame"] > PHANTOM:
                    break
                run.append(i)
            between = [read(r, key) for r in rows[ok[k - 1] + 1:i] if r.get("home_board")]       # in his hand too, over the sell panel
            if len(at(i, key)) != len(had) or max(between, default=0) > len(had):
                continue
            cards = [sum(c == key[0] for c in shops[q]) for q in range(ok[k - 1], i + 1) if shops[q] is not None]
            if any(b < a for a, b in zip(cards, cards[1:])):
                continue
            after = at(i, key)
            for q, nxt in zip(run, run[1:] + [i]):
                over = sorted(at(q, key) & filled[q], key=lambda x: (x in after, x in had))[:len(at(q, key)) - len(had)]
                for x in over:
                    last = next((g for g in ghosts if g["name"] == key[0] and g["from"] == list(x[2]) and g["until"] == rows[q]["frame"]), None)
                    if last:
                        last["until"] = rows[nxt]["frame"]
                    else:
                        ghosts.append({"kind": "phantom", "name": key[0], "star": key[1], "from": list(x[2]), "state_frame": rows[ok[ok.index(q) - 1]]["frame"],
                                       "frame": rows[q]["frame"], "until": rows[nxt]["frame"], "confirmed": False, "stretch": None, "check": "phantom"})
                rest = [x for x in snaps[q] if x[:2] != key]
                free = not {x[2] for x in had} & {x[2] for x in rest}
                snaps[q] = tuple(sorted(rest + list(had if free else at(q, key) - set(over))))
    return ghosts


def drop_merged(snaps: list, rows: list[dict], shops: list) -> list[dict]:
    """
    Three copies become one: when a champion's star goes up, a lower copy the cleaning still fills in at its old spot, never read
    after that picture and gone within PHANTOM, went into it (11q1c-qgT18/game_02 12472.5: Zac drawn for 2 s more, a second Zac
    "bought" and "sold"). It stays when the copies he had and the cards that left the shop are enough for the new star and it.
    Changes snaps in place; returns what was drawn as phantoms (as `phantoms` does).
    """
    ok, ghosts = [i for i, s in enumerate(snaps) if s is not None], []
    units = lambda r: (r.get("board") or []) + (r.get("bench") or [])
    drawn = lambda i, x: any((u.get("name"), int(u.get("star") or 1), _pos(u)) == x and (u.get("filled") or u.get("carried")) for u in units(rows[i]))
    for k in range(1, len(ok)):
        a, b = snaps[ok[k - 1]], snaps[ok[k]]
        for name, star in sorted({x[:2] for x in b if x[1] > 1}):
            if sum(x[:2] == (name, star) for x in b) <= sum(x[:2] == (name, star) for x in a):
                continue
            run, gone = {}, None                                                  # lower copy -> the rows it is still drawn on
            for x in (x for x in b if x[0] == name and x[1] < star and x in a):
                on, gone = [], None
                for q in ok[k:]:
                    if x not in snaps[q]:
                        gone = q
                        break
                    if rows[q]["frame"] - rows[ok[k]]["frame"] > PHANTOM or q != ok[k] and not drawn(q, x):
                        break
                    on.append(q)
                if gone is not None and (len(on) > 1 or drawn(ok[k], x)):
                    run[x] = (on, gone)
            if not run:
                continue
            end = max(g for _, g in run.values())
            cards = [sum(c == name for c in shops[q]) for q in range(ok[k - 1], end + 1) if shops[q] is not None]
            had = sum(WEIGHT.get(x[1], 1) for x in a if x[0] == name) + sum(max(0, p - q) for p, q in zip(cards, cards[1:]))
            if had >= sum(WEIGHT.get(x[1], 1) for x in b if x[0] == name):
                continue
            for x, (on, gone) in run.items():
                ghosts.append({"kind": "phantom", "name": name, "star": x[1], "from": list(x[2]), "state_frame": rows[ok[k - 1]]["frame"],
                               "frame": rows[ok[k]]["frame"], "until": rows[gone]["frame"], "confirmed": False, "stretch": None, "check": "phantom"})
                for q in on:
                    snaps[q] = tuple(y for y in snaps[q] if y != x)
    return ghosts


def _without(rows: list[dict], ghosts: list[dict]) -> list[dict]:
    """The rows without the units drawn there that weren't (drop_doubles): nor were their items."""
    out = list(rows)
    for g in ghosts:
        for i, r in enumerate(out):
            if g["frame"] <= r["frame"] < g["until"]:
                out[i] = {**r, **{k: [u for u in r.get(k) or [] if (u.get("name"), list(_pos(u))) != (g["name"], g["from"])] for k in ("board", "bench")}}
    return out


def fill_misread(snaps: list, rows: list[dict], shops: list) -> int:
    """
    A unit whose spot shows another name and, within HIDDEN_S, itself again never left: an effect or a tooltip over it was read
    as a champion (v2961688740/game_07 32708: Akali as Mel, then Kennen, then Akali: "sold", and "bought back" without a card).
    Not when a copy of it stood elsewhere meanwhile (moved there and back), or a card of either left the shop. What was read over it
    goes; missing from its own old spot, it is put back there. Changes snaps in place; returns how many were put back.
    """
    ok, count = [i for i, s in enumerate(snaps) if s is not None], 0
    held = lambda i, name: sum(x[0] == name for x in snaps[i])
    for k, i in enumerate(ok[:-1]):
        for u in snaps[i]:
            gap, back = [], False
            for j in ok[k + 1:]:
                if rows[j]["frame"] - rows[i]["frame"] > 2 * HIDDEN_S:
                    break
                if u in snaps[j]:
                    back = True
                    break
                gap.append(j)
            if not back or not any(x[2] == u[2] for q in gap for x in snaps[q]) or any(held(q, u[0]) >= held(i, u[0]) for q in gap):
                continue
            over = {u[0]} | {x[0] for q in gap for x in snaps[q] if x[2] == u[2]}
            cards = [[sum(c == name for c in shops[q]) for q in range(i, j + 1) if shops[q] is not None] for name in over]
            if any(b < a for n in cards for a, b in zip(n, n[1:])):
                continue
            for q in gap:
                over = [x for x in snaps[q] if x[2] == u[2]]
                units = [x for x in snaps[q] if x[2] != u[2]] + [u]
                for x in over:
                    there = {y[2] for y in units}
                    old = [y for y in snaps[i] if y[0] == x[0] and y[2] not in there]
                    if old and sum(y[0] == x[0] for y in units) < held(i, x[0]):
                        units.append(old[0])
                snaps[q] = tuple(sorted(units))
            count += 1
    return count


def name_unread(snaps: list, rows: list[dict]) -> int:
    """
    A unit put down where it couldn't be read, named there later: when one copy of that champion had just left another
    spot as the unread unit came, it stood there all along (11q1c-qgT18/game_04 18804: Jax off the bench onto a hex, "can't
    tell" until the next round: booked as a reread, his move lost). Changes snaps in place; returns how many were named.
    """
    ok, count = [i for i, s in enumerate(snaps) if s is not None], 0
    unread = [{_pos(u) for u in (rows[i].get("board") or []) + (rows[i].get("bench") or [])
               if u.get("name") == "_unknown" and (u.get("hex") is not None or u.get("slot") is not None)} for i in ok]

    def copies(k: int, name: str) -> int:
        return sum(WEIGHT.get(star, 1) for nm, star, _ in snaps[ok[k]] if nm == name)
    for k in range(1, len(ok)):
        for u in snaps[ok[k]]:
            first = k
            while first and u[2] in unread[first - 1] and not any(x[2] == u[2] for x in snaps[ok[first - 1]]):
                first -= 1
            if first == k:
                continue
            since = rows[ok[first]]["frame"] - 2 * HIDDEN_S
            had = max((copies(q, u[0]) for q in range(first) if rows[ok[q]]["frame"] >= since), default=0)
            had = had or (copies(first - 1, u[0]) if first else 0)
            if any(copies(q, u[0]) + WEIGHT.get(u[1], 1) > had for q in range(first, k)):
                continue
            for q in range(first, k):
                snaps[ok[q]] = tuple(sorted(snaps[ok[q]] + (u,)))
            count += 1
    return count


def steady_stars(snaps: list) -> int:
    """
    A unit's star never goes down. Along each stretch of rows where a champion stands there exactly once, its
    star is the rising (or equal) course that agrees with the most rows: a Big Furry Friend's rider shares
    one badge with it and read 3, 2, 3 stars (Cu-Mg0jpCSs/game_02 13381-13497), a sale of a 3-star and
    three buys. A drop stays when the lower star is there for good (sold, and a new copy bought).
    Changes snaps in place; returns how many readings were changed.
    """
    runs, live = [], {}
    for i, snap in enumerate(snaps):
        if snap is None:
            continue
        count = Counter(u[0] for u in snap)
        for name in [n for n in live if count[n] != 1]:
            runs.append((name, live.pop(name)))
        for name, star, _ in snap:
            if count[name] == 1:
                live.setdefault(name, []).append((i, star))
    changed = 0
    for name, run in runs + list(live.items()):
        stars = [x for _, x in run]
        if all(a <= b for a, b in zip(stars, stars[1:])):
            continue
        last = len(run) - max(k for k in range(1, len(run)) if stars[k] < stars[k - 1])
        if last > 2 * STAR_DIP_ROWS:                    # lower from there on, for long: not a misread
            continue
        best = [(sum(x != s for x in stars[:1]), None) for s in STARS]
        back = []
        for x in stars[1:]:
            row, step = [], []
            for k, s in enumerate(STARS):
                c, q = min((best[q][0], -q) for q in range(k + 1))
                row.append((c + (x != s), None)), step.append(-q)
            best, back = row, back + [step]
        k = min(range(len(STARS)), key=lambda k: best[k][0])
        course = [k]
        for step in reversed(back):
            course.append(step[course[-1]])
        for (i, star), k in zip(run, reversed(course)):
            if star != STARS[k]:
                snaps[i] = tuple(sorted((n, STARS[k] if n == name else s, p) for n, s, p in snaps[i]))
                changed += 1
    return changed


def fight_snaps(snaps: list, rows: list[dict], skip: set, bought: tuple = ()) -> list:
    """
    Unit sets on fight frames whose bench was read by slot (`bench_read`, Hamza 2026-12-22): the board
    of the last planning frame and the bench as read. The planning frames either side of the fight
    decide WHAT changed, the fight only WHEN: a champion whose copies are the same on both, or that
    starred up (no bar, no star to see until planning), keeps its last planning copies throughout.
    One on neither came and went within the fight (an orb's unit, sold: Cu-Mg0jpCSs/game_02 11914) when
    it is read on two rows running, else it is a misread. A board unit on the bench as the fight starts,
    no card of it bought (bought: (row, name)), was benched in the last moment of planning, with its star.
    Returns snaps with those frames filled in.
    """
    out = list(snaps)
    plan = [i for i, s in enumerate(snaps) if s is not None]
    for p, q in zip(plan, plan[1:]):
        inside = [i for i in range(p + 1, q) if rows[i].get("bench_read") and not rows[i].get("planning")
                  and not sell_panel(rows[i])]
        if not inside:
            continue
        copies, top = [Counter(), Counter()], [Counter(), Counter()]
        for t, i in enumerate((p, q)):
            for name, star, _ in snaps[i]:
                copies[t][name] += WEIGHT.get(star, 1)
                top[t][name] = max(top[t][name], star)
        follow = {n for n in copies[0] | copies[1]
                  if copies[0][n] != copies[1][n] and (not copies[0][n] or top[1][n] <= top[0][n])
                  and (copies[0][n] or top[1][n] == 1)}
        bench = {i: _snapshot(dict(rows[i], board=[]), skip) for i in inside}
        on = {i: {u[0] for u in bench[i]} for i in inside}
        twice = [{n for x in (k - 1, k + 1) if 0 <= x < len(inside) for n in on[i] & on[inside[x]]}
                 for k, i in enumerate(inside)]
        mine = [u for u in snaps[p] if u[0] not in follow or u[2][0] == "h"]
        known = {}                                          # champion -> its one star at the last planning frame
        for name, star, _ in snaps[p]:
            known[name] = star if known.get(name, star) == star else 0
        start = [k for k, i in enumerate(inside) if rows[i]["frame"] - rows[p]["frame"] <= BENCHED_AT_START]
        benched = set()
        for name in {n for k in start for n in twice[k]} & follow:
            at_p = [u for u in snaps[p] if u[0] == name]
            if len(at_p) == 1 and at_p[0][2][0] == "h" and not any(
                    p < r <= inside[start[-1]] and n == name for r, n in bought):
                mine = [u for u in mine if u[0] != name]
                benched.add(name)
        for k, i in enumerate(inside):
            seen = []
            for u in bench[i]:
                if u[0] in follow:
                    # no star without a bar: the one it had, unless there are more of them now (a new copy)
                    had = [x[2] for x in snaps[p] if x[0] == u[0] and x[2][0] == "s"]
                    same = u[2] in had or sum(x[0] == u[0] for x in bench[i]) <= len(had) + (u[0] in benched)
                    seen.append((u[0], max(u[1], known.get(u[0], 1)) if same else u[1], u[2]))
                elif not copies[0][u[0]] and not copies[1][u[0]] and u[0] in twice[k]:
                    seen.append(u)
            out[i] = tuple(sorted(mine + seen))
    return out


def panel_sales(rows: list[dict], gold: list) -> list[tuple[int, int, int]]:
    """
    Sales the sell panel proves: it showed a price (`sell_price`, src/vision/sell_price.py) and the gold then
    rose by exactly that. [(row of the last panel frame, row of the first reading with the gold in, price)].
    One rise is one sale: of the unit last in his hand, when he carried another of that price just before.
    """
    out, i, n = [], 0, len(rows)
    while i < n:
        price = rows[i].get("sell_price")
        if price is None:
            i += 1
            continue
        j = i
        while j + 1 < n and rows[j + 1].get("sell_price") == price:
            j += 1
        before = next((gold[q] for q in range(i, max(-1, i - PANEL_LOOK), -1) if gold[q] is not None), None)
        for q in range(i, min(n, j + PANEL_LOOK + 1)):
            if rows[q]["frame"] - rows[j]["frame"] > PANEL_LOOK or _round(rows[q]) != _round(rows[i]):
                break
            if gold[q] is not None and gold[q] != before:
                if before is not None and gold[q] - before == price:
                    out = [f for f in out if f[1] != q]
                    out.append((min(j, max(i, q - 1)), q, price))
                break
        i = j + 1
    return out


def free_counts(rows: list[dict]) -> list[int | None]:
    """
    Free rerolls left per row, as the reroll button shows them (src/vision/reroll_button.py; 0 = the
    button asks for gold). A one-reading blip between two equal readings is a misread.
    """
    v = [r.get("free_rerolls") for r in rows]
    read = [i for i, x in enumerate(v) if x is not None]
    out = list(v)
    for p, i, q in zip(read, read[1:], read[2:]):
        if v[p] == v[q] != v[i]:
            out[i] = None
    return out


def free_left(counts: list[int | None]) -> list[bool]:
    """
    Rows with free rerolls left for sure: the button shows some, or it is covered between two readings
    above 0 that did not rise (13 before a pop-up and 3 after it: none left in between, no roll was paid).
    """
    read = [i for i, x in enumerate(counts) if x is not None]
    out = [bool(x) for x in counts]
    for i, j in zip(read, read[1:]):
        if 0 < counts[j] <= counts[i]:
            out[i:j] = [True] * (j - i)
    return out


def proven(a: dict) -> bool:
    """The gold around this action adds up exactly, without assumed income (and a sale's unit is known)."""
    return bool(a["confirmed"]) and not a.get("no_card") and not (a["kind"] == "sell" and a.get("name") is None) and a["check"] in ("confirmed", "confirmed_fixed", "linked")


def doubt(actions: list[dict]) -> int:
    """How much of a game's actions the gold does not prove (rereads and gold assumed to be income count too)."""
    return sum(not proven(a) for a in actions if a["kind"] != "income") + sum(
        a["kind"] == "vanished" or (a["kind"] == "income" and not a.get("source")) for a in actions)


def _hidden_pairs(actions: list[dict]) -> list[tuple]:
    """
    A unit gone without its sale's gold and the same champion and star back later with no card bought:
    [(name, star, spot, state frame it was last seen on, frame it is back on)], closest pairs first.
    """
    out = []
    back = [a for a in actions if a["kind"] in ("buy", "gain") and a.get("slot") is None and a.get("to")]
    # a sale and a purchase of one unit close the gold between them: that proves neither when the shop never had its card
    # (nor need it come back to the same spot: nkFgoUAcU-w/game_00 3421.5)
    # ... in one stretch of gold or within a second: a purchase later than that is another copy (9UQXNhcp0Xc/game_03 16449)
    unsold = [y for y in back if y.get("no_card")]
    gone = [a for a in actions if a["kind"] == "vanished" or a["kind"] == "sell" and (
        not proven(a) or any(y["name"] == a.get("name") and (y.get("stretch") == a.get("stretch") or 0 <= y["frame"] - a["frame"] <= 2) for y in unsold))]
    for x in (x for x in gone if x["from"] is not None):
        for y in back:
            start = x.get("unit_state_frame", x["state_frame"])
            if (y["name"], y.get("star", 1)) == (x["name"], x.get("star", 1)) and y["state_frame"] >= start:
                out.append((x["name"], x.get("star", 1), tuple(x["from"]), start, y["frame"]))
                break
    return sorted(out, key=lambda p: p[4] - p[3])


PANEL_BEFORE = 12                # frames (6 s) before an action within which a trait panel must have been read
PANEL_AFTER = 6                  # ... and (3 s) after it, for the panel to follow the board
PANEL_AHEAD = 4                  # ... it can also be ahead of the cleaned board, by up to this many (2 s)


def trait_witness(actions: list[dict], rows: list[dict], game) -> Counter:
    """
    In place: `traits` on every action taking a champion onto or off the board: "agree" when the trait panel changed
    by what all such actions between two of its readings add up to, "against" when it didn't within PANEL_AFTER
    (a held emblem's trait leaves with its holder: not told apart); no key where no two panels were read around it.
    A sale from the board the gold left open is proven when the traits agree.
    """
    stats = Counter()
    fit = fitter(game)
    # counts per trait, -1 where not known: a trait not shown is 0 unless the panel's "+" says some aren't shown
    target = {i: t[0] if t[2] else np.maximum(t[0], 0) for i, r in enumerate(rows)
              if r.get("traits_raw") and r.get("home_board") and r.get("planning") and (t := fit._target(r["traits_raw"])) is not None}
    if not target:
        return stats
    row_of = {r["frame"]: i for i, r in enumerate(rows)}

    def onto(e: dict) -> int:
        """+1: puts its champion on the board, -1: takes it off."""
        board = {k: (e.get(k) or ["?"])[0] == "h" for k in ("from", "to")}
        if not e.get("name") or e["name"] not in game.trait_sets:
            return 0
        if e["kind"] in ("to_board", "to_bench"):
            return 1 if e["kind"] == "to_board" else -1
        return -(e["kind"] == "sell" and board["from"]) or int(e["kind"] in ("buy", "gain") and board["to"])

    crossing = [(e, onto(e)) for e in actions if onto(e)]
    for e, _ in crossing:
        a, b = row_of[e["state_frame"]], row_of[e["frame"]]
        near = [q for q in target if q <= a and _round(rows[q]) == _round(rows[b]) and rows[b]["frame"] - rows[q]["frame"] <= PANEL_BEFORE]
        near = [q for q in near if rows[near[-1]]["frame"] - rows[q]["frame"] <= PANEL_AHEAD][::-1]
        after = [q for q in target if q >= b and rows[q]["frame"] - rows[b]["frame"] <= PANEL_AFTER and _round(rows[q]) == _round(rows[b])]
        for i, j in ((i, j) for i in near for j in after):
            stood, net = Counter(u["name"] for u in rows[i]["board"]), Counter()
            for x, way in crossing:
                if rows[i]["frame"] <= x["state_frame"] and x["frame"] <= rows[j]["frame"]:
                    net[x["name"]] += way
            both = (target[i] >= 0) & (target[j] >= 0)
            if fit.kda is not None:
                both[fit.kda] = False
            due = [(1 if way > 0 else -1, n) for n, way in net.items() if way and (stood[n] > 0) != (stood[n] + way > 0)]
            moved = (target[j].astype(int) - target[i])[both]
            hit = any((moved == sum((w * fit._vector(n, v).astype(int) for w, n in due), np.zeros(len(both), int))[both]).all() for v in (0, 1))
            e["traits"] = "agree" if hit else "against"
            if hit:
                e["_told"] = bool(moved.any())              # a change that shows in no trait is no proof
                break
        told = e.pop("_told", False)
        if e.get("traits"):
            stats["traits_" + e["traits"]] += 1
        if e["kind"] == "sell" and told and not proven(e):
            e["check"], e["confirmed"] = "linked", True
            stats["sell_by_traits"] += 1
    return stats


def once(actions: list[dict], rows: list[dict]) -> list[dict]:
    """
    The actions without purchases booked twice: the gold falls and the unit lands a row or two before the card leaves the
    shop, and the card's going was then a second purchase, paid for with income made up to fit (2026-12-26: ~210 of 14,207).
    Only where the shop lost one such card over both, no second unit was seen, and exactly the card's price was made up.
    """
    shop = {r["frame"]: r.get("shop_slots") or [] for r in rows}
    frames = sorted(shop)

    def cards(first: dict, last: dict) -> int:
        """How many of his cards the shop as it was after both had lost since shortly before the first."""
        after = shop.get(last["frame"], [])
        same = [s for f in frames[bisect_left(frames, first["frame"] - 6 * SEEN_TWICE):bisect_left(frames, last["frame"])]
                if any(s := shop[f]) and len(s) == len(after) and all(y is None or x == y for x, y in zip(s, after))]
        return max((s.count(last["name"]) for s in same), default=0) - after.count(last["name"])

    drop: set[int] = set()
    for i, b in enumerate(actions):
        if b["kind"] != "buy" or not b.get("unit_unseen") or b.get("slot") is None or not b.get("cost"):
            continue
        made_up = next((x for x in actions if x["kind"] == "income" and x.get("stretch") == b.get("stretch") and not x.get("source")
                        and x["gold"] == b["cost"] and id(x) not in drop), None)
        first = next((a for a in reversed(actions[:i]) if a["kind"] == "buy" and a.get("name") == b["name"] and id(a) not in drop
                      and b["frame"] - a["frame"] <= SEEN_TWICE), None)
        if made_up is None or first is None or cards(first, b) != 1:
            continue
        if any(x["kind"] == "reroll" and first["frame"] <= x["frame"] <= b["state_frame"] for x in actions):
            continue
        first.setdefault("slot", b["slot"])
        first.pop("no_card", None)
        drop |= {id(b), id(made_up)}
    return [a for a in actions if id(a) not in drop]


def placed(actions: list[dict]) -> list[dict]:
    """
    The moves nobody saw: a unit always lands on the bench, so one first seen on the board after its purchase (or gain) was
    put there, and so was a star-up none of whose copies stood on the board. One that did merges where that copy stood:
    seen on the bench it was taken off.
    """
    out = []
    for a in actions:
        to = a.get("to")
        if a["kind"] not in ("buy", "gain", "star_up") or not to or not a.get("name"):
            continue
        kind = "to_board" if to[0] == "h" else None
        if a["kind"] == "star_up":
            stood = any(p[0] == "h" for p in a.get("from") or ())
            kind = None if stood == (to[0] == "h") else "to_board" if to[0] == "h" else "to_bench"
        if kind:
            out.append({"kind": kind, "name": a["name"], "star": a.get("star") or 1, "from": None, "to": list(to), "state_frame": a["state_frame"],
                        "frame": a.get("unit_frame", a["frame"]), "confirmed": a["confirmed"], "stretch": a.get("stretch"), "check": a.get("check"),
                        "source": "landed", **({"traits": a["traits"]} if "traits" in a else {})})
    return out


LAND = 240                       # half seconds within which a copy nobody saw land must show up somewhere


def landed(actions: list[dict], rows: list[dict], snaps: list) -> list[dict]:
    """
    The purchases and gains without a spot, with the one the copy then stands on for two looks running and none did before, no other
    action putting one there: from there on it is followed like any other (2026-12-29: on the board without a move).
    """
    ok = [i for i, s in enumerate(snaps) if s is not None]
    at = [rows[i]["frame"] for i in ok]
    out = []
    for a in actions:
        if a["kind"] not in ("buy", "gain") or a.get("to") or a.get("into") or not a.get("name"):
            out.append(a)
            continue
        star = int(a.get("star") or 1)
        others = [x for x in actions if x is not a and x.get("name") == a["name"]]
        if any(x["kind"] in ("sell", "vanished") and x["frame"] == a["frame"] for x in others):
            out.append(a)                                   # came and went at once
            continue
        end = min([x["frame"] for x in others if x["kind"] in TRADES and x["frame"] > a["frame"]] + [a["frame"] + LAND])
        known = {tuple(x["to"]) for x in others if x.get("to") and x["frame"] <= end and x.get("unit_frame", x["frame"]) >= a["state_frame"]}
        k = bisect_left(at, a["frame"])
        spots = [{x[2] for x in snaps[i] if x[:2] == (a["name"], star)} for i in ok[k - 1 if k else 0:]]
        had = spots.pop(0) if k else set()
        new = next(((q, p) for q, (x, y) in enumerate(zip(spots, spots[1:])) if at[k + q] < end and len(x) > len(had)
                    for p in sorted((x & y) - had - known)), None)
        out.append(a if new is None else {**a, "to": list(new[1]), "unit_frame": at[k + new[0]]})
    return out


def sure_moves(actions: list[dict]) -> list[dict]:
    """The moves the gold left open made sure where no copy of that champion came or went meanwhile: there was only this one to move."""
    return [{**a, "confirmed": True, "check": "books"} if a["kind"] in MOVES and not a.get("confirmed") and not any(
        x["kind"] in TRADES and x.get("name") == a["name"] and a["state_frame"] < x["frame"] <= a["frame"] for x in actions) else a for a in actions]


PHANTOM = 20                     # half seconds between a unit "gained" and "gone" that was never there


def phantoms(actions: list[dict]) -> tuple[list[dict], int]:
    """
    The actions without units that were never there, and how many: a copy drawn twice for a moment (dragged, kept by the
    cleaning) was booked as gained, and as vanished when it was gone again (2026-12-29: ~2 a game). Gained at one spot and gone
    at another is one unit that moved; a made-up copy in a star-up stands for the one that was gone after. A unit he moved in
    between was there. What was drawn stays in the list as "phantom", with its spot ("from") and the first frame without it ("until").
    """
    star, there = lambda a: int(a.get("star") or 1), lambda a: a.get("to") or a.get("into")
    # a purchase the shop never had a card for and a sale that pays for it, in one stretch of gold, are as little
    gains = [a for a in actions if (a["kind"] == "gain" or a["kind"] == "buy" and a.get("no_card")) and a.get("name")]
    gone = [a for a in actions if a["kind"] in ("vanished", "sell") and a.get("name")]
    fits = lambda g, v: (g["kind"] == "gain" and v["kind"] == "vanished" or g["kind"] == "buy" and v["kind"] == "sell" and g.get("cost") == v.get("value")
                         and g.get("stretch") is not None and g.get("stretch") == v.get("stretch"))
    pairs = sorted(((there(g) != v.get("from"), abs(v["frame"] - g["frame"]), i, j) for i, g in enumerate(gains) for j, v in enumerate(gone)
                    if g["name"] == v["name"] and star(g) == star(v) and fits(g, v) and abs(v["frame"] - g["frame"]) <= PHANTOM))
    drop, moves, ghosts, n = set(), {}, [], 0
    for elsewhere, _, i, j in pairs:
        g, v = gains[i], gone[j]
        if id(g) in drop or id(v) in drop or g.get("to") and any(
                a["kind"] in ("move_bench", "move_board", "to_board", "to_bench") and a.get("name") == g["name"] and a.get("from") == g["to"]
                and g["frame"] < a["frame"] <= v["frame"] for a in actions):
            continue
        if v.get("from") and v["frame"] > g["frame"]:
            ghosts.append({"kind": "phantom", "name": g["name"], "star": star(g), "from": list(v["from"]), "state_frame": g["state_frame"], "frame": g["frame"],
                           "until": v["frame"], "confirmed": False, "stretch": None, "check": "phantom"})
        drop |= {id(g), id(v)}
        n += 1
        if elsewhere and g.get("to") and v.get("from"):
            moves[id(g)] = {"kind": _move_kind(tuple(v["from"]), tuple(g["to"])), "name": g["name"], "star": star(g), "from": list(v["from"]), "to": list(g["to"]),
                            "state_frame": g["state_frame"], "frame": g["frame"], "confirmed": True, "stretch": g.get("stretch"), "check": "linked", "source": "drawn_twice"}
    kept = [moves.get(id(a), a) for a in actions if id(a) not in drop or id(a) in moves]
    return sorted(kept + ghosts, key=lambda a: a["frame"]) if ghosts else kept, n


TRADES = ("buy", "sell", "gain", "vanished", "star_up")
STEP_LAG = 8                     # half seconds a move may be dated after the first picture that shows it


def _places(at: dict, name: str, star: int) -> tuple[int, int]:
    return tuple(len(x) for x in at[name, star]) if (name, star) in at else (0, 0)


def carried(actions: list[dict], rows: list[dict]) -> list[dict]:
    """
    The actions with the moves of units that were in his hand, on no picture, in between: two looks (two rows that agree) at
    most PUT_BACK_S apart show as many copies of a champion, none bought or sold between them, and another number of them
    stands on the board than the moves already known give, for STEP_LAG at least.
    """
    looks = [r for r in rows if r.get("planning") and r.get("home_board") and not sell_panel(r)]
    spots: list[dict] = []
    for r in looks:
        at = defaultdict(lambda: ([], []))
        for u in r.get("board") or []:
            at[u["name"], int(u.get("star") or 1)][0].append(["h", *u["hex"]])
        for u in r.get("bench") or []:
            at[u["name"], int(u.get("star") or 1)][1].append(["s", u["slot"]])
        spots.append(at)
    by = defaultdict(list)
    for a in actions:
        if a.get("name"):
            by[a["name"]].append(a)
    new, drop = [], set()
    for name, star in {k for at in spots for k in at if k[0] != "_unknown"}:
        base = odd = None              # (frame, copies on board and bench) of the last look the steps explain; the first they don't
        for k, (r, at) in enumerate(zip(looks, spots)):
            now = _places(at, name, star)
            if not sum(now) or now not in [_places(spots[j], name, star) for j in (k - 1, k + 1) if 0 <= j < len(looks)]:
                continue
            since = [a for a in by[name] if base and base[0] < a["frame"] <= r["frame"]]
            if base is None or sum(now) != sum(base[1]) or any(a["kind"] in TRADES for a in since):
                base, odd = (r["frame"], now), None
                continue
            more = now[0] - base[1][0] - sum((a["kind"] == "to_board") - (a["kind"] == "to_bench") for a in since if (a.get("star") or 1) == star)
            if more * (now[0] - base[1][0]) <= 0:                     # explained (moves known beyond what the pictures show stand)
                again = [a for a in since if a["kind"] in ("to_board", "to_bench") and (a.get("star") or 1) == star]
                first = next((a for a in reversed(new) if a["name"] == name and a["star"] == star), None)
                if len(again) == 1 and now == base[1] and first and first["kind"] == again[0]["kind"] and first["from"] is None:
                    first["from"] = again[0].get("from")              # the move already booked when the pictures showed it
                    drop.add(id(again[0]))
                base, odd = (r["frame"], now), None
                continue
            odd = odd or (r["frame"], at)
            end = k + 1 == len(looks) or looks[k + 1]["frame"] - r["frame"] > 2 * PUT_BACK_S
            if r["frame"] - odd[0] < STEP_LAG and not end:            # a step can be dated a moment after the picture that shows it
                continue
            late = [a for a in by[name] if r["frame"] < a["frame"] <= r["frame"] + STEP_LAG] if end else []
            if odd[0] - base[0] <= 2 * PUT_BACK_S and not late:
                to = at[name, star][0 if more > 0 else 1]
                new += [{"kind": "to_board" if more > 0 else "to_bench", "name": name, "star": star, "from": None, "to": to[-1 - i % len(to)],
                         "state_frame": base[0], "frame": odd[0], "source": "carried", "confirmed": True, "stretch": None, "check": "linked"}
                        for i in range(abs(more))]
                drop |= {id(a) for a in since if a["kind"] == "reread"}
            base, odd = (r["frame"], now), None
    return sorted([a for a in actions if id(a) not in drop] + new, key=lambda a: a["frame"]) if new else actions


PUT_BACK_S = 10.0                # a unit clearly missing for longer than this was gone, not out of view


def never_left(actions: list[dict], rows: list[dict]) -> tuple[list[dict], int]:
    """
    A copy bought in a fight that only the books lost (nobody saw it go: it is unread on the first pictures after the fight) and that
    "came" without a card in the next planning phase was there all along: the loss and the gain go, the purchase gets the spot.
    Not when another copy came or went in between, or it was clearly missing for PUT_BACK_S. -> (actions, how many)
    """
    drop, spot, moved = set(), {}, []
    for v in (a for a in actions if a["kind"] == "vanished" and a.get("source") == "ledger"):
        same = [a for a in actions if a.get("name") == v["name"] and a["kind"] in TRADES and a is not v and id(a) not in drop]
        b = max((a for a in same if a["kind"] == "buy" and 0 <= v["frame"] - a["frame"] <= UNIT_LATE and id(a) not in spot), key=lambda a: a["frame"], default=None)
        g = min((a for a in same if a["frame"] > v["frame"]), key=lambda a: a["frame"], default=None)
        if b is None or g is None or g["kind"] != "gain" or int(g.get("star") or 1) != int(v.get("star") or 1) or int(b.get("star") or 1) != int(v.get("star") or 1):
            continue
        if g["frame"] - v["frame"] > LAND or _missing_s(rows, v["frame"], g["frame"]) > PUT_BACK_S:
            continue
        drop |= {id(v), id(g)}
        i = next((i for i, r in enumerate(rows) if r["frame"] >= b["frame"]), len(rows))
        had = {tuple(_pos(u)) for u in (rows[i - 1].get("bench") or [] if i else []) if u.get("name") == b["name"]}
        seen = next(((r["frame"], list(_pos(u))) for r in rows[i:] if r["frame"] <= b["frame"] + UNIT_LATE for u in r.get("bench") or []
                     if u.get("name") == b["name"] and not u.get("filled") and tuple(_pos(u)) not in had), None)
        spot[id(b)] = {} if not g.get("to") else {"to": seen[1], "unit_frame": seen[0]} if seen else {} if b.get("to") else {"to": g["to"], "unit_frame": g["frame"]}
        if seen and g.get("to") and list(g["to"]) != seen[1]:
            moved.append({"kind": _move_kind(tuple(seen[1]), tuple(g["to"])), "name": g["name"], "star": int(g.get("star") or 1), "from": seen[1], "to": g["to"],
                          "state_frame": g["state_frame"], "frame": g["frame"], "confirmed": True, "stretch": g.get("stretch"), "check": "linked", "source": "never_left"})
    out = [{**a, **spot.get(id(a), {})} for a in actions if id(a) not in drop] + moved
    return (sorted(out, key=lambda a: a["frame"]) if moved else out), len(drop) // 2


def told_apart(actions: list[dict]) -> list[dict]:
    """
    A champion read as another at one spot (`reread`) whose copies the books then miss or have too many of was a real change there:
    the books' loss and gain take over the spot, the reread goes.
    """
    same = lambda a, b: a["name"] == b.get("name") and int(a.get("star") or 1) == int(b.get("star") or 1) and abs(a["frame"] - b["frame"]) <= 2
    drop, spot = set(), {}
    for r in (a for a in actions if a["kind"] == "reread" and a.get("name")):
        side, kind = ("to", "gain") if r.get("to") else ("from", "vanished")
        a = next((a for a in actions if a["kind"] == kind and a.get("source") == "ledger" and not a.get(side) and id(a) not in spot and same(r, a)), None)
        if a is not None and r.get(side):
            drop.add(id(r))
            spot[id(a)] = {side: r[side]}
    return [{**a, **spot.get(id(a), {})} for a in actions if id(a) not in drop]


def _spot(u: dict) -> bool:
    return u.get("hex") is not None or u.get("slot") is not None


def misreads(rows: list[dict], snaps: list, skip: set, game) -> list[dict]:
    """
    Where the settled sets hold other units than a picture shows, as entries for the action list: "was" [name, star, spot] is what
    was read there wrongly, "is" what stood there, from "frame" to before "until". Units that only stand elsewhere are left as read, and
    so is a board that adds up to the trait panel when the settled one doesn't.
    """
    out, fit = [], fitter(game)
    where = lambda c: Counter((n, star, p[0]) for n, star, p in c.elements())
    told = lambda c: [[n, star, list(p)] for n, star, p in sorted(c.elements())]
    for i, (r, s) in enumerate(zip(rows, snaps)):
        if s is None:
            continue
        raw, settled = Counter(_snapshot(r, skip)), Counter(s)
        was, now = raw - settled, settled - raw
        if where(was) == where(now):
            continue
        until = rows[i + 1]["frame"] if i + 1 < len(rows) else r["frame"] + 1
        a = {"kind": "misread", "name": None, "state_frame": r["frame"], "frame": r["frame"], "until": until, "was": told(was), "is": told(now),
             "confirmed": False, "stretch": None, "check": "misread"}
        panel, extra = r.get("traits_raw"), tuple(r.get("traits_extra") or ())
        if panel and fit.adds_up(r.get("board") or [], panel, extra) and not fit.adds_up(put_right([r], [a])[0].get("board") or [], panel, extra):
            continue
        if out and out[-1]["until"] == r["frame"] and (out[-1]["was"], out[-1]["is"]) == (a["was"], a["is"]):
            out[-1]["until"] = until
        else:
            out.append(a)
    return out


def put_right(rows: list[dict], actions: list[dict]) -> list[dict]:
    """The rows with the units the action reader settled on where a picture was misread (misreads). A unit put back holds what it last held there."""
    wrong = sorted((a for a in actions if a["kind"] == "misread"), key=lambda a: a["frame"])
    if not wrong:
        return rows
    out, last, k = [], {}, 0
    for r in rows:
        units = [u for part in ("board", "bench") for u in r.get(part) or []]
        last.update({(u.get("name"), _pos(u)): u for u in units if _spot(u)})
        while k < len(wrong) and wrong[k]["until"] <= r["frame"]:
            k += 1
        if k == len(wrong) or r["frame"] < wrong[k]["frame"]:
            out.append(r)
            continue
        there = {_pos(u): u for u in units if _spot(u)}
        was, now = ([(n, star, tuple(p)) for n, star, p in wrong[k][x]] for x in ("was", "is"))
        taken = {p for _, _, p in now}
        new = {part: [u for u in r.get(part) or [] if not (_spot(u) and ((u.get("name"), int(u.get("star") or 1), _pos(u)) in was or _pos(u) in taken))]
               for part in ("board", "bench")}
        for name, star, p in now:
            u = there.get(p) or last.get((name, p)) or next((x for x in units if x.get("name") == name), {})
            u = {"items": [], **{x: v for x, v in u.items() if x not in ("hex", "slot")}, "name": name, "star": star}
            new["board" if p[0] == "h" else "bench"].append({**u, **({"hex": list(p[1:])} if p[0] == "h" else {"slot": p[1]})})
        out.append({**r, **new})
    return out


def _missing_s(rows: list[dict], f0: float, f1: float) -> float:
    """Seconds of his own board in planning between two frames, a picture that stood counted for 2 s at most."""
    return sum(min(2.0, (q["frame"] - r["frame"]) / 2) for r, q in zip(rows, rows[1:])
               if f0 < r["frame"] < f1 and r.get("planning") and r.get("home_board") and not sell_panel(r))


def derive_actions(rows: list[dict], game, debug: list | None = None, seen: dict | None = None) -> tuple[list[dict], dict]:
    """
    One game's cleaned rows (frame order) -> (actions, stats). Each action:
    {"kind", "state_frame", "frame", ... kind's fields ..., "confirmed": bool, "stretch": id}.
    seen: the game's entry in augment_overlay.json (what was offered at each augment and item choice), for the picks.

    A unit that went without gold and came back without a card may only have been out of view (tooltips,
    effects, dragged units: kLX5YxRApcc/game_02 12273-12291). Each such pair is tried with the unit put back
    in between, and kept that way when less of the game is left unproven by the gold (doubt).
    """
    actions, stats = _derive(rows, game, debug)
    put_back, tried = [], set()
    while True:
        pair = next((p for p in _hidden_pairs(actions) if p not in tried and _missing_s(rows, p[3], p[4]) <= PUT_BACK_S), None)
        if pair is None:
            break
        tried.add(pair)
        a, s = _derive(rows, game, None, put_back + [pair])
        if doubt(a) < doubt(actions):
            actions, stats, put_back = a, s, put_back + [pair]
    stats["put_back"] = len(put_back)
    snaps, ghosts = stats.pop("snaps"), stats.pop("ghosts")
    kept = once(actions, rows)
    ids = {id(a) for a in kept}
    for a in actions:
        if id(a) not in ids:
            stats[a["kind"]] -= 1
            stats[a["kind"] + "_confirmed"] -= bool(a["confirmed"])
            stats["bought_twice"] = stats.get("bought_twice", 0) + (a["kind"] == "buy")
    actions = kept
    if LEDGER:
        actions, fixed = balance(actions, rows, snaps, game, sell_value)
        stats.update({f"ledger_{k}": v for k, v in fixed.items()})
    before = Counter((a["kind"], bool(a["confirmed"])) for a in actions)
    actions, stats["phantoms"] = phantoms(actions)
    actions, stats["never_left"] = never_left(actions, rows)
    actions = told_apart(actions)
    for (kind, sure), n in (Counter((a["kind"], bool(a["confirmed"])) for a in actions) - before).items():
        stats[kind] += n
        stats[kind + "_confirmed"] += n * sure
    for (kind, sure), n in (before - Counter((a["kind"], bool(a["confirmed"])) for a in actions)).items():
        stats[kind] -= n
        stats[kind + "_confirmed"] -= n * sure
    was = sum(bool(a.get("to")) for a in actions)
    actions = landed(actions, rows, snaps)
    stats["landed"] = sum(bool(a.get("to")) for a in actions) - was
    unsure = Counter(a["kind"] for a in actions if not a["confirmed"])
    actions = sure_moves(actions)
    for kind, n in (unsure - Counter(a["kind"] for a in actions if not a["confirmed"])).items():
        stats[kind + "_confirmed"] += n
    stats.update(trait_witness(actions, rows, game))
    moved = placed(actions)
    for a in moved:
        stats[a["kind"]] += 1
        stats[a["kind"] + "_confirmed"] += bool(a["confirmed"])
    was = Counter(a["kind"] for a in actions)
    actions = carried(actions + moved, rows)
    for kind in ("to_board", "to_bench", "reread"):
        more = sum(a["kind"] == kind for a in actions) - was[kind] - sum(a["kind"] == kind for a in moved)
        stats[kind] += more
        stats[kind + "_confirmed"] += max(more, 0)
    for a in actions:
        a.pop("unit_state_frame", None)
    items, item_stats = equip_actions(_without(rows, ghosts), game)
    stats.update(item_stats)
    for a in items:
        a["stretch"] = None
        stats[a["kind"]] += 1
        stats[a["kind"] + "_confirmed"] += a["confirmed"]
    picks, pick_stats = pick_actions(rows, seen or {}, game)
    stats.update(pick_stats)
    items = items + [dict(a, stretch=None) for a in picks]
    wrong = misreads(rows, snaps, _not_units(game), game)
    stats["misread_pictures"] = len(wrong)
    actions = sorted(actions + ghosts + wrong + items, key=lambda a: a["frame"])      # each list is in order already: ties keep theirs
    return actions, stats


def _derive(rows: list[dict], game, debug: list | None = None, put_back: list = ()) -> tuple[list[dict], dict]:
    """One pass of derive_actions; put_back: units to keep in the sets between two frames (_hidden_pairs)."""
    skip = _not_units(game)
    stats = Counter()
    n = len(rows)
    # only his own board's planning frames are evidence: a unit in the hand (the sell panel replaces
    # the shop) is read where it hovers; the augment choice, carousel and loading screens hide the
    # bench; mid-fight the game hides bench bars on and off, so units seem to move or vanish
    # (units bought in combat show up at the next planning frame; the shop dates the purchase)
    snaps = [None if sell_panel(r) or not r.get("home_board") or not r.get("planning") else _snapshot(r, skip)
             for r in rows]
    shops = read_shops(rows)
    stats["ghosts"] = drop_merged(snaps, rows, shops) + drop_doubles(snaps, rows, shops)
    stats["unread_put_back"] = fill_unread(snaps, rows)
    stats["unread_named"] = name_unread(snaps, rows)
    stats["hidden_put_back"] = fill_hidden(snaps, rows, shops)
    for name, star, spot, f0, f1 in put_back:
        for i in range(n):
            if snaps[i] is not None and f0 < rows[i]["frame"] < f1:
                snaps[i] = tuple(sorted(snaps[i] + ((name, star, spot),)))
    stats["misread_put_back"] = fill_misread(snaps, rows, shops)
    stats["star_dips"] = steady_stars(snaps)
    plan_snaps = snaps
    shop_buys = purchases(rows, game)
    if FIGHT_BENCH:
        snaps = fight_snaps(snaps, rows, skip, tuple((p["row"], p["name"]) for p in shop_buys))
    ok = [i for i in range(n) if snaps[i] is not None]
    nxt = {i: j for i, j in zip(ok, ok[1:])}

    # 1. settled unit sets: (first row, last row, set)
    settled = []
    for i in ok:
        if i in nxt and snaps[i] != snaps[nxt[i]] and not (settled and settled[-1][2] == snaps[i]):
            continue                                        # shown on one row only: in the hand / misread
        if settled and settled[-1][2] == snaps[i]:
            settled[-1][1] = i
        else:
            settled.append([i, i, snaps[i]])
    in_settled = {}
    for k, (s, e, _) in enumerate(settled):
        for i in range(s, e + 1):
            if snaps[i] == settled[k][2]:
                in_settled[i] = k

    # unit changes between consecutive settled sets
    changes = []                                            # one per settled-set change
    for k in range(1, len(settled)):
        a, b = settled[k - 1], settled[k]
        moves, vanished, appeared = diff_units(a[2], b[2])
        ev = []
        # swaps: two moves trading places
        ends = {(m[2], m[3]) for m in moves}
        for name, star, p, q in moves:
            ev.append({"kind": _move_kind(p, q), "name": name, "star": star, "from": list(p), "to": list(q),
                       **({"swap": True} if (q, p) in ends else {})})
        by_name = defaultdict(lambda: ([], []))
        for u in vanished:
            by_name[u[0]][0].append(u)
        for u in appeared:
            by_name[u[0]][1].append(u)
        in_shop = Counter(p["name"] for p in shop_buys if a[1] < p["row"] <= b[0])
        for name, (gone, new) in by_name.items():
            # copies gone out of view (a tooltip) moments before they merged: not sold, part of the star-up
            # (counted from the frame last showing them: gone over a fight, they had time to be sold)
            top = max((s for _, s, _ in new), default=0)
            need = sum(WEIGHT[s] for _, s, _ in new) - sum(WEIGHT[s] for _, s, _ in gone if s < top) - in_shop[name]
            for before in changes[:-4:-1] if top > 1 else ():
                for e in [e for e in before if e["kind"] == "sell" and e["name"] == name and e["star"] < top]:
                    if rows[b[0]]["frame"] - e["state_frame"] <= 2 * HIDDEN_S and need >= WEIGHT[e["star"]]:
                        before.remove(e)
                        gone.append((name, e["star"], tuple(e["from"])))
                        need -= WEIGHT[e["star"]]
                        stats["merged_unseen"] += 1
            # a 2+ star unit with no copies to make it from and fewer cards bought than it takes came whole:
            # a Wisp or an orb giving copies (knB6dE8Rbgg/game_02 10740) or a 2-star shop card (10566)
            for u in [u for u in new if u[1] > 1]:
                if not [x for x in gone if x[1] < u[1]] and in_shop[name] < WEIGHT[u[1]]:
                    new.remove(u)
                    ev.append({"kind": "buy", "name": name, "star": u[1], "to": list(u[2])})
            top = max((s for _, s, _ in new), default=0)
            absorbed = [u for u in gone if u[1] < top]
            sold = [u for u in gone if u[1] >= top]
            copies = sum(WEIGHT[s] for _, s, _ in new) - sum(WEIGHT[s] for _, s, _ in absorbed)
            for u in new:
                if u[1] > 1:
                    ev.append({"kind": "star_up", "name": name, "star": u[1], "to": list(u[2]),
                               "from": [list(x[2]) for x in absorbed]})
            standing = [u[2] for u in new if u[1] == 1]     # one bought copy stands on each
            merged_into = next((u[2] for u in new if u[1] == top and top > 1), None)
            for q in range(max(0, copies)):
                if q < len(standing):
                    ev.append({"kind": "buy", "name": name, "to": list(standing[q])})
                elif merged_into is not None:
                    ev.append({"kind": "buy", "name": name, "into": list(merged_into)})
                else:
                    ev.append({"kind": "buy", "name": name, "to": None})
            if copies < 0:                                 # more copies gone than the new star holds
                stats["odd_star_up"] += 1
            for u in sold:
                ev.append({"kind": "sell", "name": name, "star": u[1], "from": list(u[2])})
        # a 2+ star unit turning into another of the same star at one spot, all its copies new at once
        # and no card of it in the shop in between: read as another champion, before any gold is
        # counted (4U1ElMhf6m8/game_04 20767: Kennen in another look read as Varus at 0.2-0.5: a sale and
        # three buys). A star-up made of standing copies, or with its card in the shop, stays.
        cards = {nm for i in range(a[1], b[0] + 1) for nm in (shops[i] or []) if nm}
        for y in [e for e in ev if e["kind"] == "buy" and e.get("star", 1) > 1 and e["name"] not in cards]:
            x = next((e for e in ev if e["kind"] == "sell" and e["from"] == y["to"] and e["star"] == y["star"]), None)
            if x is not None:
                x["kind"] = y["kind"] = "reread"
                stats["reread_star"] += 1
        # a unit that stood at its spot as "can't tell" and now has a name wasn't bought (a covered K'Sante,
        # K9afoFFDdHk/game_02 13173.5), unless its card left the shop
        nameless = {_pos(u) for u in (rows[a[1]].get("board") or []) + (rows[a[1]].get("bench") or []) if u.get("name") == "_unknown"}
        for e in ev:
            if e["kind"] == "buy" and e.get("to") and tuple(e["to"]) in nameless and not in_shop[e["name"]]:
                e["kind"] = "reread"
                stats["reread_named"] += 1
        between = [i for i in range(a[1] + 1, b[0]) if snaps[i] is not None]
        for e in ev:
            e["state_frame"], e["frame"] = rows[a[1]]["frame"], rows[b[0]]["frame"]
            e["_row"], e["_srow"] = b[0], a[1]
            first = _first_shown(e, snaps, between, b[0])
            if first < b[0]:
                e["_shown"] = (first, rows[b[0]]["frame"])
            # first seen at a planning frame after a fight: it can have happened any time since the
            # planning frame before it (the fight's bench may not have shown it)
            if plan_snaps[b[0]] is not None and plan_snaps[a[1]] is None:
                e["_srow"] = max(i for i in range(a[1]) if plan_snaps[i] is not None)
                e["state_frame"], e["_wide"] = rows[e["_srow"]]["frame"], True
        changes.append(ev)
    unit_events = [e for ev in changes for e in ev]

    # shop purchases (slot known) are matched to unit buys of that champion nearby
    # a unit change over frames where units aren't read (a fight, scouting): its buys happened in
    # there and the shop dates them. Each such unit buy takes the first purchase of that champion
    # inside its window; the purchase then stands for it (with where it went) and the unit buy is
    # dropped, so it isn't priced twice in the gold check nor dated at the next planning frame.
    linked = {}                                             # id(purchase) -> the unit buy
    for ev in changes:
        for e in ev:
            # a unit gone over a fight was sold in there (its gold came in then, as income) or not
            # at all: not priced at the next planning frame, where the gold didn't move (it closed
            # there with "fixes" as vanished). Step 3 links it to the income of its sell value.
            # (the sell panel shown while he drags a unit to sell it doesn't count: that's the sale itself)
            # The window starts at the last row whose cleaned units still show it at its spot: a unit
            # sold at the start of the next planning phase is priced there, not taken for a fight sale
            # (eUOJYk4MKaY/game_06 31115: two Cinderlings sold at 5-6's start, linked to a stray +1 mid-fight).
            if e["kind"] == "sell" and SELL_FROM_LAST_SEEN:
                last = next((q for q in range(e["_row"] - 1, e["_srow"], -1)
                             if (rows[q].get("bench_read") or rows[q].get("planning"))
                             and _stands(rows[q], e["name"], e["from"])), None)
                if last is not None:
                    e["_srow"], e["state_frame"] = last, rows[last]["frame"]
            if e["kind"] == "sell" and any((snaps[i] is None or e.get("_wide"))
                                           and (not rows[i].get("planning") or not rows[i].get("home_board"))
                                           and not (rows[i].get("bench_read") and sell_panel(rows[i]))
                                           for i in range(e["_srow"] + 1, e["_row"])):
                e["_late"] = True
            if e["kind"] != "buy" or all(plan_snaps[i] is not None for i in range(e["_srow"] + 1, e["_row"])):
                continue
            p = next((p for p in shop_buys if id(p) not in linked and p["name"] == e["name"]
                      and e["_srow"] < p["row"] <= e["_row"]), None)
            if p is not None:
                linked[id(p)] = e
        mine_of = {id(e) for e in linked.values()}
        for st in (e for e in ev if e["kind"] == "star_up"):
            mine = [e for e in ev if e["kind"] == "buy" and e["name"] == st["name"]]
            ps = [p for p in shop_buys if id(p) in linked and id(linked[id(p)]) in {id(e) for e in mine}]
            if mine and all(id(e) in mine_of for e in mine) and len(ps) == len(mine):
                last = max(ps, key=lambda p: p["row"])
                st["unit_frame"] = st["frame"]
                st["_row"], st["_srow"] = last["row"], max(0, last["row"] - 1)
                st["frame"], st["state_frame"] = last["frame"], rows[st["_srow"]]["frame"]
                stats["star_up_dated_by_shop"] += 1
    # in planning the card can leave the shop a moment before the unit shows (Cu-Mg0jpCSs/game_02 11417)
    waiting = [e for e in unit_events if e["kind"] == "buy" and id(e) not in {id(x) for x in linked.values()}]
    late_units = []
    for e in waiting:
        p = next((p for p in shop_buys if id(p) not in linked and p["name"] == e["name"] and e["_srow"] < p["row"] <= e["_row"]), None)
        if p is not None:
            linked[id(p)] = None                            # shown in its own window: matched in the gold check
        else:
            late_units.append(e)
    for e in late_units:
        p = next((p for p in reversed(shop_buys) if id(p) not in linked and p["name"] == e["name"]
                  and p["row"] <= e["_srow"] and e["frame"] - p["frame"] <= UNIT_LATE), None)
        left = None if p is not None else card_left(shops, e["name"], e["_srow"], e["_row"])
        if left is not None and not any(q["row"] == left[0] and q["slot"] == left[1] for q in shop_buys):
            p = {"row": left[0], "frame": rows[left[0]]["frame"], "name": e["name"], "slot": left[1], "confirmed": False}
            shop_buys.append(p)
            stats["buy_card_left"] += 1
        if p is not None:
            linked[id(p)] = e
        elif (_round(rows[e["_srow"]]) == _round(rows[e["_row"]]) is not None
              and card_stayed(shops, e["name"], e["_srow"], e["_row"])):
            e["_free"] = True                               # not bought, unless the gold says so (solve)
    linked = {k: e for k, e in linked.items() if e is not None}
    dropped_buys = {id(e) for e in linked.values()}
    unit_events = [e for e in unit_events if id(e) not in dropped_buys]
    stats["buy_linked_to_shop"] += len(linked)

    def as_priced(e: dict, p: dict) -> None:
        """The star level of the buy by its card's price (one copy may have completed the 2-star read there)."""
        star = card_star(rows, shops, p["row"], p["slot"], game.cost(p["name"]))
        if star == 2:
            e["star"] = 2
        elif star == 1 and e.get("star", 1) > 1:
            e["star"] = 1
            if "to" in e:
                e["into"] = e.pop("to")

    def shop_event(p: dict, a: int) -> dict:
        """A shop purchase as a buy action (with the unit's spot when a unit change was linked to it)."""
        e = {"kind": "buy", "name": p["name"], "slot": p["slot"],
             "state_frame": rows[max(a, p["row"] - 1)]["frame"], "frame": p["frame"], "_row": p["row"],
             "_shop_seen": p.get("seen", False)}
        u = linked.get(id(p))
        if u is None:
            e["unit_unseen"] = True
        else:
            e.update({k: u[k] for k in ("to", "into", "star") if k in u})
            e["unit_frame"] = u["frame"]
        as_priced(e, p)
        return e

    # 2. gold check over stretches between checkpoints
    need = _xp_table(rows)
    gold = steady_gold(rows)
    held = slot_memory(rows, shops)
    panels = [i for i in range(n) if rows[i].get("sell_price") is not None]

    def price_of(e: dict) -> int:
        """
        What a sold unit brought: the usual price, or twice that when the sell panel showed so (10, 16 and 22
        in 26 games: prices no unit normally has; a doubled 1 can't be told from another unit's 2).
        """
        usual = sell_value(game.cost(e["name"]), e.get("star", 1))
        shown = {rows[i]["sell_price"] for i in panels if e["_srow"] <= i <= e["_row"]}
        return 2 * usual if 2 * usual in shown - USUAL_PRICES else usual
    button = free_counts(rows)
    has_free = free_left(button)
    unasked = unasked_shops(rows, shops, gold, button)
    stats["shop_unasked"] = len(unasked)
    specials = special_cards(rows, shops, gold, need, tuple((p["row"], game.cost(p["name"])) for p in shop_buys))
    stats["buy_special_found"] += len(specials)
    # gold is checked on every frame with gold; on planning frames only where the units are
    # settled (elsewhere the unit set is taken as the last settled one: units are not read there)
    # The shop must be readable there too (not the sell panel), so rerolls can be told from buys.
    # And not inside a unit's change window within a round (between the last planning frame
    # before it and the first after: when he scouts, that can be a minute): the gold check then
    # covers the whole window (knB6dE8Rbgg/game_04 23910 -> 24101: Lillia bought while scouting).
    dated = set()                                            # rows date_wide found an event between

    def wide_events() -> list[dict]:
        return [e for e in unit_events if e["kind"] in ("buy", "sell") and not e.get("_late")
                and e["_row"] - e["_srow"] > 1 and _round(rows[e["_srow"]]) == _round(rows[e["_row"]])]

    def gold_checkpoints() -> list[int]:
        blocked = {i for e in wide_events() for i in range(e["_srow"] + 1, e["_row"])}
        return [i for i in range(n) if gold[i] is not None and _round(rows[i]) is not None
                and shops[i] is not None and (snaps[i] is None or i in in_settled or i in dated)
                and i not in blocked]
    actions = []
    rounds = [(i, _round(r)) for i, r in enumerate(rows) if _round(r) is not None]
    changed = [(j, x, y) for (_, x), (j, y) in zip(rounds, rounds[1:]) if x != y]      # (row, old round, new round)
    wins = win_rows(rows)

    def one_round_on(a: int, b: int):
        """The round change between rows a and b if there is exactly one, to the very next round."""
        got = [c for c in changed if a < c[0] <= b]
        return got[0] if len(got) == 1 and is_next(got[0][1], got[0][2]) else None

    def new_shop(i: int, j: int) -> bool:
        """A new shop between rows i and j that a reroll brought (every round starts with a new one)."""
        return bool(_rerolled(held[i], shops[j])) and not any(i < c[0] <= j for c in changed) and j not in unasked

    def paid_by_rule(a: int, b: int, effects: list) -> list[tuple[int, list]]:
        """
        Gold the game paid between rows a and b by its own rules (economy.py), likeliest first:
        [(gold, [(row, gold, source)])]. Interest is on the gold held at the change, so actions that
        may be on either side of it (effects: (first row, last row, gold, id)) can give another amount.
        """
        won = [(w, WIN_GOLD, "win") for w in sorted(wins) if a < w <= b]
        out, change = [], one_round_on(a, b)
        for got in ([won, []] if won else [[]]):
            total = sum(x[1] for x in got)
            if change is None:
                out.append((total, got))
                continue
            c, _, new = change
            q = next(i for i in range(c - 1, a - 1, -1) if gold[i] is not None)
            near = [g for s0, s1, g, _ in effects if s1 > q and s0 < c] + [x[1] for x in got if x[0] > q]
            streak = next((rows[i]["streak"] for i in range(c, b + 1) if rows[i].get("streak") is not None), None)
            lo, hi = gold[q] + sum(g for g in near if g < 0), gold[q] + sum(g for g in near if g > 0)
            had = rows[c].get("augments")
            amounts = [round_income(new, gold[q], streak, had)]
            amounts += sorted({round_income(new, h, streak, had) for h in range(max(0, lo), hi + 1)} - set(amounts))
            out += [(total + v, got + [(c, v, "round")] if v else got) for v in amounts]
        return out

    def xp_that_came(a: int, b: int) -> tuple[int, ...]:
        """
        XP that can have come between rows a and b without being bought, likeliest first: every round brings some
        at its start (a moment later on some), Patient Study some more once a fight is over.
        """
        new = [c for c in changed if a < c[0] <= b or 0 <= rows[a]["frame"] - rows[c[0]]["frame"] <= 2 * LAG_S]
        had = rows[b].get("augments") or ()
        if new:
            return (*round_xp(new[-1][2], had), 0)
        return (0, *STUDY) if "Patient Study" in had and is_fight(_round(rows[b])) else (0,)

    def solve(a: int, b: int, fixes_max: int, special: bool = False):
        """solve_with for the XP that came by itself which closes the gold, else for the likeliest that fits the XP."""
        first = None
        for came in xp_that_came(a, b):
            found = solve_with(a, b, fixes_max, special, came)
            if found and found["status"] in ("confirmed", "confirmed_fixed"):
                return found
            if found and (first is None or first["status"] == "xp_odd"):
                first = found
        return first

    def solve_with(a: int, b: int, fixes_max: int, special: bool, came: int):
        """
        The gold check over rows a..b: None if it can't be closed (fixes_max 0), else the outcome.
        special: gold gone that nothing explains was spent on a special card, when the last slot allows it.
        """
        ra, rb = rows[a], rows[b]
        cost_xp = xp_cost(rb.get("augments"))
        crosses = _round(ra) != _round(rb)
        ev = [e for e in unit_events if a < e["_row"] <= b]
        dg = gold[b] - gold[a]
        max_r = 4 + 4 * max(1, (rb["frame"] - ra["frame"]) // 2)     # 2 frames a second; a few rolls a second at most
        xp = _xp_gain(ra, rb, need)
        seen = [i for i in range(a, b + 1) if shops[i] is not None]
        turns = sum(new_shop(i, j) for i, j in zip(seen, seen[1:]))
        shop_new = turns > 0
        rolled_away = {nm for i, j in zip(seen, seen[1:]) if _rerolled(held[i], shops[j]) for nm in shops[i] if nm}
        shop_known = len(seen) >= 2 and seen[0] == a and seen[-1] == b
        # the reroll button's count: each fall is that many free rerolls (they are always used up
        # before a reroll costs gold), so what the gold says is left for paid ones only
        shown = [i for i in range(a, b + 1) if button[i] is not None]
        new_at = [j for i, j in zip(seen, seen[1:]) if new_shop(i, j)]
        drops_f = []                                     # (row, burst): at the new shops seen, the rest at the fall
        for i, j in zip(shown, shown[1:]):
            c = max(0, button[i] - button[j])
            at = [t for t in new_at if i < t <= j][:c]
            drops_f += [(t, False) for t in at] + [(at[-1] if at else j, bool(at) or q > 0) for q in range(c - len(at))]
        F = len(drops_f) if len(shown) >= 2 and shown[0] == a and shown[-1] == b else None
        paid_ok = not all(has_free[a:b + 1])
        if F is None and not paid_ok:                    # covered button, free ones left: every new shop was free
            drops_f = [(j, False) for j in new_at]
            F = len(drops_f)

        def rolls_fit(R: int) -> bool:
            # every reroll shows a new shop; between two readings a few can pass unseen
            if not 0 <= R <= min(max_r, MAX_ROLLS_PER_TURN * turns) or (R and not paid_ok):
                return False
            return not shop_known or (R + (F or 0) > 0) == shop_new
        buys = [e for e in ev if e["kind"] == "buy"]
        # a unit gone over a fight: priced here when it can't have been sold before (all gold since it was
        # last seen is accounted for: leak = the last row up to which some was not)
        sells = [e for e in ev if e["kind"] == "sell" and (not e.get("_late") or e["_srow"] >= leak)]
        # shop cards bought here whose unit never showed (bench unread, merged away)
        left = Counter(e["name"] for e in buys)
        extra = []
        for p in (p for p in shop_buys if a < p["row"] <= b):
            if id(p) in linked:
                extra.append(shop_event(p, a))
            elif left[p["name"]] > 0:
                left[p["name"]] -= 1
                e = next((e for e in buys if e["name"] == p["name"] and e.get("slot") in (None, p["slot"])), None)
                if e is not None:
                    e["slot"], e["_shop_seen"] = p["slot"], p.get("seen", False)
                    as_priced(e, p)
            else:
                extra.append(shop_event(p, a))
        for sp in (sp for sp in specials if a < sp["row"] <= b):
            extra.append({"kind": "buy_special", "slot": sp["slot"], "cost": sp["cost"],
                          "state_frame": rows[max(a, sp["row"] - 1)]["frame"], "frame": rows[sp["row"]]["frame"],
                          "_row": sp["row"], **({"xp": sp["xp"]} if sp["xp"] else {})})
            if xp is not None:
                xp -= sp["xp"]                                   # XP that came with the card, not bought
        buys = buys + extra
        if xp is not None:
            xp -= came
        if xp is None or xp < 0 or xp % XP_PER_BUY or xp // XP_PER_BUY > max_r:
            if not fixes_max:
                return None
            return {"status": "xp_unread" if xp is None else "xp_odd", "ev": ev + extra, "free_rows": drops_f}
        X = xp // XP_PER_BUY
        cost = {id(e): e["cost"] if e["kind"] == "buy_special" else game.cost(e["name"]) * WEIGHT[e.get("star", 1)]
                for e in buys}
        val = {id(e): price_of(e) for e in sells}
        effects = ([(e.get("_srow", e["_row"] - 1), e["_row"], -cost[id(e)], id(e)) for e in buys]
                   + [(e["_srow"], e["_row"], val[id(e)], id(e)) for e in sells]
                   + [(a, b, -cost_xp, 0)] * X + [(a, b, -REROLL_COST, 0)] * turns)
        rules = paid_by_rule(a, b, effects)
        special_ok = special_gone(shops, a, b, game) if special and not crosses else None
        if special_ok and any(r.get("shop_kinds") for r in rows[a:b + 1]) and not any(
                (r.get("shop_kinds") or [None] * 5)[SPECIAL_SLOT] == "special" for r in rows[a:b + 1]):
            special_ok = None                            # the slots were read and none held a Wisp
        names = {e.get("name") for e in buys}
        if special_ok and (special_ok[0] in names or any(
                x and not y and x not in names for x, y in zip(shops[a][:SPECIAL_SLOT], shops[b][:SPECIAL_SLOT]))):
            special_ok = None                            # that champion came, or another card left unexplained
        # units whose card stayed in the shop came free; bought only when the gold closes no other way
        stayed = {id(e) for e in buys if e.get("_free")}
        for fixes, free, (ruled, why) in ((f, s, x) for f in range(fixes_max + 1)
                                          for s in ([stayed, set()] if stayed else [stayed]) for x in rules):
            for k_gain in range(min(fixes, len(buys)) + 1):
                k_drop = fixes - k_gain
                if k_drop > len(sells):
                    continue
                # a unit whose card the shop showed bought was paid for (ZXj0GIXDaV0/game_03 7409: Vi
                # from slot 2 while gold rose 6, a sale unseen): never made free to close the gold
                # nor one whose card stood in the shop a reroll replaced (QLRxiF-_y_4/game_01 8989: Murkwolf
                # bought and rerolled between two readings: the reroll was the free one)
                for gains in combinations([e for e in buys if id(e) not in free and not e.get("unit_unseen") and e.get("slot") is None
                                           and e.get("name") not in rolled_away], k_gain):
                    for drops in combinations(sells, k_drop):
                        g, d = {id(e) for e in gains} | free, {id(e) for e in drops}
                        resid = (dg - ruled - sum(v for k, v in val.items() if k not in d)
                                 + sum(v for k, v in cost.items() if k not in g) + cost_xp * X)
                        if special and special_ok and not turns and all(q in d for q in val) and 0 < -resid <= SPECIAL_MAX_SPENT and -resid != special_ok[1]:
                            j = next((i for i in range(a + 1, b + 1) if gold[i] is not None and gold[i] < gold[a]), b)
                            card = {"kind": "buy_special", "slot": SPECIAL_SLOT, "cost": -resid, "_row": j,
                                    "state_frame": rows[max(a, j - 1)]["frame"], "frame": rows[j]["frame"]}
                            return {"status": "confirmed_fixed", "ev": ev + extra + [card], "g": g, "d": d, "R": 0,
                                    "X": X, "cost": {**cost, id(card): -resid}, "val": val, "free_rows": drops_f,
                                    "ruled": why}
                        if resid > 0 or resid % REROLL_COST or special:
                            continue
                        R = -resid // REROLL_COST
                        if not rolls_fit(R):
                            continue
                        if (g or d) and crosses and (ruled, why) not in paid_by_rule(
                                a, b, [x for x in effects if x[3] not in g | d]):
                            continue                         # interest on gold those would have brought or cost
                        return {"status": "confirmed" if not fixes else "confirmed_fixed", "ev": ev + extra,
                                "g": g, "d": d, "R": R, "X": X, "cost": cost, "val": val, "free_rows": drops_f,
                                "ruled": why}
        if fixes_max:
            # units whose card was in no shop shown around their appearance were not bought, however
            # many (back in view after a tooltip, a landing...; 4U1ElMhf6m8/game_04 20260: Zyra bought,
            # seven others "bought" with 32 gold of invented income)
            def unsold(e: dict) -> bool:
                if e["kind"] != "buy" or e.get("unit_unseen") or e.get("slot") is not None:
                    return False
                around = [shops[i] for i in range(min(a, e.get("_srow", a)), max(b, e["_row"]) + 1) if shops[i]]
                return bool(around) and not any(e["name"] in sh for sh in around)
            never = {id(e) for e in buys if e.get("_free") or unsold(e)}
            for ruled, why in rules if never else ():
                resid = dg - ruled - sum(val.values()) + sum(v for k, v in cost.items() if k not in never) + cost_xp * X
                R = -resid // REROLL_COST
                out = {"ev": ev + extra, "g": never, "d": set(), "X": X, "cost": cost, "val": val, "free_rows": drops_f,
                       "ruled": why}
                if resid <= 0 and resid % REROLL_COST == 0 and rolls_fit(R):
                    return {"status": "confirmed_fixed", "R": R, **out}
                if crosses:                              # loot, carousels...: gold can't tell more here
                    continue
                if resid > 0 and (F or not (shop_known and shop_new)):
                    return {"status": "income", "R": 0, "income": resid, **out}
                if resid == 0 and shop_known and shop_new:
                    return {"status": "free_reroll", "R": 0, "free": True, **out}
            if crosses:
                return None
            # gold that came from no action of his: orbs, augments, traits
            for ruled, why in rules:
                resid = dg - ruled - sum(val.values()) + sum(cost.values()) + cost_xp * X
                if resid > 0 and (F or not (shop_known and shop_new)):
                    return {"status": "income", "ev": ev + extra, "g": set(), "d": set(), "R": 0, "X": X,
                            "cost": cost, "val": val, "income": resid, "free_rows": drops_f, "ruled": why}
            # the shop turned over and no gold went: free rerolls (augments, items, traits)
            if resid == 0 and shop_known and shop_new:
                return {"status": "free_reroll", "ev": ev + extra, "g": set(), "d": set(), "R": 0, "X": X,
                        "cost": cost, "val": val, "free": True}
        if fixes_max and debug is not None:
            debug.append({"a": a, "b": b, "dg": dg, "X": X, "buys": [(e.get("name", "special"), cost[id(e)]) for e in buys],
                          "sells": [(e["name"], e.get("star"), val[id(e)]) for e in sells],
                          "shop_new": shop_new, "shop_known": shop_known, "planning": rb.get("planning")})
        return {"status": "unexplained", "ev": ev + extra, "free_rows": drops_f} if fixes_max else None

    def gold_fall(j: int) -> int:
        """Gold lost from the last reading before row j to the one at or after it."""
        before = next((gold[q] for q in range(j - 1, -1, -1) if gold[q] is not None), None)
        after = next((gold[q] for q in range(j, n) if gold[q] is not None), None)
        return 0 if before is None or after is None else before - after

    def shop_stands(b: int) -> bool:
        """The shop at row b is still the same, card for card, at the next reading."""
        j = next((i for i in range(b + 1, min(n, b + 4)) if shops[i] is not None), None)
        return j is not None and all(x == y for x, y in zip(shops[b][:SPECIAL_SLOT], shops[j][:SPECIAL_SLOT]))

    def date_wide(e: dict) -> bool:
        """
        A unit that came or went while his units were out of view, dated by the only two readings in that
        time whose gold closes with it and not without it. False when there are none or several.
        """
        first, last, hits = e["_srow"], e["_row"], []
        read = [i for i in range(first, last + 1) if gold[i] is not None and shops[i] is not None and _round(rows[i]) is not None]
        for i, j in zip(read, read[1:]):
            if gold[i] == gold[j] or (i, j) == (first, last):
                continue
            e["_srow"], e["_row"] = i, n
            if not solve(i, j, 0):
                e["_row"] = j
                if solve(i, j, 0):
                    hits.append((i, j))
        e["_srow"], e["_row"] = first, last
        if len(hits) != 1:
            return False
        (e["_srow"], e["_row"]), e["unit_frame"] = hits[0], e["frame"]
        e["state_frame"], e["frame"] = rows[e["_srow"]]["frame"], rows[e["_row"]]["frame"]
        dated.update(hits[0])
        return True

    leak = 0
    stats["dated_out_of_view"] = sum(date_wide(e) for e in wide_events())
    checkpoints = gold_checkpoints()

    # stretches: from one gold checkpoint to the next of the same round; one that does not close
    # exactly is extended over the next checkpoints (the gold counter updates a moment after a
    # sale or buy shows: 4U1ElMhf6m8/game_00 frames 1555 -> 1558), else closed with fixes
    events_by_stretch, status_of = {}, {}
    k, sid, leak = 0, 0, checkpoints[0] if checkpoints else 0
    while k < len(checkpoints) - 1:
        a = checkpoints[k]
        found, m = None, k + 1
        for mm in range(k + 1, min(len(checkpoints), k + 1 + MAX_EXTEND)):
            b = checkpoints[mm]
            if (_round(rows[b]) != _round(rows[a]) and not one_round_on(a, b)) or (mm > k + 1 and rows[b]["frame"] - rows[a]["frame"] > 2 * LAG_S):
                break
            found = solve(a, b, 0)
            if not found and mm == k + 1 and shop_stands(b):
                found = solve(a, b, 0, special=True)     # not gold that fell before its reroll or card showed
            if found:
                m = mm
                break
        b = checkpoints[m]
        if found is None:
            if one_round_on(a, b):
                found = solve(a, b, MAX_FIX)
                if found is not None and "R" in found:
                    for e in found["ev"]:
                        if id(e) in found["g"]:
                            e["source"] = "between_rounds"
                else:
                    found = None
        if found is None:
            if _round(rows[b]) != _round(rows[a]):
                # between rounds income lands, so gold can't check. Units that appear here are
                # mostly free (augment rounds 2-1 / 3-2 / 4-2, carousels x-4, PvE orbs 1-3 / x-7):
                # a gain unless the shop showed its card bought here
                ev = [e for e in unit_events if a < e["_row"] <= b]
                ev += [shop_event(p, a) for p in shop_buys if a < p["row"] <= b and id(p) in linked]
                bought = [p for p in shop_buys if a < p["row"] <= b and id(p) not in linked]
                for e in ev:
                    if e["kind"] == "buy" and "slot" not in e:
                        p = next((p for p in bought if p["name"] == e["name"]), None)
                        if p is not None:
                            bought.remove(p)
                            e.update(slot=p["slot"], frame=p["frame"], state_frame=rows[max(a, p["row"] - 1)]["frame"])
                        else:
                            e["kind"], e["source"] = "gain", "between_rounds"
                found = {"status": "rounds", "ev": ev}
            else:
                found = solve(a, b, MAX_FIX)
                if found["status"] == "unexplained":
                    found = solve(a, b, MAX_FIX, special=True)
        status_of[sid] = found["status"]
        if found["status"] not in ("confirmed", "confirmed_fixed"):
            leak = b
        ev = found["ev"]
        if "R" in found:
            g, d, R, X = found["g"], found["d"], found["R"], found["X"]
            for e in ev:
                if (e.get("_late") and id(e) not in found["val"]) or e["kind"] == "reread":
                    continue
                if id(e) in g:
                    e["kind"] = "gain"
                    if e.get("_free"):
                        e["source"] = "card_stayed"
                elif id(e) in d:
                    e["kind"] = "vanished"
                elif e["kind"] == "buy":
                    e["cost"] = found["cost"][id(e)]
                elif e["kind"] == "sell":
                    e["value"] = found["val"][id(e)]
                e["confirmed"] = True
                if e.get("_late") and e["kind"] == "sell":   # sold where its gold came in
                    read = [i for i in range(a, b + 1) if gold[i] is not None]
                    j = next(((i, j) for i, j in zip(read, read[1:]) if gold[j] - gold[i] == e["value"]
                              and e["_srow"] < j <= e["_row"]), None)
                    if j is not None and j[1] < e["_row"]:
                        e["unit_frame"], e["frame"], e["state_frame"] = e["frame"], rows[j[1]]["frame"], rows[j[0]]["frame"]
                        e["_row"], e["_srow"] = j[1], j[0]
            seen = [i for i in range(a, b + 1) if shops[i] is not None]
            turns = [j for i, j in zip(seen, seen[1:]) if new_shop(i, j)]
            for j, _ in found.get("free_rows") or ():    # shops a free reroll brought are not a paid one's
                near = min(turns, key=lambda t: abs(t - j), default=None)
                if near is not None and len(turns) > R:
                    turns.remove(near)
            if found.get("free"):
                R = len(turns)
            elif len(turns) > R:                         # the paid ones are where the gold fell most
                turns = sorted(sorted(turns, key=lambda t: -gold_fall(t))[:R])
            for q, got, source in found.get("ruled") or ():
                ev.append({"kind": "income", "gold": got, "source": source, "state_frame": rows[max(a, q - 1)]["frame"],
                           "frame": rows[q]["frame"], "_row": q, "confirmed": True})
            if found.get("income"):
                ev.append({"kind": "income", "gold": found["income"], "state_frame": rows[a]["frame"],
                           "frame": rows[b]["frame"], "_row": b, "confirmed": True})
            for q in range(R):                 # rerolls where the shop turned over
                j = turns[q] if q < len(turns) else (turns[-1] if turns else b)
                ev.append({"kind": "reroll", "state_frame": rows[max(a, j - 1)]["frame"], "frame": rows[j]["frame"],
                           "_row": j, "confirmed": True, **({"burst": True} if q >= len(turns) else {}),
                           **({"free": True} if found.get("free") else {})})
            xp_rows = [i for i in range(a + 1, b + 1) if rows[i].get("level") is not None
                       and (rows[i].get("xp_current"), rows[i].get("level"))
                       != (rows[i - 1].get("xp_current"), rows[i - 1].get("level"))]
            for q in range(X):                 # XP buys where XP or the level rose
                j = xp_rows[q] if q < len(xp_rows) else (xp_rows[-1] if xp_rows else b)
                ev.append({"kind": "buy_xp", "level": rows[b].get("level"), "state_frame": rows[max(a, j - 1)]["frame"],
                           "frame": rows[j]["frame"], "_row": j, "confirmed": True})
        for j, burst in found.get("free_rows") or ():     # free rerolls the button counted down
            ev.append({"kind": "reroll", "state_frame": rows[max(a, j - 1)]["frame"], "frame": rows[j]["frame"],
                       "_row": j, "confirmed": "R" in found, "free": True, **({"burst": True} if burst else {})})
        # a new shop within the round is a reroll even where the gold can't tell which kind: free when free
        # ones were left or the gold is all accounted for without it, else taken as paid, unconfirmed.
        # Not when the free count stands still above 0: a special card's shop (Set 18's Wisps)
        if found["status"] != "rounds":
            have = Counter(e["_row"] for e in ev if e["kind"] == "reroll" and not e.get("burst"))
            seen = [i for i in range(a, b + 1) if shops[i] is not None]
            for i, j in zip(seen, seen[1:]):
                if not new_shop(i, j) or have[j] or (button[i] and button[i] == button[j]):
                    continue
                ev.append({"kind": "reroll", "state_frame": rows[max(a, j - 1)]["frame"], "frame": rows[j]["frame"],
                           "_row": j, "confirmed": False,
                           **({"free": True} if has_free[i] or ("R" in found and button[i] != 0) else {})})
                stats["reroll_shop_only"] += 1
        for e in ev:
            if e.pop("_free", None) and e["kind"] == "buy" and "R" not in found:      # gold can't tell: the shop does
                e["kind"], e["source"] = "gain", "card_stayed"
        events_by_stretch[sid] = ev
        k, sid = m, sid + 1
    # 3. units read only in planning: a card bought mid-fight is a buy found by the shop whose unit
    # shows up at the next planning frame (linked, not bought twice); a unit gone at the next
    # planning frame whose sell value came in as unexplained gold during the fight was sold then
    every = [e for ev in events_by_stretch.values() for e in ev]
    unseen = [e for e in every if e["kind"] == "buy" and e.get("unit_unseen")]
    income = [e for e in every if e["kind"] == "income" and not e.get("source")]
    drop = set()

    for e in unit_events:
        if e.get("confirmed") or "_srow" not in e:
            continue
        if e["kind"] in ("buy", "gain"):
            p = next((p for p in unseen if p["name"] == e["name"] and e["_srow"] < p["_row"] <= e["_row"]), None)
            if p is not None:
                unseen.remove(p)
                p.pop("unit_unseen", None)
                p["to"], p["unit_frame"] = e.get("to"), e["frame"]
                drop.add(id(e))
                stats["linked_buy"] += 1
    late = [e for e in unit_events if e["kind"] in ("sell", "vanished") and not e.get("confirmed") and "_srow" in e]
    # a unit bought mid-fight that no bench reading shows, nor the next planning frame as one more copy: it may
    # have been sold in the same fight (eUOJYk4MKaY/game_00 2036: Xayah, then five sales for 5 gold)
    planned = [i for i in range(n) if plan_snaps[i] is not None]

    def copies_at(i: int | None, name: str) -> int:
        return 0 if i is None else sum(WEIGHT.get(star, 1) for nm, star, _ in plan_snaps[i] if nm == name)
    for p in unseen:
        if p.get("unit_unseen") and not rows[p["_row"]].get("planning"):
            before = next((i for i in reversed(planned) if i < p["_row"]), None)
            after = next((i for i in planned if i > p["_row"]), None)
            if after is not None and copies_at(after, p["name"]) <= copies_at(before, p["name"]):
                late.append({"kind": "sell", "name": p["name"], "star": 1, "from": None, "frame": rows[after]["frame"],
                             "state_frame": p["frame"], "_srow": p["_row"], "_row": after})
    worth = {id(e): price_of(e) for e in late}

    def could_sell_at(e: dict, j: int) -> bool:
        """Whether gold that came in at row j can be this unit's: a unit on the board can't be sold while it fights."""
        if not e["_srow"] < j <= e["_row"]:
            # the gold can show a reading before the unit is seen gone (ev6dfSvJuJ8/game_04 24260)
            if j != e["_srow"] or rows[e["_row"]]["frame"] - rows[j]["frame"] > GOLD_FIRST:
                return False
        if e["from"] is None or e["from"][0] != "h" or rows[j].get("planning"):
            return True
        last = next((i for i in range(j, e["_srow"], -1) if plan_snaps[i] is not None), None)
        return last is not None and not any(u[0] == e["name"] and u[2] == tuple(e["from"]) for u in plan_snaps[last])

    row_of = {r["frame"]: i for i, r in enumerate(rows)}
    on_bench = [Counter(u["name"] for u in r.get("bench") or [])
                if (r.get("bench_read") or snaps[i] is not None) and not sell_panel(r) else None for i, r in enumerate(rows)]

    def left_bench(name: str, g: dict) -> list[int] | None:
        """
        The frames at which the bench reading shows copies of a champion leaving as this gold came in: [] when it
        shows them still there after (or none there before), None when it can't tell.
        """
        i, j = row_of[g["state_frame"]], g["_row"]
        near = [q for q in range(max(0, i - LEFT_LOOK), min(n, j + LEFT_LOOK + 1)) if on_bench[q] is not None
                and rows[i]["frame"] - LEFT_LOOK <= rows[q]["frame"] <= rows[j]["frame"] + LEFT_LOOK]
        before, after = [on_bench[q][name] for q in near if q <= i], [on_bench[q][name] for q in near if q >= j]
        if len(before) < 2 or len(after) < 2 or any(p["name"] == name and i - LEFT_LOOK < p["row"] <= j + LEFT_LOOK for p in shop_buys):
            return None
        out, high = [], max(before)
        for c in range(1, high - min(after) + 1):          # gone from here on (one reading of it back is allowed)
            at = next((q for k, q in enumerate(near) if on_bench[q][name] <= high - c
                       and sum(on_bench[x][name] > high - c for x in near[k:]) <= 1), None)
            if at is not None:
                out.append(rows[at]["frame"])
        return out

    def sales_for(g: dict) -> list[tuple]:
        """
        The sets of gone units whose prices add up to a gold rise (up to SALES_AT_ONCE), fewest first. Not a
        bench unit the bench shows standing on; when it shows some leaving, only the set that left nearest.
        """
        may = [e for e in late if id(e) not in drop and could_sell_at(e, g["_row"])]
        fell = {e["name"]: left_bench(e["name"], g) for e in may if e["from"] is not None and e["from"][0] == "s"}
        may = [e for e in may if e["from"] is None or e["from"][0] != "s" or fell[e["name"]] != []]
        out, kinds, seen = [], set(), []
        for size in range(1, (1 if g.get("_panel") else SALES_AT_ONCE) + 1):       # the panel prices one unit
            for sold in combinations(may, size):
                what = tuple(sorted((e["name"], e.get("star", 1)) for e in sold))      # two Azirs: one answer
                if what in kinds or sum(worth[id(e)] for e in sold) != g["gold"]:
                    continue
                kinds.add(what), out.append(sold)
                if any(e["from"] is None or e["from"][0] != "s" for e in sold):
                    continue
                off = []
                for nm, c in Counter(e["name"] for e in sold).items():
                    d = sorted(abs(f - rows[g["_row"]]["frame"]) for f in fell[nm] or ())
                    off += d[:c] if len(d) >= c else [None]
                if None not in off:
                    seen.append((max(off), sold))
        g["_seen"] = bool(seen)
        return [sold for d, sold in seen if d == min(x for x, _ in seen)] or out

    # sales the sell panel proves that no sale above accounts for: taken out of the assumed income
    facts = panel_sales(rows, gold) if panels else []
    sold_at = [(e["value"], row_of[e["state_frame"]], e["_row"]) for e in every if e["kind"] == "sell" and e.get("value")]
    for f in list(facts):
        i, q, price = f
        x = next((x for x in sold_at if x[0] == price and x[1] <= q and x[2] >= i - 1), None)
        if x is not None:
            sold_at.remove(x), facts.remove(f)

    def held_unit(i: int, q: int, price: int) -> dict | None:
        """The unit in the hand at row i, gone by row q: a unit gone later at that price, or one only glimpsed."""
        may = [e for e in late if id(e) not in drop and worth[id(e)] == price and could_sell_at(e, q)]
        g = {"state_frame": rows[max(0, i - 1)]["frame"], "_row": q}
        may = [e for e in may if e["from"] is None or e["from"][0] != "s" or left_bench(e["name"], g) != []]
        seen = [e for e in may if e["from"] is not None and e["from"][0] == "s" and left_bench(e["name"], g)]
        hand = rows[i].get("in_hand")                   # the slot he took it from (src/state/in_hand.py)
        if hand and hand["name"] in game.champions:
            star = next((s for s in ([hand["star"]] if hand.get("star") else (1, 2, 3))
                         if sell_value(game.cost(hand["name"]), s) == price), None)
            if star:
                return (next((e for e in may if e["name"] == hand["name"]), None)
                        or {"name": hand["name"], "star": star, "from": ["s", hand["slot"]]})
        if len({e["name"] for e in seen}) == 1:
            return seen[0]
        after, last = Counter(u["name"] for u in rows[q].get("bench") or []), {}
        for k in range(max(0, i - PANEL_LOOK), q):
            if rows[i]["frame"] - rows[k]["frame"] > PANEL_LOOK:
                continue
            for u, c in Counter(u["name"] for u in rows[k].get("bench") or [] if u.get("star") in (None, 1)).items():
                if c > after[u] and u not in skip and sell_value(game.cost(u), 1) == price:
                    last[u] = k
        late_by = {e["name"]: e for e in may}
        best = [u for u, k in last.items() if k == max(last.values())]
        if len(best) == 1:
            return late_by.get(best[0]) or {"name": best[0], "star": 1, "from": None}
        return may[0] if len(late_by) == 1 else None

    nameless = []
    for i, q, price in facts:
        g = next((g for g in income if row_of[g["state_frame"]] <= q <= g["_row"] and g["gold"] >= price), None)
        if g is None:
            continue
        e = held_unit(i, q, price) or {"name": None, "from": None}
        home = next(ev for ev in events_by_stretch.values() if any(x is g for x in ev))
        home.append({"kind": "sell", "name": e["name"], "star": e.get("star"), "value": price, "from": e["from"],
                     "state_frame": rows[max(0, i - 1)]["frame"], "frame": rows[q]["frame"], "_row": q, "confirmed": True,
                     "linked": True, "source": "sell_panel"})
        if "_srow" in e:
            home[-1].update(unit_frame=e["frame"], unit_state_frame=e["state_frame"])
            drop.add(id(e))
        elif e["name"] is None:
            nameless.append((home[-1], {"gold": price, "state_frame": home[-1]["state_frame"], "_row": q, "_panel": True}))
        stats["panel_sell"] += 1
        g["gold"] -= price
        if not g["gold"]:
            income.remove(g), home.remove(g)
    # gold rises and the units that may explain them, in groups that share units: when a group's rises use
    # up all its units, each was sold, even if equal prices leave open which came first
    # (a sale the panel proved without a name takes part: of two 5-costs gone and two sales at 5, both were sold)
    groups = []
    for g in income + [g for _, g in nameless]:
        ids = {id(e) for sold in sales_for(g) for e in sold}
        if ids:
            near = [x for x in groups if x & ids]
            groups = [x for x in groups if not x & ids] + [ids.union(*near)]
    found_sales, named = [], []
    # the gold rises only one set of gone units can explain first, each leaving fewer for the rest
    while True:
        fits = [(g, sales_for(g)) for g in income + [g for _, g in nameless]]
        fits = sorted(((g, f) for g, f in fits if f),
                      key=lambda x: (len(x[1]), bool(x[0].get("_panel")), len(x[1][0]), x[0]["_row"]))
        if not fits:
            break
        g, sets = fits[0]
        if g.get("_panel"):
            x = next(x for x, y in nameless if y is g)
            nameless = [t for t in nameless if t[1] is not g]
            named.append((x, sets[0][0], len(sets) == 1))
            drop.add(id(sets[0][0]))
            continue
        income.remove(g)
        gold_in = g.pop("gold")
        _, home = next((q, ev) for q, ev in events_by_stretch.items() if any(e is g for e in ev))
        # sure when nothing else fits it, unless monsters drop gold (PvE rounds)
        rnd = _round(rows[g["_row"]])
        sure = len(sets) == 1 and (g.pop("_seen", False) or not (rnd is not None and is_pve(rnd)))
        for q, e in enumerate(sets[0]):
            x = g if q == 0 else dict(g)
            x.update(kind="sell", name=e["name"], star=e.get("star", 1), value=worth[id(e)], unit_frame=e["frame"],
                     unit_state_frame=e["state_frame"], linked=sure, **{"from": e["from"]})
            found_sales.append((id(e), x, rnd is not None and is_pve(rnd)))
            if q:
                home.append(x)
            drop.add(id(e))
        assert gold_in == sum(worth[id(e)] for e in sets[0])
        stats["linked_sell"] += len(sets[0])
    for u, x, pve in found_sales:
        if not pve and all(q in drop for q in next((ids for ids in groups if u in ids), {None})):
            x["linked"] = True
    for x, e, sure in named:
        if sure or all(q in drop for q in next((ids for ids in groups if id(e) in ids), {None})):
            x.update(name=e["name"], star=e.get("star", 1), unit_frame=e["frame"], unit_state_frame=e["state_frame"],
                     **{"from": e["from"]})
        else:
            drop.discard(id(e))                         # one of several: sold, but which stays open
    # a stretch whose assumed income turned out to be such sales is proven with them: a unit sold and a card
    # bought with its gold at the same moment (4U1ElMhf6m8/game_04 18851: Aphelios for Ahri)
    for sid, ev in events_by_stretch.items():
        if status_of.get(sid) == "income" and not any(e["kind"] == "income" and not e.get("source") for e in ev):
            if all(e.get("linked") for e in ev if any(e is x for _, x, _ in found_sales) or e.get("source") == "sell_panel"):
                status_of[sid] = "linked"
    for sid in list(events_by_stretch):
        events_by_stretch[sid] = [e for e in events_by_stretch[sid] if id(e) not in drop]
    placed = {id(e) for ev in events_by_stretch.values() for e in ev}
    loose = [e for e in unit_events if id(e) not in placed and id(e) not in drop]      # before the first / after the last gold reading
    if loose:
        events_by_stretch[None] = loose

    # one champion turning into another at the same spot, with no gold to show a sale and a
    # purchase, is a reading change (Lg5Nucgkfqo/game_04 18154: bench slot 6 Leona -> Rakan).
    # Also when the two cost the same, so a sale and a buy close the gold: if the shop shows the same
    # cards before and after, the "bought" champion's card among them, nothing was bought (test-coverage
    # pass, 2026-12-05; knB6dE8Rbgg/game_08 44549: Lux -> Draven at 0 gold, Draven's card still there).
    # The card must be in view: an unread slot and an empty one both read None (vzUwGQ4GxFQ/game_03 18621:
    # the cursor hid Ahri's card, then Ahri bought with Soraka's gold)
    def no_card_bought(y: dict) -> bool:
        if y.get("slot") is not None or "_srow" not in y:
            return False
        before, after = shops[y["_srow"]], shops[y["_row"]]
        return (before is not None and before == after and y["name"] in before
                or never_offered(rows, shops, y["name"], y["_srow"], y["_row"]))

    for ev in events_by_stretch.values():
        gone = [e for e in ev if e["kind"] in ("vanished", "sell")]
        new_ = [e for e in ev if e["kind"] in ("gain", "buy")]
        for x in gone:
            y = next((y for y in new_ if y.get("to") == x.get("from") and y["frame"] == x["frame"]
                      and y["kind"] != "reread"
                      and ((x["kind"] == "vanished" or not x.get("confirmed"))
                           and (y["kind"] == "gain" or not y.get("confirmed"))
                           or (x["kind"] == "sell" and y["kind"] == "buy" and x.get("value") is not None
                               and x.get("value") == y.get("cost") and no_card_bought(y)))), None)
            if y is not None:
                if x["kind"] == "sell" and x.get("confirmed"):
                    stats["reread_shop_unchanged"] += 1
                for e in (x, y):
                    e["kind"], e["confirmed"] = "reread", False
                    e.pop("value", None), e.pop("cost", None)
    def rolled_as_shown(e: dict) -> bool:
        """
        The shop turned over at this reroll, and the button says it was free (its count fell) or paid (0 left);
        with the button covered, the gold right around it does: standing still over this and the next reading,
        or down by exactly a reroll.
        """
        j = e["_row"]
        i = next((q for q in range(j - 1, -1, -1) if shops[q] is not None), None)
        if i is None or shops[j] is None or not new_shop(i, j):
            return False
        if button[i] is not None and button[j] is not None:
            # the button at 0 says a roll costs gold, not that he rolled: a shop out of view for long may have been
            # replaced by the game meanwhile (an item choice, a carousel)
            return (button[j] < button[i] if e.get("free")
                    else button[i] == 0 and rows[j]["frame"] - rows[i]["frame"] <= SHOP_GAP)
        k = next((q for q in range(j + 1, min(n, j + 4)) if gold[q] is not None), None)
        if k is None or gold[i] is None or gold[j] is None or _round(rows[i]) != _round(rows[k]):
            return False
        return gold[i] == gold[j] == gold[k] if e.get("free") else gold[i] - gold[j] == REROLL_COST

    def xp_as_shown(e: dict) -> bool:
        """The XP rose by one purchase at this row, not at a round's start, as gold went down."""
        j = e["_row"]
        i = next((q for q in range(j - 1, -1, -1) if gold[q] is not None and rows[q].get("level") is not None), None)
        return (i is not None and gold[j] is not None and gold[j] < gold[i] and _round(rows[i]) == _round(rows[j])
                and _xp_gain(rows[i], rows[j], need) == XP_PER_BUY)

    for st in status_of.values():
        stats[f"stretch_{st}"] += 1
    for sid, ev in events_by_stretch.items():
        st = status_of.get(sid, "no_gold") if sid is not None else "no_gold"
        for e in ev:
            e.setdefault("confirmed", False)
            e["stretch"] = sid
            # proven by the shop itself: the slot read as empty, a new shop with the reroll button in view, a
            # unit that came while the shop never offered it, or one that changed spots with no other copy to be had
            if not (e["confirmed"] and st in ("confirmed", "confirmed_fixed")) and (
                    (e["kind"] == "buy" and e.get("_shop_seen")) or (e["kind"] == "reroll" and rolled_as_shown(e))
                    or (e["kind"] == "buy_xp" and xp_as_shown(e))
                    or (e["kind"] == "gain" and "_srow" in e and never_offered(rows, shops, e["name"], e["_srow"], e["_row"]))
                    or (e["kind"] in MOVES and "_srow" in e and (
                        e.get("star", 1) > 1 or never_offered(rows, shops, e["name"], e["_srow"], e["_row"])))):
                e["confirmed"] = e["linked"] = True
                if e["kind"] == "gain":
                    e.setdefault("source", "never_offered")
                if e["kind"] == "buy":
                    e.setdefault("cost", game.cost(e["name"]) * WEIGHT[e.get("star", 1)])
            e["check"] = "linked" if e.pop("linked", False) else st
            if e["kind"] == "buy" and e.get("slot") is None and "_srow" in e and never_offered(rows, shops, e["name"], e["_srow"], e["_row"]):
                e["no_card"] = True                         # the gold may close, but the shop never had its card
            actions.append(e)
    # a sale without a name (the sell panel's price, then that gold) and a unit of that price gone without gold
    # shortly before, or over that time: carried to the panel, one sale. Units on the board aren't sold in a fight
    for x in [e for e in actions if e["kind"] == "sell" and not e.get("name")]:
        may = []
        for e in actions:
            if (e["kind"] != "vanished" and (e["kind"] != "sell" or proven(e))) or not e.get("name"):
                continue
            before = 0 <= x["state_frame"] - e["frame"] <= CARRY
            over = e["state_frame"] <= x["frame"] and x["state_frame"] <= e["frame"]
            if (sell_value(game.cost(e["name"]), e.get("star") or 1) == x.get("value")
                    and (before or over and (rows[row_of[x["frame"]]].get("planning") or (e.get("from") or "h")[0] == "s"))):
                may.append(e)
        if len({(e["name"], e.get("star") or 1) for e in may}) == 1:
            e = min(may, key=lambda e: abs(x["state_frame"] - e["frame"]))
            x.update(name=e["name"], star=e.get("star") or 1, unit_frame=e["frame"], unit_state_frame=e["state_frame"])
            x["from"] = e.get("from")
            actions = [a for a in actions if a is not e]
            stats["sell_carried"] += 1
    # a bench unit whose own gold came in: a rise of exactly its price, at the reading its spot is seen emptied on
    # or right after the sell panel showed that price. Loot around it leaves the stretch's gold open, not this
    read = [q for q in range(n) if gold[q] is not None]
    rises = {(x, y): gold[y] - gold[x] for x, y in zip(read, read[1:]) if gold[y] > gold[x]}
    taken = {row_of[e["frame"]] for e in actions if e["kind"] == "sell" and proven(e)}
    for e in actions:
        if e["kind"] != "sell" or e["check"] != "income" or not e.get("name") or not e.get("value") or (e.get("from") or "h")[0] != "s":
            continue
        for (x, y), up in rises.items():
            if up != e["value"] or y in taken or not e.get("_srow", row_of[e["state_frame"]]) <= x < y <= e["_row"]:
                continue
            x0 = next((q for q in range(x, max(-1, x - 3), -1) if on_bench[q] is not None), None)   # not under the panel
            leaves = (x0 is not None and on_bench[y] is not None
                      and on_bench[y][e["name"]] < on_bench[x0][e["name"]])
            if leaves or any(rows[q].get("sell_price") == up for q in range(x, y + 1)):
                e["check"], e["confirmed"] = "linked", True
                e["_row"], e["frame"], e["state_frame"] = y, rows[y]["frame"], rows[x]["frame"]
                taken.add(y)
                stats["sell_by_own_gold"] += 1
                break
    # a unit sold off the bench, seen gone only at the next settled set: when the bench reading shows it leave
    for e in actions:
        if e["kind"] != "sell" or e["check"] == "linked" or not e.get("_wide") or (e.get("from") or "h")[0] != "s":
            continue
        near = [q for q in range(row_of[e["state_frame"]], row_of[e["frame"]] + 1) if on_bench[q] is not None]
        at = next((k for k, q in enumerate(near) if k and all(
            on_bench[x][e["name"]] < on_bench[near[0]][e["name"]] for x in near[k:])), None)
        if at is not None and near[at] < row_of[e["frame"]]:
            e["unit_frame"] = e.get("unit_frame", e["frame"])
            e["_row"], e["frame"], e["state_frame"] = near[at], rows[near[at]]["frame"], rows[near[at - 1]]["frame"]
            stats["sell_dated_by_bench"] += 1
    for e in actions:                                        # dated by the settled set only: it counts from the first row that shows it
        first, at = e.pop("_shown", (None, None))
        if first is not None and e["frame"] == at:
            before = next((i for i in range(first - 1, -1, -1) if snaps[i] is not None), first)
            e["_row"], e["frame"], e["state_frame"] = first, rows[first]["frame"], max(e["state_frame"], rows[before]["frame"])
            stats["dated_first_shown"] += 1
    order = {"sell": 0, "buy": 1, "gain": 1, "buy_special": 1, "star_up": 2, "reroll": 3, "buy_xp": 4}
    actions.sort(key=lambda e: (e["_row"], order.get(e["kind"], 5)))
    for e in actions:
        e.pop("_row", None), e.pop("_srow", None), e.pop("_late", None), e.pop("_free", None), e.pop("_seen", None), e.pop("_wide", None), e.pop("_shop_seen", None)
        stats[e["kind"]] += 1
        if e["confirmed"]:
            stats[f"{e['kind']}_confirmed"] += 1
    stats["stretches"] = len(status_of)
    stats["settled_sets"] = len(settled)
    stats["snaps"] = snaps
    return actions, stats
