"""
Game events worked out from the readings, for cleaning and for the gameplay
model's actions (Hamza, 2026-11-24).

purchases(rows): champions bought from the shop. A card is bought when its
slot turns empty while the other cards stay as they were (a reroll changes
them all), stays empty on the next shop reading (or that reading is a new
shop: a reroll right after the buy), and, where gold is read
before and after, gold dropped by exactly the cost of the cards bought
there. The shop showing no card at all is not read as purchases: that is
the sell panel (a unit being dragged) or a hidden shop.
"""

from collections import Counter

GOLD_LOOK = 4          # rows either side searched for a gold reading
MISREAD = 2            # readings a card can show a wrong name
STAY_GONE = 3          # readings a slot must stay empty when the gold fell by less than its card's cost
GOLD_LAG = 8           # frames (4 s): the gold counter can drop this late after the card empties


def _shop(row: dict) -> list | None:
    """
    The shop's 5 slots, or None where it can't be compared (hidden, or the sell panel). With the slots' kinds
    read (shop_kinds, src/vision/shop_cards.py) a bought-out shop is a shop, and a Wisp or an empty slot
    never holds a champion, whatever its name read as.
    """
    slots, kinds = row.get("shop_slots") or [], row.get("shop_kinds")
    if not row.get("shop_visible") or len(slots) != 5:
        return None
    if kinds:
        slots = [None if k in ("special", "empty") else s for s, k in zip(slots, kinds)]
        if not any(slots) and not all(k in ("special", "empty") for k in kinds):
            return None
    elif not any(slots):
        return None
    return list(slots)


def read_shops(rows: list[dict]) -> list:
    """
    Per row the shop's 5 slots (None: not a shop), one-off misread names corrected, and a card that can't be
    read just now (the cursor on it, its name unread) taken as the one last seen there while the other cards
    stand: bought means the slot reads as empty.
    """
    out = steady_cards([_shop(r) for r in rows])
    last = None
    for r, s in zip(rows, out):
        if s is None:
            continue
        kinds = r.get("shop_kinds")
        if kinds and last is not None:
            both = [(x, y) for x, y in zip(last, s) if x and y]
            if both and all(x == y for x, y in both):
                for k in range(5):
                    if s[k] is None and kinds[k] in (None, "champion"):
                        s[k] = last[k]
        last = s
    return out


def steady_cards(shops: list) -> list:
    """
    A card's name can't change while the rest of the shop stands: a slot that shows another champion for at
    most MISREAD readings, between a card seen before it and the same card or an empty slot after, was
    misread (under the cursor, in the hand: 4U1ElMhf6m8/game_04 19787, Maokai's card read as Akali on
    the frame before it left). shops: per row its 5 slots or None. Returns a corrected copy.
    """
    out = [None if s is None else list(s) for s in shops]
    seen = [i for i, s in enumerate(out) if s is not None]
    for n in range(2, len(seen)):
        for k in range(5):
            x = out[seen[n - 2]][k]
            if not x or x != out[seen[n - 1]][k] or out[seen[n]][k] in (x, None):
                continue
            run = [seen[n]]
            for i in seen[n + 1:n + 1 + MISREAD]:
                if out[i][k] in (x, None):
                    break
                run.append(i)
            else:
                continue
            after = out[i][k]
            shown = [out[seen[n - 1]]] + [out[q] for q in run] + [out[i]]
            rest = [[s[q] for q in range(5) if q != k] for s in shown]
            stands = all(not (c and d and c != d) and not (d and not c) for a, b in zip(rest, rest[1:]) for c, d in zip(a, b))
            if len(run) > MISREAD or not stands or sum(1 for c in rest[-1] if c) < 2:
                continue
            if after is None and k == 4:
                continue                                       # the last slot refills by itself (Wisps)
            for q in run:
                out[q][k] = x
    return out


def _gold_near(rows: list[dict], i: int, step: int) -> float | None:
    for j in range(i, max(-1, i - GOLD_LOOK) if step < 0 else min(len(rows), i + GOLD_LOOK), step):
        if rows[j].get("gold") is not None and rows[j].get("shop_visible"):
            return rows[j]["gold"]
    return None


def _gone_for_good(shops: list[tuple], n: int, gone: list[int]) -> bool:
    """
    The slots emptied at reading n stay empty for STAY_GONE more readings and to the end of that shop. With
    gold down by less than the cards' cost: bought at the same moment as something was sold
    (ev6dfSvJuJ8/game_04 21940), not covered by the cursor.
    """
    shop, stood = shops[n][1], 0
    for _, s in shops[n + 1:]:
        if any(x and y and x != y for x, y in zip(shop, s)):
            break                                          # the next shop
        if any(s[k] for k in gone):
            return False
        stood += 1
    return stood >= STAY_GONE


def purchases(rows: list[dict], game) -> list[dict]:
    """
    Champions bought, in frame order: {"row": index of the first row showing
    the empty slot, "frame", "name", "slot", "confirmed": gold dropped by the
    cards' cost (False: gold not read around it), "seen": the slot was read as empty}. rows: one game's rows in
    frame order (all of them, not only planning: units can be bought in combat).
    """
    shops = [(i, s) for i, s in enumerate(read_shops(rows)) if s is not None]
    out = []
    for n in range(1, len(shops)):
        (i0, a), (i1, b) = shops[n - 1], shops[n]
        c = shops[n + 1][1] if n + 1 < len(shops) else [None] * 5
        if n + 1 == len(shops) and not rows[i1].get("shop_kinds"):
            break
        # the slot stays empty on the next shop reading, or the next reading is a new shop (a reroll
        # or the next round's shop: 3+ slots changed or refilled); a card bought right before a reroll
        # was dropped before (SZZrxLQq_gI/game_01 5963: Azir bought, gold 74 -> 71, rerolled next frame)
        new_shop = sum(1 for k in range(5) if c[k] and c[k] != b[k]) >= 3
        kinds = rows[i1].get("shop_kinds") or [None] * 5
        gone = [k for k in range(5) if a[k] and b[k] is None and (c[k] is None or new_shop or kinds[k] == "empty")]
        if not gone:
            continue
        if any(a[k] != b[k] for k in range(5) if k not in gone and a[k] and b[k]):
            continue                                       # other cards changed: a reroll
        if sum(1 for k in range(5) if a[k] is None and b[k]) >= 3:
            continue                                       # empty slots filled: a new shop, its empty slot a special card
        names = [a[k] for k in gone]
        try:
            cost = sum(game.cost(nm) for nm in names)
        except (KeyError, ValueError):
            continue                                       # not a champion name (OCR misread)
        before, after = _gold_near(rows, i0, -1), _gold_near(rows, i1, 1)
        confirmed = before is not None and after is not None and before - after == cost
        # only a purchase empties a slot (a new shop comes full): read as empty, the gold needn't say so
        seen = all(kinds[k] == "empty" for k in gone)
        if not seen and before is not None and after is not None and not confirmed and before - after < cost:
            # the gold counter can lag the card (knB6dE8Rbgg/game_07 37907: one Gromp card empty,
            # gold 7; next frame the second card empty and gold 3): kept if it drops enough soon after
            late = [r["gold"] for r in rows[i1 + 1:i1 + 1 + 4 * GOLD_LAG]
                    if r["frame"] - rows[i1]["frame"] <= GOLD_LAG and r.get("gold") is not None and r.get("shop_visible")]
            if not any(before - g >= cost for g in late) and not (before > after and _gone_for_good(shops, n, gone)):
                continue                                   # gold didn't drop enough: not bought
        for k, nm in zip(gone, names):
            out.append({"row": i1, "frame": rows[i1]["frame"], "name": nm, "slot": k, "confirmed": confirmed, "seen": seen,
                        "_i0": i0, "_cost": game.cost(nm)})
    # cards bought a moment apart whose gold dropped as one (the counter lagging): confirmed together
    for a in range(len(out)):
        if out[a]["confirmed"]:
            continue
        for b in range(a + 1, len(out)):
            if out[b]["frame"] - out[a]["frame"] > GOLD_LAG:
                break
            group = out[a:b + 1]
            before, after = _gold_near(rows, out[a]["_i0"], -1), _gold_near(rows, out[b]["row"], 1)
            if before is not None and after is not None and before - after == sum(p["_cost"] for p in group):
                for p in group:
                    p["confirmed"] = True
                break
    for p in out:
        p.pop("_i0"), p.pop("_cost")
    return out


def bought_by_row(rows: list[dict], game) -> list[list[str]]:
    """Per row, the champions bought on it (purchases())."""
    out = [[] for _ in rows]
    for p in purchases(rows, game):
        out[p["row"]].append(p["name"])
    return out
