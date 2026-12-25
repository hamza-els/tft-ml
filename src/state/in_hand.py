"""
The unit he holds while the sell panel is up. The game frames the slot under the cursor (src/vision/grab.py); as the panel
opens that is the slot he picked the unit up from, so it is the unit the bench showed there a moment before, bar or not.
Names sales of units that stood on the bench for a second only (loot dropped in a fight: 23 of the 40 unproven sales of
three Set 19 games had no name), and tells which of several units of one price was sold.
"""

from src.vision.bench import BENCH_OBJECTS

OPENING = 2          # rows of the panel on which the framed slot is the one he took the unit from
BACK = 8             # frames (4 s) before the panel in which the slot must have been read
P_MIN = 0.6          # certainty of a reading that counts


def _read_at(row: dict, slot: int) -> dict | None:
    """The surest reading of a champion on this slot in one row."""
    found = []
    slots = row.get("bench_slots") or []
    if slot < len(slots) and slots[slot]:
        found.append({"name": slots[slot][0], "p": slots[slot][1]})
    for u in row.get("units_raw") or row.get("bench_raw") or []:
        if u.get("at") == f"s{slot}" and u.get("name"):
            found.append({k: u[k] for k in ("name", "p", "star") if u.get(k) is not None})
    found = [f for f in found if f.get("p", 0) >= P_MIN and not f["name"].startswith("_") and f["name"] not in BENCH_OBJECTS]
    return max(found, key=lambda f: f["p"]) if found else None


def _by_price(rows: list[dict], i: int, j: int, price: int, game) -> dict | None:
    """
    The one unit selling at this price that stood on the bench before the panel opened (rows i to j) and no longer does.
    The slot framed can be the one he carries the unit over, when the frame that opened the panel wasn't lit yet.
    """
    from src.state.actions import sell_value

    def bench(k):
        return {u["at"]: u for u in rows[k]["units_raw"] if u["at"][0] == "s" and u.get("name")}
    read = [k for k in range(i, -1, -1) if rows[k].get("units_raw") is not None and rows[i]["frame"] - rows[k]["frame"] <= BACK]
    after = next((bench(k) for k in range(j, i - 1, -1) if rows[k].get("units_raw") is not None), None)
    if not read or after is None:
        return None
    before = bench(read[0])
    gone = [u for at, u in before.items() if (after.get(at) or {}).get("name") != u["name"] and u.get("star")
            and u["name"] in game.champions and sell_value(game.cost(u["name"]), u["star"]) == price]
    return {"slot": int(gone[0]["at"][1:]), **{k: gone[0][k] for k in ("name", "p", "star")}} if len(gone) == 1 else None


def _worth(unit: dict, price: int, game) -> bool:
    from src.state.actions import sell_value
    return unit["name"] in game.champions and any(sell_value(game.cost(unit["name"]), s) == price
                                                  for s in ([unit["star"]] if unit.get("star") else (1, 2, 3)))


def keep_held(units: list[dict], hands: dict[int, dict]) -> None:
    """
    A unit in his hand is still his (Hamza's checks, 2026-12-25): put back on the bench slot he took it from, marked
    "held", on the panel's rows where it is read nowhere. units: clean_units' rows, changed in place.
    """
    def copies(o: dict, name: str) -> int:
        return sum(u["name"] == name for u in o["bench"] + o["board"])
    last = None                                                  # the last read row without a panel
    for i, o in enumerate(units):
        hand = hands.get(i)
        if hand is None:
            last = o if o["read"] else last
            continue
        if last is None or not o["read"] or copies(o, hand["name"]) >= copies(last, hand["name"]):
            continue
        unit = next((u for u in last["bench"] if u["slot"] == hand["slot"] and u["name"] == hand["name"]), None)
        if unit is not None and all(u["slot"] != hand["slot"] for u in o["bench"]):
            o["bench"] = sorted(o["bench"] + [{**unit, "held": True}], key=lambda u: u["slot"])


def in_hand(rows: list[dict], game=None) -> dict[int, dict]:
    """
    Raw rows of one game (frame order) -> {row index: {"slot", "name", "p", "star" where read}} for the panel's rows.
    With game, a unit that can't sell at the panel's price gives way to the one that does and is gone (_by_price).
    """
    out: dict[int, dict] = {}
    i = 0
    while i < len(rows):
        price = rows[i].get("sell_price")
        if price is None:
            i += 1
            continue
        j = i
        while j + 1 < len(rows) and rows[j + 1].get("sell_price") == price:
            j += 1
        slot = next((rows[k]["grab_slot"] for k in range(i, min(j, i + OPENING - 1) + 1) if rows[k].get("grab_slot") is not None), None)
        if slot is not None:
            # latest first; the panel's own first frame counts too: the unit is only just lifted
            near = [k for k in range(i, -1, -1) if rows[i]["frame"] - rows[k]["frame"] <= BACK]
            unit = next((u for k in near if (u := _read_at(rows[k], slot))), None)
            if game is not None and (unit is None or not _worth(unit, price, game)):
                better = _by_price(rows, i, j, price, game)
                slot, unit = (better.pop("slot"), better) if better else (slot, unit)
            if unit:
                out.update({k: {"slot": slot, **unit} for k in range(i, j + 1)})
        i = j + 1
    return out
