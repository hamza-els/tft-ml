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


def in_hand(rows: list[dict]) -> dict[int, dict]:
    """Raw rows of one game (frame order) -> {row index: {"slot", "name", "p", "star" where read}} for the panel's rows."""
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
            if unit:
                out.update({k: {"slot": slot, **unit} for k in range(i, j + 1)})
        i = j + 1
    return out
