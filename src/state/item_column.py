"""
The item column over time (Hamza's checks, 2026-12-25). A slot under the mouse cursor, lit up or with a tooltip on it reads
as None though the item still lies there; and an item in his hand is still his ("it should be considered on the
bench/column, since that is the true state of the game").
"""

from collections import Counter

NEAR = 120           # frames (1 min) to the reading a slot is filled from
HOLD = 40            # frames (20 s) an item can be in his hand
UNSEEN = 4           # frames (2 s) without a look at the units that say nothing about when an item landed on one


def _fits(column: list, whole: list) -> list | None:
    """The column with its unread slots named after a wholly read one: the same slots, or that column without one item."""
    if len(column) == len(whole):
        return list(whole) if all(a in (None, b) for a, b in zip(column, whole)) else None
    if len(column) != len(whole) - 1:
        return None
    ways = {tuple(whole[:k] + whole[k + 1:]) for k in range(len(whole))}
    ways = [w for w in ways if all(a in (None, b) for a, b in zip(column, w))]
    return list(ways[0]) if len(ways) == 1 else None            # two ways: which item is missing can't be told


def fill_column(rows: list[dict], game=None) -> list[list | None]:
    """Per row (frame order) its bench_items with unread slots named from the nearest whole reading before, else after.
    game: items with a second name get their one name."""
    one = game.canonical_item if game is not None else (lambda n: n)
    out = [None if r.get("bench_items") is None else [one(n) for n in r["bench_items"]] for r in rows]
    for order in (range(len(rows)), range(len(rows) - 1, -1, -1)):
        whole = None
        for i in order:
            if out[i] is None:
                continue
            if None in out[i] and whole is not None and abs(rows[i]["frame"] - rows[whole]["frame"]) <= NEAR:
                out[i] = _fits(out[i], out[whole]) or out[i]
            if None not in out[i]:
                whole = i
    return out


def items_in_hand(frames: list, columns: list[list | None], on_units: list[Counter | None], game) -> dict[int, str]:
    """
    Row -> the item in his hand: one that left the column, everything else in it unchanged, until it lies there again,
    is on a unit, or is dropped on the component it makes an item with (that one leaves the column too, the made item is
    seen later). One that is never seen again was used up or put where nobody looked: no guess. on_units: all units'
    items per row, None where they weren't read (fights): an item first seen on a unit after more than UNSEEN frames
    without a look at the units counts as held only up to the last look, as it may have lain there since. One hand: it
    is free again when a second item leaves the column.
    """
    def recipe(name: str) -> list:
        return (game.items.get(name) or {}).get("recipe") or []

    def made_with(item: str, items: Counter) -> int:
        return sum(n for x, n in items.items() if x == item or item in recipe(x))

    def named(column: list | None) -> Counter:
        return Counter(x for x in column or [] if x)

    def units_before(i: int) -> Counter:
        return next((on_units[k] for k in range(i, -1, -1) if on_units[k] is not None), Counter())

    def combined(item: str, i: int, j: int, had: Counter) -> bool:
        """The column lost a second item at row j, and what the two make turns up later."""
        gone = list((named(columns[i]) - named(columns[j])).elements())
        if None in columns[j] or len(gone) != 1 or len(columns[j]) != len(columns[i]) - 1:
            return False
        made = {x for x in game.items if sorted(recipe(x)) == sorted([item, gone[0]])}
        for k in range(j, len(columns)):
            if frames[k] - frames[j] > HOLD:
                break
            if any(named(columns[k])[x] > named(columns[i])[x] or (on_units[k] or Counter())[x] > had[x] for x in made):
                return True
        return False

    out: dict[int, str] = {}
    last = None                                                 # the last wholly read column
    for i, column in enumerate(columns):
        if column is None or None in column:
            continue
        before, last = last, i
        if before is None or len(column) != len(columns[before]) - 1 or _fits(list(column), columns[before]) is None:
            continue
        item = next(iter((Counter(columns[before]) - Counter(column)).elements()))
        units = units_before(before)
        had, lay = made_with(item, units), made_with(item, Counter(column))
        seen = i - 1                                            # the last row that shows he still held it
        free = len(columns)                                     # the row a second item left the column: the hand was free
        for j in range(i, len(columns)):
            if frames[j] - frames[i] > HOLD:
                break
            if not column and columns[j]:                       # all of it gone and back: the Team Planner darkened it
                break
            if made_with(item, named(columns[j])) > lay or (j > i and columns[j] is not None and combined(item, i, j, units)):
                out.update({k: item for k in range(i, min(j, free))})
                break
            if columns[j] is not None and None not in columns[j] and Counter(column) - Counter(columns[j]):
                free = min(free, j)
            if on_units[j] is not None:
                if made_with(item, on_units[j]) > had:
                    end = j if frames[j] - frames[max(seen, before)] <= UNSEEN else seen + 1
                    out.update({k: item for k in range(i, min(end, free))})
                    break
                seen = j
    return out
