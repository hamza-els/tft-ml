"""
Champions read on a board that were never bought.

The unit model of 2026-12-24 called fighting Evelynns "Akali" with p up to
0.9, a whole game long. The two share the trait the panel shows, so the
trait panel doesn't object, and the cleaning's doubt (units.accounted)
spares a reading that sure. The game as a whole tells: Akali was never
bought, Evelynn eight times, and most of the "Akali" readings have Evelynn
as the model's next guess.

Changes 47 of the 461 games of Set 19. On kept frames, judged by the unit
model of 2026-12-30 where it is sure: the new name right 35 times, the old
one twice.
"""

from collections import Counter, defaultdict

MIN_READINGS = 20         # fewer say too little about a game
MIN_SHARE = 0.3           # ... of the champion's readings must have the same bought champion as next guess
MIN_P = 0.4               # ... read this surely on average: fainter ones are flickers behind effects, which the cleaning
                          # passes over; renamed, they pushed real units off their hexes
P_MAX = 0.79              # a renamed reading is never a sure one (units.P_SURE)


def name_never_bought(rows: list[dict], bought: list | None, game) -> tuple[list[dict], int]:
    """
    Board and bench readings (units_raw, bench_raw) of a champion never
    bought this game are given the bought champion that is most often their
    next guess. A champion the game handed out (a carousel, loot) keeps its
    name: the model reads it without such a second thought. A reading whose
    own next guesses hold a bought champion gets that one instead.

    bought: per row, the champions bought on it (events.bought_by_row).
    Returns (rows, the readings renamed); rows that change are copies.
    """
    owned = {n for names in bought or () for n in names or ()}
    if not owned:
        return rows, 0
    keep = owned | set(game.extra_units if game is not None else ())
    n, p, second = Counter(), Counter(), defaultdict(Counter)
    for row in rows:
        for u in (row.get("units_raw") or []) + (row.get("bench_raw") or []):
            name = u.get("name")
            if name and name not in keep and not name.startswith("_"):
                n[name] += 1
                p[name] += u.get("p") or 0
                if u.get("alt"):
                    second[name][u["alt"][0][0]] += 1
    is_really = {}
    for name, count in n.items():
        other, times = max(second[name].items(), key=lambda x: (x[1], x[0]), default=(None, 0))
        if count >= MIN_READINGS and other in owned and times >= MIN_SHARE * count and p[name] >= MIN_P * count:
            is_really[name] = other
    if not is_really:
        return rows, 0
    out, renamed = [], 0
    for row in rows:
        new = {}
        for part in ("units_raw", "bench_raw"):
            if any(u.get("name") in is_really for u in row.get(part) or ()):
                new[part] = [_as(u, next((a[0] for a in u.get("alt") or () if a[0] in owned), is_really[u["name"]])) if u.get("name") in is_really else u for u in row[part]]
                renamed += sum(u.get("name") in is_really for u in row[part])
        out.append({**row, **new} if new else row)
    return out, renamed


def _as(u: dict, name: str) -> dict:
    return {**{k: v for k, v in u.items() if k not in ("alt", "form")}, "name": name, "p": min(u.get("p") or 0, P_MAX),
            "renamed": u["name"]}
