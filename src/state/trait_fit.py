"""
Which champions are on the board, checked against the trait panel's counts (Hamza, 2026-12-23): with 7 of 8 units
read well, the traits left over name the 8th; and the change between two panels names the unit that came or went.
Design and the traits with rules of their own: docs/superpowers/specs/2026-12-23-trait-panel-design.md.

TraitFit.fit looks for the cheapest change of the readings that makes every count right: at most two units renamed,
taken off (dragged over the board) or added (no health bar found). Changing a reading costs the more the surer it is.
Nothing is changed when the panel wasn't fully read, when nothing fits, or when a second answer is about as good.
"""

from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from math import log

import numpy as np

KDA = "K/DA"                                      # adds up the stars of its champions
IGNORED = {"Collab"}                              # other champions every game
SAME = {"Rising Star": "Indie", "Superstar": "Indie"}      # Seraphine's one trait at its three stages
FLOOR = 0.003         # probability of a champion the model didn't name among its guesses
UNKNOWN = 0.01        # ...of a reading "a unit, can't tell which": it is somebody, and cheap to name
DROP, DROP_LOOSE = 4.0, 0.5       # cost of a unit read but not on the board; loose: off its hex, most likely dragged
ADD = 3.0             # ...of one on the board that wasn't read
STAR_OFF = 1.0        # ...of K/DA's stars not adding up (a star misread)
MAX_COST = 8.0        # a dearer explanation is no explanation
MARGIN = 1.0          # the next best answer must cost this much more
SURE, PLACED = 0.97, 0.9          # confidence of a reading the counts agree with, and of a unit put back where it stood
EMBLEM = 0.5          # cost of an emblem no item reading shows, once EMBLEM_BOARDS frames add up only with it
EMBLEM_BOARDS = 3     # ... (5 for several emblems at once)
EMBLEMS_MOST = 5
TRUSTED = 0.9         # a reading this sure (right 629 of 631 held out) isn't renamed to what the model never thought of
LOOK = 8              # read frames either side in which a unit without a reading is looked for


@dataclass
class Fit:
    status: str                           # confirmed, changed, ambiguous, unexplained, no panel
    names: list                           # per reading: its champion; None: not on the board
    missing: list = field(default_factory=list)      # champions on the board without a reading
    options: list = field(default_factory=list)      # ambiguous: the answers about as good, (names, missing, extra)
    extra: tuple = ()                     # traits counted once more than the units give: emblems not read


class TraitFit:
    def __init__(self, game):
        self.game = game
        traits = sorted({SAME.get(t, t) for sets in game.trait_sets.values() for s in sets for t in s} - IGNORED)
        self.index = {t: i for i, t in enumerate(traits)}
        self.kda = self.index.get(KDA)
        self.sold = [n for n in game.champions if any(game.trait_sets[n])]
        self._sold = set(self.sold)
        self.variants = [n for n, sets in game.trait_sets.items() if len(sets) > 1]
        self.code = np.random.default_rng(0).integers(1, 1 << 40, len(self.index))
        self._seen: dict[str, Fit] = {}      # boards already fitted (cleaning goes over a game twice, for its report)
        self._vectors: dict[tuple, np.ndarray] = {}      # (champion, variant) and held items -> counts; never changed in place
        self._emblems: dict[tuple, np.ndarray] = {}

    # ── counting ─────────────────────────────────────────────────────────────

    def _vector(self, name: str | None, variant: int = 0) -> np.ndarray:
        known = self._vectors.get((name, variant))
        if known is not None:
            return known
        v = np.zeros(len(self.index), np.int16)
        sets = self.game.trait_sets.get(name) or [()]
        for t in sets[min(variant, len(sets) - 1)]:
            if SAME.get(t, t) in self.index:
                v[self.index[SAME.get(t, t)]] = 1
        v.flags.writeable = False
        self._vectors[name, variant] = v
        return v

    def _emblem(self, unit: dict) -> np.ndarray:
        held = tuple(unit.get("items") or ())
        known = self._emblems.get(held)
        if known is not None:
            return known
        v = np.zeros(len(self.index), np.int16)
        for item in set(held):
            t = self.game.emblems.get(item)
            if t in self.index:
                v[self.index[t]] = 1
        v.flags.writeable = False
        self._emblems[held] = v
        return v

    def counts(self, units: list[dict], variant: int = 0) -> dict[str, int]:
        """The panel's counts for these units (K/DA: stars)."""
        total, stars = self._total([u["name"] for u in units], units, variant)
        if self.kda is not None and total[self.kda]:
            total[self.kda] = stars[0]
        return {t: int(total[i]) for t, i in self.index.items() if total[i]}

    def _total(self, names: list, units: list[dict], variant: int) -> tuple[np.ndarray, tuple[int, bool]]:
        """Units per trait, and (sum of K/DA stars, whether all of them are known)."""
        total, stars = np.zeros(len(self.index), np.int16), {}
        for n, unit in zip(names, units):
            if n is None:
                continue
            v = self._vector(n, variant)
            e = np.maximum(self._emblem(unit) - v, 0)
            clone = n in stars and n in self.game.cloned        # his emblem shows on every clone, the panel counts it once
            total += (0 if clone else e) + (v if n not in stars else 0)
            held = self.kda is not None and (v + e)[self.kda]
            stars[n] = max(stars.get(n) or 0, (unit.get("star") or 0) if held else -1)
        known = [s for s in stars.values() if s >= 0]
        return total, (sum(known), all(known))

    # ── the panel ────────────────────────────────────────────────────────────

    def _target(self, panel: dict | None):
        """(counts by trait index, -1 where not shown; how many of those are there at least, at most) or None."""
        if not panel or panel["unread"] or panel["more"] is None:
            return None
        shown = np.full(len(self.index), -1, np.int16)
        for t, n in panel["traits"].items():
            t = SAME.get(t, t)
            if t in self.index:
                shown[self.index[t]] = n
            elif t not in IGNORED:
                return None
        more = panel["more"]
        # one of the traits not shown may be Collab
        return shown, more - (more > 0 and not IGNORED & set(panel["traits"])), more

    def _fits(self, totals: np.ndarray, target) -> np.ndarray:
        """Per row of totals: do the counts agree with the panel (K/DA: possible with 1-4 stars each)."""
        shown, least, most = target
        there = shown >= 0
        if self.kda is not None:
            there = there.copy()
            there[self.kda] = False
        ok = (totals[:, there] == shown[there]).all(1)
        hidden = (totals[:, shown < 0] > 0).sum(1)
        ok &= (hidden >= least) & (hidden <= most)
        if self.kda is not None and shown[self.kda] >= 0:
            n = totals[:, self.kda]
            ok &= (n > 0) & (n <= shown[self.kda]) & (shown[self.kda] <= 4 * n)
        return ok

    def adds_up(self, units: list[dict], panel: dict | None, extra: tuple = ()) -> bool | None:
        """Do these units (and emblems known to be there, `extra`) give the panel's counts? None: no panel to ask."""
        target = self._target(panel)
        if target is not None and extra:
            target = self._without(target, extra)
        if target is None:
            return None
        own = [u["name"] for u in units]
        return any(bool(self._fits(self._total(own, units, v)[0][None], target)[0]) for v in range(2 if self.variants else 1))

    # ── fitting ──────────────────────────────────────────────────────────────

    def _without(self, target, extra: tuple):
        """The panel's counts less these emblems; None if it can't be."""
        shown = target[0].copy()
        for t in extra:
            if shown[self.index[t]] < 1:
                return None
            shown[self.index[t]] -= 1
        return shown, *target[1:]

    def emblem_missing(self, units: list[dict], panel: dict | None) -> tuple:
        """The traits (one named twice: two emblems) that make this board add up with the units as read; () if none do."""
        target = self._target(panel)
        if target is None or any(u.get("loose") or u["name"][0] == "_" for u in units):
            return ()
        own, names = [u["name"] for u in units], list(self.index)
        for v in range(2 if self.variants else 1):
            total = self._total(own, units, v)[0]
            over = np.where(target[0] >= 0, target[0] - total, 0)
            if self.kda is not None:
                over[self.kda] = 0
            if (over < 0).any() or not 0 < over.sum() <= EMBLEMS_MOST:
                continue
            extra = tuple(names[i] for i in np.flatnonzero(over) for _ in range(over[i]))
            if self._fits(total[None], self._without(target, extra))[0]:
                return extra
        return ()

    def fit(self, units: list[dict], panel: dict | None, emblems: tuple = (), barred: frozenset = frozenset()) -> Fit:
        """
        units: one frame's board readings {"name", "p", "alt", "star", "items", "loose"}; emblems: sets of traits
        that may count more than the units give (emblems held but not read), as emblem_missing returns them;
        barred: champions that can't be there yet (required_level.py), never an answer.
        """
        own = [u["name"] for u in units]
        target = self._target(panel)
        if target is None:
            return Fit("no panel", own)
        variants = range(2 if self.variants else 1)
        if not any(u.get("loose") for u in units) and any(self._fits(self._total(own, units, v)[0][None], target)[0] for v in variants):
            return Fit("confirmed", own)
        found: dict[tuple, tuple[float, tuple]] = {}
        for extra in dict.fromkeys(c for held in emblems for k in range(1, len(held)) for c in combinations(held, k)):
            less = self._without(target, extra)          # some of them, the others in the hand: the units as read only
            if less is not None and any(self._fits(self._total(own, units, v)[0][None], less)[0] for v in variants):
                found[tuple(own), ()] = EMBLEM, extra
        plans: dict[int, tuple] = {}                    # what doesn't depend on the emblems tried
        for extra in [(), *emblems]:
            less = self._without(target, extra)
            for v in variants if less is not None else ():
                if v not in plans:
                    plans[v] = self._plan(units, v, barred)
                for names, cost in self._search(less, plans[v]):
                    cost += self._stars_off(names, units, panel, v) + (EMBLEM if extra else 0)
                    key = (tuple(names[:len(own)]), tuple(sorted(n for n in names[len(own):] if n)))
                    if cost < found.get(key, (1e9,))[0]:
                        found[key] = cost, extra
        if not found:
            return Fit("unexplained", own)
        ranked = sorted(found.items(), key=lambda kv: kv[1])
        (names, missing), (cost, extra) = ranked[0]
        if cost > MAX_COST:
            return Fit("unexplained", own)
        if len(ranked) > 1 and ranked[1][1][0] - cost < MARGIN:
            return Fit("ambiguous", own, options=[(list(n), list(m), x) for (n, m), (c, x) in ranked if c - cost < MARGIN and c <= MAX_COST])
        return Fit("confirmed" if list(names) == own and not missing else "changed", list(names), list(missing), extra=extra)

    def _stars_off(self, names, units, panel, variant) -> float:
        if KDA not in panel["traits"]:
            return 0.0
        padded = units + [{"star": None}] * (len(names) - len(units))
        total, known = self._total(names, padded, variant)[1]
        return STAR_OFF if known and total != panel["traits"][KDA] else 0.0

    def _options(self, unit: dict | None, names: list, vectors: np.ndarray):
        """
        What this reading could be instead: (cost per name, inf where not possible; which ones the model thought of;
        the counts each adds). Name 0 is None: not on the board. unit None: a place for a unit not read.
        """
        if unit is None:
            cost = np.array([np.inf] + [ADD if n in self._sold else np.inf for n in names[1:]])
            return cost, np.zeros(len(names), bool), vectors, np.zeros_like(vectors)
        p = UNKNOWN if unit["name"] == "_unknown" else max(unit.get("p") or 0.0, 0.05)
        alt = {a[0]: a[1] for a in unit.get("alt") or []}
        cost = [DROP_LOOSE if unit.get("loose") else DROP]
        for n in names[1:]:
            free = n != unit["name"] and (n in alt or (n in self._sold and p < TRUSTED))
            cost.append(max(0.0, log(p) - log(max(alt.get(n, 0.0), FLOOR))) if free else np.inf)
        emblem = np.maximum(self._emblem(unit) - vectors, 0)
        emblem[0] = 0
        return np.array(cost), np.array([n in alt for n in names]), vectors, emblem

    def _plan(self, units: list[dict], variant: int, barred: frozenset = frozenset()) -> tuple:
        """What _search needs of the readings, whatever the counts: (names as read, their total, the choices per reading or two)."""
        slots = [*units, None, None]                            # two more at the end: units not read
        rows = [*units, {}, {}]
        own = [u["name"] if u else None for u in slots]
        names = [None, *(n for n in dict.fromkeys([*(a[0] for u in units for a in u.get("alt") or [] if a[0][0] != "_"), *self.sold]) if n not in barred)]
        place = {n: k for k, n in enumerate(names)}
        vectors = np.stack([self._vector(n, variant) for n in names])
        choices = [self._options(u, names, vectors) for u in slots]
        cloned = np.array([n in self.game.cloned for n in names])
        last = len(units) + 1                                   # the second added unit: only together with the first
        picks = []
        for picked in [c for k in (1, 2) for c in combinations(range(len(slots)), k)]:
            if last in picked and len(units) not in picked:
                continue
            rest = [None if i in picked else n for i, n in enumerate(own)]
            base = self._total(rest, rows, variant)[0]
            others = np.zeros(len(names), bool)
            others[[place[n] for n in rest if n in place and n]] = True
            clone = others & cloned
            lists = []
            for i in picked:
                cost, thought, add, emblem = choices[i]
                # a second copy of a champion on the board changes no count: only when the model thought of it
                can = np.flatnonzero((cost <= MAX_COST) & (thought | ~others))
                lists.append((can, cost, np.where(others[can, None], 0, add[can])
                              + np.where(clone[can, None], 0, emblem[can])))
            picks.append((picked, base, lists))
        return own, self._total(own, rows, variant)[0], names, picks

    def _search(self, target, plan: tuple):
        """(names, cost) of every way to change at most two readings that fits; two more names at the end: added units."""
        own, total, names, picks = plan
        if self._fits(total[None], target)[0]:
            yield own, 0.0
        shown = target[0]
        cap = np.where(shown >= 0, shown, 99)
        code = np.where(shown >= 0, self.code, 0)               # K/DA counts stars, traits not shown aren't known
        if self.kda is not None:
            code[self.kda] = 0
        for picked, base, lists in picks:
            room, kept = cap - base, []
            for can, cost, add in lists:
                keep = (add <= room).all(1)
                if not keep.any():
                    break
                kept.append((can[keep], cost, add[keep]))
            if len(kept) < len(picked):
                continue
            if len(picked) == 1:
                can, cost, add = kept[0]
                for k in np.flatnonzero(self._fits(base + add, target)):
                    yield self._with(own, picked, [names[can[k]]]), cost[can[k]]
                continue
            (o1, cost1, a1), (o2, cost2, a2) = kept
            # the pairs whose counts can be right, by a number standing for the counts of the traits shown
            k1, k2 = a1 @ code, a2 @ code
            order = np.argsort(k2, kind="stable")
            want = (shown - base) @ code - k1
            first, end = np.searchsorted(k2[order], want, "left"), np.searchsorted(k2[order], want, "right")
            pairs = [(i, j) for i in np.flatnonzero(end > first) for j in order[first[i]:end[i]]]
            if not pairs:
                continue
            i, j = np.array(pairs).T
            for q in np.flatnonzero(self._fits(base + a1[i] + a2[j], target)):
                c1, c2, n1, n2 = cost1[o1[i[q]]], cost2[o2[j[q]]], names[o1[i[q]]], names[o2[j[q]]]
                if c1 + c2 <= MAX_COST and (n1 is None or n1 != n2):
                    yield self._with(own, picked, [n1, n2]), c1 + c2

    @staticmethod
    def _with(own: list, picked: tuple, names: list) -> list:
        out = list(own)
        for i, n in zip(picked, names):
            out[i] = n
        return out

    # ── a game's rows ────────────────────────────────────────────────────────

    def apply(self, rows: list[dict], barred: list[frozenset] | None = None) -> tuple[list[dict], Counter]:
        """
        The rows with their board readings (units_raw) set right by the panel (traits_raw). Changed readings carry
        `renamed`; a unit without a reading goes to the hex it was read on in the frames around ("by_traits"),
        else its name is only noted in `traits_missing`. Copies: the rows passed in stay as they were.
        barred: per row the champions that can't be there yet (required_level.py).
        """
        stats, out = Counter(), list(rows)
        barred = barred or [frozenset()] * len(rows)
        boards = {}                                     # row -> its places in units_raw that are board readings
        for i, r in enumerate(rows):
            if r.get("units_raw") and r.get("traits_raw"):
                boards[i] = [k for k, u in enumerate(r["units_raw"]) if u["at"][0] == "h" and u.get("name")]
        fits = {i: self._fitted(rows[i], here, barred=barred[i]) for i, here in boards.items()}
        seen: dict[tuple, list[int]] = {}               # emblems not read -> the rows that add up only with them
        for i, got in fits.items():
            if got.status == "unexplained" and (
                    extra := self.emblem_missing([rows[i]["units_raw"][k] for k in boards[i]], rows[i]["traits_raw"])):
                seen.setdefault(extra, []).append(i)
        known = {t: at for t, at in seen.items() if len(at) >= (EMBLEM_BOARDS if len(t) == 1 else EMBLEM_BOARDS + 2)
                 and (not self._holds_champion(t) or sum(self._all_read(rows[i], boards[i]) for i in at) > 1)}
        for i, got in fits.items():
            # the sets seen before (or here), the nearest three
            held = sorted((min(abs(i - k) for k in at), t) for t, at in known.items() if min(at) <= i)[:3]
            if held and got.status != "confirmed":
                fits[i] = self._fitted(rows[i], boards[i], tuple(sorted(t for _, t in held)), barred[i])
        self._by_neighbours(rows, boards, fits, stats)
        short = []                                      # (row, champion without a reading)
        for i, here in boards.items():
            r, got = rows[i], fits[i]
            units = r["units_raw"]
            stats["trait_" + got.status.replace(" ", "_")] += 1
            if got.status not in ("confirmed", "changed"):
                continue
            new = {k: self._settled(units[k], n) for k, n in zip(here, got.names)}
            stats["trait_renamed"] += sum(u is not None and u["name"] != units[k]["name"] for k, u in new.items())
            stats["trait_dropped"] += sum(u is None for u in new.values())
            out[i] = dict(r, units_raw=[new.get(k, u) for k, u in enumerate(units) if new.get(k, u) is not None],
                          **({"traits_extra": list(got.extra)} if got.extra else {}))
            short += [(i, n) for n in got.missing]
        read = [i for i, r in enumerate(out) if r.get("units_raw") is not None]
        for i, name in short:
            k = read.index(i)
            around = sorted(read[max(0, k - LOOK):k] + read[k + 1:k + 1 + LOOK], key=lambda j: abs(rows[j]["frame"] - rows[i]["frame"]))
            taken = {u["at"] for u in out[i]["units_raw"]}
            stood = next((u for j in around for u in out[j]["units_raw"]
                          if u.get("name") == name and u["at"][0] == "h" and u["at"] not in taken and not u.get("by_traits") and not u.get("loose")), None)
            if stood is None:
                out[i]["traits_missing"] = out[i].get("traits_missing", []) + [name]
                stats["trait_missing"] += 1
            else:
                out[i]["units_raw"] = out[i]["units_raw"] + [dict(stood, p=PLACED, by_traits=True)]
                stats["trait_placed"] += 1
        return out, stats

    def _holds_champion(self, extra: tuple) -> bool:
        """Do these traits hold all of some champion's: he may be hidden, under a tooltip, instead of so many emblems held."""
        held = Counter(extra)
        return any(s and all(held[SAME.get(t, t)] for t in s if t not in IGNORED) for n in self.sold for s in self.game.trait_sets[n])

    @staticmethod
    def _all_read(row: dict, here: list[int]) -> bool:
        """Nobody hidden: the game's own counter shows as many units as were read, or his level allows no more."""
        return (row.get("board_counter") or [None])[0] == len(here) or len(here) >= (row.get("level") or 99)

    @staticmethod
    def _by_neighbours(rows: list[dict], boards: dict, fits: dict, stats: Counter) -> None:
        """In place: of answers about as good, the one naming who stood at those places on the settled boards around."""
        order = list(boards)
        settled = {i: {rows[i]["units_raw"][k]["at"]: n for k, n in zip(boards[i], fits[i].names) if n}
                   for i in order if fits[i].status in ("confirmed", "changed")}
        for q, i in enumerate(order):
            if fits[i].status != "ambiguous":
                continue
            near = [next((j for j in side if j in settled), None) for side in (order[max(0, q - LOOK):q][::-1], order[q + 1:q + 1 + LOOK])]
            near = [settled[j] for j in near if j is not None]
            units = [rows[i]["units_raw"][k] for k in boards[i]]
            fit = [(names, missing, extra) for names, missing, extra in fits[i].options
                   if any(all(n == u["name"] or (n is None and u["at"] not in b) or (n is not None and b.get(u["at"]) == n) for u, n in zip(units, names))
                          and all(m in b.values() for m in missing) for b in near)]
            if len(fit) == 1:
                names, missing, extra = fit[0]
                same = names == [u["name"] for u in units] and not missing
                fits[i] = Fit("confirmed" if same else "changed", names, missing, extra=extra)
                stats["trait_by_neighbours"] += 1

    def _fitted(self, row: dict, here: list[int], emblems: tuple = (), barred: frozenset = frozenset()) -> Fit:
        """fit() on one row's board readings, remembered."""
        board = [row["units_raw"][k] for k in here]
        key = repr(([(u["name"], u.get("p"), u.get("alt"), u.get("star"), u.get("items"), u.get("loose")) for u in board],
                    row["traits_raw"], emblems, sorted(barred)))
        if key not in self._seen:
            self._seen[key] = self.fit(board, row["traits_raw"], emblems, barred)
        return self._seen[key]

    def _settled(self, unit: dict, name: str | None) -> dict | None:
        """A reading as the counts have it: named, and sure unless a champion with the same traits is among its guesses."""
        if name is None:
            return None
        if name == unit["name"]:
            if name == "_unknown" or name not in self.sold:
                return unit
            twin = any(a[0] != name and self.game.trait_sets.get(a[0]) == self.game.trait_sets[name] for a in unit.get("alt") or [])
            return unit if twin else dict(unit, p=max(unit.get("p") or 0, SURE))
        return {k: v for k, v in dict(unit, name=name, p=SURE, renamed=unit["name"]).items() if k != "loose"}

    # ── two panels ───────────────────────────────────────────────────────────

    def change(self, before: dict | None, after: dict | None, among: set | None = None) -> dict | None:
        """
        The one champion that came onto the board, went off it, or both (one for another), between two panels:
        {"on": [...], "off": [...]}; None when a panel wasn't fully read or no single answer explains it.
        among: the champions it can be (on his bench or board); a second copy of one on the board shows nowhere.
        """
        a, b = self._target(before), self._target(after)
        if a is None or b is None:
            return None
        ca, cb = a[0].copy(), b[0].copy()
        if a[2] == 0:
            ca[ca < 0] = 0
        if b[2] == 0:
            cb[cb < 0] = 0
        known = (ca >= 0) & (cb >= 0)
        if self.kda is not None:
            known[self.kda] = False                     # stars change it too
        delta = (cb - ca)[known]
        unsure = [t for t, i in self.index.items() if not known[i] and t != KDA and (ca[i] >= 0) != (cb[i] >= 0)]
        if not delta.any() and not unsure and ca[self.kda or 0] == cb[self.kda or 0] and a[2] == b[2]:
            return {"on": [], "off": []}
        names = [n for n in self.sold if among is None or n in among]
        vec = {n: [self._vector(n, v) for v in range(len(self.game.trait_sets[n]))] for n in names}

        def agrees(plus, minus) -> bool:
            d = (plus if plus is not None else 0) - (minus if minus is not None else 0)
            if (d[known] != delta).any():
                return False
            for t in unsure:                            # shown on one side only: it can't have gone the other way
                i = self.index[t]
                if (ca[i] < 0 and d[i] < 0 and cb[i] > 0) or (cb[i] < 0 and d[i] > 0 and ca[i] > 0):
                    return False
            if self.kda is not None:
                went = np.sign(max(cb[self.kda], 0) - max(ca[self.kda], 0))
                if known.all() or (ca[self.kda] >= 0 and cb[self.kda] >= 0):
                    return bool(went == np.sign(d[self.kda]) or (d[self.kda] == 0 and went == 0))
            return True

        one = [{"on": [n], "off": []} for n in names if any(agrees(v, None) for v in vec[n])] \
            + [{"on": [], "off": [n]} for n in names if any(agrees(None, v) for v in vec[n])]
        if one:
            return one[0] if len(one) == 1 else None
        two = [{"on": [n], "off": [m]} for n in names for m in names if n != m and any(agrees(v, w) for v in vec[n] for w in vec[m])]
        return two[0] if len(two) == 1 else None


_FITTERS: dict[int, TraitFit] = {}


def fitter(game) -> TraitFit:
    """The one TraitFit of a set."""
    if id(game) not in _FITTERS:
        _FITTERS[id(game)] = TraitFit(game)
    return _FITTERS[id(game)]
