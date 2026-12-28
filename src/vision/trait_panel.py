"""
The trait panel at the left edge: which traits the board has, and how many units of each.

Rows 53 px apart: active traits first (the count in a box, then the name), then inactive ones (name, below it
"1 / 2" in small digits), at most 9; a sign "3+" below them says how many more there are. So every count is exact,
also of inactive traits (docs/superpowers/specs/2026-12-23-trait-panel-design.md). It shows the board being looked
at, so it is his only on his own board.

Read by picture, no OCR: the text's bright strokes (top-hat, which takes away the arena shining through) against
templates cut from footage (assets/templates/trait_panel_<set>/). On 1,200 panels of the 24 Set 19 games a name
scores 0.8-1.0 and anything else under 0.7. A second item column (more than 10 items) moves the panel right.
"""

from pathlib import Path

import cv2
import numpy as np

from src.utils.paths import SET_SUFFIX

FOLDER = Path(__file__).resolve().parents[2] / "assets" / "templates" / f"trait_panel{SET_SUFFIX}"
X0, Y0, W, H = 55, 250, 280, 540              # the panel on a 1080p frame
ROWS, PITCH, FIRST = 9, 53, 33                # row centres inside it
SHIFTS = (0, 54)                              # one or two item columns
SHIFTED = (-4, 50)                            # the same in a game whose left side sits 4 px further left (1 of 347)
FEW = 3                                       # rows; only below that the shifted places are tried
NAME_Y, NAME_W = (-19, 4), 140
NAME_X = {"on": 82, "off": 58}
COUNT = {"on": (53, 30, (-13, 14)), "off": (59, 13, (3, 22))}     # x, width, rows
ICON = (6, 42, (-23, 24))
MORE = (17, 33, (485, 535))
NAME_MIN, COUNT_MIN, MORE_MIN = 0.8, 0.8, 0.94    # "3" and "5" of the "N+" sign are 0.90 alike
HIGH, HIGH_MIN = 7, 0.92                      # counts above 7 (K/DA adds up stars): 9-13 have pictures and score 0.95+; without its own, a 12 was 0.83 like 13
FAINT_MIN, FAINT_LEAD = 0.5, 0.1              # an inactive trait's small digit over a bright arena: only 1 or 2, one clearly better
RING_MIN, BLANK_MIN = 0.45, 0.6               # an icon's ring: 0.7-1.0, an empty row under 0.3


def _norm(v: np.ndarray) -> np.ndarray:
    v = v.reshape(len(v), -1).astype(np.float32)
    v = v - v.mean(1, keepdims=True)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)


def _strokes(gray: np.ndarray) -> np.ndarray:
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((7, 7), np.uint8))


class TraitPanel:
    @staticmethod
    def available(folder: Path = FOLDER) -> bool:
        return (folder / "templates.npz").exists()

    def __init__(self, folder: Path = FOLDER):
        z = np.load(folder / "templates.npz")
        self.names = [str(n) for n in z["names"]]
        # names are of different lengths: each normalised over its own width, zeros right of it
        self.width = z["width"].astype(int)
        self.pictures = np.zeros((len(self.names), *z["name"].shape[1:]), np.float32)
        for i, w in enumerate(self.width):
            self.pictures[i, :, :w] = _norm(z["name"][i:i + 1, :, :w]).reshape(-1, w)
        self.count = {k: (z[f"{k}_n"], _norm(z[k])) for k in ("on", "off")}
        self.more_n, self.more, self.sign = z["more_n"], _norm(z["more"][:, 12:32, :17]), _norm(z["more"][:, :, 16:])
        self.ring, self.blank = _norm(z["ring"]), _norm(z["blank"][None])

    def read(self, frame: np.ndarray) -> dict | None:
        """
        {"traits": {name: count}, "more": traits not shown (None: can't tell), "unread": rows that hold a
        trait or may hold one, but weren't read (tooltip, cursor)}; None when no row is read.
        """
        crop = frame[Y0:Y0 + H, X0:X0 + W]
        t = _strokes(crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
        t = np.pad(t, ((0, 0), (0, SHIFTS[1] + NAME_X["on"] + NAME_W - W + 8)))
        read = lambda rows: sum(r is not None for r in rows)
        best = max((self._rows(t, dx) for dx in SHIFTS), key=read)
        if read(best) < FEW:
            best = max((best, *(self._rows(t, dx) for dx in SHIFTED)), key=read)
        found = [i for i, r in enumerate(best) if r]
        if not found:
            return None
        dx = best[found[0]][2]
        traits = {r[0]: r[1] for r in best if r and r[1] is not None}
        unread = found[-1] + 1 - len(traits)
        more, k = 0, found[-1] + 1
        while k < ROWS:                        # after the last name: empty rows, or something in front of them
            icon = _norm(self._cut(t, k, ICON, dx)[None])
            if (icon @ self.ring.T).max() >= RING_MIN:
                unread += 1
            elif (icon @ self.blank.T).max() < BLANK_MIN:
                more = None                    # neither a trait nor an empty row
                break
            else:
                break
            k += 1
        if k == ROWS:
            x, w, (a, b) = MORE
            # the sign moves 52 px where the names move 54
            sign = max((t[a:b, x + d:x + d + w] for d in {dx, max(dx - 2, 0)}),
                       key=lambda c: (_norm(c[None, :, 16:]) @ self.sign.T).max())
            if (_norm(sign[None, :, 16:]) @ self.sign.T).max() >= NAME_MIN:
                s = (_norm(sign[None, 12:32, :17]) @ self.more.T)[0]
                more = int(self.more_n[s.argmax()]) if s.max() >= MORE_MIN else None
        return {"traits": traits, "more": more, "unread": unread}

    def _count(self, cut: np.ndarray, kind: str) -> int | None:
        digits, pictures = self.count[kind]
        d = (_norm(cut[None]) @ pictures.T)[0]
        first, second = np.sort(d)[::-1][:2]
        n = int(digits[d.argmax()])
        sure = first >= (HIGH_MIN if n > HIGH else COUNT_MIN) or kind == "off" and first >= FAINT_MIN and first - second >= FAINT_LEAD
        return n if sure else None

    @staticmethod
    def _cut(t: np.ndarray, row: int, box: tuple, dx: int) -> np.ndarray:
        x, w, (a, b) = box
        c = FIRST + PITCH * row
        return t[c + a:c + b, x + dx:x + dx + w]

    def name_scores(self, cuts: np.ndarray) -> np.ndarray:
        """
        Correlation of each cut (N, height, NAME_W) with each name, over the name's own width. The pictures'
        mean is 0, so the cut's needn't be taken off before the product, only for its length.
        """
        h, W = self.pictures.shape[1:]
        v = cuts[:, :, :W].astype(np.float32)
        total = np.cumsum(v.sum(axis=1, dtype=np.float64), axis=1)[:, self.width - 1]             # cut, name
        square = np.cumsum((v * v).sum(axis=1, dtype=np.float64), axis=1)[:, self.width - 1]
        length = np.sqrt(np.maximum(square - total ** 2 / (h * self.width), 0))
        return (v.reshape(len(v), -1) @ self.pictures.reshape(len(self.pictures), -1).T) / (length + 1e-6)

    def _rows(self, t: np.ndarray, dx: int) -> list[tuple[str, int | None, int] | None]:
        """(name, count or None, dx) per row, None where no name is read."""
        out: list = [None] * ROWS
        score = np.zeros(ROWS)
        for kind, x in NAME_X.items():
            cuts = np.stack([self._cut(t, i, (x, NAME_W, NAME_Y), dx) for i in range(ROWS)])
            s = self.name_scores(cuts)
            for i in np.flatnonzero(s.max(1) > np.maximum(score, NAME_MIN)):
                score[i] = s[i].max()
                out[i] = (self.names[s[i].argmax()], self._count(self._cut(t, i, COUNT[kind], dx), kind), dx)
        return out
