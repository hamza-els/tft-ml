"""
Artifacts by their official art. Set 19 draws an orange swirl over the corner of every artifact's icon, so the
art as a whole never matched well enough and an artifact without a template from footage had no name: dropped
without a word under a unit (Hamza's checks, 2026-12-25: Hullcrusher, Infinity Force = Trinity Force), "unknown"
in the item column. Here that corner is left out, and the art is drawn as the game draws it: a little smaller
than the icon, inside its dark frame.

Asked only when nothing else names an icon, so it can't change what was read before. Under units: the four
artifacts met in 53 games 0.77-0.93, the best other icon 0.70; on 2,927 labelled icons 98 of 102 artifacts
right and no ordinary item taken for one. In the column 0.74-0.86, other icons up to 0.64.
"""

import functools

import cv2
import numpy as np

from src.utils.config import vision_cfg
from src.utils.paths import REPO

SHIFTS = [(dx, dy) for dx in (-2, -1, 0, 1, 2) for dy in (-1, 0, 1)]


def _unit(v: np.ndarray) -> np.ndarray:
    v = v - v.mean(axis=-1, keepdims=True)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1)


class ArtifactArt:
    def __init__(self, game, size: int, pad: int, inset: int, blur: float, margin: int, min_score: float):
        """size: the icon's side; pad: px of surroundings around it in the pictures given to name()."""
        self.size, self.pad, self.min_score = size, pad, min_score
        self.mask = np.zeros((size, size), bool)
        self.mask[margin:-margin, margin:-margin] = True
        self.mask[int(size * 0.57):, int(size * 0.57):] = False             # the swirl
        folder = REPO / vision_cfg["template_matching"]["item_dir"]
        self.names, drawn = [], []
        for name in sorted(n for n, d in game.items.items() if d.get("kind") == "artifact"):
            art = cv2.imread(str(folder / f"{name.replace('/', '-')}.png"))
            if art is None:
                continue
            icon = np.zeros((size, size, 3), np.uint8)
            side = size - 2 * inset
            icon[inset:size - inset, inset:size - inset] = cv2.resize(art, (side, side), interpolation=cv2.INTER_AREA)
            self.names.append(name)
            drawn.append(cv2.GaussianBlur(icon, (0, 0), blur))
        self.matrix = self._vecs(np.stack(drawn)) if drawn else None

    def _vecs(self, icons: np.ndarray) -> np.ndarray:
        """Shape per icon: each colour channel centred and normalised on its own, then joined."""
        p = icons.transpose(0, 3, 1, 2)[..., self.mask].astype(np.float32)
        return _unit(_unit(p).reshape(len(p), -1))

    def best(self, picture: np.ndarray) -> tuple[str | None, float]:
        """The likest artifact and its score (0-1), the icon allowed to sit a little off."""
        s, p = self.size, self.pad
        if self.matrix is None or picture.shape[:2] != (s + 2 * p, s + 2 * p):
            return None, 0.0
        if p < 2:                                   # nothing around the icon: its edge again
            picture, p = cv2.copyMakeBorder(picture, 2, 2, 2, 2, cv2.BORDER_REPLICATE), p + 2
        icons = np.stack([picture[p + dy:p + dy + s, p + dx:p + dx + s] for dx, dy in SHIFTS])
        scores = (self._vecs(icons) @ self.matrix.T).max(axis=0)
        i = int(np.argmax(scores))
        return self.names[i], float(scores[i])

    def name(self, picture: np.ndarray) -> str | None:
        name, score = self.best(picture)
        return name if score >= self.min_score else None


def unit_artifacts(game, pad: int = 4) -> ArtifactArt:
    """For the small icons under a unit's health bar."""
    cfg = vision_cfg["unit_bar"]
    return ArtifactArt(game, cfg["item_size"], pad, inset=3, blur=0.7, margin=4, min_score=cfg["artifact_min_score"])


@functools.lru_cache(maxsize=2)
def _column_size() -> int:
    cfg = vision_cfg["item_column"]
    return int(cfg["slot_size"]) - 2 * int(cfg["outline"])


def column_artifacts(game) -> ArtifactArt:
    """For the item column's icons (inside the slot's gold outline)."""
    return ArtifactArt(game, _column_size(), 0, inset=1, blur=0.5, margin=4,
                       min_score=vision_cfg["item_column"]["artifact_min_score"])
