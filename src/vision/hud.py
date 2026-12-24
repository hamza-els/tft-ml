"""
Detects whether the TFT HUD is on screen, using two small icon templates.

  stage icon — left end of the top stage bar. Visible for the whole game,
               including carousel and while spectating after elimination.
               It sits further right during stage 1 (shorter round bar), so
               it is searched for across the bar rather than at a fixed x.
  gold icon  — the coin in the bottom bar. Visible only while the player is
               alive and the shop bar is shown (hidden during carousel).
               Its x position also gives `bottom_dx`: how far the whole bottom
               bar sits from where the regions were calibrated (it moved
               ~105 px left in later VODs).

Templates and search windows are specific to one HUD layout (UI scale +
stream layout) and are set in configs/vision_config.yaml under `hud`.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.utils.config import vision_cfg

_ROOT = Path(__file__).resolve().parents[2]
NEAR, SURE = 3, 0.9        # px around an icon's usual place looked at first, and the score that settles it there


@dataclass
class HudState:
    stage_visible: bool
    shop_visible: bool
    stage_icon_xy: tuple[int, int] | None   # top-left of the stage icon match
    stage_one_layout: bool                  # True while the bar is in its stage-1 position
    bottom_dx: int = 0                      # shift of the bottom bar from its calibrated x
    gold_x: int | None = None               # x of the gold icon match (its text sits right of it)


class HudDetector:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or vision_cfg["hud"]
        tdir = _ROOT / cfg["template_dir"]
        self.stage_icon = self._load(tdir / "stage_icon.png")
        self.gold_icon = self._load(tdir / "gold_icon.png")
        self.stage_search = tuple(cfg["stage_icon_search"])
        self.gold_search = tuple(cfg["gold_icon_search"])
        self.threshold = float(cfg["match_threshold"])
        self.stage_one_min_x = int(cfg["stage_one_min_x"])
        self.gold_icon_x = int(cfg["gold_icon_x"])
        self.bottom_offsets = [int(v) for v in cfg.get("bottom_bar_offsets", [0])]
        self.stage_places = [tuple(p) for p in cfg.get("stage_icon_places", [])]
        self._gold_last: list[tuple[int, int]] = []        # where the coin was found last

    @staticmethod
    def _load(path: Path) -> np.ndarray:
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"HUD template not found: {path}")
        return img

    @staticmethod
    def _match(frame: np.ndarray, template: np.ndarray,
               window: tuple[int, int, int, int]) -> tuple[float, int, int]:
        x, y, w, h = window
        res = cv2.matchTemplate(frame[y:y + h, x:x + w], template, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        return float(score), x + loc[0], y + loc[1]

    def _find(self, frame: np.ndarray, template: np.ndarray, window: tuple[int, int, int, int],
              places: list[tuple[int, int]]) -> tuple[float, int, int]:
        """
        _match, looking first at the places where the icon usually is: a sure match there is it (the whole search
        takes ~3 ms). The timeline of stage 1 holds a second, all but equal icon: the whole search took that one on
        1 of 1,350 sample frames, whose stage then went unread.
        """
        (h, w), (wx, wy, ww, wh) = template.shape[:2], window
        for x, y in places:
            x0, y0 = max(wx, x - NEAR), max(wy, y - NEAR)
            x1, y1 = min(wx + ww, x + w + NEAR), min(wy + wh, y + h + NEAR)
            near = self._match(frame, template, (x0, y0, x1 - x0, y1 - y0))
            if near[0] >= SURE:
                return near
        return self._match(frame, template, window)

    def detect(self, frame: np.ndarray) -> HudState:
        s_score, sx, sy = self._find(frame, self.stage_icon, self.stage_search, self.stage_places)
        g_score, gx, gy = self._find(frame, self.gold_icon, self.gold_search, self._gold_last)
        if g_score >= SURE:
            self._gold_last = [(gx, gy)]
        stage_visible = s_score >= self.threshold
        shop_visible = g_score >= self.threshold
        return HudState(
            stage_visible=stage_visible,
            shop_visible=shop_visible,
            stage_icon_xy=(sx, sy) if stage_visible else None,
            stage_one_layout=stage_visible and sx >= self.stage_one_min_x,
            bottom_dx=min(self.bottom_offsets, key=lambda o: abs(o - (gx - self.gold_icon_x)))
            if shop_visible else 0,
            gold_x=gx if shop_visible else None,
        )


def shift(region, dx: int) -> tuple[int, int, int, int]:
    """A calibrated bottom-bar region moved sideways by dx."""
    x, y, w, h = region
    return x + dx, y, w, h
