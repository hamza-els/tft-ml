"""The hand-made rows and stream screenshots of the tests are Set 18 games: pin that set, whatever
set the config is on (tests of another set load it by name)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import vision_cfg

vision_cfg["game_data"]["set"] = "TFTSet18"
