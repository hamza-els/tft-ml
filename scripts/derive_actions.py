"""
The player's actions per game (src/state/actions.py) -> game_XX.actions.jsonl
beside the cleaned states, one action per line, plus a summary.

    python scripts/derive_actions.py                  # the re-read VODs (full frames on disk)
    python scripts/derive_actions.py --vods knB6dE8Rbgg ZXj0GIXDaV0

Only VODs read with the current reader belong here (Hamza, 2026-11-30): by
default those whose full frames are still in ~/tft_frames_temp.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.state.actions import derive_actions  # noqa: E402
from src.state.game_data import load_game_data  # noqa: E402
from src.utils import paths  # noqa: E402

FRAMES = Path.home() / "tft_frames_temp"


def reread_vods() -> list[str]:
    return sorted(p.name for p in FRAMES.iterdir() if p.is_dir() and any(p.glob("game_*")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vods", nargs="*")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    game = load_game_data()
    total = Counter()
    for vod in args.vods or reread_vods():
        overlay = paths.LOCAL / "state_vectors" / vod / "augment_overlay.json"
        seen = json.loads(overlay.read_text(encoding="utf-8")) if overlay.exists() else {}
        for cp in sorted((paths.LOCAL / "state_vectors" / vod).glob("game_??.clean.jsonl")):
            rows = [json.loads(l) for l in cp.read_text(encoding="utf-8").splitlines() if l.strip()]
            actions, stats = derive_actions(rows, game, seen=seen.get(cp.name[:7]))
            out = cp.with_name(cp.name.replace(".clean.jsonl", ".actions.jsonl"))
            out.write_text("".join(json.dumps(a) + "\n" for a in actions), encoding="utf-8")
            total.update(stats)
            total["games"] += 1
            if not args.quiet:
                print(f"{vod}/{cp.name[:7]}: {len(actions)} actions, "
                      f"stretches {stats['stretches']}, confirmed {stats['stretch_confirmed'] + stats['stretch_confirmed_fixed']}, "
                      f"unexplained {stats['stretch_unexplained']}", flush=True)
    print(f"\n{total['games']} games")
    st = {k[8:]: v for k, v in total.items() if k.startswith("stretch_")}
    n = sum(st.values())
    print("gold-check stretches:", ", ".join(f"{k} {v} ({v / max(n, 1):.0%})" for k, v in sorted(st.items(), key=lambda kv: -kv[1])))
    kinds = ["buy", "sell", "reroll", "buy_xp", "to_board", "to_bench", "move_board", "move_bench", "equip", "unequip", "combine", "use_item", "pick_item", "pick_augment", "income",
             "star_up", "gain", "vanished", "reread"]
    for k in kinds:
        if total[k]:
            print(f"  {k:11s} {total[k]:6d}   confirmed {total[k + '_confirmed']:6d} ({total[k + '_confirmed'] / total[k]:.0%})")


if __name__ == "__main__":
    main()
