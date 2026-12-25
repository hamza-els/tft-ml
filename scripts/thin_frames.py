"""
Delete the frames of finished VODs but a small sample per game (src/data_collection/thin.py).
Without --delete nothing is touched: it prints what would go. Before anything is deleted, pictures of units worth
labelling are cut (src/data_collection/keep_units.py); if that fails, the frames stay.

    python scripts/thin_frames.py VOD...            # what would go
    python scripts/thin_frames.py --all             # the same for every VOD with frames
    python scripts/thin_frames.py --all --delete    # do it
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

from src.data_collection.keep_units import keep_vod
from src.data_collection.thin import NotFinished, thin_vod
from src.utils import paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("vods", nargs="*")
    parser.add_argument("--all", action="store_true", help="Every VOD with frames on disk")
    parser.add_argument("--delete", action="store_true", help="Really delete")
    args = parser.parse_args()
    vods = sorted(p.name for p in paths.FRAMES.iterdir() if p.is_dir()) if args.all else args.vods
    failed = 0
    for vod in vods:
        try:
            got = thin_vod(paths.FRAMES / vod, paths.STATES / vod, dry=True)
            if args.delete and got:
                print(f"  {vod}: unit pictures kept for labelling: {keep_vod(paths.FRAMES / vod, paths.STATES / vod, sorted(got))}")
                thin_vod(paths.FRAMES / vod, paths.STATES / vod)
        except NotFinished as e:
            print(f"  kept whole: {e}")
            failed += 1
            continue
        before, left = sum(a for a, _ in got.values()), sum(b for _, b in got.values())
        print(f"  {vod}: {len(got)} games, {before} frames, {left} {'left' if args.delete else 'would be left'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
