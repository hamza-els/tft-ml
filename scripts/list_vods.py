"""
Which of the streamer's Twitch recordings aren't collected yet, newest first, as a list for process_vods.py.

    python scripts/list_vods.py                        # show them
    python scripts/list_vods.py --out data/raw/urls_new.txt
    python scripts/process_vods.py --urls data/raw/urls_new.txt --thin-frames --no-augment-rebuild

A stream already collected from YouTube is recognised by its length. One that is still running, or ended in the last
20 minutes, is left out. Titles can't tell everything: a watch-party
day also holds his own games, so those are marked "?" and written as comments; take the # away to collect them.
"""

import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_collection.vod_list import Video, still_running, to_collect
from src.utils import paths

TWITCH = "https://www.twitch.tv/{}/videos?filter=archives&sort=time"
YOUTUBE = "https://www.youtube.com/{}/videos"
SET_START = 2947419635                                 # Set 19's launch day; older ones are the test server or Set 18
LEAVE_OUT = ("convergence fest day", "manhattan mayhem", "million to one")       # others' games, team events
UNSURE = r"watch party|bootcamp day|eliminated from bootcamp"                      # partly other players' games


def ask(url: str, *options: str) -> dict:
    out = subprocess.run([sys.executable, "-m", "yt_dlp", *options, "-J", url],
                         capture_output=True, encoding="utf-8", timeout=180)
    if out.returncode:
        sys.exit(f"yt-dlp got no answer for {url}:\n{out.stderr[-500:]}")
    return json.loads(out.stdout)


def listing(url: str, last: int = 100) -> list[Video]:
    return [Video(e["id"], e["url"], float(e.get("duration") or 0), e.get("title") or "", e.get("thumbnail") or "")
            for e in ask(url, "--flat-playlist", "--playlist-end", str(last))["entries"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="Write the list for process_vods.py --urls")
    parser.add_argument("--streamer", default="boxbox", help="Twitch name")
    parser.add_argument("--youtube", default="@BoxBoxVoD", help="His YouTube channel, for the VODs taken from there")
    parser.add_argument("--since", type=int, default=SET_START, help="Oldest Twitch recording number to take")
    args = parser.parse_args()

    with ThreadPoolExecutor(2) as pool:
        first, tube = pool.map(listing, [TWITCH.format(args.streamer), YOUTUBE.format(args.youtube)])
    lengths = {v.id: v.seconds for v in [*first, *tube]}
    have = {p.parent.name: lengths.get(p.parent.name, 0.0) for p in paths.STATES.glob("*/.done")}
    newest = max((v.id for v in first), key=lambda i: int(i[1:]), default="")

    def running(v: Video) -> bool:
        """Only his newest recording can be."""
        return v.id == newest and still_running(v, ask(v.url)["timestamp"], time.time())

    videos = [v for v in first if int(v.id[1:]) >= args.since]
    new = to_collect(videos, have, running, leave_out=LEAVE_OUT)
    lines = []
    for v in new:
        unsure = re.search(UNSURE, v.title, re.IGNORECASE)
        print(f"  {'?' if unsure else ' '} {v.id:12} {v.seconds / 3600:5.1f} h  {v.title[:90]}")
        lines += [f"# {v.id} {v.seconds / 3600:.1f} h {v.title}", ("# " if unsure else "") + v.url]
    print(f"{len(new)} of {len(videos)} recordings not collected, {sum(v.seconds for v in new) / 3600:.0f} h")
    if args.out:
        args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
