"""
Collecting data without keeping the frames (Hamza, 2026-12-25): once a VOD is read, cleaned and saved, only a small
sample of each game's frames stays, in the same folders under the same names, so the checker (check_states.py) and
the labelers work on it as before:

    N_RANDOM  frames spread at random over the game: to check the reader on videos it never saw
    N_HARD    frames where it was least sure (units below SURE, icons without a name): to label and train on. First
              of all one for each thing it has no picture of yet: a trait unread all round, an augment without a name

~25 frames, ~9 MB a game instead of ~1.2 GB. What was read can be cleaned again from the states at any time; what
wasn't read is gone, so nothing is deleted before every game of the VOD has its readings and its cleaned states.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

from src.utils.frames import frame_number

N_RANDOM, N_HARD = 12, 13
SURE = 0.8
APART = 60             # frame numbers (30 s) between two hard frames: one moment is one example
ALL_ROUND = 0.7        # of a round's panel readings: a trait unread that often has no template
READ_SHARE = 0.99      # of the frames on disk that must have a row (an unreadable picture has none)


class NotFinished(Exception):
    """The VOD's readings aren't complete: its frames must stay."""


def _doubt(row: dict) -> float:
    units = [u for u in row.get("units_raw") or [] if not u.get("covered")]
    unsure = sum(1 - u["p"] for u in units if u.get("p") is not None and u["p"] < SURE)
    nameless = sum(x is None for u in units for x in u.get("items") or []) + (row.get("bench_items") or []).count(None)
    return unsure + nameless


def _unnamed(name) -> bool:
    return name is None or str(name).startswith(("aug_", "_unknown"))


def _unknown_things(clean: list[dict], raw: list[dict]) -> list:
    """Frames that show something no template exists for: once the frames are gone it could never be added."""
    out, rounds, own = [], defaultdict(list), {r["frame"]: r for r in clean}
    for r in raw:
        if r["frame"] in own and r.get("traits_raw"):
            rounds[r.get("stage"), r.get("round_num")].append(r)
    for rows in rounds.values():
        unread = [r["frame"] for r in rows if r["traits_raw"].get("unread")]
        if len(rows) >= 4 and len(unread) >= ALL_ROUND * len(rows):
            out.append(unread[len(unread) // 2])
    slots = [k for k, name in enumerate(clean[-1].get("augments") or []) if _unnamed(name)] if clean else []
    if slots:
        shown = [r["frame"] for r in raw if len(r.get("augments") or []) > slots[-1] and own.get(r["frame"], {}).get("home_board")]
        out += shown[len(shown) // 2:][:1]
    return out


def choose(clean: list[dict], raw: list[dict], n_random: int = N_RANDOM, n_hard: int = N_HARD) -> dict[str, list]:
    """Frame numbers to keep of one game, "random" and "hard". Only rows of his own game (the cleaned ones) count."""
    frames = [r["frame"] for r in clean]
    own, hard = set(frames), _unknown_things(clean, raw)[:n_hard]
    for doubt, f in sorted(((_doubt(r), r["frame"]) for r in raw if r["frame"] in own), key=lambda x: (-x[0], x[1])):
        if doubt <= 0 or len(hard) == n_hard:
            break
        if all(abs(f - h) >= APART for h in hard):
            hard.append(f)
    # drawn first and from all frames: how often the reader is right on these is how often it is right
    drawn = random.Random(len(frames)).sample(frames, min(n_random, len(frames)))
    return {"random": sorted(drawn), "hard": sorted(set(hard) - set(drawn))}


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def thin_vod(frames_dir: Path, states_dir: Path, dry: bool = False) -> dict[str, tuple[int, int]]:
    """
    {game: (frames before, frames left)}. Deletes only frame_*.jpg inside game_XX folders, and only when all games
    pass; raises NotFinished otherwise. A second run changes nothing (the sample is written down, thinned.json).
    """
    frames_dir, states_dir = Path(frames_dir), Path(states_dir)
    if not (states_dir / ".done").exists():
        raise NotFinished(f"{states_dir.name}: not finished (no .done)")
    note = frames_dir / "thinned.json"
    noted = json.loads(note.read_text(encoding="utf-8")) if note.exists() else {}
    plan = {}
    for game in sorted(p for p in frames_dir.glob("game_*") if p.is_dir()):
        if game.name in noted:
            continue
        pictures = list(game.glob("frame_*.jpg"))
        raw_path, clean_path = states_dir / f"{game.name}.jsonl", states_dir / f"{game.name}.clean.jsonl"
        if not raw_path.exists() or not (clean_path.exists() or (states_dir / f"{game.name}.excluded.json").exists()):
            raise NotFinished(f"{states_dir.name}/{game.name}: no readings or no cleaned states")
        raw = _rows(raw_path)
        read = {r["frame"] for r in raw}
        if sum(frame_number(p) in read for p in pictures) < READ_SHARE * len(pictures):
            raise NotFinished(f"{states_dir.name}/{game.name}: {len(pictures)} frames, only {len(read)} read")
        keep = choose(_rows(clean_path), raw) if clean_path.exists() else {"random": [], "hard": []}
        plan[game.name] = (pictures, keep)
    left = {g: set(k["random"]) | set(k["hard"]) for g, (_, k) in plan.items()}
    result = {g: (len(p), sum(frame_number(x) in left[g] for x in p)) for g, (p, _) in plan.items()}
    if dry or not plan:
        return result
    note.write_text(json.dumps({**noted, **{g: k for g, (_, k) in plan.items()}}), encoding="utf-8")
    for g, (pictures, _) in plan.items():
        for p in pictures:
            if frame_number(p) not in left[g]:
                p.unlink()
    return result
