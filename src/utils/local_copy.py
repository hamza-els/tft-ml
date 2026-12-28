"""
A copy of the code, settings, templates and models on the local disk, for the step that reads a recording.

The repo sits in a Google Drive folder. A reading worker opens its code, 1,400 small template pictures and the
models one by one through Drive: ~2 minutes with nothing else running, but 20-33 minutes while three stretches of
video are being decoded (recordings v2950469140 and v2951534354, 2026-12-27) - so the workers meant to read during
the decoding only began when it was over. process_vods.py refreshes the copy before each recording and runs that
one step from it. The step writes only under ~/tft_data and ~/tft_frames_temp, never into its own folder: what
the other steps write into the repo (labels, templates) would be lost in the copy, so they still run in the repo.
"""

import shutil
from pathlib import Path

from src.utils import paths

FOLDERS = ("src", "scripts", "configs", "assets")
COPY = paths.LOCAL / "code"


def _files(root: Path) -> dict[str, tuple[int, int]]:
    """Every file under FOLDERS by its path in root: (size, time of the last change in seconds)."""
    out = {}
    for folder in FOLDERS:
        for p in (root / folder).rglob("*"):
            if "__pycache__" not in p.parts and p.is_file():
                s = p.stat()
                out[p.relative_to(root).as_posix()] = (s.st_size, int(s.st_mtime))
    return out


def refresh(repo: Path = paths.REPO, copy: Path = COPY) -> Path:
    """Bring the copy in line with the repo (new, changed and deleted files) and return it."""
    want, have = _files(repo), _files(copy)
    for name in have.keys() - want.keys():
        (copy / name).unlink()
    for name, state in want.items():
        if have.get(name) != state:
            (copy / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo / name, copy / name)
    return copy
