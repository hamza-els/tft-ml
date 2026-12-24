"""Saving files on a machine where other programs open them for a moment."""

import time
from pathlib import Path


def replace_file(src: Path, dst: Path, tries: int = 30, wait: float = 0.2):
    """
    Rename src over dst. Windows refuses it (WinError 5 / 32) while Google Drive's sync, the virus scanner or the
    search index has dst open; it once failed a whole VOD, so wait it out.
    """
    for i in range(tries):
        try:
            src.replace(dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(wait)
