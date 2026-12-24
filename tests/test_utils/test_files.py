"""Replacing a file another program holds for a moment (src/utils/files.py)."""

import threading
import time

import pytest

from src.utils.files import replace_file


def test_waits_for_a_file_held_for_a_moment(tmp_path):
    # Windows refuses the rename while a virus scanner, the indexer or Drive has the old file open
    new, old = tmp_path / "a.tmp", tmp_path / "a.json"
    new.write_text("new"), old.write_text("old")
    held = old.open()
    threading.Thread(target=lambda: (time.sleep(0.4), held.close())).start()
    replace_file(new, old)
    assert old.read_text() == "new" and not new.exists()


def test_gives_up_in_the_end(tmp_path, monkeypatch):
    calls = []
    def refuse(self, target):
        calls.append(1)
        raise PermissionError("held")
    monkeypatch.setattr("pathlib.Path.replace", refuse)
    with pytest.raises(PermissionError):
        replace_file(tmp_path / "a", tmp_path / "b", tries=3, wait=0)
    assert len(calls) == 3
