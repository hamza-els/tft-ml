"""The local copy the reading step runs from (src/utils/local_copy.py)."""
import os

from src.utils.local_copy import refresh


def _repo(tmp_path):
    repo = tmp_path / "repo"
    for name, text in {"src/a.py": "a", "scripts/s.py": "s", "configs/c.yaml": "c", "assets/templates/t.png": "t",
                       "assets/model.pt": "m", "data/big.json": "no", "src/__pycache__/a.pyc": "no"}.items():
        p = repo / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return repo


def _files(root):
    return {p.relative_to(root).as_posix(): p.read_text() for p in root.rglob("*") if p.is_file()}


def test_copies_what_reading_needs_and_nothing_else(tmp_path):
    copy = refresh(_repo(tmp_path), tmp_path / "copy")
    assert _files(copy) == {"src/a.py": "a", "scripts/s.py": "s", "configs/c.yaml": "c", "assets/templates/t.png": "t",
                            "assets/model.pt": "m"}


def test_a_changed_file_is_copied_again_also_when_its_size_stays(tmp_path):
    repo = _repo(tmp_path)
    copy = refresh(repo, tmp_path / "copy")
    (repo / "src/a.py").write_text("b")
    os.utime(repo / "src/a.py", (2e9, 2e9))
    refresh(repo, copy)
    assert _files(copy)["src/a.py"] == "b"


def test_a_file_changed_only_in_the_copy_is_put_right(tmp_path):
    repo = _repo(tmp_path)
    copy = refresh(repo, tmp_path / "copy")
    (copy / "src/a.py").write_text("changed")
    refresh(repo, copy)
    assert _files(copy)["src/a.py"] == "a"


def test_a_deleted_file_leaves_the_copy_too(tmp_path):
    repo = _repo(tmp_path)
    copy = refresh(repo, tmp_path / "copy")
    (repo / "assets/templates/t.png").unlink()
    refresh(repo, copy)
    assert "assets/templates/t.png" not in _files(copy)


def test_unchanged_files_are_left_alone(tmp_path):
    repo = _repo(tmp_path)
    copy = refresh(repo, tmp_path / "copy")
    before = (copy / "assets/model.pt").stat().st_ctime_ns, (copy / "assets/model.pt").stat().st_ino
    refresh(repo, copy)
    assert before == ((copy / "assets/model.pt").stat().st_ctime_ns, (copy / "assets/model.pt").stat().st_ino)
