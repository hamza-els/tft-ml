"""
Confirm the unit names worked out by scripts/infer_unit_labels.py.

    python scripts/confirm_units.py [--champion NAME]

Each page shows pictures believed to be one champion, beside its official portrait.
    click a picture     it's wrong (click again: it's right after all)
    Enter               save the page: everything not marked gets the champion's name
    A                   mark all / none
    Backspace           back to the page before (its names are taken back)
    S                   skip this champion for now
After the pages, the marked pictures come one by one:
    1-4                 one of the guesses                Enter   the name typed (any part of it)
    Tab                 not a unit                        Shift+Tab   a unit, can't tell which
    Backspace on an empty box: the picture before
Everything is saved at once (data/processed/unit_crops_<set>/labels.json), so it can be closed any time.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from collections import defaultdict

from src.utils import paths

NONE, UNKNOWN = "_none", "_unknown"
QUEUE = paths.CROPS / "confirm_queue.json"
PORTRAITS = paths.REPO / "assets" / "templates" / "unit_portraits"
COLS, ROWS = 9, 4
W, H = 106, 140  # 4 rows fit above the taskbar of a 960 px high screen


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


class Session:
    """What is still to be confirmed, page by page; no window in here."""

    def __init__(self, queue: dict, labels_path: Path, per_page: int = COLS * ROWS, only: str | None = None):
        self.queue, self.labels_path = queue, labels_path
        self.wrong_path = labels_path.with_name("marked_wrong.json")
        labels, wrong = _read(labels_path), _read(self.wrong_path)
        by_name = defaultdict(list)
        for f, q in queue.items():
            if f not in labels and wrong.get(f) != q["name"] and only in (None, q["name"]):
                by_name[q["name"]].append(f)
        self.pages = []
        for name in sorted(by_name, key=lambda n: (-len(by_name[n]), n)):
            files = sorted(by_name[name], key=lambda f: (queue[f]["how"] == "learned", -queue[f]["p"]))
            self.pages += [files[i:i + per_page] for i in range(0, len(files), per_page)]
        self.fixes = [f for f in queue if f in wrong and f not in labels]
        self.pos, self.marked, self.done = 0, set(), []

    def page(self) -> list[str] | None:
        return self.pages[self.pos] if self.pos < len(self.pages) else None

    def mark(self, file: str):
        self.marked ^= {file}

    def _save(self, path: Path, changes: dict):
        """Merged into the file as it is now: other scripts may have changed it meanwhile. None removes."""
        data = _read(path) | changes
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: v for k, v in data.items() if v is not None}, indent=0, sort_keys=True), encoding="utf-8")
        tmp.replace(path)

    def confirm(self):
        page = self.page()
        if page is None:
            return
        name = self.queue[page[0]]["name"]
        self._save(self.labels_path, {f: name for f in page if f not in self.marked})
        if self.marked:
            self._save(self.wrong_path, {f: name for f in self.marked})
        self.done.append((self.pos, set(self.marked)))
        self.fixes += [f for f in page if f in self.marked]
        self.pos, self.marked = self.pos + 1, set()

    def back(self):
        if not self.done:
            return
        self.pos, self.marked = self.done.pop()
        page = self.page()
        self._save(self.labels_path, {f: None for f in page})
        self._save(self.wrong_path, {f: None for f in page})
        self.fixes = [f for f in self.fixes if f not in page]

    def skip(self):
        name = self.queue[self.page()[0]]["name"]
        while self.page() and self.queue[self.page()[0]]["name"] == name:
            self.pos += 1
        self.marked = set()

    def to_fix(self) -> str | None:
        return self.fixes[0] if self.fixes else None

    def fix(self, file: str, name: str):
        self._save(self.labels_path, {file: name})
        self.fixes = [f for f in self.fixes if f != file]
        self.fixed = getattr(self, "fixed", []) + [file]

    def unfix(self):
        if getattr(self, "fixed", []):
            file = self.fixed.pop()
            self._save(self.labels_path, {file: None})
            self.fixes.insert(0, file)


class Window:
    def __init__(self, session: Session):
        import tkinter as tk
        from src.state.game_data import load_game_data
        from src.vision.bench import BENCH_OBJECTS
        self.tk, self.s, self.game = tk, session, load_game_data()
        self.names = sorted(set(self.game.unit_names) | set(BENCH_OBJECTS))
        self.root = tk.Tk()
        self.root.title("Confirm units")
        self.root.configure(bg="#1b1f24")
        self.head = tk.Label(self.root, font=("Segoe UI", 17, "bold"), fg="white", bg="#1b1f24", compound="left", padx=12, justify="left")
        self.head.pack(anchor="w", pady=(8, 2))
        self.sub = tk.Label(self.root, font=("Segoe UI", 11), fg="#b8c0c8", bg="#1b1f24", justify="left")
        self.sub.pack(anchor="w", padx=14)
        self.grid = tk.Frame(self.root, bg="#1b1f24")
        self.grid.pack(padx=8, pady=8)
        self.entry = tk.Entry(self.root, font=("Segoe UI", 15), width=30)
        self.pics = []
        for key, what in (("<Return>", self.enter), ("<BackSpace>", lambda: None if self.root.focus_get() is self.entry else self.back()), ("a", self.all), ("s", self.skip),
                          ("<Tab>", lambda: self.name(NONE)), ("<Shift-Tab>", lambda: self.name(UNKNOWN))):
            self.root.bind(key, lambda e, w=what: w() or ("break" if e.keysym == "Tab" else None))
        # before the box deletes its last letter: that Backspace must not also go back
        self.entry.bind("<BackSpace>", lambda e: None if self.entry.get() else (self.back(), "break")[1])
        for n in "1234":
            self.root.bind(n, lambda e, n=int(n): self.pick(n))
        self.show()

    def image(self, path: Path, size: tuple[int, int]):
        from PIL import Image, ImageTk
        try:
            img = ImageTk.PhotoImage(Image.open(path).convert("RGB").resize(size))
        except OSError:
            img = ImageTk.PhotoImage(Image.new("RGB", size, "#333"))
        self.pics.append(img)
        return img

    def portrait(self, name: str):
        from scripts.fetch_metatft_set import safe
        found = sorted(PORTRAITS.glob(f"{safe(name)}__*.png"), key=lambda p: ("TFT19" not in p.stem and "DA_" not in p.stem, len(p.stem)))
        return self.image(found[0], (72, 72)) if found else ""

    def show(self):
        for w in self.grid.winfo_children():
            w.destroy()
        self.pics = []
        page = self.s.page()
        if page:
            self.entry.pack_forget()
            self.root.focus_set()  # else the hidden box keeps the keys
            name = self.s.queue[page[0]]["name"]
            c = self.game.champions.get(name)
            same = [p for p in self.s.pages if self.s.queue[p[0]]["name"] == name]
            self.head.config(text=f"  {name}", image=self.portrait(name))
            self.sub.config(text=(f"{c.cost}-cost, {', '.join(c.traits) or 'no traits'}.   " if c else "")
                            + f"Page {same.index(page) + 1} of {len(same)} for it, {self.s.pos + 1} of {len(self.s.pages)} in all.\n"
                            "Click the wrong ones, then Enter.   A: all / none    S: skip champion    Backspace: page before")
            self.cells = {}
            for i, f in enumerate(page):
                q = self.s.queue[f]
                cell = self.tk.Label(self.grid, image=self.image(paths.CROP_IMAGES / f, (W, H)), bd=4, bg="#1b1f24", compound="top",
                                     text=q["how"] if q["how"] != "learned" else f"{q['p']:.0%}", fg="#8a949e", font=("Segoe UI", 8))
                cell.grid(row=i // COLS, column=i % COLS, padx=1, pady=1)
                cell.bind("<Button-1>", lambda e, f=f: self.click(f))
                self.cells[f] = cell
            self.paint()
            return
        f = self.s.to_fix()
        if f is None:
            self.head.config(text="  All done. You can close this window.", image="")
            self.sub.config(text="")
            self.entry.pack_forget()
            return
        q = self.s.queue[f]
        self.head.config(text="  Which unit is this?", image="")
        self.sub.config(text=f"{len(self.s.fixes)} left.   It was guessed as {q['name']}, which you marked wrong.\n"
                        "1-4: a guess    type a name + Enter    Tab: not a unit    Shift+Tab: can't tell    Backspace on an empty box: the one before")
        self.tk.Label(self.grid, image=self.image(paths.CROP_IMAGES / f, (W * 3, H * 3)), bg="#1b1f24").grid(row=0, column=0, rowspan=5)
        for i, n in enumerate(q["alt"][:4]):
            self.tk.Label(self.grid, image=self.portrait(n), text=f"  {i + 1}  {n}", compound="left", fg="white", bg="#1b1f24",
                          font=("Segoe UI", 14)).grid(row=i, column=1, sticky="w", padx=16)
        self.entry.delete(0, "end")
        self.entry.pack(pady=6)
        self.entry.focus_set()

    def paint(self):
        for f, cell in self.cells.items():
            cell.config(bg="#d43f3f" if f in self.s.marked else "#1b1f24")

    def click(self, f: str):
        self.s.mark(f)
        self.paint()

    def all(self):
        if self.s.page():
            page = set(self.s.page())
            self.s.marked = set() if self.s.marked == page else page
            self.paint()

    def skip(self):
        if self.s.page():
            self.s.skip()
            self.show()

    def enter(self):
        if self.s.page():
            self.s.confirm()
            self.show()
        elif self.entry.get().strip():
            typed = self.entry.get().strip().lower()
            hits = [n for n in self.names if n.lower().startswith(typed)] or [n for n in self.names if typed in n.lower()]
            if len(hits) == 1 or hits and hits[0].lower() == typed:
                self.name(hits[0])
            else:
                self.sub.config(text="No such unit." if not hits else "Which one?  " + ", ".join(hits[:12]))

    def back(self):
        if self.root.focus_get() is self.entry and self.entry.get():
            return
        if not self.s.page() and getattr(self.s, "fixed", []):
            self.s.unfix()
        else:
            self.s.back()
        self.show()

    def pick(self, n: int):
        f = None if self.s.page() else self.s.to_fix()
        if f and n <= len(self.s.queue[f]["alt"]):
            self.name(self.s.queue[f]["alt"][n - 1])

    def name(self, name: str):
        f = None if self.s.page() else self.s.to_fix()
        if f:
            self.s.fix(f, name)
            self.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--champion", help="Only this champion's pages")
    args = parser.parse_args()
    if not QUEUE.exists():
        sys.exit(f"{QUEUE} is missing: run scripts/infer_unit_labels.py first")
    session = Session(_read(QUEUE), paths.CROP_DIR / "labels.json", only=args.champion)
    print(f"{sum(map(len, session.pages))} pictures on {len(session.pages)} pages, {len(session.fixes)} marked wrong still to name")
    Window(session).root.mainloop()


if __name__ == "__main__":
    main()
