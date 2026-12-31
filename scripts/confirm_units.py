"""
Confirm the unit names worked out by scripts/infer_unit_labels.py.

    python scripts/confirm_units.py [--champion NAME]
    python scripts/confirm_units.py --again NAME      # everything named NAME once more; nothing changes until Enter
    python scripts/confirm_units.py --hard            # hard pictures the cleaned board names: mark what is wrong or hidden; nothing to name after
    python scripts/confirm_units.py --kept            # pictures kept of VODs whose frames were deleted (keep_units.py)

Each page shows pictures believed to be one champion, beside its official portrait.
    click a picture     it's wrong (click again: it's right after all)
    Enter               save the page: everything not marked gets the champion's name
    A                   mark all / none
    Backspace           back to the page before (its names are taken back)
    S                   skip this champion for now
After the pages, the marked pictures come one by one, as in label_units.py: the picture, where it was on
the screen, the best guesses, and a search box that lists the closest names while you type (typos are fine).
    Enter               the first name in the list; with nothing typed, the first guess
    1-8                 that name in the list; with nothing typed, that guess
    F1-F4               that guess
    Tab                 not a unit                    Shift+Tab   a unit, can't tell which
    Ctrl+W              wrong frame (combat, away): every picture of that frame without a label
    Esc                 later (it comes back at the end)
    Ctrl+Z, or Backspace on an empty box: undo the last one
The pictures of one unit follow each other, and the name given to the first is the first guess for the rest.
Everything is saved at once (data/processed/unit_crops_<set>/labels.json), so it can be closed any time.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from collections import defaultdict

from scripts.label_common import MAX_RESULTS, search_champions
from src.utils.files import replace_file
from src.utils import paths

NONE, UNKNOWN, WRONG_FRAME = "_none", "_unknown", "_wrong_frame"
QUEUE = paths.CROPS / "confirm_queue.json"
KEPT = paths.CROPS / "kept_queue.json"
HARD = paths.CROPS / "hard_queue.json"
PORTRAITS = paths.REPO / "assets" / "templates" / "unit_portraits"
COLS, ROWS = 9, 4
W, H = 106, 140  # 4 rows fit above the taskbar of a 960 px high screen
GUESSES = 4
BG, BOX, FG, DIM, ACCENT = "#1b1f24", "#2b2d35", "#e8e8ea", "#8b8d98", "#f2c14e"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


class Session:
    """What is still to be confirmed, page by page; no window in here."""

    def __init__(self, queue: dict, labels_path: Path, per_page: int = COLS * ROWS, only: str | None = None,
                 index: dict | None = None, again: str | None = None, naming: bool = True):
        """naming: False leaves the marked pictures out instead of asking for their names."""
        self.queue, self.labels_path, self.index = queue, labels_path, index or {}
        self.wrong_path = labels_path.with_name("marked_wrong.json")
        labels, wrong = _read(labels_path), _read(self.wrong_path)
        self.labels, self.again, self.naming = labels, again, naming
        by_name = defaultdict(list)
        if again:
            by_name[again] = [f for f in queue if labels.get(f) == again]
            self.queue = queue = queue | {f: queue[f] | {"name": again} for f in by_name[again]}
        for f, q in queue.items() if not again else ():
            if f not in labels and wrong.get(f) != q["name"] and only in (None, q["name"]):
                by_name[q["name"]].append(f)
        self.pages = []
        for name in sorted(by_name, key=lambda n: (-len(by_name[n]), n)):
            files = sorted(by_name[name], key=lambda f: (queue[f]["how"] == "learned", -queue[f]["p"]))
            self.pages += [files[i:i + per_page] for i in range(0, len(files), per_page)]
        self.fixes = self._by_unit([f for f in queue if f in wrong and f not in labels]) if naming else []
        self.pos, self.marked, self.done = 0, set(), []
        self.fixed = []  # per naming: the pictures it labelled, and what was left before it

    def _by_unit(self, files: list[str]) -> list[str]:
        """The pictures of one unit after each other, units in their order."""
        first = {}
        for i, f in enumerate(files):
            first.setdefault(self.queue[f]["unit"], i)
        return sorted(files, key=lambda f: first[self.queue[f]["unit"]])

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
        replace_file(tmp, path)
        if path == self.labels_path:
            self.labels = {k: v for k, v in data.items() if v is not None}

    def confirm(self):
        page = self.page()
        if page is None:
            return
        name = self.queue[page[0]]["name"]
        wrong = _read(self.wrong_path)
        self.done.append((self.pos, set(self.marked), {f: self.labels.get(f) for f in page}, {f: wrong.get(f) for f in page}))
        self._save(self.labels_path, {f: None if f in self.marked else name for f in page})
        if self.marked:  # one marked before keeps the name it was queued under
            self._save(self.wrong_path, {f: wrong.get(f, name) for f in self.marked})
        marked = [f for f in page if f in self.marked] if self.naming else []
        self.fixes = self._by_unit(marked + self.fixes if self.again else self.fixes + marked)
        self.pos, self.marked = self.pos + 1, set()

    def back(self):
        if not self.done:
            return
        self.pos, self.marked, labels, wrong = self.done.pop()
        self._save(self.labels_path, labels)
        self._save(self.wrong_path, wrong)
        self.fixes = [f for f in self.fixes if f not in labels]

    def skip(self):
        name = self.queue[self.page()[0]]["name"]
        while self.page() and self.queue[self.page()[0]]["name"] == name:
            self.pos += 1
        self.marked = set()

    def to_fix(self) -> str | None:
        return self.fixes[0] if self.fixes else None

    def suggestions(self, file: str) -> list[str]:
        """The names given to the unit's other pictures, then the guesses from its looks."""
        q = self.queue[file]
        given = [self.labels.get(f, "_") for f, o in self.queue.items() if o["unit"] == q["unit"]]
        names = dict.fromkeys([n for n in given if n[0] != "_"] + q["alt"])
        return [n for n in names if n != q["name"]][:GUESSES]

    def fix(self, file: str, name: str):
        self._label([file], name)

    def wrong_frame(self):
        """Every unlabelled picture of the current one's frame."""
        file = self.to_fix()
        if file is None:
            return
        frame = self.index.get(file, {}).get("frame_path")
        self._label([f for f, i in self.index.items() if frame and i["frame_path"] == frame and f not in self.labels] or [file], WRONG_FRAME)

    def _label(self, files: list[str], name: str):
        self._save(self.labels_path, {f: name for f in files})
        self.fixed.append((files, self.fixes))
        self.fixes = [f for f in self.fixes if f not in files]

    def unfix(self):
        if self.fixed:
            files, self.fixes = self.fixed.pop()
            self._save(self.labels_path, {f: None for f in files})

    def skip_fix(self):
        self.fixes = self.fixes[1:] + self.fixes[:1]


class Window:
    def __init__(self, session: Session, hidden: bool = False):
        import tkinter as tk
        from src.state.game_data import load_game_data
        from src.vision.bench import BENCH_OBJECTS
        self.tk, self.s, self.game = tk, session, load_game_data()
        self.names = sorted(set(self.game.label_names) | set(BENCH_OBJECTS))
        self.results, self.guesses = [], []
        self.root = tk.Tk()
        if hidden:
            self.root.withdraw()
        self.root.title("Confirm units")
        self.root.configure(bg=BG)
        self.head = tk.Label(self.root, font=("Segoe UI", 17, "bold"), fg="white", bg=BG, compound="left", padx=12, justify="left")
        self.head.pack(anchor="w", pady=(8, 2))
        self.sub = tk.Label(self.root, font=("Segoe UI", 11), fg="#b8c0c8", bg=BG, justify="left")
        self.sub.pack(anchor="w", padx=14)
        self.grid = tk.Frame(self.root, bg=BG)
        self.grid.pack(padx=8, pady=8)
        self.pics = []
        self._build_naming()

        def on(widget, key, what):
            widget.bind(key, lambda e: (what(), "break")[1])
        for key, what in (("<Return>", self.enter), ("a", self.all), ("s", self.skip), ("<Control-z>", self.back),
                          ("<Tab>", lambda: self.name(NONE)), ("<Shift-Tab>", lambda: self.name(UNKNOWN)),
                          ("<Escape>", self.later), ("<Control-w>", self.wrong_frame)):
            on(self.root, key, what)
        self.root.bind("<BackSpace>", lambda e: None if e.widget is self.entry else self.back())
        # before the box deletes its last letter: that Backspace must not also go back
        self.entry.bind("<BackSpace>", lambda e: None if self.entry.get() else (self.back(), "break")[1])
        for n in range(1, MAX_RESULTS + 1):  # on the box itself, so the digit isn't typed into it
            on(self.entry, str(n), lambda n=n: self.pick(n))
        for n in range(1, GUESSES + 1):
            on(self.root, f"<F{n}>", lambda n=n: self.pick_guess(n))
        self.show()

    def _build_naming(self):
        """The one-by-one screen, laid out like label_units.py: picture left; frame, guesses and search right."""
        tk = self.tk
        self.naming = tk.Frame(self.root, bg=BG)
        self.crop = tk.Label(self.naming, bg=BG)
        self.crop.grid(row=0, column=0, rowspan=5, padx=12, sticky="n")
        self.context = tk.Label(self.naming, bg=BG)
        self.context.grid(row=0, column=1, sticky="nw")
        tk.Label(self.naming, text="Looks like:", bg=BG, fg=DIM, font=("Segoe UI", 10)).grid(row=1, column=1, sticky="w")
        self.guess_row = tk.Frame(self.naming, bg=BG)
        self.guess_row.grid(row=2, column=1, sticky="w")
        self.query = tk.StringVar(self.root)
        self.entry = tk.Entry(self.naming, textvariable=self.query, font=("Segoe UI", 14), bg=BOX, fg=FG, insertbackground=FG, relief="flat")
        self.entry.grid(row=3, column=1, sticky="we", pady=(8, 4), ipady=4)
        self.query.trace_add("write", lambda *_: self.search())
        # as high as a full list, so the window doesn't jump while typing
        self.result_box = tk.Frame(self.naming, bg=BG, height=MAX_RESULTS // 2 * 42)
        self.result_box.grid(row=4, column=1, sticky="nwe")
        self.result_box.grid_propagate(False)
        self.result_box.columnconfigure((0, 1), weight=1, uniform="results")
        actions = tk.Frame(self.naming, bg=BG)
        actions.grid(row=5, column=0, columnspan=2, sticky="w", padx=12, pady=(8, 4))
        for text, what in (("Not a unit  (Tab)", lambda: self.name(NONE)), ("Unit, can't tell which  (Shift+Tab)", lambda: self.name(UNKNOWN)),
                           ("Wrong frame: combat / away  (Ctrl+W)", self.wrong_frame), ("Later  (Esc)", self.later), ("Undo  (Ctrl+Z)", self.back)):
            tk.Button(actions, text=text, command=what, font=("Segoe UI", 10), bg="#33353f", fg=FG, activebackground="#444754",
                      activeforeground=FG, relief="flat", padx=10, pady=4, takefocus=0).pack(side="left", padx=(0, 8))

    def _button(self, parent, key: str, name: str, first: bool, size: int):
        cost = self.game.cost(name)
        return self.tk.Button(parent, text=f" {key}  {name}" + (f"  ({cost}g)" if cost else ""), image=self.portrait(name, size), compound="left",
                              anchor="w", command=lambda: self.name(name), font=("Segoe UI", 12), bg=BOX, fg=ACCENT if first else FG,
                              activebackground="#444754", activeforeground=FG, relief="flat", padx=6, pady=1, takefocus=0)

    def search(self):
        self.results = search_champions(self.query.get(), self.names)
        for w in self.result_box.winfo_children():
            w.destroy()
        for i, n in enumerate(self.results):
            self._button(self.result_box, str(i + 1), n, i == 0, 32).grid(row=i % (MAX_RESULTS // 2), column=i // (MAX_RESULTS // 2),
                                                                          sticky="we", padx=(0, 6), pady=1)

    def image(self, path: Path, size: tuple[int, int]):
        from PIL import Image, ImageTk
        try:
            img = ImageTk.PhotoImage(Image.open(path).convert("RGB").resize(size))
        except OSError:
            img = ImageTk.PhotoImage(Image.new("RGB", size, "#333"))
        self.pics.append(img)
        return img

    def portrait(self, name: str, size: int = 72):
        from scripts.fetch_metatft_set import safe
        from src.state.game_data import split_form
        base, form = split_form(name)
        found = sorted(PORTRAITS.glob(f"{safe(base)}__{self.game.form_api[form] if form in self.game.forms else '*'}.png"), key=lambda p: ("TFT19" not in p.stem and "DA_" not in p.stem, len(p.stem)))
        return self.image(found[0], (size, size)) if found else ""

    def show(self):
        for w in self.grid.winfo_children():
            w.destroy()
        self.pics = []
        page = self.s.page()
        if page:
            self.naming.pack_forget()
            self.grid.pack(padx=8, pady=8)
            self.root.focus_set()  # else the hidden box keeps the keys
            name = self.s.queue[page[0]]["name"]
            cost, traits = self.game.cost(name), self.game.traits_of(name, name)
            same = [p for p in self.s.pages if self.s.queue[p[0]]["name"] == name]
            self.head.config(text=f"  {name}", image=self.portrait(name))
            self.sub.config(text=(f"{cost}-cost, {', '.join(traits) or 'no traits'}.   " if cost else "")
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
        self.grid.pack_forget()
        f = self.s.to_fix()
        if f is None:
            self.head.config(text="  All done. You can close this window.", image="")
            self.sub.config(text="Ctrl+Z: undo the last one")
            self.naming.pack_forget()
            self.root.focus_set()
            return
        q, where = self.s.queue[f], self.s.index.get(f, {})
        self.head.config(text="  Which unit is this?", image="")
        same = sum(self.s.queue[o]["unit"] == q["unit"] for o in self.s.fixes)
        self.sub.config(text=f"{len(self.s.fixes)} left" + (f", {same} of them of this unit" if same > 1 else "")
                        + (f"   |   {where['where']}" if where.get("where") else "") + f"   |   was guessed as {q['name']}, which you marked wrong")
        self.crop.config(image=self.image(paths.CROP_IMAGES / f, (W * 4, H * 4)))
        self.context.config(image=self.on_screen(where))
        self.guesses = self.s.suggestions(f)
        for w in self.guess_row.winfo_children():
            w.destroy()
        for i, n in enumerate(self.guesses):
            self._button(self.guess_row, f"F{i + 1}", n, i == 0, 40).grid(row=i // 2, column=i % 2, sticky="we", padx=(0, 6), pady=1)
        self.query.set("")
        self.naming.pack(padx=8, pady=8)
        self.entry.focus_set()

    def on_screen(self, where: dict):
        """The frame the picture was cut from, the unit boxed."""
        from PIL import Image, ImageDraw, ImageTk
        try:
            frame = Image.open(where["frame_path"]).convert("RGB")
        except (KeyError, OSError):
            return ""
        x, y, w, h = where["window"]
        ImageDraw.Draw(frame).rectangle((x, y, x + w, y + h), outline="#ffff00", width=5)
        self.pics.append(ImageTk.PhotoImage(frame.resize((640, 360))))
        return self.pics[-1]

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
        else:
            self.pick(1)

    def later(self):
        if not self.s.page():
            self.s.skip_fix()
            self.show()

    def wrong_frame(self):
        if not self.s.page():
            self.s.wrong_frame()
            self.show()

    def back(self):
        if not self.s.page() and self.s.fixed:
            self.s.unfix()
        else:
            self.s.back()
        self.show()

    def pick(self, n: int):
        """The n-th name of the list under the box; with nothing typed, the n-th guess."""
        if not self.query.get().strip():
            self.pick_guess(n)
        elif n <= len(self.results):
            self.name(self.results[n - 1])

    def pick_guess(self, n: int):
        if n <= len(self.guesses):
            self.name(self.guesses[n - 1])

    def name(self, name: str):
        f = None if self.s.page() else self.s.to_fix()
        if f:
            self.s.fix(f, name)
            self.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--champion", help="Only this champion's pages")
    parser.add_argument("--kept", action="store_true", help="The pictures kept of VODs whose frames were deleted")
    parser.add_argument("--hard", action="store_true", help="Hard pictures named by the cleaned board")
    parser.add_argument("--again", metavar="NAME", help="Every picture named NAME once more, to mark the wrong ones")
    args = parser.parse_args()
    source = HARD if args.hard else KEPT if args.kept else QUEUE
    if not source.exists():
        sys.exit(f"{source} is missing: " + ("no VOD's frames were deleted yet" if args.kept else "run scripts/infer_unit_labels.py first"))
    if args.again:
        known = set(_read(paths.CROP_DIR / "labels.json").values())
        args.again = next((n for n in known if n.lower() == args.again.lower()), None) or sys.exit(f"No picture is named {args.again}")
    session = Session(_read(source), paths.CROP_DIR / "labels.json", only=args.champion, index=_read(paths.CROP_DIR / "index.json"), again=args.again, naming=not args.hard)
    print(f"{sum(map(len, session.pages))} pictures on {len(session.pages)} pages, {len(session.fixes)} marked wrong still to name")
    Window(session).root.mainloop()


if __name__ == "__main__":
    main()
