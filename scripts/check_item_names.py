"""
A page to check the item reader's names by eye: one card per item name read in the current set,
with the official art and real pictures of what was read under that name, in the item column and
under units. It covers every way a name can come about (footage templates, the item model,
official art), as it shows readings, not templates.

    python scripts/check_item_names.py        # -> data/raw/review/item_names_check.html

Names nobody has confirmed come first (no template of that name before Set 19). Of an item with
many pictures the page takes some usual ones and the oddest, where a wrong reading would be.
On the page: click a picture that is not this item, or "Wrong name" when all of them are
something else. "Save result" downloads item_names_check.json:
{"names": {item: right name or ""}, "pictures": {"vod/game/frame/place/slot": right name or ""},
"notes": {item: text}}.

Only frames still on disk can be shown (~25 a game are kept).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import base64
import json
import random
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from src.utils import paths
from src.utils.frames import frame_name

OUT = paths.REPO / "data" / "raw" / "review" / "item_names_check.html"
TEMPLATES = paths.REPO / "assets" / "templates"
CONFIRMED_BEFORE = "2026-12-23 00:00"     # Hamza checked every template name of Set 18
SHOWN = 6                                 # pictures per item and place
TRIED = 24                                # places looked at to choose them from
PAD = 4


def spread(places: list[tuple], n: int, seed: int = 1) -> list[tuple]:
    """Up to n places (vod, game, ...), one per game in turn, so one game doesn't fill them."""
    rng, by_game = random.Random(seed), defaultdict(list)
    for p in places:
        by_game[p[:2]].append(p)
    piles = list(by_game.values())
    rng.shuffle(piles)
    for pile in piles:
        rng.shuffle(pile)
    out = []
    while len(out) < n and any(piles):
        out += [pile.pop() for pile in piles if pile]
    return out[:n]


def choose(vecs: np.ndarray, n: int) -> list[int]:
    """n pictures: half the least like the others (a wrong reading is there), half the most usual."""
    if len(vecs) <= n:
        return list(range(len(vecs)))
    unit = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-6)
    order = [int(i) for i in np.argsort(np.median(unit @ unit.T, axis=1))]        # odd ones first
    odd = n // 2
    return order[:odd] + order[-(n - odd):]


def readings() -> tuple[dict[str, Counter], dict[tuple[str, str], list[tuple]]]:
    """Stored readings per place ("column" / "unit") and name, and the kept frames showing each."""
    counts, where = {"column": Counter(), "unit": Counter()}, defaultdict(list)
    for d in sorted(p for p in paths.FRAMES.iterdir() if p.is_dir()):
        for f in sorted((paths.STATES / d.name).glob("game_??.jsonl")):
            folder = d / f.stem
            kept = {p.name for p in folder.glob("frame_*.jpg")} if folder.is_dir() else set()
            for line in f.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                found = {("column", n) for n in r.get("bench_items") or [] if n}
                counts["column"].update(n for n in r.get("bench_items") or [] if n)
                for u in r.get("units_raw") or []:
                    counts["unit"].update(n for n in u.get("items") or [] if n)
                    found |= {("unit", n) for n in u.get("items") or [] if n}
                if found and frame_name(r["frame"]) in kept:
                    for key in found:
                        where[key].append((d.name, f.stem, r["frame"]))
    return counts, where


def cut(frame: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray | None:
    icon = frame[max(0, y - PAD):y + h + PAD, max(0, x - PAD):x + w + PAD]
    return icon if icon.shape[:2] == (h + 2 * PAD, w + 2 * PAD) else None


class Pictures:
    """What today's reader names on a frame, with the picture of each."""

    def __init__(self):
        from src.vision.bench import BenchSlots
        from src.vision.board import BoardHexes
        from src.vision.items import ItemColumnReader
        from src.vision.unit_bar import UnitItemReader
        self.column, self.items = ItemColumnReader(), UnitItemReader()
        self.board, self.bench = BoardHexes(), BenchSlots()

    def __call__(self, place: tuple) -> list[tuple]:
        """(kind, name, id, picture, picture with its surroundings) for every item of the frame"""
        from src.vision.unit_reader import occupied
        vod, game, number = place
        frame = cv2.imread(str(paths.FRAMES / vod / game / frame_name(number)))
        if frame is None:
            return []
        out = []
        dx, dy = self.column.locate(frame)
        filled = [i for i in range(self.column.slots) if self.column._filled(frame, i, dx, dy)]
        read = self.column.column(frame)
        if len(read) == len(filled):
            for i, name in zip(filled, self.column.names(read)):
                x, y, w, h = self.column.icon_region(i, dx, dy)
                icon = cut(frame, x, y, w, h)
                if name and icon is not None:
                    around = frame[max(0, y - 60):y + h + 60, max(0, x - 20):x + 150]
                    out.append(("column", name.split("~")[0], f"{vod}/{game}/{number}/column/{i}", icon, around))
        found = occupied(frame, self.board, self.bench)
        for (at, _, bar), names in zip(found, self.items.read_many(frame, [f[2] for f in found])):
            for slot, (name, region) in enumerate(zip(names, bar.item_regions())):
                icon = cut(frame, *region) if name else None
                if icon is not None:
                    around = frame[max(0, bar.top - 24):bar.top + 110, max(0, bar.left - 40):bar.left + 110]
                    out.append(("unit", name, f"{vod}/{game}/{number}/{at}/{slot}", icon, around))
        return out


def uri(img: np.ndarray, px: int | None = None) -> str:
    if px:
        img = cv2.resize(img, (px, px), interpolation=cv2.INTER_CUBIC if img.shape[0] < px else cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def art_of(name: str) -> np.ndarray | None:
    for folder in ("items", "items_metatft"):
        for file in dict.fromkeys((name.replace("/", "-"), name.replace("/", ""))):
            img = cv2.imread(str(TEMPLATES / folder / f"{file}.png"))
            if img is not None:
                return img
    return None


def confirmed_names() -> set[str]:
    """Items that had a footage template when Hamza last checked the names."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=paths.REPO, capture_output=True, text=True, encoding="utf-8",
                              check=True).stdout
    old = git("rev-list", "-1", f"--before={CONFIRMED_BEFORE}", "HEAD").strip()
    files = [git("-c", "core.quotepath=off", "ls-tree", "--name-only", f"{old}:assets/templates/{d}").splitlines()
             for d in ("items_seen", "unit_items")]
    return {Path(f).stem.split("~")[0].split("__")[0] for f in sum(files, []) if f.endswith(".png")}


def main():
    from src.state.game_data import load_game_data
    game, known = load_game_data(), confirmed_names()
    counts, where = readings()
    wanted = {p for places in where.values() for p in spread(places, TRIED)}
    read, pictures = Pictures(), defaultdict(list)
    print(f"{len(wanted)} frames to look at")
    stored = defaultdict(set)                  # fights and other boards are on the frames too, not in the data
    for key, places in where.items():
        for p in places:
            stored[p].add(key)
    wanted = sorted(wanted)
    with ThreadPoolExecutor(6) as pool:
        for place, found in zip(wanted, pool.map(read, wanted)):
            bases = {(kind, game.item_base(n)[0]) for kind, n in stored[place]}
            for kind, name, key, icon, around in found:
                if (kind, game.item_base(name)[0]) in bases:
                    pictures[kind, name].append((key, icon, around))

    cards = []
    for name in sorted(set(counts["column"]) | set(counts["unit"]) | {n for _, n in pictures}):
        art = art_of(name)
        card = {"name": name, "new": name not in known, "art": uri(art, 96) if art is not None else None, "rows": []}
        for kind in ("column", "unit"):
            total, had = counts[kind][name], spread([(*k.split("/")[:2], k, i, a) for k, i, a in pictures[kind, name]], 60)
            if not total and not had:
                continue
            vecs = np.stack([cv2.resize(p[3], (24, 24)).astype(np.float32).ravel() for p in had]) if had else np.zeros((0, 1))
            vecs = vecs - vecs.mean(axis=1, keepdims=True) if len(vecs) else vecs
            card["rows"].append({"kind": kind, "reads": total, "pics": [
                {"id": had[i][2], "img": uri(had[i][3], 64), "big": uri(had[i][4])} for i in choose(vecs, SHOWN)]})
        cards.append(card)
    cards.sort(key=lambda c: (not c["new"], not any(r["pics"] for r in c["rows"]), -sum(r["reads"] for r in c["rows"])))
    names = sorted(set(game.items) | set(game.emblems))
    data = json.dumps(cards).replace("<", "\\u003c")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(PAGE.replace("__DATA__", data).replace("__NAMES__", json.dumps(names).replace("<", "\\u003c")),
                   encoding="utf-8")
    bare = [c["name"] for c in cards if not any(r["pics"] for r in c["rows"])]
    print(f"{len(cards)} item names, {sum(c['new'] for c in cards)} never confirmed -> {OUT} "
          f"({OUT.stat().st_size / 1e6:.1f} MB)\nno picture kept: {bare}\nno art: {[c['name'] for c in cards if not c['art']]}")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Item names check</title>
<style>
:root{--bg:#1e1f24;--card:#2a2b31;--fg:#e6e6e6;--dim:#a5a5b0;--acc:#7fd1ff;--bad:#ff7a7a}
body{background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif;margin:0;padding:0 16px 40px}
header{position:sticky;top:0;background:var(--bg);padding:12px 0;z-index:2;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
h1{font-size:18px;margin:0} h2{font-size:16px;margin:22px 0 10px}
button{background:#3a3c44;color:var(--fg);border:1px solid #555;border-radius:6px;padding:6px 10px;cursor:pointer;font:inherit}
button:hover{border-color:var(--acc)} button.save{background:#22506a;border-color:var(--acc)}
button.on{background:#5a2a2a;border-color:var(--bad)}
.dim{color:var(--dim);font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(570px,1fr));gap:12px}
.card{background:var(--card);border-radius:10px;padding:12px;border:2px solid transparent;display:flex;gap:14px}
.card.bad{border-color:var(--bad)}
.art{width:96px;flex:none}.art img,.noart{width:96px;height:96px;border-radius:4px;display:block}
.noart{display:flex;align-items:center;justify-content:center;text-align:center;border:1px dashed #666;box-sizing:border-box}
.body{flex:1;min-width:0}.name{font-size:16px;font-weight:600}
.line{display:flex;gap:4px;align-items:center;margin-top:8px;flex-wrap:wrap}.line .dim{width:76px}
.pic{padding:0;border:3px solid transparent;border-radius:6px;background:none;line-height:0}
.pic img{width:50px;height:50px;border-radius:3px}.pic.on{border-color:var(--bad)}.pic.on img{opacity:.55}
input{background:#15161a;color:var(--fg);border:1px solid #555;border-radius:6px;padding:6px;font:inherit;width:210px}
#zoom{position:fixed;display:none;border:2px solid var(--acc);border-radius:6px;pointer-events:none;z-index:5}
</style></head><body>
<header><h1>Item names check</h1><span id="stat" class="dim"></span>
<button class="save" onclick="save()">Save result</button>
<span class="dim">Leave a card alone if it is right. Click a picture that is not this item; "Wrong name" if none of them is. Hover a picture to see where it was. Radiant or not counts.</span></header>
<main id="main"></main><datalist id="names"></datalist><img id="zoom" alt="">
<script>
const CARDS=__DATA__, NAMES=__NAMES__, KEY='item_names_check_set19';
let A={names:{},pictures:{},notes:{}};
try{A=Object.assign(A,JSON.parse(localStorage.getItem(KEY)||'{}'))}catch(e){}
const el=(t,c,x)=>{const e=document.createElement(t); if(c)e.className=c; if(x!=null)e.textContent=x; return e};
const zoom=document.getElementById('zoom');
NAMES.forEach(n=>{const o=el('option'); o.value=n; document.getElementById('names').append(o)});
function stat(){try{localStorage.setItem(KEY,JSON.stringify(A))}catch(e){}
  document.getElementById('stat').textContent=`${CARDS.length} items · ${Object.keys(A.names).length} wrong names · ${Object.keys(A.pictures).length} wrong pictures`}
function card(c){
  const d=el('div','card'), art=el('div','art'), b=el('div','body');
  if(c.art){const i=el('img'); i.src=c.art; i.alt=''; art.append(i)} else art.append(el('div','noart','no official art'));
  art.append(el('div','dim','official art')); d.append(art,b); b.append(el('div','name',c.name));
  const pics=c.rows.flatMap(r=>r.pics), right=el('input'), note=el('input'), wrong=el('button',null,'Wrong name');
  const show=()=>{const n=c.name in A.names, p=pics.some(x=>x.id in A.pictures);
    d.classList.toggle('bad',n||p); wrong.classList.toggle('on',n); right.style.display=n||p?'':'none'; stat()};
  for(const r of c.rows){const l=el('div','line');
    const k=el('div','dim',r.kind==='column'?'in the column':'on units'); k.append(el('div',null,r.reads.toLocaleString()+' reads')); l.append(k);
    if(!r.pics.length) l.append(el('span','dim','no picture kept'));
    for(const p of r.pics){const q=el('button','pic'), i=el('img'); i.src=p.img; i.alt=p.id; q.append(i);
      q.classList.toggle('on',p.id in A.pictures);
      q.onclick=()=>{if(p.id in A.pictures) delete A.pictures[p.id]; else A.pictures[p.id]=right.value; q.classList.toggle('on',p.id in A.pictures); show()};
      q.onmouseenter=()=>{const b=q.getBoundingClientRect(); zoom.src=p.big; zoom.style.display='block'; zoom.style.width='340px';
        zoom.style.left=Math.min(b.left,innerWidth-360)+'px'; zoom.style.top=(b.bottom+320<innerHeight?b.bottom+6:Math.max(6,b.top-316))+'px'};
      q.onmouseleave=()=>{zoom.style.display='none'}; l.append(q)}
    b.append(l)}
  const l=el('div','line'); right.setAttribute('list','names'); right.placeholder='what is it? (empty = not sure)';
  right.value=A.names[c.name]||pics.map(p=>A.pictures[p.id]).find(x=>x)||'';
  right.onchange=()=>{const v=right.value.trim(); if(v&&!NAMES.includes(v)){alert('Not an item name of this set: '+v+'\nWrite it in the note instead.'); right.value=''; return}
    if(c.name in A.names) A.names[c.name]=v; pics.forEach(p=>{if(p.id in A.pictures) A.pictures[p.id]=v}); show()};
  wrong.onclick=()=>{if(c.name in A.names) delete A.names[c.name]; else A.names[c.name]=right.value; show()};
  note.placeholder='note'; note.value=A.notes[c.name]||'';
  note.onchange=()=>{const v=note.value.trim(); if(v) A.notes[c.name]=v; else delete A.notes[c.name]; stat()};
  l.append(wrong,right,note); b.append(l); show(); return d}
const has=c=>c.rows.some(r=>r.pics.length);
for(const [title,keep] of [['Never confirmed by you',c=>c.new&&has(c)],['Confirmed in Set 18, as read now',c=>!c.new&&has(c)],['No picture kept (rarely read)',c=>!has(c)]]){
  const cs=CARDS.filter(keep); if(!cs.length) continue;
  const g=el('div','grid'); cs.forEach(c=>g.append(card(c))); document.getElementById('main').append(el('h2',null,`${title} (${cs.length})`),g)}
stat();
function save(){const a=el('a'); a.href=URL.createObjectURL(new Blob([JSON.stringify(A,null,1)],{type:'application/json'})); a.download='item_names_check.json'; a.click()}
</script></body></html>"""


if __name__ == "__main__":
    main()
