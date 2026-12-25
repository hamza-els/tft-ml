"""
Set data and official art from MetaTFT, for sets Community Dragon doesn't have (it stopped at
Set 18, when TFT moved to its own client; checked 2026-12-23).

Usage:
    python scripts/fetch_metatft_set.py --set TFTSet19 [--from-file FILE] [--no-icons]

Output:
    assets/game_data/<set>.json, <set>_items.json, <set>_augments.json    (as fetch_game_data.py & co. write them)
    assets/templates/items/<Item>.png                  64 px, black behind
    assets/templates/augments_official/<Augment>__<tier>.png
    assets/templates/unit_portraits/<Champion>.png     for the labeler

The two Akalis are kept as forms ("Akali (K/DA)", "Akali (True Damage)") that share one name, as Set 18's
Luxes did. Mystical Instruments (Malzahar's five) are bought in the shop and sit on the bench, but can't
be fielded: champions with "bench_only". Items no set owns (Reforger, removers, duplicators), which
MetaTFT's list leaves out, are carried over from the previous set's file (--previous).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests

from src.utils.config import vision_cfg

URL = "https://data.metatft.com/lookups/{}_latest_en_us.json"
CDN = "https://cdn.metatft.com/file/metatft/{}/{}.png"
HEADERS = {"User-Agent": "Mozilla/5.0"}
DATA, TEMPLATES = Path("assets/game_data"), Path("assets/templates")
SAME_ITEM = {"Tacticians Crown": "Tactician's Crown", "Tacticians Shield": "Tactician's Shield"}   # spelling so far


def _text(s: str | None) -> str:
    return re.sub(r"<[^>]+>", "", s or "")


def _bench_only(u: dict) -> bool:
    """Malzahar's instruments: a cost and a shop tier, no traits; the copies fought with have other api names."""
    return not u.get("traits") and u["apiName"].startswith("DA_BaronNashor") and (u.get("cost") or 0) > 0


# Listed without unit counts there; read off the game's trait panel
NO_POINTS = {"Beach Pop": [3, 5, 7]}
NO_EMBLEM = ["Beach Pop Emblem"]        # not listed there, but in the game (its picture came with the item icons)


def _required_level(unlock: dict) -> int | None:
    """The level below which the champion can't be unlocked: a field of its own, or only in the text ("... at Level 8+")."""
    ways = [re.search(r"Level (\d+)\+", t) for t in (unlock.get("manual_conditions") or "").split(" / ")]
    return unlock.get("levelRequired") or (min(int(m[1]) for m in ways) if all(ways) else None)


def build_set(raw: dict, set_key: str) -> dict:
    sold = [u for u in raw["units"] if u.get("shopUnit") or _bench_only(u)]
    names = [u["name"] for u in sold]
    traits, slots = {}, {}
    for t in raw["traits"]:
        points = sorted({e["minUnits"] for e in t["effects"] if e.get("minUnits")}) or NO_POINTS.get(t["name"])
        if not points:
            continue
        traits[t["name"]] = {"api_name": t["apiName"], "breakpoints": points}
        if m := re.search(r"takes up (\d+) team slots", _text(t.get("desc"))):
            traits[t["name"]]["team_slots"] = slots[t["name"]] = int(m.group(1))
    champions = {}
    for u in sold:
        name = f"{u['name']} ({u['traits'][0]})" if names.count(u["name"]) > 1 and u["traits"] else u["name"]
        c = {"api_name": u["apiName"], "cost": u["cost"], "traits": list(u["traits"]), "pool": u.get("poolCount"),
             "unlock": (u.get("unlock") or {}).get("manual_conditions")}
        if level := _required_level(u.get("unlock") or {}):
            c["level"] = level
        if _bench_only(u):
            c["bench_only"] = True
        for t in u["traits"]:
            if t in slots:
                c["team_slots"] = slots[t]
        champions[name] = c
    items = [SAME_ITEM.get(i["name"], i["name"]) for i in raw["items"]]
    sizes = {}
    for a in raw["augments"]:
        n = (a.get("curveValues") or {}).get("MaxArmySizeIncrease")
        if n:
            sizes[a["name"]] = int(n[0][1])
    return {"set": set_key, "source": URL.format(set_key),
            "champions": dict(sorted(champions.items())), "traits": dict(sorted(traits.items())),
            "team_size_items": {n: 1 for n in sorted(items) if n.startswith("Tactician's ")},
            "emblems": emblems(sorted({*items, *NO_EMBLEM}), traits),
            "team_size_augments": dict(sorted(sizes.items())), "augment_items": {}}


def emblems(items: list[str], traits: dict) -> dict[str, str]:
    """Emblem -> trait, whatever the capitals ("IllBeats Emblem", trait Illbeats)."""
    low = {t.lower(): t for t in traits}
    return {n: low[n[:-len(" Emblem")].lower()] for n in sorted(items)
            if n.endswith(" Emblem") and n[:-len(" Emblem")].lower() in low}


def _kind(item: dict) -> str:
    tags = item.get("tags") or []
    for tag, kind in (("Component", "component_or_special"), ("Artifact", "artifact"), ("Emblem", "emblem"), ("Radiant", "radiant")):
        if tag in tags:
            return kind
    return "completed" if item.get("composition") else "other"


def _any_set(name: str, info: dict) -> bool:
    """Whether an item of the previous set belongs to no set in particular (consumables, anvils, supports)."""
    api = info.get("api_name") or ""
    return not (api.startswith("DA_") or info["kind"] == "emblem" or re.search(r"TFT\d+_Item_\w*Emblem", api))


def build_items(raw: dict, previous: dict) -> dict:
    all_items = raw["items"] + raw["armory_items"]
    by_api = {i["apiName"]: SAME_ITEM.get(i["name"], i["name"]) for i in all_items}
    out = {n: v for n, v in previous.items() if _any_set(n, v)}
    for i in all_items:
        out[by_api[i["apiName"]]] = {"api_name": i["apiName"], "kind": _kind(i),
                                     "recipe": [by_api[c] for c in i.get("composition") or [] if c in by_api]}
    return dict(sorted(out.items()))


def build_augments(raw: dict) -> dict:
    out: dict[str, dict] = {}
    for a in raw["augments"]:
        if not a.get("name"):
            continue
        e = out.setdefault(a["name"], {"api_names": [], "tiers": [], "rounds": []})
        e["api_names"].append(a["apiName"])
        tier = (a.get("rarity") or "").lower()
        if tier and tier not in e["tiers"]:
            e["tiers"].append(tier)
        e["rounds"] = sorted(set(e["rounds"]) | set(a.get("rounds") or []))
    return dict(sorted(out.items()))


def safe(name: str) -> str:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()       # cv2 can't open "Piñata.png"
    return re.sub(r'[<>"\\|?*]', "", plain).replace("/", "-").replace(":", "").strip()


# Most augment art comes as the game's uncoloured mask (pink shape, blue glow), drawn smaller than the
# finished icon. Zoom and colours (BGR at rows 8, 20, 32, 44, 56) fitted on 102 augments whose Set 18 icon
# is known, half against half: similarity 0.99 median; 5 of the 102 had really been redrawn.
MASK_ZOOM, PANEL = 1.17, (27, 28, 27)
TIER_COLOURS = {"gold": [(178, 241, 249), (152, 239, 247), (61, 229, 247), (16, 175, 200), (21, 140, 159)],
                "silver": [(255, 248, 195), (255, 248, 195), (214, 205, 157), (159, 147, 104), (151, 139, 96)],
                "prismatic": [(255, 151, 224), (255, 203, 238), (255, 208, 207), (255, 216, 199), (255, 186, 239)]}


def tint(img: np.ndarray, tier: str) -> np.ndarray:
    """A 64 px augment mask in its tier's colours on the icon's dark panel; finished art is returned as it is."""
    b, g, r = img[..., 0], img[..., 1], img[..., 2]
    if tier not in TIER_COLOURS or ((r > 150) & (g < 90) & (b > 150)).mean() < 0.02:
        return img
    c = (64 - 64 / MASK_ZOOM) / 2 * MASK_ZOOM
    shape = cv2.warpAffine(r, np.float32([[MASK_ZOOM, 0, -c], [0, MASK_ZOOM, -c]]), (64, 64)).astype(np.float32)[..., None] / 255
    rows = np.stack([np.interp(np.arange(64), (8, 20, 32, 44, 56), [k[i] for k in TIER_COLOURS[tier]]) for i in range(3)], axis=1)
    return np.clip(rows[:, None, :] * shape + np.float32(PANEL) * (1 - shape), 0, 255).astype(np.uint8)


def carry_over(names: dict[str, str], augments: dict, redrawn: set[str]) -> dict[str, str]:
    """
    Which footage templates of the previous set (names.json: stem, or stem@tier -> augment) still hold: the
    augment exists in the new set and its icon wasn't redrawn. Set 19 dropped the "I" of first tiers
    ("Glass Cannon I" -> "Glass Cannon"). Templates rendered from art (art__*) are rendered anew.
    """
    out = {}
    for stem, name in names.items():
        now = name if name in augments else re.sub(r" I$", "", name)
        if not stem.startswith("art__") and now in augments and now not in redrawn:
            out[stem] = now
    return {k: v for k, v in out.items() if k.split("@")[0] in out}


def _fetch(job: tuple[str, Path]) -> bool:
    url, dest = job
    for _ in range(3):
        try:
            r = requests.get(url, timeout=30, headers=HEADERS)
            if r.status_code == 404:
                return False
            r.raise_for_status()
            img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_UNCHANGED)
            if img is None:
                return False
            if img.ndim == 3 and img.shape[2] == 4:                # transparent background -> black
                img = (img[..., :3].astype(np.float32) * (img[..., 3:4].astype(np.float32) / 255)).astype(np.uint8)
            img = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
            if dest.parent.name == "augments_official":
                img = tint(img, dest.stem.rsplit("__", 1)[1])
            ok, buf = cv2.imencode(".png", img)
            dest.write_bytes(buf.tobytes())
            return True
        except requests.RequestException:
            time.sleep(2)
    return False


def icon_jobs(raw: dict) -> list[tuple[str, Path]]:
    jobs = [(CDN.format("items", i["apiName"].lower()), TEMPLATES / "items" / f"{safe(SAME_ITEM.get(i['name'], i['name']))}.png")
            for i in raw["items"] + raw["armory_items"]]
    jobs += [(CDN.format("augments", a["icon"].lower()),
              TEMPLATES / "augments_official" / f"{safe(a['name'])}__{(a.get('rarity') or 'unknown').lower()}.png")
             for a in raw["augments"] if a.get("icon") and a.get("name")]
    for u in raw["units"]:
        if u.get("name") and u["apiName"].startswith(("DA_", "TFT19_", "TFT_")):
            jobs.append((CDN.format("champions", u["apiName"].lower()), TEMPLATES / "unit_portraits" / f"{safe(u['name'])}__{u['apiName']}.png"))
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default=vision_cfg["game_data"]["set"])
    parser.add_argument("--previous", default="TFTSet18", help="set whose shared items (Reforger, ...) are carried over")
    parser.add_argument("--from-file")
    parser.add_argument("--no-icons", action="store_true")
    parser.add_argument("--icons", help="Only this icon folder (items, augments_official, unit_portraits)")
    args = parser.parse_args()
    if args.from_file:
        raw = json.loads(Path(args.from_file).read_text(encoding="utf-8"))
    else:
        r = requests.get(URL.format(args.set), timeout=120, headers=HEADERS)
        r.raise_for_status()
        raw = r.json()
    game = build_set(raw, args.set)
    items = build_items(raw, json.loads((DATA / f"{args.previous}_items.json").read_text(encoding="utf-8")))
    augments = build_augments(raw)
    for name, data in ((args.set, game), (f"{args.set}_items", items), (f"{args.set}_augments", augments)):
        (DATA / f"{name}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"{len(game['champions'])} champions, {len(game['traits'])} traits, {len(items)} items, {len(augments)} augments; "
          f"emblems {len(game['emblems'])}, team size: {game['team_size_items']} {game['team_size_augments']}")
    if args.no_icons:
        return
    jobs = [(url, dest) for dest, url in {d: u for u, d in icon_jobs(raw)}.items()]     # an augment listed twice: once
    jobs = [j for j in jobs if args.icons in (None, j[1].parent.name)]
    for d in {dest.parent for _, dest in jobs}:
        d.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(_fetch, jobs))
    print(f"{sum(got)}/{len(jobs)} icons; missing: {[d.name for (_, d), ok in zip(jobs, got) if not ok][:40]}")


if __name__ == "__main__":
    main()
