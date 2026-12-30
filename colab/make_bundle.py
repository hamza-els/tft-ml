"""Pack code, training data and weights for Colab: python colab/make_bundle.py OUT_FOLDER   -> tft_bundle.zip, tft_training.ipynb"""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / "tft_data/datasets/next_action_v4"
WEIGHTS = Path.home() / "tft_data/experiments/next_action"
SCORED = ("play_v3_copy_all_0.pt", "play_v3_copy_all_1.pt", "play_v4_copy_256x4e20_0.pt", "play_v4_copy_128x4e20_0.pt", "play_v4_copy_384x4e20_0.pt", "space_v4_graded_0.pt")

TEXT = """# TFT training
1. **Runtime > Change runtime type > T4 GPU** (only the first time)
2. **Runtime > Run all**, and allow access to Google Drive

It works through `jobs.json` in the folder *TFT Colab* and puts everything into *TFT Colab/results*. If the session is cut off, press **Run all** again: it goes on from the last finished pass."""
CELLS = [
    "import torch\nassert torch.cuda.is_available(), 'No graphics card: Runtime > Change runtime type > T4 GPU, then Run all again'\nprint(torch.cuda.get_device_name(0))",
    "from google.colab import drive\ndrive.mount('/content/drive')",
    "import zipfile, shutil\nfrom pathlib import Path\nF = Path('/content/drive/MyDrive/TFT Colab')\nshutil.copyfile(F / 'tft_bundle.zip', '/content/tft_bundle.zip')\n"
    "shutil.rmtree('/content/tft', ignore_errors=True)\nzipfile.ZipFile('/content/tft_bundle.zip').extractall('/content/tft')\nprint('unpacked')",
    "!cd /content/tft && python -u colab/run_jobs.py data '/content/drive/MyDrive/TFT Colab/results'",
]


def notebook() -> dict:
    def cell(kind, text):
        more = {"outputs": [], "execution_count": None} if kind == "code" else {}
        return {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True), **more}
    return {"nbformat": 4, "nbformat_minor": 0, "cells": [cell("markdown", TEXT), *(cell("code", c) for c in CELLS)],
            "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}}


def files():
    for folder in ("src", "colab"):
        for p in sorted((ROOT / folder).rglob("*.py")):
            yield p, p.relative_to(ROOT).as_posix()
    for p in [*(ROOT / "configs").glob("*.yaml"), *(ROOT / "assets/game_data").glob("*.json"), *(ROOT / "assets/templates/hud").glob("*.png")]:
        yield p, p.relative_to(ROOT).as_posix()
    for p in [DATA / "know.pkl", DATA / "shops.pkl", DATA / "rounds_next.pkl", DATA / "split.json", *sorted((DATA / "play").glob("*.pkl"))]:
        yield p, "data/" + p.relative_to(DATA).as_posix()
    for name in SCORED:
        yield WEIGHTS / name, f"data/weights/{name}"


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    out = a.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    build = DATA.parent / "tft_bundle.zip"                       # built on the local disk, then copied once
    with zipfile.ZipFile(build, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for path, name in files():
            z.write(path, name)
    shutil.copyfile(build, out / build.name)
    (out / "tft_training.ipynb").write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    print(f"{build.stat().st_size / 1e6:.0f} MB")
