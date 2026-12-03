"""Rebuild every number of the leaderboard from the released cells (results/cells.npz), on a CPU, and check it
against the committed results.

    cafe reproduce            rebuild and compare with results/board.json (exit 1 on any difference)
    cafe reproduce --write    rebuild and overwrite results/board.json and results/leaderboard.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import stats

RESULTS = Path(__file__).resolve().parent.parent / "results"
RANKED = ["Saturn-20M", "Saturn-10M", "Saturn-1M", "Chronos-2", "Mantis", "NuTime", "TiRex-2", "Timestral-209M", "t0",
          "Timestral-123M", "Timestral-28M", "Timestral-5M", "kumo-forecast", "TimesFM-3", "Toto-Open-Base-1.0",
          "TimesFM-2.5-200M"]
REFERENCES = ["ZERO", "untrained Saturn", "LightGBM", "XGBoost", "CatBoost", "RealMLP", "MultiROCKET-Hydra",
              "level statistics", "persistence", "raw-window LR", "raw-window kNN"]
ELO_GUESTS = {"ZERO": "ZERO", "untrained Saturn": "untrained Saturn", "XGBoost": "XGBoost", "LightGBM": "LightGBM",
              "CatBoost": "CatBoost", "RealMLP": "RealMLP",
              "raw window": {"C": "raw-window LR", "A": "raw-window kNN", "FE": "persistence"}}


def load_cells(path=RESULTS / "cells.npz"):
    z = np.load(path)
    return {tuple(k.split("|")): z[k].astype(np.float64) for k in z.files}


def datasets():
    from . import data
    return {t: [d["id"] for d in data.datasets(t)] for t in stats.TASKS}


def build(cells=None, ranked=RANKED):
    cells = load_cells() if cells is None else cells
    guests = {k: v if isinstance(v, dict) else {t: v for t in stats.TASKS} for k, v in ELO_GUESTS.items()}
    return stats.board(cells, datasets(), ranked, REFERENCES, guests)


def _json(x):
    if isinstance(x, dict):
        return {k: _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def write(b, out=RESULTS):
    out.mkdir(exist_ok=True)
    (out / "board.json").write_text(json.dumps(_json(b), indent=1) + "\n", encoding="utf-8")
    (out / "leaderboard.md").write_text(markdown(b), encoding="utf-8")


def f4(x):
    return f"{x:.4f}"


def markdown(b):
    L = ["| # | tier | model | CAFE [95% interval] | C | A | FE | Elo |", "| --: | --: | --- | --- | --: | --: | --: | --: |"]
    for x in b["rows"]:
        L.append(f"| {x['rank']} | {x['tier']} | {x['model']} | **{f4(x['CAFE'])}** [{f4(x['CAFE_ci'][0])}, {f4(x['CAFE_ci'][1])}] | "
                 f"{f4(x['C'])} | {f4(x['A'])} | {f4(x['FE'])} | {x['Elo']:.0f} |")
    L += ["", "| reference (not ranked) | CAFE [95% interval] | C | A | FE |", "| --- | --- | --: | --: | --: |"]
    for x in b["references"]:
        c = "" if x["CAFE"] is None else f"{f4(x['CAFE'])} [{f4(x['CAFE_ci'][0])}, {f4(x['CAFE_ci'][1])}]"
        L.append(f"| {x['model']} | {c} | " + " | ".join("" if x[t] is None else f4(x[t]) for t in stats.TASKS) + " |")
    return "\n".join(L) + "\n"


def compare(new, old, path="", tol=1e-9):
    """Differences between two board dicts: numbers within tol, everything else equal."""
    if isinstance(old, dict):
        keys = set(old) | set(new)
        return [d for k in sorted(keys) for d in compare(new.get(k), old.get(k), f"{path}.{k}", tol)]
    if isinstance(old, list):
        if not isinstance(new, list) or len(new) != len(old):
            return [path]
        return [d for i, (a, b) in enumerate(zip(new, old)) for d in compare(a, b, f"{path}[{i}]", tol)]
    if isinstance(old, float) and isinstance(new, (int, float)):
        return [] if abs(new - old) <= tol * max(1.0, abs(old)) else [f"{path}: {new} != {old}"]
    return [] if new == old else [f"{path}: {new!r} != {old!r}"]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    b = _json(build())
    if "--write" in argv:
        write(b)
        print(f"wrote {RESULTS / 'board.json'} and {RESULTS / 'leaderboard.md'}")
        return 0
    diff = compare(b, json.loads((RESULTS / "board.json").read_text(encoding="utf-8")))
    print(markdown(b))
    if diff:
        print(f"{len(diff)} differences from results/board.json, first: {diff[:5]}")
        return 1
    print("Every number matches results/board.json.")
    return 0
