"""The dataset registry (datasets.json) and the loaders.

Data root: the argument, else $CAFE_DATA, else ~/cafe-data. Layout, one folder per dataset:
  C/<id>/   series.npz (the recordings), task.json (format, rows, splits, label map, number of classes)
  A/<id>/   <series>.npz (X (time, channels), y, tr) for every Eval series, task.json (series list, clusters)
  FE/<id>/  card.json, rows.parquet, recordings.parquet, series.npy, task.json (input channels, lead times)
Every file is listed in datasets.json with its sha256 (verify())."""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASKS = ("C", "A", "FE")
CONTEXT = 512


@lru_cache(None)
def _registry() -> tuple:
    return tuple(json.loads((HERE / "datasets.json").read_text(encoding="utf-8"))["datasets"])


def datasets(task: str | None = None) -> list[dict]:
    """Registry entries {id, task, name, system, licence, source, restricted, seed, files} in leaderboard order;
    seed is the integer that seeds the dataset's bootstrap draws."""
    return [d for t in TASKS if task in (None, t) for d in _registry() if d["task"] == t]


def entry(task: str, id_: str) -> dict:
    for d in _registry():
        if d["task"] == task and d["id"] == id_:
            return d
    raise KeyError(f"no dataset {task}/{id_}")


def default_root() -> Path:
    return Path(os.environ.get("CAFE_DATA") or Path.home() / "cafe-data")


def root(r=None) -> Path:
    p = Path(r or default_root()).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"data root {p} does not exist (set CAFE_DATA)")
    return p


def folder(task: str, id_: str, r=None) -> Path:
    return root(r) / task / id_


def _task(task, id_, r):
    return json.loads((folder(task, id_, r) / "task.json").read_text(encoding="utf-8"))


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def verify(task: str | None = None, r=None, only: dict | None = None) -> list[str]:
    """Files that are missing or differ from their sha256 in the registry (of one task, or only one dataset)."""
    bad = []
    for d in [only] if only else datasets(task):
        for name, sha in d["files"].items():
            p = folder(d["task"], d["id"], r) / name
            if not p.exists() or _sha256(p) != sha:
                bad.append(f"{d['task']}/{d['id']}/{name}")
    return bad


# ------------------------------------------------------------------------------------------------ C
def load_c(id_: str, r=None) -> dict:
    """X: the recordings the board embeds, (channels, time) float32 each (a list when lengths differ), y int64,
    splits [(train, test)] (positions in X), n_classes, n_train (official training rows first, or None)."""
    s = _task("C", id_, r)
    z = np.load(folder("C", id_, r) / "series.npz")
    rows = np.asarray(s["rows"], np.int64)
    if s["format"] == "ragged":
        X, lab = [], []
        for part in ("train", "test"):
            flat, lens = z[f"{part}_Xflat"], z[f"{part}_lengths"]
            ends = np.cumsum(lens)
            X += [flat[:, e - n:e] for e, n in zip(ends, lens)]
            lab += [str(v) for v in z[f"{part}_y"]]
        X = [np.ascontiguousarray(X[i], np.float32) for i in rows]
        lab = [lab[i] for i in rows]
    else:
        X = z["X"][rows]
        if s["format"] == "ntc":
            X = np.transpose(X, (0, 2, 1))
        X = np.ascontiguousarray(X, np.float32)
        lab = [str(v) for v in z["y"][rows]]
    y = np.asarray([s["label_map"][v] for v in lab], np.int64)
    splits = [(np.asarray(p["train"], np.int64), np.asarray(p["test"], np.int64)) for p in s["splits"]]
    return dict(X=X, y=y, splits=splits, n_classes=int(s["n_classes"]), n_train=s.get("n_train"),
                n_channels=int(X[0].shape[0]))


# ------------------------------------------------------------------------------------------------ A
def a_series(id_: str, r=None) -> dict:
    """task.json of an A dataset: window, k, clusters and the Eval series (name, T, prefix, chance, sliding_window)."""
    return _task("A", id_, r)


def load_a_series(id_: str, name: str, r=None):
    """-> X (time, channels) float64, y int, prefix length."""
    z = np.load(folder("A", id_, r) / f"{name}.npz")
    return np.asarray(z["X"], np.float64), np.asarray(z["y"]).astype(int), int(z["tr"])


# ------------------------------------------------------------------------------------------------ FE
class FEData:
    """One FE dataset: 512-sample contexts before each row's forecast time, labels per lead time, folds, blocks."""

    def __init__(self, id_: str, r=None):
        import pandas as pd
        self.folder = folder("FE", id_, r)
        self.card = json.loads((self.folder / "card.json").read_text(encoding="utf-8"))
        t = json.loads((self.folder / "task.json").read_text(encoding="utf-8"))
        self.rows = pd.read_parquet(self.folder / "rows.parquet")
        self.recordings = pd.read_parquet(self.folder / "recordings.parquet")
        self.n = len(self.rows)
        a = np.stack([self.rows["recording"].to_numpy(), self.rows["t"].to_numpy()]).astype(np.int64)
        if self.n != t["n"] or hashlib.sha1(a.tobytes()).hexdigest()[:16] != t["rows_sha"]:
            raise RuntimeError(f"FE/{id_}: rows differ from task.json")
        self.lead_times = np.asarray(self.card["lead_times"], np.int64)
        if self.lead_times.tolist() != t["lead_times"]:
            raise RuntimeError(f"FE/{id_}: lead times differ from task.json")
        keep = set(t["kept_lead_times"])
        self.kept = [j for j, d in enumerate(self.lead_times.tolist()) if d in keep]
        self.channels = list(t["channels"])
        self.folds = self.rows["fold"].to_numpy()
        self.block = self.rows["block"].to_numpy()
        self.ctx = self.rows["ctx"].to_numpy()
        self.series = np.load(self.folder / "series.npy", mmap_mode="r")

    def contexts(self, idx=None) -> np.ndarray:
        """(len(idx), channels, 512) float32."""
        idx = np.arange(self.n) if idx is None else np.asarray(idx)
        t = self.ctx[idx][:, None] + np.arange(CONTEXT)[None, :]
        x = np.asarray(self.series[t.ravel()]).reshape(len(idx), CONTEXT, -1)
        if len(self.channels) != x.shape[2]:
            x = x[:, :, self.channels]
        return np.ascontiguousarray(x.transpose(0, 2, 1)).astype(np.float32)

    def labels(self, kind: str = "point") -> np.ndarray:
        """(n, lead times) uint8. point: an event is in progress at t + lead; window: an event starts in (t, t + lead]."""
        return self.rows[[f"y_{kind}_{int(d)}" for d in self.lead_times]].to_numpy()

    def train_rows(self, fold: int, seed: int, max_train: int = 8000) -> np.ndarray:
        """At most 8,000 purged training rows of the fold, drawn with numpy default_rng(1000 seed + fold)."""
        tr_all = np.flatnonzero(self.rows[f"train_ok_f{fold}"].to_numpy().astype(bool))
        rng = np.random.default_rng(1000 * seed + fold)
        return np.sort(rng.choice(tr_all, min(max_train, len(tr_all)), replace=False))
