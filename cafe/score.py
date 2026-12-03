"""Embed every dataset, run the heads, write <out>/<model>/cells.npz ("C|<id>", "A|<id>", "FE|<id>": float64 arrays of
10,001 values) and summary.json (task scores, CAFE score, 95% intervals, timing).

The encoder runs in this process; the heads run in a pool of single-threaded worker processes while the next dataset is
embedded (with --drop-features at most about 2 GB of features wait on disk). Task score = mean of its datasets' cells (draw by draw); CAFE = mean of the three task scores; an interval is the
2.5 and 97.5 percentiles of the draws. Scores computed here are self-reported."""
from __future__ import annotations

import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import data
from .embed import EMBED

TASKS = data.TASKS
DISK_BUDGET = 2 * 2 ** 30          # with --drop-features, wait for the heads above this much pending feature data


def _bytes(d: Path) -> int:
    n = 0
    for f in Path(d).rglob("*.npy"):
        try:
            n += f.stat().st_size
        except FileNotFoundError:                      # an A series deleted by its worker meanwhile
            pass
    return n


# ------------------------------------------------------------------------------------------------ worker jobs
def _job_c(fpath, ytr, tr, te, C, mapped):
    from threadpoolctl import threadpool_limits
    from .heads import c as HC
    with threadpool_limits(1):
        F = np.load(fpath, mmap_mode="r")
        return HC.predict_split(F, ytr, tr, te, C, mapped)


def _job_a(fpath, id_, name, chance, sw, w, root, drop):
    from threadpoolctl import threadpool_limits
    from .heads import a as HA
    with threadpool_limits(1):
        _, y, tr = data.load_a_series(id_, name, root)
        F = np.load(fpath)
        side = json.loads(Path(fpath).with_suffix(".json").read_text(encoding="utf-8"))
        if drop:
            Path(fpath).unlink()
        return HA.series_value(F, side["mapped"], np.asarray(side["ends"]), y, tr, chance, sw, w)


def _job_fe(fpath, id_, seed, seed_key, root):
    from threadpoolctl import threadpool_limits
    from .heads import fe as HF
    with threadpool_limits(1):
        ds = data.FEData(id_, root)
        F = np.load(fpath, mmap_mode="r")
        return HF.seed_value(ds, F, seed, seed_key)


def submit(pool, task, id_, fdir: Path, root, drop=False, procs=8):
    """The head jobs of one dataset -> (futures, or a callable that submits them once the features exist; the A callback
    that submits a series as soon as it is stored, at most 2 x procs waiting with drop; finish(results) -> cell)."""
    e = data.entry(task, id_)
    if task == "A":
        from concurrent.futures import wait
        from .heads import a as HA
        t = data.a_series(id_, root)
        fs = []

        def on_series(x):
            if drop:
                while sum(not f.done() for f in fs) >= 2 * procs:
                    wait([f for f in fs if not f.done()], return_when="FIRST_COMPLETED")
            fs.append(pool.submit(_job_a, str(fdir / f"{x['name']}.npy"), id_, x["name"], x["chance"],
                                  x["sliding_window"], t["window"], root, drop))
        return fs, on_series, lambda r: HA.cell(e["seed"], dict(zip([x["name"] for x in t["series"]], r)), t.get("clusters"))
    if task == "C":
        from .heads import c as HC
        d = data.load_c(id_, root)
        tests = [d["y"][te] for _, te in d["splits"]]

        def jobs():
            side = json.loads((fdir / "features.json").read_text(encoding="utf-8"))
            return [pool.submit(_job_c, str(fdir / "features.npy"), d["y"][tr], tr, te, side["n_channels"], side["mapped"])
                    for tr, te in d["splits"]]
        return jobs, None, lambda r: HC.cell(e["seed"], r, tests, d["n_classes"])
    from .heads import fe as HF

    def jobs():
        return [pool.submit(_job_fe, str(fdir / "features.npy"), id_, s, e["seed"], root) for s in HF.SEEDS]
    return jobs, None, HF.cell


# ------------------------------------------------------------------------------------------------ run
def ci(x):
    return float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))


def summary(cells: dict) -> dict:
    out, task_draws = {}, {}
    for t in TASKS:
        ids = [d["id"] for d in data.datasets(t)]
        have = [i for i in ids if f"{t}|{i}" in cells]
        if not have:
            continue
        dr = np.mean([cells[f"{t}|{i}"] for i in have], 0)
        lo, hi = ci(dr)
        out[t] = dict(v=float(dr[0]), lo=lo, hi=hi, n_datasets=len(have), complete=len(have) == len(ids))
        if len(have) == len(ids):
            task_draws[t] = dr
    if len(task_draws) == 3:
        dr = np.mean([task_draws[t] for t in TASKS], 0)
        lo, hi = ci(dr)
        out["CAFE"] = dict(v=float(dr[0]), lo=lo, hi=hi)
    return out


def _peak_mb():
    try:
        import resource
    except ImportError:                                # Windows
        return None, None
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    k = 2 ** 20 if sys.platform == "darwin" else 1024     # ru_maxrss: bytes on macOS, KiB on Linux
    return round(s.ru_maxrss / k), round(c.ru_maxrss / k)


def run(enc, out: Path, tasks=TASKS, ids=None, procs=8, root=None, keep_features=True, log=None):
    log = log or (lambda m: print(m, flush=True))
    rdir = Path(out) / enc.name
    rdir.mkdir(parents=True, exist_ok=True)
    settings = {k: getattr(enc, k) for k in ("max_len", "fixed_length", "width_per_channel", "store_float16")}
    sf = rdir / "encoder.json"
    if sf.exists() and json.loads(sf.read_text(encoding="utf-8")) != settings:
        raise SystemExit(f"{rdir} holds cells from other encoder settings ({sf.read_text(encoding='utf-8').strip()}); "
                         "delete it or choose another --out")
    sf.write_text(json.dumps(settings) + "\n", encoding="utf-8")
    cf = rdir / "cells.npz"
    cells = dict(np.load(cf)) if cf.exists() else {}
    timing = json.loads((rdir / "timing.json").read_text(encoding="utf-8")) if (rdir / "timing.json").exists() else {}
    todo = [d for d in data.datasets() if d["task"] in tasks and (ids is None or d["id"] in ids)
            and f"{d['task']}|{d['id']}" not in cells]
    pending = []

    def finish(block):
        for p in list(pending):
            if not block and not all(f.done() for f in p["fs"]):
                continue
            k = f"{p['task']}|{p['id']}"
            cells[k] = np.asarray(p["fin"]([f.result() for f in p["fs"]]), np.float64)
            timing[k] = dict(embed_s=p["embed_s"], wall_s=round(time.time() - p["t0"], 1), **p["info"])
            np.savez(cf, **cells)
            (rdir / "timing.json").write_text(json.dumps(timing, indent=1) + "\n")
            if not keep_features:
                shutil.rmtree(p["fdir"], ignore_errors=True)
            pending.remove(p)
            log(f"[cafe] {k}: {cells[k][0]:.6f} ({timing[k]['wall_s']}s)")

    with ProcessPoolExecutor(procs) as pool:
        for d in todo:
            finish(block=False)
            if not keep_features and sum(_bytes(p["fdir"]) for p in pending) > DISK_BUDGET:
                finish(block=True)                      # bounded disk while features are dropped
            t, i = d["task"], d["id"]
            fdir = rdir / "features" / t / i
            t0 = time.time()
            fs, on_series, fin = submit(pool, t, i, fdir, root, not keep_features, procs)
            info = EMBED[t](enc, i, fdir, root, on_series) if on_series else EMBED[t](enc, i, fdir, root)
            if callable(fs):
                fs = fs()
            pending.append(dict(task=t, id=i, fs=fs, fin=fin, fdir=fdir, t0=t0, embed_s=round(time.time() - t0, 1), info=info))
            finish(block=False)
        finish(block=True)
    s = summary(cells)
    s["peak_rss_mb"] = dict(zip(("main", "worker"), _peak_mb()))
    (rdir / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    return s

