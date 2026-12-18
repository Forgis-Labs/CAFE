"""Leakage-free validation scoring and readout selection for CAFE 1.0.

No test row or test label is read anywhere in this module:
  C   mean over splits of norm_k(max_C training-split CV accuracy, K)  (cafe.heads.c.validate_split)
  FE  mean over head seeds (0, 1, 2) and outer folds of the 3-fold inner block-CV AUROC at the chosen ridge penalty
      (cafe.heads.fe.validate_seed)

Note on Task A: public Forgis/CAFE 1.0 distributes Eval-only series for A (no separate Tuning series), so leakage-free
validation runs on C and FE, matching Section 3.2 of the technical report.

Readout selection: given an ordered menu of candidate validation runs, compute each
candidate's validation CAFE score (mean of its C and FE validation means over the common datasets) and pick the first
candidate in menu order within tie_tol (default 0.005) of the best validation CAFE score."""
from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import data
from .embed import EMBED

VAL_TASKS = ("C", "FE")
TIE_TOL = 0.005
DISK_BUDGET = 2 * 2 ** 30


def _bytes(d: Path) -> int:
    n = 0
    for f in Path(d).rglob("*.npy"):
        try:
            n += f.stat().st_size
        except FileNotFoundError:
            pass
    return n


# ------------------------------------------------------------------------------------------------ worker jobs
def _job_c_val(fpath, ytr, tr, C, K, mapped):
    from threadpoolctl import threadpool_limits
    from .heads import c as HC
    with threadpool_limits(1):
        F = np.load(fpath, mmap_mode="r")
        return HC.validate_split(F, ytr, tr, C, K, mapped)


def _job_fe_val(fpath, id_, seed, root):
    from threadpoolctl import threadpool_limits
    from .heads import fe as HF
    with threadpool_limits(1):
        ds = data.FEData(id_, root)
        F = np.load(fpath, mmap_mode="r")
        r = HF.validate_seed(ds, F, seed)
        # Convert numpy array to compact summary + per-fold means for JSON serialisation
        arr = r["inner"]
        fold_means = [float(np.nanmean(arr[i])) for i in range(len(r["folds"]))] if len(arr) else []
        return dict(
            seed=r["seed"],
            folds=r["folds"],
            n_fits=int(len(arr)),
            n_cols=int(arr.shape[1]) if arr.ndim == 2 else 0,
            val=r["val"],
            val_kept_point=r["val_kept_point"],
            fold_means=fold_means,
        )


def _finish_c(results: list[dict]) -> dict:
    vals = [r["val_cafe"] for r in results]
    val = float(np.mean(vals)) if vals and all(v is not None for v in vals) else None
    return dict(val=val, splits=results)


def _finish_fe(results: list[dict]) -> dict:
    vals = [r["val"] for r in results if r["val"] is not None]
    kept = [r["val_kept_point"] for r in results if r["val_kept_point"] is not None]
    weights = [r["n_fits"] for r in results if r["val"] is not None]
    if vals and sum(weights) > 0:
        val = float(np.average(vals, weights=weights))
    else:
        val = None
    val_kept = float(np.average(kept, weights=weights)) if kept and len(kept) == len(weights) and sum(weights) > 0 else None
    return dict(val=val, val_kept_point=val_kept, seeds=results)


# ------------------------------------------------------------------------------------------------ summary
def summary(records: dict, tasks=VAL_TASKS) -> dict:
    out, means = {}, []
    for t in tasks:
        ids = [d["id"] for d in data.datasets(t)]
        scored = [i for i in ids if f"{t}|{i}" in records]
        if not scored:
            continue
        vals = {i: records[f"{t}|{i}"]["val"] for i in scored}
        valid = [v for v in vals.values() if v is not None]
        mean = float(np.mean(valid)) if valid else None
        out[t] = dict(
            mean=mean,
            n_valid=len(valid),
            n_scored=len(scored),
            n_total=len(ids),
            complete=len(scored) == len(ids),
            datasets=vals,
        )
        if mean is not None:
            means.append(mean)
    return dict(
        tasks=out,
        validation_cafe=float(np.mean(means)) if means else None,
        tasks_in_choice=[t for t in tasks if t in out and out[t]["mean"] is not None],
    )


# ------------------------------------------------------------------------------------------------ runner
def run(enc, out: Path, tasks=VAL_TASKS, ids=None, procs: int = 8, root=None, keep_features: bool = True, log=None) -> dict:
    """Compute leakage-free validation scores for `enc` on C and FE (never reads test rows or test labels)."""
    tasks = tuple(t.strip().upper() for t in tasks if t.strip())
    bad_tasks = [t for t in tasks if t not in VAL_TASKS]
    if bad_tasks:
        raise ValueError(
            f"unsupported validation task(s) {bad_tasks}: public CAFE 1.0 distributes Eval-only series for A, "
            f"so leakage-free validation runs on {list(VAL_TASKS)}"
        )
    log = log or (lambda m: print(m, flush=True))
    rdir = Path(out) / enc.name
    rdir.mkdir(parents=True, exist_ok=True)
    settings = {k: getattr(enc, k) for k in ("max_len", "fixed_length", "width_per_channel", "store_float16")}
    sf = rdir / "encoder.json"
    if sf.exists() and json.loads(sf.read_text(encoding="utf-8")) != settings:
        raise SystemExit(
            f"{rdir} holds results from other encoder settings ({sf.read_text(encoding='utf-8').strip()}); "
            "delete it or choose another --out"
        )
    sf.write_text(json.dumps(settings) + "\n", encoding="utf-8")

    vf = rdir / "validation.json"
    existing = json.loads(vf.read_text(encoding="utf-8")) if vf.exists() else {}
    records = dict(existing.get("records", {}))

    todo = [
        d for d in data.datasets()
        if d["task"] in tasks and (ids is None or d["id"] in ids) and f"{d['task']}|{d['id']}" not in records
    ]

    def _write():
        s = summary(records, tasks=VAL_TASKS)
        payload = dict(
            model=enc.name,
            protocol="CAFE 1.0 validation (non-test only): C training-split CV (norm_k), FE 3-fold inner block-CV AUROC",
            encoder=settings,
            validation_cafe=s["validation_cafe"],
            tasks_in_choice=s["tasks_in_choice"],
            tasks=s["tasks"],
            records=records,
        )
        vf.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        return payload

    if not todo:
        return _write()

    from .heads import fe as HF

    def _embed_if_needed(t, i, fdir):
        if (fdir / "features.npy").exists() and (fdir / "features.json").exists():
            return json.loads((fdir / "features.json").read_text(encoding="utf-8")), 0.0
        t0 = time.time()
        info = EMBED[t](enc, i, fdir, root)
        return info, round(time.time() - t0, 1)

    def _run_one_inline(t, i, fdir):
        if t == "C":
            d = data.load_c(i, root)
            side = json.loads((fdir / "features.json").read_text(encoding="utf-8"))
            res = [_job_c_val(str(fdir / "features.npy"), d["y"][tr], tr, side["n_channels"], d["n_classes"], side["mapped"])
                   for tr, _ in d["splits"]]
            return _finish_c(res)
        res = [_job_fe_val(str(fdir / "features.npy"), i, s, root) for s in HF.SEEDS]
        return _finish_fe(res)

    if procs <= 1:
        for d in todo:
            t, i = d["task"], d["id"]
            fdir = rdir / "features" / t / i
            t0 = time.time()
            _, embed_s = _embed_if_needed(t, i, fdir)
            rec = _run_one_inline(t, i, fdir)
            rec["embed_s"] = embed_s
            rec["wall_s"] = round(time.time() - t0, 1)
            records[f"{t}|{i}"] = rec
            if not keep_features:
                shutil.rmtree(fdir, ignore_errors=True)
            _write()
            vstr = f"{rec['val']:.6f}" if rec["val"] is not None else "None"
            log(f"[cafe val] {t}|{i}: {vstr} ({rec['wall_s']}s)")
        return _write()

    pending = []

    def finish(block):
        for p in list(pending):
            if not block and not all(f.done() for f in p["fs"]):
                continue
            k = f"{p['task']}|{p['id']}"
            rec = p["fin"]([f.result() for f in p["fs"]])
            rec["embed_s"] = p["embed_s"]
            rec["wall_s"] = round(time.time() - p["t0"], 1)
            records[k] = rec
            if not keep_features:
                shutil.rmtree(p["fdir"], ignore_errors=True)
            _write()
            pending.remove(p)
            vstr = f"{rec['val']:.6f}" if rec["val"] is not None else "None"
            log(f"[cafe val] {k}: {vstr} ({rec['wall_s']}s)")

    with ProcessPoolExecutor(procs) as pool:
        for d in todo:
            finish(block=False)
            if not keep_features and sum(_bytes(p["fdir"]) for p in pending) > DISK_BUDGET:
                finish(block=True)
            t, i = d["task"], d["id"]
            fdir = rdir / "features" / t / i
            t0 = time.time()
            _, embed_s = _embed_if_needed(t, i, fdir)
            if t == "C":
                dc = data.load_c(i, root)
                side = json.loads((fdir / "features.json").read_text(encoding="utf-8"))
                fs = [
                    pool.submit(_job_c_val, str(fdir / "features.npy"), dc["y"][tr], tr, side["n_channels"],
                                dc["n_classes"], side["mapped"])
                    for tr, _ in dc["splits"]
                ]
                fin = _finish_c
            else:
                fs = [pool.submit(_job_fe_val, str(fdir / "features.npy"), i, s, root) for s in HF.SEEDS]
                fin = _finish_fe
            pending.append(dict(task=t, id=i, fs=fs, fin=fin, fdir=fdir, t0=t0, embed_s=embed_s))
            finish(block=False)
        finish(block=True)

    return _write()


# ------------------------------------------------------------------------------------------------ readout selection
def _load_val(path: Path) -> tuple[Path, dict]:
    p = Path(path)
    vf = p / "validation.json" if p.is_dir() else p
    if not vf.exists():
        raise FileNotFoundError(f"no validation.json at {vf}")
    return vf, json.loads(vf.read_text(encoding="utf-8"))


def select(paths, tie_tol: float = TIE_TOL, tasks=VAL_TASKS, require_same_datasets: bool = True) -> dict:
    """Select one readout from ordered candidate validation runs:
    highest validation CAFE score (mean over tasks of the task validation means on the common datasets);
    ties within `tie_tol` (default 0.005) go to the earliest candidate in menu order."""
    if not paths:
        raise ValueError("provide at least one candidate validation folder or validation.json")
    loaded = [_load_val(Path(p)) for p in paths]

    common = {}
    used_tasks = []
    for t in tasks:
        sets = []
        for vf, doc in loaded:
            ds_map = doc.get("tasks", {}).get(t, {}).get("datasets", {})
            valid_ids = {k for k, v in ds_map.items() if v is not None}
            sets.append((doc.get("model", vf.parent.name), valid_ids))
        if all(not s for _, s in sets):
            continue
        if require_same_datasets and len({frozenset(s) for _, s in sets}) > 1:
            union = set().union(*(s for _, s in sets))
            gaps = [f"{name} missing {sorted(union - s)}" for name, s in sets if union - s]
            raise ValueError(f"incomplete/mismatched {t} validation datasets across candidates: {'; '.join(gaps)}")
        inter = sorted(set.intersection(*(s for _, s in sets)))
        if inter:
            common[t] = inter
            used_tasks.append(t)

    if not used_tasks:
        raise ValueError("no common non-null validation datasets found across candidates")

    rows = []
    for vf, doc in loaded:
        t_means = {}
        for t in used_tasks:
            ds_map = doc["tasks"][t]["datasets"]
            t_means[t] = float(np.mean([ds_map[i] for i in common[t]]))
        vc = float(np.mean([t_means[t] for t in used_tasks]))
        rows.append(dict(
            name=doc.get("model", vf.parent.name),
            path=str(vf),
            tasks=t_means,
            validation_cafe=vc,
        ))

    best = max(r["validation_cafe"] for r in rows)
    chosen = next(r["name"] for r in rows if r["validation_cafe"] >= best - tie_tol - 1e-12)
    for r in rows:
        r["delta_to_best"] = round(r["validation_cafe"] - best, 6)
        r["selected"] = r["name"] == chosen

    return dict(
        rule=f"highest validation CAFE score (mean over {used_tasks}); ties within {tie_tol} to earliest candidate",
        tie_tol=float(tie_tol),
        tasks=used_tasks,
        common_datasets={t: len(common[t]) for t in used_tasks},
        selected=chosen,
        candidates=rows,
    )


def markdown(res: dict) -> str:
    tasks = res["tasks"]
    cols = ["candidate"] + [f"{t}_val" for t in tasks] + ["CAFE_val", "delta", "pick"]
    hdr = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] + ["---:"] * (len(cols) - 2) + ["---"]) + " |"
    lines = [hdr, sep]
    for r in res["candidates"]:
        vals = [r["name"]] + [f"{r['tasks'][t]:.4f}" for t in tasks] + [
            f"{r['validation_cafe']:.4f}",
            f"{r['delta_to_best']:+.4f}",
            "SELECTED" if r["selected"] else "",
        ]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)
