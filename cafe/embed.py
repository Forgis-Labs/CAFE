"""Run an encoder over a dataset under the input rule and store its features.

Input rule and batching:
  C   every recording, in calls of c_rows_per_call recordings; shorter than 512 samples: stretched to 512 (linear
      interpolation, align_corners False, float64); longer: resampled to 512 by block averaging (fixed_length) or the
      most recent min(T, max_len) samples; equal shapes embedded together.
  A   the windows of 256 samples of every Eval series (heads.a.windows), in calls of a_rows_per_call windows.
  FE  the 512-sample context of every row, in calls of 4,096 rows.
Storage (store_float16 True): float16 above 4,096 columns; above 8,192 columns the features are mapped to 8,192 with
common.map_wide on the training rows (A: the prefix windows of the series; C: the official training rows, where the
dataset has them). Each feature file F.npy has a sidecar F.json (n_channels, mapped)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import data
from .heads import a as HA
from .heads.common import DSTAR, map_wide

L = 512
FE_CHUNK = 4096


def c_rows_per_call(enc, C):
    D = (enc.width_per_channel or 0) * C
    return int(max(16, min(8192, 3e8 // max(1, D), 50000 // max(1, C))))


def a_rows_per_call(enc, C):
    D = (enc.width_per_channel or 1) * C
    return int(max(16, min(4096, 2.5e8 // D, 50000 // C)))


def stretch(s):
    """(C, T) -> (C, 512), linear interpolation in float64."""
    import torch
    import torch.nn.functional as tF
    a = torch.from_numpy(np.ascontiguousarray(np.asarray(s[None], np.float64)))
    return tF.interpolate(a, size=L, mode="linear", align_corners=False).numpy()[0].astype(np.float32)


def area(s):
    """(C, T > 512) -> (C, 512), block averages in float64."""
    import torch
    x = torch.from_numpy(np.ascontiguousarray(s, np.float64))[None]
    return torch.nn.functional.adaptive_avg_pool1d(x, L)[0].numpy().astype(np.float32)


def c_input(enc, s):
    """The one window the encoder sees of a recording (C, T)."""
    s = np.asarray(s, np.float32)
    T = s.shape[1]
    if T < L:
        return stretch(s)
    if T == L:
        return s
    if enc.fixed_length:
        return area(s)
    n = min(T, enc.max_len or T)
    return np.ascontiguousarray(s[:, T - n:], np.float32)


def c_features(enc, series) -> np.ndarray:
    n, C = len(series), int(np.asarray(series[0]).shape[0])
    chunk = c_rows_per_call(enc, C)
    F = None
    for i in range(0, n, chunk):
        part = [c_input(enc, s) for s in series[i:i + chunk]]
        groups = {}
        for k, s in enumerate(part):
            groups.setdefault(s.shape, []).append(k)
        out = None
        for ks in groups.values():
            for j in range(0, len(ks), chunk):
                kk = ks[j:j + chunk]
                Z = enc(np.stack([part[k] for k in kk], 0))
                if out is None:
                    out = np.zeros((len(part), Z.shape[1]), np.float32)
                out[kk] = Z
        if not np.isfinite(out).all():
            raise ValueError(f"{enc.name}: non-finite features")
        if F is None:
            F = np.empty((n, out.shape[1]), np.float32)
        F[i:i + len(out)] = out
    return F


def _save(path: Path, F, **side):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(F).all():
        raise ValueError(f"{path}: non-finite stored features (float16 overflow? set store_float16 = False)")
    np.save(path.with_suffix(".npy"), F)
    path.with_suffix(".json").write_text(json.dumps(dict(D=int(F.shape[1]), dtype=str(F.dtype), **side)))


def _half(enc, wide):
    return np.float16 if enc.store_float16 and wide else np.float32


def embed_c(enc, id_, fdir: Path, root=None):
    d = data.load_c(id_, root)
    F = c_features(enc, d["X"])
    D = F.shape[1]
    if D > DSTAR:
        F = F.astype(_half(enc, True))
    if D > DSTAR and d["n_train"]:
        Fs, mapped = map_wide(F, np.arange(d["n_train"])).astype(_half(enc, True)), True
    else:
        Fs, mapped = F.astype(_half(enc, D > 4096)), False
    _save(fdir / "features", Fs, n_channels=d["n_channels"], D_native=int(D), mapped=mapped)
    return dict(n=len(d["X"]), C=d["n_channels"], D=int(D))


def embed_a(enc, id_, fdir: Path, root=None, on_series=None):
    """on_series(series entry) is called once each series is stored (its head can start)."""
    t = data.a_series(id_, root)
    w = int(t["window"])
    for x in t["series"]:
        X, _, tr = data.load_a_series(id_, x["name"], root)
        T, C = X.shape
        chunk = a_rows_per_call(enc, C)
        starts, ends = HA.windows(T, w, tr)
        parts = []
        for i in range(0, len(ends), chunk):
            xw = HA.extract(X, starts[i:i + chunk], ends[i:i + chunk]).transpose(0, 2, 1).astype(np.float32)
            parts.append(enc(xw))
        F = np.concatenate(parts)
        D = F.shape[1]
        if D > DSTAR:
            F = F.astype(_half(enc, True))
            G = map_wide(F, np.flatnonzero(HA.train_mask(ends, tr))).astype(_half(enc, True))
        else:
            G = F.astype(_half(enc, D > 4096))
        _save(fdir / x["name"], G, ends=ends.tolist(), D_native=int(D), mapped=bool(D > DSTAR))
        if on_series:
            on_series(x)
    return dict(n_series=len(t["series"]))


def embed_fe(enc, id_, fdir: Path, root=None):
    ds = data.FEData(id_, root)
    parts = [enc(ds.contexts(np.arange(i, min(ds.n, i + FE_CHUNK)))) for i in range(0, ds.n, FE_CHUNK)]
    F = np.concatenate(parts, 0)
    F = F.astype(_half(enc, F.shape[1] > 4096))
    _save(fdir / "features", F, n_channels=len(ds.channels))
    return dict(n=int(ds.n), C=len(ds.channels), D=int(F.shape[1]))


EMBED = {"C": embed_c, "A": embed_a, "FE": embed_fe}
