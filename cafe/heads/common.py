"""Shared head input: winsorise and standardise on the training rows, and above 8,192 columns the fixed Gaussian projection P.

P (D x 8,192, entries N(0, 1/8,192)) is the same matrix for every model, dataset and task. Row block b (rows 1,024 b to
1,024 b + 1,023) = numpy PCG64(SeedSequence([20261009, b])).standard_normal((1024, 8192), float32) * float32(1/sqrt(8192)),
so the P of a smaller D is the first D rows of the P of a larger D."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

DSTAR = 8192
PROJ_SEED = 20261009
PBLOCK = 1024
CHUNK = 4096
_SCALE = np.float32(1.0 / np.sqrt(DSTAR))


@lru_cache(maxsize=64)                 # up to 2 GB of blocks, enough for D = 65,536
def proj_block(b: int) -> np.ndarray:
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([PROJ_SEED, int(b)])))
    blk = g.standard_normal((PBLOCK, DSTAR), dtype=np.float32) * _SCALE
    blk.flags.writeable = False
    return blk


def proj_rows(a: int, b: int) -> np.ndarray:
    """Rows a..b-1 of P (float32)."""
    out = np.empty((b - a, DSTAR), np.float32)
    for blk in range(a // PBLOCK, (b - 1) // PBLOCK + 1):
        B = proj_block(blk)
        lo, hi = max(a, blk * PBLOCK), min(b, (blk + 1) * PBLOCK)
        out[lo - a:hi - a] = B[lo - blk * PBLOCK:hi - blk * PBLOCK]
    return out


def pct_cols(S, n, qs):
    """numpy 'linear' percentiles from the column-sorted rows S (n, w)."""
    out = []
    for q in qs:
        p = q / 100 * (n - 1)
        lo = int(np.floor(p))
        hi = min(lo + 1, n - 1)
        f = p - lo
        out.append(S[lo] + f * (S[hi] - S[lo]))
    return out


class DStarMap:
    """Fitted on training rows: winsorise at the 0.1 / 99.9 percentiles, standardise (sd < 1e-12 -> 1, non-finite -> 0);
    above 8,192 columns the result is multiplied by P. float64 output (n, min(D, 8192))."""

    def fit(self, X):
        X = np.nan_to_num(np.asarray(X, np.float64).reshape(len(X), -1), nan=0.0, posinf=0.0, neginf=0.0)
        self.D = X.shape[1]
        self.lo, self.hi = np.percentile(X, [0.1, 99.9], axis=0)
        Z = np.clip(X, self.lo, self.hi)
        self.mu = Z.mean(0)
        sd = Z.std(0)
        self.sd = np.where(sd < 1e-12, 1.0, sd)
        self.projected = self.D > DSTAR
        return self

    def standardise(self, X):
        X = np.nan_to_num(np.asarray(X, np.float64).reshape(len(X), -1), nan=0.0, posinf=0.0, neginf=0.0)
        return (np.clip(X, self.lo, self.hi) - self.mu) / self.sd

    def transform(self, X):
        Z = self.standardise(X)
        if not self.projected:
            return Z
        out = np.zeros((len(Z), DSTAR))
        for a in range(0, self.D, CHUNK):
            b = min(self.D, a + CHUNK)
            out += Z[:, a:b] @ proj_rows(a, b).astype(np.float64)
        return out


def map_wide(F, train_idx) -> np.ndarray:
    """Features wider than 8,192 columns -> (n, 8192) float64, mapped once when they are stored: per column chunk of
    4,096, winsorise at the training rows' 0.1 / 99.9 percentiles, standardise with the training mean and sd
    (sd < 1e-9 -> 1), multiply by the rows of P, accumulate."""
    n, D = int(F.shape[0]), int(F.shape[1])
    tr = np.asarray(train_idx, np.int64)
    ntr = len(tr)
    acc = np.zeros((n, DSTAR))
    for a in range(0, D, CHUNK):
        b = min(D, a + CHUNK)
        Fc = np.asarray(F[:, a:b], np.float32)
        if not np.isfinite(Fc).all():
            Fc = np.nan_to_num(Fc, nan=0.0, posinf=0.0, neginf=0.0)
        X = Fc.astype(np.float64)
        S = np.sort(X[tr], 0)
        lo, hi = pct_cols(S, ntr, [0.1, 99.9])
        del S
        Xc = np.clip(X, lo, hi)
        Xt = Xc[tr]
        mu = Xt.sum(0) / ntr
        sd = np.sqrt(np.maximum((Xt * Xt).sum(0) / ntr - mu * mu, 0))
        sd = np.where(sd < 1e-9, 1.0, sd)
        acc += ((Xc - mu) / sd) @ proj_rows(a, b).astype(np.float64)
    return acc
