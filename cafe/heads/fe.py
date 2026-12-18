"""Task FE: the PrecursorBench scorer (protocol v1.4, numpy path): ridge per lead time, stratified AUROC, block bootstrap.

Per head seed s and test fold k: at most 8,000 purged training rows (default_rng(1000 s + k)). Width rule (C input
channels): D > 256 C and 256 C < 8,192 -> winsorise + standardise, multiply by P[:D, :256 C] * sqrt(8192 / D), exact ridge
(primal when 256 C <= n_train, else dual); D > 8,192 -> standardise, project with P, dual ridge on the kernel;
D <= 512 -> winsorise inside the ridge; 512 < D <= 2,048 -> standardise, ridge; above -> exact ridge (primal form when
D < n_train, else dual). Ridge on -1/+1 labels, one penalty per label among 13 values 10^-2 .. 10^4 by AUROC in a 3-fold
inner split over the training rows' blocks. Test predictions rounded to float16. AUROC within strata (fold x unit or
recording x calendar month), point labels, mean over the kept lead times. Draws: block multiplicities from
SeedSequence([1, dataset seed]). Cell: mean of head seeds 0, 1, 2."""
from __future__ import annotations

import datetime as _dt

import numpy as np

from .common import DSTAR, PBLOCK, PROJ_SEED, pct_cols, proj_rows

ALPHAS = np.logspace(-2, 4, 13)
CH = 8192
CLIP_MAX = 512
PRIMAL_MAX = 2048
W14 = 256
SEEDS = (0, 1, 2)
B = 10000


# ------------------------------------------------------------------------------------------------ ridge
def _auroc_cols(score, y):
    r = np.argsort(np.argsort(score, 0, kind="stable"), 0, kind="stable").astype(np.float64) + 1
    yy = y.astype(np.float64)
    npos, nneg = yy.sum(0), (1 - yy).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = ((r * yy).sum(0) - npos * (npos + 1) / 2) / (npos * nneg)
    return np.where((npos > 0) & (nneg > 0), a, np.nan)


def _inner_folds(groups):
    ug = np.unique(groups)
    perm = np.random.default_rng(0).permutation(len(ug))
    fo = np.empty(len(ug), int)
    fo[perm] = np.arange(len(ug)) % 3
    f_of = fo[np.searchsorted(ug, groups)]
    if len(ug) < 3:
        f_of = np.arange(len(groups)) * 3 // len(groups)
    return f_of


def _stats(F, Y, mu, sd):
    p, d = F.shape[1], Y.shape[1]
    n = 0
    s, S, sy, ZY = np.zeros(p), np.zeros((p, p)), np.zeros(d), np.zeros((p, d))
    for a in range(0, len(F), CH):
        Z = (F[a:a + CH].astype(np.float64) - mu) / sd
        y = Y[a:a + CH].astype(np.float64)
        n += len(Z)
        s += Z.sum(0)
        S += Z.T @ Z
        sy += y.sum(0)
        ZY += Z.T @ y
    return [n, s, S, sy, ZY]


def _solve(st):
    n, s, S, sy, ZY = st
    m, yb = s / n, sy / n
    G = S - n * np.outer(m, m)
    XtY = ZY - n * np.outer(m, yb)
    lam, Q = np.linalg.eigh(G)
    return m, yb, np.maximum(lam, 0), Q, Q.T @ XtY


def ridge(Ftr, Ytr, groups, apply, clip=True):
    Ftr = np.asarray(Ftr, np.float32)
    if clip and Ftr.shape[1] <= CLIP_MAX:
        lo, hi = np.percentile(Ftr, [0.1, 99.9], axis=0)
        Ftr = np.clip(Ftr, lo, hi)
        apply = [np.clip(A, lo, hi) for A in apply]
    mu = Ftr.mean(0).astype(np.float64)
    sd = Ftr.std(0).astype(np.float64)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Ys = (2.0 * Ytr - 1.0).astype(np.float32)
    f_of = _inner_folds(groups)
    parts = [_stats(Ftr[f_of == i], Ys[f_of == i], mu, sd) for i in range(3)]
    tot = [sum(p[k] for p in parts) for k in range(5)]
    score = np.zeros((len(ALPHAS), Ytr.shape[1]))
    for i in range(3):
        m, yb, lam, Q, Rr = _solve([tot[k] - parts[i][k] for k in range(5)])
        va = np.flatnonzero(f_of == i)
        P = ((Ftr[va].astype(np.float64) - mu) / sd - m) @ Q
        for a, al in enumerate(ALPHAS):
            pred = P @ (Rr / (lam + al)[:, None]) + yb
            score[a] += np.nan_to_num(_auroc_cols(pred, Ytr[va]), nan=0.5)
    best = score.argmax(0)
    m, yb, lam, Q, Rr = _solve(tot)
    coef = Q @ (Rr / (lam[:, None] + ALPHAS[best][None, :]))
    return [((np.asarray(A, np.float32).astype(np.float64) - mu) / sd - m) @ coef + yb for A in apply]


def _primal_ridge(Z, ntr, Ytr, groups):
    """Exact ridge with an unpenalised intercept through the D x D covariance."""
    f_of = _inner_folds(groups)
    score = np.zeros((len(ALPHAS), Ytr.shape[1]))
    X = np.asarray(Z, np.float64)
    Xtr = X[:ntr]
    Ys = 2.0 * Ytr - 1.0
    lam = np.asarray(ALPHAS, np.float64)

    def fit(I):
        A = Xtr[I]
        mu = A.mean(0)
        Ac = A - mu
        e, V = np.linalg.eigh(Ac.T @ Ac)
        e = np.maximum(e, 0)
        y = Ys[I]
        yb = y.mean(0)
        return mu, e, V, V.T @ (Ac.T @ (y - yb)), yb

    for i in range(3):
        I, Vr = np.flatnonzero(f_of != i), np.flatnonzero(f_of == i)
        mu, e, V, G, yb = fit(I)
        Bm = (Xtr[Vr] - mu) @ V
        for a in range(len(ALPHAS)):
            pred = Bm @ (G / (e + lam[a])[:, None]) + yb
            score[a] += np.nan_to_num(_auroc_cols(pred, Ytr[Vr]), nan=0.5)
    best = score.argmax(0)
    mu, e, V, G, yb = fit(np.arange(ntr))
    pred = ((X[ntr:] - mu) @ V) @ (G / (e[:, None] + lam[best][None, :])) + yb
    return pred.astype(np.float32)


def _dual_ridge(Ztr, Zte, Ytr, groups, D, K=None, ntr=None):
    """Exact ridge in kernel form; penalty grid times the mean diagonal of the centred training Gram / n_train when
    D > n_train. Given features with D < n_train, the identical primal form is solved instead (faster)."""
    if K is None and Ztr.shape[1] == D and D < len(Ztr):
        return _primal_ridge(np.concatenate([Ztr, Zte], 0), len(Ztr), Ytr, groups)
    ntr = len(Ztr) if K is None else ntr
    if K is None:
        Z1 = Ztr.astype(np.float64)
        K = np.concatenate([Z1 @ Z1.T, Zte.astype(np.float64) @ Z1.T])
    Ktt = K[:ntr]

    def centred(I, V):
        KII = Ktt[I][:, I]
        r = KII.mean(0)
        c = r.mean()
        Kc = KII - r[None, :] - r[:, None] + c
        KVI = K[V][:, I]
        return Kc, KVI - KVI.mean(1, keepdims=True) - r[None, :] + c

    Kc_all, KVc_test = centred(np.arange(ntr), np.arange(ntr, K.shape[0]))
    s = float(np.diagonal(Kc_all).mean()) / ntr if D > ntr else 1.0
    lam = np.asarray(ALPHAS, np.float64) * s
    f_of = _inner_folds(groups)
    Ys = 2.0 * Ytr - 1.0
    score = np.zeros((len(ALPHAS), Ytr.shape[1]))
    for i in range(3):
        I, V = np.flatnonzero(f_of != i), np.flatnonzero(f_of == i)
        Kc, KVc = centred(I, V)
        e, U = np.linalg.eigh(Kc)
        e = np.maximum(e, 0)
        y = Ys[I]
        yb = y.mean(0)
        C = U.T @ (y - yb)
        Bm = KVc @ U
        for a in range(len(ALPHAS)):
            pred = Bm @ (C / (e + lam[a])[:, None]) + yb
            score[a] += np.nan_to_num(_auroc_cols(pred, Ytr[V]), nan=0.5)
    best = score.argmax(0)
    e, U = np.linalg.eigh(Kc_all)
    e = np.maximum(e, 0)
    yb = Ys.mean(0)
    C = U.T @ (Ys - yb)
    pred = (KVc_test @ U) @ (C / (e[:, None] + lam[best][None, :])) + yb
    return pred.astype(np.float32)


# ------------------------------------------------------------------------------------------------ head input
def _prepare_wide(F, tr, te):
    Ftr = np.asarray(F[tr], np.float32).astype(np.float64)
    lo, hi = np.percentile(Ftr, [0.1, 99.9], axis=0)
    Z = np.clip(Ftr, lo, hi)
    mu = Z.mean(0)
    sd = np.sqrt(np.maximum((Z * Z).mean(0) - mu * mu, 0))
    sd = np.where(sd < 1e-9, 1.0, sd)

    def tf(rows):
        return ((np.clip(np.asarray(F[rows], np.float32).astype(np.float64), lo, hi) - mu) / sd).astype(np.float32)
    return tf(tr), tf(te)


def _prepare_wide_w(F, tr, te):
    Ftr = np.asarray(F[tr], np.float32)
    n = len(Ftr)
    S = np.sort(Ftr.astype(np.float64), 0)
    lo, hi = pct_cols(S, n, [0.1, 99.9])
    del S
    s1, s2 = np.zeros(F.shape[1]), np.zeros(F.shape[1])
    for a in range(0, n, 2048):
        z = np.clip(Ftr[a:a + 2048].astype(np.float64), lo, hi)
        s1 += z.sum(0)
        s2 += (z * z).sum(0)
    mu = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - mu * mu, 0))
    sd = np.where(sd < 1e-9, 1.0, sd)

    def tf(rows):
        out = np.empty((len(rows), F.shape[1]), np.float32)
        for a in range(0, len(rows), 2048):
            z = np.asarray(F[rows[a:a + 2048]], np.float32).astype(np.float64)
            out[a:a + len(z)] = ((np.clip(z, lo, hi) - mu) / sd).astype(np.float32)
        return out
    return tf(tr), tf(te)


def proj_w(D, d_out):
    """P[:D, :d_out] * sqrt(8192 / D), float32."""
    out = np.empty((D, d_out), np.float32)
    s = np.float32(1.0 / np.sqrt(DSTAR))
    for blk in range((D - 1) // PBLOCK + 1):
        g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([PROJ_SEED, int(blk)])))
        B_ = g.standard_normal((PBLOCK, DSTAR), dtype=np.float32) * s
        lo, hi = blk * PBLOCK, min(D, (blk + 1) * PBLOCK)
        out[lo:hi] = B_[:hi - lo, :d_out]
    return np.ascontiguousarray(out * np.float32(np.sqrt(DSTAR / D)), np.float32)


def _matmul64(Z, P, rows=2048, cols=4096):
    out = np.zeros((Z.shape[0], P.shape[1]), np.float64)
    for c0 in range(0, Z.shape[1], cols):
        Pc = P[c0:c0 + cols].astype(np.float64)
        for r0 in range(0, Z.shape[0], rows):
            out[r0:r0 + rows] += Z[r0:r0 + rows, c0:c0 + cols].astype(np.float64) @ Pc
    return out.astype(np.float32)


def _projected_kernel(F, tr, te, chunk=4096):
    ntr = len(tr)
    rows = np.concatenate([tr, te])
    D = F.shape[1]
    acc = np.zeros((len(rows), DSTAR))
    for a in range(0, D, chunk):
        b = min(D, a + chunk)
        X = np.nan_to_num(np.asarray(F[rows, a:b], np.float32), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
        S = np.sort(X[:ntr], 0)
        lo, hi = pct_cols(S, ntr, [0.1, 99.9])
        Xc = np.clip(X, lo, hi)
        mu = Xc[:ntr].sum(0) / ntr
        sd = np.sqrt(np.maximum((Xc[:ntr] * Xc[:ntr]).sum(0) / ntr - mu * mu, 0))
        sd = np.where(sd < 1e-9, 1.0, sd)
        acc += ((Xc - mu) / sd) @ proj_rows(a, b).astype(np.float64)
    return acc @ acc[:ntr].T


# ------------------------------------------------------------------------------------------------ predictions
def predict(ds, F, seed, max_train=8000):
    """Cross-fitted test predictions (n, 2 leads) of one head seed (point labels, then window labels)."""
    D = F.shape[1]
    C = len(ds.channels)
    Y = np.concatenate([ds.labels("point"), ds.labels("window")], 1).astype(bool)
    block = ds.block
    wmap = D > W14 * C and W14 * C < DSTAR
    proj = not wmap and D > DSTAR
    if not proj:
        F = np.asarray(F, np.float32)
        if not np.isfinite(F).all():
            F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
    Pw = proj_w(D, W14 * C) if wmap else None
    pred = np.zeros(Y.shape, np.float32)
    for k in range(int(ds.folds.max()) + 1):
        te = np.flatnonzero(ds.folds == k)
        tr = ds.train_rows(k, seed, max_train)
        if len(te) == 0 or len(tr) < 50:
            continue
        if wmap:
            Ztr, Zte = _prepare_wide_w(F, tr, te)
            Z = _matmul64(np.concatenate([Ztr, Zte], 0), Pw)
            d_out, ntr = W14 * C, len(tr)
            p = _primal_ridge(Z, ntr, Y[tr], block[tr]) if d_out <= ntr else \
                _dual_ridge(Z[:ntr], Z[ntr:], Y[tr], block[tr], d_out)
        elif proj:
            K = _projected_kernel(F, tr, te)
            p = _dual_ridge(None, None, Y[tr], block[tr], DSTAR, K=K, ntr=len(tr))
            del K
        elif D <= CLIP_MAX:
            (p,) = ridge(F[tr], Y[tr], block[tr], [F[te]])
            p = p.astype(np.float32)
        elif D > PRIMAL_MAX:
            Ztr, Zte = _prepare_wide(F, tr, te)
            p = _dual_ridge(Ztr, Zte, Y[tr], block[tr], D)
        else:
            Ztr, Zte = _prepare_wide(F, tr, te)
            (p,) = ridge(Ztr, Y[tr], block[tr], [Zte], clip=False)
            p = p.astype(np.float32)
        pred[te] = p
    return pred.astype(np.float16).astype(np.float32)


# ------------------------------------------------------------------------------------------------ AUROC and draws
def strata(ds):
    """Test fold x unit (or recording) x calendar month where recordings carry a start time."""
    fold = ds.folds.astype(np.int64)
    unit = ds.rows["unit"].to_numpy().astype(np.int64)
    rec = ds.rows["recording"].to_numpy().astype(np.int64)
    if len(np.unique(unit)) > 1:
        u = unit
    elif len(np.unique(rec)) > 1:
        u = rec
    else:
        u = None
    t0 = ds.recordings["t0_unix"].to_numpy(np.float64)
    if u is not None and bool(np.isfinite(t0).all()):
        rate = float(ds.card["sampling_period_s"])
        a0 = np.array([int(round(x / rate)) for x in t0], np.int64)[rec]
        sec = (a0 + ds.rows["t_rec"].to_numpy().astype(np.int64) - 1) * rate
        month = np.array([_dt.datetime.fromtimestamp(float(s), _dt.timezone.utc).month - 1 for s in sec], np.int64)
        return fold * 10 ** 9 + u * 12 + month
    if u is not None:
        return fold * 10 ** 9 + u
    return fold


def multiplicities(G, nb, seed_key):
    rng = np.random.default_rng(np.random.SeedSequence([1, seed_key]))
    mult = np.zeros((G, nb))
    for b in range(nb):
        np.add.at(mult[:, b], rng.integers(0, G, G), 1.0)
    return mult


def _pair_counts(score_, y, st_, bidx, G):
    order = np.lexsort((score_, st_))
    s, yy, st, b = score_[order], y[order], st_[order], bidx[order]
    start = np.flatnonzero(np.r_[True, (st[1:] != st[:-1]) | (s[1:] != s[:-1])])
    ng = len(start)
    gid = np.repeat(np.arange(ng), np.diff(np.r_[start, len(s)]))
    gp = np.bincount(gid[yy] * G + b[yy], minlength=ng * G).reshape(ng, G).astype(np.float64)
    gn = np.bincount(gid[~yy] * G + b[~yy], minlength=ng * G).reshape(ng, G).astype(np.float64)
    gst = st[start]
    sstart = np.flatnonzero(np.r_[True, gst[1:] != gst[:-1]])
    sid = np.repeat(np.arange(len(sstart)), np.diff(np.r_[sstart, ng]))
    before = np.cumsum(gn, 0) - gn
    below = before - before[sstart][sid]
    N = gp.T @ (below + 0.5 * gn)
    P = np.add.reduceat(gp, sstart, 0).T @ np.add.reduceat(gn, sstart, 0)
    return N, P


def _auroc_draws(N, P, Mm):
    num = (Mm * (N @ Mm)).sum(0)
    den = (Mm * (P @ Mm)).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def seed_value(ds, F, seed, seed_key, nb=B):
    """Horizon mean of one head seed: (1 + nb,) float32, the full-data AUROC and nb draws."""
    Yp = ds.labels("point").astype(bool)
    st = strata(ds)
    ub, bidx = np.unique(ds.block, return_inverse=True)
    G = len(ub)
    Mm = np.concatenate([np.ones((G, 1)), multiplicities(G, nb, seed_key)], 1)
    P_ = predict(ds, F, seed)
    A = np.zeros((1 + nb, len(ds.lead_times)), np.float32)
    for j in range(len(ds.lead_times)):
        N, P2 = _pair_counts(P_[:, j].astype(np.float64), Yp[:, j], st, bidx.astype(np.int64), G)
        A[:, j] = _auroc_draws(N, P2, Mm)
    with np.errstate(invalid="ignore"):
        return np.nanmean(A[:, ds.kept], 1)


def cell(seed_values) -> np.ndarray:
    """Mean of the head seeds' values -> (1 + B,) float64."""
    return np.stack(seed_values).mean(0)[:B + 1].astype(np.float64)


# ------------------------------------------------------------------------------------------------ inner-CV validation
def _ridge_inner_cv(Ftr, Ytr, groups, clip=True) -> np.ndarray:
    """3-fold inner block-CV AUROC at the chosen ridge penalty per column (reads training rows only)."""
    Ftr = np.asarray(Ftr, np.float32)
    if clip and Ftr.shape[1] <= CLIP_MAX:
        lo, hi = np.percentile(Ftr, [0.1, 99.9], axis=0)
        Ftr = np.clip(Ftr, lo, hi)
    mu = Ftr.mean(0).astype(np.float64)
    sd = Ftr.std(0).astype(np.float64)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Ys = (2.0 * Ytr - 1.0).astype(np.float32)
    f_of = _inner_folds(groups)
    parts = [_stats(Ftr[f_of == i], Ys[f_of == i], mu, sd) for i in range(3)]
    tot = [sum(p[k] for p in parts) for k in range(5)]
    score = np.zeros((len(ALPHAS), Ytr.shape[1]))
    for i in range(3):
        m, yb, lam, Q, Rr = _solve([tot[k] - parts[i][k] for k in range(5)])
        va = np.flatnonzero(f_of == i)
        P = ((Ftr[va].astype(np.float64) - mu) / sd - m) @ Q
        for a, al in enumerate(ALPHAS):
            pred = P @ (Rr / (lam + al)[:, None]) + yb
            score[a] += np.nan_to_num(_auroc_cols(pred, Ytr[va]), nan=0.5)
    return (score.max(0) / 3.0).astype(np.float32)


def _primal_ridge_inner_cv(Ztr, Ytr, groups) -> np.ndarray:
    """3-fold inner block-CV AUROC for primal ridge (reads training rows only)."""
    f_of = _inner_folds(groups)
    score = np.zeros((len(ALPHAS), Ytr.shape[1]))
    Xtr = np.asarray(Ztr, np.float64)
    Ys = 2.0 * Ytr - 1.0
    lam = np.asarray(ALPHAS, np.float64)

    def fit(I):
        A = Xtr[I]
        mu = A.mean(0)
        Ac = A - mu
        e, V = np.linalg.eigh(Ac.T @ Ac)
        e = np.maximum(e, 0)
        y = Ys[I]
        yb = y.mean(0)
        return mu, e, V, V.T @ (Ac.T @ (y - yb)), yb

    for i in range(3):
        I, Vr = np.flatnonzero(f_of != i), np.flatnonzero(f_of == i)
        mu, e, V, G, yb = fit(I)
        Bm = (Xtr[Vr] - mu) @ V
        for a in range(len(ALPHAS)):
            pred = Bm @ (G / (e + lam[a])[:, None]) + yb
            score[a] += np.nan_to_num(_auroc_cols(pred, Ytr[Vr]), nan=0.5)
    return (score.max(0) / 3.0).astype(np.float32)


def _dual_ridge_inner_cv(Ztr, Ytr, groups, D, Ktt=None) -> np.ndarray:
    """3-fold inner block-CV AUROC for dual ridge (reads training rows only)."""
    if Ktt is None and Ztr.shape[1] == D and D < len(Ztr):
        return _primal_ridge_inner_cv(Ztr, Ytr, groups)
    if Ktt is None:
        Z1 = Ztr.astype(np.float64)
        Ktt = Z1 @ Z1.T
    ntr = Ktt.shape[0]

    def centred(I, V):
        KII = Ktt[I][:, I]
        r = KII.mean(0)
        c = r.mean()
        Kc = KII - r[None, :] - r[:, None] + c
        KVI = Ktt[V][:, I]
        return Kc, KVI - KVI.mean(1, keepdims=True) - r[None, :] + c

    r_all = Ktt.mean(0)
    Kc_diag = np.diagonal(Ktt) - 2.0 * r_all + r_all.mean()
    s = float(Kc_diag.mean()) / ntr if D > ntr else 1.0
    lam = np.asarray(ALPHAS, np.float64) * s
    f_of = _inner_folds(groups)
    Ys = 2.0 * Ytr - 1.0
    score = np.zeros((len(ALPHAS), Ytr.shape[1]))
    for i in range(3):
        I, V = np.flatnonzero(f_of != i), np.flatnonzero(f_of == i)
        Kc, KVc = centred(I, V)
        e, U = np.linalg.eigh(Kc)
        e = np.maximum(e, 0)
        y = Ys[I]
        yb = y.mean(0)
        C = U.T @ (y - yb)
        Bm = KVc @ U
        for a in range(len(ALPHAS)):
            pred = Bm @ (C / (e + lam[a])[:, None]) + yb
            score[a] += np.nan_to_num(_auroc_cols(pred, Ytr[V]), nan=0.5)
    return (score.max(0) / 3.0).astype(np.float32)


def _prepare_train(F, tr):
    Ftr = np.asarray(F[tr], np.float32).astype(np.float64)
    lo, hi = np.percentile(Ftr, [0.1, 99.9], axis=0)
    Z = np.clip(Ftr, lo, hi)
    mu = Z.mean(0)
    sd = np.sqrt(np.maximum((Z * Z).mean(0) - mu * mu, 0))
    sd = np.where(sd < 1e-9, 1.0, sd)
    return ((Z - mu) / sd).astype(np.float32)


def _prepare_train_w(F, tr):
    Ftr = np.asarray(F[tr], np.float32)
    n = len(Ftr)
    S = np.sort(Ftr.astype(np.float64), 0)
    lo, hi = pct_cols(S, n, [0.1, 99.9])
    del S
    s1, s2 = np.zeros(F.shape[1]), np.zeros(F.shape[1])
    for a in range(0, n, 2048):
        z = np.clip(Ftr[a:a + 2048].astype(np.float64), lo, hi)
        s1 += z.sum(0)
        s2 += (z * z).sum(0)
    mu = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - mu * mu, 0))
    sd = np.where(sd < 1e-9, 1.0, sd)
    out = np.empty((n, F.shape[1]), np.float32)
    for a in range(0, n, 2048):
        z = Ftr[a:a + 2048].astype(np.float64)
        out[a:a + len(z)] = ((np.clip(z, lo, hi) - mu) / sd).astype(np.float32)
    return out


def _projected_train_kernel(F, tr, chunk=4096):
    ntr = len(tr)
    D = F.shape[1]
    acc = np.zeros((ntr, DSTAR))
    for a in range(0, D, chunk):
        b = min(D, a + chunk)
        X = np.nan_to_num(np.asarray(F[tr, a:b], np.float32), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
        S = np.sort(X, 0)
        lo, hi = pct_cols(S, ntr, [0.1, 99.9])
        Xc = np.clip(X, lo, hi)
        mu = Xc.sum(0) / ntr
        sd = np.sqrt(np.maximum((Xc * Xc).sum(0) / ntr - mu * mu, 0))
        sd = np.where(sd < 1e-9, 1.0, sd)
        acc += ((Xc - mu) / sd) @ proj_rows(a, b).astype(np.float64)
    return acc @ acc.T


def validate_seed(ds, F, seed, max_train=8000) -> dict:
    """Leakage-free inner-CV AUROC of one head seed across all outer folds (reads training rows only, never test rows)."""
    D = F.shape[1]
    C = len(ds.channels)
    Y = np.concatenate([ds.labels("point"), ds.labels("window")], 1).astype(bool)
    block = ds.block
    wmap = D > W14 * C and W14 * C < DSTAR
    proj = not wmap and D > DSTAR
    if not proj:
        F = np.asarray(F, np.float32)
        if not np.isfinite(F).all():
            F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
    Pw = proj_w(D, W14 * C) if wmap else None
    folds, rows = [], []
    for k in range(int(ds.folds.max()) + 1):
        if not np.any(ds.folds == k):
            continue
        tr = ds.train_rows(k, seed, max_train)
        if len(tr) < 50:
            continue
        if wmap:
            Ztr = _prepare_train_w(F, tr)
            Z = _matmul64(Ztr, Pw)
            d_out, ntr = W14 * C, len(tr)
            iv = _primal_ridge_inner_cv(Z, Y[tr], block[tr]) if d_out <= ntr else \
                _dual_ridge_inner_cv(Z, Y[tr], block[tr], d_out)
        elif proj:
            Ktt = _projected_train_kernel(F, tr)
            iv = _dual_ridge_inner_cv(None, Y[tr], block[tr], DSTAR, Ktt=Ktt)
            del Ktt
        elif D <= CLIP_MAX:
            iv = _ridge_inner_cv(F[tr], Y[tr], block[tr])
        elif D > PRIMAL_MAX:
            Ztr = _prepare_train(F, tr)
            iv = _dual_ridge_inner_cv(Ztr, Y[tr], block[tr], D)
        else:
            Ztr = _prepare_train(F, tr)
            iv = _ridge_inner_cv(Ztr, Y[tr], block[tr], clip=False)
        folds.append(int(k))
        rows.append(iv)
    if not rows:
        return dict(seed=int(seed), folds=[], inner=np.empty((0, Y.shape[1]), np.float32), val=None, val_kept_point=None)
    arr = np.stack(rows, 0)
    with np.errstate(invalid="ignore"):
        val_all = float(np.nanmean(arr))
        val_kept = float(np.nanmean(arr[:, ds.kept])) if len(ds.kept) else None
    return dict(seed=int(seed), folds=folds, inner=arr, val=val_all, val_kept_point=val_kept)
