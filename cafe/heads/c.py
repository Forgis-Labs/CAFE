"""Task C: logistic regression on the frozen features, balanced accuracy, chance normalisation, bootstrap.

Head input per split: the shared map (common.DStarMap) fitted on the training rows; features wider than 256 per channel
(and narrower than 8,192 after that cap) are first mapped to 256 C columns with P[:D, :256 C] * sqrt(8192 / D). Head:
StandardScaler + L2 logistic regression (lbfgs, max_iter 2,000), C among 10^-3, 10^-2.5, ..., 10^2 by stratified CV on
the training rows (5 folds; 3 when a class has fewer than 5 rows; C = 1 without CV when a class has fewer than 3), chosen
by mean CV accuracy, ties to the smaller C. Score: balanced accuracy b, normalised to 0.5 + 0.5 (b - 1/K) / (1 - 1/K).
Draws: one split resamples the test rows, several splits resample the splits; stream default_rng([7, dataset seed])."""
from __future__ import annotations

import warnings

import numpy as np

from .common import CHUNK, DSTAR, DStarMap, proj_rows

W = 256
GRID = tuple(float(10.0 ** (k / 2)) for k in range(-6, 5))
MAX_ITER = 2000
SEED, B = 7, 10000


def _cv_plan(y):
    _, cnt = np.unique(y, return_counts=True)
    if cnt.min() < 3:
        return None
    return 3 if cnt.min() < 5 else 5


def _lr(C):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=MAX_ITER)


def _scaler(X):
    from sklearn.preprocessing import StandardScaler
    return StandardScaler().fit(X).transform


def cv_scores(Xtr, ytr):
    """Mean CV accuracy per C on the training rows."""
    from sklearn.model_selection import StratifiedKFold
    nf = _cv_plan(ytr)
    if nf is None or len(np.unique(ytr)) < 2:
        return {}
    acc = {c: [] for c in GRID}
    for a, b in StratifiedKFold(nf, shuffle=True, random_state=0).split(Xtr, ytr):
        tf = _scaler(Xtr[a])
        Za, Zb = tf(Xtr[a]), tf(Xtr[b])
        for c in GRID:
            m = _lr(c).fit(Za, ytr[a])
            acc[c].append(float(np.mean(m.predict(Zb) == ytr[b])))
    return {c: float(np.mean(v)) for c, v in acc.items()}


def fit_predict(Ftr, ytr, Fte, mapped=False):
    from sklearn.exceptions import ConvergenceWarning
    ytr = np.asarray(ytr)
    if mapped:
        Xtr, Xte = np.asarray(Ftr, np.float64), np.asarray(Fte, np.float64)
    else:
        m = DStarMap().fit(Ftr)
        Xtr, Xte = m.transform(Ftr), m.transform(Fte)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        cv = cv_scores(Xtr, ytr)
        if cv:
            best = max(cv.values())
            C = min(c for c in GRID if cv[c] >= best - 1e-12)
        else:
            C = 1.0
        if len(np.unique(ytr)) < 2:
            return np.repeat(ytr[0], len(Xte))
        tf = _scaler(Xtr)
        return _lr(C).fit(tf(Xtr), ytr).predict(tf(Xte))


def w_map(Ftr, Fte, d_out):
    """Winsorise and standardise on the training rows, then Z @ P[:D, :d_out] * sqrt(8192 / D)."""
    m = DStarMap().fit(Ftr)
    scale = np.sqrt(DSTAR / m.D)

    def tf(X):
        Z = m.standardise(X)
        out = np.zeros((len(Z), d_out))
        for a in range(0, m.D, CHUNK):
            b = min(m.D, a + CHUNK)
            out += Z[:, a:b] @ (proj_rows(a, b)[:, :d_out].astype(np.float64) * scale)
        return out
    return tf(Ftr), tf(Fte)


def w_map_train(Ftr, d_out):
    """Training-only width map (never reads test rows)."""
    m = DStarMap().fit(Ftr)
    scale = np.sqrt(DSTAR / m.D)
    Z = m.standardise(Ftr)
    out = np.zeros((len(Z), d_out))
    for a in range(0, m.D, CHUNK):
        b = min(m.D, a + CHUNK)
        out += Z[:, a:b] @ (proj_rows(a, b)[:, :d_out].astype(np.float64) * scale)
    return out


def validate_split(F, ytr, tr, C, K, mapped):
    """Leakage-free training-split CV validation of one split (reads training rows only, never test rows).
    Returns dict(val_cafe, cv_acc, best_C) with val_cafe = norm_k(max_C cv_accuracy, K), or None values if CV cannot run."""
    from sklearn.exceptions import ConvergenceWarning
    D = int(F.shape[1])
    Ftr = np.asarray(F[tr], np.float64)
    ytr = np.asarray(ytr)
    if mapped:
        Xtr = Ftr
    elif D <= W * C or min(W * C, DSTAR) == DSTAR:
        Xtr = DStarMap().fit(Ftr).transform(Ftr)
    else:
        Xtr = w_map_train(Ftr, W * C)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        cv = cv_scores(Xtr, ytr)
    if not cv:
        return dict(val_cafe=None, cv_acc=None, best_C=1.0)
    best = max(cv.values())
    best_C = min(c for c in GRID if cv[c] >= best - 1e-12)
    return dict(val_cafe=float(norm_k(best, K)), cv_acc=float(best), best_C=float(best_C))


def predict_split(F, ytr, tr, te, C, mapped):
    """Test predictions of one split. F (n, D) stored features; mapped: stored already mapped to 8,192 columns."""
    D = int(F.shape[1])
    Ftr, Fte = np.asarray(F[tr], np.float64), np.asarray(F[te], np.float64)
    if mapped or D <= W * C or min(W * C, DSTAR) == DSTAR:
        return fit_predict(Ftr, ytr, Fte, mapped=mapped)
    Ztr, Zte = w_map(Ftr, Fte, W * C)
    return fit_predict(Ztr, ytr, Zte, mapped=True)


def norm_k(b, K):
    return 0.5 + 0.5 * (b - 1.0 / K) / (1 - 1.0 / K)


def bacc_counts(y, p, Mt=None):
    """Balanced accuracy over the classes present; with Mt (n, B) multiplicities one value per draw."""
    y, p = np.asarray(y), np.asarray(p)
    if Mt is None:
        return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))
    hit = p == y
    cl = np.unique(y)
    num = np.zeros((len(cl), Mt.shape[1]))
    den = np.zeros_like(num)
    for i, c in enumerate(cl):
        m = y == c
        den[i] = Mt[m].sum(0)
        num[i] = (Mt[m] * hit[m, None]).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(np.where(den > 0, num / den, np.nan), 0)


def cell(key, preds, tests, K):
    """preds / tests: per split the test predictions and labels -> (1 + B,) float64."""
    rng = np.random.default_rng([SEED, key])
    if len(tests) > 1:
        idx = rng.integers(0, len(tests), size=(B, len(tests)))
        nb = np.array([norm_k(bacc_counts(y, p), K) for y, p in zip(tests, preds)])
        return np.concatenate([[nb.mean()], nb[idx].mean(1)])
    y, p = tests[0], np.asarray(preds[0])
    ix = rng.integers(0, len(y), size=(B, len(y)))
    Mt = np.zeros((len(y), B), np.float32)
    for b in range(B):
        Mt[:, b] = np.bincount(ix[b], minlength=len(y))
    return np.concatenate([[norm_k(bacc_counts(y, p), K)], norm_k(bacc_counts(y, p, Mt), K)])
