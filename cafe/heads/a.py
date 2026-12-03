"""Task A: label-free kNN anomaly scores on 256-sample windows, VUS-PR after the normal prefix, chance normalisation.

Windows (window i covers X[ends[i] - w + 1 .. ends[i]]): the prefix holds min(100, tr - w + 1) windows with ends spread
evenly over [w - 1, tr - 1]; the scored part has ends tr - 1 + j s with s = ceil((T - tr) / (500 - prefix windows)).
Head: the shared map (common.DStarMap) fitted on the prefix windows (or the stored map above 8,192 columns); Mahalanobis
distance with Sigma = 0.9 S + 0.1 I, S the covariance of the prefix windows; window score = mean of the 5 smallest
distances to the prefix windows. Each time step takes the score of the window whose centre is nearest (ties to the
earlier window); VUS-PR on the steps after the prefix, n = 0.5 + 0.5 (v - c) / (1 - c) with c the chance VUS-PR.
Dataset value: mean over its Eval series; draws resample series (near-duplicate clusters as one block), stream
default_rng([7, crc32(seed key)]).

vus_fast is an exact re-implementation of TSB-AD's VUS-PR (RangeAUC_volume_opt, version "opt", thre 250;
github.com/TheDatumOrg/TSB-AD, Apache-2.0) restricted to the buffered anomaly regions."""
from __future__ import annotations

import zlib

import numpy as np

from .common import DStarMap

W = 256
K = 5
MAX_WINDOWS = 500
N_PREFIX = 100
SHRINK = 0.1
SEED, B = 7, 10000


# ------------------------------------------------------------------------------------------------ windows
def windows(T: int, w: int, tr: int):
    """-> (starts, ends), window i = X[starts[i]:ends[i] + 1]."""
    m_tr = int(min(N_PREFIX, tr - w + 1))
    e_tr = np.unique(np.round(np.linspace(w - 1, tr - 1, m_tr)).astype(np.int64)) if m_tr > 1 else np.array([tr - 1], np.int64)
    s = int(max(1, -(-(T - tr) // (MAX_WINDOWS - m_tr))))
    ends = np.concatenate([e_tr, np.arange(tr - 1 + s, T, s, dtype=np.int64)])
    return ends - (w - 1), ends


def extract(X, starts, ends) -> np.ndarray:
    """(n, w, channels) copies of the windows."""
    from numpy.lib.stride_tricks import sliding_window_view
    w = int(ends[0] - starts[0] + 1)
    V = sliding_window_view(np.asarray(X), w, axis=0)
    return np.ascontiguousarray(V[starts].transpose(0, 2, 1))


def train_mask(ends, tr):
    return np.asarray(ends) <= tr - 1


# ------------------------------------------------------------------------------------------------ head
def _sqdist(Y, X):
    d2 = (Y * Y).sum(1)[:, None] + (X * X).sum(1)[None, :] - 2.0 * Y @ X.T
    return np.maximum(d2, 0.0)


class MahaPrefix:
    """Sigma = (1 - a) S + a I on the reference rows R (m, D), S = np.cov(R, rowvar=False); exact through the m x m Gram
    of the centred rows."""

    def __init__(self, R, shrink=SHRINK):
        R = np.asarray(R, np.float64)
        self.R, self.a = R, float(shrink)
        m = len(R)
        self.mu = R.mean(0)
        Xc = R - self.mu
        Kg = Xc @ Xc.T
        Kg = 0.5 * (Kg + Kg.T)
        w, U = np.linalg.eigh(Kg)
        o = np.argsort(w)[::-1]
        w, U = w[o], U[:, o]
        keep = w > max(w.max(), 0.0) * 1e-12 if m > 1 else np.zeros(len(w), bool)
        w, U = w[keep], U[:, keep]
        self.Xc, self.U, self.sv = Xc, U, np.sqrt(w)
        lam = w / max(m - 1, 1)
        e = (1.0 - self.a) * lam + self.a
        self.coef = 1.0 / self.a - 1.0 / e
        self.PR = self.proj(R)

    def proj(self, Y):
        return (np.asarray(Y, np.float64) @ self.Xc.T) @ self.U / self.sv

    def dist(self, Y, chunk=2048):
        Y = np.asarray(Y, np.float64)
        out = np.empty((len(Y), len(self.R)))
        for i in range(0, len(Y), chunk):
            Yi = Y[i:i + chunk]
            P = self.proj(Yi) * np.sqrt(self.coef)
            Q = self.PR * np.sqrt(self.coef)
            d2 = _sqdist(Yi, self.R) / self.a - _sqdist(P, Q)
            out[i:i + chunk] = np.sqrt(np.maximum(d2, 0.0))
        return out


def knn_mean(Dm, k=K):
    m = Dm.shape[1]
    kk = max(1, min(int(k), m))
    if kk >= m:
        S = np.sort(Dm, axis=1)
    else:
        S = np.sort(np.partition(Dm, kk - 1, axis=1)[:, :kk], axis=1)
    return S[:, :kk].mean(1)


def window_scores(F, mapped, ends, tr):
    """Scores of the windows after the prefix, and their ends."""
    ends = np.asarray(ends)
    idx = np.flatnonzero(train_mask(ends, tr))
    Z = np.asarray(F, np.float64) if mapped else DStarMap().fit(np.asarray(F)[idx]).transform(F)
    sc = ~train_mask(ends, tr)
    return knn_mean(MahaPrefix(Z[idx]).dist(Z[sc])), ends[sc]


def centre(ws, ends, w, T):
    """Each step takes the score of the window with the nearest centre ends - (w - 1) / 2 (ties to the earlier)."""
    ws = np.asarray(ws, np.float64).ravel()
    ends = np.asarray(ends, np.int64).ravel()
    c = ends - (int(w) - 1) / 2.0
    t = np.arange(T, dtype=np.float64)
    j = np.searchsorted(c, t, side="left")
    lo = np.clip(j - 1, 0, len(c) - 1)
    hi = np.clip(j, 0, len(c) - 1)
    d_lo = np.where(j - 1 >= 0, t - c[lo], np.inf)
    d_hi = np.where(j < len(c), c[hi] - t, np.inf)
    return np.where(d_lo <= d_hi, ws[lo], ws[hi])


# ------------------------------------------------------------------------------------------------ metric
def zscore(s):
    s = np.asarray(s, np.float64).ravel()
    sd = s.std()
    return np.zeros_like(s) if sd == 0 or not np.isfinite(sd) else (s - s.mean()) / sd


def _segments(label):
    st = np.where(np.diff(label) == 1)[0] + 1
    en, = np.where(np.diff(label) == -1)
    if len(en) and (not len(st) or en[0] < st[0]):
        st = np.concatenate([[0], st])
    if len(st) and (not len(en) or en[-1] < st[-1]):
        en = np.concatenate([en, [len(label) - 1]])
    return list(zip(st.tolist(), en.tolist()))


def _new_sequence(T, seq, window):
    h = window // 2
    a = max(seq[0][0] - h, 0)
    out = []
    for i in range(len(seq) - 1):
        if seq[i][1] + h < seq[i + 1][0] - h:
            out.append((a, seq[i][1] + h))
            a = seq[i + 1][0] - h
    out.append((a, min(seq[-1][1] + h, T - 1)))
    return out


def vus_pr(labels, score, windowSize: int, thre: int = 250) -> float:
    labels = np.asarray(labels).astype(int).ravel()
    score = np.asarray(score, dtype=np.float64).ravel()
    T = len(labels)
    P = float(labels.sum())
    seq = _segments(labels)
    l_max = _new_sequence(T, seq, windowSize)
    U = np.concatenate([np.arange(a, b + 1) for a, b in l_max])
    sU = score[U]
    cU = labels[U].astype(float)
    order = np.argsort(-sU, kind="stable")
    s_desc = sU[order]
    thr = (-np.sort(-score))[np.linspace(0, T - 1, thre).astype(int)]
    N_pred = (T - np.searchsorted(np.sort(score), thr, side="left")).astype(float)
    kU = np.searchsorted(-s_desc, -thr, side="right")
    TPc = np.concatenate([[0.0], np.cumsum(cU[order])])[kU]
    sa, so, off = [], [], 0
    for a, b in l_max:
        sa.append(a)
        so.append(off)
        off += b - a + 1
    sa, so = np.array(sa), np.array(so)

    def to_u(p):
        i = np.searchsorted(sa, p, side="right") - 1
        return so[i] + (p - sa[i])

    ap_3d = np.zeros(windowSize + 1)
    for window in range(windowSize + 1):
        h = window // 2
        lab = labels.astype(float)
        bufU = np.zeros(len(U))
        if h > 0:
            touched = []
            for (s0, e0) in seq:
                x1 = np.arange(e0 + 1, min(e0 + h + 1, T))
                lab[x1] += np.sqrt(1 - (x1 - e0) / window)
                x2 = np.arange(max(s0 - h, 0), s0)
                lab[x2] += np.sqrt(1 - (s0 - x2) / window)
                touched.append(x1)
                touched.append(x2)
            tch = np.unique(np.concatenate(touched)) if touched else np.zeros(0, int)
            v = np.minimum(1.0, lab[tch])
            v[labels[tch] == 1] = 0.0
            bufU[to_u(tch)] = v
        L = _new_sequence(T, seq, window)
        segmax = np.sort(np.array([score[a:b + 1].max() for a, b in L]))
        existence = len(L) - np.searchsorted(segmax, thr, side="left")
        Bf = np.concatenate([[0.0], np.cumsum(bufU[order])])[kU]
        TP = TPc + Bf
        P_new = (P + (P + Bf)) / 2
        recall = np.minimum(TP / P_new, 1)
        TPR = recall * (existence / len(L))
        Prec = TP / N_pred
        TF0 = np.concatenate([[0.0], TPR, [1.0]])
        PL = np.concatenate([[1.0], Prec])
        ap_3d[window] = np.dot(TF0[1:-1] - TF0[:-2], PL[1:])
    return float(sum(ap_3d) / (windowSize + 1))


def norm(v, c):
    return 0.5 + 0.5 * (v - c) / (1 - c)


def series_value(F, mapped, ends, y, tr, chance, sliding_window, w=W):
    """Normalised VUS-PR of one series from its stored window features."""
    ws, sc_ends = window_scores(F, mapped, ends, tr)
    s = centre(ws, sc_ends, w, len(y))[int(tr):]
    return norm(vus_pr(np.asarray(y)[int(tr):], zscore(s), int(sliding_window)), chance)


def cell(seed_key, values: dict, clusters=None):
    """values {series: n} in Eval order -> (1 + B,) float64."""
    names = list(values)
    v = np.array([values[x] for x in names])
    rng = np.random.default_rng([SEED, zlib.crc32(seed_key.encode())])
    if not clusters:
        idx = rng.integers(0, len(names), size=(B, len(names)))
        return np.concatenate([[v.mean()], v[idx].mean(1)])
    groups, seen = [], set()
    for c in clusters:
        m = [names.index(x) for x in c if x in names]
        if m:
            groups.append(m)
            seen.update(m)
    groups += [[i] for i in range(len(names)) if i not in seen]
    idx = rng.integers(0, len(groups), size=(B, len(groups)))
    sums = np.array([v[g].sum() for g in groups])
    sizes = np.array([len(g) for g in groups], float)
    return np.concatenate([[v.mean()], sums[idx].sum(1) / sizes[idx].sum(1)])
