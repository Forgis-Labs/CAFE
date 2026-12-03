"""The board arithmetic: task and CAFE scores, 95% intervals, paired tests with Holm correction, tiers, the
datasets-resampled check and Elo.

Input is a set of cells: for each (task, model, dataset) an array of length B + 1 whose index 0 is the dataset score
and whose indices 1..B are paired bootstrap draws over the test material (the same resampling for every model on a
dataset, so differences between models are paired).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.optimize import minimize

TASKS = ("C", "A", "FE")
ALPHA = 0.05        # family-wise error rate of the Holm-corrected pair tests
DELTA = 0.01        # "practically equal": the 95% interval of the difference lies inside +-DELTA
SEED_GAP = 0.01     # two models closer than this are within pretraining-seed noise (one training seed per model)


def ci(x):
    """95% percentile interval over the draws (index 0 is the point and is left out)."""
    return float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))


def p_two_sided(d):
    """Bootstrap p of a paired difference: twice the share of draws on the far side of zero, with the +1 rule."""
    b = d[1:]
    lo = (1 + np.sum(b <= 0)) / (len(b) + 1)
    hi = (1 + np.sum(b >= 0)) / (len(b) + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def holm(ps):
    """Holm step-down adjusted p values for {key: p}."""
    ks = sorted(ps, key=ps.get)
    run, adj = 0.0, {}
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (len(ks) - i) * ps[k]))
        adj[k] = run
    return adj


def compare(draws, names):
    """All pairs among names ({name: draws}): difference, interval, Holm p, verdict; tiers in score order.

    A new tier starts at the first model that the top model of the current tier beats."""
    order = sorted(names, key=lambda r: -draws[r][0])
    pairs = {}
    for a, b in combinations(order, 2):
        d = draws[a] - draws[b]
        lo, hi = ci(d)
        pairs[f"{a}|{b}"] = dict(a=a, b=b, diff=float(d[0]), lo=lo, hi=hi, p=p_two_sided(d))
    adj = holm({k: x["p"] for k, x in pairs.items()})
    for k, x in pairs.items():
        x["p_holm"] = adj[k]
        if x["p_holm"] < ALPHA:
            x["verdict"] = "better" if x["diff"] > 0 else "worse"
        elif -DELTA <= x["lo"] and x["hi"] <= DELTA:
            x["verdict"] = "practically equal"
        else:
            x["verdict"] = "unresolved"
        x["within_seed_noise"] = abs(x["diff"]) < SEED_GAP
    tiers, tier, i = {}, 1, 0
    while i < len(order):
        j = i + 1
        while j < len(order) and pairs[f"{order[i]}|{order[j]}"]["verdict"] != "better":
            j += 1
        for r in order[i:j]:
            tiers[r] = tier
        tier, i = tier + 1, j
    return order, pairs, tiers


def verdict_counts(pairs):
    v = [x["verdict"] for x in pairs.values()]
    return {"better": sum(x in ("better", "worse") for x in v),
            "within seed noise": sum(x["verdict"] in ("better", "worse") and x["within_seed_noise"] for x in pairs.values()),
            "practically equal": v.count("practically equal"), "unresolved": v.count("unresolved")}


def task_score(cells, task, model, datasets):
    """Mean over the task's datasets, draw by draw; None unless the model has a cell on every dataset."""
    xs = [cells.get((task, model, d)) for d in datasets]
    return None if any(x is None for x in xs) else np.mean(xs, 0)


def resampled(cells, datasets, models, K=10000, seed=0):
    """CAFE draws with the datasets inside each task resampled too: K draws, each picks datasets with replacement
    and one test-material draw per picked dataset. Returns draws per model, tiers and the chance of being first."""
    B = len(next(iter(cells.values()))) - 1
    rng = np.random.default_rng(seed)
    pick = {t: rng.integers(0, len(datasets[t]), size=(K, len(datasets[t]))) for t in TASKS}
    draw = {t: rng.integers(1, B + 1, size=(K, len(datasets[t]))) for t in TASKS}
    X = {}
    for m in models:
        x = np.zeros(K + 1)
        for t in TASKS:
            S = np.stack([cells[(t, m, d)] for d in datasets[t]])
            x[0] += S[:, 0].mean() / len(TASKS)
            x[1:] += S[pick[t], draw[t]].mean(1) / len(TASKS)
        X[m] = x
    _, pairs, tiers = compare(X, models)
    first = np.bincount(np.stack([X[m][1:] for m in models]).argmax(0), minlength=len(models)) / K
    return X, pairs, tiers, {m: float(first[i]) for i, m in enumerate(models)}


# ---------------------------------------------------------------------------------------------------------- Elo
# Bradley-Terry fit on per-dataset matches: a gap under 0.01 is a draw, one virtual draw per pair, each task carries a
# third of the weight, the anchor row fixed at 1000. Reference rows are placed against the frozen ratings of the ranked models.
ANCHOR = "anchor"      # cells that fix the Elo scale; never shown
SCALE, TIE, PSEUDO = 400.0, 0.01, 1.0


def _weights(tasks):
    tasks = np.asarray(tasks)
    return np.array([len(tasks) / (3.0 * (tasks == t).sum()) for t in tasks])


def _outcome(gap):
    return np.where(np.abs(gap) < TIE, 0.5, (gap > 0).astype(float))


def _wins(S, w):
    W = (_outcome(S[:, None, :] - S[None, :, :]) * w[None, None, :]).sum(2) + PSEUDO / 2
    np.fill_diagonal(W, 0.0)
    return W


def _fit(W, r0=None):
    N = W + W.T

    def nll(t):
        d = t[:, None] - t[None, :]
        return -(W * -np.logaddexp(0.0, -d)).sum(), -(W - N / (1 + np.exp(-d))).sum(1)
    x0 = np.zeros(len(W)) if r0 is None else r0 * np.log(10) / SCALE
    t = minimize(nll, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-13, "gtol": 1e-7}).x
    return SCALE * (t - t.mean()) / np.log(10)


def _guest(s, S_pool, r_pool, w):
    wins = (_outcome(s[None, :] - S_pool) * w[None, :]).sum(1) + PSEUDO / 2
    tot = w.sum() + PSEUDO
    lo, hi = r_pool.min() - 3000.0, r_pool.max() + 3000.0
    for _ in range(60):
        m = (lo + hi) / 2
        if (tot / (1 + 10 ** ((r_pool - m) / SCALE))).sum() < wins.sum():
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


def elo(P, G, tasks, B=2000, seed=0, anchor=ANCHOR):
    """P: [models, datasets, B+1] draws of the pool; G: {name: [datasets, B+1]} guests.
    Returns (pool, guests): each {"elo", "thick" (test material), "thin" (datasets resampled too)}."""
    w = _weights(tasks)
    tasks = np.asarray(tasks)
    r = _fit(_wins(P[..., 0], w))
    g0 = {k: _guest(v[:, 0], P[..., 0], r, w) for k, v in G.items()}
    c = 1000.0 - g0[anchor]
    rng = np.random.default_rng(seed)
    names = list(G)
    TK, TN = np.zeros((B, len(P))), np.zeros((B, len(P)))
    TKg, TNg = np.zeros((B, len(names))), np.zeros((B, len(names)))
    for i, b in enumerate(range(1, B + 1)):
        S = P[..., b]
        TK[i] = rb = _fit(_wins(S, w), r)
        for j, k in enumerate(names):
            TKg[i, j] = _guest(G[k][:, b], S, rb, w)
        idx = np.concatenate([rng.choice(np.where(tasks == t)[0], (tasks == t).sum()) for t in np.unique(tasks)])
        w2, S2 = _weights(tasks[idx]), S[:, idx]
        TN[i] = rb2 = _fit(_wins(S2, w2), r)
        for j, k in enumerate(names):
            TNg[i, j] = _guest(G[k][idx, b], S2, rb2, w2)

    def band(pt, X, j):     # the 95% band of the draws, re-centred on the point through the draws' median
        lo, hi, med = np.percentile(X[:, j], 2.5), np.percentile(X[:, j], 97.5), np.median(X[:, j])
        return float(pt - max(med - lo, 0)), float(pt + max(hi - med, 0))
    pool = [dict(elo=float(r[i] + c), thick=band(r[i] + c, TK, i), thin=band(r[i] + c, TN, i)) for i in range(len(P))]
    guests = {k: dict(elo=float(g0[k] + c), thick=band(g0[k] + c, TKg, j), thin=band(g0[k] + c, TNg, j))
              for j, k in enumerate(names)}
    return pool, guests


def elo_per_task(P, Z, tasks):
    """Elo fitted on one task's datasets alone (points only), anchor = 1000: {task: array over the pool}."""
    out = {}
    for t in TASKS:
        ix = [i for i, x in enumerate(tasks) if x == t]
        w = np.ones(len(ix))
        e = _fit(_wins(P[:, ix, 0], w))
        out[t] = e + 1000 - _guest(Z[ix, 0], P[:, ix, 0], e, w)
    return out


# -------------------------------------------------------------------------------------------------------- board
def board(cells, datasets, ranked, references, elo_guests, B_elo=2000):
    """The full board from cells {(task, model, dataset): draws}.

    ranked       the models on the board (every one has a cell on every dataset)
    references   reference rows: scored wherever they have cells, never ranked
    elo_guests   {name: {task: row}} rows placed on the Elo scale; a missing cell takes the anchor's value there"""
    T = {t: {m: x for m in ranked + references if (x := task_score(cells, t, m, datasets[t])) is not None}
         for t in TASKS}
    cafe = {m: np.mean([T[t][m] for t in TASKS], 0) for m in ranked + references if all(m in T[t] for t in TASKS)}
    order, pairs, tiers = compare(cafe, ranked)
    task_order = {t: compare(T[t], ranked) for t in TASKS}
    X, rs_pairs, rs_tiers, first = resampled(cells, datasets, order)

    units = [(t, d) for t in TASKS for d in datasets[t]]
    tasks = [t for t, _ in units]
    P = np.stack([np.stack([cells[(t, m, d)][:B_elo + 1] for t, d in units]) for m in order])
    Z = np.stack([cells[(t, ANCHOR, d)][:B_elo + 1] for t, d in units])
    G, imputed = {}, {}
    for name, rows in elo_guests.items():
        xs = [cells.get((t, rows[t], d)) for t, d in units]
        G[name] = np.stack([z if x is None else x[:B_elo + 1] for x, z in zip(xs, Z)])
        imputed[name] = sum(x is None for x in xs) / len(units)
    pool, guests = elo(P, G, tasks, B_elo)
    per_task = elo_per_task(P, Z, tasks)

    rows = []
    for i, m in enumerate(order):
        x = dict(model=m, rank=i + 1, tier=tiers[m], CAFE=float(cafe[m][0]), CAFE_ci=ci(cafe[m]))
        for t in TASKS:
            x[t], x[f"{t}_ci"], x[f"{t}_tier"] = float(T[t][m][0]), ci(T[t][m]), task_order[t][2][m]
        x.update(resampled_tier=rs_tiers[m], resampled_ci=ci(X[m]), chance_first=first[m], Elo=pool[i]["elo"],
                 Elo_ci=pool[i]["thick"], Elo_resampled_ci=pool[i]["thin"], **{f"Elo_{t}": float(per_task[t][i]) for t in TASKS})
        rows.append(x)
    refs = []
    for m in references:
        x = dict(model=m, CAFE=float(cafe[m][0]) if m in cafe else None, CAFE_ci=ci(cafe[m]) if m in cafe else None,
                 **{t: float(T[t][m][0]) if m in T[t] else None for t in TASKS})
        refs.append(x)
    elo_refs = [dict(model=k, Elo=v["elo"], Elo_ci=v["thick"], imputed=imputed[k]) for k, v in guests.items() if k != ANCHOR]
    for k, x in pairs.items():
        x["resampled_verdict"] = rs_pairs[k]["verdict"]
    return dict(rows=rows, references=refs, elo_references=elo_refs, pairs=pairs,
                task_pairs={t: task_order[t][1] for t in TASKS}, datasets=datasets)
