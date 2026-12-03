"""The public leaderboard: the released board plus every submission in submissions/, as board.json and index.html.

    cafe check-submission submissions/<model>     check one submission folder (exit 1 on any problem)
    cafe leaderboard --out site/                  build site/board.json and site/index.html

A submission folder holds model.json (fields in REQUIRED and OPTIONAL), cells.npz (from cafe score) and encoder.py.
Released models and submissions are ranked together. Scores and intervals of the released models stay as published;
tiers and Elo are recomputed over the whole pool."""
from __future__ import annotations

import csv
import html
import json
import re
from pathlib import Path

import numpy as np

from . import reproduce, stats

ROOT = Path(__file__).resolve().parent.parent
SUBMISSIONS = ROOT / "submissions"
REQUIRED = {"name": "row name, equal to the folder name and to Encoder.name",
            "developer": "person, lab or company",
            "parameters": "e.g. 8.1M",
            "licence": "licence of the weights",
            "weights": "URL of the weights",
            "code": "URL of the model code, or encoder.py",
            "pretraining_data": "what the encoder was pretrained on (datasets, URLs)",
            "contact": "e-mail or GitHub handle"}
OPTIONAL = {"readout": "which output is the embedding", "paper": "URL", "verified": "set by the maintainers"}
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
N_DRAWS = 10001


def released_meta() -> dict:
    with open(ROOT / "results" / "models.csv", encoding="utf-8") as f:
        return {r["model"]: dict(r, status="CAFE 1.0") for r in csv.DictReader(f)}


def check(folder: Path) -> list[str]:
    """Problems with one submission folder; empty when it is valid."""
    folder, bad = Path(folder), []
    try:
        meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ["model.json is missing"]
    except json.JSONDecodeError as e:
        return [f"model.json is not valid JSON: {e}"]
    bad += [f"model.json: '{k}' is missing or empty ({v})" for k, v in REQUIRED.items() if not str(meta.get(k, "")).strip()]
    bad += [f"model.json: unknown field '{k}'" for k in meta if k not in REQUIRED and k not in OPTIONAL]
    name = meta.get("name", "")
    if name != folder.name:
        bad.append(f"name '{name}' differs from the folder name '{folder.name}'")
    if not NAME.match(folder.name):
        bad.append("the name may use letters, digits, '.', '_' and '-' (at most 64 characters)")
    if folder.name in released_meta() or folder.name in reproduce.REFERENCES:
        bad.append(f"'{folder.name}' is already a row of the released board")
    if not (folder / "encoder.py").exists():
        bad.append("encoder.py is missing (the encoder that produced the cells)")
    try:
        z = np.load(folder / "cells.npz")
    except FileNotFoundError:
        return bad + ["cells.npz is missing (cafe score writes it to runs/<name>/cells.npz)"]
    want = {f"{t}|{i}" for t, ids in reproduce.datasets().items() for i in ids}
    missing, extra = sorted(want - set(z.files)), sorted(set(z.files) - want)
    if missing:
        bad.append(f"cells.npz lacks {len(missing)} of 46 datasets, first: {missing[0]}")
    if extra:
        bad.append(f"cells.npz has unknown keys, first: {extra[0]}")
    for k in sorted(want & set(z.files)):
        x = z[k]
        if x.shape != (N_DRAWS,) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            bad.append(f"cells.npz[{k}] must be {N_DRAWS} finite values in [0, 1], got shape {x.shape}")
    return bad


def overlap(meta: dict) -> list[str]:
    """CAFE datasets whose source or name appears in the declared pretraining data (a flag for review, not a verdict)."""
    from . import data
    text, hits = str(meta.get("pretraining_data", "")).lower(), []
    for d in data.datasets():
        src = re.sub(r"^https?://(www\.)?", "", d["source"]).lower().rstrip("/")
        names = {d["id"].lower(), d["name"].lower()} - {"hot", "esa", "nasa", "hai"}     # too common as plain words
        if src in text or any(re.search(r"\b" + re.escape(n) + r"\b", text) for n in names if len(n) > 3):
            hits.append(f"{d['task']}/{d['id']}")
    return hits


def verify(folder: Path, ids=None, per_task=2, root=None, procs=8, tol=0.002, seed=None) -> list[dict]:
    """Rerun the submitted encoder.py on some datasets (per_task drawn at random per task, or ids) and compare each
    dataset score with the submitted cell. Pass: |difference| <= tol (0.002 = 0.2 points)."""
    import tempfile
    from . import data, load_encoder, score
    folder = Path(folder)
    enc = load_encoder(str(folder / "encoder.py"))
    if enc.name != folder.name:
        raise SystemExit(f"encoder.py names its model '{enc.name}', the folder is '{folder.name}'")
    if ids is None:
        rng = np.random.default_rng(seed)
        ids = {i for t in data.TASKS for i in rng.choice([d["id"] for d in data.datasets(t)], per_task, replace=False)}
    with np.load(folder / "cells.npz") as z:
        sub = {k: z[k] for k in z.files}
    with tempfile.TemporaryDirectory() as tmp:
        score.run(enc, Path(tmp), ids=set(ids), procs=procs, root=root, keep_features=False)
        with np.load(Path(tmp) / enc.name / "cells.npz") as z:
            new = {k: z[k] for k in z.files}
        out = []
        for k in new:
            d = float(new[k][0] - sub[k][0])
            out.append(dict(dataset=k, submitted=float(sub[k][0]), rerun=float(new[k][0]), diff=d,
                            max_draw_diff=float(np.abs(new[k] - sub[k]).max()), ok=abs(d) <= tol))
    return out


def submissions(folder: Path = SUBMISSIONS) -> dict:
    """{name: (meta, cells)} for every valid submission; invalid folders raise."""
    out = {}
    for d in sorted(p for p in Path(folder).iterdir() if p.is_dir()) if Path(folder).exists() else []:
        bad = check(d)
        if bad:
            raise SystemExit(f"{d}: " + "; ".join(bad))
        meta = json.loads((d / "model.json").read_text(encoding="utf-8"))
        meta["status"] = "verified" if meta.get("verified") else "self-reported"
        out[d.name] = (meta, np.load(d / "cells.npz"))
    return out


def build(folder: Path = SUBMISSIONS, extra: dict | None = None) -> dict:
    """The board over the released models, the submissions in folder and extra {name: (meta, cells)}."""
    cells, subs, meta = reproduce.load_cells(), submissions(folder) | (extra or {}), released_meta()
    for name, (m, z) in subs.items():
        meta[name] = m
        if len(z.files) != 46:
            raise SystemExit(f"{name}: cells on {len(z.files)} of 46 datasets; a model is ranked only with all 46")
        for k in z.files:
            t, i = k.split("|")
            cells[(t, name, i)] = z[k].astype(np.float64)
    b = reproduce._json(reproduce.build(cells, reproduce.RANKED + list(subs)))
    for r in b["rows"]:
        m = meta[r["model"]]
        r.update({k: m.get(k, "") for k in ("developer", "parameters", "licence", "weights", "status")})
    return b


# ------------------------------------------------------------------------------------------------ page
def _logo(variant):
    svg = (ROOT / "assets" / f"forgis-logo-{variant}.svg").read_text(encoding="utf-8")
    svg = re.sub(r'\s(width|height)="[^"]*"', "", svg.split(">", 1)[0], count=2) + ">" + svg.split(">", 1)[1]
    return svg.replace("<svg ", f'<svg class="logo {variant}" role="img" aria-label="Forgis" ', 1)


def _link(text, url):
    t = html.escape(str(text))
    return f'<a href="{html.escape(url)}">{t}</a>' if str(url).startswith("http") else t


def page(b: dict) -> str:
    e, f = html.escape, (lambda x: f"{100 * x:.2f}")
    rows = []
    for r in b["rows"]:
        w = r["weights"]
        w = w if w.startswith("http") else f"https://{w}" if w.startswith("github.com/") else (
            f"https://huggingface.co/{w}" if re.match(r"^[\w.-]+/[\w.-]+$", w) else "")
        rows.append(
            f'<tr class="{"sub" if r["status"] != "CAFE 1.0" else ""}"><td class="n">{r["rank"]}</td><td class="n">{r["tier"]}</td>'
            f'<td class="m">{_link(r["model"], w)}<span>{e(r["developer"])} · {e(r["parameters"])}</span></td>'
            f'<td class="n s">{f(r["CAFE"])}<span>{f(r["CAFE_ci"][0])}–{f(r["CAFE_ci"][1])}</span></td>'
            + "".join(f'<td class="n">{f(r[t])}</td>' for t in stats.TASKS)
            + f'<td class="n">{r["Elo"]:.0f}</td><td class="st">{e(r["status"])}</td></tr>')
    refs = "".join(
        f'<tr><td class="m">{e(x["model"])}</td><td class="n">{"" if x["CAFE"] is None else f(x["CAFE"])}</td>'
        + "".join(f'<td class="n">{"" if x[t] is None else f(x[t])}</td>' for t in stats.TASKS) + "</tr>"
        for x in b["references"])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CAFE leaderboard</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Space+Mono&display=swap" rel="stylesheet">
<style>
:root{{--bg:#F1F5F7;--card:#FFFFFF;--ink:#122128;--mute:#889093;--line:#DDDFE0;--fire:#FF5A00;--band:#FFF4EC}}
@media (prefers-color-scheme:dark){{:root{{--bg:#122128;--card:#202E35;--ink:#F1F5F7;--mute:#BDC3C7;--line:#2E3D44;--band:#2B2A26}}}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Space Grotesk",system-ui,sans-serif}}
main{{max-width:1080px;margin:0 auto;padding:32px 16px 48px}}
header{{display:flex;flex-wrap:wrap-reverse;justify-content:space-between;align-items:flex-end;gap:16px;border-bottom:3px solid var(--fire);padding-bottom:16px}}
h1{{margin:0;font-size:32px;font-weight:700;letter-spacing:-.01em}} h1 b{{color:var(--fire)}}
h2{{font-size:18px;margin:32px 0 8px}} p{{max-width:760px;margin:8px 0}} .lead{{color:var(--mute)}}
.logo{{height:28px;width:auto;flex:none}} header>div{{min-width:0}} .logo.light{{display:none}}
@media (prefers-color-scheme:dark){{.logo.dark{{display:none}}.logo.light{{display:block}}}}
.wrap{{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:6px;margin-top:16px}}
table{{border-collapse:collapse;width:100%;min-width:760px}}
th,td{{padding:8px 12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
th{{font:12px "Space Mono",monospace;text-transform:uppercase;letter-spacing:.04em;color:var(--mute);font-weight:400}}
td.n,th.n{{text-align:right;font-family:"Space Mono",monospace;font-variant-numeric:tabular-nums}}
td span{{display:block;font-size:12px;color:var(--mute)}} td.s span{{white-space:nowrap}} td.s{{font-weight:700}}
td.m a{{color:var(--ink);text-decoration-color:var(--fire)}} tr.sub{{background:var(--band)}}
td.st{{font:12px "Space Mono",monospace;color:var(--mute);white-space:nowrap}}
tbody tr:last-child td{{border-bottom:0}} a{{color:var(--fire)}}
footer{{margin-top:32px;color:var(--mute);font-size:13px}}
</style></head><body><main>
<header><div><h1><b>CAFE</b> leaderboard</h1>
<p class="lead">Frozen time-series encoders on recordings from physical systems: classification (C), anomaly identification (A)
and forecasting events (FE), 46 datasets.</p></div>{_logo("dark")}{_logo("light")}</header>
<div class="wrap"><table><thead><tr><th class="n">#</th><th class="n">Tier</th><th>Model</th><th class="n">CAFE [95%]</th>
<th class="n">C</th><th class="n">A</th><th class="n">FE</th><th class="n">Elo</th><th>Status</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<p>Scores are chance-normalised (50 is chance, 100 perfect); CAFE is the mean of C, A and FE, with its 95% bootstrap
interval. A new tier starts at the first model that the top model of the current tier beats (paired bootstrap,
Holm-corrected). Elo is anchored at ZERO = 1000. <i>CAFE 1.0</i>: scored by us for the release; <i>verified</i>:
a submission we reran; <i>self-reported</i>: a submission scored by its authors.</p>
<h2>Reference rows</h2>
<div class="wrap"><table><thead><tr><th>Reference (not ranked)</th><th class="n">CAFE</th><th class="n">C</th><th class="n">A</th>
<th class="n">FE</th></tr></thead><tbody>{refs}</tbody></table></div>
<h2>Submit a model</h2>
<p>Score your encoder with the <code>cafe</code> package and open a pull request that adds <code>submissions/&lt;model&gt;/</code>;
the steps are in the repository README. A submission that would place in the top 10 is listed after a full rescoring,
including retraining the encoder.</p>
<footer>CAFE 1.0 · <a href="https://github.com/Forgis-Labs/CAFE">github.com/Forgis-Labs/CAFE</a> ·
data at <a href="https://huggingface.co/datasets/Forgis/CAFE">huggingface.co/datasets/Forgis/CAFE</a> ·
<a href="board.json">board.json</a></footer>
</main></body></html>
"""


SPACE_README = """---
title: CAFE Leaderboard
emoji: ☕
colorFrom: red
colorTo: gray
sdk: static
pinned: false
license: mit
---
"""


def write_site(out: Path, folder: Path = SUBMISSIONS) -> dict:
    b = build(folder)
    out.mkdir(parents=True, exist_ok=True)
    (out / "board.json").write_text(json.dumps(b, indent=1) + "\n", encoding="utf-8")
    (out / "index.html").write_text(page(b), encoding="utf-8")
    (out / "README.md").write_text(SPACE_README, encoding="utf-8")
    return b
