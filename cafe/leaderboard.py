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
import shutil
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
    if folder.name in released_meta() or folder.name in reproduce.REFERENCES or folder.name == stats.ANCHOR:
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
def _link(text, url):
    t = html.escape(str(text))
    return f'<a href="{html.escape(url)}">{t}</a>' if str(url).startswith("http") else t


def _params(s) -> float | None:
    m = re.match(r"^\s*([\d.]+)\s*([kMB])\s*$", str(s))
    return float(m.group(1)) * {"k": 1e3, "M": 1e6, "B": 1e9}[m.group(2)] if m else None


HIDDEN_REFERENCES = {"untrained Saturn", "CatBoost", "RealMLP", "level statistics"}   # in board.json, not on the page


def _kind(r) -> str:
    return " sub" if r["status"] != "CAFE 1.0" else ""


def _tip(r) -> str:
    return (f'{r["model"]} · {r["parameters"]} · CAFE {100 * r["CAFE"]:.2f} [{100 * r["CAFE_ci"][0]:.2f}, '
            f'{100 * r["CAFE_ci"][1]:.2f}] · Elo {r["Elo"]:.0f} [{r["Elo_ci"][0]:.0f}, {r["Elo_ci"][1]:.0f}] · tier {r["tier"]}'
            + ("" if r["status"] == "CAFE 1.0" else f' · {r["status"]}'))


def _legend(rows) -> str:
    items = [("", "Released with CAFE 1.0"), ("sub", "Submitted")] if any(r["status"] != "CAFE 1.0" for r in rows) else []
    return "".join(f'<span><i class="k {c}"></i>{t}</span>' for c, t in items)


def elo_chart(b: dict) -> str:
    """Elo of every ranked model, ascending, as bars with their values; inline SVG with hover."""
    import math
    rows = sorted(b["rows"], key=lambda r: r["Elo"])
    W, H, R, T, B = 1000, 430, 16, 16, 100
    L = max(56, 7.2 * len(rows[0]["model"]) * 0.82 - 0.39 * (W - 72) / len(rows) + 16)   # room for the first slanted name
    step = 50 if max(r["Elo"] for r in rows) - min(r["Elo"] for r in rows) < 400 else 100
    y0 = step * math.floor((min(r["Elo"] for r in rows) - step / 2) / step)
    y1 = step * math.ceil((max(r["Elo"] for r in rows) + step / 2) / step)
    Y = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)
    slot = (W - L - R) / len(rows)
    g = []
    for k in range(int(y0), int(y1) + 1, step):
        g.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{Y(k):.1f}" y2="{Y(k):.1f}"/>'
                 f'<text class="tick" x="{L - 8}" y="{Y(k) + 4:.1f}" text-anchor="end">{k}</text>')
    g.append(f'<text class="axis" transform="translate(14 {(T + H - B) / 2:.0f}) rotate(-90)" text-anchor="middle">Elo</text>')
    for i, r in enumerate(rows):
        cx, y, w = L + (i + 0.5) * slot, Y(r["Elo"]), 0.78 * slot
        inside = Y(y0) - y > 52
        vy = y + 8 if inside else y - 6
        g.append(f'<g class="pt{_kind(r)}" data-tip="{html.escape(_tip(r))}">'
                 f'<rect class="bar" x="{cx - w / 2:.1f}" y="{y:.1f}" width="{w:.1f}" height="{Y(y0) - y:.1f}"/>'
                 f'<text class="val{" in" if inside else ""}" transform="translate({cx + 4:.1f} {vy:.1f}) rotate(-90)" '
                 f'text-anchor="{"end" if inside else "start"}">{r["Elo"]:.0f}</text>'
                 f'<text class="lab" transform="translate({cx + 4:.1f} {Y(y0) + 14:.1f}) rotate(-35)" text-anchor="end">'
                 f'{html.escape(r["model"])}</text></g>')
    legend = f'<div class="legend">{_legend(rows)}</div>' if _legend(rows) else ""
    return f"""{legend}<div class="chart"><svg viewBox="0 0 {W} {H}" role="img" aria-label="Elo of each ranked model">
{"".join(g)}</svg><div class="tip" hidden></div></div>"""


def chart(b: dict) -> str:
    """CAFE score against parameters (log scale) with 95% intervals and the Pareto frontier; inline SVG with hover."""
    import math
    pts = [(r, p) for r in b["rows"] if (p := _params(r["parameters"]))]
    if not pts:
        return ""
    W, H, L, R, T, B = 1000, 440, 56, 24, 16, 48
    x0, x1 = math.log10(min(p for _, p in pts) / 2), math.log10(max(p for _, p in pts) * 2)
    lo = min(100 * r["CAFE_ci"][0] for r, _ in pts)
    hi = max(100 * r["CAFE_ci"][1] for r, _ in pts)
    y0, y1 = math.floor(lo) - 0.5, math.ceil(hi) + 0.5
    X = lambda p: L + (math.log10(p) - x0) / (x1 - x0) * (W - L - R)
    Y = lambda v: T + (y1 - 100 * v) / (y1 - y0) * (H - T - B)
    g = []
    for k in range(math.ceil(y0), math.floor(y1) + 1):
        g.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{Y(k / 100):.1f}" y2="{Y(k / 100):.1f}"/>'
                 f'<text class="tick" x="{L - 8}" y="{Y(k / 100) + 4:.1f}" text-anchor="end">{k}</text>')
    for k in range(math.ceil(x0), math.floor(x1) + 1):
        lab = {6: "1M", 7: "10M", 8: "100M", 9: "1B"}.get(k, f"1e{k}")
        g.append(f'<line class="grid" x1="{X(10 ** k):.1f}" x2="{X(10 ** k):.1f}" y1="{T}" y2="{H - B}"/>'
                 f'<text class="tick" x="{X(10 ** k):.1f}" y="{H - B + 18}" text-anchor="middle">{lab}</text>')
    g.append(f'<text class="axis" x="{(L + W - R) / 2:.0f}" y="{H - 8}" text-anchor="middle">parameters (log scale)</text>'
             f'<text class="axis" transform="translate(14 {(T + H - B) / 2:.0f}) rotate(-90)" text-anchor="middle">CAFE score</text>')
    # Pareto frontier: the best score at or below each size, a step from model to model, held to the right edge
    front, best = [], -1.0
    for r, p in sorted(pts, key=lambda t: (t[1], -t[0]["CAFE"])):
        if r["CAFE"] > best:
            if front:
                front.append((X(p), Y(best)))
            front.append((X(p), Y(r["CAFE"])))
            best = r["CAFE"]
    front.append((W - R, Y(best)))
    g.append('<polyline class="front" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in front) + '"/>')
    boxes, labels, marks = [], [], []
    for (xa, ya), (xb, yb) in zip(front, front[1:]):   # labels keep off the frontier
        boxes.append((min(xa, xb), min(ya, yb) - 3, max(xa, xb), max(ya, yb) + 3))
    for r, p in sorted(pts, key=lambda t: -t[0]["CAFE"]):
        x, y = X(p), Y(r["CAFE"])
        boxes.append((x - 6, y - 6, x + 6, y + 6))
    for r, p in sorted(pts, key=lambda t: -t[0]["CAFE"]):
        x, y, w = X(p), Y(r["CAFE"]), 7.2 * len(r["model"])
        for dx, dy, anchor in ((10, 4, "start"), (-10, 4, "end"), (10, -10, "start"), (10, 16, "start"), (-10, -10, "end"), (-10, 16, "end")):
            bx = (x + dx, y + dy - 11, x + dx + w, y + dy + 3) if anchor == "start" else (x + dx - w, y + dy - 11, x + dx, y + dy + 3)
            if bx[2] <= W - R and bx[0] >= L and not any(bx[0] < o[2] and o[0] < bx[2] and bx[1] < o[3] and o[1] < bx[3] for o in boxes):
                boxes.append(bx)
                labels.append(f'<text class="lab" x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}">{html.escape(r["model"])}</text>')
                break
        marks.append(f'<g class="pt{_kind(r)}" data-tip="{html.escape(_tip(r))}">'
                     f'<line class="ci" x1="{x:.1f}" x2="{x:.1f}" y1="{Y(r["CAFE_ci"][0]):.1f}" y2="{Y(r["CAFE_ci"][1]):.1f}"/>'
                     f'<circle class="dot" cx="{x:.1f}" cy="{y:.1f}" r="5"/><circle class="hit" cx="{x:.1f}" cy="{y:.1f}" r="12"/></g>')
    legend = f'<div class="legend">{_legend([r for r, _ in pts])}<span><i class="k line"></i>Pareto frontier</span></div>'
    return f"""{legend}<div class="chart"><svg viewBox="0 0 {W} {H}" role="img" aria-label="CAFE score against parameters">
{"".join(g)}{"".join(marks)}{"".join(labels)}</svg><div class="tip" hidden></div></div>"""


TIPS = """<script>
document.querySelectorAll(".chart").forEach(c => { const t = c.querySelector(".tip");
  c.querySelectorAll(".pt").forEach(p => {
    p.addEventListener("mouseenter", () => { t.textContent = p.dataset.tip; t.hidden = false; });
    p.addEventListener("mousemove", ev => { const b = c.getBoundingClientRect();
      t.style.left = Math.max(4, Math.min(ev.clientX - b.left + 12, b.width - t.offsetWidth - 4)) + "px"; t.style.top = (ev.clientY - b.top + 12) + "px"; });
    p.addEventListener("mouseleave", () => { t.hidden = true; }); }); });
</script>"""


def page(b: dict) -> str:
    e, f = html.escape, (lambda x: f"{100 * x:.2f}")
    rows = []
    for r in b["rows"]:
        w = r["weights"]
        w = w if w.startswith("http") else f"https://{w}" if w.startswith("github.com/") else (
            f"https://huggingface.co/{w}" if re.match(r"^[\w.-]+/[\w.-]+$", w) else "")
        rows.append(
            f'<tr class="{"sub" if r["status"] != "CAFE 1.0" else ""}"><td class="n">{r["rank"]}</td><td class="n">{r["tier"]}</td>'
            f'<td class="m">{_link(r["model"], w)}<span>{e(r["developer"])} · {e(r["parameters"])}'
            f'{"" if r["status"] == "CAFE 1.0" else " · " + e(r["status"])}</span></td>'
            f'<td class="n s">{f(r["CAFE"])}<span>{f(r["CAFE_ci"][0])}–{f(r["CAFE_ci"][1])}</span></td>'
            + "".join(f'<td class="n">{f(r[t])}</td>' for t in stats.TASKS)
            + f'<td class="n">{r["Elo"]:.0f}</td></tr>')
    refs = "".join(
        f'<tr><td class="m">{e(x["model"])}</td><td class="n">{"" if x["CAFE"] is None else f(x["CAFE"])}</td>'
        + "".join(f'<td class="n">{"" if x[t] is None else f(x[t])}</td>' for t in stats.TASKS) + "</tr>"
        for x in b["references"] if x["model"] not in HIDDEN_REFERENCES)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CAFE leaderboard</title>
<base target="_blank">
<meta property="og:image" content="cafe-leaderboard-thumbnail.jpg">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Space+Mono&display=swap" rel="stylesheet">
<style>
:root{{--bg:#F1F5F7;--card:#FFFFFF;--ink:#122128;--mute:#889093;--line:#DDDFE0;--fire:#FF5A00;--band:#FFF4EC;--dot:#122128}}
@media (prefers-color-scheme:dark){{:root{{--bg:#122128;--card:#202E35;--ink:#F1F5F7;--mute:#BDC3C7;--line:#2E3D44;--band:#2B2A26;--dot:#BDC3C7}}}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Space Grotesk",system-ui,sans-serif}}
main{{max-width:1080px;margin:0 auto;padding:32px 16px 48px}}
h1{{margin:0}} .banner{{display:block;width:100%;height:auto;border-radius:6px}} .lead{{margin-top:12px}}
h2{{font-size:18px;margin:32px 0 8px}} p{{margin:8px 0}} .lead{{color:var(--mute)}}
.wrap{{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:6px;margin-top:16px}}
table{{border-collapse:collapse;width:100%;min-width:760px}}
th,td{{padding:8px 12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
th{{font:12px "Space Mono",monospace;text-transform:uppercase;letter-spacing:.04em;color:var(--mute);font-weight:400}}
td.n,th.n{{text-align:right;font-family:"Space Mono",monospace;font-variant-numeric:tabular-nums}}
td span{{display:block;font-size:12px;color:var(--mute)}} td.s span{{white-space:nowrap}} td.s{{font-weight:700}}
td.m a{{color:var(--ink);text-decoration-color:var(--fire)}} tr.sub{{background:var(--band)}}
tbody tr:last-child td{{border-bottom:0}} a{{color:var(--fire)}}
footer{{margin-top:32px;color:var(--mute);font-size:13px}}
.chart{{position:relative;padding:12px 8px 4px}} .chart svg{{display:block;width:100%;height:auto}}
.grid{{stroke:var(--line);stroke-width:1}} .ref{{stroke:var(--mute);stroke-width:1}}
.tick{{font:11px "Space Mono",monospace;fill:var(--mute)}} .axis{{font:12px "Space Grotesk",sans-serif;fill:var(--mute)}}
.lab{{font:12px "Space Grotesk",sans-serif;fill:var(--ink)}}
.ci{{stroke:var(--dot);stroke-opacity:.45;stroke-width:2;stroke-linecap:round}} .dot{{fill:var(--dot);stroke:var(--card);stroke-width:2}}
.pt.sub .ci{{stroke:var(--fire)}}
.pt.sub .dot,.pt.sub .bar{{fill:var(--card);stroke:var(--fire);stroke-width:2}} .hit{{fill:transparent;cursor:default}} .pt:hover .dot{{r:7}}
.bar{{fill:var(--ink)}} .pt:hover .bar{{opacity:.85}} .val{{font:11px "Space Mono",monospace;fill:var(--ink)}} .val.in{{fill:var(--card)}}
.pt.sub .val.in{{fill:var(--ink)}} .front{{fill:none;stroke:var(--fire);stroke-width:2.5;stroke-dasharray:1 5;stroke-linecap:round}}
.tip{{position:absolute;pointer-events:none;background:var(--ink);color:var(--bg);font:12px "Space Grotesk",sans-serif;
padding:6px 8px;border-radius:4px;white-space:nowrap}}
.legend{{display:flex;gap:16px;font-size:13px;color:var(--mute);margin-top:12px}} .legend i{{display:inline-block;width:10px;height:10px;
border-radius:50%;background:var(--dot);margin-right:6px;vertical-align:-1px}}
.legend i.sub{{background:var(--card);border:2px solid var(--fire)}} .legend i.line{{width:18px;height:0;border-radius:0;
background:none;border-top:3px dotted var(--fire);vertical-align:3px}}
</style></head><body><main>
<header><h1><img class="banner" src="cafe-leaderboard-banner.jpg" alt="CAFE leaderboard: Classification, Anomaly identification, Forecasting Events, by Forgis"></h1>
<p class="lead">Frozen time-series encoders on 46 datasets from physical systems.</p></header>
<div class="wrap"><table><thead><tr><th class="n">#</th><th class="n">Tier</th><th>Model</th><th class="n">CAFE [95%]</th>
<th class="n">C</th><th class="n">A</th><th class="n">FE</th><th class="n">Elo</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<p>Scores are chance-normalised (50 is chance, 100 perfect); CAFE is the arithmetic mean of C, A and FE, with its 95% bootstrap
interval. A new tier starts at the first model that the top model of the current tier beats (paired bootstrap,
Holm-corrected). Elo rates the models on a fixed scale from their wins and draws, dataset by dataset. Submitted models are
highlighted and marked self-reported (scored by their authors) or verified (rerun by us).</p>
<h2>Elo</h2>
<div class="wrap">{elo_chart(b)}</div>
<p>Elo of each ranked model from its wins, draws and losses against every other model, dataset by dataset, on a fixed
scale; hover a bar for its 95% interval.</p>
<h2>Score and model size</h2>
<div class="wrap">{chart(b)}</div>
<p>CAFE score of each ranked model against its parameter count; the vertical bars are 95% bootstrap intervals. The
Pareto frontier joins the best score reached at or below each size. Models without a parameter count are not shown.</p>
<h2>Reference rows</h2>
<div class="wrap"><table><thead><tr><th>Reference (not ranked)</th><th class="n">CAFE</th><th class="n">C</th><th class="n">A</th>
<th class="n">FE</th></tr></thead><tbody>{refs}</tbody></table></div>
<p>Reference rows are not foundation models and are not ranked: they are task-specific experts trained on each dataset, and
simple controls.</p>
<h2>Submit a model</h2>
<p>Score your encoder with the <code>cafe</code> package and open a pull request that adds <code>submissions/&lt;model&gt;/</code>;
the steps are in the repository README. A submission that would place in the top 10 is listed after a full rescoring,
including retraining the encoder.</p>
<footer>CAFE 1.0 · <a href="https://github.com/Forgis-Labs/CAFE">github.com/Forgis-Labs/CAFE</a> ·
data at <a href="https://huggingface.co/datasets/Forgis/CAFE">huggingface.co/datasets/Forgis/CAFE</a> ·
<a href="board.json">board.json</a></footer>
</main>{TIPS}</body></html>
"""


SPACE_README = """---
title: CAFE Leaderboard
emoji: 🏛️
colorFrom: red
colorTo: yellow
thumbnail: https://huggingface.co/spaces/Forgis/CAFE-leaderboard/resolve/main/cafe-leaderboard-thumbnail.jpg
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
    for f in ("cafe-leaderboard-banner.jpg", "cafe-leaderboard-thumbnail.jpg"):
        shutil.copy(ROOT / "assets" / f, out / f)
    return b
