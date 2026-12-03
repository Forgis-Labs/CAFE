"""cafe reproduce | download | verify-data | score | check-submission | leaderboard   (cafe <command> -h for the options)"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

DATA_REPO = "Forgis/CAFE"             # Hugging Face dataset repository with the data folders


def download(root, tasks, accept_restricted):
    from huggingface_hub import snapshot_download
    from . import data
    root = Path(root or data.default_root()).expanduser()
    ds = [d for d in data.datasets() if d["task"] in tasks]
    skip = [d for d in ds if d["restricted"] and not accept_restricted]
    for d in ds:
        if d["restricted"] and accept_restricted:
            print(f"{d['task']}/{d['id']}: {d['licence']} ({d['source']})")
    patterns = [f"{d['task']}/{d['id']}/*" for d in ds if d not in skip]
    snapshot_download(DATA_REPO, repo_type="dataset", local_dir=root, allow_patterns=patterns)
    if skip:
        print("not downloaded (licence terms; rerun with --accept-restricted to accept them): "
              + ", ".join(f"{d['task']}/{d['id']} ({d['licence']})" for d in skip))
    bad = [b for d in ds if d not in skip for b in data.verify(r=root, only=d)]
    if bad:
        print(f"{len(bad)} files missing or changed after the download, first: {', '.join(bad[:3])}")
        return 1
    print(f"{len(ds) - len(skip)} datasets in {root}, every file verified")
    return 0


def board_with(model_dir: Path):
    """The released board with the model in model_dir (cells.npz from cafe score) added as a ranked row."""
    from . import reproduce
    name = model_dir.name
    cells = reproduce.load_cells()
    z = np.load(model_dir / "cells.npz")
    for k in z.files:
        t, i = k.split("|")
        cells[(t, name, i)] = z[k].astype(np.float64)
    need = [(t, i) for t, ids in reproduce.datasets().items() for i in ids if (t, name, i) not in cells]
    if need:
        raise SystemExit(f"{name}: no cell on {len(need)} datasets (first: {need[0][0]}/{need[0][1]}); "
                         "a model joins the board only with all 46")
    return reproduce.build(cells, reproduce.RANKED + [name])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cafe", description="CAFE 1.0: frozen time-series encoders on physical systems")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("reproduce", help="rebuild the leaderboard from results/cells.npz and check every number")
    p.add_argument("--write", action="store_true", help="overwrite results/ instead of checking")

    p = sub.add_parser("download", help=f"download the data from huggingface.co/datasets/{DATA_REPO}")
    p.add_argument("--data", help="data root (default $CAFE_DATA, else ~/cafe-data)")
    p.add_argument("--tasks", default="C,A,FE")
    p.add_argument("--accept-restricted", action="store_true",
                   help="also download the 3 datasets whose licences restrict use (printed on download)")

    p = sub.add_parser("verify-data", help="check every data file against its sha256")
    p.add_argument("--data")

    p = sub.add_parser("score", help="score an encoder on all 46 datasets and place it on the leaderboard")
    p.add_argument("--encoder", required=True, help="file.py:Class or module:Class, a subclass of cafe.Encoder")
    p.add_argument("--out", type=Path, default=Path("runs"), help="results go to <out>/<encoder name>/ (resumable)")
    p.add_argument("--data")
    p.add_argument("--tasks", default="C,A,FE")
    p.add_argument("--datasets", help="comma-separated dataset ids (default: all)")
    p.add_argument("--procs", type=int, default=8, help="worker processes for the heads")
    p.add_argument("--drop-features", action="store_true", help="delete features once a dataset is scored (less disk)")

    p = sub.add_parser("check-submission", help="check submissions/<model>/ before opening a pull request")
    p.add_argument("folders", nargs="+", type=Path)

    p = sub.add_parser("leaderboard", help="build the leaderboard page from results/ and submissions/")
    p.add_argument("--out", type=Path, default=Path("site"))

    a = ap.parse_args(argv)
    if a.command == "check-submission":
        from . import leaderboard
        bad = {f: leaderboard.check(f) for f in a.folders}
        for f, b in bad.items():
            print(f"{f}: " + ("ok" if not b else "\n  " + "\n  ".join(b)))
        return 1 if any(bad.values()) else 0
    if a.command == "leaderboard":
        from . import leaderboard
        b = leaderboard.write_site(a.out)
        print(f"wrote {a.out / 'index.html'} and {a.out / 'board.json'} ({len(b['rows'])} ranked models)")
        return 0
    if a.command == "reproduce":
        from . import reproduce
        return reproduce.main(["--write"] if a.write else [])
    if a.command == "download":
        return download(a.data, a.tasks.split(","), a.accept_restricted)
    if a.command == "verify-data":
        from . import data
        bad = data.verify(r=a.data)
        print("every file verified" if not bad else "\n".join(["missing or changed:"] + bad))
        return 1 if bad else 0

    from . import load_encoder, score, reproduce
    enc = load_encoder(a.encoder)
    s = score.run(enc, a.out, tuple(a.tasks.split(",")), set(a.datasets.split(",")) if a.datasets else None,
                  a.procs, a.data, not a.drop_features)
    for k in ("C", "A", "FE", "CAFE"):
        if k in s:
            x = s[k]
            print(f"{k:4s} {x['v']:.4f} [{x['lo']:.4f}, {x['hi']:.4f}]" + ("" if x.get("complete", True) else " (incomplete)"))
    if "CAFE" in s:
        b = reproduce._json(board_with(a.out / enc.name))
        (a.out / enc.name / "board.json").write_text(json.dumps(b, indent=1) + "\n", encoding="utf-8")
        print("\n" + reproduce.markdown(b))
        r = next(x for x in b["rows"] if x["model"] == enc.name)
        print(f"{enc.name}: rank {r['rank']}, tier {r['tier']} of the released board (self-reported)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
