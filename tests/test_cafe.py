import os
from pathlib import Path

import numpy as np
import pytest

import cafe
from cafe import data, reproduce

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_reproduce():
    """Every number of the leaderboard follows from results/cells.npz."""
    assert reproduce.main([]) == 0


@pytest.mark.parametrize("spec", ["zero.py:Zero", "meanstd.py:MeanStd"])
def test_examples_embed(spec):
    enc = cafe.load_encoder(str(EXAMPLES / spec))
    z = enc(np.random.default_rng(0).standard_normal((5, 3, 512)))
    assert z.shape[0] == 5 and z.dtype == np.float32


needs_data = pytest.mark.skipif(not data.default_root().exists(), reason="no data (cafe download, or set CAFE_DATA)")


@needs_data
def test_zero_matches_release(tmp_path):
    """cafe verify reruns ZERO, as a submission, on one dataset per task: point value and every draw match the release."""
    import shutil
    from cafe import leaderboard
    d = tmp_path / "ZERO"
    d.mkdir()
    old = reproduce.load_cells()
    np.savez(d / "cells.npz", **{f"{t}|{i}": old[(t, "ZERO", i)] for t, ids in reproduce.datasets().items() for i in ids})
    shutil.copy(EXAMPLES / "zero.py", d / "encoder.py")
    res = leaderboard.verify(d, {"MoteStrain", "UTAQ", "memristor_jerk"}, procs=min(8, os.cpu_count()), tol=1e-9)
    assert sorted(r["dataset"] for r in res) == ["A|UTAQ", "C|MoteStrain", "FE|memristor_jerk"]
    assert all(r["ok"] and r["max_draw_diff"] <= 1e-9 for r in res), res


def test_submission(tmp_path):
    """A submission is checked, then ranked with the released models; a broken one is reported."""
    import json
    from cafe import leaderboard
    d = tmp_path / "test-model"
    d.mkdir()
    old = reproduce.load_cells()
    np.savez(d / "cells.npz", **{f"{t}|{i}": old[(t, "ZERO", i)] for t, ids in reproduce.datasets().items() for i in ids})
    (d / "encoder.py").write_text("")
    meta = {k: "x" for k in leaderboard.REQUIRED} | {"name": "test-model"}
    (d / "model.json").write_text(json.dumps(meta))
    assert leaderboard.check(d) == []
    b = leaderboard.write_site(tmp_path / "site", tmp_path)
    r = next(x for x in b["rows"] if x["model"] == "test-model")
    assert r["status"] == "self-reported" and abs(r["CAFE"] - next(x["CAFE"] for x in b["references"] if x["model"] == "ZERO")) < 1e-12
    assert (tmp_path / "site" / "index.html").exists()
    (d / "model.json").write_text(json.dumps(meta | {"name": "other"}))
    assert any("differs from the folder name" in m for m in leaderboard.check(d))
