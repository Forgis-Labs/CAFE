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


def test_example_embeds():
    enc = cafe.load_encoder(str(EXAMPLES / "meanstd.py"))
    z = enc(np.random.default_rng(0).standard_normal((5, 3, 512)))
    assert z.shape[0] == 5 and z.dtype == np.float32


def test_template_embeds():
    pytest.importorskip("torch")
    enc = cafe.load_encoder(str(EXAMPLES / "my_encoder.py:MyEncoder"))
    z = enc(np.random.default_rng(0).standard_normal((5, 3, 512)))
    assert z.shape == (5, 96) and z.dtype == np.float32


needs_data = pytest.mark.skipif(not data.default_root().exists(), reason="no data (cafe download, or set CAFE_DATA)")


@needs_data
def test_engine_is_exact(tmp_path):
    """cafe verify reruns the example encoder on one dataset per task: point value and every draw equal the stored cells
    (computed with the versions of the release extra)."""
    import shutil
    from cafe import leaderboard
    d = tmp_path / "example-meanstd"
    d.mkdir()
    shutil.copy(Path(__file__).parent / "meanstd_cells.npz", d / "cells.npz")
    shutil.copy(EXAMPLES / "meanstd.py", d / "encoder.py")
    res = leaderboard.verify(d, {"MoteStrain", "UTAQ", "memristor_jerk"}, procs=min(8, os.cpu_count()), tol=1e-9)
    assert sorted(r["dataset"] for r in res) == ["A|UTAQ", "C|MoteStrain", "FE|memristor_jerk"]
    assert all(r["ok"] and r["max_draw_diff"] <= 1e-9 for r in res), res


def test_submission(tmp_path):
    """A submission (here a copy of Saturn-1M's cells) is checked and ranked with the released models; a broken one is reported."""
    import json
    from cafe import leaderboard
    d = tmp_path / "test-model"
    d.mkdir()
    old = reproduce.load_cells()
    np.savez(d / "cells.npz", **{f"{t}|{i}": old[(t, "Saturn-1M", i)] for t, ids in reproduce.datasets().items() for i in ids})
    (d / "encoder.py").write_text("")
    meta = {k: "x" for k in leaderboard.REQUIRED} | {"name": "test-model"}
    (d / "model.json").write_text(json.dumps(meta))
    assert leaderboard.check(d) == []
    b = leaderboard.write_site(tmp_path / "site", tmp_path)
    r = next(x for x in b["rows"] if x["model"] == "test-model")
    assert r["status"] == "self-reported" and abs(r["CAFE"] - next(x["CAFE"] for x in b["rows"] if x["model"] == "Saturn-1M")) < 1e-12
    assert (tmp_path / "site" / "index.html").exists()
    (d / "model.json").write_text(json.dumps(meta | {"name": "other"}))
    assert any("differs from the folder name" in m for m in leaderboard.check(d))
