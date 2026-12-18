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


def test_c_validation_ignores_test_rows():
    """C validation reads only training rows: corrupting test rows must not change val_cafe or best_C."""
    from cafe.heads import c as HC
    rng = np.random.default_rng(0)
    n_tr, n_te = 40, 20
    ytr = np.array([0, 1] * (n_tr // 2), dtype=np.int64)
    F_base = rng.standard_normal((n_tr + n_te, 16)).astype(np.float32)
    F_base[:n_tr, 0] += 2.5 * (2 * ytr - 1)
    tr = np.arange(n_tr)

    r1 = HC.validate_split(F_base, ytr, tr, C=1, K=2, mapped=False)
    F_corrupt = F_base.copy()
    F_corrupt[n_tr:] = np.nan
    r2 = HC.validate_split(F_corrupt, ytr, tr, C=1, K=2, mapped=False)
    assert r1["val_cafe"] is not None and r1["val_cafe"] > 0.75
    assert r1 == r2

    # Also test the width-mapped path (D > 256 * C)
    F_wide = rng.standard_normal((n_tr + n_te, 300)).astype(np.float32)
    F_wide[:n_tr, 0] += 3.0 * (2 * ytr - 1)
    rw1 = HC.validate_split(F_wide, ytr, tr, C=1, K=2, mapped=False)
    F_wide_bad = F_wide.copy()
    F_wide_bad[n_tr:] = 1e9
    rw2 = HC.validate_split(F_wide_bad, ytr, tr, C=1, K=2, mapped=False)
    assert rw1["val_cafe"] is not None and rw1 == rw2


def test_fe_validation_ignores_test_rows():
    """FE inner-CV validation reads only training rows across width branches and ignores test fold corruption."""
    from types import SimpleNamespace
    from cafe.heads import fe as HF

    rng = np.random.default_rng(1)
    n = 180
    folds = np.repeat(np.arange(3), n // 3)
    block = np.repeat(np.arange(18), n // 18)
    y_pt = (rng.random((n, 2)) > 0.5).astype(np.uint8)
    y_win = (rng.random((n, 2)) > 0.5).astype(np.uint8)

    class MiniFE:
        channels = [0]
        kept = [0, 1]
        lead_times = np.array([1, 2])

        def __init__(self, y_p, y_w):
            self.folds = folds
            self.block = block
            self._yp, self._yw = y_p, y_w

        def labels(self, kind="point"):
            return self._yp if kind == "point" else self._yw

        def train_rows(self, fold, seed, max_train=8000):
            return np.flatnonzero(self.folds != fold)

    for D in (16, 300):  # covers D <= CLIP_MAX and wmap (D > 256 * C)
        F = rng.standard_normal((n, D)).astype(np.float32)
        F[:, 0] += 2.0 * (2 * y_pt[:, 0] - 1)
        ds = MiniFE(y_pt, y_win)
        r1 = HF.validate_seed(ds, F, seed=0)
        assert r1["val"] is not None and r1["inner"].shape == (3, 4)

        # Corrupt fold 2's rows and re-run a dataset where only fold 2 is evaluated as the outer fold
        F_bad = F.copy()
        F_bad[folds == 2] = np.nan
        y_pt_bad = y_pt.copy()
        y_pt_bad[folds == 2] = 1 - y_pt_bad[folds == 2]
        ds_f2_only = SimpleNamespace(
            channels=[0], kept=[0, 1], lead_times=np.array([1, 2]),
            folds=np.where(folds == 2, 0, 1), block=block,
            labels=lambda kind="point", yp=y_pt_bad, yw=y_win: yp if kind == "point" else yw,
            train_rows=lambda fold, seed, max_train=8000: np.flatnonzero(folds != 2) if fold == 0 else np.array([], int),
        )
        r_f2 = HF.validate_seed(ds_f2_only, F_bad, seed=0)
        assert np.allclose(r_f2["inner"][0], r1["inner"][2], atol=1e-6)


def test_select_readout_rule(tmp_path):
    """select() picks highest validation_cafe, breaks ties within 0.005 to earliest candidate, rejects mismatched sets."""
    import json
    from cafe import val

    def write_val(name, c_map, fe_map):
        d = tmp_path / name
        d.mkdir()
        c_mean = float(np.mean(list(c_map.values())))
        fe_mean = float(np.mean(list(fe_map.values())))
        doc = dict(
            model=name,
            validation_cafe=0.5 * (c_mean + fe_mean),
            tasks=dict(
                C=dict(mean=c_mean, datasets=c_map),
                FE=dict(mean=fe_mean, datasets=fe_map),
            ),
        )
        (d / "validation.json").write_text(json.dumps(doc), encoding="utf-8")
        return d

    d_native = write_val("m-native", {"d1": 0.70, "d2": 0.72}, {"f1": 0.68})     # 0.695
    d_quarter = write_val("m-quarter", {"d1": 0.76, "d2": 0.74}, {"f1": 0.72})   # 0.735
    d_middle = write_val("m-middle", {"d1": 0.76, "d2": 0.75}, {"f1": 0.723})    # 0.739 (within 0.005 of quarter!)
    d_final = write_val("m-final", {"d1": 0.71, "d2": 0.70}, {"f1": 0.69})       # 0.6975

    # Quarter (0.735) is within 0.005 of middle (0.739), and appears earlier -> quarter wins
    res = val.select([d_native, d_quarter, d_middle, d_final], tie_tol=0.005)
    assert res["selected"] == "m-quarter"
    assert "SELECTED" in val.markdown(res)

    # With tighter tolerance (0.001), middle (0.739) wins cleanly
    res_tight = val.select([d_native, d_quarter, d_middle, d_final], tie_tol=0.001)
    assert res_tight["selected"] == "m-middle"

    # Mismatched dataset coverage is rejected
    d_bad = write_val("m-incomplete", {"d1": 0.90}, {"f1": 0.90})
    with pytest.raises(ValueError, match="mismatched C validation"):
        val.select([d_quarter, d_bad])


def test_cli_validate_and_select_smoke(tmp_path):
    """End-to-end smoke test of `cafe validate` and `cafe select-readout` on a minimal synthetic C dataset."""
    import json
    from cafe import cli

    # Build a synthetic MoteStrain C dataset on disk so no HF download is needed
    cdir = tmp_path / "data" / "C" / "MoteStrain"
    cdir.mkdir(parents=True)
    rng = np.random.default_rng(42)
    n_tr, n_te, T = 30, 10, 512
    y_tr = np.array(["1", "2"] * (n_tr // 2))
    y_te = np.array(["1", "2"] * (n_te // 2))
    X_tr = rng.standard_normal((n_tr, 1, T)).astype(np.float32)
    X_tr[:, 0, :] += np.where(y_tr == "1", -2.0, 2.0)[:, None]
    X_te = rng.standard_normal((n_te, 1, T)).astype(np.float32)
    np.savez(
        cdir / "series.npz",
        train_Xflat=X_tr.transpose(1, 0, 2).reshape(1, -1),
        train_lengths=np.full(n_tr, T, np.int64),
        train_y=y_tr,
        test_Xflat=X_te.transpose(1, 0, 2).reshape(1, -1),
        test_lengths=np.full(n_te, T, np.int64),
        test_y=y_te,
    )
    task = dict(
        format="ragged", n_classes=2, label_map={"1": 0, "2": 1}, n_train=n_tr,
        rows=list(range(n_tr + n_te)),
        splits=[dict(train=list(range(n_tr)), test=list(range(n_tr, n_tr + n_te)))],
    )
    (cdir / "task.json").write_text(json.dumps(task), encoding="utf-8")

    out_dir = tmp_path / "val_runs"
    rc = cli.main([
        "validate", "--encoder", str(EXAMPLES / "meanstd.py"),
        "--out", str(out_dir), "--data", str(tmp_path / "data"),
        "--tasks", "C", "--datasets", "MoteStrain", "--procs", "1",
    ])
    assert rc == 0
    vdoc = json.loads((out_dir / "example-meanstd" / "validation.json").read_text(encoding="utf-8"))
    assert vdoc["tasks"]["C"]["mean"] > 0.9

    sel_out = tmp_path / "selection.json"
    rc2 = cli.main(["select-readout", str(out_dir / "example-meanstd"), "--tasks", "C", "--out", str(sel_out)])
    assert rc2 == 0
    assert json.loads(sel_out.read_text(encoding="utf-8"))["selected"] == "example-meanstd"
