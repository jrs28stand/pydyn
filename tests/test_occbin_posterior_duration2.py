"""occbin-posterior-duration2: with two constraints the bands' duration2 is the second constraint's duration.

The check is the model with its two constraints listed the other way round: the duration of what is then the first constraint,
which Dynare computes correctly, is the duration of the second here (the same posterior draws)."""
import shutil
import warnings
from pathlib import Path

import numpy as np

import pydyn
from pydyn import results_est

DATA = Path(__file__).resolve().parent / "data" / "occbin_posterior_bands"
BUG = "occbin-posterior-duration2"
ZLB = "name 'zlb'; bind inot<rlb; relax inot>rlb;\n"
LOW = "name 'low'; bind y<ylb; relax y>ylb;\n"


def _run(tmp_path, name, replicate):
    shutil.copy(DATA / "simdata.mat", tmp_path)
    mod = (DATA / "p3.mod").read_text()
    assert ZLB + LOW in mod
    (tmp_path / f"{name}.mod").write_text(mod if name == "given" else mod.replace(ZLB + LOW, LOW + ZLB))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        res = pydyn.dynare(str(tmp_path / f"{name}.mod"), quiet=True, replicate_dynare_bugs=replicate)
    mean = res.oo_["Smoother"]["Occbin_Regime"]["Mean"]
    return {k: np.ravel(mean[k]) for k in ("duration1", "start1", "duration2", "start2")}, sum(BUG in str(w.message) for w in seen)


def test_duration2_is_a_duration(tmp_path, monkeypatch):
    # several of these draws have periodic regimes (occbin-posterior-periodic-regimes): corrected in every run here, so that the
    # runs with and without replicate_dynare_bugs differ by duration2 alone
    dynare_bug = results_est.dynare_bug
    monkeypatch.setattr(results_est, "dynare_bug",
                        lambda bug, rep, run=None: dynare_bug(bug, rep and bug != "occbin-posterior-periodic-regimes", run))
    new, warned = _run(tmp_path, "given", False)
    old, warned_old = _run(tmp_path, "given", True)
    swapped, _ = _run(tmp_path, "swapped", False)
    assert warned == 1 and warned_old == 1
    assert new["duration2"].max() > 0
    np.testing.assert_allclose(new["duration2"], swapped["duration1"], rtol=1e-12)
    np.testing.assert_allclose(swapped["duration2"], new["duration1"], rtol=1e-12)
    np.testing.assert_array_equal(old["duration2"], new["start2"])              # Dynare: the start where the duration belongs
    for key in ("duration1", "start1", "start2"):
        np.testing.assert_array_equal(old[key], new[key])
