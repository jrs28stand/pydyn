"""Recursive estimation (vector nobs) and rolling-window estimation (vector first_obs) of dynare_estimation.m."""
import shutil
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn.estimation import nanmean0

DRT = Path(__file__).resolve().parent / "data" / "dr_reduction"


def _mod(tmp_path, est_line, name="rec"):
    text = (DRT / "est_qz.mod").read_text().splitlines()
    text = [l for l in text if not l.startswith("estimation(")] + [est_line]
    (tmp_path / f"{name}.mod").write_text("\n".join(text))
    shutil.copy(DRT / "fsdat_simul.m", tmp_path / "fsdat_simul.m")
    return tmp_path / f"{name}.mod"


def test_nanmean_is_a_sequential_sum():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((200, 3))
    a[5, 1] = np.nan
    ref = []
    for c in a.T:                                     # (python's sum() is compensated since 3.12: an explicit running sum)
        acc, k = 0.0, 0
        for v in c:
            if not np.isnan(v):
                acc += float(v)
                k += 1
        ref.append(acc / k)
    assert np.array_equal(nanmean0(a), np.array(ref))


def test_recursive_estimation_runs_one_estimation_per_sample_end(tmp_path):
    mod = _mod(tmp_path, "estimation(order=1,datafile=fsdat_simul,first_obs=[1],nobs=[150 160],loglinear,mode_compute=4,"
                         "optim=('MaxIter',3),mh_replic=0,nograph,silent_optimizer,forecast=4) y m;")
    r = pydyn.dynare(str(mod))
    assert str(r.M_["dname"]) == "rec_160" and float(np.ravel(r.options_["nobs"])[0]) == 160
    assert float(np.ravel(r.options_["first_obs"])[0]) == 1          # a 1x1 first_obs is a value, not unset
    for n in (150, 160):                                             # one folder, one mode file per sample end
        assert (tmp_path / f"rec_{n}" / "Output" / "rec_mode.mat").is_file()
    assert (tmp_path / "rec_160" / "Output" / "rec_results.mat").is_file()
    rec = r.vars["oo_recursive_"]
    assert rec.shape == (1, 160) and rec.items[149]["posterior_mode"] is not None and rec.items[0].size == 0
    rf = r.oo_["RecursiveForecast"]
    assert list(rf.keys()) == ["Mean", "HPDinf", "HPDsup"] and rf["Mean"]["y"].shape == (2, 4)
    np.testing.assert_array_equal(rf["Mean"]["y"][0], np.ravel(rec.items[149]["forecast"]["Mean"]["y"]))
    assert np.ravel(r.options_["mode_file"]).size == 0               # reset to the user's (empty) value
    # the first run's optimum starts the second (its mode file is options_.mode_file from then on)
    m150 = np.ravel(rec.items[149]["posterior_mode"]["alp"]) if "alp" in rec.items[149]["posterior_mode"] else None
    assert m150 is None or np.isfinite(m150).all()


def test_rolling_window_varies_first_obs(tmp_path):
    mod = _mod(tmp_path, "estimation(order=1,datafile=fsdat_simul,first_obs=[11 1],nobs=[100],loglinear,mode_compute=4,"
                         "optim=('MaxIter',3),mh_replic=0,nograph,silent_optimizer) y m;")
    r = pydyn.dynare(str(mod))
    assert str(r.M_["dname"]) == "rec_11"                            # first_obs is sorted: 1, then 11
    assert float(np.ravel(r.options_["first_obs"])[0]) == 11
    rec = r.vars["oo_recursive_"]
    assert rec.shape == (1, 11) and hasattr(rec.items[0], "keys") and hasattr(rec.items[10], "keys") and rec.items[5].size == 0
    assert "RecursiveForecast" not in r.oo_


def test_rolling_window_and_recursive_together_are_refused(tmp_path):
    mod = _mod(tmp_path, "estimation(order=1,datafile=fsdat_simul,first_obs=[1 5],nobs=[100 110],loglinear,mode_compute=0,"
                         "nograph) y m;")
    with pytest.raises(pydyn.ResultsError, match="cannot simultaneously"):
        pydyn.dynare(str(mod))
