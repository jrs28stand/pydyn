"""The posterior analyses after the SMC samplers hssmc and dsmh against Dynare 7.2 under Octave 8.4 (tests/data/smc_post).

The priors are uniform and normal, so the runs are Dynare's from the seed."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import results, results_est

DATA = Path(__file__).resolve().parent / "data" / "smc_post"
pytestmark = pytest.mark.filterwarnings("ignore")


def run(tmp_path, name, edit=(), **kw):
    for f in ("simdata.mat", name + ".mod"):
        shutil.copy(DATA / name / f, tmp_path)
    mod = tmp_path / f"{name}.mod"
    text = mod.read_text()
    for a, b in edit:
        assert a in text
        text = text.replace(a, b)
    mod.write_text(text)
    kw.setdefault("octave_exact", True)
    kw.setdefault("replicate_dynare_bugs", True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(mod), quiet=True, **kw)


def get(oo, path):
    for key in path.split("."):
        oo = oo[key]
    return np.squeeze(np.asarray(oo))


@pytest.mark.parametrize("name", ["h", "d"])
def test_analyses_match_dynare(tmp_path, name):
    """h: hssmc with smoother, forecasts, filtered variables, bayesian_irf and moments_varendo; d: dsmh with the smoother."""
    res = run(tmp_path, name)
    ref = np.load(DATA / name / "octave.npz")
    assert any(k.startswith("FilteredVariables.") or k.startswith("Filtered_Variables") for k in ref.files)
    for key in ref.files:
        if ref[key].size:
            np.testing.assert_allclose(get(res.oo_, key), np.squeeze(ref[key]), rtol=1e-10, atol=1e-12, err_msg=key)


def test_dsmh_has_no_subsample(tmp_path):
    """get_posterior_subsample.m and posterior_analysis.m have no branch for dsmh: Dynare 7.2 stops, so does pydyn."""
    small = ("'H',15,'N',10", "'H',15,'N',10")
    with pytest.raises(results.ResultsError, match="no branch for dsmh"):
        run(tmp_path, "d", edit=[small, ("smoother,", "smoother, sub_draws=30,")])
    with pytest.raises(results.ResultsError, match="no branch for dsmh"):
        run(tmp_path, "d", edit=[("smoother,", "moments_varendo,")])


def test_posterior_function_after_smc(tmp_path):
    """execute_prior_posterior_function.m reads Metropolis-Hastings files the SMC samplers do not write."""
    (tmp_path / "myfun.m").write_text("function out = myfun(x, M_, o, oo, e, b, d, di)\nout = {x(1)};\nend\n")
    with pytest.raises(results.ResultsError, match="SMC and online"):
        run(tmp_path, "d", edit=[("smoother,", ""),
                                 (") y pi;", ") y pi;\nposterior_function(function='myfun', sampling_draws=5);")])


def test_without_the_dynare_bugs(tmp_path, monkeypatch):
    """With the keys taken out of AS_DYNARE: the posterior smoother's results stay, and dsmh can be sub-sampled."""
    monkeypatch.setattr(results_est, "AS_DYNARE", set())
    res = run(tmp_path, "d", edit=[("smoother,", "smoother, sub_draws=30,")], replicate_dynare_bugs=False)
    assert set(res.oo_["SmoothedVariables"]) >= {"Mean", "HPDinf", "HPDsup"}
