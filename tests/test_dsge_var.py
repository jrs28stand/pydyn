"""DSGE-VAR (dsge_var, dsge_varlag) against Dynare 7.2: reference/dvar/est_dvar.mod (reference/est_nk.mod without
measurement errors or correlated shocks); reference/dvar/est_dvar_v<V>.mat from reference/dvar/r_dsge_var.m:
dsge_var_likelihood at several parameter vectors and the sample moments; variant 1 also the posterior mode
(estimated weight, mode_compute=4). 0: dsge_var=0.8, dsge_varlag=2; 1: estimated weight, dsge_varlag=4,
nobs=100; 2: dsge_var=Inf, dsge_varlag=1."""
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import estimation

ROOT = Path(__file__).resolve().parent.parent
REF = Path(os.environ.get("PYDYN_REF", str(ROOT / "reference")))
_models = {}


@pytest.fixture(scope="module")
def load(tmp_path_factory):
    def _load(v):
        if v not in _models:
            d = tmp_path_factory.mktemp(f"dvar{v}")
            for f in ("dvar/est_dvar.mod", "est_nk_data.m"):
                shutil.copy(REF / f, d)
            _models[v] = pydyn.Model(pydyn.run_preprocessor(d / "est_dvar.mod", extra_args=(f"-DVARIANT={v}",)))
        return _models[v]
    return _load


def ref(v):
    return loadmat(REF / "dvar" / f"est_dvar_v{v}.mat", squeeze_me=True)


@pytest.mark.parametrize("v", [0, 1, 2])
def test_posterior_kernel_matches_dynare(load, v):
    r = ref(v)
    m = load(v)
    m._replicate_dynare_bugs = True                 # Dynare's sample size (dsge-var-sample-size)
    est = estimation.Estimation(m)
    assert est.names == r["names"].split(";")
    for k in range(r["X"].shape[1]):
        lp = est.log_posterior(r["X"][:, k])
        if r["info"][0, k]:
            assert lp == -np.inf and est.last_code == r["info"][0, k]
            np.testing.assert_allclose(est.last_penalty, r["info"][3, k], rtol=1e-12)
            continue
        # dsge_var=Inf: the likelihood is T * trace(inv(SIGMA_u*) (mYY - mYX PHI - (mYX PHI)' + PHI' mXX PHI)) / 2
        # with sums of cross products of the whole sample, which cancel to about 1e-4 of their size far
        # from the mode (point 2: 2.3e-12 relative difference); with the prior weight estimated a change of the parameters in their last
        # bit moves the value by up to 2.3e-12
        np.testing.assert_allclose(-lp, r["fval"][k], rtol=5e-12)
    mYY, mYX, mXX = est._dvar_moments
    for a, b in ((mYY, r["mYY"]), (mYX, r["mYX"]), (mXX, r["mXX"])):
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-12)
    # Dynare's sample size includes the dsge_varlag initial observations
    assert est.nobs + int(est.options["dsge_varlag"]) == r["T"]


def test_posterior_mode_matches_dynare(load):
    """csminwel (mode_compute=4 from the .mod file) reaches Dynare's mode: measured 1.9e-8 in the objective
    (convergence criterion 1e-7) and 3e-5 in the parameters."""
    r = ref(1)
    m = load(1)
    m._replicate_dynare_bugs = True
    est = estimation.Estimation(m)
    mode = est.mode()
    assert abs(est.log_posterior(mode.x) - r["logpost_mode"]) < 1e-7
    assert np.max(np.abs(mode.x - r["xmode"])) < 1e-4


def test_refusals(load):
    m = load(0)
    m._replicate_dynare_bugs = False
    with pytest.raises(ValueError, match="presample"):
        estimation.Estimation(m, presample=2).log_likelihood(estimation.Estimation(m).x0)
    with pytest.raises(ValueError, match="constant shock variances"), pytest.warns(pydyn.DynareBugWarning, match="heteroskedastic-filter-ignored"):
        estimation.Estimation(m, heteroskedastic_filter=True).log_likelihood(estimation.Estimation(m).x0)
    est = estimation.Estimation(m, first_obs=2)
    with pytest.raises(estimation.EstimationError, match="first_obs"):
        est.log_likelihood(est.x0)
    with pytest.raises(NotImplementedError, match="per-observation"):
        estimation.Estimation(m).log_likelihood_contributions(est.x0)


def test_sample_size_registry_modes(load):
    """dsge-var-sample-size: the sample size is the number of observations the VAR is fitted on (default); replicate_dynare_bugs adds
    the dsge_varlag initial conditions as dataset_.nobs does. One warning each; the likelihoods differ."""
    import warnings
    r = ref(0)
    m = load(0)
    x = r["X"][:, 0]
    out = {}
    try:
        for rep in (False, True):
            m._replicate_dynare_bugs = rep
            m._dynare_bug_seen = set()
            est = estimation.Estimation(m)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                out[rep] = est.log_posterior(x)
            ws = [y for y in w if "dsge-var-sample-size" in str(y.message)]
            assert len(ws) == 1 and ("REPRODUCING" in str(ws[0].message)) == rep
            assert est.last_dsge_var["nobs"] == est.nobs + (int(est.options["dsge_varlag"]) if rep else 0)
    finally:
        m._replicate_dynare_bugs = False
    np.testing.assert_allclose(-out[True], r["fval"][0], rtol=1e-12)
    assert abs(out[False] - out[True]) > 1e-6


@pytest.mark.parametrize("v", [0, 2])
def test_prior_output_of_dsge_var_likelihood(load, v):
    """dsge_var_likelihood.m's 11th output (stored in oo_.dsge_var.posterior_mode.prior): SIGMA_u_star, PHI_star, the artificial
    sample size fix(lambda T), DF = that - (n lag + 1) - n and iGXX_star; and its 8th to 10th outputs tie to it for lambda = Inf."""
    r = ref(v)
    m = load(v)
    m._replicate_dynare_bugs = True
    est = estimation.Estimation(m)
    est.log_posterior(r["X"][:, 0])
    d = est.last_dsge_var
    p = d["prior"]
    n, nlag = len(est.varobs), int(est.options["dsge_varlag"])
    k = n * nlag + 1
    assert p["PHI_star"].shape == (k, n) and p["SIGMA_u_star"].shape == (n, n) and p["iGXX_star"].shape == (k, k)
    if np.isfinite(d["weight"]):
        assert p["ArtificialSampleSize"] == np.trunc(d["weight"] * d["nobs"])
        assert p["DF"] == p["ArtificialSampleSize"] - k - n
    else:
        assert np.isinf(p["ArtificialSampleSize"]) and np.isinf(p["DF"])
        np.testing.assert_array_equal(d["PHI_tilde"], p["PHI_star"])
        np.testing.assert_array_equal(d["iXX"], p["iGXX_star"])
