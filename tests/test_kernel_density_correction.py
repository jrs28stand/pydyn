"""Dynare bug ``kernel-density-repeated-draws-tolerance``: the Skold-Roberts correction of the bandwidth for repeated draws.

Dynare's ``mh_optimal_bandwidth.m`` counts as repeats the sorted values of a series within ``2*eps`` (absolute) of one another;
pydyn counts the groups of identical parameter vectors behind the values (``sum_g k_g^2 / n``)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import dynare_bugs as DB
from pydyn import posterior as P

BUG = "kernel-density-repeated-draws-tolerance"
DATA = Path(__file__).resolve().parent / "data" / "kernel_density"


def _chain(rng, n_unique=300, max_run=6, npar=3):
    """An MH-like chain: ``n_unique`` distinct parameter vectors, each held for a run of 1 to ``max_run`` draws."""
    theta = rng.standard_normal((n_unique, npar))
    runs = rng.integers(1, max_run + 1, n_unique)
    return np.repeat(theta, runs, axis=0), runs


def _bug_warnings(w):
    return [x for x in w if issubclass(x.category, pydyn.DynareBugWarning) and BUG in str(x.message)]


def test_corrected_correction_is_the_sum_of_squared_group_sizes():
    a, b, c = [0.1, 0.2], [0.3, -0.4], [0.5, 0.6]
    # A A A B C C C C A: A appears in two runs (one group of 4), B once, C four times
    theta = np.array([a, a, a, b, c, c, c, c, a])
    assert P.repeated_draws_correction_groups(theta) == (16 + 1 + 16) / 9
    rng = np.random.default_rng(0)
    assert P.repeated_draws_correction_groups(theta[rng.permutation(9)]) == (16 + 1 + 16) / 9      # order-independent
    th, runs = _chain(rng)
    assert P.repeated_draws_correction_groups(th) == np.sum(runs.astype(np.int64) ** 2) / runs.sum()
    assert P.repeated_draws_correction_groups(th[rng.permutation(len(th))]) == np.sum(runs ** 2) / runs.sum()
    # vectors that agree on one parameter only are different draws
    assert P.repeated_draws_correction_groups(np.array([[1.0, 2.0], [1.0, 3.0]])) == 1.0
    # on exact repeats of a parameter, Dynare's sorted-run count gives the same value (a run of k equal values adds k^2)
    assert P._repeated_draws_correction(np.sort(th[:, 0])) == P.repeated_draws_correction_groups(th)


def test_corrected_bandwidth_scales_with_the_variable_and_dynares_does_not():
    rng = np.random.default_rng(1)
    th, runs = _chain(rng, n_unique=400)
    k = np.repeat(np.arange(len(runs)), runs)                     # the distinct draw behind each value
    # a derived quantity of magnitude 1e-3: the first 200 distinct draws give values 1e-17 apart in pairs (near-ties that
    # Dynare's 2*eps counts as repeats), the others spread; identical draws give identical values
    base = 1e-3 + 1e-5 * rng.standard_normal(len(runs))
    base[1:200:2] = base[0:200:2] + 1e-17
    x = base[k]
    assert x.var(ddof=1) > 1e-12
    rd = P.RepeatedDraws(th)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pydyn.DynareBugWarning)
        h1 = P.posterior_moments(x, density=True, repeats=rd)["bandwidth"]
        h100 = P.posterior_moments(100 * x, density=True, repeats=rd)["bandwidth"]
        h128 = P.posterior_moments(128 * x, density=True, repeats=rd)["bandwidth"]
    assert h100 == pytest.approx(100 * h1, rel=1e-13)               # 100 x: up to the rounding of 100 * x itself
    assert h128 == 128 * h1                                         # a power of 2 scales exactly
    d1 = P.posterior_moments(x, density=True)["bandwidth"]          # Dynare's rule on the values
    d100 = P.posterior_moments(100 * x, density=True)["bandwidth"]
    assert P._repeated_draws_correction(np.sort(x)) > P._repeated_draws_correction(np.sort(100 * x))
    assert abs(d100 / (100 * d1) - 1) > 1e-3                        # scale-dependent
    # the plug-in bandwidth (-1) takes the same correction
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pydyn.DynareBugWarning)
        ko = {"bandwidth": -1}
        p1 = P.posterior_moments(x[::3], density=True, kernel_options=ko, repeats=P.RepeatedDraws(th[::3]))["bandwidth"]
        p128 = P.posterior_moments(128 * x[::3], density=True, kernel_options=ko, repeats=P.RepeatedDraws(th[::3]))["bandwidth"]
    assert p128 == pytest.approx(128 * p1, rel=1e-12)


def test_replicate_path_is_dynares_rule_bit_for_bit_and_warns():
    rng = np.random.default_rng(2)
    th, runs = _chain(rng)
    k = np.repeat(np.arange(len(runs)), runs)
    vals = 1e-3 + 1e-5 * rng.standard_normal(len(runs))
    vals[1:100:2] = vals[0:100:2] + 1e-17
    series = [th[:, 0], th[:, 1] * 7.5, vals[k], np.exp(th[:, 2])]          # parameters and derived quantities
    for ko in ({}, {"bandwidth": -1}):
        for x in series:
            x = x[::4] if ko else x
            t = th[::4] if ko else th
            with warnings.catch_warnings():                                                     # the code path before the fix
                warnings.simplefilter("ignore", pydyn.DynareBugWarning)
                before = P.posterior_moments(x, 0.9, density=True, kernel_options=ko, replicate_dynare_bugs=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", pydyn.DynareBugWarning)
                rep = P.posterior_moments(x, 0.9, density=True, kernel_options=ko, repeats=P.RepeatedDraws(t, replicate=True))
            assert rep["bandwidth"] == before["bandwidth"]
            np.testing.assert_array_equal(rep["density"], before["density"])
            for key in ("mean", "median", "variance", "hpd", "deciles"):
                np.testing.assert_array_equal(rep[key], before[key])
    # the warning: only where the two rules differ, once per run, with the text of the mode
    for replicate in (False, True):
        with DB.run_scope(DB.Run()), warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            rd = P.RepeatedDraws(th, replicate=replicate)
            P.posterior_moments(th[:, 0], density=True, repeats=rd)                    # parameters: the rules agree
            assert not _bug_warnings(w)
            P.posterior_moments(vals[k], density=True, repeats=rd)                     # near-ties: they differ
            P.posterior_moments(2 * vals[k], density=True, repeats=rd)
        ws = _bug_warnings(w)
        assert len(ws) == 1
        msg = str(ws[0].message)
        assert f"#{DB.BUGS[BUG].anchor}" in msg and ("REPRODUCING" in msg) == replicate


def _dennis(tmp_path, extra=""):
    shutil.copy(DATA / "dennis_simul.m", tmp_path / "dennis_simul.m")
    (tmp_path / "dkd.mod").write_text(f"""var y i pi pi_c q;
varexo g u e;
parameters omega kappa sigma beta alpha;
alpha = 0.4; beta = 0.99; sigma = 1; omega = 0.9; kappa = 0.3;
model(linear);
y = y(+1) -(omega/sigma)*(i-pi(+1))+g;
pi =  beta*pi(+1)+kappa*y+u;
pi_c = pi+(alpha/(1-alpha))*(q-q(-1));
q = q(+1)-(1-alpha)*(i-pi(+1))+(1-alpha)*e;
end;
shocks;
  var g; stderr 1;
  var u; stderr 1;
  var e; stderr 1;
end;
planner_objective pi_c^2 + y^2;
discretionary_policy(instruments=(i),irf=0,planner_discount=beta);
varobs y i pi;
estimated_params;
  omega, normal_pdf, 0.9, 0.1;
  kappa, normal_pdf, 0.2, 0.1;
end;
options_.plot_priors=0;
estimation(order = 1, datafile = dennis_simul, mh_replic = 300, silent_optimizer, mh_nblocks=1, moments_varendo, nograph,
           nodiagnostic{extra}) y pi;
""")
    return tmp_path / "dkd.mod"


def test_estimation_with_posterior_densities_warns_once_per_run(tmp_path, monkeypatch):
    """Under discretion the solution at a draw starts from the previous one, so identical draws give values a few ulps
    apart: Dynare's rule finds no repeats where the chain has them. The default path warns once; means do not change."""
    mod = _dennis(tmp_path)
    monkeypatch.setattr(P, "_grid_steps", lambda ng, replicate, run=None: ng - 1)      # this bug alone (not kernel-density-grid-shift)
    runs = {}
    for replicate in (False, True):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            runs[replicate] = pydyn.dynare(str(mod), replicate_dynare_bugs=replicate)
        ws = _bug_warnings(w)
        assert len(ws) == 1, [str(x.message)[:80] for x in ws]
        assert ("REPRODUCING" in str(ws[0].message)) == replicate
    cov = [r.oo_["PosteriorTheoreticalMoments"]["dsge"]["covariance"] for r in (runs[False], runs[True])]
    np.testing.assert_array_equal(np.asarray(cov[0]["Mean"]["y"]["y"]), np.asarray(cov[1]["Mean"]["y"]["y"]))
    np.testing.assert_array_equal(np.asarray(cov[0]["HPDinf"]["y"]["y"]), np.asarray(cov[1]["HPDinf"]["y"]["y"]))
    f0 = np.asarray(cov[0]["density"]["y"]["y"], float)
    f1 = np.asarray(cov[1]["density"]["y"]["y"], float)
    np.testing.assert_array_equal(f0[:, 0], f1[:, 0])                  # the same grid (the range of the draws)
    assert not np.array_equal(f0[:, 1], f1[:, 1])                       # a wider bandwidth: a smoother density
    # the parameter densities agree (distinct parameter values are never within 2 eps here)
    np.testing.assert_array_equal(np.asarray(runs[False].oo_["posterior_density"]["parameters"]["omega"]),
                                  np.asarray(runs[True].oo_["posterior_density"]["parameters"]["omega"]))
