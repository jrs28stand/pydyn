# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Skewed shocks, the closed skew normal distribution and the pruned skewed Kalman filter and smoother (kalman_algo=5) against Dynare 7.2
under Octave 8.4: bit for bit in Octave mode, to rounding in the default mode.

tests/data/skew/octave.npz holds fields of oo_ (``<case>|<field>``), csn_octave.npz inputs and outputs of the functions of
distributions/closed_skew_normal and of mvncdf (``<case>|<name>``)."""
import contextlib
import io
import math
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import _ckernel as ck
from pydyn import reflapack as rl
from pydyn import skew_normal as sn
from pydyn import skewed_kalman as sk
from pydyn.octave_rng import OctaveRandom

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "skew"
sys.path.insert(0, str(ROOT.parent / "tools"))
pytestmark = pytest.mark.filterwarnings("ignore")
needs_octave_mode = pytest.mark.skipif(not rl.available(), reason="needs the reference BLAS and LAPACK")


# ------------------------------------------------------------------ the distribution
@pytest.fixture(params=[pytest.param(True, marks=needs_octave_mode), False], ids=["octave", "default"])
def exact(request):
    prev = rl.set_exact(request.param)
    yield request.param
    rl.set_exact(prev)


def units():
    d, out = np.load(DATA / "csn_octave.npz"), {}
    for k in d.files:
        i, name = k.split("|")
        out.setdefault(int(i), {})[name] = d[k]
    return out


def same(exact, a, b, rtol=1e-9):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if exact:
        assert np.array_equal(a, b, equal_nan=True)
    else:
        np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-10)


def test_distribution_functions(exact):
    for i, s in units().items():
        k = i + 1
        mu, nu, S, G, D = s["mu"].ravel(), s["nu"].ravel(), s["Sigma"], s["Gamma"], s["Delta"]
        q = len(nu)
        same(exact, sn.log_mvncdf_mendell_elston(s["z"].ravel(), s["C"]), s["me"])
        same(exact, sn.mean(mu, S, G, nu, D), s["mean"])
        same(exact, sn.variance(S, G, nu, D), s["var"])
        _, a, b, c = sn.prune(S, G, nu, D, 0.4)
        same(exact, np.r_[a.ravel(), b, c.ravel()], np.r_[s["pG"].ravel(), s["pn"].ravel(), s["pD"].ravel()])
        rng = OctaveRandom(k)
        if q <= 5:                          # one, two, three and more dimensions: four algorithms (the last draws uniforms)
            same(exact, sn.mvncdf(s["z"].ravel(), nu, D, rng), s["mv"], 1e-5)
            same(exact, sn.mean(mu, S, G, nu, D, sn.MVNCDF, rng), s["meanmv"], 1e-7)
        if q <= 3:
            same(exact, sn.variance(S, G, nu, D, sn.MVNCDF, rng), s["varmv"])
            rng = OctaveRandom(k)
            same(exact, sn.rand(40, mu, S, G, nu, D, rng), s["draw"])
            same(exact, rng.randn((1, 1)), s["next"])           # as many normals taken as in Dynare
        for a, b in zip(sn.statespace_linear_transform(s["G"], mu, s["S2"], G, nu, D), (s["t1"], s["t2"], s["t3"], s["t4"], s["t5"])):
            same(exact, a, b)
        r = float(s["r"][0, 0])
        same(exact, sn.bvncdf(s["x2"].ravel(), (0.1, -.2), [[1, r], [r, 1]]), s["bv"])
        u = sn.update_specification(s["v"], [[1, 1, 1, s["sk"][0, 0]]])
        same(exact, [u.mu[0], u.Sigma[0, 0], u.Gamma[0, 0]], s["u"])
        if "q" in s:
            for i2, f in enumerate((sn.MENDELL, sn.MVNCDF)):
                for j, o in enumerate(("lsqnonlin", "fminunc", "fminsearch")):
                    got = sn.quantile(0.3, u.mu, u.Sigma, u.Gamma, 0, 1, f, o)
                    same(exact, got, s["q"][i2, j], 1e-5)


def test_moments_of_the_specification():
    """Mean zero, the given variance and the given skewness."""
    for value in (-0.99, -0.3, 0.6, 0.995):
        u = sn.update_specification([[0.49]], [[1, 1, 1, value]])
        assert abs(sn.mean(*u)[0]) < 1e-15
        assert sn.variance(*u[1:])[0, 0] == pytest.approx(0.49, rel=1e-13)
        x = sn.rand(200000, *u, OctaveRandom(1)).ravel()
        assert np.mean((x - x.mean()) ** 3) / x.std() ** 3 == pytest.approx(value, abs=0.03)
    assert sn.BOUND == pytest.approx(0.9952717, abs=1e-7)
    with pytest.raises(sn.CSNError):
        sn.update_specification([[1.0]], [[1, 1, 1, 0.9953]])
    with pytest.raises(sn.CSNError, match="cannot be correlated"):
        sn.update_specification([[1.0, .1], [.1, 1]], [[1, 1, 1, 0.5]])
    with pytest.raises(sn.CSNError, match="co-skewness"):
        sn.update_specification(np.eye(2), [[1, 1, 2, 0.5]])


def _longdouble_mendell(Z, R):
    """The m-file with the matrices in extended precision (erfc, exp and log in double)."""
    Z, R = np.clip(np.array(Z, np.longdouble), -6, 6), np.array(R, np.longdouble)
    out = np.longdouble(0)
    while True:
        z = float(Z[0])
        c, p = math.erfc(-z / math.sqrt(2)) / 2, math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
        out += math.log(c)
        if len(Z) == 1:
            return float(out)
        a = np.longdouble(p) / c
        t = R - np.outer(R[:, 0], R[0]) * (a + Z[0]) * a
        s = np.sqrt(np.diag(t))[1:]
        Z = np.clip((Z + a * R[:, 0])[1:] / s, -38, 38)
        R = t[1:, 1:] / np.outer(s, s)


@pytest.mark.skipif(ck.lib() is None, reason="needs the compiled kernels")
def test_unscaled_order_is_as_accurate():
    """The default mode's order of the approximation (unscaled, left-looking) against extended precision: errors as small as those of the
    order of the m-file."""
    rng = np.random.default_rng(3)
    worst = [0.0, 0.0]
    for n in (3, 8, 20, 35):
        for scale in (0.5, 3.0):
            A = rng.normal(size=(n, n + 2))
            C = np.corrcoef(A)
            C, z = (C + C.T) / 2, scale * rng.normal(size=n)
            true = _longdouble_mendell(z, C)
            for fast in (0, 1):
                worst[fast] = max(worst[fast], abs(ck.mendell_elston(z, C, (6.0, 38.0), fast)[0] / true - 1))
    assert worst[1] < max(4 * worst[0], 1e-13)


# ------------------------------------------------------------------ .mod files
def run(text, tmp_path, name="case", **kw):
    for f in DATA.iterdir():
        if f.suffix in (".inc", ".csv"):
            shutil.copy(f, tmp_path)
    mod = tmp_path / f"{name}.mod"
    mod.write_text(text)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(mod, **kw)
    res.printed = out.getvalue()
    return res


def flat(x, p="", o=None):
    o = {} if o is None else o
    if isinstance(x, np.ndarray) and x.dtype.names:
        for r in x.ravel(order="F"):
            for n in x.dtype.names:
                flat(r[n], f"{p}{'.' if p else ''}{n}", o)
    elif isinstance(x, np.ndarray) and x.dtype == object:
        for i, r in enumerate(x.ravel(order="F")):
            flat(r, f"{p}{{{i + 1}}}", o)
    else:
        o[p] = np.asarray(x)
    return o


def fields(res, tmp_path):
    import accept_pydyn as ap
    ap.write_mat(res, tmp_path / "out.mat")
    return flat(loadmat(tmp_path / "out.mat")["oo_"])


CASES = sorted({k.split("|")[0] for k in np.load(DATA / "octave.npz").files})
#: fields that pydyn computes with other operations than Octave's: equal to rounding only
ROUNDED = ("variance_decomposition", "posterior.metropolis.Variance", "posterior_median", "posterior_deciles", "shock_decomposition")


@needs_octave_mode
@pytest.mark.parametrize("case", CASES)
def test_files_as_dynare(case, tmp_path):
    """stoch_simul with simulations, estimation (filter options, initial states, measurement errors, missing data, chains), calib_smoother:
    every field of oo_ as Octave writes it."""
    ref = np.load(DATA / "octave.npz")
    res = run((DATA / f"{case}.mod").read_text(), tmp_path, case, octave_exact=True, replicate_dynare_bugs=True)
    got = fields(res, tmp_path)
    keys = [k for k in ref.files if k.split("|")[0] == case]
    assert len(keys) > 3
    for k in keys:
        name = k.split("|")[1]
        if name.startswith(ROUNDED):
            np.testing.assert_allclose(got[name], ref[k], rtol=1e-12, atol=1e-14)
        else:
            assert np.array_equal(got[name], ref[k], equal_nan=True), name


@pytest.mark.parametrize("case", ["sksim", "sksim2", "lpre", "mc1", "estpre", "nlo2"])
def test_files_in_the_default_mode(case, tmp_path):
    ref = np.load(DATA / "octave.npz")
    got = fields(run((DATA / f"{case}.mod").read_text(), tmp_path, case), tmp_path)
    for k in ref.files:
        c, name = k.split("|")
        if c != case or name.startswith(("posterior.metropolis.Variance", "posterior_variance", "posterior_std.")):      # a corrected Dynare bug
            continue
        # smoothed values depend on rounding (docs/SKEWED_SHOCKS.md): within the error of the pruning
        tol = 5e-2 if "Smooth" in name else 1e-7
        np.testing.assert_allclose(got[name], ref[k], rtol=tol, atol=tol, err_msg=name)


HEAD = (DATA / "eststd.mod").read_text().split("estimated_params;")[0]
EST = "estimated_params; stderr eta_e, 0.021228, 0, 10; skew eta_r, 0.8128; end;\n"
CALL = "estimation(datafile='ireland2004_post1980.csv',mode_compute=0,nobs=15,cova_compute=0,consider_all_endogenous{});\n"


def message(text, tmp_path, **kw):
    with pytest.raises(Exception) as e:
        run(text, tmp_path, **kw)
    return str(e.value)


@pytest.mark.parametrize("option", ["smoother_redux", "smoothed_state_uncertainty", "forecast=3", "filter_covariance", "filter_decomposition",
                                    "filtered_vars", "heteroskedastic_filter"])
def test_options_dynare_refuses(option, tmp_path):
    msg = message(HEAD + EST + CALL.format(",kalman_algo=5," + option), tmp_path)
    assert f"pruned skewed Kalman filter is not yet compatible with the {option.split('=')[0]} option" in msg


def test_other_refusals(tmp_path):
    assert "Skewed shocks have been declared" in message(HEAD + EST + CALL.format(""), tmp_path)
    gauss = "\n".join(ln for ln in HEAD.splitlines() if not ln.startswith("skew"))
    assert "Skewness parameters have been declared" in message(gauss + EST + CALL.format(""), tmp_path)
    assert "Skewed shocks have been declared" in message(HEAD + "identification;", tmp_path)
    assert "analytic derivation is incompatible" in message(HEAD + "identification(kalman_algo=5);", tmp_path)
    assert "skewness of a shock is not among" in message(gauss + EST + "identification(kalman_algo=5,order=2);", tmp_path)
    assert "filtered_vars" in message(HEAD + "estimated_params; OMEGA,,,,beta_pdf,0.15,0.05; end; sensitivity(kalman_algo=5,Nsam=16);", tmp_path)
    assert "requires Diffuse filter" in message(HEAD + EST + CALL.format(",kalman_algo=5,diffuse_filter"), tmp_path)
    assert "0.995272" in message(HEAD + "set_shock_skew_value('eta_a', 1.1);\nstoch_simul(order=1,irf=0) xhat;", tmp_path)
    assert "M_.csn does not exist" in message(HEAD + "calib_smoother(datafile='ireland2004_post1980.csv',kalman_algo=5,nobs=9);", tmp_path)
    assert "cannot be correlated" in message(HEAD + "shocks; corr eta_a, eta_e = 0.2; end;" + EST + CALL.format(",kalman_algo=5"), tmp_path)
    # Octave's mvncdf stops on the filter's column vectors, so that every draw is rejected
    assert "became singular" in message(HEAD + EST + CALL.format(",kalman_algo=5,skewed_kalman_mvnlogcdf='mvncdf'"), tmp_path,
                                        octave_exact=rl.available(), replicate_dynare_bugs=True)
    assert "the possible values are" in message(HEAD + EST + CALL.format(",kalman_algo=5,skewed_kalman_mvnlogcdf='foo'"), tmp_path)
    assert "doesn't exist" in message(HEAD + "set_shock_skew_value('nope', 0.1);", tmp_path)


def test_initial_value_outside_the_bound(tmp_path):
    text = HEAD + "estimated_params; skew eta_r, 0.999, , , normal_pdf, 0, 0.5; end;" + CALL.format(",kalman_algo=5")
    msg = message(text, tmp_path)
    assert "SKEW_eta_r" in msg and "[-0.9953;0.9953]" in msg


def test_table_of_skewness(tmp_path):
    """The rows of M_.Skew_e (sorted indices, order of the statements), the accessors, and shocks(overwrite), which keeps the table."""
    r = run(HEAD + "set_shock_skew_value('eta_r','eta_a','eta_e',0.5); a = get_shock_skew_by_name('eta_e','eta_r','eta_a'); "
            "b = get_shock_skew_by_name('eta_a'); set_shock_skew_value('eta_z',0);\nshocks(overwrite); var eta_a = 1; skew eta_e = 0.1; end;", tmp_path)
    np.testing.assert_array_equal(np.asarray(r.M_["Skew_e"]), [[1, 1, 1, -.1948], [4, 4, 4, .8128], [1, 2, 4, .5], [2, 2, 2, .1]])
    assert float(r.I.base.vars["a"]) == 0.5 and float(r.I.base.vars["b"]) == -.1948


def test_matlab_lines(tmp_path):
    """csn_* functions, sortrows, iszero and chi2cdf in the lines of the file."""
    r = run(HEAD + """csn = csn_update_specification(M_.Sigma_e, M_.Skew_e);
q = csn_quantile(0.16, csn.mu_e(4,1), csn.Sigma_e(4,4), csn.Gamma_e(4,4), 0, 1, 'mvncdf');
m = csn_mean(csn.mu_e(4,1), csn.Sigma_e(4,4), csn.Gamma_e(4,4), 0, 1, 'mvncdf');
v = csn_variance(csn.Sigma_e(4,4), csn.Gamma_e(4,4), 0, 1, 'mvncdf');
x = rand_multivariate_csn(5, csn.mu_e, csn.Sigma_e, csn.Gamma_e, csn.nu_e, csn.Delta_e);
[s, i] = sortrows([3 1; 1 2; 3 0], [-1 2]);
z = [iszero([0 0]) iszero([0 1])];
p = chi2cdf(3, 2);
""", tmp_path)
    v = {k: np.asarray(r.I.base.vars[k], float) for k in "qmvxsizp"}
    assert float(v["q"]) == pytest.approx(-0.273, abs=1e-3) and abs(float(v["m"])) < 1e-15
    assert float(v["v"]) == pytest.approx(0.28384 ** 2) and v["x"].shape == (4, 5)
    np.testing.assert_array_equal(v["s"], [[3, 0], [3, 1], [1, 2]])
    np.testing.assert_array_equal(v["i"].ravel(), [3, 1, 2])
    np.testing.assert_array_equal(v["z"].ravel(), [1, 0])
    assert float(v["p"]) == pytest.approx(1 - math.exp(-1.5))


def test_warnings_where_skewness_does_not_count(tmp_path):
    text = """var x z junk; varexo e; parameters rho; rho=0.5;
model; x=rho*x(-1)+e; z=x+0.7*x^2; junk=0.9*junk(+1); end; steady_state_model; x=0; z=0; junk=0; end;
shocks; var e; stderr 0.8; skew e=0.9; end; stoch_simul(order=2,pruning,irf=0); """
    (tmp_path / "w.mod").write_text(text)
    with contextlib.redirect_stdout(io.StringIO()), pytest.warns(UserWarning, match="theoretical moments at order 2: the skewness"):
        pydyn.dynare(tmp_path / "w.mod")


def test_estimation_without_estimated_parameters(tmp_path):
    """The smoother at the calibration: dynare_estimation_1.m computes M_.csn, unlike calib_smoother (case noest, bit for bit in Octave mode)."""
    r = run(HEAD + CALL.format(",kalman_algo=5,smoother"), tmp_path)
    assert np.isfinite(np.asarray(r.oo_["SmoothedShocks"]["eta_a"], float)).all() and "csn" in r.M_


def test_trace_plots(tmp_path):
    r = run((DATA / "mc1.mod").read_text().replace(",nograph", "") + "\ngenerate_trace_plots(1:2);\n"
            "trace_plot(options_,M_,estim_params_,'StructuralShock',1,'eta_a','eta_a','eta_a');\n"
            "mh_autocorrelation_function(options_,M_,estim_params_,'StructuralShock',1,'eta_r','eta_r','eta_r');\n", tmp_path, "mc1", nograph=False)
    names = [f.name for f in r.gfx.figures]
    assert "Trace plot for the skewness coefficient of structural shock eta_a (block number 1)." in names
    assert "Autocorrelogram for the skewness coefficient of structural shock eta_r (block number1)." in names
    assert (tmp_path / "mc1/graphs/mc1_TracePlot_SKEW_eta_r_blck_1_2.tex").is_file()
    assert "skewness of structural shocks" in (tmp_path / "mc1/latex/mc1_Posterior_Mean_6.tex").read_text()


# ------------------------------------------------------------------ the kernel and the corrected behaviour
def _system(seed, n=6, ne=3, pp=2, smpl=30):
    rng = np.random.default_rng(seed)
    T = rng.normal(size=(n, n)) * 0.3
    T[:, 0] = 0
    R = rng.normal(size=(n, ne))
    csn = sn.update_specification(np.diag(rng.uniform(.2, 2, ne)), [[i + 1, i + 1, i + 1, s] for i, s in enumerate(rng.uniform(-.99, .99, ne))])
    Q = np.diag(rng.uniform(.2, 2, ne))
    P = np.eye(n)
    for _ in range(300):
        P = T @ P @ T.T + R @ Q @ R.T
    return rng.normal(size=(pp, smpl)), np.zeros(n), (P + P.T) / 2, T, R, np.array([4, 1]), csn, 0.1 * np.eye(pp)


@pytest.mark.skipif(ck.lib() is None, reason="needs the compiled kernels")
@pytest.mark.parametrize("kw", [{}, {"prune_tol": 0.0}, {"prune_tol": 0.2, "rescale": True}, {"presample": 5}])
def test_kernel_as_python(kw, exact, monkeypatch):
    for seed in range(4):
        args = _system(seed)
        a = sk.kalman_filter(*args, **kw)
        with monkeypatch.context() as mp:
            mp.setattr(ck, "skewed_filter", lambda *_: None)
            mp.setattr(ck, "mendell_elston", lambda *_: None)
            b = sk.kalman_filter(*args, **kw)
        if exact:
            assert a[0] == b[0] and np.array_equal(a[1], b[1])
        else:
            np.testing.assert_allclose(a[1], b[1], rtol=1e-10, atol=1e-10)


def test_singular_and_missing(exact):
    Y, a, P, T, R, z, csn, H = _system(0)
    assert sk.kalman_filter(Y, a, P * 0, T, R * 0 + 1e-9 * np.eye(6)[:, :3], z, csn, H * 0) == (math.inf, None)
    Y[0, 3] = np.nan
    assert np.isnan(sk.kalman_filter(Y, a, P, T, R, z, csn, H)[0])


def test_gaussian_limit(exact):
    """Without skewness the filter gives the ordinary Kalman filter's likelihood, the smoother its smoothed shocks."""
    from pydyn import kalman
    Y, a, P, T, R, z, csn, H = _system(1)
    Q = np.diag([.5, 1., 2.])
    g = sn.update_specification(Q, np.zeros((0, 4)))
    lik = sk.kalman_filter(Y, a, P, T, R, z, g, H)[0]
    QQ = R @ Q @ R.T
    assert lik == pytest.approx(kalman.kalman_filter(Y, a, T @ P @ T.T + QQ, T, QQ, H, z), rel=1e-6)


@needs_octave_mode
def test_corrected_smoother_does_not_depend_on_rounding(monkeypatch, tmp_path):
    """AS_DYNARE without "smoother_rounding": Octave's arithmetic and numpy's give the same smoothed shocks."""
    monkeypatch.setattr(sk, "AS_DYNARE", sk.AS_DYNARE - {"smoother_rounding"})
    text = (DATA / "eststd.mod").read_text().replace("nobs=20", "nobs=60")
    out = [run(text, tmp_path, octave_exact=e).oo_["SmoothedShocks"] for e in (True, False)]
    for k in out[0]:
        np.testing.assert_allclose(np.asarray(out[0][k], float), np.asarray(out[1][k], float), atol=1e-9)


def test_corrected_mvncdf_filter(monkeypatch):
    """AS_DYNARE without the two mvncdf keys: skewed_kalman_mvnlogcdf = 'mvncdf' gives nearly the likelihood of the approximation."""
    monkeypatch.setattr(sn, "AS_DYNARE", set())
    args = _system(2, smpl=6)
    prev = rl.set_exact(False)
    try:
        a = sk.kalman_filter(*args, prune_tol=0.15)[0]
        b = sk.kalman_filter(*args, prune_tol=0.15, mvnlogcdf=sn.MVNCDF, rng=OctaveRandom(0))[0]
    finally:
        rl.set_exact(prev)
    assert b == pytest.approx(a, abs=0.05) and a != b


def test_corrected_mvncdf(monkeypatch):
    """AS_DYNARE without "mvncdf_trace_scaling": right probabilities in three and four dimensions (the package gives 0.165 and 0.912)."""
    prev = rl.set_exact(False)
    try:
        S3, S4 = 0.5 * np.eye(3) + 0.5, np.eye(4) + 1e-12 * (1 - np.eye(4))
        phi4 = (0.5 * math.erfc(-1 / math.sqrt(2))) ** 4
        assert sn.mvncdf(np.zeros(3), np.zeros(3), S3) == pytest.approx(0.164975, abs=1e-6)
        monkeypatch.setattr(sn, "AS_DYNARE", sn.AS_DYNARE - {"mvncdf_trace_scaling"})
        assert sn.mvncdf(np.zeros(3), np.zeros(3), S3) == pytest.approx(0.25, abs=1e-8)
        assert sn.mvncdf(np.ones(4), np.zeros(4), S4, OctaveRandom(0)) == pytest.approx(phi4, abs=1e-4)
    finally:
        rl.set_exact(prev)


def test_corrected_initial_state(monkeypatch, tmp_path):
    """AS_DYNARE without "filter_initial_state_positions": with normal shocks kalman_algo 5 and 1 give the same likelihood."""
    gauss = "\n".join(ln for ln in HEAD.splitlines() if not ln.startswith("skew"))
    text = (gauss + "\nfilter_initial_state; rhat(0)=0.01; yhat(0)=0.02; end;\nestimated_params; OMEGA, 0.15356, 0, 1; end;\n"
            "estimation(datafile='ireland2004_post1980.csv',mode_compute=0,nobs=20,cova_compute=0,consider_all_endogenous);")
    r = run(text, tmp_path)

    def lik(algo):
        e = pydyn.estimation.Estimation(r.model, data=str(tmp_path / "ireland2004_post1980.csv"), nobs=20, kalman_algo=algo)
        return e.log_likelihood([0.15356])
    assert abs(lik(5) - lik(1)) > 1
    monkeypatch.setattr(sk, "AS_DYNARE", sk.AS_DYNARE - {"filter_initial_state_positions"})
    assert lik(5) == pytest.approx(lik(1), abs=1e-5)


def test_corrected_calib_smoother(monkeypatch, tmp_path):
    """AS_DYNARE without "calib_smoother_csn_not_updated": calib_smoother uses the skewness of the calibration, as estimation without
    parameters does."""
    monkeypatch.setattr(sk, "AS_DYNARE", sk.AS_DYNARE - {"calib_smoother_csn_not_updated"})
    a = run(HEAD + "calib_smoother(datafile='ireland2004_post1980.csv',kalman_algo=5,nobs=15);", tmp_path).oo_["SmoothedShocks"]
    b = run(HEAD + CALL.format(",kalman_algo=5,smoother"), tmp_path, "other").oo_["SmoothedShocks"]
    for k in a:
        np.testing.assert_allclose(np.asarray(a[k], float), np.asarray(b[k], float), atol=1e-12)


def test_corrected_missing_data(monkeypatch, tmp_path):
    """AS_DYNARE without "missing_data_gaussian": an error instead of the likelihood of normal shocks."""
    text = (HEAD + EST + CALL.format(",kalman_algo=5")).replace("post1980.csv", "miss.csv")
    r = run(text, tmp_path)
    e = pydyn.estimation.Estimation(r.model, data=str(tmp_path / "ireland2004_miss.csv"), nobs=15, kalman_algo=5)
    assert np.isfinite(e.log_likelihood(e.x0))
    monkeypatch.setattr(sk, "AS_DYNARE", sk.AS_DYNARE - {"missing_data_gaussian"})
    with pytest.raises(pydyn.estimation.EstimationError, match="missing observations"):
        e.log_likelihood(e.x0)
