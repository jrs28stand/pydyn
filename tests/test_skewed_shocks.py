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
from scipy.stats import norm

import pydyn
from pydyn import _ckernel as ck
from pydyn import dynare_bugs as DB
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
            same(exact, sn.mvncdf(s["z"].ravel(), nu, D, rng, True), s["mv"], 1e-5)
            same(exact, sn.mean(mu, S, G, nu, D, sn.MVNCDF, rng, True), s["meanmv"], 1e-7)
        if q <= 3:
            same(exact, sn.variance(S, G, nu, D, sn.MVNCDF, rng, True), s["varmv"])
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
    assert "M_.csn does not exist" in message(HEAD + "calib_smoother(datafile='ireland2004_post1980.csv',kalman_algo=5,nobs=9);", tmp_path, replicate_dynare_bugs=True)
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
    """The rows of M_.Skew_e (sorted indices, order of the statements), the accessors, and shocks(overwrite), which keeps the table in Dynare
    (bug skew-overwrite-keeps-skewness)."""
    text = (HEAD + "set_shock_skew_value('eta_r','eta_a','eta_e',0.5); a = get_shock_skew_by_name('eta_e','eta_r','eta_a'); "
            "b = get_shock_skew_by_name('eta_a'); set_shock_skew_value('eta_z',0);\nshocks(overwrite); var eta_a = 1; skew eta_e = 0.1; end;")
    r = run(text, tmp_path, replicate_dynare_bugs=True)
    np.testing.assert_array_equal(np.asarray(r.M_["Skew_e"]), [[1, 1, 1, -.1948], [4, 4, 4, .8128], [1, 2, 4, .5], [2, 2, 2, .1]])
    assert np.asarray(run(text, tmp_path).M_["Skew_e"]).tolist() == [[2, 2, 2, .1]]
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


def test_singular(exact):
    Y, a, P, T, R, z, csn, H = _system(0)
    assert sk.kalman_filter(Y, a, P * 0, T, R * 0 + 1e-9 * np.eye(6)[:, :3], z, csn, H * 0) == (math.inf, None)


def test_gaussian_limit(exact):
    """Without skewness the filter gives the ordinary Kalman filter's likelihood, the smoother its smoothed shocks."""
    from pydyn import kalman
    Y, a, P, T, R, z, csn, H = _system(1)
    Q = np.diag([.5, 1., 2.])
    g = sn.update_specification(Q, np.zeros((0, 4)))
    lik = sk.kalman_filter(Y, a, P, T, R, z, g, H)[0]
    QQ = R @ Q @ R.T
    assert lik == pytest.approx(kalman.kalman_filter(Y, a, T @ P @ T.T + QQ, T, QQ, H, z), rel=1e-6)


# ------------------------------------------------------------------ rulings of 25 December 2026: each corrected and as Dynare
def warned(fn, *a, **k):
    """``(result, ids)``: the ids of the Dynare bugs that ``fn`` warns about, each as often as it is said."""
    getattr(getattr(fn, "__self__", None), "model", DB.Run())._dynare_bug_seen = set()              # a new run
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with DB.run_scope():
            out = fn(*a, **k)
    said = [str(x.message) for x in w if issubclass(x.category, pydyn.DynareBugWarning)]
    return out, [b.id for t in said for b in DB.BUGS.values() if f"#{b.anchor}." in t]


def dynare_warned(text, tmp_path, name="case", **kw):
    """:func:`run`, with the ids."""
    for f in DATA.iterdir():
        if f.suffix in (".inc", ".csv"):
            shutil.copy(f, tmp_path)
    (tmp_path / f"{name}.mod").write_text(text)
    with contextlib.redirect_stdout(io.StringIO()):
        return warned(pydyn.dynare, tmp_path / f"{name}.mod", **kw)


def series(d):
    return np.array([np.asarray(d[k], float).ravel() for k in d])


# --- skew-missing-data
def grid_posterior(Y, rho, sd, skew, c, h, P0, n=2401, top=16.0):
    """``x(t) = rho x(t-1) + e(t)``, ``y(t) = c x(t) + noise``, by integration over a grid of values of x: the log likelihood, the posterior
    means of x(0) .. x(T) and of the shocks.  Nothing of pydyn's filter is used but the parameters of the distribution of e."""
    u = sn.update_specification([[sd ** 2]], [[1, 1, 1, skew]])
    x = np.linspace(-top, top, n)
    d, e = x[1] - x[0], x[:, None] - rho * x
    w, g = math.sqrt(u.Sigma[0, 0]), u.Gamma[0, 0]
    K = 2 * norm.pdf(e, u.mu[0], w) * norm.cdf(g * (e - u.mu[0])) * d
    seen = [np.prod([np.ones(n) if np.isnan(y) else norm.pdf(y, ci * x, math.sqrt(h)) for y, ci in zip(col, c)], axis=0) for col in Y.T]
    fwd, bwd = [norm.pdf(x, 0, math.sqrt(P0))], [np.ones(n)]
    for like in seen:
        fwd.append(like * (K @ fwd[-1]))
    for like in seen[::-1]:
        bwd.insert(0, K.T @ (like * bwd[0]))
    total = fwd[-1].sum() * d
    return (math.log(total), np.array([(x * a * b).sum() * d / total for a, b in zip(fwd, bwd)]),
            np.array([((e * K) * (seen[t] * bwd[t + 1])[:, None] * fwd[t]).sum() * d / total for t in range(len(seen))]))


GAPS = {"complete": [], "one value": [(1, 1)], "a period": [(0, 1), (1, 1)], "first period": [(0, 0), (1, 0)], "last period": [(0, 2), (1, 2)],
        "a series": [(1, 0), (1, 1), (1, 2)], "most": [(0, 0), (1, 0), (0, 1), (0, 2), (1, 2)], "everything": [(i, j) for i in (0, 1) for j in range(3)]}


@pytest.mark.parametrize("gap", GAPS)
def test_missing_data_against_integration(gap, exact):
    """Filter and smoother with skewed shocks and missing data against numerical integration: exact with exact distribution functions
    (mvncdf), to 0.03 with the approximation of Mendell and Elston."""
    Y = np.random.default_rng(3).normal(size=(2, 3)) * 1.3
    for i, j in GAPS[gap]:
        Y[i, j] = np.nan
    for skew in (0.9, -0.7):
        rho, sd, h = 0.8, 1.1, 0.3
        P0 = sd ** 2 / (1 - rho ** 2)
        lik, states, shocks = grid_posterior(Y, rho, sd, skew, (1.0, 0.5), h, P0)
        args = (Y, np.zeros(2), P0 * np.array([[1, .5], [.5, .25]]), np.array([[rho, 0], [.5 * rho, 0]]), np.array([[1.0], [.5]]), np.array([0, 1]),
                sn.update_specification([[sd ** 2]], [[1, 1, 1, skew]]), h * np.eye(2))
        for f, tol in ((sn.MVNCDF, 1e-6), (sn.MENDELL, 0.03)):
            assert -sk.kalman_filter(*args, prune_tol=1e-9, mvnlogcdf=f)[0] == pytest.approx(lik, abs=tol)
            assert -sk.kalman_filter(*args, prune_tol=1e-9, mvnlogcdf=f, transform=True)[0] == pytest.approx(lik, abs=tol)
            a, eps, eta, a0 = sk.kalman_smoother(*args, prune_tol=1e-9, mvnlogcdf=f)
            np.testing.assert_allclose(np.r_[a0[0], a[0]], states, atol=tol)
            np.testing.assert_allclose(a[1], 0.5 * a[0], atol=1e-12)
            np.testing.assert_allclose(eta[0], shocks, atol=tol)
            np.testing.assert_array_equal(np.isnan(eps), np.isnan(Y))
            np.testing.assert_allclose(eps, Y - a, atol=1e-14)


def test_missing_value_integrated_out():
    """A larger system: the likelihood of the complete data integrated over the missing value, and the smoothed values of the complete data
    averaged with it (exact distribution functions; the code for complete data only)."""
    Y, a, P, T, R, z, csn, H = _system(5, n=4, ne=1, smpl=3)
    z, rest = np.array([3, 1]), (a, P, T, R, np.array([3, 1]), csn, H)
    kw = dict(prune_tol=1e-9, mvnlogcdf=sn.MVNCDF)
    M = Y.copy()
    M[1, 1] = np.nan
    sd = 4 * math.sqrt(P[1, 1] + H[1, 1])
    v = np.linspace(-3 * sd, 3 * sd, 161)
    dens, means = [], []
    for value in v:
        W = Y.copy()
        W[1, 1] = value
        dens.append(math.exp(-sk.kalman_filter(W, *rest, **kw)[0]))
        s = sk.kalman_smoother(W, *rest, **kw)
        means.append(np.concatenate([s[0].ravel(), s[2].ravel(), s[3]]))
    dens = np.array(dens) * (v[1] - v[0])
    assert -sk.kalman_filter(M, *rest, **kw)[0] == pytest.approx(math.log(dens.sum()), abs=1e-8)
    s = sk.kalman_smoother(M, *rest, **kw)
    np.testing.assert_allclose(np.concatenate([s[0].ravel(), s[2].ravel(), s[3]]), dens @ np.array(means) / dens.sum(), atol=1e-7)


@pytest.mark.skipif(ck.lib() is None, reason="needs the compiled kernels")
@pytest.mark.parametrize("kw", [{}, {"prune_tol": 0.0}, {"prune_tol": 0.2, "rescale": True}, {"presample": 5}, {"predicted": True}])
def test_kernel_as_python_with_missing_data(kw, exact, monkeypatch):
    for seed in range(4):
        args = _system(seed, pp=2 + seed % 2) if seed % 2 == 0 else _three(seed)
        Y = args[0]
        gaps = np.random.default_rng(seed).random(Y.shape) < 0.3
        gaps[:, [0, 7, 8, -1]] = True
        if seed == 2:
            gaps[1] = True
        Y[gaps] = np.nan
        a = sk.kalman_filter(*args, **kw)
        with monkeypatch.context() as mp:
            mp.setattr(ck, "skewed_filter", lambda *_: None)
            mp.setattr(ck, "mendell_elston", lambda *_: None)
            b = sk.kalman_filter(*args, **kw)
        assert np.isfinite(a[0]) and (a[1][[0, 7, 8, -1]] == 0).all()
        if exact:
            assert a[0] == b[0] and np.array_equal(a[1], b[1])
        else:
            np.testing.assert_allclose(a[1], b[1], rtol=1e-10, atol=1e-10)


def _three(seed):
    Y, a, P, T, R, _, csn, _ = _system(seed, pp=3)
    H = 0.1 * np.eye(3)
    H[0, 2] = H[2, 0] = 0.04
    return Y, a, P, T, R, np.array([4, 1, 3]), csn, H


GAUSS = "\n".join(ln for ln in HEAD.splitlines() if not ln.startswith("skew"))
RUN1 = "estimated_params; OMEGA, 0.15356, 0, 1; end;\n" + CALL.format("")
#: a skewness of zero is estimated: the skewed filter runs, with normal shocks
RUN5 = "estimated_params; OMEGA, 0.15356, 0, 1; skew eta_r, 0; end;\n" + CALL.format(",kalman_algo=5")


@pytest.fixture(scope="module")
def gauss_models(tmp_path_factory):
    """The Ireland model with normal shocks: the models of a run for each algorithm, and 30 observations."""
    t = tmp_path_factory.mktemp("gauss")
    m1, m5 = run(GAUSS + RUN1, t, "one").model, run(GAUSS + RUN5, t, "five").model
    d = np.genfromtxt(DATA / "ireland2004_post1980.csv", delimiter=",", names=True)
    return m1, m5, np.column_stack([d[v] for v in m1.varobs])[:30]


def _gaps(X, which):
    X = X.copy()
    if which == "gaps":
        X[[0, 9, 10, 11, -1]] = np.nan
        X[4, 1] = X[15:20, 2] = np.nan
    elif which == "series":
        X[:, 1] = np.nan
    return X


INITIAL = [{}, {"lik_init": 2}, {"lik_init": 2, "Harvey_scale_factor": 0.0}, {"lik_init": 4}, {"lik_init": 5}]


@pytest.mark.parametrize("init", INITIAL, ids=str)
@pytest.mark.parametrize("which", ["complete", "gaps", "series"])
def test_normal_shocks_as_the_ordinary_filter_and_smoother(which, init, gauss_models):
    """kalman_algo=5 without skewness against kalman_algo=1, for every initial covariance (bug skew-lik-init-double-prediction) and with
    missing data, NaN where the ordinary smoother has NaN.  With lik_init=2 the variance of 10 costs both filters digits (about 1e-8; with the
    explicit inverse of the prediction errors' covariance matrix it was up to 1e-3)."""
    m1, m5, X = gauss_models
    X = _gaps(X, which)
    e1 = pydyn.estimation.Estimation(m1, data=X, nobs=30, kalman_algo=1, riccati_tol=1e-15, **init)
    e5 = pydyn.estimation.Estimation(m5, data=X, nobs=30, kalman_algo=5, **init)
    big = init.get("lik_init") == 2 and "Harvey_scale_factor" not in init
    assert e5.names[0].startswith("skew")
    assert e5.log_likelihood([0.0, 0.15356]) == pytest.approx(e1.log_likelihood([0.15356]), abs=1e-6 if big else 1e-10)
    a, b = (pydyn.smoother.smooth(m1, X, nobs=30, kalman_algo=k, **init) for k in (1, 5))
    for name in ("SmoothedVariables", "SmoothedShocks", "SmoothedMeasurementErrors", "Init_State"):
        x, y = getattr(a, name), getattr(b, name)
        assert list(x) == list(y)
        if name != "Init_State" or init.get("lik_init") != 4:            # (the ordinary smoother takes the covariance of period 1 for period 0's)
            for k in x:
                np.testing.assert_allclose(y[k], x[k], atol=1e-6 if big else 1e-10, err_msg=k)


def test_missing_data_with_measurement_errors(gauss_models, tmp_path):
    """Smoothed measurement errors: NaN for a missing observation, as the ordinary smoother stores them."""
    text = GAUSS.replace("var eta_r;", "var ghat; stderr 0.002; var pihat; stderr 0.001; var rhat; stderr 0.003; var eta_r;")
    assert text != GAUSS
    m, X = run(text + RUN1, tmp_path).model, _gaps(gauss_models[2], "gaps")
    a, b = (pydyn.smoother.smooth(m, X, nobs=30, kalman_algo=k) for k in (1, 5))
    assert len(a.SmoothedMeasurementErrors) == 3
    for k, v in a.SmoothedMeasurementErrors.items():
        assert np.isnan(v).sum() >= 5
        np.testing.assert_allclose(b.SmoothedMeasurementErrors[k], v, atol=1e-12)


MISS = CALL.replace("post1980", "miss")


def test_missing_data_as_dynare_and_corrected(tmp_path):
    """Dynare: the likelihood of normal shocks and a smoother full of NaN (the stored case estmiss, bit for bit in Octave mode).  The warning
    comes once in each run, and also in the corrected mode: pydyn differs from Dynare here on purpose."""
    text = HEAD + EST + MISS.format(",kalman_algo=5,smoother") + "shock_decomposition(nograph,parameter_set=calibration) xhat;\n"
    (d, ids_d), (c, ids_c) = (dynare_warned(text, tmp_path, n, replicate_dynare_bugs=rep) for n, rep in (("asd", True), ("cor", False)))
    assert ids_d.count("skew-missing-data") == 1 and ids_c.count("skew-missing-data") == 1
    assert np.isnan(series(d.oo_["SmoothedShocks"])).all() and np.isfinite(series(c.oo_["SmoothedShocks"])).all()
    assert np.isfinite(np.asarray(c.oo_["shock_decomposition"], float)).all()
    e = [pydyn.estimation.Estimation(r.model, data=str(tmp_path / "ireland2004_miss.csv"), nobs=15, kalman_algo=5) for r in (d, c)]
    ll = [x.log_likelihood(x.x0) for x in e]
    g = pydyn.estimation.Estimation(run(GAUSS + EST.replace("skew eta_r, 0.8128;", "") + MISS.format(""), tmp_path, "g").model,
                                    data=str(tmp_path / "ireland2004_miss.csv"), nobs=15, kalman_algo=1)
    assert ll[0] == pytest.approx(g.log_likelihood([0.021228]), abs=1e-6)
    assert abs(ll[1] - ll[0]) > 0.1
    full = pydyn.estimation.Estimation(c.model, data=str(tmp_path / "ireland2004_post1980.csv"), nobs=15, kalman_algo=5)
    assert abs(ll[1] - full.log_likelihood(full.x0)) < 6                   # one observation less


def test_missing_data_without_skewness_does_not_warn(tmp_path):
    """The likelihood of normal shocks is Dynare's; only the smoother differs."""
    text = GAUSS + "estimated_params; stderr eta_e, 0.021228, 0, 10; end;\n" + MISS.format(",kalman_algo=5")
    assert "skew-missing-data" not in dynare_warned(text, tmp_path)[1]
    r, ids = dynare_warned(text.replace("mode_compute=0", "mode_compute=0,smoother"), tmp_path, "sm")
    assert "skew-missing-data" in ids and np.isfinite(series(r.oo_["SmoothedShocks"])).all()


def test_estimation_with_missing_data(tmp_path):
    """Maximum likelihood, a chain of the sampler and calib_smoother."""
    ml = run(HEAD + EST + MISS.format(",kalman_algo=5,mode_check").replace("mode_compute=0", "mode_compute=8").replace("cova_compute=0", "cova_compute=1"),
             tmp_path, "ml")
    e = pydyn.estimation.Estimation(ml.model, data=str(tmp_path / "ireland2004_miss.csv"), nobs=15, kalman_algo=5)
    best = [float(np.ravel(ml.oo_["mle_mode"][k][n])[0]) for k, n in (("shocks_std", "eta_e"), ("shocks_skew", "eta_r"))]
    assert e.log_likelihood(best) > e.log_likelihood(e.x0)
    prior = "estimated_params; stderr eta_e, 0.02, , , gamma_pdf, 0.02, 0.01; skew eta_r, 0.5, , , normal_pdf, 0, 0.4; end;\n"
    mc = run(HEAD + prior + MISS.format(",kalman_algo=5,mode_compute=5,mh_replic=60,mh_nblocks=1,smoother,mh_jscale=0.5").replace(
        "mode_compute=0,", "").replace("cova_compute=0,", ""), tmp_path, "mc")
    assert np.isfinite(float(np.ravel(mc.oo_["posterior_mean"]["shocks_skew"]["eta_r"])[0]))
    cal, ids = dynare_warned(HEAD + "calib_smoother(datafile='ireland2004_miss.csv',kalman_algo=5,nobs=15);", tmp_path, "cal")
    est = run(HEAD + MISS.format(",kalman_algo=5,smoother"), tmp_path, "est")
    np.testing.assert_allclose(series(cal.oo_["SmoothedShocks"]), series(est.oo_["SmoothedShocks"]), atol=1e-12)
    assert ids.count("skew-missing-data") == 1


# --- skew-lik-init-double-prediction
def test_initial_covariance_predicted_twice(tmp_path):
    """Normal shocks, 20 observations: with replicate_dynare_bugs the numbers of Octave for kalman_algo 1 and 5, else those of kalman_algo 1."""
    octave = [("1", "", 207.442, 207.442), ("2", "", 183.16, 187.18), ("2", "options_.Harvey_scale_factor=0;\n", 149.79, 186.67), ("4", "", 151.90, 186.69)]
    for init, line, ordinary, dynare in octave:
        for algo, rep, value in ((1, True, ordinary), (5, True, dynare), (5, False, ordinary)):
            r, ids = dynare_warned(GAUSS + line + "estimated_params; OMEGA, 0.15356, 0, 1; end;\n" + CALL.format(f",kalman_algo={algo},lik_init={init}").replace(
                "mode_compute=0", "mode_compute=8,optim=('MaxFunEvals',1,'MaxIter',1)").replace("nobs=15", "nobs=20"), tmp_path, replicate_dynare_bugs=rep)
            got = float(np.ravel(r.oo_["posterior"]["optimization"]["log_density"])[0])
            assert got == pytest.approx(value, abs=0.006)
            assert ids.count("skew-lik-init-double-prediction") == (algo == 5 and init != "1")


def test_first_period_keeps_its_skewness():
    """lik_init=4 and a known initial state: the covariance of the first prediction is the one asked for, and its shocks are skewed."""
    Y, _, _, T, R, z, csn, H = _system(1)
    Q = np.diag([sn.variance(*(x[k:k + 1] if x.ndim == 1 else x[k:k + 1, k:k + 1] for x in csn[1:]))[0, 0] for k in range(3)])
    QQ = R @ Q @ R.T
    P = QQ
    for _ in range(500):
        F = P[np.ix_(z, z)] + H
        P = T @ (P - P[:, z] @ np.linalg.solve(F, P[:, z].T)) @ T.T + QQ
    P = (P + P.T) / 2
    P0, predicted = sk.first_prediction(4, P, T, QQ, z, H, 10.0, False)
    assert not predicted and np.linalg.eigvalsh(P0).min() > -1e-12
    np.testing.assert_allclose(T @ P0 @ T.T + QQ, P, atol=1e-12)
    P0, predicted = sk.first_prediction(2, QQ, T, QQ, z, H, 0.0, False)
    assert not predicted and not P0.any()
    P0, predicted = sk.first_prediction(2, 10 * np.eye(6), T, QQ, z, H, 10.0, False)
    assert predicted and np.array_equal(P0, 10 * np.eye(6))
    assert sk.first_prediction(2, 10 * np.eye(6), T, QQ, z, H, 10.0, True)[1] is False


def test_unit_root(tmp_path):
    """lik_init=5 (old diffuse filter for the unit roots only) and the others in a model with a unit root, likelihood and smoother."""
    head = """var x w y; varexo e u; parameters rho; rho=0.7;
model; x=rho*x(-1)+e; w=w(-1)+0.3*x+u; y=w+0.5*x; end; steady_state_model; x=0; w=0; y=0; end;
varobs y x; shocks; var e; stderr 0.8; var u; stderr 0.4; end;\n"""
    d = np.cumsum(np.random.default_rng(0).normal(size=(20, 2)), axis=0) * .4
    np.savetxt(tmp_path / "d.csv", d, delimiter=",", header="y,x", comments="")
    miss = d.copy()
    miss[0] = miss[5, 1] = np.nan
    call = "estimation(datafile='d.csv',mode_compute=0,cova_compute=0,nobs=20,kalman_algo=%d,lik_init=5);"
    m1, m5 = (run(head + "estimated_params; rho,0.7,0,1;" + s + " end; " + call % k, tmp_path, f"u{k}").model for k, s in ((1, ""), (5, " skew e,0;")))
    for data in (d, miss):
        for init in INITIAL[1:]:
            e1 = pydyn.estimation.Estimation(m1, data=data, kalman_algo=1, riccati_tol=1e-15, **init)
            e5 = pydyn.estimation.Estimation(m5, data=data, kalman_algo=5, **init)
            got, ids = warned(e5.log_likelihood, [0.0, 0.7])
            assert got == pytest.approx(e1.log_likelihood([0.7]), abs=1e-10)
            assert "skew-lik-init-double-prediction" in ids
            a, b = (pydyn.smoother.smooth(m1, data, nobs=20, kalman_algo=k, **init) for k in (1, 5))
            np.testing.assert_allclose(series(b.SmoothedShocks), series(a.SmoothedShocks), atol=1e-10)


# --- skew-smoother-rounding
@needs_octave_mode
def test_smoother_does_not_depend_on_rounding(tmp_path):
    """Octave's arithmetic and numpy's give the same smoothed shocks; as Dynare they are far apart."""
    text = (DATA / "eststd.mod").read_text().replace("nobs=20", "nobs=60")
    for rep in (False, True):
        out, ids = zip(*(dynare_warned(text, tmp_path, octave_exact=e, replicate_dynare_bugs=rep) for e in (True, False)))
        gap = np.abs(series(out[0].oo_["SmoothedShocks"]) - series(out[1].oo_["SmoothedShocks"])).max()
        assert gap > 1e-6 if rep else gap < 1e-9
        assert all(i.count("skew-smoother-rounding") == 1 for i in ids)


# --- skew-mvncdf-columns, skew-mvncdf-scaling
def test_mvncdf_filter():
    """skewed_kalman_mvnlogcdf = 'mvncdf' gives nearly the likelihood of the approximation; as Dynare every draw is rejected."""
    args = _system(2, smpl=6)
    prev = rl.set_exact(False)
    try:
        a = sk.kalman_filter(*args, prune_tol=0.15)[0]
        b, ids = warned(sk.kalman_filter, *args, prune_tol=0.15, mvnlogcdf=sn.MVNCDF, rng=OctaveRandom(0))
        assert b[0] == pytest.approx(a, abs=0.05) and a != b[0]
        assert ids.count("skew-mvncdf-columns") == 1
        for kernel in (ck.skewed_filter, lambda *_: None):
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(ck, "skewed_filter", kernel)
                c, ids = warned(sk.kalman_filter, *args, prune_tol=0.15, mvnlogcdf=sn.MVNCDF, replicate=True)
            assert c == (math.inf, None) and ids == ["skew-mvncdf-columns"]
    finally:
        rl.set_exact(prev)


def test_mvncdf_scaling():
    """Right probabilities in three and four dimensions; the package gives 0.165 and 0.912."""
    prev = rl.set_exact(False)
    try:
        S3, S4 = 0.5 * np.eye(3) + 0.5, np.eye(4) + 1e-12 * (1 - np.eye(4))
        phi4 = (0.5 * math.erfc(-1 / math.sqrt(2))) ** 4
        for rep, three, four in ((True, 0.164975, 0.912), (False, 0.25, phi4)):
            p, ids = warned(sn.mvncdf, np.zeros(3), np.zeros(3), S3, replicate=rep)
            assert p == pytest.approx(three, abs=1e-6) and ids == ["skew-mvncdf-scaling"]
            assert sn.mvncdf(np.ones(4), np.zeros(4), S4, OctaveRandom(0), rep) == pytest.approx(four, abs=1e-3)
        assert not warned(sn.mvncdf, np.zeros(2), np.zeros(2), np.eye(2))[1]
    finally:
        rl.set_exact(prev)


def test_mvncdf_in_matlab_lines(tmp_path):
    """csn_mean of three equal variables given that three normal ones are positive: the flag of the run reaches the functions."""
    line = "m = csn_mean([0;0;0], eye(3), eye(3), [0;0;0], eye(3), 'mvncdf');\n"
    (d, i), (c, j) = (dynare_warned(HEAD + line, tmp_path, n, replicate_dynare_bugs=rep) for n, rep in (("asd", True), ("cor", False)))
    d, c = (np.asarray(r.I.base.vars["m"], float).ravel() for r in (d, c))
    np.testing.assert_allclose(c, 1 / math.sqrt(math.pi), atol=1e-6)       # independent: E[x | x + e > 0] = 1/sqrt(pi)
    assert "skew-mvncdf-scaling" in i and "skew-mvncdf-scaling" in j


# --- skew-filter-initial-state
def test_filter_initial_state(tmp_path):
    """With normal shocks kalman_algo 5 and 1 give the same likelihood."""
    text = (GAUSS + "\nfilter_initial_state; rhat(0)=0.01; yhat(0)=0.02; end;\nestimated_params; OMEGA, 0.15356, 0, 1; end;\n"
            "estimation(datafile='ireland2004_post1980.csv',mode_compute=0,nobs=20,cova_compute=0,consider_all_endogenous);")
    lik = {}
    for rep in (True, False):
        r = run(text, tmp_path, replicate_dynare_bugs=rep)
        for algo in (1, 5):
            e = pydyn.estimation.Estimation(r.model, data=str(tmp_path / "ireland2004_post1980.csv"), nobs=20, kalman_algo=algo)
            lik[rep, algo], ids = warned(e.log_likelihood, [0.15356])
            assert ("skew-filter-initial-state" in ids) == (algo == 5)
    assert abs(lik[True, 5] - lik[True, 1]) > 1
    assert lik[False, 5] == pytest.approx(lik[False, 1], abs=1e-5)


# --- skew-calib-smoother-stale
def test_calib_smoother_skewness(tmp_path):
    """calib_smoother uses the skewness of the calibration, as estimation without parameters does; Dynare that of an earlier command (stops
    without one: test_other_refusals)."""
    calib = "calib_smoother(datafile='ireland2004_post1980.csv',kalman_algo=5,nobs=15);\n"
    first = "stoch_simul(order=1,irf=0,periods=120,nomoments,noprint) xhat;\n"
    change = "set_shock_skew_value('eta_r',-0.5);\n"
    want = series(run(HEAD + change + CALL.format(",kalman_algo=5,smoother"), tmp_path, "want").oo_["SmoothedShocks"])
    old = series(run(HEAD + calib, tmp_path, "old").oo_["SmoothedShocks"])
    new, ids = dynare_warned(HEAD + first + change + calib, tmp_path, "new")
    np.testing.assert_allclose(series(new.oo_["SmoothedShocks"]), want, atol=1e-12)
    assert ids.count("skew-calib-smoother-stale") == 1
    asd, ids = dynare_warned(HEAD + first + change + calib, tmp_path, "asd", replicate_dynare_bugs=True)
    assert ids.count("skew-calib-smoother-stale") == 1
    np.testing.assert_allclose(series(asd.oo_["SmoothedShocks"]), old, atol=5e-2)       # (skew-smoother-rounding)
    assert np.abs(want - old).max() > 0.1
    assert "skew-calib-smoother-stale" not in dynare_warned(HEAD + first + calib, tmp_path, "same")[1]


# --- skew-overwrite-keeps-skewness
def test_shocks_overwrite(tmp_path):
    """The simulation after shocks(overwrite) is that of a file with the second block only; no warning when every coefficient is replaced."""
    over = "shocks(overwrite); var eta_a = 1; var eta_e = 2; %s end;\n"
    sim = "stoch_simul(order=1,irf=0,periods=120,nomoments,noprint) xhat;\n"
    c, ids = dynare_warned(HEAD + over % "" + sim, tmp_path)
    assert np.asarray(c.M_["Skew_e"]).size == 0 and ids.count("skew-overwrite-keeps-skewness") == 1
    alone = run(GAUSS + over % "" + sim, tmp_path, "alone")
    np.testing.assert_array_equal(np.asarray(c.oo_["endo_simul"], float), np.asarray(alone.oo_["endo_simul"], float))
    d, ids = dynare_warned(HEAD + over % "" + sim, tmp_path, "asd", replicate_dynare_bugs=True)
    assert np.asarray(d.M_["Skew_e"]).tolist() == [[1, 1, 1, -.1948], [2, 2, 2, -.2140], [3, 3, 3, -.9950], [4, 4, 4, .8128]]
    assert ids.count("skew-overwrite-keeps-skewness") == 1
    assert np.abs(np.asarray(d.oo_["endo_simul"], float) - np.asarray(c.oo_["endo_simul"], float)).max() > 1e-6
    ids = dynare_warned(HEAD + over % "skew eta_a = 0.1; skew eta_r = 0.2; skew eta_e = 0.1; skew eta_z = 0;", tmp_path, "all")[1]
    assert "skew-overwrite-keeps-skewness" not in ids


def test_large_initial_variance_and_small_shocks():
    """lik_init=2: the arbitrary variance of 10 does not make the skewness of small shocks count as rounding.  The same model and data in units a
    hundred thousand times smaller give the same states, once the initial state is forgotten."""
    Y, a, _, T, R, _, csn, H = _system(3, n=4, ne=2)
    Q = np.diag([sn.variance(csn.Sigma[k:k + 1, k:k + 1], csn.Gamma[k:k + 1, k:k + 1], csn.nu[k:k + 1], np.eye(1))[0, 0] for k in range(2)])
    out = []
    for c in (1.0, 1e-5):
        small = sn.CSN(csn.mu * c, csn.Sigma * c ** 2, csn.Gamma / c, csn.nu, csn.Delta)
        out.append(sk.kalman_smoother(Y * c, a, 10 * np.eye(4), T, R, np.array([3, 1]), small, H * c ** 2, Q=Q * c ** 2)[0][:, 8:] / c)
    np.testing.assert_allclose(out[1], out[0], atol=2e-3)


# --- default mode: the filter and the smoother from the joint moments (_ckernels/csn_ss.c, skewed_kalman._filter_moments, _smoother_moments)
def _many_variables(seed, n=14, ne=4, smpl=60, skewed=4):
    """More variables than states and shocks (a singular variance), persistent: skewness dimensions stay for a long time."""
    rng = np.random.default_rng(seed)
    A = np.diag([.97, .9, .6]) + 0.02 * rng.normal(size=(3, 3))
    G, D = rng.normal(size=(n - 3, 3)), rng.normal(size=(n, ne))
    T = np.zeros((n, n))
    T[:, :3] = np.vstack([A, G @ A])
    R = np.vstack([D[:3], G @ D[:3] + D[3:]])
    sd = rng.uniform(.3, 1.5, ne)
    csn = sn.update_specification(np.diag(sd ** 2), [[i + 1, i + 1, i + 1, s] for i, s in enumerate(rng.uniform(.4, .95, skewed) * rng.choice([-1, 1], skewed))])
    P = np.zeros((n, n))
    for _ in range(600):
        P = T @ P @ T.T + R @ np.diag(sd ** 2) @ R.T
    return rng.normal(size=(3, smpl)) * 2, np.zeros(n), (P + P.T) / 2, T, R, np.array([9, 4, 12]), csn, 0.05 * np.eye(3)


@pytest.fixture()
def default_mode():
    prev = rl.set_exact(False)
    yield
    rl.set_exact(prev)


@pytest.mark.skipif(ck.lib() is None, reason="needs the compiled kernels")
@pytest.mark.parametrize("kw", [{}, {"prune_tol": 0.0}, {"prune_tol": 0.1, "rescale": True}, {"predicted": True}, {"skewed": 2}, {"missing": True}])
def test_state_kernel_as_dense_moments(kw, default_mode, monkeypatch):
    """The structured kernel against the dense numpy calculation, on models whose variance matrix is singular."""
    kw = dict(kw)
    skewed, missing = kw.pop("skewed", 4), kw.pop("missing", False)
    for seed in range(3):
        args = _many_variables(seed, skewed=skewed)
        if missing:
            gaps = np.random.default_rng(seed).random(args[0].shape) < 0.3
            gaps[:, [0, 20]] = True
            args[0][gaps] = np.nan
        a = sk.kalman_filter(*args, **kw)
        with monkeypatch.context() as mp:
            mp.setattr(ck, "skewed_filter", lambda *_: None)
            b = sk.kalman_filter(*args, **kw)
        assert np.isfinite(a[0])
        np.testing.assert_allclose(a[1], b[1], rtol=1e-9, atol=1e-9)


def test_large_initial_variance(default_mode, monkeypatch):
    """lik_init=2 with a variance of 1e4, skewed shocks: a change in the last place of the data moves the results by little, compiled and in numpy, and the
    smoothed first state is the prediction plus P times the smoothed quantity behind the first shocks."""
    Y, a, _, T, R, z, csn, H = _many_variables(1)
    P, Q = 1e4 * np.eye(len(a)), np.diag([sn.variance(*(x[k:k + 1] if x.ndim == 1 else x[k:k + 1, k:k + 1] for x in csn[1:]))[0, 0] for k in range(4)])
    base = sk.kalman_filter(Y, a, P, T, R, z, csn, H * 1e-4, predicted=True)[1]
    with monkeypatch.context() as mp:
        mp.setattr(ck, "skewed_filter", lambda *_: None)
        np.testing.assert_allclose(sk.kalman_filter(Y, a, P, T, R, z, csn, H * 1e-4, predicted=True)[1], base, atol=1e-6)
    x, _, eta, x0 = sk.kalman_smoother(Y, a, P, T, R, z, csn, H * 1e-4, Q=Q)
    rho = (x[:, 0] - T @ a) / 1e4
    np.testing.assert_allclose(eta[:, 0], Q @ R.T @ rho, atol=1e-12)
    np.testing.assert_allclose(x0, a + P @ T.T @ rho, atol=1e-8)


def test_state_kernel_is_stable(default_mode):
    """A change of the inputs by one unit in the last place does not grow over the sample (it did with the pseudo-inverse of Dynare's formulas)."""
    Y, a, P, T, R, z, csn, H = _many_variables(1, smpl=150)
    rng = np.random.default_rng(0)
    base = sk.kalman_filter(Y, a, P, T, R, z, csn, H)[1]
    for _ in range(3):
        U = T * (1 + 1.1e-16 * rng.choice([-1, 0, 1], size=T.shape))
        np.testing.assert_allclose(sk.kalman_filter(Y, a, P, U, R, z, csn, H)[1], base, atol=1e-10, rtol=0)


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("tol", [0.0, 0.01, 0.2])
def test_smoother_from_moments(tol, missing, default_mode, monkeypatch):
    """The same expectations as with the formulas of csn_mean and the closed skew normal's parameters, on well-conditioned models."""
    for seed in range(3):
        Y, a, P, T, R, z, csn, H = _system(seed, smpl=25)
        if missing:
            Y[np.random.default_rng(seed).random(Y.shape) < 0.3] = np.nan
        for kw in ({}, {"Q": np.diag(np.diag(csn.Sigma))}):
            A = sk.kalman_smoother(Y, a, P, T, R, z, csn, H, prune_tol=tol, **kw)
            with monkeypatch.context() as mp:
                mp.setenv("PYDYN_REGROUP", "0")
                B = sk.kalman_smoother(Y, a, P, T, R, z, csn, H, prune_tol=tol, **kw)
            for x, y in zip(A, B):
                np.testing.assert_allclose(x, y, atol=1e-8)


@pytest.mark.skipif(ck.lib() is None, reason="needs the compiled kernels")
def test_gradient_through_the_states(default_mode, monkeypatch):
    """The gradient of the distribution function for variables whose covariances go through the states, against the dense calculation."""
    seen, orig = [], ck.csn_gradient_groups

    def both(*args):
        out, C, keep = orig(*args), args[5], np.flatnonzero(args[6])
        v = np.zeros(len(args[6]))
        v[keep] = sn.gradient_ratio(C[np.ix_(keep, keep)], -args[4].ravel()[keep])
        np.testing.assert_allclose(out, v, atol=1e-11 * np.abs(v).max(), rtol=0)
        seen.append(len(keep))
        return out
    monkeypatch.setattr(ck, "csn_gradient_groups", both)
    for seed in range(3):
        for args in (_system(seed, smpl=30), _many_variables(seed, smpl=30)):
            sk.kalman_smoother(*args)
    assert len(seen) > 10


@pytest.mark.skipif(ck.lib() is None, reason="needs the compiled kernels")
def test_smoother_with_many_dimensions(default_mode):
    """1200 dimensions: the distribution function is below the smallest double, its logarithm is not."""
    out = sk.kalman_smoother(*_many_variables(2, smpl=300), prune_tol=1e-6)
    assert all(np.isfinite(x).all() for x in out)


@pytest.mark.parametrize("exact", [False, True])
def test_singular_inverse_is_a_registered_bug(exact):
    """skew-filter-singular-inverse: corrected in both modes, Dynare's formulas on request; no word where the matrix is regular."""
    prev = rl.set_exact(exact)
    try:
        for f in (sk.kalman_filter, sk.kalman_smoother):
            args = _many_variables(1, smpl=40)
            with pytest.warns(DB.DynareBugWarning, match="skew-filter-singular-inverse"):
                new = f(*args)
            with pytest.warns(DB.DynareBugWarning, match="skew-filter-singular-inverse") as w:
                old = f(*args, replicate=True)
            assert any("REPRODUCING" in str(i.message) for i in w)
            assert not np.array_equal(new[0], old[0])
            np.testing.assert_allclose(new[0], old[0], rtol=1e-2, atol=1e-2)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                f(*_system(0, smpl=25))
            assert not any("skew-filter-singular-inverse" in str(i.message) for i in w)
    finally:
        rl.set_exact(prev)
