"""``_ckernels/occbin.c`` (pydyn.occbin_kernel) against the Python code it replaces: OccBin's solver, the piecewise Kalman filter and the
inversion filter.

* ``PYDYN_REGROUP=0`` (and Octave mode): the same bits, regimes, iterations, diagnostics and errors, on random simulations with every
  option of the solver and at random parameters of the filters, gaps in the data and failures included.
* default mode: other last digits.  Two regime histories can then differ where the old code itself decides by the last digit
  (``test_occbin_estimation.test_pkf_regime_difference_rbc_point2``); the likelihood must agree in any case, and be as close to a filter in
  extended precision as the old one.
"""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import occbin_kernel as ok
from pydyn.occbin import Occbin, OccbinError
from pydyn.occbin_estimation import OccbinEstimation

REF = Path(__file__).resolve().parent.parent / "reference"
pytestmark = pytest.mark.skipif(ok._library() is None, reason="no compiled kernels")


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    d, out = tmp_path_factory.mktemp("occ_kernel"), {}
    for name in ("occest_nkm", "occest_rbc", "obc_zlb2", "occ_rbc_cyc", "occ_borrcon"):
        shutil.copy(REF / f"{name}.mod", d)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[name] = pydyn.Model(pydyn.run_preprocessor(d / f"{name}.mod"))
    return out


@pytest.fixture
def mode(monkeypatch):
    def use(kernel, regroup):
        monkeypatch.setenv("PYDYN_OCCBIN_KERNEL", str(int(kernel)))
        monkeypatch.setenv("PYDYN_REGROUP", str(int(regroup)))
    return use


def _options(rng, ob, known):
    kw = dict(periods=int(rng.choice([3, 40])), check_ahead_periods=int(rng.choice([200, 30, 12])), maxit=int(rng.choice([30, 30, 1, 5])))
    if rng.random() < .2:
        kw["curb_retrench"] = True
    if rng.random() < .4:
        kw.update(periodic_solution=True, periodic_solution_threshold=int(rng.choice([1, 3])), periodic_solution_strict=bool(rng.random() < .5))
    if rng.random() < .15:
        kw.update(reset_regime_in_new_period=True, reset_check_ahead_periods_in_new_period=bool(rng.random() < .5))
    if rng.random() < .15:
        kw["max_check_ahead_periods"] = max(kw["check_ahead_periods"], int(rng.choice([12, 60])))
    if rng.random() < .5:
        kw["init"] = rng.standard_normal(ob.n) * rng.choice([.01, .05])
    if known and rng.random() < .3:
        kw["init_regime"] = [known[rng.integers(len(known))] for _ in range(rng.integers(1, 4))]
    if rng.random() < .1:
        kw["init_binding_indicator"] = rng.random((int(rng.integers(1, 8)), ob.k)) < .5
    return kw


def _simulate(ob, *args, **kw):
    ob.__dict__.pop("_occ_cores", None)
    try:
        return ob.simulate(*args, **kw), None
    except OccbinError as err:
        return None, (type(err), str(err), err.error_flag, err.period)


@pytest.mark.parametrize("name", ["occest_nkm", "occest_rbc", "obc_zlb2", "occ_rbc_cyc", "occ_borrcon"])
def test_simulation(models, mode, name):
    m = models[name]
    mode(True, True)
    ob, rng = Occbin(m), np.random.default_rng(5)
    assert ok.core(ob) is not None
    sd = np.sqrt(np.diag(np.array(m.Sigma_e, float)))
    sd = np.where(sd > 1e-9, sd, .01)
    known, binding, failed = [], 0, 0
    for _ in range(120):
        S = int(rng.choice([1, 3, 20]))
        shocks = rng.standard_normal((S, m.n_exo)) * sd * rng.choice([1, 3, 8, 20])
        shocks[rng.random(S) < rng.choice([0, .5])] = 0
        kw = _options(rng, ob, known)
        mode(False, False)
        a, ea = _simulate(ob, shocks, **kw)
        mode(True, False)
        b, eb = _simulate(ob, shocks, **kw)
        mode(True, True)
        c, ec = _simulate(ob, shocks, **kw)
        assert ea == eb == ec
        if ea:
            failed += 1
            continue
        for f in ("piecewise", "linear", "shocks", "ys"):
            assert np.array_equal(getattr(a, f), getattr(b, f)), f
            assert np.abs(getattr(a, f) - getattr(c, f)).max() <= 1e-11 * max(1, np.abs(getattr(a, f)).max()), f
        for r in (b, c):
            assert a.regime_history == r.regime_history and a.iterations == r.iterations and a.periodic == r.periodic and a.exo_pos == r.exo_pos
        assert len(a.ss) == len(b.ss) and all(np.array_equal(x, y) for p, q in zip(a.ss, b.ss) for x, y in zip(p, q))
        assert all(np.allclose(x, y, rtol=1e-9, atol=1e-10) for p, q in zip(a.ss, c.ss) for x, y in zip(p, q))
        for p, q in zip(a.diagnostics, b.diagnostics):
            assert p["selected"] == q["selected"]
            for f in ("max_err", "violates", "n_viol"):
                assert np.array_equal(p[f], q[f], equal_nan=True) and p[f].dtype == q[f].dtype
        got = [g for g in a.regime_history if any(any(r) for r, _ in g)]
        known += got[:2]
        binding += bool(got)
    assert binding > 15 and failed > 0


def test_conditions_that_the_kernel_does_not_take(models, mode):
    """A condition with a function of a variable, and one without a comparison: the Python code runs."""
    m = models["obc_zlb2"]
    old = [dict(c) for c in m.occbin_constraints]
    mode(True, True)
    try:
        lhs = old[0]["bind"].split("<")[0].split(">")[0].strip(" =")
        m.occbin_constraints[0]["bind"] = old[0]["bind"].replace(lhs, f"log(exp({lhs}))", 1)
        assert ok._programs(m) is None and ok.core(Occbin(m)) is None
    finally:
        m.occbin_constraints[:] = old
    assert ok._programs(m) is not None


def _estimation(m, name, gaps, **kw):
    r = loadmat(REF / f"{name}_lik.mat", squeeze_me=True)
    data = np.atleast_2d(r["data"].T).T.copy()
    if gaps:
        rng = np.random.default_rng(2)
        data[rng.random(data.shape) < .15] = np.nan
        data[50:53] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = OccbinEstimation(m, data={v: data[:, j] for j, v in enumerate(m.varobs)}, nobs=len(data), first_obs=1, **kw)
    X = np.atleast_2d(r["X"])
    return e, (X if X.shape[0] == e.n else X.T)[:, 0]


PKF = ("a0", "a1", "aK", "P0", "P1", "TT", "RR", "CC", "v", "lik", "ainit", "Pinit")
IVF = ("filtered_errs", "resids", "Emat", "stateval", "lik")


@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("kind", ["pkf", "ivf"])
@pytest.mark.parametrize("name,n", [("occest_nkm", 14), ("occest_rbc", 6)])
def test_filters(models, mode, name, n, kind, gaps):
    e, x0 = _estimation(models[name], name, gaps, **(dict(occbin={"likelihood_inversion_filter": True}) if kind == "ivf" else {}))
    rng = np.random.default_rng(11)
    finite = 0
    fields, hist = (PKF, "regimes") if kind == "pkf" else (IVF, "regime_history")
    for i in range(n):
        x = x0 * (1 + (.03 if i % 2 else .25) * rng.standard_normal(x0.size))
        got = []
        for args in ((False, False), (True, False), (True, True)):
            mode(*args)
            e.last_result = None
            got.append((e.log_posterior(x), e.last_result, e.last_info))
        (a, ra, ia), (b, rb, ib), (c, rc, ic) = got
        assert (a == b or (np.isnan(a) and np.isnan(b))) and ia == ib
        assert np.isfinite(a) == np.isfinite(c)
        if not np.isfinite(a):
            assert ia == ic
            continue
        finite += 1
        for f in fields:
            assert np.array_equal(getattr(ra, f), getattr(rb, f), equal_nan=True), f
        assert getattr(ra, hist) == getattr(rb, hist)
        assert abs(a - c) < (1e-8 if i % 2 else 1e-3)            # (far from the mode the filter itself loses digits: next test)
    assert finite >= n // 2


def test_rescaled_forecast_errors(models, mode):
    e, x0 = _estimation(models["occest_nkm"], "occest_nkm", True, rescale_prediction_error_covariance=True)
    rng = np.random.default_rng(3)
    for _ in range(5):
        x = x0 * (1 + .04 * rng.standard_normal(x0.size))
        got = []
        for args in ((False, False), (True, False), (True, True)):
            mode(*args)
            got.append((e.log_posterior(x), e.last_result))
        assert got[0][0] == got[1][0] and np.array_equal(got[0][1].lik, got[1][1].lik)
        assert abs(got[0][0] - got[2][0]) < 1e-7


def test_filter_options(models, mode):
    """Options that the kernel leaves to Python, and those that it takes."""
    e, x0 = _estimation(models["occest_nkm"], "occest_nkm", False)
    base = dict(e.occbin_options)
    for change in ({"filter.use_relaxation": True}, {"likelihood.max_number_of_iterations": 1}, {"filter.periodic_solution": False},
                   {"likelihood.brute_force_regime_guess": False, "likelihood.brute_force_extra_regime_guess": False},
                   {"likelihood.number_of_initial_periods_with_extra_regime_guess": 3}, {"likelihood.first_period_occbin_update": 5},
                   {"likelihood.maxit": 3}, {"likelihood.periodic_solution": True}, {"likelihood.IF_likelihood": True},
                   {"likelihood.curb_retrench": True}, {"likelihood.max_check_ahead_periods": 200}, {"likelihood.check_ahead_periods": 8}):
        e.occbin_options = dict(base, **change)
        got = []
        for args in ((False, False), (True, False), (True, True)):
            mode(*args)
            got.append((e.log_posterior(x0), e.last_info))
        assert got[0] == got[1], change
        assert got[2][0] == pytest.approx(got[0][0], rel=1e-10) or got[0] == got[2], change


# ---------------------------------------------------------------------------------------------- accuracy
def _solve(A, B):
    """Gauss-Jordan elimination with pivoting in extended precision: (A \\ B, |det A|)."""
    n, det = len(A), np.longdouble(1)
    W = np.column_stack([A, B]).astype(np.longdouble)
    for j in range(n):
        p = j + int(np.argmax(np.abs(W[j:, j])))
        W[[j, p]] = W[[p, j]]
        det *= abs(W[j, j])
        W[j] /= W[j, j]
        for i in range(n):
            if i != j and W[i, j] != 0:
                W[i] -= W[i, j] * W[j]
    return W[:, n:], det


def _reference(e, res):
    """The period densities of the Kalman filter with the regimes of ``res``, in extended precision."""
    ob, ctx = res.occbin, res.context
    n, r, L = ob.n, ctx.r, lambda a: np.asarray(a, np.longdouble)
    memo = {(): (L(ob.P), L(ob.Q), L(np.zeros(n)))}

    def rule(codes):
        if codes not in memo:
            T, _, c = rule(codes[1:])
            C, B, A, J, D = [L(a) for a in ob.regime_matrices(tuple(bool(codes[0] >> j & 1) for j in range(ob.k)))]
            s = _solve(-(B + A @ T), np.column_stack([C, J, A @ c + D]))[0]
            memo[codes] = s[:, :n], s[:, n:-1], s[:, -1]
        return memo[codes]

    a, P, Q, H, Y = [L(x) for x in (res.ainit, res.Pinit, ctx.Q, ctx.H, e._observations(ob))]
    z, out = np.argmax(ctx.Z != 0, axis=1), []
    for t, reg in enumerate(res.regimes):
        codes = [0] * (max(s[-1] for _, s in reg) - 1)
        for j, (g, s) in enumerate(reg):
            for i in range(len(g) - 1):
                for h in range(s[i] - 1, s[i + 1] - 1):
                    codes[h] |= g[i] << j
        T, R, C = rule(tuple(codes))
        T, R, C = T[np.ix_(r, r)], R[r], C[r]
        a = T @ a + C
        P = T @ P @ T.T + R @ Q @ R.T
        v, F = Y[:, t] - a[z], P[np.ix_(z, z)] + H
        X, det = _solve(F, np.column_stack([v, P[z]]))
        out.append((np.log(det) + v @ X[:, 0] + len(z) * np.log(2 * np.longdouble(np.pi))) / 2)
        a, P = a + P[:, z] @ X[:, 0], P - P[:, z] @ X[:, 1:]
    return np.array(out, float)


def test_accuracy_of_the_piecewise_kalman_filter(models, mode):
    """Errors of the old and the new order of the sums against the filter in extended precision: of the same size, and at the parameters
    where they are large they are large in both."""
    e, x0 = _estimation(models["occest_nkm"], "occest_nkm", False)
    rng, old, new = np.random.default_rng(1), [], []
    for i in range(12):
        x = x0 * (1 + (.03 if i % 2 else .15) * rng.standard_normal(x0.size))
        res = []
        for g in (False, True):
            mode(True, g)
            e.last_result = None
            e.log_posterior(x)
            res.append(e.last_result)
        if res[0] is None or res[0].regimes != res[1].regimes:
            continue
        q = _reference(e, res[0])
        d = [np.abs(r.lik - q) for r in res]
        one = (d[0] < 1e-2) & (d[1] < 1e-2)                    # (the engine adds up two solutions in the other periods)
        assert one.mean() > .9
        old.append(d[0][one].max())
        new.append(d[1][one].max())
    assert len(old) >= 6
    assert np.median(new) <= 3 * np.median(old) and max(new) <= 30 * max(old)
    assert np.exp(np.mean(np.log(new))) <= 2 * np.exp(np.mean(np.log(old)))


@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("name", ["occest_nkm", "occest_rbc"])
def test_smoother(models, mode, name, gaps):
    e, x0 = _estimation(models[name], name, gaps)
    rng, done = np.random.default_rng(3), 0
    for i in range(4):
        x = x0 * (1 + (.03 if i % 2 else .1) * rng.standard_normal(x0.size))
        got = []
        for args in ((False, False), (True, False), (True, True)):
            mode(*args)
            try:
                s = e.occbin_smoother(x)
                got.append({**s.__dict__, **{f"dr.{k}": v for k, v in s.dr.items()}})
            except Exception as err:  # noqa: BLE001 - compared below
                got.append(repr(err))
        a, b, c = got
        if isinstance(a, str):
            assert a == b == c
            continue
        done += 1
        for k in a:
            if k != "dr":
                assert np.array_equal(a[k], b[k], equal_nan=True) if isinstance(a[k], np.ndarray) else a[k] == b[k], k
        assert (a["error_flag"], a["warning_flag"]) == (c["error_flag"], c["warning_flag"])
        for k in ("smoothed", "shocks", "updated", "filtered", "piecewise"):
            np.testing.assert_allclose(a[k], c[k], atol=1e-7 * np.abs(a[k]).max(), err_msg=k)
    assert done >= 2
