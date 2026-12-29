"""``pydyn.enkf_kernel`` and the parts of ``_ckernels/obc.c`` and ``occbin.c`` for larger models (default mode) against the Python code: random models with a
bound (one or two constraints, linear and with second-order terms, 3 to 11 observed series, gaps, no measurement error), members without a solution, errors."""
import os
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import _ckernel as _ck
from pydyn import enkf as en
from pydyn import enkf_estimation as ee
from pydyn import enkf_kernel as ek
from pydyn import obc_kernel as ok
from pydyn import obc_pf
from pydyn import reflapack as rl
from pydyn.obc_ho import HigherOrderNews
from pydyn.obc_irf import Engine
from pydyn.occbin import Occbin
from pydyn.occbin_estimation import OccbinEstimation

pytestmark = pytest.mark.skipif(_ck.lib() is None, reason="no compiled kernels")


def text(seed, extra, two=False, curved=False, relax="rn > -0.004", bind="rn <= -0.004", rate=True):
    """A small New Keynesian model with a bound, ``extra`` further states with random coefficients (each one observed), and at will a second bound."""
    g = np.random.default_rng(seed)
    X = range(extra)
    v = " ".join(f"x{i}" for i in X)
    q = " + 0.3*y*x0 - 0.4*p^2" if curved else ""
    s = f"var y p r rn {v} {'z zn' if two else ''}; varexo ey ep er {' '.join(f'e{i}' for i in X)}; parameters k fp; k = 0.1; fp = 1.5;\nmodel;\n"
    s += f"y = 0.6*y(+1) + 0.35*y(-1) - (r - p(+1)) + ey{q};\np = 0.7*p(+1) + 0.25*p(-1) + k*y + ep{q};\nrn = 0.7*rn(-1) + 0.3*(fp*p + 0.125*y) + er;\n"
    s += "[name='a', relax='ELB'] r = rn;\n[name='a', bind='ELB'] r = -0.004;\n"
    for i in X:
        a, b, c, d = g.uniform(.1, .95), g.uniform(-.5, .5), g.uniform(-.3, .3), g.uniform(-.3, .3)
        s += f"x{i} = {a:.3f}*x{i}(-1) + {b:.3f}*y + {c:.3f}*r + {d:.3f}*x{max(i - 1, 0)}(-1)*{int(i > 0)} + e{i}{' + 0.2*x%d^2' % i if curved and i % 2 else ''};\n"
    if two:
        s += "zn = 0.5*zn(-1) + 0.4*x0 - 0.2*y;\n[name='b', relax='CAP'] z = zn;\n[name='b', bind='CAP'] z = 0.03;\n"
    s += f"end;\noccbin_constraints; name 'ELB'; bind {bind}; {'relax ' + relax + ';' if relax else ''}\n"
    s += "name 'CAP'; bind zn > 0.03; relax zn <= 0.03;\n" if two else ""
    s += "end;\nsteady_state_model;\n" + "".join(f"{x} = 0;\n" for x in f"y p r rn {v} {'z zn' if two else ''}".split()) + "end;\n"
    s += "shocks; var ey; stderr 0.02; var ep; stderr 0.006; var er; stderr 0.003;" + "".join(f" var e{i}; stderr 0.01;" for i in X) + " end;\n"
    return s + f"varobs y p {'r' if rate else ''} {v};\nestimated_params; k, normal_pdf, 0.1, 0.02; fp, normal_pdf, 1.5, 0.1; end;\n"


@pytest.fixture(scope="module")
def make(tmp_path_factory):
    kept = {}

    def get(T=40, me=1e-4, gaps=True, filt="enkf", given=None, **options):
        spec = dict(seed=1, extra=2)
        spec.update({k: options.pop(k) for k in ("seed", "extra", "two", "curved", "relax", "bind", "rate") if k in options})
        key = tuple(sorted(spec.items()))
        if key not in kept:
            d = tmp_path_factory.mktemp("enkf_kernel")
            (d / "m.mod").write_text(text(**spec))
            kept[key] = pydyn.Model(pydyn.run_preprocessor(d / "m.mod", extra_args=("output=third",)))
        m = kept[key]
        g = np.random.default_rng(spec["seed"] + 100)
        n = 3 + spec["extra"]
        Y = np.zeros((T + 1, n))
        for t in range(1, T + 1):
            Y[t] = .8 * Y[t - 1] + np.r_[.025, .008, .008, np.full(n - 3, .015)] * g.standard_normal(n)
        Y = Y[1:]
        Y[T // 3:2 * T // 3, 0] -= .05
        Y[T // 3:2 * T // 3, 2] = -.004 + 1e-5 * g.standard_normal(2 * T // 3 - T // 3)
        Y[:, 2] = np.maximum(Y[:, 2], -.004)
        if given:                                             # (inversion filter) from the model; no series tells the rate shock at the bound
            u = g.standard_normal((T, m.n_exo)) * np.sqrt(np.diag(m.Sigma_e)) + np.eye(m.n_exo)[0] * np.where(np.arange(T) % 20 < 6, -.03, 0.0)[:, None]
            Y = Occbin(m).simulate(u, periods=T).piecewise[:, [m.endo_names.index(v) for v in m.varobs]]
            Y[Y[:, 2] <= -.004 + 1e-9, 2] = np.nan
            assert np.isnan(Y).sum() > 5
        if gaps:
            Y[g.random(Y.shape) < .1] = np.nan
            Y[T // 2] = np.nan
        if not spec.get("rate", True):
            Y, n = np.delete(Y, 2, axis=1), n - 1
        data = {v: Y[:, j] for j, v in enumerate(m.varobs)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if filt:
                options.update(obc_filter=filt, obc_method="news")
            e = OccbinEstimation(m, data=data, nobs=T, first_obs=1, occbin=given, **options)
        cov = e.covariances
        e.covariances = lambda theta: (cov(theta)[0], me * np.diag(1 + np.arange(n) % 3.0))
        return e
    return get


THETA = np.array([.1, 1.5])


def both(monkeypatch, run, switch="PYDYN_OBC_KERNEL", off="0"):
    """``run()`` with the kernels and with the Python code; an error counts as a result."""
    out = []
    for on in (True, False):
        with monkeypatch.context() as mp, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if not on:
                mp.setenv(switch, off)
            try:
                out.append(run())
            except Exception as exc:                                              # noqa: BLE001
                out.append(f"{type(exc).__name__}: {exc}")
    return out


def compiled(monkeypatch):
    """Counts the filters that the kernel has run to the end."""
    n, real = [], ek.run

    def run(*a):
        got = real(*a)
        if os.environ.get("PYDYN_OBC_KERNEL") != "0":
            n.append(got is not None)
        return got
    monkeypatch.setattr(ek, "run", run)
    return n


CASES = [dict(obc_formulation="lcp"), dict(obc_formulation="regime"), dict(obc_order=2, curved=True), dict(obc_order=2, curved=True, obc_formulation="regime", extra=4, seed=3),
         dict(two=True, seed=2), dict(two=True, curved=True, obc_order=2, seed=4, obc_formulation="regime"), dict(extra=8, seed=5, obc_formulation="regime"),
         dict(extra=8, seed=6, obc_enkf_orthogonal=False), dict(me=0.0, rate=False), dict(obc_formulation="regime", relax=None), dict(obc_enkf_members=20),
         dict(obc_formulation="regime", bind="2*rn + 0.004 <= rn", relax="rn/2 > -0.002"), dict(obc_formulation="regime", bind="abs(rn - 1) >= 1.004", relax="rn > -0.004")]


@pytest.mark.parametrize("case", CASES, ids=[str(i) for i in range(len(CASES))])
def test_filter(make, monkeypatch, case):
    """Likelihood, forecast and filtered means, binding shares, failures; the lean run gives the likelihood of the complete one bit for bit."""
    e = make(**{"obc_enkf_members": 150, **case})
    n = compiled(monkeypatch)
    for th in (THETA, THETA * [1.3, .9], THETA * [.5, 1.1]):
        new, old = both(monkeypatch, lambda: ee.run(e, th))
        assert isinstance(new, str) == isinstance(old, str), (new, old)
        if isinstance(new, str):
            assert new == old
            continue
        tol = 1e-9 if case.get("me") != 0.0 else 1e-6
        np.testing.assert_allclose(new.lik, old.lik, atol=tol * max(1, np.abs(old.lik).max()))
        for k in ("predicted", "filtered"):
            np.testing.assert_allclose(getattr(new, k), getattr(old, k), atol=tol)
        np.testing.assert_allclose(new.binding_share, old.binding_share, atol=1e-12)
        assert new.failed_periods == old.failed_periods and new.last_error == old.last_error and new.near_singular == old.near_singular
        assert new.min_eig == pytest.approx(old.min_eig, rel=1e-6) and new.max_mahalanobis == pytest.approx(old.max_mahalanobis, rel=1e-6)
        assert old.binding_share.max() > .3                                       # the bound matters
        lean = ee.run(e, th, means=False)
        assert lean.LIK == new.LIK and type(lean) is en._Lean
        np.testing.assert_array_equal(lean.filtered, new.filtered)
    assert n and all(n)


def test_smoother(make, monkeypatch):
    e = make(obc_order=2, curved=True, obc_enkf_members=100)
    n = compiled(monkeypatch)
    new, old = both(monkeypatch, lambda: e.smoother(THETA))
    assert n == [True]
    for k in ("smoothed", "shocks", "updated", "filtered", "smoothed_std"):
        np.testing.assert_allclose(getattr(new, k), getattr(old, k), atol=1e-8)


def _state(e):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tr, Y, H, Q, _ob = ee.occbin_problem(e, THETA)
    X = tr.initial(en.Draws(en.settings(dict(members=300), "")))
    U = np.sqrt(np.diag(Q))[:, None] * np.random.default_rng(3).standard_normal((tr.n_exo, 300))
    return tr, X, U


@pytest.mark.parametrize("case", CASES[:6], ids=[str(i) for i in range(6)])
def test_one_period(make, monkeypatch, case):
    """``EngineTransition.step``: state, binding constraints, and the members without a solution, some of them settled by the complete search."""
    tr, X, U = _state(make(**case))
    tr.max_failed = 300
    U[0] *= 3
    U[1] -= .04

    def run():
        Xn, failed = tr.step(X, U)
        return Xn, np.zeros(300, bool) if failed is None else failed, np.array(tr.binding), tr.last_error if failed is not None else ""
    assert ek.step(tr, X, U) is not None
    new, old = both(monkeypatch, run)
    np.testing.assert_allclose(new[0], old[0], atol=1e-10)
    np.testing.assert_array_equal(new[1], old[1])
    np.testing.assert_array_equal(new[2], old[2])
    assert new[3] == old[3] and old[2].mean() > .2


REF = Path(__file__).resolve().parent.parent / "reference"


@pytest.mark.parametrize("limit", [0.0, 0.05], ids=["given up", "searched"])
def test_members_without_a_solution(tmp_path, monkeypatch, limit):
    """Smets-Wouters at the bound: guesses that cycle or run over the horizon.  With no time for the integer programme such members are given up at once:
    the complete search agrees, and its message is there when it is read."""
    shutil.copy(REF / "obc_sw_zlb.mod", tmp_path)
    m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "obc_sw_zlb.mod"))
    h = HigherOrderNews(m, order=1, obc_formulation="regime")
    h.rb.milp_time_limit = limit
    tr = en.EngineTransition(Engine(h))
    N = 300 if limit == 0 else 60
    tr.max_failed = N
    g, sd = np.random.default_rng(1), np.sqrt(np.maximum(np.diag(m.Sigma_e), 1e-4))[:, None]
    X = tr.initial(en.Draws(en.settings(dict(members=N), "")))
    lost = 0
    for t in range(4):
        U = 1.5 * sd * g.standard_normal((tr.n_exo, N))

        def run():
            Xn, failed = tr.step(X, U)
            return Xn, np.zeros(N, bool) if failed is None else failed, np.array(tr.binding), tr.last_error
        new, old = both(monkeypatch, run)
        np.testing.assert_allclose(new[0], old[0], atol=1e-8)
        np.testing.assert_array_equal(new[1], old[1])
        np.testing.assert_array_equal(new[2], old[2])
        if limit == 0:
            assert new[3] == old[3]
        lost += int(old[1].sum())
        X = np.where(old[1], 0.0, old[0])
    assert lost > 5


@pytest.mark.parametrize("form", ["regime", "lcp"])
def test_rejected_for_failures(tmp_path, monkeypatch, form):
    shutil.copy(REF / "occest_nkm.mod", tmp_path)
    m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "occest_nkm.mod", extra_args=("output=third",)))
    r = loadmat(REF / "occest_nkm_lik.mat", squeeze_me=True)
    th = (np.atleast_2d(r["X"]) if np.atleast_2d(r["X"]).shape[0] == 9 else np.atleast_2d(r["X"]).T)[:, 0]
    seen = []
    for share in (0.0, 0.05):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            e = OccbinEstimation(m, data={v: r["data"][:, j] for j, v in enumerate(m.varobs)}, nobs=len(r["data"]), first_obs=1, obc_filter="enkf", obc_method="news",
                                 obc_formulation=form, obc_order=2, obc_enkf_max_failures=share, obc_enkf_members=200)
        for f in (1.0, 1.02, 0.97):
            new, old = both(monkeypatch, lambda: ee.run(e, th * f))
            if isinstance(old, str):
                assert new == old
                seen.append(old)
            else:
                assert new.LIK == pytest.approx(old.LIK, rel=1e-9) and new.failed_periods == old.failed_periods and new.last_error == old.last_error
                seen += [str(old.failed_members)] if old.failed_members else []
    assert form == "lcp" or any("failed for more than 0" in x for x in seen) and any(x.isdigit() for x in seen), seen


def test_errors(make, monkeypatch):
    """The same messages: a series without spread, more series than sources of variation."""
    cases = [make(me=0.0, gaps=False, obc_enkf_members=60), make(me=0.0, rate=False, obc_enkf_members=60)]
    cases[1].covariances = lambda theta, c=cases[1].covariances: (c(theta)[0] * np.r_[1, 1, 1, 0, 1], c(theta)[1])
    seen = []
    for e in cases:
        for th in (THETA, THETA * [3, 1], THETA * [4, .8]):
            new, old = both(monkeypatch, lambda: ee.run(e, th).LIK)
            if isinstance(old, str):
                assert [re.sub(r"matrix \S+\)", "", m) for m in (new, old)] == [re.sub(r"matrix \S+\)", "", old)] * 2           # (an eigenvalue that is rounding error)
                seen.append(old)
            else:
                assert new == pytest.approx(old, rel=1e-6)
    assert any("singular" in m or "no spread" in m for m in seen), seen


def test_projection():
    """Draws orthogonal to a random ensemble: well-conditioned, with exact and with nearly exact combinations (every size of the damping)."""
    L = ek.library()
    if L is None:
        pytest.skip("no compiled kernels")
    g = np.random.default_rng(0)
    for m, k, N in ((4, 2, 60), (12, 5, 200), (30, 8, 400), (1, 1, 20)):
        for size in (None, 0.0, 1e-9, 1e-7, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 1e-2, 1e-1):
            A = g.standard_normal((m, m)) @ g.standard_normal((m, N))
            if size is not None and m > 2:
                A[m // 2] = A[0] - 2 * A[1] + size * g.standard_normal(N)
            A -= A.mean(axis=1, keepdims=True)
            z = g.standard_normal((k, N))
            z -= z.mean(axis=1, keepdims=True)
            V = en._basis(A)
            want = z - (z @ V.T) @ V
            want -= (want @ V.T) @ V
            a, got = np.array(A), np.array(z)
            assert L.pydyn_enkf_project(m, k, N, a.ctypes.data, got.ctypes.data) >= 0
            np.testing.assert_allclose(got, want, atol=2e-10, err_msg=str((m, size)))


@pytest.mark.parametrize("case", [dict(extra=8, seed=5, obc_formulation="regime"), dict(extra=7, seed=6, obc_formulation="lcp"),
                                  dict(extra=6, seed=7, obc_order=2, curved=True, obc_formulation="regime"), dict(obc_formulation="regime", relax=None),
                                  dict(obc_formulation="regime", bind="abs(rn - 1) >= 1.004", relax="rn > -0.004")], ids=["11", "10", "9", "no relax", "abs"])
@pytest.mark.parametrize("gaps", [True, False])
def test_particle_filter(make, monkeypatch, case, gaps):
    """More than eight series and shocks used to leave the search to Python."""
    e = make(filt="particle", obc_pf_particles=60, T=24, gaps=gaps, **case)
    used, real = [], ok.Search.__call__
    monkeypatch.setattr(ok.Search, "__call__", lambda self, *a: used.append(1) or real(self, *a))
    new, old = both(monkeypatch, lambda: obc_pf.run(e, THETA))
    assert used and np.isfinite(old.LIK)
    np.testing.assert_allclose(new.lik, old.lik, atol=1e-7 * max(1, np.abs(old.lik).max()))
    np.testing.assert_allclose(new.ess, old.ess, rtol=1e-5)


@pytest.mark.parametrize("exact", [True, False], ids=["octave", "default"])
@pytest.mark.parametrize("extra", [2, 5, 8], ids=["5 series", "8 series", "11 series"])
def test_occbin_filters(make, monkeypatch, exact, extra):
    """The inversion filter and the univariate Kalman filter with eight and more series: the bits of the Python code (numpy adds eight and more
    numbers in another order than fewer)."""
    from pydyn import occbin_kernel
    monkeypatch.setenv("PYDYN_REGROUP", str(int(not exact)))
    for given, options in (({"likelihood.inversion_filter": True}, {}), (None, dict(rescale_prediction_error_covariance=True)), (None, {})):
        e = make(filt=None, extra=extra, seed=extra, me=0.0 if given else 1e-4, gaps=False, given=given)
        e.options.update(options)
        with rl.octave_exact(exact):
            new, old = both(monkeypatch, lambda: e.run_filter(THETA), "PYDYN_OCCBIN_KERNEL")
            assert not isinstance(old, str) and not isinstance(new, str), (new, old)
            if exact:
                assert new.LIK == old.LIK
            assert new.LIK == pytest.approx(old.LIK, rel=1e-11)
            if not given and not options:                                         # the smoother's filter is the univariate one
                new, old = both(monkeypatch, lambda: e.smoother(THETA), "PYDYN_OCCBIN_KERNEL")
                (np.testing.assert_array_equal if exact else np.testing.assert_allclose)(new.smoothed, old.smoothed, **({} if exact else dict(atol=1e-10)))
    assert occbin_kernel._library() is not None
