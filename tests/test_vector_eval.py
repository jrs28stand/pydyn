# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Evaluating the dynamic model for many periods at once (``Model.values_batch``, ``dynamic_*_batch``) gives, bit for bit, what the
period-by-period evaluation gives -- in the default arithmetic and in Octave mode -- and so do the tree problems of the stochastic
extended path built on it."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
import pydyn.extended_path_stoch as S

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "reference" / "oo"

SUPPORTED = """
var a b c d; varexo e;
parameters p q r;
p = 0.5; q = 2; r = 0.3;
model;
a = p*a(-1) + log(b) + e + (a > c)*0.1 + normcdf(b) - normpdf(c, 0, 1.1) + sign(c-1.2);
b = exp(c)^q + sqrt(d) + max(a, 0.2) - min(c, 1) + abs(c(-1))^p;
c = (b/d)^(1/3) + exp(a(+1) - c(-1)) + c(+1)^q*r + b^(-q) + tanh(c)*r + exp(d)^(1/3);
d = a^2 + b^3 + c^p + log(1 + d(-1)^2) + atan(c);
end;
shocks; var e; stderr 1; end;
steady_state_model;
a = 1; b = 1; c = 1; d = 1;
end;
"""



def _model(tmp_path, text, name):
    (tmp_path / f"{name}.mod").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.Model(pydyn.run_preprocessor(tmp_path / f"{name}.mod"))


def _same(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True) and np.array_equal(np.signbit(a), np.signbit(b))


@pytest.mark.parametrize("octave", [False, True])
@pytest.mark.parametrize("vector", [True, False])
def test_batch_is_the_scalar_evaluation(tmp_path, vector, octave):
    m = _model(tmp_path, SUPPORTED, "m")
    if not vector:                                 # a model with external functions has no batch form
        m._ext_names = ["f"]
    n, B = m.n_endo, 300
    rng = np.random.default_rng(3)
    Y = rng.uniform(0.7, 1.3, (B, 3 * n))
    Y[::7, 2] = -1.0                               # a negative base / log argument: the batch falls back to period by period
    X = rng.normal(0, 0.05, (B, m.n_exo))
    ss = np.ones(n)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fn in ("dynamic_resid", "dynamic_jac"):
            one = np.array([m._values(fn, Y[b], X[b], m.params, ss) for b in range(B)])
            for k in range(2):                         # twice: after a fallback the batch form is still tried
                assert _same(m.values_batch(fn, Y, X, m.params, ss), one)
        assert _same(m.dynamic_resid_batch(Y, X, m.params, ss), [m.dynamic_resid(Y[b], X[b], m.params, ss) for b in range(B)])
        assert _same(m.dynamic_jac_batch(Y, X, m.params, ss), [m.dynamic_jac(Y[b], X[b], m.params, ss) for b in range(B)])
        good = np.ones(B, bool)
        good[::7] = False
        assert _same(m.values_batch("dynamic_jac", Y[good], X[good], m.params, ss),
                     [m._values("dynamic_jac", Y[b], X[b], m.params, ss) for b in np.flatnonzero(good)])
    assert bool(m._vector_fns()) is vector
    if vector:
        assert m._vok > 0                              # the periods without a domain error did go through the batch form


def test_elementwise_functions_are_the_c_library_ones():
    from pydyn.expr import FAST_NAMESPACE, VNAMESPACE, VArr
    rng = np.random.default_rng(0)
    a = rng.uniform(0.2, 3.0, 20000)
    v = a.view(VArr)
    assert _same(VNAMESPACE["exp"](v), [FAST_NAMESPACE["exp"](x) for x in a.tolist()])
    assert _same(VNAMESPACE["log"](v), [FAST_NAMESPACE["log"](x) for x in a.tolist()])
    for p in (2, 0.5, -1.3, 1 / 3, 7.0):
        assert _same(v ** p, [x ** p for x in a.tolist()])
        if p > 0:
            assert _same(p ** v, [p ** x for x in a.tolist()])
    assert _same(v ** v[::-1], [x ** y for x, y in zip(a.tolist(), a[::-1].tolist())])
    for p in (0.0, 0.3, 1.0, 2.5):
        assert _same(VNAMESPACE["get_power_deriv"](v, p, 1), [FAST_NAMESPACE["get_power_deriv"](x, p, 1) for x in a.tolist()])
    z = np.array([0.0, 1e-13, -1e-13, 1e-9, 2.0])
    assert _same(VNAMESPACE["get_power_deriv"](z.view(VArr), 0.0, 1), [FAST_NAMESPACE["get_power_deriv"](x, 0.0, 1) for x in z.tolist()])
    b = rng.permutation(a)
    nan = np.array([np.nan, 1.0, 2.0, np.nan])
    for f in ("max", "min"):
        assert _same(VNAMESPACE[f](v, b.view(VArr)), [FAST_NAMESPACE[f](x, y) for x, y in zip(a.tolist(), b.tolist())])
        assert _same(VNAMESPACE[f](nan.view(VArr), 1.5), [FAST_NAMESPACE[f](x, 1.5) for x in nan.tolist()])
        assert _same(VNAMESPACE[f](1.5, nan.view(VArr)), [FAST_NAMESPACE[f](1.5, x) for x in nan.tolist()])
    for bad in (lambda: VNAMESPACE["log"](np.array([1.0, -1.0]).view(VArr)), lambda: np.array([0.0, 2.0]).view(VArr) ** -1.0,
                lambda: np.array([-8.0, 2.0]).view(VArr) ** 0.5, lambda: VNAMESPACE["exp"](np.array([1.0, 1e4]).view(VArr))):
        with pytest.raises((ArithmeticError, ValueError)):
            bad()


@pytest.fixture(autouse=True)
def _one_order(monkeypatch):
    """The equality of the bits holds without the regrouped paths of the default mode; the tests of those set the variable themselves."""
    monkeypatch.setenv("PYDYN_REGROUP", "0")


@pytest.mark.parametrize("case", ["ep_sep2", "ep_sep3"])
def test_index_lists_of_the_tree(ep_runs, case, monkeypatch):
    """The tree problem through ``_Plan`` (index lists, numpy's exp/log/pow, terms in another order) against ``problem``: residuals and
    Jacobian to rounding at every evaluation of the runs, the simulated paths to the solver's accuracy."""
    a = ep_runs(case, True, False)
    monkeypatch.setenv("PYDYN_REGROUP", "1")
    real, seen = S.Tree._parts, []

    def checked(self, y, endo_simul, x, want_res, want_jac):
        r, A = real(self, y, endo_simul, x, want_res, want_jac)
        r0, A0 = self.problem(y, endo_simul, x, want_res, want_jac)
        assert self.plan is not None
        if want_res:
            size = np.abs(y).max() + 1.0
            assert np.abs(r - r0).max() <= 1e-13 * size
        if want_jac:
            assert abs(A - A0).max() <= 1e-13 * abs(A0).max()
            assert np.abs(A - A0).sum(axis=0).max() <= 1e-12 * abs(A0).max()
        seen.append((type(self).__name__, self.hybrid is not None))
        return r, A
    monkeypatch.setattr(S.Tree, "_parts", checked)
    b = ep_runs(case, True, False)
    assert {k for k, _ in seen} == ({"Tree1"} if case == "ep_sep2" else {"Tree", "Tree1"}) and (True in {h for _, h in seen})
    x, z = np.asarray(a.oo_["endo_simul"], float), np.asarray(b.oo_["endo_simul"], float)
    assert np.abs(x - z).max() <= 1e-10 * np.abs(x).max()


def test_numpy_loops(tmp_path, monkeypatch):
    """The batch evaluation with numpy's loops: last-bit differences only, the same fall-back, and the flag does not outlive the call."""
    from pydyn import expr
    m = _model(tmp_path, SUPPORTED, "loops")
    rng, ss = np.random.RandomState(0), np.ones(m.n_endo)
    Y, X = rng.uniform(0.5, 1.5, (50, 3 * m.n_endo)), rng.uniform(-0.1, 0.1, (50, m.n_exo))
    for fn in (m.dynamic_resid_batch, m.dynamic_jac_values_batch):
        a = fn(Y, X, m.params, ss)
        monkeypatch.setenv("PYDYN_REGROUP", "1")
        b = fn(Y, X, m.params, ss)
        monkeypatch.setenv("PYDYN_REGROUP", "0")
        assert np.abs(a - b).max() <= 1e-14 * np.abs(a).max() and not expr.NUMPY_LOOPS
    Y[3, 2] = -1.0                                           # outside the domain: period by period
    a = m.dynamic_resid_batch(Y, X, m.params, ss)
    monkeypatch.setenv("PYDYN_REGROUP", "1")
    b = m.dynamic_resid_batch(Y, X, m.params, ss)
    assert np.array_equal(np.isnan(a), np.isnan(b)) and not expr.NUMPY_LOOPS


@pytest.fixture
def ep_runs(tmp_path_factory):
    def run(case, batch, octave):
        d = tmp_path_factory.mktemp(f"vec_{case}_{int(batch)}_{int(octave)}")
        shutil.copy(REF / f"{case}.mod", d / f"{case}.mod")
        shutil.copy(REF / "fsdat_simul.m", d / "fsdat_simul.m")
        old = S.BATCH
        S.BATCH = batch
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return pydyn.dynare(d / f"{case}.mod", octave_exact=octave)
        finally:
            S.BATCH = old
    return run


@pytest.mark.parametrize("octave", [False, True])
@pytest.mark.parametrize("case", ["ep_sep2", "ep_sep3"])
def test_tree_problems_batch_equal_scalar(ep_runs, case, octave, monkeypatch):
    """The tree problems (full and sparse tree, orders 0-2, the quadratures, the hybrid correction) evaluated period by period and
    all at once leave exactly the same oo_.endo_simul (the Newton iterations are the same bit for bit)."""
    calls = []
    for name in ("_batch_head", "_tail"):
        monkeypatch.setattr(S, name, (lambda f: lambda *a, **k: calls.append(f.__name__) or f(*a, **k))(getattr(S, name)))
    a = ep_runs(case, False, octave)
    assert not calls
    b = ep_runs(case, True, octave)
    assert "_batch_head" in calls and "_tail" in calls
    oa, ob = a.oo_, b.oo_
    for key in ("endo_simul", "exo_simul"):
        assert _same(oa[key], ob[key]), key
    assert _same(oa["extended_path"]["status"], ob["extended_path"]["status"])


def _csc_same(A, B):
    return A.shape == B.shape and all(getattr(A, k).dtype == getattr(B, k).dtype and np.array_equal(getattr(A, k), getattr(B, k), equal_nan=True)
                                      for k in ("data", "indices", "indptr"))


@pytest.mark.parametrize("case", ["ep_sep2", "ep_sep3"])
def test_residuals_and_jacobian_apart_equal_the_whole(ep_runs, case, monkeypatch):
    """The residuals alone, the Jacobian alone and the reused sparse structure are the ones of a whole evaluation made afresh."""
    seen = []
    for cls in (S.Tree, S.Tree1):
        def checked(self, y, endo, x, want_res=True, want_jac=True, _f=cls.__dict__["problem"]):
            r, A = _f(self, y, endo, x, want_res, want_jac)
            kept, self.assembly = self.assembly, S._Assembly()
            r0, A0 = _f(self, y, endo, x)
            self.assembly = kept
            assert not want_res or r.tobytes() == r0.tobytes()
            assert (A is None) is not want_jac and (A is None or _csc_same(A, A0))
            seen.append((want_res, want_jac))
            return r, A
        monkeypatch.setattr(cls, "problem", checked)
    ep_runs(case, True, False)
    assert {(True, False), (False, True)} <= set(seen)


def test_assembly_of_triplets():
    from scipy import sparse
    rng = np.random.default_rng(3)
    a = S._Assembly()

    def build(v, r, c):
        return sparse.coo_matrix((v, (r, c)), shape=(9, 9)).tocsc()
    for trial in range(60):
        if trial % 5 == 0:
            k = rng.choice(81, 30, replace=trial % 10 == 0)           # with and without two entries at one place
        v = rng.normal(size=30) * 10.0 ** rng.integers(-9, 9, 30)
        v[rng.integers(0, 30)] = rng.choice([0.0, np.nan, 1.0])
        assert _csc_same(a(v, k // 9, k % 9, 0, build), build(v, k // 9, k % 9))


def test_power_derivative_with_one_exponent():
    from pydyn.expr import FAST_NAMESPACE, VNAMESPACE, VArr
    x = np.concatenate([np.linspace(0.1, 3, 40), [1e-13, -1e-13, 0.0]])
    for p in (0.0, 1e-13, 0.36, 1.0, 1.0 + 1e-13, 2.0, -0.7, 3.0):
        for z in (x[:40], x[:20], x[:5], x[:42]):
            try:
                want = [FAST_NAMESPACE["get_power_deriv"](v, p, 1) for v in z.tolist()]
            except (ArithmeticError, ValueError, TypeError):
                continue
            if any(isinstance(w, complex) for w in want):
                continue
            assert _same(VNAMESPACE["get_power_deriv"](z.view(VArr), p, 1), want)
