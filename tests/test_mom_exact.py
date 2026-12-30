"""method_of_moments in Octave mode, bit for bit: the analytic gradient of GMM, the matrix reductions; and the default mode's short cuts."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import matlab as ML
from pydyn import mom as M
from pydyn import reflapack as R

DATA = Path(__file__).parent / "data" / "mom"


def run(tmp_path, case, **kw):
    shutil.copy(DATA / f"{case}.mod", tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(tmp_path / f"{case}.mod"), nograph=True, **kw)


@pytest.mark.skipif(not R.available(), reason="Octave's LAPACK is not available")
def test_first_gradient_of_gmm_is_octaves(tmp_path, monkeypatch):
    """Case g4 (order 2, STEADY_STATE(), a calibrated correlation, penalised estimator, residuals for lsqnonlin): the first evaluation of the
    objective with derivatives, against Dynare's numbers saved from mom.objective_function."""
    from pydyn import pruned_octave as PO
    ref, got = np.load(DATA / "gmm_gradient_octave.npz"), {}
    solution, system, distance = M.MomentsEstimation._solution_derivatives, PO.pruned_system, M.MomentsEstimation._moment_distance

    def rules(self, *a):
        D = solution(self, *a)
        for k in ("dghx", "dghu", "dghxx", "dghxu", "dghuu", "dghs2", "dSigma_e"):
            got.setdefault(k, np.array(D[k]))
        got.setdefault("dYss", np.array(D["dYss"][:, D["n_shock_params"]:]))
        return D

    def pruned(*a, **k):
        r = system(*a, **k)
        if "dE_y" in r:
            got.setdefault("dE_y", r["dE_y"])
            got.setdefault("dVar_y", r["dVar_y"])
            got.setdefault("dVar_yi", np.stack(r["dVar_yi"], axis=2))
        return r

    def objective(self, theta, *a):
        f = distance(self, theta, *a)
        if self.compute_derivs and "x" not in got:
            got.update(x=np.array(theta), df=self._residuals_jacobian, fval=self._residuals, dmoments=self.last["model_moments_params_derivs"])
        return f
    monkeypatch.setattr(M.MomentsEstimation, "_solution_derivatives", rules)
    monkeypatch.setattr(PO, "pruned_system", pruned)
    monkeypatch.setattr(M.MomentsEstimation, "_moment_distance", objective)
    run(tmp_path, "g4", octave_exact=True, replicate_dynare_bugs=True)
    for k in ref.files:
        assert np.array_equal(np.squeeze(ref[k]), np.squeeze(got[k])), k


@pytest.mark.parametrize("case", ["g6d", "g6e"])
def test_dr_option_reaches_the_objective(tmp_path, case):
    """dr=cycle_reduction and dr=logarithmic_reduction were ignored once."""
    from pydyn import reduction
    calls = []
    name = "cycle_reduction" if case == "g6d" else "logarithmic_reduction"
    f = getattr(reduction, name)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(reduction, name, lambda *a, **k: calls.append(1) or f(*a, **k))
        run(tmp_path, case)
    assert len(calls) > 5


def test_rules_kept_for_the_shocks_parameters(tmp_path, monkeypatch):
    """At order 2 a change of the shocks' covariance alone only recomputes ghs2; the numbers are those of a new solution."""
    seen = []
    init = M.MomentsEstimation.__init__
    monkeypatch.setattr(M.MomentsEstimation, "__init__", lambda self, *a, **k: (init(self, *a, **k), seen.append(self))[0])
    run(tmp_path, "g2")
    est = seen[-1]
    x = np.array(est.x0, float)
    y = x.copy()
    y[0] *= 1.1                                           # the standard deviation of ez
    est._rules_kept.clear()
    est.objective(x)
    a = est._solution(y, est.covariances(y)[0])
    assert len(est._rules_kept) == 1                      # one solution for the two points
    est._rules_kept.clear()
    b = est._solution(y, est.covariances(y)[0])
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    for q in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2"):
        assert np.array_equal(a[2][q], b[2][q]), q


def test_second_derivatives_columns():
    """The kept sparsity pattern gives scipy's matrix, with and without zeros among the values."""
    from scipy import sparse
    from pydyn.second_order import _hessian_csc
    rng = np.random.default_rng(1)
    n, nk = 6, 9
    full = [(r, p, q) for r in range(n) for p in range(nk) for q in range(p, nk) if rng.random() < 0.3]
    rows, cols = np.array([t[0] for t in full]), np.array([t[1:] for t in full])
    kk = np.array([7, 2, 5, 0, 8])
    for zero in (False, True, False):
        v = rng.standard_normal(len(rows))
        if zero:
            v[::4] = 0.0
        H = np.zeros((n, nk, nk))
        H[rows, cols[:, 0], cols[:, 1]] = v
        H[rows, cols[:, 1], cols[:, 0]] = v
        want = H[:, kk][:, :, kk].transpose(0, 2, 1).reshape(n, -1)
        got = _hessian_csc(rows, cols, v, n, kk, nk)
        assert (got.data != 0).all()
        assert np.array_equal(sparse.csc_matrix((got.data, got.indices.astype(int), got.indptr.astype(int)), shape=got.shape).toarray(), want)


def test_pages_of_an_array(monkeypatch):
    """Subscripts of three dimensions: the short way (slices) against the general rules."""
    rng = np.random.default_rng(2)
    a = np.asfortranarray(rng.standard_normal((4, 5, 3)))
    mask = np.zeros((5, 1), bool)
    mask[2] = True
    two = np.zeros((5, 1), bool)
    two[[1, 3]] = True
    F = np.float64
    subs = [(ML.COLON, F(2), F(3)), (ML.COLON, mask, F(1)), (F(4), mask, ML.COLON), (F(1), F(1), F(1)), (ML.COLON, two, F(2)),
            (ML.COLON, ML.COLON, F(2)), (ML.COLON, F(5), ML.COLON), (F(2), F(6), F(1)), (ML.COLON, F(1), F(4)), (F(1.5), F(1), F(1))]
    values = [F(3.0), rng.standard_normal((4, 1)), rng.standard_normal((1, 4)), rng.standard_normal((3, 1)), rng.standard_normal((4, 3))]

    def all_of_them():
        out = []
        for s in subs:
            for f in [lambda: ML.index(a, s)] + [lambda v=v: ML.assign_index(a, s, v) for v in values]:
                try:
                    r = np.asarray(f())
                    out.append((r.shape, r.tobytes(order="F")))
                except ML.MatlabError as exc:
                    out.append(str(exc))
        return out
    short = all_of_them()
    monkeypatch.setattr(ML, "_slices", lambda *a: None)
    assert short == all_of_them()


@pytest.mark.skipif(not R.available(), reason="Octave's LAPACK is not available")
def test_both_modes_in_one_process(tmp_path):
    """The kernels of the order-2 solution take the BLAS of the mode: a run in the default mode leaves the Octave mode's numbers alone."""
    for k in "abc":
        (tmp_path / k).mkdir()
    a = run(tmp_path / "a", "g2", octave_exact=True).oo_["mom"]["model_moments"]
    run(tmp_path / "b", "g2")
    c = run(tmp_path / "c", "g2", octave_exact=True).oo_["mom"]["model_moments"]
    assert np.array_equal(a, c)
