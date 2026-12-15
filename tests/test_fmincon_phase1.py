"""fmincon's QP machinery against Octave 8.4 (JDyn r4): qp.m's phase-1 LP through libglpk with glpk.m's parameters, and sqp.m's damped
BFGS update.  Data and Octave scripts in tests/data/{glpk,qp_phase1,sqp_damped}."""
import os

import numpy as np
import pytest
from scipy.io import loadmat

from pydyn import fmincon as fm

D = os.path.join(os.path.dirname(__file__), "data")


def _load(sub):
    return (loadmat(os.path.join(D, sub, "cases.mat")),
            loadmat(os.path.join(D, sub, "octave.mat"), squeeze_me=True, struct_as_record=False)["results"])


def _same(a, b):
    a = np.atleast_1d(np.asarray(a, float)).ravel()
    b = np.atleast_1d(np.asarray(b, float)).ravel()
    return a.shape == b.shape and np.array_equal(a.view(np.uint64), b.view(np.uint64))


pytestmark = pytest.mark.skipif(not fm._libglpk(), reason="libglpk is not available")
GL, GR = _load("glpk")
QC, QR = _load("qp_phase1")
SC, SR = _load("sqp_damped")


@pytest.mark.parametrize("k", range(int(GL["ncases"][0, 0])))
def test_glpk_phase1_lp_is_octaves_glpk(k):
    """The LP of qp.m's phase 1 (box rows with none, one or two bounds, and general rows): the vertex, fmin and status of Octave's glpk."""
    A, b = GL[f"A{k + 1}"], GL[f"b{k + 1}"].ravel()
    m, n = A.shape
    P, fmin, st = fm.glpk_lp(np.r_[np.zeros(n), np.ones(m)], np.hstack([A, np.eye(m)]), b, np.r_[np.full(n, -np.inf), np.zeros(m)])
    ref = GR[k]
    assert _same(P, ref.P) and fmin == ref.fmin and st == ref.status


@pytest.mark.parametrize("k", range(int(QC["ncases"][0, 0])))
def test_qp_infeasible_start_is_octaves(k):
    """qp with an infeasible start (general rows, one-sided boxes): x, info and the iteration count are Octave's qp, bit for bit."""
    x, obj, info, lam, it = fm.qp(QC[f"x0{k + 1}"].ravel(), QC[f"H{k + 1}"], QC[f"q{k + 1}"].ravel(), None, None, QC[f"A{k + 1}"],
                                  QC[f"b{k + 1}"].ravel())
    ref = QR[k]
    assert info == ref.info and it == ref.solveiter and _same(x, ref.x)


def test_one_sided_box_start_is_the_bound_itself():
    """JDyn's finding: with only a lower bound (negative) or only an upper bound (positive) glpk's start is that bound, not 0."""
    Ain = np.array([[1.0, 0.0], [0.0, -1.0]])
    bin_ = np.array([-2.0, -3.0])                  # x1 >= -2, x2 <= 3: the start x0 = (-5, 5) is infeasible
    P = fm._glpk_feasible_start(Ain, bin_, np.array([-5.0, 5.0]), 1e-8)
    assert P[0] == -2.0 and P[1] == 3.0


@pytest.mark.parametrize("k", range(int(SC["ncases"][0, 0])))
def test_sqp_damped_bfgs_update_is_octaves(k):
    """Problems on which theta < 1 (the update is damped): ``r = theta*y + (1-theta)*B*delx`` is ``((1-theta)*B)*delx``; x, obj, info
    and the iteration count equal Octave's sqp bit for bit."""
    q, a, c, x0 = SC[f"q{k + 1}"].ravel(), SC[f"a{k + 1}"].ravel(), float(SC[f"c{k + 1}"][0, 0]), SC[f"x0{k + 1}"].ravel()

    def fo(x):
        return float(np.sum(0.25 * x * x * x * x + 0.5 * q * x * x + a * x) + c * x[0] * x[1])

    def g(x):
        v = x * x * x + q * x + a
        v[0] += c * x[1]
        v[1] += c * x[0]
        return v
    x, obj, info, it, nf, lam = fm.sqp(x0, fo, g, None, None, lambda x: np.array([9.0 - np.sum(x * x)]), lambda x: -2 * x.reshape(1, -1))
    ref = SR[k]
    assert _same(x, ref.x) and obj == ref.obj and info == ref.info and it == ref.iter
