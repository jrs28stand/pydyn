# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""pydyn.reflapack (Octave's operators on the reference BLAS/LAPACK) against Octave 8.4 itself, bit for bit.

tests/data/reflapack_octave.mat is written by Octave 8.4 (the generator is in docs/WRONGS_NOTES.md, round 6): products,
``\\``, rcond, inv, chol, qr, schur, ordschur, ordeig, Dynare's mjdgges and lyapunov_symm, log/exp/gammaln/gamma and
weibull_specification.  tests/data/fs2000_octave_likelihood.mat holds the stages of one dsge_likelihood call of Dynare 7.2
(fs2000, loglinear): the dynamic Jacobian, dyn_first_order_solver's ghx/ghu, the Kalman filter inputs and the densities."""
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from pydyn import kalman, reflapack as rl
from pydyn import refblas
from pydyn.perturbation import dr_ordering, solve_first_order_octave
from pydyn.priors import weibull_specification
from pydyn import _ckernel

DATA = Path(__file__).parent / "data"
pytestmark = [pytest.mark.skipif(not rl.available(), reason="no reference BLAS/LAPACK (Octave's) on this system"), pytest.mark.octave_exact]


@pytest.fixture(scope="module")
def O():
    return loadmat(DATA / "reflapack_octave.mat", squeeze_me=False)


def eq(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def test_products(O):
    A, B, C, v, r = O["A"], O["B"], O["C"], O["v"], O["r"]
    assert eq(rl.mtimes(A, B), O["AB"])
    assert eq(rl.mtimes(A, C, ta=True), O["AtC"])
    assert eq(rl.mtimes(A, O["Bt"], tb=True), O["ABt"])
    assert eq(rl.mtimes(A, A, tb=True, same=True), O["AAt"])
    assert eq(rl.mtimes(A, v), O["Av"])
    assert eq(rl.mtimes(r, A), O["rA"])
    assert eq(rl.mtimes(A, B), refblas.gemm(A, B))          # the reference BLAS sums in order, from zero


def test_mldivide_rcond_inv_chol(O):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rl.OctaveSingularWarning)
        for M, x in (("F", "xF"), ("U", "xU"), ("L", "xL"), ("P", "xP")):
            assert eq(rl.mldivide(O[M], O["b6"]), O[x]), M
        assert eq(rl.mldivide(O["U"], O["b6"], trans=True, typ="upper"), O["xUt"])
        # near-singular: Octave warns and keeps the LU solution (no least-squares fallback while the pivots are non-zero)
        assert eq(rl.mldivide(O["N"], O["b3"]), O["xN"])
    assert rl.matrix_type(O["U"]) == "upper" and rl.matrix_type(O["L"]) == "lower" and rl.matrix_type(O["P"]) == "hermitian"
    assert rl.rcond(O["F"]) == O["rcF"][0, 0] and rl.rcond(O["P"]) == O["rcP"][0, 0] and rl.rcond(O["U"]) == O["rcU"][0, 0]
    assert eq(rl.inv(O["F"]), O["iF"]) and eq(rl.inv(O["P"]), O["iP"])
    R, p = rl.chol(O["P"])
    assert p == 0 and eq(R, O["cholP"])


def test_qr_schur_ordschur_ordeig_mjdgges(O):
    assert eq(rl.qr_q(O["Jq"]), O["Q"])
    U, T = rl.schur(O["M"])
    assert eq(U, O["Us"]) and eq(T, O["Ts"])
    lam = rl.ordeig(T)
    assert eq(lam.real, np.real(O["eM"]).ravel()) and eq(lam.imag, np.imag(O["eM"]).ravel())
    Uo, To = rl.ordschur(U, T, O["sel"].ravel() != 0)
    assert eq(Uo, O["Uo"]) and eq(To, O["To"])
    ss, tt, w, sdim, ev, info = rl.mjdgges(O["E"], O["D"], 1 + 1e-6, 1e-6)
    assert info == 0 and sdim == int(O["sdim"][0, 0])
    assert eq(ss, O["ss"]) and eq(tt, O["tt"]) and eq(w, O["w"])


@pytest.mark.parametrize("case", [1, 2])
def test_lyapunov_symm(O, case, monkeypatch):
    """Stationary with complex pairs (case 1), and with a unit root moved first by ordschur (case 2); the compiled back
    substitution and the Python one give Octave's bits."""
    T, QQ, P = O[f"T{case}"], O[f"QQ{case}"], O[f"P{case}"]
    assert eq(kalman.lyapunov_symm_octave(T, QQ, 1 - 1e-6, 1e-15), P)
    monkeypatch.setattr(_ckernel, "lyap_loop", lambda *a: None)
    assert eq(kalman.lyapunov_symm_octave(T, QQ, 1 - 1e-6, 1e-15), P)


def test_elementary_functions(O):
    xs = O["xs"].ravel()
    assert eq(rl.log(xs), O["logx"].ravel())
    assert eq(rl.exp(-xs / 10), O["expx"].ravel())
    assert eq([rl.lgamma(v) for v in xs], O["gammalnx"].ravel())
    assert eq([rl.tgamma(v) for v in xs[:6]], O["gammax"].ravel())
    assert weibull_specification(1.4, 0.5 ** 2, 0.0) == (O["wshape"][0, 0], O["wscale"][0, 0])
    assert weibull_specification(0.8, 0.3 ** 2, 0.1) == (O["wshape2"][0, 0], O["wscale2"][0, 0])


def test_fs2000_likelihood_stages_match_octave():
    """One call of Dynare's dsge_likelihood: dyn_first_order_solver from the same Jacobian, then R*Q*R', lyapunov_symm and
    the Kalman filter's per-period densities, all equal to Octave's bits."""
    d = loadmat(DATA / "fs2000_octave_likelihood.mat")
    n = int(d["nendo"][0, 0])
    J, lli = d["g1"], d["lli"].astype(int)
    G, H, _ = solve_first_order_octave(J[:, :n], J[:, n:2 * n], J[:, 2 * n:3 * n], J[:, 3 * n:], lli,
                                       float(d["qz_criterium"][0, 0]), float(d["qz_zero_threshold"][0, 0]))
    ov, sv, _ = dr_ordering(lli)
    assert eq(G[np.ix_(ov, sv)], d["ghx"]) and eq(H[ov], d["ghu"])
    T, R, Q = d["T"], d["R"], d["Q"]
    QQ = rl.mtimes(rl.mtimes(R, Q), R.T)
    assert eq(QQ, d["QQ"])
    P = kalman.lyapunov_symm_octave(T, QQ, float(d["qz_criterium"][0, 0]), 1e-15)
    assert eq(P, d["P"])
    z = d["Z"].ravel().astype(int) - 1
    LIK, lik = kalman.kalman_filter(d["Y"], d["a"].ravel(), P, T, QQ, d["H"] * np.eye(len(z)), z,
                                    kalman_tol=float(d["kalman_tol"][0, 0]), riccati_tol=float(d["riccati_tol"][0, 0]),
                                    return_lik=True)
    assert eq(lik, d["likk"].ravel())
    s = 0.0
    for v in d["likk"].ravel():
        s = s + v
    assert LIK == s


def test_lapack_blas_binding_check():
    """The self-check that liblapack's own BLAS is the reference one: passes here, and is discriminating (OpenBLAS differs);
    a failing check makes the module unavailable with a warning."""
    import hashlib
    from scipy.linalg import lapack as sl
    assert rl._lapack_uses_reference_blas()
    L, info = sl.dpotrf(rl._potrf_matrix(), lower=1)
    assert info == 0 and hashlib.sha256(np.tril(L).tobytes()).hexdigest() != rl._POTRF_DIGEST


def test_lapack_blas_binding_failure_falls_back(monkeypatch):
    saved = rl._LIBS
    monkeypatch.setattr(rl, "_LIBS", None)
    monkeypatch.setattr(rl, "_lapack_uses_reference_blas", lambda: False)
    try:
        with pytest.warns(RuntimeWarning, match="BLAS other than the reference"):
            assert rl.available() is False
    finally:
        rl._LIBS = saved


def test_inverse_above_order_64():
    """LAPACK's blocked algorithms start above order 64: a general and a symmetric matrix of order 70, checked against Octave 8.4's inv by the
    hash of the bytes."""
    import hashlib
    i, j = np.meshgrid(np.arange(70.0), np.arange(70.0), indexing="ij")
    A = np.mod(i * 7919 + j * 104729 + i * j * 31, 1009) / 1009
    S = rl.mtimes(A, A, ta=True, same=True)
    S = (S + S.T) / 2 + np.eye(70)
    digest = [hashlib.sha256(np.asarray(rl.inv(M), order="F").tobytes(order="F")).hexdigest() for M in (A, S)]
    assert digest == ["beb3e47c563065ecf2e74ae5e7554166e2250f50f757e818387aace9192b8544",
                      "ef0b4e3458620ed7ee1737ab60d0dca5c1bfba4171d9ba2538821539ae22af79"]
