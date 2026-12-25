# This file is part of pydyn.
#
# It follows matlab/partial_information/*.m of Dynare 7.2 (Copyright (C) 1993-2009 Christopher Sims, Copyright (C) 2006-2026 Dynare
# Team, GPL-3.0-or-later; written by George Perendia from notes by Joseph Pearlman), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Models solved when agents observe only some variables (Pearlman, Currie and Levine 1986): the numbers.

Ported functions: ``PI_gensys.m``, ``PI_gensys_singularC.m``, ``PI_qzdiv.m``, ``PI_qzswitch.m``, ``disc_riccati_fast.m``, the solver part of
``dr1_PI.m``, ``PCL_Part_info_irf.m`` and ``PCL_Part_info_moments.m``.  The command, the files and the figures are in
:mod:`pydyn.results_pinfo`; see docs/PARTIAL_INFORMATION.md.

The model ``A0 E_t y(t+1) + A1 y(t) = A2 y(t-1) + PSI eps(t)`` is written in the state ``[eps(t); s(t-1); x(t-1); x(t)]`` with
``y(t) = TT1 s(t) + TT2 x(t)``: ``x`` are the ``FL_RANK`` combinations of ``y`` whose expectations matter.  ``nmat`` is the saddle path
``E_t x(t+1) = -nmat z(t)``.  A Kalman filter on the observed variables then gives what agents know.

In Octave mode (:func:`pydyn.reflapack.exact`) every step uses Octave's operations; otherwise numpy and scipy do the same steps, with the
SVD of the reference LAPACK where it is installed (:func:`_reference_svd`)."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import linalg

from . import reflapack as _rl

_EPS = np.finfo(float).eps


class PartialInfoError(ValueError):
    """An ``error()`` of the m-files (the message is Dynare's)."""


# ------------------------------------------------------------------------------------------ operators
def _mt(*mats):
    """``A * B * C ...`` from the left."""
    out = mats[0]
    for b in mats[1:]:
        out = _rl.mtimes(out, b) if _rl.exact() else (out * b if out.size == 1 or b.size == 1 else out @ b)
    return out


def _mtt(A, B):
    """``A * B'`` (``dsyrk`` where both are the same variable, as Octave)."""
    return _rl.mtimes(A, B, tb=True, same=A is B) if _rl.exact() else (A * B.T if A.size == 1 or B.size == 1 else A @ B.T)


def _tmt(A, B):
    """``A' * B``."""
    return _rl.mtimes(A, B, ta=True) if _rl.exact() else (A.T * B if A.size == 1 or B.size == 1 else A.T @ B)


def _inv(A):
    if A.size == 0:
        return np.zeros((0, 0))
    if _rl.exact():
        return _rl.inv(A, warn=False)
    try:
        return np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return np.full(A.shape, np.inf)


def _rdiv(A, B):
    """``A / B`` with ``B`` square."""
    if A.size == 0 or B.size == 0:
        return np.zeros((A.shape[0], B.shape[0]))
    if B.size == 1:
        return A / B
    if _rl.exact():
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(_rl.mldivide(np.array(B.T), np.array(A.T)), float).T
    try:
        return np.linalg.solve(B.T, A.T).T
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(B.T, A.T, rcond=None)[0].T


def _rcond(A):
    if A.size == 0:
        return np.inf
    if _rl.exact():
        return _rl.rcond(A)
    try:
        return 1.0 / (np.linalg.norm(A, 1) * np.linalg.norm(np.linalg.inv(A), 1))
    except (np.linalg.LinAlgError, ZeroDivisionError):
        return 0.0


def _reference_svd():
    """The reference LAPACK also serves the default mode where it is installed: the null space of ``A0`` has no unique basis, and with the
    same routine the matrices of ``oo_.dr.PI_*`` come out in Dynare's."""
    if _rl.exact():
        return True
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _rl.available()


def _svd(A):
    """``[U, S, V] = svd (A)``: ``(U, s, V)``."""
    if A.size == 0:
        return np.eye(A.shape[0]), np.zeros(0), np.eye(A.shape[1])
    U, s, Vt = _rl.svd_full(A) if _reference_svd() else np.linalg.svd(A)
    return U, s, Vt.T


def _rank(A):
    if A.size == 0:
        return 0
    s = _rl.svd_values(A) if _rl.exact() else np.linalg.svd(A, compute_uv=False)
    return int(np.sum(s > max(A.shape) * s[0] * _EPS))


def _null(A):
    """``null.m`` of Octave 8.4."""
    n = A.shape[1]
    if A.size == 0:
        return np.eye(n)
    if A.shape[0] > n:                                                     # svd (A, 0): the economy form only for more rows than columns
        s, Vt = (_rl.svd_econ(A) if _reference_svd() else np.linalg.svd(A, full_matrices=False))[1:]
        V = Vt.T
    else:
        _, s, V = _svd(A)
    r = int(np.sum(s > max(A.shape) * s[0] * _EPS))
    Z = np.array(V[:, r:n])
    Z[np.abs(Z) < _EPS] = 0
    return Z


# ------------------------------------------------------------------------------------------ PI_qzswitch.m, PI_qzdiv.m
def _zgemm(A, B):
    return _rl.zgemm(A, B) if _rl.exact() else A @ B


def _norm_row(v):
    """``sqrt (v*v')`` of a complex vector of two elements."""
    s = 0.0
    for z in v:
        s += z.real * z.real + z.imag * z.imag
    return float(np.sqrt(s))


def _over(v, r):
    return [complex(z.real / r, z.imag / r) for z in v]


def qzswitch(i, A, B, Q, Z):
    """``PI_qzswitch.m`` (``i`` from 0): interchanges the diagonal elements ``i`` and ``i+1`` of the triangular pair, in place."""
    realsmall = np.sqrt(_EPS) * 10
    a, d, b, e = (complex(v) for v in (A[i, i], B[i, i], A[i, i + 1], B[i, i + 1]))
    c, f = complex(A[i + 1, i + 1]), complex(B[i + 1, i + 1])
    eye = np.eye(2, dtype=complex)
    if abs(c) < realsmall and abs(f) < realsmall:
        if abs(a) < realsmall:
            return
        wz = _over([b, -a], _norm_row([b, -a]))
        wz = np.array([[wz[0], wz[1].conjugate()], [wz[1], -wz[0].conjugate()]])
        xy = eye
    elif abs(a) < realsmall and abs(d) < realsmall:
        if abs(c) < realsmall:
            return
        wz = eye
        xy = _over([c, -b], _norm_row([c, -b]))
        xy = np.array([[xy[1].conjugate(), -xy[0].conjugate()], xy])
    else:
        wz = [c * e - f * b, (c * d - f * a).conjugate()]
        xy = [(b * d - e * a).conjugate(), (c * d - f * a).conjugate()]
        n, m = _norm_row(wz), _norm_row(xy)
        if m < _EPS * 100:
            return
        wz, xy = _over(wz, n), _over(xy, m)
        wz = np.array([wz, [-wz[1].conjugate(), wz[0].conjugate()]])
        xy = np.array([xy, [-xy[1].conjugate(), xy[0].conjugate()]])
    k = slice(i, i + 2)
    A[k, :], B[k, :] = _zgemm(xy, A[k, :]), _zgemm(xy, B[k, :])
    A[:, k], B[:, k], Z[:, k] = _zgemm(A[:, k], wz), _zgemm(B[:, k], wz), _zgemm(Z[:, k], wz)
    Q[k, :] = _zgemm(xy, Q[k, :])


def qzdiv(stake, A, B, Q, Z):
    """``PI_qzdiv.m``: moves every pair with ``|B(i,i)/A(i,i)| > stake`` to the lower right corner, in place."""
    n = A.shape[0]
    root = np.abs(np.column_stack([np.diag(A), np.diag(B)]))
    root[:, 0] = root[:, 0] - (root[:, 0] < 1.e-13) * (root[:, 0] + root[:, 1])
    with np.errstate(all="ignore"):
        r = root[:, 1] / root[:, 0]
    for i in range(n - 1, -1, -1):
        m = next((j for j in range(i, -1, -1) if r[j] > stake or r[j] < -.1), None)
        if m is None:
            return
        for k in range(m, i):
            qzswitch(k, A, B, Q, Z)
            r[k], r[k + 1] = r[k + 1], r[k]


# ------------------------------------------------------------------------------------------ PI_gensys.m, PI_gensys_singularC.m
class Solution(NamedTuple):
    """What ``dr1_PI.m`` stores in ``dr``; ``nmat`` is None where the solver stopped (``eu`` then tells why)."""
    G1pi: np.ndarray
    impact: np.ndarray
    nmat: np.ndarray | None
    TT1: np.ndarray
    TT2: np.ndarray
    gev: np.ndarray
    eu: np.ndarray
    FL_RANK: int
    nunstab: int


def _is_singular(C2, invert):
    """``(singular, inv (C2))`` as both functions decide it: ``rcond (C2) < 1e-8``.  ``invert`` (not Dynare): a matrix that ``rank`` finds
    regular is inverted all the same, because :func:`_singular_c`, which goes by ``rank``, would return it unchanged.  It is a flag, or a
    function that gives it, called only for such a matrix."""
    if _rcond(C2) < 1e-8 and not (_rank(C2) == C2.shape[0] and (invert() if callable(invert) else invert)):
        return True, None
    iC = _inv(C2)
    return bool(np.isinf(iC).any()), iC


def _singular_c(C1in, C2in, C3in, C4in, C5in, F1, F2, F3, F4, F5, V01, V02, level, invert):
    """``PI_gensys_singularC.m``: replaces the contemporaneous equations that do not determine ``s(t)`` by their expected lead."""
    level += 1
    if level > 100:
        raise PartialInfoError(" PI_gensys_singularC recurssion exceeeded its maximum of 100 iterations! ")
    J0, K0, _ = _svd(C2in)
    n = C2in.shape[0]
    J2 = J0[:n, _rank(np.diag(K0)):n]
    J2C1 = _tmt(J2, C1in)
    M = _null(J2C1).T
    iMJ = _inv(np.vstack([M, J2C1]))
    sm1, sm2 = M.shape[1], M.shape[0]
    M1, M2 = iMJ[:sm1, :sm2], iMJ[:sm1, sm2:]
    rank = _rank(M)
    C5 = np.vstack([C5in, _mt(J2C1, F5)])
    C4 = np.vstack([np.hstack([C4in, _mt(C3in, M2)]), np.hstack([_mt(J2C1, F4), _mt(J2C1, F3, M2)])])
    C3 = np.vstack([_mt(C3in, M1), _mt(J2C1, F3, M1)])
    C2 = np.vstack([np.hstack([C2in, _mt(C1in, M2)]),
                    np.hstack([_tmt(J2, C4in + _mt(C1in, F2)), _mt(_tmt(J2, C3in + _mt(C1in, F1)), M2)])])
    C1 = np.vstack([_mt(C1in, M1), _mt(_tmt(J2, C3in + _mt(C1in, F1)), M1)])
    F5 = _mt(M, F5)
    F4 = np.hstack([_mt(M, F4), _mt(M, F3, M2)])
    F3 = _mt(M, F3, M1)
    F2 = np.hstack([_mt(M, F2), _mt(M, F1, M2)])
    F1 = _mt(M, F1, M1)
    V02 = np.hstack([V02, _mt(V01, M2)])
    V01 = _mt(V01, M1)
    singular, iC = _is_singular(C2, invert)
    if singular:
        return _singular_c(C1, C2, C3, C4, C5, F1, F2, F3, F4, F5, V01, V02, level, invert)
    return C1, C3, C4, C5, F1, F2, F3, F4, F5, iC, rank, V01, V02


def gensys(a0, a1, a2, PSI, nx, invert_near_singular=False):
    """``PI_gensys.m``: the reduced form of ``a0 E_t y(t+1) + a1 y(t) = a2 y(t-1) + PSI eps(t)``."""
    n = a0.shape[0]
    U0, s0, V0 = _svd(a0)
    r = _rank(np.diag(s0))
    U01, U02, V01, V02 = U0[:, :r], U0[:, r:], V0[:, :r], V0[:, r:]
    C1, C2, C3, C4 = (_mt(_tmt(U02, a), V) for a, V in ((a1, V01), (a1, V02), (a2, V01), (a2, V02)))
    C5 = _tmt(U02, PSI)
    SU = _mtt(np.diag(1.0 / s0[:r]), U01)
    F1, F2, F3, F4 = (_mt(SU, a, V) for a, V in ((a1, V01), (a1, V02), (a2, V01), (a2, V02)))
    F5 = _mt(SU, PSI)
    singular, UAV = _is_singular(C2, invert_near_singular)
    if singular:
        try:
            C1, C3, C4, C5, F1, F2, F3, F4, F5, UAV, r, V01, V02 = _singular_c(C1, C2, C3, C4, C5, F1, F2, F3, F4, F5, V01, V02, 0,
                                                                                      invert_near_singular)
        except (ValueError, IndexError):                         # any error of PI_gensys_singularC.m ends in this one
            raise PartialInfoError("'UAVinv' undefined (the equations do not determine all variables)") from None
    if np.isinf(UAV).any() or np.isnan(UAV).any():
        raise PartialInfoError("PI_gensys: Evading inversion of zero matrix UAVinv=inv(U02'*a1*V02)!")
    G11, G12, G13 = _mt(UAV, C4), _mt(UAV, C3), _mt(-UAV, C1)
    G31, G32, G33 = _mt(-F2, G11) + F4, _mt(-F2, G12) + F3, _mt(-F2, G13) - F1
    P1 = _mt(UAV, C5)
    P3 = _mt(-F2, P1) + F5
    ns = n - r
    G1 = np.vstack([np.zeros((nx, nx + ns + 2 * r)), np.hstack([P1, G11, G12, G13]),
                    np.hstack([np.zeros((r, nx + ns + r)), np.eye(r)]), np.hstack([P3, G31, G32, G33])])
    impact = np.vstack([np.eye(nx), np.zeros((n + r, nx))])
    N = n + r + nx
    if not np.isfinite(G1).all():
        raise PartialInfoError("qz: the reduced form has NaN or Inf elements")
    if _rl.exact():
        a, b, q, z = _rl.qz_complex(np.eye(N), G1)
    else:
        a, b, Q, z = linalg.qz(np.eye(N), G1, output="complex")
        a, b, q, z = np.array(a), np.array(b), np.array(Q.conj().T), np.array(z)
    realsmall, div, nunstab, zxz = 1e-6, 1.01, 0, False
    for aa, bb in zip(np.abs(np.diag(a)), np.abs(np.diag(b))):
        if aa > 0 and 1 + realsmall < bb / aa <= div:
            div = .5 * (1 + bb / aa)
        nunstab += bool(bb > div * aa)
        zxz |= bool(aa < realsmall and bb < realsmall)
    if not zxz:
        qzdiv(div, a, b, q, z)
    gev = np.column_stack([np.diag(a), np.diag(b)])
    if zxz or r != nunstab:
        return Solution(G1, impact, None, V02, V01, gev, np.array([-2.0, -2.0]), r, nunstab)
    z2 = z[:, n + nx:].conj().T
    z12, z22 = z2[:, :n + nx], z2[:, n + nx:]
    if _rl.exact():
        nmat = _mt(_inv(z22.real), z12.real) if not z.imag.any() else _rl.zgemm(_rl.zinv(z22), z12).real
    else:
        try:
            nmat = np.linalg.solve(z22, z12).real
        except np.linalg.LinAlgError:
            nmat = np.full((r, n + nx), np.inf)
    return Solution(G1, impact, nmat, V02, V01, gev, np.array([1.0, 1.0]), r, nunstab)


# ------------------------------------------------------------------------------------------ disc_riccati_fast.m
def disc_riccati_fast(F, D, R, H, tol=1e-10):
    """``Z = F Z F' - F Z D' inv (D Z D' + R) D Z F' + H`` by the doubling algorithm."""
    P0, X0 = H, F
    Y0 = np.zeros_like(R) if not R.any(axis=0).any() else _mt(_rdiv(np.array(D.T), R), D)
    I = np.eye(P0.shape[0])
    matd, count = 1.0, 0
    while matd > tol and count < 100:
        iPY = _inv(I + _mt(P0, Y0))
        XI = _mt(X0, iPY)
        P1 = _mtt(_mt(XI, P0), X0) + P0
        Y1 = _mt(_tmt(X0, Y0), iPY, X0) + Y0
        X0 = _mt(XI, X0)
        d = np.abs(P1 - P0)
        matd = float(np.cumsum([np.cumsum(c)[-1] for c in d.T])[-1])
        P0, Y0 = P1, Y1
        count += 1
    if count == 100:
        raise PartialInfoError("Riccati not converged fast enough!")
    return (P0 + P0.T) / 2


# ------------------------------------------------------------------------------------------ PCL_Part_info_irf.m, PCL_Part_info_moments.m
def sqrt_covariance(S):
    """``Sigma_e^0.5`` (Octave's ``xpow``: eigenvectors, powers, inverse of the eigenvectors).  Real part where a rounding error makes an
    eigenvalue negative."""
    S = np.asarray(S, float)
    if S.size == 1:
        return np.sqrt(S)
    if not _rl.exact():
        w, Q = np.linalg.eig(S) if not np.array_equal(S, S.T) else np.linalg.eigh(S)
        return ((Q * np.sqrt(w.astype(complex))) @ np.linalg.inv(Q)).real
    from .octave_complex import OV, xpow
    w, Q = _rl.eig(S, True)
    p = [xpow(OV(float(np.real(v)), float(np.imag(v))), OV(0.5)) for v in w]
    QD = np.array(Q, complex) * np.array([complex(v.re, v.im) for v in p])
    return _rl.zgemm(QD, _rl.zinv(Q)).real


class Filter(NamedTuple):
    """The Kalman filter of the agents: matrices of the state ``z = [eps; s(-1); x(-1)]``."""
    AA: np.ndarray
    C: np.ndarray                                                # A11 - A12*nmat: the law of motion under full information
    PP: np.ndarray
    PDPD: np.ndarray                                             # PP*DD'*inv(DD*PP*DD'+RR)*DD
    VV: np.ndarray
    sd: np.ndarray                                               # Sigma_e^0.5
    scale: float                                                 # the variances are in this unit (1 in Dynare)
    zeroed: tuple = ()                                           # ((i, j), value): measurement (co)variances given and treated as zero


def _measurement(H, ny, nobs, as_is):
    """``M_.H`` (in the order of ``varobs``) in the space of the ``ny`` rows of the measurement equation, of which the first ``nobs`` are in
    use.  ``as_is``: Dynare adds it to a ``ny`` x ``ny`` matrix as it stands, which works for ``ny`` observed variables only; with one
    observed variable its variance goes to all elements of the matrix."""
    H = np.atleast_2d(np.asarray(H, float))
    if as_is:
        if H.size > 1 and H.shape != (ny, ny):
            raise PartialInfoError(f"operator +: nonconformant arguments (op1 is {ny}x{ny}, op2 is {H.shape[0]}x{H.shape[1]}): Dynare 7.2 "
                                   "takes measurement errors only if every endogenous variable is observed")
        return np.zeros((ny, ny)) + H
    out = np.zeros((ny, ny))
    if H.size > 1 or nobs == 1:
        out[:nobs, :nobs] = H
    return out


#: below this relative size of the smallest singular value of the block A22 rounding errors are visible in the results: their size is about
#: 1e-16 divided by its square
A22_SMALL = 1e-6
A22_MESSAGE = ("the method divides by the block A22 of the reduced form (how expectations of the forward-looking variables depend on these "
               "variables today), which is singular in this model")


def a22_size(sol: Solution):
    """The smallest singular value of A22 relative to the largest element of the rows ``[A21 A22]``."""
    if not sol.FL_RANK:
        return np.inf
    rows = sol.G1pi[-sol.FL_RANK:]
    big = np.max(np.abs(rows))
    return float(np.linalg.svd(rows[:, -sol.FL_RANK:], compute_uv=False)[-1] / big) if big else 0.0


#: the filter without added measurement error (:func:`_riccati_singular`): a row of the measurement equation is left out if the standard
#: deviation of its innovation is below this fraction of the size of the terms it is made of, and a combination of rows if its eigenvalue
#: in the correlation matrix of the innovations is below the second number (rounding errors give about 1e-15)
ROW_TOL, EIG_TOL = 1e-10, 1e-13
MAX_ITERATIONS = 100000
#: where the measurement errors cannot be used by the doubling algorithm: variances below this fraction of the largest shock variance are zero
NEGLIGIBLE_ERROR = 1e-10


def _pinv_covariance(S, ref):
    """A generalised inverse of the innovation covariance ``S`` on its informative part: rows with a standard deviation above ``ROW_TOL *
    ref`` (``ref``: the size of the terms of each row), and of their correlation matrix the eigenvalues above ``EIG_TOL``."""
    out = np.zeros_like(S)
    d = np.sqrt(np.maximum(np.diag(S), 0.0))
    ok = (d > ROW_TOL * ref) & (ref > 0)
    if ok.any():
        scaling = np.outer(d[ok], d[ok])
        C = S[np.ix_(ok, ok)] / scaling
        w, V = np.linalg.eigh((C + C.T) / 2)
        keep = w > EIG_TOL
        out[np.ix_(ok, ok)] = (V[:, keep] / w[keep]) @ V[:, keep].T / scaling
    return out


def _riccati_singular(A, D, Q, R, ref):
    """``P = A (P - P D' S^+ D P) A' + Q`` with ``S = D P D' + R``, which may be singular, iterated from ``Q`` until it changes by rounding
    errors only: ``(P, P D' S^+ D)``.  The update is written in Joseph's form, which keeps ``P`` positive semi-definite.  (The doubling
    algorithm needs an invertible ``R`` or ``D Q D'``; an observed predetermined variable has neither.)"""
    ident = np.eye(len(Q))

    def step(P):
        K = P @ D.T @ _pinv_covariance(D @ P @ D.T + R, ref)
        L = ident - K @ D
        N = A @ (L @ P @ L.T + K @ R @ K.T) @ A.T + Q
        return (N + N.T) / 2

    P, best, since, extra = Q.copy(), np.inf, 0, None
    for n in range(MAX_ITERATIONS):
        with np.errstate(all="ignore"):
            N = step(P)
        if not np.isfinite(N).all():
            break
        big = np.max(np.abs(N), initial=0.0)
        change = np.max(np.abs(N - P), initial=0.0) / big if big else 0.0
        P = N
        if extra is not None:
            extra -= 1
            if extra <= 0:
                break
            continue
        since = 0 if change < 0.5 * best else since + 1
        best = min(best, change)
        if change == 0 or (best < 1e-12 and since >= 20):
            extra = n + 1                       # as many again: parts with small variances, which the norm hides, may converge more slowly
    if extra is None and not best < 1e-11 or not np.isfinite(N).all():
        raise PartialInfoError("the Riccati equation of the agents' Kalman filter did not converge: a unit or explosive root that the "
                               "observed variables do not reveal, or observed variables that reveal the shocks only in the limit. A "
                               "measurement error (options_.partial_information_measurement_error) may help")
    return P, P @ D.T @ _pinv_covariance(D @ P @ D.T + R, ref) @ D


def _riccati_doubling(A, D, Q, R):
    """The equation of :func:`_riccati_singular` by the doubling algorithm, as Dynare writes it (``Z = P - Q``), where ``D Q D' + R`` is
    well enough conditioned to be inverted: ``(P, P D' S^-1 D)``, else None.  It needs a measurement error on every observed variable; it
    converges fast also where the plain iteration crawls (a unit root that only noisy observations inform about)."""
    rr = D @ Q @ D.T + R
    d = np.sqrt(np.maximum(np.diag(rr), 0.0))
    if not d.size or not np.all(d > 0):
        return None
    w = np.linalg.eigvalsh(rr / np.outer(d, d))
    if not w[0] > 1e-12 * w[-1]:
        return None
    AQD = A @ Q @ D.T
    G = np.linalg.solve(rr, AQD.T).T
    H = A @ Q @ A.T - G @ AQD.T
    for tol in (1e-14, 1e-10):
        try:
            with np.errstate(all="ignore"):
                P = disc_riccati_fast(A - G @ D, D, rr, (H + H.T) / 2, tol) + Q
        except (PartialInfoError, np.linalg.LinAlgError):
            continue
        if np.isfinite(P).all():
            return P, P @ D.T @ np.linalg.solve(D @ P @ D.T + R, D)
    return None


def _reachable(C, Q):
    """The variances of the state after 1000 periods of ``z = C z(-1) + u``, ``var u = Q``."""
    V, X = Q, C
    with np.errstate(all="ignore"):
        for _ in range(10):
            V, X = V + X @ V @ X.T, X @ X
    return np.nan_to_num(np.diag(V))


def agents_filter(sol: Solution, obs, Sigma, H, for_irf, dynare=False, added=None, H_as_is=False):
    """The part the two m-files share.  ``obs``: observed variables (from 0); ``H``: ``M_.H`` (0 for Dynare's responses, stoch_simul.m).
    ``added``: variances of a measurement error to add, one for each observed variable, for those that have none in ``H``; None: nothing is
    given.  ``H_as_is``: see :func:`_measurement`.

    ``dynare`` (Dynare 7.2's algorithm): without measurement errors and without ``added`` every row gets one of variance 1e-6, whatever
    the size of the shocks; the doubling algorithm stops at an absolute 1e-10; ``for_irf``: PCL_Part_info_irf.m multiplies by inverses where
    PCL_Part_info_moments.m divides.  All entries of ``added`` must then be positive.

    Otherwise: variances are measured in units of the largest variance of a shock, nothing is added that was not asked for, observed
    variables that carry no information of their own are left out (:func:`_riccati_singular`), and where everything is observed without error
    there is nothing to filter."""
    G1, impact, nmat, r = sol.G1pi, sol.impact, sol.nmat, sol.FL_RANK
    nx, ny, ss = impact.shape[1], sol.TT1.shape[0], G1.shape[0]
    pd, nobs = ss - r, len(obs)
    sd = sqrt_covariance(Sigma)
    L1, L2 = np.zeros_like(sol.TT1), np.zeros_like(sol.TT2)
    L1[:nobs], L2[:nobs] = sol.TT1[obs], sol.TT2[obs]
    MM1 = _mt(impact, sd)[:pd]
    U11 = _mtt(MM1, MM1)
    KK1 = _mt(L1, G1[nx:ss - 2 * r]) if ny > r else np.zeros((ny, ss))
    K1, K2 = KK1[:, :pd], KK1[:, pd:] + L2
    A11, A22, A12, A21 = G1[:pd, :pd], G1[pd:, pd:], G1[:pd, pd:], G1[pd:, :pd]
    C = A11 - _mt(A12, nmat)
    RR = _measurement(H, ny, nobs, H_as_is)
    if added is not None:
        full = np.zeros(ny)
        full[:nobs] = added
        if dynare:
            full[nobs:] = full[0]                              # rows that are zero: any variance does
        RR = RR + np.diag(np.where(np.diag(RR) == 0, full, 0.0))
    if not dynare and len(set(obs)) == ny and not np.any(RR):
        return Filter(C, C, U11, np.eye(pd), np.hstack([sol.TT1, sol.TT2]), sd, 1.0)
    if a22_size(sol) == 0:
        raise PartialInfoError(A22_MESSAGE)                      # Dynare: Inf and NaN, then "nonconformant arguments"
    if for_irf and dynare:
        BB, FF = _mt(A12, _inv(A22)), _mt(K2, _inv(A22))
        div = lambda X, Y: _mt(X, _inv(Y))                       # noqa: E731
    else:
        BB, FF, div = _rdiv(A12, A22), _rdiv(K2, A22), _rdiv
    QQ = U11
    AA = A11 - _mt(BB, A21)
    DD = K1 - _mt(FF, A21)
    VV = np.hstack([sol.TT1, sol.TT2])
    if not dynare:
        D, R = DD[:nobs], RR[:nobs, :nobs]
        scale = float(np.max(np.diag(QQ), initial=0.0)) or 1.0
        QQ = QQ / scale
        solved = _riccati_doubling(AA, D, QQ, R / scale) if np.all(np.diag(R) > 0) else None
        zeroed = ()
        if solved is None:
            terms = (np.abs(K1) + np.abs(FF) @ np.abs(A21))[:nobs]
            ref = terms @ np.sqrt(np.abs(_reachable(C, QQ)))
            V = R / scale
            small = np.abs(V) < NEGLIGIBLE_ERROR                        # beyond what the generalised inverse resolves
            zeroed = tuple(((int(i), int(j)), float(R[i, j])) for i, j in zip(*np.nonzero(np.triu(small & (V != 0)))))
            V = np.where(small, 0.0, V)
            solved = _riccati_singular(AA, D, QQ, V, ref)
        PP, PDPD = solved
        return Filter(AA, C, PP, PDPD, VV, sd, scale, zeroed)
    if added is None and not RR.any():
        RR = np.eye(ny) * 1.0e-6
    AQDS = _mtt(_mt(AA, QQ), DD)
    rr = _mtt(_mt(DD, QQ), DD) + RR
    AQDQ = div(AQDS, rr)
    ff = AA - _mt(AQDQ, DD)
    hh = _mtt(_mt(AA, QQ), AA) - _mtt(AQDQ, AQDS)
    PP = disc_riccati_fast(ff, DD, rr, hh) + QQ
    PDPD = _mt(div(_mtt(PP, DD), _mtt(_mt(DD, PP), DD) + RR), DD)
    return Filter(AA, C, PP, PDPD, VV, sd, 1.0)


def irf(sol, flt: Filter, shock, periods, impulse=None):
    """``PCL_Part_info_irf.m``: ``(irfmat, irfst)``, the responses of all variables (ny x periods+1, the last column zero) and of the state.
    The impulse is the diagonal element of ``Sigma_e^0.5`` for ``shock``; ``impulse`` (not Dynare): the values of all shocks instead."""
    nx, r, ss = sol.impact.shape[1], sol.FL_RANK, sol.G1pi.shape[0]
    pd = ss - r
    I_PD = np.eye(pd) - flt.PDPD
    GG = np.vstack([np.hstack([flt.C, _mt(flt.AA - flt.C, I_PD)]), np.hstack([np.zeros((pd, pd)), _mt(flt.AA, I_PD)])])
    imp = np.vstack([sol.impact[:pd], sol.impact[:pd]])
    irfmat, irfst = np.zeros((sol.TT1.shape[0], periods + 1)), np.zeros((2 * pd, periods + 1))
    irfst[:, 0] = flt.sd[shock, shock] * imp[:, shock] if impulse is None else imp @ impulse
    for j in range(1, periods + 1):
        irfst[:, j] = _mt(GG, irfst[:, j - 1:j])[:, 0]
        irfmat[:, j - 1] = _mt(flt.VV, irfst[nx:pd, j:j + 1])[:, 0]
    return irfmat, irfst


def unit_root_rows(flt: Filter, modulus):
    """The variables that load on a root of the law of motion of at least ``modulus``, a unit root (``disp_th_moments.m``)."""
    from .kalman import _schur_kept
    U, _, k = _schur_kept(flt.C, modulus)
    return (np.abs(flt.VV @ U[-flt.VV.shape[0]:, :k]) > 1e-11).any(axis=1)


def moments(sol, flt: Filter, ar, lyapunov, bad=None):
    """``PCL_Part_info_moments.m``: ``(COV_YR0, diagCovYR0, [COV_YRk, k = 1..ar])`` of all variables.  ``lyapunov(T, R, Q)``: Dynare's
    ``lyapunov_solver``, which leaves unit roots out.  ``bad`` (not Dynare's m-file): variables whose moments are NaN (:func:`unit_root_rows`)."""
    pd, nn = flt.C.shape[0], flt.VV.shape[0]
    MSIG = lyapunov(flt.C, flt.C, _mt(flt.PDPD, flt.PP))
    P = np.vstack([np.hstack([flt.PP, flt.PP]), np.hstack([flt.PP, flt.PP + MSIG])])
    P = (P + P.T) / 2
    I_PD = np.eye(pd) - flt.PDPD
    GAM = np.vstack([np.hstack([_mt(flt.AA, I_PD), np.zeros((pd, pd))]), np.hstack([_mt(flt.AA - flt.C, I_PD), flt.C])])

    def cov():
        return _mtt(_mt(flt.VV, P[-nn:, -nn:]), flt.VV)
    C0 = cov()
    d = np.diag(C0).copy()
    d[np.abs(d) < 1e-10] = 0
    out = []
    for _ in range(ar):
        P = _mt(GAM, P)
        out.append(cov() * flt.scale if flt.scale != 1 else cov())
    if flt.scale != 1:
        C0, d = C0 * flt.scale, d * flt.scale
    if bad is not None:
        for C in (C0, *out):
            C[bad, :] = C[:, bad] = np.nan
        d[bad] = np.nan
    return C0, d, out
