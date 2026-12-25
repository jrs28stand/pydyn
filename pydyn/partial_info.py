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
    regular is inverted all the same, because :func:`_singular_c`, which goes by ``rank``, would return it unchanged."""
    if _rcond(C2) < 1e-8 and not (invert and _rank(C2) == C2.shape[0]):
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
def disc_riccati_fast(F, D, R, H):
    """``Z = F Z F' - F Z D' inv (D Z D' + R) D Z F' + H`` by the doubling algorithm."""
    P0, X0 = H, F
    Y0 = np.zeros_like(R) if not R.any(axis=0).any() else _mt(_rdiv(np.array(D.T), R), D)
    I = np.eye(P0.shape[0])
    matd, count = 1.0, 0
    while matd > 1e-10 and count < 100:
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


def agents_filter(sol: Solution, obs, Sigma, H, for_irf, own_scale=False, H_as_is=True):
    """The part the two m-files share.  ``obs``: observed variables (from 0); ``H``: ``M_.H`` for the moments, 0 for the responses
    (stoch_simul.m); ``for_irf``: PCL_Part_info_irf.m multiplies by inverses where PCL_Part_info_moments.m divides.

    Without measurement errors every row gets one of variance 1e-6, whatever the size of the shocks, and the Riccati iterations stop at an
    absolute 1e-10.  ``own_scale`` (not Dynare): variances are first divided by the largest variance of an observed variable given the past, and
    the added error is 1e-10 of each variable's own variance; and where everything is observed without error there is nothing to filter.
    ``H_as_is``: see :func:`_measurement`."""
    G1, impact, nmat, r = sol.G1pi, sol.impact, sol.nmat, sol.FL_RANK
    nx, ny, ss = impact.shape[1], sol.TT1.shape[0], G1.shape[0]
    pd = ss - r
    sd = sqrt_covariance(Sigma)
    L1, L2 = np.zeros_like(sol.TT1), np.zeros_like(sol.TT2)
    L1[:len(obs)], L2[:len(obs)] = sol.TT1[obs], sol.TT2[obs]
    MM1 = _mt(impact, sd)[:pd]
    U11 = _mtt(MM1, MM1)
    KK1 = _mt(L1, G1[nx:ss - 2 * r]) if ny > r else np.zeros((ny, ss))
    K1, K2 = KK1[:, :pd], KK1[:, pd:] + L2
    A11, A22, A12, A21 = G1[:pd, :pd], G1[pd:, pd:], G1[:pd, pd:], G1[pd:, :pd]
    if own_scale and len(set(obs)) == ny and not np.any(H):
        C = A11 - _mt(A12, nmat)
        return Filter(C, C, U11, np.eye(pd), np.hstack([sol.TT1, sol.TT2]), sd, 1.0)
    if a22_size(sol) == 0:
        raise PartialInfoError(A22_MESSAGE)                      # Dynare: Inf and NaN, then "nonconformant arguments"
    if for_irf:
        BB, FF = _mt(A12, _inv(A22)), _mt(K2, _inv(A22))
        div = lambda X, Y: _mt(X, _inv(Y))                       # noqa: E731
    else:
        BB, FF, div = _rdiv(A12, A22), _rdiv(K2, A22), _rdiv
    QQ = U11
    AA = A11 - _mt(BB, A21)
    C = A11 - _mt(A12, nmat)
    DD = K1 - _mt(FF, A21)
    RR = _measurement(H, ny, len(obs), H_as_is)
    scale = 1.0
    if own_scale:
        v = np.diag(_mtt(_mt(DD, QQ), DD))
        scale = float(np.max(v)) or 1.0
        QQ, RR, v = QQ / scale, RR / scale, v / scale
        none = np.diag(RR) == 0
        RR = RR + np.diag(np.where(none, 1e-10 * np.where(v > 1e-10, v, 1.0), 0.0))
    elif not RR.any():
        RR = np.eye(ny) * 1.0e-6
    AQDS = _mtt(_mt(AA, QQ), DD)
    rr = _mtt(_mt(DD, QQ), DD) + RR
    AQDQ = div(AQDS, rr)
    ff = AA - _mt(AQDQ, DD)
    hh = _mtt(_mt(AA, QQ), AA) - _mtt(AQDQ, AQDS)
    PP = disc_riccati_fast(ff, DD, rr, hh) + QQ
    PDPD = _mt(div(_mtt(PP, DD), _mtt(_mt(DD, PP), DD) + RR), DD)
    return Filter(AA, C, PP, PDPD, np.hstack([sol.TT1, sol.TT2]), sd, scale)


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


def moments(sol, flt: Filter, ar, lyapunov, unit_root_nan=None):
    """``PCL_Part_info_moments.m``: ``(COV_YR0, diagCovYR0, [COV_YRk, k = 1..ar])`` of all variables.  ``lyapunov(T, R, Q)``: Dynare's
    ``lyapunov_solver``, which leaves unit roots out.  ``unit_root_nan`` (not Dynare's m-file): the modulus from which an eigenvalue counts as a
    unit root; the moments of the variables that load on one are then NaN, as in ``disp_th_moments.m``."""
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
    if unit_root_nan is not None:
        from .kalman import _schur_kept
        U, _, k = _schur_kept(flt.C, unit_root_nan)
        bad = (np.abs(flt.VV @ U[-nn:, :k]) > 1e-11).any(axis=1)
        for C in (C0, *out):
            C[bad, :] = C[:, bad] = np.nan
        d[bad] = np.nan
    return C0, d, out
