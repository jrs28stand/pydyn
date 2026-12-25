# This file is part of pydyn.
#
# It follows matlab/ms-sbvar/identification/{exclusions,lower_cholesky,upper_cholesky}.m and svar_global_identification_check.m of Dynare 7.2
# (Copyright (C) 2011-2026 Dynare Team) and, from contrib/ms-sbvar/TZcode/MatlabFiles of Dynare 7.2 (Copyright (C) 1997-2012 Tao Zha,
# csminwel.m also Christopher A. Sims, csminit.m, bfgsi.m Christopher A. Sims), fn_dataxy.m, sye.m, fn_rnrprior_covres_dobs.m, fn_rlrprior.m,
# fn_rlrpostr.m, fn_dlrpostr.m, fn_a0freefun.m, fn_a0freegrad.m, fn_tran_b2a.m, fn_tran_a2b.m, fn_gfmean.m, csminwel.m, csminit.m, bfgsi.m,
# numgradcd.m (all GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The structural VAR with constant parameters behind the MS-SBVAR toolbox: data matrices, identifying restrictions, the prior of Sims and
Zha, posterior matrices, and the posterior mode of ``A0`` and ``A+`` (Tao Zha's m-files).

``ms_estimation`` starts the C programs from this estimate; the ``sbvar`` command reports it (:mod:`pydyn.ms_sbvar.sbvar`).  Notation of the
m-files: row ``t`` of ``y A0 = x A+ + e``; equation ``i`` has the free parameters ``b_i`` and ``g_i`` with ``A0(:,i) = U_i b_i`` and
``A+(:,i) = V_i g_i``.  In Octave mode every product, factorisation and solution is Octave's (:mod:`pydyn.reflapack`)."""
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass

import numpy as np

from .. import refblas as _rb
from .. import reflapack as _rl
from ..matlab import MatlabError
from ..semistructural.numerics import chol_upper, inv, mul, solve

EPS = np.finfo(float).eps


# ------------------------------------------------------------------------------------------------ Octave's or numpy's operators
def _pow(x, y):
    if _rl.exact():
        from ..octave_specfun import _pow as p
        return p(float(x), float(y))
    return float(x) ** float(y)


def _log(x):
    return _rl.log(x) if _rl.exact() else np.log(x)


def _norm(v):
    v = np.asarray(v, float).ravel()
    return float(_rb.norm2(v)) if _rl.exact() else math.sqrt(float(v @ v))


def _dot(a, b, same=False):
    return float(mul(a.reshape(-1, 1), b.reshape(-1, 1), ta=True, same=same)[0, 0])


def _mv(A, x):
    return mul(A, x.reshape(-1, 1)).ravel()


def _sum(v):
    v = np.asarray(v, float).ravel()
    return float(np.cumsum(v)[-1]) if v.size else 0.0


def qr_r(A):
    """``[~, R] = qr(A, 0)``."""
    A = np.asarray(A, float)
    m, n = A.shape
    if not _rl.exact():
        return np.linalg.qr(A, mode="r")
    lap = _rl._LIBS[1]
    af, tau, info, wq = np.array(A, order="F"), np.zeros(max(1, min(m, n))), ctypes.c_int(0), np.zeros(1)
    head = (_rl._i(m), _rl._i(n), _rl._ptr(af), _rl._i(max(1, m)), _rl._ptr(tau))
    lap.dgeqrf_(*head, _rl._ptr(wq), _rl._i(-1), ctypes.byref(info))
    work = np.zeros(max(1, int(wq[0])))
    lap.dgeqrf_(*head, _rl._ptr(work), _rl._i(work.size), ctypes.byref(info))
    return np.triu(af[:min(m, n)])


def lu_abs_diag(A):
    """The absolute values of the diagonal of ``U`` in ``[L, U] = lu(A)``."""
    if _rl.exact():
        return np.abs(np.diag(_rl._getrf(A)[0]))
    import warnings

    from scipy.linalg import lu_factor
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.abs(np.diag(lu_factor(A, check_finite=False)[0]))


def null(A):
    """Octave 8.4's ``null``: the right singular vectors of the singular values up to ``max(size(A))*s(1)*eps``."""
    A = np.asarray(A, float)
    _, s, Vt = _rl.svd_econ(A) if _rl.exact() else np.linalg.svd(A, full_matrices=False)
    r = int(np.count_nonzero(s > max(A.shape) * s[0] * EPS))
    if r >= A.shape[1]:
        return np.zeros((A.shape[1], 0))
    Z = Vt.T[:, r:].copy()
    Z[np.abs(Z) < EPS] = 0.0
    return Z


# ------------------------------------------------------------------------------------------------ identification/*.m
def _padded(M, n):
    """``Z = zeros(n,n); Z(1:size(M,1),1:size(M,2)) = M`` (the matrix grows where ``M`` is larger, as in MATLAB)."""
    M = np.zeros((0, 0)) if M is None else np.atleast_2d(np.asarray(M, float))
    Z = np.zeros((max(n, M.shape[0]), max(n, M.shape[1])))
    if M.size:
        Z[:M.shape[0], :M.shape[1]] = M
    return Z, (M.shape if M.size else (0, 0))


def exclusions(nvar, nlags, Qi, Ri, constants_exclusion):
    """``exclusions.m``: ``(U, V, Q, R)`` with ``Q_i a_i = 0`` for the contemporaneous and ``R_i f_i = 0`` for the lagged coefficients of
    equation ``i``."""
    k = nlags * nvar + 1
    U, V, Qs, Rs = [], [], [], []
    if len(Qi) < nvar or len(Ri) < nvar:
        raise MatlabError(f"index ({min(len(Qi), len(Ri)) + 1}): out of bound; value {min(len(Qi), len(Ri)) + 1} out of bound "
                          f"{min(len(Qi), len(Ri))} (the restrictions cover fewer equations than there are observed variables)")
    for n in range(nvar):
        Q, _ = _padded(Qi[n], nvar)
        R, size = _padded(Ri[n], k)
        if Q.shape[1] > nvar or R.shape[1] > k:
            raise MatlabError(f"svar_identification: equation {n + 1} has a restriction on a lag beyond nlags = {nlags} or on a variable that is "
                              "not observed")
        if constants_exclusion:
            if size[0] + 1 > R.shape[0]:
                R = np.vstack([R, np.zeros((size[0] + 1 - R.shape[0], k))])
            R[size[0], k - 1] = 1.0
        U.append(null(Q))
        V.append(null(R))
        Qs.append(Q)
        Rs.append(R)
    return U, V, Qs, Rs


def cholesky(nvar, nlags, constants_exclusion, upper):
    """``upper_cholesky.m`` / ``lower_cholesky.m``: ``(U, V)``.  Upper: equation ``i`` leaves out the variables before the ``i``-th; lower:
    the variables after it."""
    k = nlags * nvar + 1
    Q = np.zeros((nvar, nvar, nvar))
    for i in range(1, nvar):
        if upper:
            Q[i - 1, i - 1, i] = 1.0
            Q[:, :, i] += Q[:, :, i - 1]
        else:
            Q[:, :, i - 1] = np.diag(np.ones(nvar - i), i)
    U, V = [], []
    for n in range(nvar):
        R = np.zeros((k, k))
        if constants_exclusion:
            R[n if n < k else k - 1, k - 1] = 1.0
        U.append(null(Q[:, :, n]))
        V.append(null(R))
    return U, V


def globally_identified(nvar, nlags, Qi, Ri, rng):
    """The rank test of ``svar_global_identification_check.m`` (Rubio-Ramirez, Waggoner and Zha 2010) at one random matrix."""
    _, _, Q, R = exclusions(nvar, nlags, Qi, Ri, False)
    n = nvar * (nlags + 1)
    big, ranks = [], np.zeros(nvar)
    for j in range(nvar):
        M = np.zeros((n, n))
        M[:nvar, :nvar] = Q[j][:nvar]
        M[nvar:, nvar:] = R[j][:-1, :-1]
        big.append(M)
        ranks[j] = _rank(M)
    order = np.argsort(-ranks, kind="stable")                  # sortrows(QQranks, -2)
    for j in range(nvar):
        X = rng.rand((n, nvar))
        M = np.vstack([mul(big[order[j]], X), np.eye(j + 1, nvar)])
        if _rank(M) < nvar:
            return False
    return True


def _rank(A):
    s = _rl.svd_values(A) if _rl.exact() else np.linalg.svd(A, compute_uv=False)
    return int(np.count_nonzero(s > max(A.shape) * s[0] * EPS)) if s.size else 0


# ------------------------------------------------------------------------------------------------ data and prior
@dataclass
class Data:
    """``fn_dataxy.m`` without dummy observations: ``phi`` holds the lags and the constant, ``y`` the left-hand side."""
    phi: np.ndarray
    y: np.ndarray
    xtx: np.ndarray
    xty: np.ndarray
    yty: np.ndarray

    @property
    def fss(self):
        return len(self.y)

    @property
    def nvar(self):
        return self.y.shape[1]

    @property
    def ncoef(self):
        return self.phi.shape[1]


def _lagged(z, nlags):
    T, n = z.shape
    phi = np.ones((T - nlags, n * nlags + 1))
    for k in range(1, nlags + 1):
        phi[:, n * (k - 1):n * k] = z[nlags - k:T - k]
    return phi, z[nlags:].copy()


def data_matrices(z, nlags):
    phi, y = _lagged(z, nlags)
    xr, yr = qr_r(phi), qr_r(y)
    return Data(phi, y, mul(xr, xr, ta=True, same=True), mul(phi, y, ta=True), mul(yr, yr, ta=True, same=True))


def _residual_variance(x, nlags):
    """``ek'*ek/(nSample-lags)`` of the autoregression of one variable (``sye.m``)."""
    phi, y = _lagged(x.reshape(-1, 1), nlags)
    xr = qr_r(phi)
    if _rl.exact():
        b = _rl.mldivide(xr, _rl.mldivide(xr, mul(phi, y, ta=True), trans=True))
    else:
        b = np.linalg.lstsq(phi, y, rcond=None)[0]
    e = y - mul(phi, b)
    return _dot(e, e, same=True) / (len(x) - nlags)


def prior(freq, nlags, z, mu, dummies):
    """``fn_rnrprior_covres_dobs.m``: ``(Pi, H0, Hp)``, the random walk mean and the prior covariances of ``A0`` and ``A+ | A0`` (the same for every
    equation).  ``mu``: the six hyperparameters; ``dummies``: with the dummy observations for unit roots and cointegration."""
    n = z.shape[1]
    k = n * nlags + 1
    sg = np.array([_residual_variance(z[:, j], nlags) for j in range(n)])
    if freq == 12:                                               # monthly: the decay of the quarterly prior
        last = 1.0 / _pow(math.ceil(nlags / 3), mu[3])
        b = 0.0 if nlags == 1 else (0.0 - float(_log(np.array([last]))[0])) / (1 - nlags)
        a = float(_exp(-b))
    pbid = np.zeros(k)
    for i in range(1, nlags + 1):
        if freq == 12:
            d2 = _pow(a * float(_exp(b * i * mu[3])), 2)
        elif freq == 4:
            d2 = _pow(1.0 / _pow(i, mu[3]), 2)
        else:
            raise MatlabError("Incompatibility with lags, check the possible errors!!!")
        pbid[(i - 1) * n:i * n] = d2 / sg
    m1 = _pow(mu[0], 2)
    H0 = np.diag(m1 * (1.0 / sg))
    pbida = m1 * _pow(mu[1], 2) * pbid
    pbida[-1] = m1 * _pow(mu[2], 2)
    if dummies:
        nd = n + 1
        bar = np.zeros((nd, k))
        bar[n, k - 1] = 1.0
        start = np.cumsum(z[:nlags], axis=0)[-1] / nlags
        for j in range(n):
            for m in range(nlags):
                bar[n, n * m + j] = bar[j, n * m + j] = start[j]
        bar[:n] *= mu[4]
        bar[n] *= mu[5]
        r = qr_r(bar)
        Hp = inv(np.diag(1.0 / pbida) + mul(r, r, ta=True, same=True))
    else:
        Hp = np.diag(pbida)
    return np.eye(k, n), H0, Hp


def _exp(x):
    if _rl.exact():
        return _rl.exp(np.array([float(x)]))[0]
    return math.exp(x)


@dataclass
class Posterior:
    """``Pmat``, ``H0inv``, ``Hpinv`` (posterior) and ``Ptld``, ``H0invtld``, ``Hpinvtld`` (prior under the restrictions), per equation."""
    P: list
    H0inv: list
    Hpinv: list
    Pt: list = None
    H0invt: list = None
    Hpinvt: list = None


def posterior(d, U, V, Pi=None, H0=None, Hp=None):
    """``fn_rlrprior.m`` and ``fn_rlrpostr.m``; without a prior ``fn_dlrpostr.m``."""
    out = Posterior([], [], [], [], [], [])
    for u, v in zip(U, V):
        if Hp is not None:
            HpPi = solve(Hp, Pi)
            Hpt = mul(v, solve(Hp, v), ta=True)
            Pt = mul(mul(solve(Hpt, v.T), HpPi), u)
            H0t = (mul(u, solve(H0, u), ta=True) + mul(mul(mul(u, Pi.T, ta=True), HpPi), u)) - mul(mul(Pt, Hpt, ta=True), Pt)
            Hpi = mul(mul(v, d.xtx, ta=True), v) + Hpt
            P1 = mul(mul(v, d.xty, ta=True), u) + mul(Hpt, Pt)
            P = solve(Hpi, P1)
            H0i = ((mul(mul(u, d.yty, ta=True), u) + H0t) + mul(mul(Pt, Hpt, ta=True), Pt)) - mul(P1, P, ta=True)
            out.Pt.append(Pt)
            out.H0invt.append(H0t)
            out.Hpinvt.append(Hpt)
        else:
            Hpi = mul(mul(v, d.xtx, ta=True), v)
            P1 = mul(mul(v, d.xty, ta=True), u)
            P = solve(Hpi, P1)
            H0i = mul(mul(u, d.yty, ta=True), u) - mul(P1, P, ta=True)
        out.P.append(P)
        out.H0inv.append(H0i)
        out.Hpinv.append(Hpi)
    return out


# ------------------------------------------------------------------------------------------------ the posterior mode of A0
def _cuts(U):
    c = np.concatenate([[0], np.cumsum([u.shape[1] for u in U])])
    return [slice(int(a), int(b)) for a, b in zip(c[:-1], c[1:])]


def b2a(b, U):
    """``fn_tran_b2a.m``: ``A0`` from the free parameters."""
    return np.column_stack([_mv(u, b[c]) for u, c in zip(U, _cuts(U))])


def a2b(A0, U):
    """``fn_tran_a2b.m``."""
    return np.concatenate([mul(u, A0[:, [j]], ta=True).ravel() for j, u in enumerate(U)])


def aplus(b, P, V, U):
    """``fn_gfmean.m``: ``A+`` at the mean of its posterior given ``A0``."""
    return np.column_stack([_mv(v, _mv(p, b[c])) for v, p, c in zip(V, P, _cuts(U))])


class A0Kernel:
    """Minus the log posterior kernel of the free parameters of ``A0`` (``fn_a0freefun.m``) and its gradient (``fn_a0freegrad.m``)."""

    def __init__(self, U, fss, H0inv):
        self.U, self.fss, self.H, self.cuts = U, float(fss), H0inv, _cuts(U)

    def value(self, b):
        tra = 0.0
        for H, c in zip(self.H, self.cuts):
            bj = b[c].reshape(-1, 1)
            tra += float(mul(mul(0.5 * bj, H, ta=True), bj)[0, 0])
        with np.errstate(divide="ignore", invalid="ignore"):
            return -self.fss * _sum(_log(lu_abs_diag(b2a(b, self.U)))) + tra

    def gradient(self, b):
        g = np.concatenate([_mv(H, b[c]) for H, c in zip(self.H, self.cuts)])
        B = inv(b2a(b, self.U).T)
        for j, (u, c) in enumerate(zip(self.U, self.cuts)):
            g[c] -= mul((self.fss * B[:, j]).reshape(-1, 1), u, ta=True).ravel() if not _rl.exact() else \
                [_dot(self.fss * B[:, j], u[:, i]) for i in range(u.shape[1])]
        return g

    def numerical_gradient(self, x):
        """``numgradcd.m``."""
        step = _pow(EPS, 1 / 3)
        sign = x / np.abs(x) if np.all(x) else 1.0
        dh = step * np.maximum(np.abs(x), 1.0) * sign
        dh = (x + dh) - x
        g, bad = np.zeros(x.size), False
        for i in range(x.size):
            up, down = x.copy(), x.copy()
            up[i], down[i] = x[i] + dh[i], x[i] - dh[i]
            v = self.value(up) - self.value(down)
            if abs(v) < 1e15:
                g[i] = v
            else:
                bad = True
        return g / (2 * dh), bad


@dataclass
class Mode:
    f: float
    x: np.ndarray
    g: np.ndarray
    H: np.ndarray
    itct: int
    fcount: int
    retcode: int


_MESSAGES = {1: "zero gradient", 6: "smallest step still improving too slow, reversed gradient", 5: "largest step still improving too fast",
             4: "back and forth on step length never finished", 2: "back and forth on step length never finished",
             3: "smallest step still improving too slow", 7: "warning: possible inaccuracy in H matrix"}


def _line_search(fun, x0, f0, g, badg, H, log):
    """``csminit.m``: ``(f, x, function evaluations, return code)``."""
    ANGLE, THETA, FCHANGE, MINLAMB, MINDFAC = .005, .3, 1000.0, 1e-9, .01
    x, fhat, fcount, lam = x0, f0, 0, 1.0
    gnorm = _norm(g)
    if gnorm < 1.e-12 and not badg:
        log("Norm of dx %10.5g" % 0)
        return fhat, x, fcount, 1
    dx = _mv(-H, g)
    dxnorm = _norm(dx)
    if dxnorm > 1e12:
        log("Near-singular H problem.")
        dx = dx * FCHANGE / dxnorm
    dfhat = _dot(dx, g)
    if not badg:
        a = -dfhat / (gnorm * dxnorm)
        if a < ANGLE:
            dx = dx - (ANGLE * dxnorm / gnorm + dfhat / (gnorm * gnorm)) * g
            dx = dx * dxnorm / _norm(dx)
            dfhat = _dot(dx, g)
            log("Correct for low angle: %g" % a)
    log("Predicted improvement: %18.9f" % (-dfhat / 2))
    factor, shrink, lam_max, lam_peak, f_peak = 3.0, True, math.inf, 0.0, f0
    while True:
        at = x0 + dx * lam
        f = fun(at)
        log("lambda = %10.5g; f = %20.7f" % (lam, f))
        if f < fhat:
            fhat, x = f, at
        fcount += 1
        if badg:
            shrinks, grows = f0 - f < 0, False
        else:
            shrinks = f0 - f < max(-THETA * dfhat * lam, 0.0)
            grows = lam > 0 and f0 - f > -(1 - THETA) * dfhat * lam
        done = False
        if shrinks and (lam > lam_peak or lam < 0):
            if lam > 0 and (not shrink or lam / factor <= lam_peak):
                shrink = True
                factor = _pow(factor, .6)
                while lam / factor <= lam_peak:
                    factor = _pow(factor, .6)
                if abs(factor - 1) < MINDFAC:
                    retcode, done = 2 if abs(lam) < 4 else 7, True
            if lam_peak < lam < lam_max:
                lam_max = lam
            lam = lam / factor
            if abs(lam) < MINLAMB:
                if lam > 0 and f0 <= fhat:
                    lam = -lam * _pow(factor, 6)
                else:
                    retcode, done = 6 if lam < 0 else 3, True
        elif (grows and lam > 0) or (shrinks and 0 < lam <= lam_peak):
            if shrink:
                shrink = False
                factor = _pow(factor, .6)
                if abs(factor - 1) < MINDFAC:
                    retcode, done = 4 if abs(lam) < 4 else 7, True
            if f < f_peak and lam > 0:
                f_peak, lam_peak = f, lam
                if lam_max <= lam_peak:
                    lam_max = lam_peak * factor * factor
            lam = lam * factor
            if abs(lam) > 1e20:
                retcode, done = 5, True
        else:
            retcode, done = 7 if factor < 1.2 else 0, True
        if done:
            log("Norm of dx %10.5g" % dxnorm)
            return fhat, x, fcount, retcode


def _bfgs(H, dg, dx, log):
    """``bfgsi.m``."""
    Hdg = _mv(H, dg)
    dgdx = _dot(dg, dx)
    if abs(dgdx) > 1e-12:
        return (H + (1 + _dot(dg, Hdg) / dgdx) * np.outer(dx, dx) / dgdx) - (np.outer(dx, Hdg) + np.outer(Hdg, dx)) / dgdx
    log("bfgs update failed.")
    return H


def csminwel(kernel, x0, crit, nit, rand, log=lambda *_: None):
    """``csminwel.m`` of Tao Zha's files with the analytic gradient of :class:`A0Kernel`, from the inverse Hessian ``eye``.  It is not
    Dynare's ``csminwel1.m`` (:func:`pydyn.estimation.csminwel`): the choice among the three line searches and the convergence test
    differ, and the last accepted gradient is kept when a step fails.  ``rand(n)``: uniform numbers for the direction after a cliff."""
    nx = x0.size
    f0 = kernel.value(x0)
    if f0 > 1e50:
        log("Bad initial parameter.")
        raise MatlabError("csminwel: Bad initial parameter.")
    grad = lambda at: (kernel.gradient(at), False)
    x, f, H, (g, badg) = x0, f0, np.eye(nx), grad(x0)
    itct = fcount = 0
    gh = None
    while True:
        log("-----------------\n-----------------\nf at the beginning of new iteration, %20.10f" % f)
        log("x = " + "".join("%15.8g" % v + ("\n" if i % 5 == 4 or i == nx - 1 else "") for i, v in enumerate(x)))
        itct += 1
        best = []                                                # (f, x, g, bad gradient, return code) of the line searches
        f1, x1, fc, rc1 = _line_search(kernel.value, x, f, g, badg, H, log)
        fcount += fc
        none = (f, x, None, True, 101)
        if rc1 == 1:
            best = [(f, x1, None, True, 1), (f, None, None, True, 1), (f, None, None, True, 1)]
        else:
            g1, bad1 = (None, True) if rc1 in (2, 4) else grad(x1)
            best.append((f1, x1, g1, bad1, rc1))
            if bad1:
                log("\n************************* Random search. *****************************************\n"
                    "************************* Random search. *****************************************\n")
                log("Cliff.  Perturbing search direction.")
                f2, x2, fc, rc2 = _line_search(kernel.value, x, f, g, badg, H + np.diag(np.diag(H) * rand(nx)), log)
                fcount += fc
                g2, bad2, third = None, True, none
                if f2 < f:
                    if rc2 not in (2, 4):
                        g2, bad2 = grad(x2)
                        log(f"badg2 = {int(bad2)}")
                    if bad2:
                        log("Cliff again.  Try traversing")
                        away = _norm(x2 - x1)
                        if not away < 1e-13:
                            slope = ((f2 - f1) / _pow(away, 2)) * (x2 - x1)
                            f3, x3, fc, rc3 = _line_search(kernel.value, x, f, slope, False, np.eye(nx), log)
                            fcount += fc
                            g3, bad3 = (None, True) if rc3 in (2, 4) else grad(x3)
                            if rc3 not in (2, 4):
                                log(f"badg3 = {int(bad3)}")
                            third = (f3, x3, g3, bad3, rc3)
                best += [(f2, x2, g2, bad2, rc2), third]
            else:
                best += [none, none]
        ih = next((i for i in (2, 1, 0) if best[i][0] < f and not best[i][3]), None)
        if ih is not None:
            log(f"ih = {ih + 1}")
            fh, xh, gh, badgh, rc = best[ih]
        else:
            ih = int(np.argmin([b[0] for b in best]))
            log(f"ih = {ih + 1}")
            fh, xh, _, _, rc = best[ih]
            if gh is None:                                       # later iterations keep the gradient of the last accepted point
                gh, _ = kernel.numerical_gradient(xh)
            badgh = True
        stuck = abs(fh - f) < crit
        if not badg and not badgh and not stuck:
            H = _bfgs(H, gh - g, xh - x, log)
        log("----\nImprovement on iteration %d = %18.9f" % (itct, f - fh))
        done = itct > nit or stuck
        if itct > nit:
            log("iteration count termination")
        elif stuck:
            log("improvement < crit termination")
        if rc in _MESSAGES:
            log(_MESSAGES[rc])
        f, x, g, badg = fh, xh, gh, badgh
        if done:
            return Mode(fh, xh, gh, H, itct, fcount, rc)


# ------------------------------------------------------------------------------------------------ the estimate
@dataclass
class Estimate:
    """What ``ms_sbvar_setup.m`` and ``msstart2.m`` compute before they part."""
    data: Data
    U: list
    V: list
    Pi: np.ndarray
    H0: np.ndarray
    Hp: np.ndarray
    post: Posterior
    A0: np.ndarray
    Aplus: np.ndarray
    A0inv: np.ndarray = None
    mode: Mode = None


def estimate(z, nlags, freq, mu, restrictions, bayesian, reduced_form, rng, log=lambda *_: None):
    """The posterior mode (the ML estimate without prior) of the constant-parameter SBVAR.  ``restrictions()`` gives ``(U, V)``;
    ``reduced_form``: the contemporaneous recursive reduced form, from the Cholesky factor of the posterior, without restrictions."""
    d = data_matrices(z, nlags)
    n = d.nvar
    if reduced_form:
        U, V = [np.eye(n)] * n, [np.eye(d.ncoef)] * n
    else:
        U, V = restrictions()
        if min(u.shape[1] for u in U) == 0:
            raise MatlabError("A0: restrictions give no free parameters in one of equations")
        if min(v.shape[1] for v in V) == 0:
            raise MatlabError("Aplus: Restrictions in give no free parameters in one of equations")
    Pi, H0, Hp = prior(freq, nlags, z, mu, bayesian) if bayesian else (None, None, None)
    post = posterior(d, U, V, Pi, H0, Hp)
    if reduced_form:
        A0inv = chol_upper(post.H0inv[0] / d.fss)
        A0 = inv(A0inv)
        return Estimate(d, U, V, Pi, H0, Hp, post, A0, mul(post.P[0], A0), A0inv)
    x0 = 10 * rng.rand(sum(u.shape[1] for u in U))
    m = csminwel(A0Kernel(U, d.fss, post.H0inv), x0, 1.0e-9, 10000, rng.rand, log)
    A0 = b2a(m.x, U)
    return Estimate(d, U, V, Pi, H0, Hp, post, A0, aplus(a2b(A0, U), post.P, V, U), None, m)
