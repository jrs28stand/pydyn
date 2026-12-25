# This file is part of pydyn.
#
# The algorithms are ports of Dynare 7.2's matlab/distributions/closed_skew_normal/*.m and matlab/distributions/gaussian/*.m,
# Copyright (C) 2015 Dietmar Bauer, 2022-2025 Gaygysyz Guljanov, Willi Mutschler, Mark Trede, 2025-2026 Dynare Team, and of
# mvncdf.m, bvncdf.m, mvtcdfqmc.m of the Octave package statistics 1.6.3, Copyright (C) 2008 Arno Onken, 2022-2023 Andreas
# Bertsatos; GPL-3.0-or-later.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The closed skew normal distribution, as Dynare 7.2 uses it for skewed shocks.

``CSN(mu, Sigma, Gamma, nu, Delta)`` of dimension ``p`` with ``q`` skewness dimensions is the law of ``W | Z >= 0`` with
``(W, Z)`` normal, mean ``(mu, -nu)`` and covariance ``[Sigma, Sigma Gamma'; Gamma Sigma, Delta + Gamma Sigma Gamma']``.

Ports, function by function: ``csn_update_specification.m`` (:func:`update_specification`: variances and skewness coefficients of
independent shocks to CSN parameters with mean zero), ``csn_prune_distribution.m``, ``csn_mean.m``, ``csn_variance.m``,
``csn_quantile.m``, ``rand_multivariate_csn.m``, ``csn_statespace_linear_transform.m``, ``csn_singular_to_csn_proper.m``,
``gaussian_log_mvncdf_mendell_elston.m``, ``gaussian_cdf_derivative.m``.  ``mvncdf`` is that of Octave's package statistics 1.6.3,
which Dynare calls under Octave (its own copy in ``missing/stats`` serves MATLAB only).

In Octave mode (:func:`pydyn.reflapack.exact`) every operation is made as Octave makes it; otherwise numpy's products and
factorisations do the same steps.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from . import _ckernel
from . import reflapack as _rl

__all__ = ["BOUND", "CSN", "CSNError", "update_specification", "log_mvncdf_mendell_elston", "mvncdf", "bvncdf", "prune", "mean", "variance",
           "quantile", "rand", "statespace_linear_transform", "Algebra", "algebra"]

EPS = np.finfo(float).eps
#: Places where Dynare 7.2 (or the Octave package it calls) looks wrong and no ruling has been given yet: pydyn does as Dynare under Octave
#: in both modes.  A key taken out of this set gives the default mode the corrected behaviour; with ``replicate_dynare_bugs`` Dynare's
#: behaviour stays.  See docs/SKEWED_SHOCKS.md.
AS_DYNARE = {
    "mvncdf_trace_scaling",             # statistics 1.6.3: Rho = sigma ./ (s * s') with a row s divides by the trace: wrong for 3 and more dimensions
    "mvncdf_filter_columns",            # skewed_kalman_mvnlogcdf = 'mvncdf': the filter passes columns, the package stops with 2 skewness dimensions
}
#: largest skewness coefficient (in absolute value) of a skew normal variable
BOUND = abs((math.sqrt(2) * (math.pi - 4)) / math.pow(math.pi - 2, 3 / 2))
MENDELL, MVNCDF = "gaussian_log_mvncdf_mendell_elston", "mvncdf"


class CSNError(ValueError):
    """An ``error()`` of the m-files (or of a function they call)."""


class CSN(NamedTuple):
    """``M_.csn``: the parameters of the shocks' distribution."""
    mu: np.ndarray
    Sigma: np.ndarray
    Gamma: np.ndarray
    nu: np.ndarray
    Delta: np.ndarray


# ------------------------------------------------------------------------------------------ matrix operations
class Algebra:
    """The matrix operations of the m-files: Octave's (``exact``) or numpy's."""

    def __init__(self, exact):
        self.exact = exact

    def mul(self, *mats):
        """``A * B * C ...`` from the left."""
        out = mats[0]
        for m in mats[1:]:
            out = _rl.mtimes(out, m) if self.exact else out @ m
        return out

    def rdiv(self, A, B):
        """``A / B``."""
        if self.exact:
            return np.asarray(_rl.mldivide(B.T, A.T), float).T
        return np.linalg.solve(B.T, A.T).T

    def inv(self, A):
        return _rl.inv(A) if self.exact else np.linalg.inv(A)

    def pinv(self, A, rtol=None):
        """``pinv(A)``: singular values up to ``max(size(A)) * sigma(1) * eps`` are taken as zero; with ``rtol``, those up to ``rtol *
        sigma(1)``."""
        if rtol is not None:
            U, s, Vt = np.linalg.svd(A, full_matrices=False)
            k = s > rtol * s[0]
            return (Vt[k].T / s[k]) @ U[:, k].T
        if self.exact:
            return _rl.pinv(A)
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        if not s.size or s[0] == 0:
            return np.zeros(A.shape[::-1])
        k = s >= max(A.shape) * s[0] * EPS
        return (Vt[k].T / s[k]) @ U[:, k].T

    def rcond(self, A):
        if self.exact:
            return _rl.rcond(A)
        with np.errstate(all="ignore"):
            try:
                return 1.0 / (np.linalg.norm(A, 1) * np.linalg.norm(np.linalg.inv(A), 1))
            except np.linalg.LinAlgError:
                return 0.0

    def cholesky_lower(self, A):
        """``chol(A, 'lower')``."""
        if self.exact:
            L, info = _rl._potrf_lower(np.asfortranarray(A))
            if info:
                raise CSNError("chol: input matrix must be positive definite")
            return np.tril(L)
        try:
            return np.linalg.cholesky(A)
        except np.linalg.LinAlgError:
            raise CSNError("chol: input matrix must be positive definite") from None


_EXACT, _NUMPY = Algebra(True), Algebra(False)


def algebra():
    return _EXACT if _rl.exact() else _NUMPY


# ------------------------------------------------------------------------------------------ specification of the shocks
def _pow(x, y):
    return math.pow(x, y)


def update_specification(Var, Skew) -> CSN:
    """``csn_update_specification.m``: independent skew normal shocks with covariance matrix ``Var`` (diagonal) and the skewness
    coefficients of ``Skew`` (rows ``i, j, k, value``, one-based); location such that their mean is zero."""
    Var = np.asarray(Var, float)
    n = Var.shape[0]
    Skew = np.asarray(Skew, float).reshape(-1, 4)
    out = CSN(np.zeros(n), Var.copy(), np.zeros((n, n)), np.zeros(n), np.eye(n))
    if not len(Skew):
        return out
    if np.any(Var - np.diag(np.diag(Var))):
        raise CSNError("csn_update_specification: Skewness is currently only supported for independent skew normally distributed shocks, i.e. "
                       "they cannot be correlated. Remove the corr parameters.")
    if np.any((Skew[:, 0] != Skew[:, 1]) | (Skew[:, 1] != Skew[:, 2])):
        raise CSNError("csn_update_specification: Skewness is currently only supported for independent skew normally distributed shocks, i.e. "
                       "there cannot be co-skewness between shocks.")
    root = math.sqrt(2 / math.pi)
    for row in Skew:
        j, value = int(row[0]) - 1, float(row[3])
        if not abs(value) > EPS:
            continue
        a = _pow(abs(value), 2 / 3)
        with np.errstate(all="ignore"):
            delta = math.sqrt(math.pi / 2 * a / (a + _pow((4 - math.pi) / 2, 2 / 3)))
            d2 = 1 - _pow(delta, 2)
            if d2 < 0:                                       # Octave goes on with complex numbers
                raise CSNError(f"the skewness coefficient {value:g} is beyond the bound of a skew normal distribution (+-{BOUND:.6f})")
            alpha = float(np.float64((1.0 if value > 0 else -1.0) * delta) / math.sqrt(d2))
            omega = math.sqrt(float(Var[j, j]) / (1 - 2 / math.pi * _pow(delta, 2)))
            out.Sigma[j, j] = _pow(omega, 2)
            out.Gamma[j, j] = np.float64(alpha) / omega
            out.mu[j] = np.float64(-omega * alpha) / math.sqrt(1 + _pow(alpha, 2)) * root
    return out


# ------------------------------------------------------------------------------------------ normal distribution functions
_ROOT2, _ROOT2PI = math.sqrt(2), math.sqrt(2 * math.pi)


def _exp(x):
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _log(x):
    return math.log(x) if x > 0 else (-math.inf if x == 0 else math.nan)


def _phid(z):
    return math.erfc(-z / _ROOT2) / 2


def _phip(z):
    return _exp(-_pow(z, 2) / 2) / _ROOT2PI


def _normpdf(x, sigma):
    """``normpdf(x, 0, sigma)`` of the statistics package."""
    if not (0 < sigma < math.inf):
        return math.nan
    return _pow(2 * math.pi, -1 / 2) * _exp(-_pow(x / sigma, 2) / 2) / sigma


def log_mvncdf_mendell_elston(Z, R, cutoff=(6.0, 38.0)):
    """``gaussian_log_mvncdf_mendell_elston.m``: the logarithm of the distribution function of a normal vector with mean zero and
    correlation matrix ``R`` at ``Z``, by the approximation of Mendell and Elston (1974)."""
    Z = np.array(Z, float).ravel()
    R = np.asarray(R, float)
    if Z.size > 2 and np.array_equal(R, R.T):                # the loop below in C (_ckernels/csn.c)
        res = _ckernel.mendell_elston(Z, R, cutoff, _rl.regroup())
        if res is not None:
            if res[1]:
                raise CSNError("erfc: not defined for complex matrix")
            return res[0]
    with np.errstate(all="ignore"):
        Z[Z > cutoff[0]] = cutoff[0]
        Z[Z < -cutoff[0]] = -cutoff[0]
        z = float(Z[0])
        cdf, pdf = _phid(z), _phip(z)
        out = _log(cdf)
        for _ in range(Z.size - 1):
            a = float(np.float64(pdf) / cdf)
            r = R[:, 0]
            tZ = Z + a * r
            tR = R - (r[:, None] * R[0, :]) * (a + z) * a
            d = np.diag(tR)
            if (d[1:] < 0).any():                       # sqrt() is complex: erfc stops
                raise CSNError("erfc: not defined for complex matrix")
            s = np.sqrt(d)
            Z = (tZ / s)[1:]
            R = (tR / (s[:, None] * s))[1:, 1:]
            Z[Z > cutoff[1]] = cutoff[1]
            Z[Z < -cutoff[1]] = -cutoff[1]
            z = float(Z[0])
            cdf, pdf = _phid(z), _phip(z)
            out += _log(cdf)
    return out


def standardised(cov, x):
    """``D = diag(1./sqrt(diag(cov)))``, ``(D*x, 0.5*(D*cov*D + (D*cov*D)'))``: the arguments of the approximation."""
    d = np.diag(cov)
    if (d < 0).any():                                   # complex in Octave, where erfc stops
        raise CSNError("erfc: not defined for complex matrix")
    with np.errstate(all="ignore"):
        s = 1.0 / np.sqrt(d)
        C = (s[:, None] * cov) * s
        return s * x, 0.5 * (C + C.T)


_GL = {3: ([0.1713244923791705, 0.3607615730481384, 0.4679139345726904], [0.9324695142031522, 0.6612093864662647, 0.2386191860831970]),
       6: ([.04717533638651177, 0.1069393259953183, 0.1600783285433464, 0.2031674267230659, 0.2334925365383547, 0.2491470458134029],
           [0.9815606342467191, 0.9041172563704750, 0.7699026741943050, 0.5873179542866171, 0.3678314989981802, 0.1252334085114692]),
       10: ([.01761400713915212, .04060142980038694, .06267204833410906, .08327674157670475, 0.1019301198172404, 0.1181945319615184,
             0.1316886384491766, 0.1420961093183821, 0.1491729864726037, 0.1527533871307259],
            [0.9931285991850949, 0.9639719272779138, 0.9122344282513259, 0.8391169718222188, 0.7463319064601508, 0.6360536807265150,
             0.5108670019508271, 0.3737060887154196, 0.2277858511416451, 0.07652652113349733])}


def _sq(x):
    return x * x


def _bvn_upper(dh, dk, r):
    """``calculate_bvncdf`` of bvncdf.m for one point: P(X1 > dh, X2 > dk) (Drezner and Wesolowsky, Genz)."""
    w, x = _GL[3 if abs(r) < 0.3 else 6 if abs(r) < 0.75 else 10]
    hk = dh * dk
    phi_dh, phi_dk = 0.5 * math.erfc(dh / _ROOT2), 0.5 * math.erfc(dk / _ROOT2)
    if abs(r) < 0.925:
        hs = (dh * dh + dk * dk) / 2
        asr = math.asin(r)
        s = 0.0
        for wi, xi in zip(w, x):
            s1, s2 = math.sin(asr * (1 - xi) / 2), math.sin(asr * (1 + xi) / 2)
            s += wi * _exp((s1 * hk - hs) / (1 - _sq(s1))) + wi * _exp((s2 * hk - hs) / (1 - _sq(s2)))
        bvn = s * asr / (4 * math.pi) + phi_dh * phi_dk
        return max(0.0, min(1.0, bvn))
    bvn = 0.0
    if r < 0:
        dk, hk = -dk, -hk
    if abs(r) < 1:
        as_ = (1 - r) * (1 + r)
        a = math.sqrt(as_)
        bs = _pow(dh - dk, 2)
        c, d = (4 - hk) / 8, (12 - hk) / 16
        asr = -(bs / as_ + hk) / 2
        if asr > -100:
            bvn = a * _exp(asr) * (1 - (c * (bs - as_)) * (1 - d * bs / 5) / 3 + (c * d) * _pow(as_, 2) / 5)
        b = math.sqrt(bs)
        if hk > -100:
            sp = math.sqrt(2 * math.pi) * (0.5 * math.erfc((b / a) / _ROOT2))
            bvn -= (_exp(-hk / 2) * sp) * b * (1 - c * bs * (1 - d * bs / 5) / 3)
        a = a / 2
        for i in (-1, 1):
            s = 0.0
            for wi, xi in zip(w, x):
                xs = _sq(a + a * i * xi)
                rs = math.sqrt(1 - xs)
                asr1 = -(bs / xs + hk) / 2
                on = 1.0 if asr1 > -100 else 0.0
                sp1 = 1 + c * xs * (1 + d * xs)
                ep1 = _exp(-hk * (1 - rs) / (2 * (1 + rs))) / rs
                s += a * wi * _exp(asr1 * on) * (ep1 * on - sp1 * on)
            bvn += s
        bvn = -bvn / (2 * math.pi)
    if r > 0:
        bvn += 0.5 * math.erfc(max(dh, dk) / _ROOT2)
    elif r < 0:
        bvn = -bvn + max(0.0, 0.5 * math.erfc(dh / _ROOT2) - 0.5 * math.erfc(dk / _ROOT2))
    return max(0.0, min(1.0, bvn))


def _is_pd(S):
    return (_rl.chol(S)[1] == 0) if _rl.exact() else _np_pd(S)


def _np_pd(S):
    try:
        np.linalg.cholesky(S)
        return True
    except np.linalg.LinAlgError:
        return False


def bvncdf(x, mu, Sigma):
    """``bvncdf(x, mu, sigma)`` of the statistics package at one point."""
    Sigma = np.asarray(Sigma, float)
    if not _is_pd(Sigma):
        raise CSNError("bvncdf: the covariance matrix is not positive definite and/or symmetric.")
    s1, s2 = float(Sigma[0, 0]), float(Sigma[1, 1])
    dh, dk = (float(x[0]) - float(mu[0])) / math.sqrt(s1), (float(x[1]) - float(mu[1])) / math.sqrt(s2)
    r = float(Sigma[0, 1]) / math.sqrt(s1 * s2)
    if math.isnan(dh) or math.isnan(dk):
        return math.nan
    if dh == -math.inf or dk == -math.inf:
        return 0.0
    if math.isinf(dh) and math.isinf(dk):
        return 1.0
    if math.isinf(dk):
        return 0.5 * math.erfc(-dh / _ROOT2)
    if math.isinf(dh):
        # (the package writes dh(dk == Inf) here, which is empty: an error of the assignment in Octave)
        raise CSNError("=: nonconformant arguments (op1 is 1x1, op2 is 0x0)")
    return _bvn_upper(-dh, -dk, r)


def _v(name, x):
    """An elementary function of an array: the C library's in Octave mode."""
    if _rl.exact():
        return np.array([getattr(math, name)(t) if name != "exp" else _exp(t) for t in x.ravel().tolist()]).reshape(x.shape)
    from scipy import special
    return special.erfc(x) if name == "erfc" else getattr(np, name)(x)


_ABSC = np.array([-0.9914553711208126, -0.9491079123427585, -0.8648644233597691, -0.7415311855993944, -0.5860872354676911,
                  -0.4058451513773972, -0.2077849550078985, 0.0, 0.2077849550078985, 0.4058451513773972, 0.5860872354676911,
                  0.7415311855993944, 0.8648644233597691, 0.9491079123427585, 0.9914553711208126])
_W15 = np.array([0.2293532201052922e-01, 0.6309209262997855e-01, 0.1047900103222502, 0.1406532597155259, 0.1690047266392679,
                 0.1903505780647854, 0.2044329400752989, 0.2094821410847278, 0.2044329400752989, 0.1903505780647854, 0.1690047266392679,
                 0.1406532597155259, 0.1047900103222502, 0.6309209262997855e-01, 0.2293532201052922e-01])
_W7 = np.array([0.1294849661688697, 0.2797053914892767, 0.3818300505051889, 0.4179591836734694, 0.3818300505051889, 0.2797053914892767,
                0.1294849661688697])


def _seq(x, axis=0):
    """Octave's ``sum``: from the first element to the last."""
    return np.cumsum(x, axis=axis).take(-1, axis=axis) if x.shape[axis] else np.zeros(np.delete(x.shape, axis))


def quadgk(f, a, b, abstol, maxint=650):
    """``quadgk(f, a, b, 'AbsTol', abstol, 'RelTol', 0)`` of Octave 8.4 between finite limits."""
    sign = 1.0
    if b < a:
        a, b, sign = b, a, -1.0
    k4 = (b - a) / 4

    def g(t):
        c = 3 - t * t
        return f(k4 * t * c + (b + a) / 2) * 3 * (b - a) / 4 * (1 - t * t)

    def rule(lo, hi):
        half, centre = (hi - lo) / 2, (lo + hi) / 2
        t = half[:, None] * _ABSC + centre[:, None]
        y = g(t)
        q = _seq(y * _W15, 1) * half
        return q, np.abs(_seq(y[:, 1::2] * _W7, 1) * half - q)
    grid = np.array([-1 + i * (2 / 10) for i in range(6)] + [1 - (10 - i) * (2 / 10) for i in range(6, 11)]) if _rl.exact() else np.linspace(-1, 1, 11)
    lo, hi = grid[:-1], grid[1:]
    qs, es = rule(lo, hi)
    q0, e0, q, err, first = float(_seq(qs)), float(_seq(es)), 0.0, 0.0, True
    while True:
        if not np.isfinite(qs).all() or e0 <= abstol:
            return sign * q0
        ok = np.abs(es) < abstol * np.abs(hi - lo) / 2
        if not first:
            q0, e0 = q + float(_seq(qs)), err + float(_seq(es))
        first = False
        q += float(_seq(qs[ok]))
        err += float(_seq(es[ok]))
        lo, hi = lo[~ok], hi[~ok]
        if not lo.size:
            return sign * q
        mid = (lo + hi) / 2
        lo, hi = np.concatenate([lo, mid]), np.concatenate([mid, hi])
        if lo.size > maxint:
            return sign * (q + float(_seq(qs)))
        qs, es = rule(lo, hi)


def _tvncdf(x, rho, tol):
    """``tvncdf`` of mvncdf.m: the trivariate case by adaptive quadrature (quadgk)."""
    k = int(np.argmax(np.abs(rho)))
    if k == 0:
        r21, r31, r32 = rho[2], rho[1], rho[0]
        x = (x[2], x[1], x[0])
    elif k == 1:
        r21, r31, r32 = rho[0], rho[2], rho[1]
        x = (x[1], x[0], x[2])
    else:
        r21, r31, r32 = rho
    phi = 0.5 * math.erfc(-x[0] / _ROOT2)
    p1 = phi * bvncdf(x[1:], (0.0, 0.0), [[1.0, r32], [r32, 1.0]])

    def part(rj, rk, bj, bk):
        if not abs(rj) > 0 or not (math.isfinite(x[0]) and math.isfinite(bj) and not math.isnan(bk)):
            return 0.0
        b1 = x[0]

        def f(theta):
            s = _v("sin", theta)
            c2 = _v("cos", theta) ** 2
            expon = ((b1 * s - bj) ** 2 / c2 + b1 ** 2) / 2
            sp = s * rk / rj
            num = bk * c2 - b1 * (sp - r32 * s) - bj * (r32 - s * sp)
            den = np.sqrt(c2 * (c2 - sp * sp - r32 * (r32 - 2 * s * sp)))
            return _v("exp", -expon) * (0.5 * _v("erfc", -(num / den) / _ROOT2))
        return quadgk(f, 0.0, math.asin(rj), tol / 3)
    return p1 + (part(r21, r31, x[1], x[2]) + part(r31, r21, x[2], x[1])) / (2 * math.pi)


_LATTICE = (173, 263, 397, 593, 907, 1361, 2053, 3079, 4621, 6947, 10427, 15641, 23473, 35221, 52837, 79259, 118891, 178349, 267523,
            401287, 601942, 902933, 1354471, 2031713)


def _erfcinv(x):
    if _rl.exact():
        from .octave_specfun import erfcinv
        return np.array([erfcinv(t) for t in x.tolist()])
    from scipy.special import erfcinv
    return erfcinv(x)


def _mvtcdfqmc(B, Rho, tol, rng, max_evals=1e7):
    """``mvtcdfqmc(-Inf, B, Rho, Inf, tol)`` of the statistics package: randomised quasi-Monte Carlo with a Niederreiter lattice
    (Genz and Bretz); draws 25 rows of uniforms from ``rng`` at each step."""
    if np.isnan(B).any():
        return math.nan
    keep = B != np.inf
    if (B == -np.inf).any():
        return 0.0
    if not keep.any():
        return 1.0
    B, Rho = B[keep], Rho[np.ix_(keep, keep)]
    m = len(B)
    # sort(B - A) with A = -Inf: every length is Inf, the order stays
    if _rl.exact():
        C, info = _rl.chol(Rho)
        if info:
            raise CSNError("chol: input matrix must be positive definite")
    else:
        C = algebra().cholesky_lower(Rho).T
    c = np.diag(C).copy()
    B, C = B / c, C / c
    dims = m - 1
    gen = np.array([_pow(2.0, i / (dims + 1)) for i in range(1, dims + 1)])

    def cdf(b):
        return 0.5 * _v("erfc", -b / _ROOT2)

    def integrand(w):
        first = 0.5 * math.erfc(-float(B[0]) / _ROOT2)
        rB = np.full(len(w), first)
        T, Y = rB, []
        for i in range(1, m):
            z = np.minimum(np.maximum(0.0 + rB * w[:, i - 1], EPS / 2), 1 - EPS / 2)
            Y.append(-_ROOT2 * _erfcinv(2 * z))
            s = np.zeros(len(w))
            for j, y in enumerate(Y):
                if C[j, i] != 0:
                    s = s + C[j, i] * y
            rB = cdf(B[i] - s)
            T = T * rB
        return float(_seq(T)) / len(T)
    p, sigsq, evals = 0.0, math.inf, 0
    for P in _LATTICE:
        if evals + 50 * P > max_evals:
            break
        q = np.arange(1, P + 1.0)[:, None] * gen
        est = np.empty(25)
        for rep in range(25):
            u = q + np.asarray(rng.rand((1, dims)), float).reshape(1, dims)
            w = np.abs(2 * (u - np.floor(u)) - 1)
            est[rep] = (integrand(w) + integrand(1 - w)) / 2
        evals += 50 * P
        mu = float(_seq(est)) / 25
        s2 = float(_seq((est - mu) ** 2)) / 24 / 25
        p = p + (mu - p) / (1 + s2 / sigsq)
        sigsq = s2 / (1 + s2 / sigsq)
        if 3.5 * math.sqrt(sigsq) < tol:
            break
    return p


def mvncdf(x, mu, Sigma, rng=None):
    """``mvncdf(x, mu, Sigma)`` of the statistics package for one point given as a ROW vector (the package takes a column for a
    sample of univariate points: the skewed Kalman filter's call, see :func:`mvncdf_column`)."""
    x, mu, S = np.asarray(x, float).ravel(), np.asarray(mu, float).ravel(), np.atleast_2d(np.asarray(Sigma, float))
    d = x.size
    if d == 0:                              # isempty(sigma): the product over no dimension
        return 1.0
    if S.shape != (d, d):
        raise CSNError("mvncdf: covariance matrix SIGMA does not match dimensions in data.")
    if not (_is_pd(S) if d > 1 else S[0, 0] > 0):
        raise CSNError("mvncdf: covariance matrix SIGMA must be positive semi-definite.")
    s = np.sqrt(np.diag(S))
    z = (x - mu) / s
    if d == 1:
        p = 0.5 * math.erfc(-float(z[0]) / _ROOT2) - 0.0
    elif d == 2:
        p = bvncdf(x, mu, S)
    elif d >= 26:
        raise CSNError("mvncdf: too many dimensions in data (limit = 25 columns).")
    else:
        # Rho = sigma ./ (s * s') with the ROW s: the scalar sum of the variances
        Rho = S / (float(_seq(s * s)) if "mvncdf_trace_scaling" in AS_DYNARE or _rl.exact() else np.outer(s, s))
        if d == 3:
            p = _tvncdf(tuple(z.tolist()), (float(Rho[1, 0]), float(Rho[2, 0]), float(Rho[2, 1])), 1e-8)
        else:
            if rng is None:
                raise CSNError("mvncdf: four and more dimensions need a random stream")
            p = _mvtcdfqmc(z, Rho, 1e-4, rng)
    return 0.0 if p < 0 else 1.0 if p > 1 else p


def mvncdf_column(x, mu, Sigma, rng=None):
    """``mvncdf(x, mu, Sigma)`` with ``x`` and ``mu`` columns, as kalman_filter_pruned_skewed.m calls it: the package reads a column
    as univariate points and stops when there are two or more."""
    n = np.size(x)
    if n > 1 and ("mvncdf_filter_columns" in AS_DYNARE or _rl.exact()):
        raise CSNError("mvncdf: MU must be a scalar if SIGMA is a vector.")
    return mvncdf(x, mu, Sigma, rng)


# ------------------------------------------------------------------------------------------ closed skew normal distribution
def prune(Sigma, Gamma, nu, Delta, tol, zero=None):
    """``csn_prune_distribution.m``: drops the skewness dimensions whose correlations with the normal ones are all below ``tol``.
    Returns ``(Sigma, Gamma, nu, Delta)``.  ``zero`` (not in Dynare): a mask of the normal variables whose variance is zero but for
    rounding, so that their correlations mean nothing."""
    al = algebra()
    p = Sigma.shape[0]
    if Gamma.shape[0] == 0:
        return Sigma, Gamma, nu, Delta
    with np.errstate(all="ignore"):
        GS = al.mul(Gamma, Sigma)
        SG = al.mul(Sigma, Gamma.T)
        lower = 0.5 * (GS + SG.T)                       # the block of 0.5*(P + P') that is used
        dz = np.diag(Delta + al.mul(GS, Gamma.T))
        s = 1.0 / np.sqrt(np.abs(np.concatenate([np.diag(Sigma), dz])))
        R = np.abs((s[p:, None] * lower) * s[:p])
        if zero is not None:
            R[:, zero] = 0.0
        keep = ~(np.fmax.reduce(R, axis=1) < tol) if p else np.ones(len(dz), bool)
    if keep.all():
        return Sigma, Gamma, nu, Delta
    return Sigma, Gamma[keep], nu[keep], Delta[np.ix_(keep, keep)]


def _probability(x, cov, mvnlogcdf, rng, mean=0.0):
    """The distribution function of ``N(mean, cov)`` at ``x`` by the function named ``mvnlogcdf``."""
    if mvnlogcdf == MENDELL:
        return _exp(log_mvncdf_mendell_elston(*standardised(cov, x - mean)))
    if mvnlogcdf == MVNCDF:
        return mvncdf(x, np.broadcast_to(mean, np.shape(x)), cov, rng)
    raise CSNError(f"unknown function to compute the Gaussian cdf: {mvnlogcdf}")


def mean(mu, Sigma, Gamma, nu, Delta, mvnlogcdf=MENDELL, rng=None):
    """``csn_mean.m``: the expectation (Dominguez-Molina, Gonzalez-Farias and Gupta 2003, p. 10)."""
    al = algebra()
    q = Delta.shape[0]
    if q == 0:
        return mu + np.zeros(len(mu))
    D1 = Delta + al.mul(Gamma, Sigma, Gamma.T)
    der = _ckernel.csn_gradient(D1, nu, _rl.regroup()) if mvnlogcdf == MENDELL else None
    ix = np.arange(q if der is None else 0)
    der = np.empty(q) if der is None else der
    for j in ix:
        o = ix != j
        n2, nq = -nu[o], -float(nu[j])
        djj = float(D1[j, j])
        with np.errstate(all="ignore"):
            col = D1[o, j]
            cond_mean = (col * nq) / djj
            cond_var = D1[np.ix_(o, o)] - (col / djj)[:, None] * D1[j, o]
            t1 = _normpdf(nq, math.sqrt(djj) if djj >= 0 else math.nan)
        t2 = 1.0 if q == 1 else _probability(n2, cond_var, mvnlogcdf, rng, cond_mean)
        der[j] = t1 * t2
    D1 = 0.5 * (D1 + D1.T)
    t3 = _probability(0.0 - nu, D1, mvnlogcdf, rng) if mvnlogcdf == MENDELL else mvncdf(np.zeros(q), nu, D1, rng)
    with np.errstate(all="ignore"):
        return mu + al.mul(al.mul(Sigma, Gamma.T), (der / t3)[:, None]).ravel()


def _cdf_derivative(mu, Sigma, k, mvnlogcdf, rng):
    """``gaussian_cdf_derivative.m``."""
    o = np.arange(len(mu)) != k
    x, xk = -mu[o], -float(mu[k])
    skk = float(Sigma[k, k])
    mult = Sigma[o, k] / skk
    cond_mean = mult * xk
    cond_var = Sigma[np.ix_(o, o)] - mult[:, None] * Sigma[k, o]
    t1 = _normpdf(xk - 0.0, math.sqrt(skk))
    t2 = 1.0 if not o.any() else (_probability(x - cond_mean, cond_var, mvnlogcdf, rng) if mvnlogcdf == MENDELL
                                  else mvncdf(x, cond_mean, cond_var, rng))
    return t1, t2, xk, skk, x - cond_mean, cond_var, mult


def variance(Sigma, Gamma, nu, Delta, mvnlogcdf=MENDELL, rng=None):
    """``csn_variance.m``: the covariance matrix."""
    al = algebra()
    q = Delta.shape[0]
    D2 = Delta + al.mul(Gamma, Sigma, Gamma.T)
    D2 = 0.5 * (D2 + D2.T)
    first, second = np.zeros(q), np.zeros((q, q))
    for i in range(q):
        t1, t2, x1, c1, x2, c2, mult = _cdf_derivative(nu, D2, i, mvnlogcdf, rng)
        first[i] = t1 * t2
        for j in range(q):
            if i != j:
                e1, e2 = _cdf_derivative(-x2, c2, j - (i < j), mvnlogcdf, rng)[:2]
                second[i, j] = t1 * e1 * e2
            else:
                e3 = -x1 / c1 * t1 * t2
                e4 = np.array([math.prod(_cdf_derivative(-x2, c2, k, mvnlogcdf, rng)[:2]) for k in range(q - 1)])
                e5 = float(al.mul((t1 * e4)[None, :], -mult[:, None])[0, 0]) if q > 1 else 0.0
                second[j, j] = e3 + e5
    t3 = _probability(0.0 - nu, D2, mvnlogcdf, rng) if mvnlogcdf == MENDELL else mvncdf(np.zeros(q), nu, D2, rng)
    psi, Lam = first / t3, second / t3
    Lam = 0.5 * (Lam + Lam.T)
    SG = al.mul(Sigma, Gamma.T)
    pp = psi[:, None] * psi
    return Sigma + al.mul(SG, Lam, Gamma, Sigma) - al.mul(SG, pp, Gamma, Sigma)


def quantile(alph, mu, Sigma, Gamma, nu, Delta, mvnlogcdf=MENDELL, optim_fct="lsqnonlin", rng=None):
    """``csn_quantile.m``: the quantile of a univariate variable (dependable there only, as Dynare warns)."""
    mu, nu = np.atleast_1d(np.asarray(mu, float)).ravel(), np.atleast_1d(np.asarray(nu, float)).ravel()
    Sigma, Gamma, Delta = (np.atleast_2d(np.asarray(x, float)) for x in (Sigma, Gamma, Delta))
    al = algebra()
    p, q = Sigma.shape[0], Delta.shape[0]
    if p > 1 or q > 1:
        import warnings
        warnings.warn("'csn_quantile' works reliably only in the univarite case,as there is no consensus on multivariate extensions of "
                      "quantiles.\n          Results for quantiles are most likely wrong!", stacklevel=2)
    cov = al.mul(-Sigma, Gamma.T)
    V1 = Delta - al.mul(Gamma, cov)
    V2 = np.block([[Sigma, cov], [cov.T, V1]])
    la = math.log(alph)
    if mvnlogcdf == MENDELL:
        cdf1 = log_mvncdf_mendell_elston(*standardised(V1, 0.0 - nu))
        centre = np.concatenate([mu, nu])

        def resid(x):
            return log_mvncdf_mendell_elston(*standardised(V2, np.concatenate([x, np.zeros(q)]) - centre)) - cdf1 - la
    elif mvnlogcdf == MVNCDF:
        cdf1 = _log(mvncdf(np.zeros(q), nu, V1, rng))
        centre = np.concatenate([mu, nu])

        def resid(x):
            return _log(mvncdf(np.concatenate([x, np.zeros(q)]), centre, V2, rng)) - cdf1 - la
    else:
        raise CSNError(f"unknown function to compute the Gaussian cdf: {mvnlogcdf}")
    if optim_fct == "lsqnonlin":
        from .lsqnonlin import lsqnonlin
        return np.asarray(lsqnonlin(lambda x: np.array([resid(np.asarray(x, float).ravel())]), mu, None, None,
                                    {"MaxIter": 10000, "MaxFunEvals": 10000, "Display": "off"})[0], float).ravel()

    def square(x):
        return _pow(resid(np.asarray(x, float).ravel()), 2)
    if optim_fct == "fminunc":
        from .fminunc import fminunc
        return np.asarray(fminunc(square, mu, max_iter=10000, max_fun_evals=10000, tol_fun=1e-7, tol_x=1e-7)[0], float).ravel()
    if optim_fct == "fminsearch":
        from .fminsearch import fminsearch
        return np.asarray(fminsearch(square, mu, max_iter=10000, max_fun_evals=10000)[0], float).ravel()
    raise CSNError(f"csn_quantile: unknown minimization function {optim_fct}")


def _apply(L, z):
    """``L * z`` column by column of ``L`` (reference dgemv and dgemm), for the columns of ``z``."""
    if not _rl.exact():
        return L @ z
    out = np.zeros((L.shape[0], z.shape[1]))
    for j in range(L.shape[1]):
        k = np.flatnonzero(L[:, j])
        out[k] += L[k, j][:, None] * z[j]
    return out


def rand(n, mu, Sigma, Gamma, nu, Delta, rng):
    """``rand_multivariate_csn.m``: ``n`` draws (columns).  Each needs normals until all ``q`` skewness variables are positive; the
    normals are taken from ``rng`` in Dynare's order, in blocks."""
    al = algebra()
    mu, nu = np.asarray(mu, float).ravel(), np.asarray(nu, float).ravel()
    q = len(nu)
    S2 = Delta + al.mul(Gamma, Sigma, Gamma.T)
    L = al.cholesky_lower(S2)
    v = np.empty((q, n))
    done = 0
    while done < n:                                      # a draw needs one try at least: n - done tries are never too many
        k = n - done
        z = np.asarray(rng.randn((q, k)), float).reshape(q, k)
        d = -nu[:, None] + _apply(L, z)
        d = d[:, (d >= 0).all(axis=0)]
        v[:, done:done + d.shape[1]] = d
        done += d.shape[1]
    tmp = al.rdiv(al.mul(Sigma, Gamma.T), S2)
    E = mu[:, None] + _apply(tmp, v + nu[:, None])
    Var = Sigma - al.mul(tmp, Gamma, Sigma)
    L = al.cholesky_lower(Var)
    return E + _apply(L, np.asarray(rng.randn((len(mu), n)), float).reshape(len(mu), n))


# ------------------------------------------------------------------------------------------ linear transformation
def _proper(Sigma, Gamma, tol):
    """``csn_singular_to_csn_proper.m`` with ``hmdel = 0``: ``(S_hat, Lambda_hat, Gamma_hat)``."""
    if _rl.exact():
        S, Lam = _rl.schur(Sigma)
    else:
        w, S = np.linalg.eigh(Sigma)
        Lam = np.diag(w)
    k = np.diag(Lam) > tol
    S = S[:, k]
    return S, Lam[np.ix_(k, k)], algebra().mul(Gamma, S)


def statespace_linear_transform(G, mu, Sigma, Gamma, nu, Delta):
    """``csn_statespace_linear_transform.m``: the law of ``G * x`` for ``x`` with the given parameters, also for a singular ``Sigma``
    or a rank deficient ``G``.  Returns ``(mu, Sigma, Gamma, nu, Delta)``."""
    al = algebra()
    tol = 1e-8
    mu_tr = al.mul(G, mu[:, None]).ravel()
    S_tr = al.mul(G, Sigma, G.T)
    if al.rcond(Sigma) < 1e-10:
        S_hat, Sigma, Gamma = _proper(Sigma, Gamma, tol)
        G = al.mul(G, S_hat)
    nr, nc = G.shape
    singular = al.rcond(al.mul(G.T, G)) < 1e-8 if nr > nc else al.rcond(S_tr) < 1e-8
    if singular:                                          # csn_statespace_linear_transform_rank_deficient
        if _rl.exact():
            U, s, Vt = _rl.svd_full(G)
        else:
            U, s, Vt = np.linalg.svd(G, full_matrices=False)
        k = np.flatnonzero(np.abs(s) > tol)
        S, T, lam = np.asfortranarray(U[:, k]), np.asfortranarray(Vt[k].T), s[k]
        M = al.mul(T.T, Sigma, T)
        M2 = al.mul(Gamma, Sigma)
        M3 = al.rdiv(al.mul(M2, T), M)
        G_tr = al.mul(al.rdiv(M3 / lam, al.mul(S.T, S)), S.T)
        D_tr = Delta + al.mul(M2, Gamma.T) - al.mul(M3, T.T, Sigma, Gamma.T)
        return mu_tr, S_tr, G_tr, nu, D_tr
    if nr >= nc:                                          # csn_statespace_linear_transform_full_rank
        if nr == nc:
            return mu_tr, S_tr, al.rdiv(Gamma, G), nu, Delta
        return mu_tr, S_tr, al.mul(al.rdiv(Gamma, al.mul(G.T, G)), G.T), nu, Delta
    M = al.rdiv(al.mul(Sigma, G.T), S_tr)
    G_tr = al.mul(Gamma, M)
    return mu_tr, S_tr, G_tr, nu, Delta + al.mul(Gamma, Sigma, Gamma.T) - al.mul(Gamma, M, G, Sigma, Gamma.T)
