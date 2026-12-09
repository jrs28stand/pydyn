# This file is part of pydyn.
#
# It follows, and in places is a Python port of, matlab/estimation/{set_prior, priordens}.m and matlab/distributions/*.m from Dynare 7.2
# (Copyright (C) 2003-2026 Dynare Team, https://www.dynare.org), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Prior distributions with Dynare's parameterisations.

Shape codes are those of the preprocessor / ``bayestopt_.pshape``:
1 beta, 2 gamma, 3 normal, 4 inverse gamma type 1, 5 uniform, 6 inverse gamma type 2, 8 Weibull
(0 means "no prior": maximum likelihood).

The hyper-parameter mapping follows ``set_prior.m`` and the ``*_specification.m`` helpers of
Dynare 7.2; the log density follows ``priordens.m`` and the ``lpdf*.m`` files.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize

from ._lazy import stats
from scipy.special import betaln, gammaln

from . import reflapack as _rl

SHAPE_NAMES = {0: "none", 1: "beta", 2: "gamma", 3: "normal", 4: "inv_gamma1", 5: "uniform",
               6: "inv_gamma2", 8: "weibull"}
SHAPE_CODES = {v: k for k, v in SHAPE_NAMES.items()}
SHAPE_CODES.update(inv_gamma=4, invgamma=4, invgamma1=4, invgamma2=6, beta_pdf=1, gamma_pdf=2,
                   normal_pdf=3, inv_gamma_pdf=4, inv_gamma1_pdf=4, uniform_pdf=5, inv_gamma2_pdf=6,
                   weibull_pdf=8)


class PriorError(ValueError):
    pass


# ------------------------------------------------------------------ (mean, variance) -> hyper-parameters
def beta_specification(mu, sigma2, lb=0.0, ub=1.0):
    """Shape parameters (a, b) of a beta distribution on [lb, ub]."""
    if mu < lb or mu > ub:
        raise PriorError(f"beta prior: mean {mu} outside [{lb}, {ub}]")
    length = ub - lb
    mu = (mu - lb) / length
    sigma2 = sigma2 / (length * length)
    if sigma2 > (1 - mu) * mu:
        raise PriorError(f"beta prior: the std has to be smaller than {np.sqrt((1 - mu) * mu) * length}")
    a = (1 - mu) * mu * mu / sigma2 - mu
    b = a * (1 / mu - 1)
    return a, b


def gamma_specification(mu, sigma2, lb=0.0):
    """Shape a and scale b of a gamma distribution shifted by lb."""
    if mu < lb:
        raise PriorError(f"gamma prior: mean {mu} below the lower bound {lb}")
    if np.isinf(sigma2):
        raise PriorError("gamma prior: the variance has to be finite")
    mu = mu - lb
    b = sigma2 / mu
    return mu / b, b


def _ig1fun(nu, mu2, sigma2):
    return np.log(2 * mu2) - np.log((sigma2 + mu2) * (nu - 2)) + 2 * (gammaln(nu / 2) - gammaln((nu - 1) / 2))


def inverse_gamma_specification(mu, sigma2, lb=0.0, type=1):
    """(s, nu) of an inverse gamma distribution of type 1 or 2, shifted by lb."""
    if sigma2 <= 0:
        raise PriorError("inverse gamma prior: the variance must be positive")
    if mu <= lb:
        raise PriorError(f"inverse gamma prior: mean {mu} must be above the lower bound {lb}")
    sigma = np.sqrt(sigma2)
    mu2 = (mu - lb) * (mu - lb)
    if type == 2:
        nu = 2 * (2 + mu2 / sigma2)
        s = 2 * mu * (1 + mu2 / sigma2)          # sic: Dynare uses mu here, not mu-lb
        return s, nu
    if type != 1:
        raise PriorError("inverse gamma prior: type must be 1 or 2")
    if not np.isfinite(sigma2):
        return 2 * mu2 / np.pi, 2.0
    # Dynare's bracketing bisection
    nu = np.sqrt(2 * (2 + mu2 / sigma2))
    nu2, nu1 = 2 * nu, 2.0
    err, err2 = _ig1fun(nu, mu2, sigma2), _ig1fun(nu2, mu2, sigma2)
    if err2 > 0:
        while nu2 < 1e12:
            nu1, nu2 = nu2, nu2 * 2
            err2 = _ig1fun(nu2, mu2, sigma2)
            if err2 < 0:
                break
        if err2 > 0:
            raise PriorError("inverse gamma prior: no interval with a sign change; the prior variance "
                             "is probably too small compared with the prior mean")
    while abs(nu2 / nu1 - 1) > 1e-14:
        if err > 0:
            nu1 = nu
            if nu < nu2:
                nu = nu2
            else:
                nu = 2 * nu
                nu2 = nu
        else:
            nu2 = nu
        nu = (nu1 + nu2) / 2
        err = _ig1fun(nu, mu2, sigma2)
    s = (sigma2 + mu2) * (nu - 2)
    if abs(np.log(mu - lb) - np.log(np.sqrt(s / 2)) - gammaln((nu - 1) / 2) + gammaln(nu / 2)) > 1e-7 \
            or abs(sigma - np.sqrt(s / (nu - 2) - (mu - lb) * (mu - lb))) > 1e-7:
        raise PriorError("inverse gamma prior: failed in solving for the hyper-parameters")
    return s, nu


def _sign(v):
    return 0.0 if v == 0 else (math.copysign(1.0, v) if v == v else v)


def octave_fminbnd(fcn, a, b, tolx=1e-4, maxiter=500, maxfev=500):
    """Octave 8.4's ``fminbnd.m`` (golden section and parabolic interpolation, default options), statement for statement:
    returns ``(x, fval, info)``.  (Octave's fminbnd.m is GPL-3.0-or-later, Copyright (C) 2008-2023 The Octave Project
    Developers.)"""
    info = niter = nfev = 0
    c = 0.5 * (3 - math.sqrt(5))
    v = a + c * (b - a)
    w = x = v
    e = 0.0
    d = 0.0
    fv = fw = fval = fcn(x)
    nfev += 1
    sqrteps = np.finfo(float).eps
    while niter < maxiter and nfev < maxfev:
        xm = 0.5 * (a + b)
        tol = 2 * sqrteps * abs(x) + tolx / 3
        if abs(x - xm) <= (2 * tol - 0.5 * (b - a)):
            info = 1
            break
        if abs(e) > tol:
            dogs = False
            r = (x - w) * (fval - fv)
            q = (x - v) * (fval - fw)
            p = (x - v) * q - (x - w) * r
            q = 2 * (q - r)
            p *= -_sign(q)
            q = abs(q)
            r = e
            e = d
            if abs(p) < abs(0.5 * q * r) and p > q * (a - x) and p < q * (b - x):
                d = p / q
                u = x + d
                if min(u - a, b - u) < 2 * tol:
                    d = tol * (_sign(xm - x) + (xm == x))
            else:
                dogs = True
        else:
            dogs = True
        if dogs:
            e = (a - x) if x >= xm else (b - x)
            d = c * e
        u = x + max(abs(d), tol) * (_sign(d) + (d == 0))
        fu = fcn(u)
        niter += 1
        nfev += 1
        if fu < fval:
            if u < x:
                b = x
            else:
                a = x
            v, fv = w, fw
            w, fw = x, fval
            x, fval = u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
    return x, fval, info


def octave_fzero(fcn, x0, tolx=np.finfo(float).eps, maxiter=np.inf, maxfev=np.inf):
    """Octave 8.4's ``fzero.m`` (Alefeld, Potra and Shi's algorithm 4.2, as Octave writes it) from one starting point,
    default options, statement for statement: returns ``(x, fval, info)``.  (GPL-3.0-or-later, Copyright (C) 2008-2023
    The Octave Project Developers.)"""
    mu = 0.5
    info = niter = 0
    a = float(x0)
    fa = fcn(a)
    nfev = 1
    aa = (0.1 if a == 0 else _sign(a) * 0.1) if abs(a) < .001 else a
    b = fb = np.nan
    for srch in (-.01, +.025, -.05, +.10, -.25, +.50, -1, +2.5, -5, +10, -50, +100, -500, +1000):
        b = aa + aa * srch
        fb = fcn(b)
        nfev += 1
        if _sign(fa) * _sign(fb) <= 0:
            break
    if b < a:
        a, b, fa, fb = b, a, fb, fa
    if not (_sign(fa) * _sign(fb) <= 0):
        raise PriorError("fzero: not a valid initial bracketing")
    slope0 = (fb - fa) / (b - a)
    if fa == 0:
        b, fb = a, fa
    elif fb == 0:
        a, fa = b, fb
    itype = 1
    if abs(fa) < abs(fb):
        u, fu = a, fa
    else:
        u, fu = b, fb
    macheps = np.finfo(float).eps
    d = e = u
    fd = fe = fu
    mba = mu * (b - a)
    x = fval = np.nan
    c = np.nan
    while niter < maxiter and nfev < maxfev:
        if itype == 1:
            if b - a <= 2 * (2 * abs(u) * macheps + tolx):
                x, fval = u, fu
                info = 1
                break
            if abs(fa) <= 1e3 * abs(fb) and abs(fb) <= 1e3 * abs(fa):
                c = u - (a - b) / (fa - fb) * fu
            else:
                c = 0.5 * (a + b)
            d, fd = u, fu
            itype = 5
        elif itype in (2, 3):
            ll = len(set([fa, fb, fd, fe]))
            if ll == 4:
                q11 = (d - e) * fd / (fe - fd)
                q21 = (b - d) * fb / (fd - fb)
                q31 = (a - b) * fa / (fb - fa)
                d21 = (b - d) * fd / (fd - fb)
                d31 = (a - b) * fb / (fb - fa)
                q22 = (d21 - q11) * fb / (fe - fb)
                q32 = (d31 - q21) * fa / (fd - fa)
                d32 = (d31 - q21) * fd / (fd - fa)
                q33 = (d32 - q22) * fa / (fe - fa)
                c = a + q31 + q32 + q33
            if ll < 4 or _sign(c - a) * _sign(c - b) > 0:
                a0 = fa
                a1 = (fb - fa) / (b - a)
                a2 = ((fd - fb) / (d - b) - a1) / (d - a)
                c = a - a0 / a1
                if a2 != 0:
                    c = a - a0 / a1
                    for _ in range(itype):
                        pc = a0 + (a1 + a2 * (c - b)) * (c - a)
                        pdc = a1 + a2 * (2 * c - a - b)
                        if pdc == 0:
                            c = a - a0 / a1
                            break
                        c -= pc / pdc
            itype += 1
        elif itype == 4:
            c = u - 2 * (b - a) / (fb - fa) * fu
            if abs(c - u) > 0.5 * (b - a):
                c = 0.5 * (b + a)
            itype = 5
        elif itype == 5:
            c = 0.5 * (b + a)
            itype = 2
        delta = 2 * 0.7 * (2 * abs(u) * macheps + tolx)
        if (b - a) <= 2 * delta:
            c = (a + b) / 2
        else:
            c = max(a + delta, min(b - delta, c))
        x = c
        fval = fc = fcn(c)
        niter += 1
        nfev += 1
        if _sign(fc - fa) * _sign(fc - fb) >= 0:
            fe = fc
        else:
            e, fe = d, fd
        if _sign(fa) * _sign(fc) < 0:
            d, fd = b, fb
            b, fb = c, fc
        elif _sign(fb) * _sign(fc) < 0:
            d, fd = a, fa
            a, fa = c, fc
        elif fc == 0:
            a = b = c
            fa = fb = fc
            info = 1
            break
        else:
            raise PriorError("fzero: zero point is not bracketed")
        if abs(fa) < abs(fb):
            u, fu = a, fa
        else:
            u, fu = b, fb
        if b - a <= 2 * (2 * abs(u) * macheps + tolx):
            info = 1
            break
        if itype == 5 and (b - a) <= mba:
            itype = 2
        if itype == 2:
            mba = mu * (b - a)
    if info == 1:
        if (b - a) != 0 and abs((fb - fa) / (b - a) / slope0) > max(1e6, 0.5 / (macheps + tolx)):
            info = -5
    return x, fval, info


def weibull_specification(mu, sigma2, lb=0.0):
    """(shape, scale) of a Weibull distribution shifted by lb: ``weibull_specification.m`` (``fminbnd`` of the squared
    moment equation on [1e-9, 100], then ``fzero`` from there; Octave's routines, ported, with Octave's ``gammaln``,
    ``log`` and ``gamma``), so that the hyper-parameters are Dynare's to the last bit."""
    if mu < lb:
        raise PriorError(f"Weibull prior: mean {mu} below the lower bound {lb}")
    if np.isinf(sigma2):
        raise PriorError("Weibull prior: the variance has to be finite")
    mu = mu - lb
    mu2 = mu * mu

    def eqn(k):
        return _gammaln(1 + 2. / k) - 2 * _gammaln(1 + 1. / k) - _log(1 + sigma2 / mu2)

    def eqn2(k):
        v = eqn(k)
        return v * v
    kstar = octave_fminbnd(eqn2, 1e-9, 100)[0]
    shape, _, exitflag = octave_fzero(eqn, kstar)
    if exitflag < 1:
        return np.nan, np.nan
    scale = mu / _rl.tgamma(1 + 1 / shape)
    return shape, scale


def uniform_specification(m, s, p3, p4):
    """Return (mean, std, lower, upper)."""
    if not (np.isnan(p3) or np.isnan(p4)):
        if not (np.isnan(m) and np.isnan(s)):
            raise PriorError("uniform prior: with lower and upper bounds given, leave mean and std empty")
        return (p3 + p4) / 2, (p4 - p3) / np.sqrt(12), p3, p4
    if not (np.isfinite(m) and np.isfinite(s)):
        raise PriorError("uniform prior: mean or standard deviation is not finite")
    return m, s, m - s * np.sqrt(3), m + s * np.sqrt(3)


# ------------------------------------------------------------------ log densities (lpdf*.m)
# Scalars, with Octave's elementary functions: the C library's log and lgamma (Octave's log and gammaln), and Octave's betaln.m
# (gammaln(a) + gammaln(b) - gammaln(a + b)); numpy's log and scipy's gammaln/betaln differ from them in the last bits.
def _log(x):
    x = float(x)
    return math.log(x) if x > 0 else float(np.log(x))


def _gammaln(a):
    return _rl.lgamma(a)


def _betaln(a, b):
    return _gammaln(a) + _gammaln(b) - _gammaln(a + b)


def lpdf_beta(x, a, b, aa=0.0, bb=1.0):
    if not (x - aa > 0 and x - bb < 0):
        return -np.inf
    return -_betaln(a, b) + (a - 1) * _log(x - aa) + (b - 1) * _log(bb - x) - (a + b - 1) * _log(bb - aa)


def lpdf_gamma(x, a, b):
    if not x > 0:
        return -np.inf
    return -_gammaln(a) - a * _log(b) + (a - 1) * _log(x) - x / b


def lpdf_normal(x, a, b):
    return -_log(b) - 0.5 * _log(2 * math.pi) - 0.5 * ((x - a) / b) * ((x - a) / b)


def lpdf_ig1(x, s, nu):
    if not x > 0:
        return -np.inf
    return _log(2) - _gammaln(0.5 * nu) - 0.5 * nu * (_log(2) - _log(s)) - (nu + 1) * _log(x) - 0.5 * s / (x * x)


def lpdf_ig2(x, s, nu):
    if not x > 0:
        return -np.inf
    return -_gammaln(0.5 * nu) - (0.5 * nu) * (_log(2) - _log(s)) - 0.5 * (nu + 2) * _log(x) - 0.5 * s / x


def lpdf_weibull(x, a, b, c=0.0):
    """Shape a, scale b, location c. Reproduces ``lpdfgweibull.m``, including its value of 1.0
    (instead of ``-log(b)``) at ``x == c`` when the shape is one."""
    if not x - c >= 0:
        return -np.inf
    if abs(a - 1) < 1e-12 and x - c < 1e-12:
        return 1.0
    x0 = x - c
    with np.errstate(divide="ignore"):
        return _log(a) - a * _log(b) + (a - 1) * _log(x0) - (x0 / b) ** a


# ------------------------------------------------------------------ a set of independent priors
class Prior:
    """Independent priors for a parameter vector, as in Dynare's ``bayestopt_``.

    ``shape`` holds the integer codes, ``p1``/``p2`` prior mean and standard deviation, ``p3``/``p4``
    the bounds of the generalised distributions (NaN for the defaults). After construction
    ``p6``/``p7`` hold the hyper-parameters exactly as ``set_prior.m`` computes them:

    ======== ===================== =====================
    shape    p6                    p7
    ======== ===================== =====================
    beta     a                     b
    gamma    shape                 scale
    normal   mean                  standard deviation
    inv_g 1  s                     nu
    uniform  lower bound           upper bound
    inv_g 2  s                     nu
    weibull  shape                 scale
    ======== ===================== =====================
    """

    def __init__(self, shape, p1, p2, p3=None, p4=None, names=None):
        n = len(shape)
        self.shape = np.array([SHAPE_CODES[s] if isinstance(s, str) else int(s) for s in shape], dtype=int)
        self.p1 = np.array(p1, float)
        self.p2 = np.array(p2, float)
        self.p3 = np.full(n, np.nan) if p3 is None else np.array(p3, float)
        self.p4 = np.full(n, np.nan) if p4 is None else np.array(p4, float)
        self.p6 = np.full(n, np.nan)
        self.p7 = np.full(n, np.nan)
        self.names = list(names) if names is not None else [f"p{i}" for i in range(n)]
        if np.any((self.shape != 0) & (self.p2 == 0)):
            raise PriorError("a prior standard deviation of zero is not allowed")
        for i, sh in enumerate(self.shape):
            try:
                self._specify(i, sh)
            except PriorError as exc:
                raise PriorError(f"{self.names[i]}: {exc}") from None

    def _specify(self, i, sh):
        p1, p2, p3, p4 = self.p1[i], self.p2[i], self.p3[i], self.p4[i]
        if sh == 0:
            return
        if sh == 1:
            p3 = 0.0 if np.isnan(p3) else p3
            p4 = 1.0 if np.isnan(p4) else p4
            self.p6[i], self.p7[i] = beta_specification(p1, p2 ** 2, p3, p4)
        elif sh == 2:
            p3 = 0.0 if np.isnan(p3) else p3
            p4 = np.inf if np.isnan(p4) else p4
            self.p6[i], self.p7[i] = gamma_specification(p1, p2 ** 2, p3)
        elif sh == 3:
            p3 = -np.inf if np.isnan(p3) else p3
            p4 = np.inf if np.isnan(p4) else p4
            self.p6[i], self.p7[i] = p1, p2
        elif sh in (4, 6):
            p3 = 0.0 if np.isnan(p3) else p3
            p4 = np.inf if np.isnan(p4) else p4
            self.p6[i], self.p7[i] = inverse_gamma_specification(p1, p2 ** 2, p3, 1 if sh == 4 else 2)
        elif sh == 5:
            self.p1[i], self.p2[i], self.p6[i], self.p7[i] = uniform_specification(p1, p2, p3, p4)
            p3, p4 = self.p6[i], self.p7[i]
        elif sh == 8:
            p3 = 0.0 if np.isnan(p3) else p3
            p4 = np.inf if np.isnan(p4) else p4
            self.p6[i], self.p7[i] = weibull_specification(p1, p2 ** 2, p3)
        else:
            raise PriorError(f"unknown prior shape {sh}")
        self.p3[i], self.p4[i] = p3, p4

    def __len__(self):
        return len(self.shape)

    @property
    def is_bayesian(self):
        return bool(np.any(self.shape > 0))

    def logpdf_each(self, x):
        """Log density of every element (``-inf`` outside the support)."""
        x = np.asarray(x, float)
        out = np.zeros(len(self))
        for i, sh in enumerate(self.shape):
            xi, p3, p4, p6, p7 = x[i], self.p3[i], self.p4[i], self.p6[i], self.p7[i]
            if sh == 1:
                out[i] = lpdf_beta(xi, p6, p7, p3, p4)
            elif sh == 2:
                out[i] = lpdf_gamma(xi - p3, p6, p7)
            elif sh == 3:
                out[i] = lpdf_normal(xi, p6, p7)
            elif sh == 4:
                out[i] = lpdf_ig1(xi - p3, p6, p7)
            elif sh == 5:
                out[i] = -np.inf if (xi - p3 < 0 or xi - p4 > 0) else np.log(1.0 / (p4 - p3))
            elif sh == 6:
                out[i] = lpdf_ig2(xi - p3, p6, p7)
            elif sh == 8:
                out[i] = lpdf_weibull(xi, p6, p7, p3)
        return out

    def logpdf(self, x):
        """Joint log prior density, as ``priordens.m`` (0 for a model without priors)."""
        each = self.logpdf_each(x)
        # priordens.m adds the densities group by group (beta, gamma, normal, inverse gamma 1, uniform, inverse gamma 2, Weibull),
        # each group summed left to right; the order decides the last bits of the total
        total = 0.0
        for sh in (1, 2, 3, 4, 5, 6, 8):
            grp = each[self.shape == sh]
            if grp.size:
                total = total + float(np.cumsum(grp)[-1])
                if np.isinf(total):
                    return total
        return total

    def density(self, x):
        """Joint log prior density as the ``dprior`` class evaluates it (``@dprior/density.m``: ``Prior.density(x)``), used by the
        SMC samplers (``tempered_likelihood.m``), ``minus_logged_prior_density.m`` and ``dime.m``.  It is the same density as
        :meth:`logpdf` (``priordens.m``) but not the same arithmetic: the groups are added in the order uniform, normal, gamma, beta,
        inverse gamma 1, inverse gamma 2, Weibull, and a uniform prior contributes ``-sum(log(p4-p3))`` where ``priordens.m`` adds
        ``log(1/(p4-p3))`` per prior.  The totals differ in the last bits, which ``tempered_likelihood`` exposes: its
        ``loglikelihood`` is ``-fval - Prior.density(x)`` with ``fval`` from ``dsge_likelihood`` (``priordens.m``)."""
        x = np.asarray(x, float)
        if not len(self):
            return 0.0
        total = 0.0
        for sh in (5, 3, 2, 1, 4, 6, 8):
            idx = np.nonzero(self.shape == sh)[0]
            if not idx.size:
                continue
            if sh == 5:
                if np.any(x[idx] - self.p3[idx] < 0) or np.any(x[idx] - self.p4[idx] > 0):
                    return -np.inf
                with np.errstate(all="ignore"):
                    logs = _rl.log(self.p4[idx] - self.p3[idx])
                total = total - float(np.cumsum(logs)[-1])          # lpd - sum(log(p4-p3)): Octave's sum adds left to right
                continue
            each = self.logpdf_each(x)[idx]
            total = total + float(np.cumsum(each)[-1])
            if sh not in (3,) and np.isinf(total):
                return total
        return total

    def dlogpdf(self, x):
        """Derivative of the joint log prior density with respect to each element (``dlprior`` of ``priordens.m``, with the
        derivative formulas of ``lpdfgbeta``, ``lpdfgam``, ``lpdfnorm``, ``lpdfig1``, ``lpdfig2`` and ``lpdfgweibull``);
        zero for the uniform prior and without prior.  Outside the support the derivative is not defined (``-inf`` density):
        the entry is then ``-inf`` as Dynare's ``Dldens`` (which starts from the log density)."""
        x = np.asarray(x, float)
        out = np.zeros(len(self))
        # lpdfig1.m: x(idx).^3 of a vector is x.*x.*x in Octave (elem_xpow), of a scalar the C library's pow
        vec4 = _rl.exact() and int(np.sum(np.asarray(self.shape) == 4)) > 1
        vec6 = _rl.exact() and int(np.sum(np.asarray(self.shape) == 6)) > 1      # lpdfig2.m: x(idx).^2 of a vector is x.*x
        for i, sh in enumerate(self.shape):
            xi, p3, p4, p6, p7 = x[i], self.p3[i], self.p4[i], self.p6[i], self.p7[i]
            if sh == 1:
                out[i] = ((p6 - 1) / (xi - p3) - (p7 - 1) / (p4 - xi)) if (xi - p3 > 0 and xi - p4 < 0) else -np.inf
            elif sh == 2:
                u = xi - p3
                out[i] = ((p6 - 1) / u - 1.0 / p7) if u > 0 else -np.inf
            elif sh == 3:
                out[i] = -(1.0 / p7) * ((xi - p6) / p7)
            elif sh == 4:
                u = xi - p3
                out[i] = (-(p7 + 1) / u + p6 / (u * u * u if vec4 else u ** 3)) if u > 0 else -np.inf
            elif sh == 6:
                u = xi - p3
                out[i] = (-0.5 * (p7 + 2) / u + 0.5 * p6 / (u * u if vec6 else u ** 2)) if u > 0 else -np.inf
            elif sh == 8:
                if not xi - p3 >= 0:
                    out[i] = -np.inf
                elif abs(p6 - 1) < 1e-12 and xi - p3 < 1e-12:
                    out[i] = np.nan                       # lpdfgweibull.m leaves Dldens at NaN for these points
                else:
                    x0 = xi - p3
                    x1 = x0 / p7
                    x2 = x1 ** p6
                    out[i] = (p6 - 1) / x0 - p6 * x2 / x1 / p7
        return out

    def _bounds_octave(self, q):
        """prior_bounds.m with ``prior_trunc`` = ``q`` > 0, with the inverse distribution functions Octave 8.4 and its
        statistics package 1.6.3 compute (:mod:`pydyn.octave_specfun`, bit for bit; Octave mode)."""
        from . import octave_specfun as sf
        n = len(self)
        lb, ub = np.full(n, -np.inf), np.full(n, np.inf)
        for i, sh in enumerate(self.shape):
            p3, p4, p6, p7 = (float(v) for v in (self.p3[i], self.p4[i], self.p6[i], self.p7[i]))
            if sh == 1:
                lb[i] = sf.betainv(q, p6, p7) * (p4 - p3) + p3
                ub[i] = sf.betainv(1.0 - q, p6, p7) * (p4 - p3) + p3
            elif sh == 2:
                lb[i] = sf.gaminv(q, p6, p7) + p3
                ub[i] = sf.gaminv(1.0 - q, p6, p7) + p3
            elif sh == 3:
                lb[i] = max(sf.norminv(q, p6, p7), p3)
                ub[i] = min(sf.norminv(1 - q, p6, p7), p4)
            elif sh == 4:
                lb[i] = 1.0 / math.sqrt(sf.gaminv(1.0 - q, p7 / 2.0, 2.0 / p6)) + p3
                ub[i] = 1.0 / math.sqrt(sf.gaminv(q, p7 / 2.0, 2.0 / p6)) + p3
            elif sh == 5:
                lb[i] = p6 + (p7 - p6) * q
                ub[i] = p7 - (p7 - p6) * q
            elif sh == 6:
                lb[i] = 1.0 / sf.gaminv(1.0 - q, p7 / 2.0, 2.0 / p6) + p3
                ub[i] = 1.0 / sf.gaminv(q, p7 / 2.0, 2.0 / p6) + p3
            elif sh == 8:
                lb[i] = p3 + sf.wblinv(q, p7, p6)
                ub[i] = p3 + sf.wblinv(1.0 - q, p7, p6)
        return lb, ub

    def bounds(self, prior_trunc=0.0):
        """Support of each prior (``prior_bounds.m``); with ``prior_trunc`` > 0 the quantiles
        ``prior_trunc`` and ``1 - prior_trunc``."""
        n = len(self)
        lb, ub = np.full(n, -np.inf), np.full(n, np.inf)
        q = prior_trunc
        from . import reflapack as _rl
        if _rl.exact() and q != 0:
            return self._bounds_octave(q)
        for i, sh in enumerate(self.shape):
            p3, p4, p6, p7 = self.p3[i], self.p4[i], self.p6[i], self.p7[i]
            if sh == 1:
                lb[i], ub[i] = (p3, p4) if q == 0 else (stats.beta.ppf(q, p6, p7) * (p4 - p3) + p3,
                                                        stats.beta.ppf(1 - q, p6, p7) * (p4 - p3) + p3)
            elif sh == 2:
                lb[i], ub[i] = (p3, np.inf) if q == 0 else (stats.gamma.ppf(q, p6, scale=p7) + p3,
                                                            stats.gamma.ppf(1 - q, p6, scale=p7) + p3)
            elif sh == 3:
                lb[i], ub[i] = (p3, p4) if q == 0 else (max(stats.norm.ppf(q, p6, p7), p3),
                                                        min(stats.norm.ppf(1 - q, p6, p7), p4))
            elif sh == 4:
                lb[i], ub[i] = (p3, np.inf) if q == 0 else (
                    1 / np.sqrt(stats.gamma.ppf(1 - q, p7 / 2, scale=2 / p6)) + p3,
                    1 / np.sqrt(stats.gamma.ppf(q, p7 / 2, scale=2 / p6)) + p3)
            elif sh == 5:
                lb[i], ub[i] = (p6, p7) if q == 0 else (p6 + (p7 - p6) * q, p7 - (p7 - p6) * q)
            elif sh == 6:
                lb[i], ub[i] = (p3, np.inf) if q == 0 else (
                    1 / stats.gamma.ppf(1 - q, p7 / 2, scale=2 / p6) + p3,
                    1 / stats.gamma.ppf(q, p7 / 2, scale=2 / p6) + p3)
            elif sh == 8:
                lb[i], ub[i] = (p3, np.inf) if q == 0 else (
                    p3 + stats.weibull_min.ppf(q, p6, scale=p7),
                    p3 + stats.weibull_min.ppf(1 - q, p6, scale=p7))
        return lb, ub
