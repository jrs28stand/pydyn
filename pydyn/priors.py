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

from ._lazy import stats
from .dynare_bugs import dynare_bug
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


def _reflapack():
    from . import reflapack
    return reflapack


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
    if _reflapack().exact():
        # std::lgamma and the C library's logarithm: the root at machine precision depends on the last digits
        from .octave_specfun import _log, gammaln as lgam
        return _log(2 * mu2) - _log((sigma2 + mu2) * (nu - 2)) + 2 * (lgam(nu / 2) - lgam((nu - 1) / 2))
    return np.log(2 * mu2) - np.log((sigma2 + mu2) * (nu - 2)) + 2 * (gammaln(nu / 2) - gammaln((nu - 1) / 2))


def inverse_gamma_specification(mu, sigma2, lb=0.0, type=1, replicate_dynare_bugs=False):
    """(s, nu) of an inverse gamma distribution of type 1 or 2, shifted by lb."""
    if sigma2 <= 0:
        raise PriorError("inverse gamma prior: the variance must be positive")
    if mu <= lb:
        raise PriorError(f"inverse gamma prior: mean {mu} must be above the lower bound {lb}")
    sigma = np.sqrt(sigma2)
    mu2 = (mu - lb) * (mu - lb)
    if type == 2:
        nu = 2 * (2 + mu2 / sigma2)
        if lb != 0 and dynare_bug("inv-gamma2-shifted", replicate_dynare_bugs):
            return 2 * mu * (1 + mu2 / sigma2), nu
        return 2 * (mu - lb) * (1 + mu2 / sigma2), nu       # the mean of the distribution before the shift is mu - lb = s/(nu-2)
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
    """Octave 8.4's ``fzero.m`` from one starting point (:func:`pydyn.fzero.fzero`): returns ``(x, fval, info)``."""
    from .fzero import fzero, FzeroError
    try:
        x, fval, info, _ = fzero(fcn, [x0], tolx=tolx, maxiter=maxiter, maxfev=maxfev)
    except FzeroError as exc:
        raise PriorError(str(exc)) from None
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


def _density_fn(sh, p3, p4, p6, p7):
    """The log density of shape ``sh`` as a function of a float: the lpdf_* functions above with their constant terms worked out once
    (the operations on the parameter are the same, in the same order).  ZeroDivisionError where numpy would give Inf or NaN."""
    log, inf = math.log, math.inf
    general = {1: lambda x: float(lpdf_beta(np.float64(x), p6, p7, p3, p4)), 2: lambda x: float(lpdf_gamma(np.float64(x) - p3, p6, p7)),
               3: lambda x: float(lpdf_normal(np.float64(x), p6, p7)), 4: lambda x: float(lpdf_ig1(np.float64(x) - p3, p6, p7)),
               6: lambda x: float(lpdf_ig2(np.float64(x) - p3, p6, p7)), 8: lambda x: float(lpdf_weibull(np.float64(x), p6, p7, p3))}
    if sh == 5:
        with np.errstate(all="ignore"):
            c = float(np.log(np.float64(1.0) / (p4 - p3)))
        return lambda x: -inf if (x - p3 < 0 or x - p4 > 0) else c
    if sh not in general:
        return lambda x: 0.0
    if sh == 8 or not (p6 > 0 and p7 > 0) and sh != 3 or sh == 3 and not p7 > 0:
        return general[sh]
    if sh == 1:
        if not p4 - p3 > 0:
            return general[1]
        c, a1, b1, d = -_betaln(p6, p7), p6 - 1, p7 - 1, (p6 + p7 - 1) * log(p4 - p3)
        return lambda x: c + a1 * log(x - p3) + b1 * log(p4 - x) - d if x - p3 > 0 and x - p4 < 0 else -inf
    if sh == 2:
        c, a1 = -_gammaln(p6) - p6 * log(p7), p6 - 1

        def gamma(x):
            x = x - p3
            return c + a1 * log(x) - x / p7 if x > 0 else -inf
        return gamma
    if sh == 3:
        c = -log(p7) - 0.5 * log(2 * math.pi)

        def normal(x):
            z = (x - p6) / p7
            return c - 0.5 * z * z
        return normal
    if sh == 4:
        c, n1, hs = log(2) - _gammaln(0.5 * p7) - 0.5 * p7 * (log(2) - log(p6)), p7 + 1, 0.5 * p6

        def ig1(x):
            x = x - p3
            return c - n1 * log(x) - hs / (x * x) if x > 0 else -inf
        return ig1
    c, n1, hs = -_gammaln(0.5 * p7) - (0.5 * p7) * (log(2) - log(p6)), 0.5 * (p7 + 2), 0.5 * p6

    def ig2(x):
        x = x - p3
        return c - n1 * log(x) - hs / x if x > 0 else -inf
    return ig2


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

    def __init__(self, shape, p1, p2, p3=None, p4=None, names=None, replicate_dynare_bugs=False):
        self.replicate_dynare_bugs = bool(replicate_dynare_bugs)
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
            self.p6[i], self.p7[i] = inverse_gamma_specification(p1, p2 ** 2, p3, 1 if sh == 4 else 2,
                                                                       self.replicate_dynare_bugs)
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
        return self._each(x, self._density_plan()[0])

    def _each(self, x, plan):
        x = np.asarray(x, float)
        if x.ndim == 1 and len(x) == len(plan):
            last, key = self.__dict__.get("_plan_last"), x.tobytes()
            if last is not None and last[0] is plan and last[1] == key:      # the samplers ask for the same point twice (logpdf, density)
                return last[2].copy()
            try:
                out = np.array([f(v) for f, v in zip(plan, x.tolist())], float)
            except (ArithmeticError, ValueError):       # a division by zero or an overflow: numpy's scalars go on
                pass
            else:
                self.__dict__["_plan_last"] = (plan, key, out)
                return out.copy()
        return self._logpdf_each_np(x)

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in ("_plan", "_plan_density", "_plan_last", "_bounds_kept")}         # functions made on the spot do not travel

    def _density_plan(self):
        """One function of a float per element, with the terms that do not depend on the parameter worked out, and the elements of
        each shape in the order priordens.m adds them.  Built again when a hyper-parameter changes."""
        key = (self.shape.tobytes(), self.p3.tobytes(), self.p4.tobytes(), self.p6.tobytes(), self.p7.tobytes())
        kept = self.__dict__.get("_plan")
        if kept is None or kept[0] != key:
            fs = [_density_fn(int(sh), *h) for sh, *h in zip(self.shape.tolist(), self.p3.tolist(), self.p4.tolist(),
                                                             self.p6.tolist(), self.p7.tolist())]
            groups = [g for g in (np.flatnonzero(self.shape == sh).tolist() for sh in (1, 2, 3, 4, 5, 6, 8)) if g]
            kept = self.__dict__["_plan"] = (key, fs, groups)
        return kept[1:]

    def _logpdf_each_np(self, x):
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
        plan, groups = self._density_plan()
        each = self._each(x, plan)
        # priordens.m adds the densities group by group (beta, gamma, normal, inverse gamma 1, uniform, inverse gamma 2, Weibull),
        # each group summed left to right; the order decides the last bits of the total
        total = 0.0
        each = each.tolist()
        for grp in groups:
            v = each[grp[0]]
            for i in grp[1:]:
                v += each[i]
            total = total + v
            if math.isinf(total):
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
        key = (self.shape.tobytes(), self.p3.tobytes(), self.p4.tobytes(), _rl.exact())
        kept = self.__dict__.get("_plan_density")
        if kept is None or kept[0] != key:
            groups = []
            for sh in (5, 3, 2, 1, 4, 6, 8):
                idx = np.nonzero(self.shape == sh)[0]
                if idx.size:
                    with np.errstate(all="ignore"):              # lpd - sum(log(p4-p3)): Octave's sum adds left to right
                        c = float(np.cumsum(_rl.log(self.p4[idx] - self.p3[idx]))[-1]) if sh == 5 else 0.0
                    groups.append((sh, idx.tolist(), self.p3[idx].tolist(), self.p4[idx].tolist(), c))
            kept = self.__dict__["_plan_density"] = (key, groups)
        total = 0.0
        each = None
        xl = x.ravel().tolist()
        for sh, idx, lo, hi, c in kept[1]:
            if sh == 5:
                for i, a, b in zip(idx, lo, hi):
                    if xl[i] - a < 0 or xl[i] - b > 0:
                        return -np.inf
                total = total - c
                continue
            if each is None:
                each = self.logpdf_each(x).tolist()
            v = each[idx[0]]
            for i in idx[1:]:
                v += each[i]
            total = total + v
            if sh not in (3,) and math.isinf(total):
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
        from . import reflapack as _rl
        key = (prior_trunc, _rl.exact(), *(a.tobytes() for a in (self.shape, self.p3, self.p4, self.p6, self.p7)))
        kept = self.__dict__.get("_bounds_kept")            # (identification asks at every prior draw)
        if kept is None or kept[0] != key:
            kept = self.__dict__["_bounds_kept"] = (key, *self._bounds(prior_trunc))
        return kept[1].copy(), kept[2].copy()

    def _bounds(self, prior_trunc):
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
