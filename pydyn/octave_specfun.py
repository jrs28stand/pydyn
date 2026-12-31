# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The inverse distribution functions Dynare's prior code calls under Octave, as Octave 8.4 and its statistics package 1.6.3
compute them, operation for operation, on scalars (Dynare calls them element by element: ``prior_bounds.m``,
``draw_prior_density.m``):

* ``gaminv`` (statistics 1.6.3) -> ``gammaincinv.m`` (Octave 8.4, Newton on ``gammainc``) -> ``gammainc.m`` and the builtin
  ``__gammainc__`` (Lentz's continued fraction, ``libinterp/corefcn/__gammainc__.cc``), ``gamma`` (``octave::math::gamma``:
  ``std::tgamma``), ``gammaln`` (``std::lgamma``), ``erfcinv`` (``octave::math::erfcinv``, ``liboctave/numeric/lo-specfun.cc``:
  rational approximation and one Halley step);
* ``betainv`` (statistics 1.6.3: Newton on ``betacdf``/``betapdf``) -> ``betainc.m`` and the builtin ``__betainc__``;
* ``norminv`` (``mu + sigma * (-sqrt (2) * erfcinv (2 * p))``) and ``wblinv``.

Every elementary function is the C library's (``exp``, ``log``, ``log1p``, ``expm1``, ``pow``, ``erf``, ``tgamma``, ``lgamma``),
arithmetic is IEEE double on Python floats in the m-files' association order (an Octave operation on 1-by-1 values is a scalar
operation; ``x .^ n`` of a scalar is ``std::pow``).  ``tests/test_octave_specfun.py`` compares the functions with Octave's on
grids of arguments, bit for bit.

These are also more accurate than nothing in particular: they are what Dynare gets.  scipy's quantiles (``stats.gamma.ppf``, ...)
are accurate to a few ulps where Octave's Newton iterations stop at their tolerances (``betainv``: ``sqrt (eps)`` in the step, so
its results can differ from the exact quantile in the 8th digit).  pydyn uses these ports in Octave mode and scipy otherwise.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import math
import sys

_EPS = 2.0 ** -52
_TINY = 2.0 ** -100
_LIBM = None


def _libm():
    global _LIBM
    if _LIBM is None:
        L = ctypes.CDLL(ctypes.util.find_library("m") or ("ucrtbase" if sys.platform == "win32" else "libm.so.6"))
        for nm in ("erf", "erfc", "tgamma", "lgamma", "log1p", "expm1", "exp", "log", "pow", "sqrt"):
            f = getattr(L, nm)
            f.restype = ctypes.c_double
            f.argtypes = [ctypes.c_double] * (2 if nm == "pow" else 1)
        _LIBM = L
    return _LIBM


def _exp(x):
    return _libm().exp(float(x))


def _log(x):
    x = float(x)
    if x < 0:
        return math.nan                                     # callers stay in the real domain (Octave: complex)
    return _libm().log(x)


def _log1p(x):
    return _libm().log1p(float(x))


def _expm1(x):
    return _libm().expm1(float(x))


def _pow(x, y):
    return _libm().pow(float(x), float(y))


def _erf(x):
    return _libm().erf(float(x))


def gammaln(x):
    """``gammaln`` of a positive scalar: ``std::lgamma``."""
    return _libm().lgamma(float(x))


def gamma(x):
    """``octave::math::gamma`` (``lo-specfun.cc``)."""
    x = float(x)
    if x == 0:
        return -math.inf if math.copysign(1.0, x) < 0 else math.inf
    if (x < 0 and float(round(x)) == x) or math.isinf(x):
        return math.inf
    if math.isnan(x):
        return math.nan
    return _libm().tgamma(x)


#: inside the ``*_vector`` functions: Octave's ``x.^2`` and ``x.^3`` of an array are products (xpow.cc), of a scalar the C library's pow
_ARRAY = [False]


def _square(x):
    return x * x if _ARRAY[0] else _pow(x, 2)


def _cube(x):
    return x * x * x if _ARRAY[0] else _pow(x, 3)


# ------------------------------------------------------------------------------------------ erfcinv (lo-specfun.cc)
_A = (-2.806989788730439e+01, 1.562324844726888e+02, -1.951109208597547e+02, 9.783370457507161e+01, -2.168328665628878e+01,
      1.772453852905383e+00)
_B = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01)
_C = (-5.504751339936943e-03, -2.279687217114118e-01, -1.697592457770869e+00, -1.802933168781950e+00, 3.093354679843505e+00,
      2.077595676404383e+00)
_DC = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
_SPI2 = 8.862269254527579e-01
_PBREAK_LO = 0.04850
_PBREAK_HI = 1.95150


def erfcinv(x):
    """``octave::math::erfcinv`` (``do_erfcinv (x, true)``)."""
    x = float(x)
    a, b, c, d = _A, _B, _C, _DC
    if _PBREAK_LO <= x <= _PBREAK_HI:
        q = 0.5 * (1 - x)
        r = q * q
        yn = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        yd = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        y = yn / yd
    elif 0.0 < x < 2.0:
        q = math.sqrt(-2 * _log(0.5 * x)) if x < 1 else math.sqrt(-2 * _log(0.5 * (2 - x)))
        yn = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        yd = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        y = yn / yd
        if x < _PBREAK_LO:
            y = -y
    elif x == 0.0:
        return math.inf
    elif x == 2.0:
        return -math.inf
    else:
        return math.nan
    u = (_erf(y) - (1 - x)) * _SPI2 * _exp(y * y)
    y -= u / (1 + y * u)
    return y


# ------------------------------------------------------------------------------------------ gammainc (gammainc.m, __gammainc__)
def _gammainc_lentz(x, a):
    """``__gammainc__`` (Lentz's continued fraction of the upper incomplete gamma function, scaled)."""
    y = _TINY
    Cj = y
    Dj = 0.0
    bj = x - a + 1
    aj = a
    Deltaj = 0.0
    j = 1
    maxit = 200
    while abs((Deltaj - 1) / y) > _EPS and j < maxit:
        Cj = bj + aj / Cj
        Dj = 1 / (bj + aj * Dj)
        Deltaj = Cj * Dj
        y *= Deltaj
        bj += 2
        aj = j * (a - j)
        j += 1
    return y


def _D(x, a):
    """``D (x, a)`` of gammainc.m: ``x^a exp(-x) / gamma(a+1)``."""
    athresh = 10
    if x == 0:
        return 0.0
    if x > 0 and a > athresh:
        lnGa = (_log(2 * math.pi * a) / 2 + 1 / (12 * a) - 1 / (360 * _cube(a)) + 1 / (1260 * _pow(a, 5))
                - 1 / (1680 * _pow(a, 7)) + 1 / (1188 * _pow(a, 9)) - 691 / (87360 * _pow(a, 11)) + 1 / (156 * _pow(a, 13))
                - 3617 / (122400 * _pow(a, 15)) + 43867 / (244188 * _pow(a, 17)) - 174611 / (125400 * _pow(a, 19)))
        if a >= x:
            lns = _log1p((a - x) / x)
        else:
            lns = -_log1p((x - a) / a)
        return _exp((a - x) - a * lns - lnGa)
    if x <= 0 or a <= athresh:
        return _exp(a * _log(x) - x - gammaln(a + 1))
    return 0.0


def gammainc(x, a, tail="lower"):
    """``gammainc (x, a, tail)`` of Octave 8.4 for scalars (``tail``: lower, upper, scaledlower, scaledupper)."""
    x, a = float(x), float(a)
    if a < 0:
        raise ValueError("gammainc: A must be non-negative")
    if x == math.inf and a == math.inf:
        return math.nan
    if x == 0 and a == 0:
        return 0.0 if tail in ("upper", "scaledupper") else 1.0
    if x == 0:
        return 0.0 if tail == "lower" else (1.0 if tail in ("upper", "scaledlower") else math.inf)
    if x == math.inf:
        return 1.0 if tail == "lower" else (0.0 if tail in ("upper", "scaledupper") else math.inf)
    if a == math.inf:
        return 0.0 if tail == "lower" else (1.0 if tail in ("upper", "scaledlower") else math.inf)
    if a == 0:
        return 1.0 if tail == "lower" else (_exp(x) if tail == "scaledlower" else 0.0)
    if a == 1:
        if tail == "lower":
            return -_expm1(-x) if abs(x) < 1 / 2 else 1 - _exp(-x)
        if tail == "upper":
            return _exp(-x)
        if tail == "scaledlower":
            return _expm1(x) / x if abs(x) < 1 / 2 else (_exp(x) - 1) / x
        return 1 / x
    if a == math.trunc(a) and 1 < a <= 18 and x <= 36 and abs(x) >= .1:
        y = t = 1.0
        i = 1
        while a > i:
            t *= (x / i)
            y += t
            i += 1
        if tail == "lower":
            return 1 - _exp(-x) * y
        if tail == "upper":
            return y * _exp(-x)
        if tail == "scaledlower":
            return (1 - _exp(-x) * y) / _D(x, a)
        return y * (_exp(-x) / _D(x, a))
    flag_a_small = 0 < abs(a) < 2 and x < 0
    if flag_a_small:
        a += 2
    if (((x + 0.25 < a) or (x < 0)) and (x > -20)) or (abs(x) < 1):
        if tail in ("scaledlower", "scaledupper"):
            y = 1.0
            term = x / (a + 1)
        else:
            y = _D(x, a)
            term = y * x / (a + 1)
        n = 1
        while abs(term) > abs(y) * _EPS:
            n += 1
            y += term
            term *= x / (a + n)
        if tail == "upper":
            y = 1 - y
        elif tail == "scaledupper":
            y = 1 / _D(x, a) - y
    else:
        y = _gammainc_lentz(x, a)
        if tail == "lower":
            y = 1 - y * _D(x, a)
        elif tail == "upper":
            y *= _D(x, a)
        elif tail == "scaledlower":
            y = 1 / _D(x, a) - y
    if flag_a_small:
        if tail == "lower":
            y += _D(x, a - 1) + _D(x, a - 2)
        elif tail == "upper":
            y -= _D(x, a - 1) + _D(x, a - 2)
        elif tail == "scaledlower":
            y = y * (_pow(x, 2)) / (a * (a - 1)) + (x / (a - 1)) + 1
        elif tail == "scaledupper":
            y = y * (_pow(x, 2)) / (a * (a - 1)) - (x / (a - 1)) - 1
    return y


def _newton(F, JF, y, a, x0, tol, maxit):
    """``newton_method`` of gammaincinv.m (scalar)."""
    res = -F(y, a, x0) / JF(a, x0)
    todo = abs(res) >= tol * abs(x0)
    x = x0
    it = 0
    while todo:
        it += 1
        if not it - 1 < maxit:                  # (it++ < maxit)
            break
        x += res
        res = -F(y, a, x) / JF(a, x)
        todo = abs(res) >= tol * abs(x)
    x += res
    return x


def gammaincinv(y, a, tail="lower"):
    """``gammaincinv (y, a, tail)`` of Octave 8.4 for scalars."""
    y, a = float(y), float(a)
    if y < 0 or y > 1:
        raise ValueError("gammaincinv: Y must be in the range [0, 1]")
    if a <= 0:
        raise ValueError("gammaincinv: A must be strictly positive")
    maxit = 20
    tol = _EPS
    x = 0.0
    if tail == "lower":
        if a == 1:
            x = -_log1p(-y)
        if y == 0:
            x = 0.0
        if y == 1:
            x = math.inf
        p = y
        q = 1 - p
    elif tail == "upper":
        if a == 1:
            x = -_log(y)
        if y == 0:
            x = math.inf
        if y == 1:
            x = 0.0
        q = y
        p = 1 - q
    else:
        raise ValueError("gammaincinv: invalid value for TAIL")
    if not ((a != 1) and (y != 0) and (y != 1)):
        return x
    if p < _pow(0.2 * (1 + a), a) / gamma(1 + a):
        r = _pow(p * gamma(1 + a), 1 / a)
        c2 = 1 / (a + 1)
        c3 = (3 * a + 5) / (2 * _square(a + 1) * (a + 2))
        c4 = (8 * _square(a) + 33 * a + 31) / (3 * _cube(a + 1) * (a + 2) * (a + 3))
        c5 = ((125 * _pow(a, 4) + 1179 * _cube(a) + 3971 * _square(a) + 5661 * a + 2888)
              / (24 * _pow(1 + a, 4) * _square(a + 2) * (a + 3) * (a + 4)))
        x0 = r + c2 * _square(r) + c3 * _cube(r) + c4 * _pow(r, 4) + c5 * _pow(r, 5)
        return _newton(lambda p_, a_, x_: p_ - gammainc(x_, a_, "lower"),
                       lambda a_, x_: -_exp(-gammaln(a_) - x_ + (a_ - 1) * _log(x_)), p, a, x0, tol, maxit)
    if (q < _exp(-0.5 * a) / gamma(1 + a)) and a > 0 and a < 10:
        x0 = (-_log(q) - gammaln(a))
        return _newton(lambda q_, a_, x_: q_ - gammainc(x_, a_, "upper"),
                       lambda a_, x_: _exp(-gammaln(a_) - x_) * _pow(x_, a_ - 1), q, a, x0, tol, maxit)
    if 0 < a < 1:
        xl = _pow(p * gamma(a + 1), 1 / a)
        return _newton(lambda p_, a_, x_: p_ - gammainc(x_, a_, "lower"),
                       lambda a_, x_: -_exp(-gammaln(a_) - x_) * _pow(x_, a_ - 1), p, a, xl, tol, maxit)
    d = 1 / (9 * a)
    t = 1 - d + math.sqrt(2) * erfcinv(2 * q) * math.sqrt(d)
    x0 = a * _cube(t)
    return _newton(lambda q_, a_, x_: q_ - gammainc(x_, a_, "upper"),
                   lambda a_, x_: _exp(-gammaln(a_) - x_ + (a_ - 1) * _log(x_)), q, a, x0, tol, maxit)


def gaminv(p, k, theta):
    """statistics 1.6.3 ``gaminv (p, k, theta)`` for scalars."""
    p, k, theta = float(p), float(k), float(theta)
    if (p < 0 or p > 1 or math.isnan(p) or not (k > 0) or not (k < math.inf) or not (theta > 0) or not (theta < math.inf)):
        return math.nan
    if p == 1:
        return math.inf
    if not (p > 0):
        return 0.0
    q = gammaincinv(p, k)
    return q * theta


# ------------------------------------------------------------------------------------------ betainc (betainc.m, __betainc__)
def _betainc_lentz(x, a, b):
    """``__betainc__`` (the continued fraction of betainc.m)."""
    y = _TINY
    Cj = y
    Dj = 0.0
    aj, bj = a, b
    Deltaj = 0.0
    alpha_j = 1.0
    beta_j = aj - (aj * (aj + bj)) / (aj + 1) * x
    x2 = x * x
    j = 1
    maxit = 200
    while abs(Deltaj - 1) > _EPS and j < maxit:
        Dj = beta_j + alpha_j * Dj
        if Dj == 0:
            Dj = _TINY
        Cj = beta_j + alpha_j / Cj
        if Cj == 0:
            Cj = _TINY
        Dj = 1 / Dj
        Deltaj = Cj * Dj
        y *= Deltaj
        alpha_j = ((aj + j - 1) * (aj + bj + j - 1) * (bj - j) * j) / ((aj + 2 * j - 1) * (aj + 2 * j - 1)) * x2
        beta_j = aj + 2 * j + ((j * (bj - j)) / (aj + 2 * j - 1) - ((aj + j) * (aj + bj + j)) / (aj + 2 * j + 1)) * x
        j += 1
    return y


def betainc(x, a, b, tail="lower"):
    """``betainc (x, a, b, tail)`` of Octave 8.4 for scalars."""
    x, a, b = float(x), float(a), float(b)
    if x < 0 or x > 1:
        raise ValueError("betainc: X must be in the range [0, 1]")
    if a <= 0 or b <= 0:
        raise ValueError("betainc: A and B must be strictly positive")
    lower = tail == "lower"
    x_trivial = x == 0 or x == 1
    a_one, b_one = a == 1, b == 1
    if (a_one and b_one) or x_trivial:
        return x if lower else 1 - x
    if a_one:
        return -_expm1(_log1p(-x) * b) if lower else _exp(_log1p(-x) * b)
    if b_one:
        return _pow(x, a) if lower else -_expm1(_log(x) * a)
    if lower:
        fflag = x > a / (a + b)
    else:
        fflag = x < (a / (a + b))
    swap = fflag if lower else not fflag
    if swap:
        x = 1 - x
        a, b = b, a
    f = _betainc_lentz(x, a, b)
    y = a * _log(x) + b * _log1p(-x) + (gammaln(a + b) - gammaln(a) - gammaln(b)) + _log(f)
    y = _exp(y)
    if fflag:
        y = 1 - y
    return y


def betacdf(x, a, b):
    """statistics 1.6.3 ``betacdf (x, a, b)`` (lower tail) for scalars."""
    x, a, b = float(x), float(a), float(b)
    okp = (0 < a < math.inf) and (0 < b < math.inf)
    if okp and 0 <= x <= 1:
        return betainc(x, a, b)
    if okp and x < 0:
        return 0.0
    if okp and x > 1:
        return 1.0
    return math.nan


def betapdf(x, a, b):
    """statistics 1.6.3 ``betapdf (x, a, b)`` for scalars."""
    x, a, b = float(x), float(a), float(b)
    if not (a > 0) or not (b > 0) or math.isnan(x):
        return math.nan
    y = 0.0
    if 0 < x < 1 and (a != 1 or b != 1):
        y = _exp((a - 1) * _log(x) + (b - 1) * _log(1 - x) + gammaln(a + b) - gammaln(a) - gammaln(b))
    if x == 0 and a == 1 and b != 1:
        y = _exp(gammaln(a + b) - gammaln(a) - gammaln(b))
    if x == 1 and b == 1 and a != 1:
        y = _exp(gammaln(a + b) - gammaln(a) - gammaln(b))
    if 0 <= x <= 1 and a == 1 and b == 1:
        y = 1.0
    if x == 0 and a < 1:
        y = math.inf
    if x == 1 and b < 1:
        y = math.inf
    return y


def betainv(p, a, b):
    """statistics 1.6.3 ``betainv (p, a, b)`` (Newton on betacdf / betapdf) for scalars."""
    p, a, b = float(p), float(a), float(b)
    if p < 0 or p > 1 or not (a > 0) or not (b > 0) or math.isnan(p):
        return math.nan
    if p == 1:
        return 1.0
    if not (p > 0):
        return 0.0
    y = a / (a + b) * 1.0
    myeps = _EPS
    if y < myeps:
        y = math.sqrt(myeps) * 1.0
    if y > 1 - myeps:
        y = 1 - math.sqrt(myeps) * 1.0
    y_new = y
    loopcnt = 0
    while True:
        y_old = y_new
        h = (betacdf(y_old, a, b) - p) / betapdf(y_old, a, b)
        y_new = y_old - h
        if y_new <= myeps:
            y_new = y_old / 10
        if y_new >= 1 - myeps:
            y_new = 1 - (1 - y_old) / 10
        h = y_old - y_new
        loopcnt += 1
        if abs(h) < math.sqrt(myeps) or loopcnt == 40:
            break
    return y_new


def gaminv_vector(p, k, theta):
    """``gaminv (p, k, theta)`` for a vector ``p`` and scalars ``k``, ``theta``, with the last digits of Octave's array operations."""
    p = [float(v) for v in p]
    # the four branches of gammaincinv.m work on sub-vectors: one element is a scalar again
    k = float(k)
    branch = []
    for v in p:
        if not (0 < v < 1) or k == 1:
            branch.append(0)
        elif v < _pow(0.2 * (1 + k), k) / gamma(1 + k):
            branch.append(1)
        elif (1 - v < _exp(-0.5 * k) / gamma(1 + k)) and 0 < k < 10:
            branch.append(2)
        else:
            branch.append(3 if 0 < k < 1 else 4)
    out = []
    try:
        for v, b in zip(p, branch):
            _ARRAY[0] = b > 0 and branch.count(b) > 1
            out.append(gaminv(v, k, theta))
    finally:
        _ARRAY[0] = False
    return out


def betainv_vector(p, a, b):
    """``betainv (p, a, b)`` for a vector ``p`` and scalars ``a``, ``b``: Newton's iterations go on for every element until all of them
    have converged."""
    p, a, b = [float(v) for v in p], float(a), float(b)
    out = [betainv(v, a, b) if not 0 < v < 1 or not (a > 0 and b > 0) else math.nan for v in p]
    todo = [i for i, v in enumerate(p) if 0 < v < 1 and a > 0 and b > 0]
    root = math.sqrt(_EPS)
    y = a / (a + b) * 1.0
    y = root if y < _EPS else 1 - root if y > 1 - _EPS else y
    now = {i: y for i in todo}
    for _ in range(40 if todo else 0):
        largest = 0.0
        for i in todo:
            old = now[i]
            new = old - (betacdf(old, a, b) - p[i]) / betapdf(old, a, b)
            if new <= _EPS:
                new = old / 10
            if new >= 1 - _EPS:
                new = 1 - (1 - old) / 10
            now[i] = new
            largest = max(largest, abs(old - new))
        if largest < root:
            break
    for i in todo:
        out[i] = now[i]
    return out


# ------------------------------------------------------------------------------------------ norminv, wblinv
def norminv(p, mu=0.0, sigma=1.0):
    """statistics 1.6.3 ``norminv (p, mu, sigma)`` for scalars."""
    p, mu, sigma = float(p), float(mu), float(sigma)
    if not (math.isfinite(mu) and sigma > 0 and sigma < math.inf):
        return math.nan
    return mu + sigma * (-math.sqrt(2) * erfcinv(2 * p))


def wblinv(p, lam=1.0, k=1.0):
    """statistics 1.6.3 ``wblinv (p, lambda, k)`` for scalars."""
    p, lam, k = float(p), float(lam), float(k)
    ok = (lam > 0) and (lam < math.inf) and (k > 0) and (k < math.inf)
    if not ok:
        return math.nan
    if p == 0:
        return 0.0
    if p == 1:
        return math.inf
    if 0 < p < 1:
        return lam * _pow(-_log(1 - p), 1 / k)
    return math.nan
