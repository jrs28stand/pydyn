# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
#
# Port of Octave 8.4's fzero.m (scripts/optimization/fzero.m, Copyright (C) 2008-2023 The Octave Project Developers,
# GPL-3.0-or-later; itself ACM algorithm 748 of Alefeld, Potra and Shi, restructured).  Modified in 2026 for Python.
"""``[x, fval, info, output] = fzero (fcn, x0, options)`` of Octave 8.4, statement for statement.

The bracketing search from a scalar start (``srch = [-.01 +.025 -.05 +.10 -.25 +.50 -1 +2.5 -5 +10 -50 +100 -500 +1000]``),
the finite state machine of the interior-point steps (secant, inverse cubic, quadratic with Newton corrections, double secant,
bisection), the singularity test of the exit flag, the options ``TolX``, ``MaxIter``, ``MaxFunEvals``, ``OutputFcn`` and the
exit flags 1, 0, -1 and -5 are Octave's, so the iterates and the function-evaluation count are Octave's.

``fcn`` is a Python callable returning a float; ``FunValCheck`` (the guarded evaluation) is the caller's business because it
depends on how the function's value is represented (see ``matlab._fzero``).
"""
from __future__ import annotations

import math

import numpy as np

EPS = float(np.finfo(float).eps)


class FzeroError(Exception):
    """An ``error`` of fzero.m: ``identifier`` is its message identifier."""

    def __init__(self, msg, identifier=""):
        super().__init__(msg)
        self.identifier = identifier


def _sign(v):
    """Octave's ``sign``: NaN stays NaN."""
    return 0.0 if v == 0 else (math.copysign(1.0, v) if v == v else v)


def _omax(a, b):
    """Octave's ``max (a, b)``: a NaN argument is ignored."""
    if a != a:
        return b
    if b != b:
        return a
    return a if a >= b else b


def _omin(a, b):
    if a != a:
        return b
    if b != b:
        return a
    return a if a <= b else b


def _nunique(vals):
    """``length (unique (vals))`` of Octave: every NaN is distinct, ``0`` and ``-0`` are equal."""
    nans = sum(1 for v in vals if v != v)
    return nans + len({v for v in vals if v == v})


def fzero(fcn, x0, tolx=EPS, maxiter=math.inf, maxfev=math.inf, outfcn=None, displev=0, out=None):
    """``fzero.m``.  ``x0`` is a sequence (only its first two elements are read, as Octave reads ``x0(1)`` and ``x0(2)``);
    ``outfcn(x, optv, "iter")`` is called as Octave calls the output function (``optv`` a dict with ``funccount``, ``fval``,
    ``iteration``) and returns true to stop; ``displev`` is Octave's 0 (none), 1 (iter), 2 (final), 3 (notify), and ``out`` the
    function that receives its text (nothing is printed if ``None``).  Returns ``(x, fval, info, output)``."""
    def say(text):
        if out is not None:
            out(text)

    mu = 0.5
    info = 0
    niter = 0
    x = fval = a = fa = b = fb = math.nan
    x0 = list(x0)
    if not x0:
        raise FzeroError("index (_,1): out of bound; value 1 out of bound 0", "Octave:index-out-of-bounds")
    a = float(x0[0])
    fa = fcn(a)
    nfev = 1
    fmt_str = None
    if len(x0) > 1:
        b = float(x0[1])
        fb = fcn(b)
        nfev += 1
    else:
        if displev == 1:
            say(f"\nSearch for an interval around {a:g} containing a sign change:\n")
            say(" Fcn-count    a          f(a)             b          f(b)        Procedure")
        if abs(a) < .001:
            aa = 0.1 if a == 0 else _sign(a) * 0.1
        else:
            aa = a
        if displev == 1:
            say(" %4d  %13.6g %13.6g %13.6g %13.6g   %s" % (nfev, a, fa, a, fa, "initial interval"))
        for srch in (-.01, +.025, -.05, +.10, -.25, +.50, -1, +2.5, -5, +10, -50, +100, -500, +1000):
            b = aa + aa * srch
            fb = fcn(b)
            nfev += 1
            if displev == 1:
                say(" %4d  %13.6g %13.6g %13.6g %13.6g   %s" % (nfev, a, fa, b, fb, "search"))
            if _sign(fa) * _sign(fb) <= 0:
                break

    if b < a:
        a, b = b, a
        fa, fb = fb, fa

    if not (_sign(fa) * _sign(fb) <= 0):
        raise FzeroError("fzero: not a valid initial bracketing", "Octave:fzero:bracket")

    if displev == 1:
        say("\nSearch for a zero in the interval [%g, %g]:" % (a, b))
        say(" Fcn-count    x          f(x)             Procedure")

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
    if displev == 1:
        say(" %4d  %13.6g %13.6g        %s" % (nfev, u, fu, "initial"))

    macheps = EPS

    d = e = u
    fd = fe = fu
    mba = mu * (b - a)
    c = math.nan
    while niter < maxiter and nfev < maxfev:
        if itype == 1:
            # the initial test
            if b - a <= 2 * (2 * abs(u) * macheps + tolx):
                x, fval = u, fu
                info = 1
                break
            if abs(fa) <= 1e3 * abs(fb) and abs(fb) <= 1e3 * abs(fa):
                c = u - (a - b) / (fa - fb) * fu            # secant step
            else:
                c = 0.5 * (a + b)                            # bisection step
            d, fd = u, fu
            itype = 5
        elif itype in (2, 3):
            ll = _nunique([fa, fb, fd, fe])
            if ll == 4:
                # inverse cubic interpolation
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
                # quadratic interpolation + Newton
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
            # double secant step
            c = u - 2 * (b - a) / (fb - fa) * fu
            if abs(c - u) > 0.5 * (b - a):
                c = 0.5 * (b + a)                            # bisect if too far
            itype = 5
        elif itype == 5:
            c = 0.5 * (b + a)                                # bisection step
            itype = 2

        # don't let c come too close to a or b
        delta = 2 * 0.7 * (2 * abs(u) * macheps + tolx)
        if (b - a) <= 2 * delta:
            c = (a + b) / 2
        else:
            c = _omax(a + delta, _omin(b - delta, c))

        # calculate the new point
        x = c
        fc = fcn(c)
        fval = fc
        niter += 1
        nfev += 1
        if displev == 1:
            say(" %4d  %13.6g %13.6g        %s" % (nfev, x, fc, "interpolation"))

        # modification 2: skip inverse cubic interpolation if nonmonotonicity is detected
        if _sign(fc - fa) * _sign(fc - fb) >= 0:
            fe = fc
        else:
            e, fe = d, fd

        # bracketing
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
            raise FzeroError("fzero: zero point is not bracketed", "Octave:fzero:bracket")

        # the output function
        if outfcn is not None:
            if outfcn(x, {"funccount": float(nfev), "fval": fval, "iteration": float(niter)}, "iter"):
                info = -1
                break

        if abs(fa) < abs(fb):
            u, fu = a, fa
        else:
            u, fu = b, fb
        if b - a <= 2 * (2 * abs(u) * macheps + tolx):
            info = 1
            break

        # skip the bisection step after a successful reduction
        if itype == 5 and (b - a) <= mba:
            itype = 2
        if itype == 2:
            mba = mu * (b - a)

    # check the solution for a singularity by examining the slope
    if info == 1:
        if (b - a) != 0 and abs((fb - fa) / (b - a) / slope0) > _omax(1e6, 0.5 / (macheps + tolx)):
            info = -5

    if displev != 0:
        if info == 1:
            if displev != 3:
                say("\nAlgorithm converged.\n")
        elif info == -1:
            say("\nAlgorithm has been terminated by user.\n")
        elif info == -5:
            say("\nAlgorithm seemingly converged to a singular point.\n")
        else:
            say("\nMaximum number of iterations or function evaluations reached.\n")

    output = {"iterations": float(niter), "funcCount": float(nfev), "algorithm": "bisection, interpolation",
              "bracketx": [a, b], "brackety": [fa, fb]}
    return x, fval, info, output
