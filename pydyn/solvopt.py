# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
#
# Port of Dynare 7.2's matlab/optimization/solvopt.m and apprgrdn.m: Shor's r-algorithm, SolvOpt version 1.1 by Alexei
# Kuntsevich and Franz Kappel (Copyright (C) 1997-2008), modified for Dynare by Giovanni Lombardo (Copyright (C) 2008-2015) and
# the Dynare Team (Copyright (C) 2015-2025); GPL-3.0-or-later.  Modified in 2026 for Python: only the unconstrained problem
# Dynare solves is ported (no constraint function, no constraint gradient); matrix products and norms are formed in the order
# of the reference BLAS and of Octave's ``norm`` (pydyn.refblas), as Octave 8.4 runs it here; the displays are not produced.
"""Dynare's ``mode_compute = 101`` (``solvopt``) as Octave runs it (``options_.solveopt``).

The objective is called with a column vector; ``fun(x)`` returns the value (numerical gradients, ``apprgrdn``) or, with
``analytic=True``, the pair ``(value, gradient)`` (what ``analytic_gradient_wrapper`` returns).  The messages SolvOpt displays
(``verbosity``) are not printed: they are returned in ``message`` as Dynare stores them."""
from __future__ import annotations

import math

import numpy as np

from . import refblas as _rb

__all__ = ["solvopt", "apprgrdn", "SOLVEOPT_DEFAULTS"]

#: options_.solveopt (default_option_values.m)
SOLVEOPT_DEFAULTS = dict(minimizer_indicator=-1, TolX=1e-6, TolFun=1e-6, MaxIter=15000, verbosity=1, TolXConstraint=1e-8,
                         SpaceDilation=2.5, LBGradientStep=1e-11)

_ERR = "SolvOpt error:"
_WRN = "SolvOpt warning:"
_ENDWARN = ["Premature stop is possible. Try to re-run the routine from the obtained point.",
            "Result may not provide the optimum. The function apparently has many extremum points.",
            "Result may be inaccurate in the coordinates. The function is flat at the optimum.",
            "Result may be inaccurate in a function value. The function is extremely steep at the optimum."]
_TERMWARN1 = "SolvOpt: Termination warning:"
_APPWARN = "The above warning may be reasoned by inaccurate gradient approximation."


def _sign(v):
    return int(v > 0) - int(v < 0)


def _norm(x):
    return _rb.norm2(x)


def _pw(a, b):
    """``a ^ b`` of Octave for real scalars (C ``pow``)."""
    return math.pow(a, b)


def apprgrdn(x, f, fun, deltax, obj=1):
    """``[g, fcount] = apprgrdn (x, f, fun, deltax, obj)``: forward-difference gradient with SolvOpt's step rules; ``x`` and
    ``deltax`` are 1-D arrays, ``fun`` takes and returns the 1-D argument as a column and a scalar."""
    x = np.asarray(x, float)
    n = x.size
    fcount = 0
    di = np.abs(x)
    di = np.where(di < 5e-15, 5e-15, di)
    di = deltax * di
    if obj:
        idx = np.abs(di) < 2e-10
        di = np.where(idx, 2e-10 * np.sign(di), di)
    else:
        idx = np.abs(di) < 5e-15
        di = np.where(idx, 5e-15 * np.sign(di), di)
    y = x.copy()
    g = np.full(n, np.nan)
    for i in range(n):
        y[i] = x[i] + di[i]
        fi = float(fun(y))
        fcount += 1
        if obj:
            if fi == f:
                for _ in range(3):
                    di[i] = di[i] * 10
                    y[i] = x[i] + di[i]
                    fi = float(fun(y))
                    fcount += 1
                    if fi != f:
                        break
        g[i] = (fi - f) / di[i]
        if obj:
            if idx.any() and idx[i]:
                y[i] = x[i] - di[i]
                fi = float(fun(y))
                fcount += 1
                g[i] = .5 * (g[i] + (f - fi) / di[i])
        y[i] = x[i]
    return g, fcount


def solvopt(x0, fun, analytic=False, options=None, allow_one_parameter=False):
    """``[x, f, exitflag, n_f_evals, n_grad_evals, k, message] = solvopt (x, fun, grad, [], [], optim)`` for the unconstrained
    problem.  ``options``: ``SOLVEOPT_DEFAULTS`` keys (``TolXConstraint`` is not used without constraints)."""
    optim = dict(SOLVEOPT_DEFAULTS)
    optim.update(options or {})
    optim["TolX"] = max(optim["TolX"], 1e-12)
    optim["TolFun"] = max(optim["TolFun"], 1e-12)
    optim["TolX"] = max(optim["LBGradientStep"] * 1e2, optim["TolX"])
    optim["TolX"] = min(optim["TolX"], 1)
    optim["TolFun"] = min(optim["TolFun"], 1)
    optim["SpaceDilation"] = max(optim["SpaceDilation"], 1.5)
    optim["LBGradientStep"] = max(optim["LBGradientStep"], 1e-11)
    tolx, tolfun = optim["TolX"], optim["TolFun"]
    app = not analytic
    x = np.array(x0, float).ravel()
    n = x.size
    if n <= 1 and not (allow_one_parameter and n == 1):
        return x, math.nan, -2, 0, 0, 0, _ERR + " Argument X has to be a row or column vector of dimension > 1."
    n_f_evals = 0
    n_grad_evals = 0
    epsnorm = 1e-15
    epsnorm2 = 1e-30
    h1 = float(_sign(optim["minimizer_indicator"]))
    k = 0
    wdef = 1 / optim["SpaceDilation"] - 1
    ajb = 1 + .1 / n ** 2
    ajp = 20
    ajpp = ajp
    ajs = 1.15
    knorms = 0
    gnorms = np.zeros(10)
    dq = 5.1
    du20, du10, du03 = 2, 1.5, 1.05
    kstore = 3
    nsteps = np.zeros(kstore)
    des = 6.3 if app else 3.3
    mxtc = 3
    termx = 0
    limxterm = 50
    ddx = max(1e-11, optim["LBGradientStep"])
    low_bound = -1 + 1e-4
    ZeroGrad = n * 1e-16
    nzero = 0
    lowxbound = max(tolx, 1e-3)
    lowfbound = tolfun ** 2
    krerun = 0
    detfr = tolfun * 100
    detxr = tolx * 10
    warnno = 0
    kflat = 0
    stepvanish = 0
    stopf = 0
    message = ""

    def evalf(z):
        return float(np.asarray(fun(z.copy())[0] if analytic else fun(z.copy())).ravel()[0])

    def evalfg(z):
        fv, gv = fun(z.copy())
        return float(np.asarray(fv).ravel()[0]), np.asarray(gv, float).ravel()

    if app:
        f = evalf(x)
    else:
        f, g = evalfg(x)
        n_grad_evals += 1
    n_f_evals += 1
    if math.isnan(f):
        msg = f"{_ERR} Function value does not exist (NaN is returned). Choose another starting point."
        return x, f, -3, n_f_evals, n_grad_evals, k, msg
    if abs(f) == math.inf:
        msg = f"{_ERR} Function equals infinity at the point. Choose another starting point."
        return x, f, -3, n_f_evals, n_grad_evals, k, msg
    xrec = x.copy()
    frec = f
    funapp = (lambda z: evalf(z)) if app else None
    if app:
        deltax = h1 * ddx * np.ones(n)
        g, fun_count = apprgrdn(x, f, funapp, deltax, 1)
        n_f_evals += fun_count
    ng = _norm(g)
    if g.size != n:
        return x, f, -4, n_f_evals, n_grad_evals, k, f"{_ERR} <grad> returns an improper matrix. Check the dimension."
    if math.isnan(ng):
        return x, f, -4, n_f_evals, n_grad_evals, k, (f"{_ERR} Gradient does not exist (NaN is returned by <grad>). "
                                                      "Choose another starting point.")
    if ng == math.inf:
        return x, f, -4, n_f_evals, n_grad_evals, k, f"{_ERR} Gradient equals infinity at the starting point. Choose another starting point."
    if ng < ZeroGrad:
        return x, f, -4, n_f_evals, n_grad_evals, k, f"{_ERR} Gradient equals zero at the starting point. Choose another starting point."
    grec = g.copy()
    nng = ng
    h = h1 * math.sqrt(tolx) * float(np.max(np.abs(x)))
    if abs(optim["minimizer_indicator"]) != 1:
        h = h1 * max(abs(optim["minimizer_indicator"]), abs(h))
    else:
        h = h1 * max(1 / math.log(ng + 1.1), abs(h))
    kd = 4
    xx = x.copy()
    dx = 0.0
    knan = 0
    kc = 0
    while True:                                           # restarts
        kcheck = 0
        kg = 0
        kj = 0
        B = np.eye(n)
        fst = f
        g1 = g.copy()
        dx = 0.0
        while True:                                       # iterations
            k += 1
            kcheck += 1
            laststep = dx
            gamma = 1 + max(_pw(ajb, (ajp - kcheck) * n), 2 * tolfun)
            gamma = min(gamma, _pw(ajs, max(1.0, math.log10(nng + 1))))
            gt = _rb.gemv_t(B, g)
            w = wdef
            if _rb.ddot(gt / _norm(gt), g1 / _norm(g1)) < low_bound:
                if kj == 2:
                    xx = x.copy()
                if kj == 0:
                    kd = 4
                kj += 1
                w = -.9
                h = h * 2
                if kj > 2 * kd:
                    kd += 1
                    warnno = 1
            else:
                kj = 0
            z = gt - g1
            nrmz = _norm(z)
            if nrmz > epsnorm * _norm(gt):
                z = z / nrmz
                g1 = gt + (w * _rb.ddot(z, gt)) * z
                B = B + np.outer(w * _rb.gemv_n(B, z), z)
            else:
                z = np.zeros(n)
                nrmz = 0.0
                g1 = gt.copy()
            d1 = _norm(g1)
            g0 = _rb.gemv_n(B, g1 / d1)
            if kcheck > 1:
                idx = np.flatnonzero(np.abs(g) > ZeroGrad)
                numelem = idx.size
                if numelem > 0:
                    grbnd = epsnorm * numelem ** 2
                    if bool(np.all(np.abs(g1[idx]) <= np.abs(g[idx]) * grbnd)) or nrmz == 0:
                        if abs(fst - f) < abs(f) * .01:
                            ajp = ajp - 10 * n
                        else:
                            ajp = ajpp
                        h = h1 * dx / 3
                        k -= 1
                        break
            xopt = x.copy()
            fopt = f
            k1 = k2 = ksm = kc = knan = 0
            hp = h
            while True:                                   # one-dimensional search
                x1 = x.copy()
                f1 = f
                x = x + hp * g0
                f = evalf(x)
                n_f_evals += 1
                if h1 * f == math.inf:
                    return x, f, -7, n_f_evals, n_grad_evals, k, f"{_ERR} Function is unbounded."
                if abs(f) == math.inf or math.isnan(f):
                    message = f"{_WRN} " + ("Function value does not exist (NaN is returned)." if math.isnan(f)
                                            else "Function equals infinity at the point.")
                    if ksm or kc >= mxtc:
                        return x1, f1, -3, n_f_evals, n_grad_evals, k, message
                    k2 += 1
                    k1 = 0
                    hp = hp / dq
                    x = x1.copy()
                    f = f1
                    knan = 1
                elif bool(np.all(np.abs(x - x1) < np.abs(x) * epsnorm)):
                    stepvanish += 1
                    if stepvanish >= 5:
                        return x, f, -14, n_f_evals, n_grad_evals, k, f"{_TERMWARN1} {_ENDWARN[3]}"
                    x = x1.copy()
                    f = f1
                    hp = hp * 10
                    ksm = 1
                elif h1 * f < h1 * _pw(gamma, _sign(f1)) * f1:
                    if ksm:
                        break
                    k2 += 1
                    k1 = 0
                    hp = hp / dq
                    x = x1.copy()
                    f = f1
                    if kc >= mxtc:
                        break
                else:
                    if h1 * f <= h1 * f1:
                        break
                    k1 += 1
                    if k2 > 0:
                        kc += 1
                    k2 = 0
                    if k1 >= 20:
                        hp = du20 * hp
                    elif k1 >= 10:
                        hp = du10 * hp
                    elif k1 >= 3:
                        hp = du03 * hp
            dx = _norm(xopt - x)
            if kg < kstore:
                kg += 1
            if kg >= 2:
                nsteps[1:kg] = nsteps[0:kg - 1].copy()
            nsteps[0] = dx / (abs(h) * _norm(g0))
            kk = _rb.seqsum(nsteps[:kg] * np.arange(kg, 0, -1)) / float(sum(range(kg, 0, -1)))
            if kk > des:
                if kg == 1:
                    h = h * (kk - des + 1)
                else:
                    h = h * math.sqrt(kk - des + 1)
            elif kk < des:
                h = h * math.sqrt(kk / des)
            stepvanish = stepvanish + ksm
            if app:
                deltax = np.sign(g0)
                deltax[deltax == 0] = 1.0
                deltax = h1 * ddx * deltax
                g, fun_count = apprgrdn(x, f, funapp, deltax, 1)
                n_f_evals += fun_count
            else:
                _, g = evalfg(x)
                n_grad_evals += 1
            ng = _norm(g)
            if math.isnan(ng):
                return x, f, -4, n_f_evals, n_grad_evals, k, f"{_ERR} Gradient does not exist (NaN is returned by <grad>)."
            if ng == math.inf:
                return x, f, -4, n_f_evals, n_grad_evals, k, f"{_ERR} Gradient equals infinity at the starting point."
            if ng < ZeroGrad:
                ng = ZeroGrad
            if h1 * f > h1 * frec:
                frec = f
                xrec = x.copy()
                grec = g.copy()
            if ng > ZeroGrad:
                if knorms < 10:
                    knorms += 1
                if knorms >= 2:
                    gnorms[1:knorms] = gnorms[0:knorms - 1].copy()
                gnorms[0] = ng
                pr = 1.0
                for v in gnorms[:knorms]:
                    pr = pr * v
                nng = _pw(pr, 1 / knorms)
            termflag = 1
            if kcheck <= 5:
                termflag = 0
            if knan:
                termflag = 0
            if kc >= mxtc:
                termflag = 0
            if termflag:
                idx = np.flatnonzero(np.abs(x) >= lowxbound)
                if idx.size == 0 or bool(np.all(np.abs(xopt[idx] - x[idx]) <= tolx * np.abs(x[idx]))):
                    termx += 1
                    if (abs(f - frec) > detfr * abs(f) and abs(f - fopt) <= tolfun * abs(f) and krerun <= 3):
                        if bool(np.any(np.abs(xrec[idx] - x[idx]) > detxr * np.abs(x[idx]))):
                            x = xrec.copy()
                            f = frec
                            g = grec.copy()
                            ng = _norm(g)
                            krerun += 1
                            h = h1 * max(dx, detxr * _norm(x)) / krerun
                            warnno = 2
                            break
                        h = h * 10
                    elif abs(f - fopt) <= tolfun * abs(f) or abs(f) <= lowfbound or (abs(f - fopt) <= tolfun and termx >= limxterm):
                        if stopf:
                            if dx <= laststep:
                                if warnno == 1 and ng < math.sqrt(tolfun):
                                    warnno = 0
                                if not app:
                                    if bool(np.any(np.abs(g) <= epsnorm2)):
                                        warnno = 3
                                if warnno != 0:
                                    exitflag = -warnno - 10
                                    message = f"{_TERMWARN1} {_ENDWARN[warnno - 1]}"
                                    if app:
                                        message = message + " " + _APPWARN
                                else:
                                    exitflag = k
                                    message = "SolvOpt: Normal termination."
                                return x, f, exitflag, n_f_evals, n_grad_evals, k, message
                        else:
                            stopf = 1
                    elif dx < 1e-12 * max(_norm(x), 1) and termx >= limxterm:
                        message = f"{_TERMWARN1} {_ENDWARN[3]}"
                        if app:
                            message = message + " " + _APPWARN
                        return xrec, frec, -14, n_f_evals, n_grad_evals, k, message
                    else:
                        stopf = 0
            if k == optim["MaxIter"]:
                return x, f, -9, n_f_evals, n_grad_evals, k, f"{_WRN} Iterations limit exceeded."
            if ng <= ZeroGrad:
                nzero += 1
                if nzero >= 3:
                    return x, f, -8, n_f_evals, n_grad_evals, k, f"{_WRN} Gradient is zero at the point, but stopping criteria are not fulfilled."
                g0 = -h * g0 / 2
                for _ in range(10):
                    x = x + g0
                    f = evalf(x)
                    n_f_evals += 1
                    if abs(f) == math.inf:
                        return x, f, -3, n_f_evals, n_grad_evals, k, f"{_ERR} Function equals infinity at the point."
                    if math.isnan(f):
                        return x, f, -3, n_f_evals, n_grad_evals, k, f"{_ERR} Function value does not exist (NaN is returned)."
                    if app:
                        deltax = np.sign(g0)
                        deltax[deltax == 0] = 1.0
                        deltax = h1 * ddx * deltax
                        g, fun_count = apprgrdn(x, f, funapp, deltax, 1)
                        n_f_evals += fun_count
                    else:
                        _, g = evalfg(x)
                        n_grad_evals += 1
                    ng = _norm(g)
                    if ng == math.inf:
                        return x, f, -4, n_f_evals, n_grad_evals, k, f"{_ERR} Gradient equals infinity at the starting point."
                    if math.isnan(ng):
                        return x, f, -4, n_f_evals, n_grad_evals, k, f"{_ERR} Gradient does not exist (NaN is returned by <grad>)."
                    if ng > ZeroGrad:
                        break
                if ng <= ZeroGrad:
                    return x, f, -8, n_f_evals, n_grad_evals, k, f"{_TERMWARN1} Gradient is zero at the point, but stopping criteria are not fulfilled."
                h = h1 * dx
                break
            if abs(f - fopt) < abs(fopt) * tolfun and kcheck > 5 and ng < 1:
                idx = np.flatnonzero(np.abs(g) <= epsnorm2)
                ni = idx.size
                if 1 <= ni <= n / 2 and kflat <= 3:
                    kflat += 1
                    warnno = 1
                    x1 = x.copy()
                    fm = f
                    for j in idx:
                        y = x[j]
                        f2 = fm
                        if y == 0:
                            x1[j] = 1
                        elif abs(y) < 1:
                            x1[j] = _sign(y)
                        else:
                            x1[j] = y
                        for _ in range(20):
                            x1[j] = x1[j] / 1.15
                            f1 = evalf(x1)
                            n_f_evals += 1
                            if abs(f1) != math.inf and not math.isnan(f1):
                                if h1 * f1 > h1 * fm:
                                    y = x1[j]
                                    fm = f1
                                elif h1 * f2 > h1 * f1:
                                    break
                                elif f2 == f1:
                                    x1[j] = x1[j] / 1.5
                                f2 = f1
                        x1[j] = y
                    if h1 * fm > h1 * f:
                        if app:
                            deltax = h1 * ddx * np.ones(n)
                            gt, fun_count = apprgrdn(x1, fm, funapp, deltax, 1)
                            n_f_evals += fun_count
                        else:
                            _, gt = evalfg(x1)
                            n_grad_evals += 1
                        ngt = _norm(gt)
                        if not math.isnan(ngt) and ngt > epsnorm2:
                            tolfun = tolfun / 5
                            optim["TolFun"] = tolfun
                            x = x1.copy()
                            g = gt.copy()
                            ng = ngt
                            f = fm
                            h = h1 * dx / 3
                            break
