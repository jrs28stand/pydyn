# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
#
# Port of Octave 8.4's fsolve.m (scripts/optimization/fsolve.m, Copyright (C) 2008-2023 The Octave Project Developers,
# GPL-3.0-or-later) for the way Dynare's dynare_solve.m calls it with solve_algo = 0 under Octave: the analytic Jacobian
# (``Jacobian`` on), ``Updating`` off, no output function, ``AutoScaling`` off, ``TypicalX`` ones.  Modified in 2026 for Python.
"""``[x, fval, info, output, fjac] = fsolve (fcn, x0, options)`` of Octave 8.4 with an analytic Jacobian, statement for statement
(trust region with the dogleg step of ``__dogleg__``).  The Jacobian may be sparse (the stacked perfect foresight problem): then
``\\``, ``'*`` and ``*`` are the sparse operations of Octave (UMFPACK and the band solvers, sequential sums).  The arithmetic is
Octave's when :func:`pydyn.reflapack.exact` is on."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from . import reflapack as _rl
from . import refblas as _rb

_EPS = np.finfo(float).eps


def _norm(v):
    v = np.asarray(v, float).ravel()
    if not v.size:
        return 0.0
    return float(_rb.norm2(v)) if _rl.exact() else float(np.linalg.norm(v))


def _mldivide(r, b):
    if sparse.issparse(r):
        from .block_decomposed import _spsolve
        return _spsolve(r, b)
    if _rl.exact():
        return _rl.mldivide(r, b)
    from .steady import _octave_solve
    return _octave_solve(r, b)


def _mul(A, B, ta=False):
    B = np.asarray(B, float)
    if sparse.issparse(A):
        return np.asarray((A.T if ta else A) @ B)
    if _rl.exact():
        out = _rl.mtimes(np.asarray(A, float), B, ta=ta)
        return out.reshape(-1) if B.ndim == 1 else out
    return (A.T if ta else A) @ B


def _norm1(A):
    if sparse.issparse(A):
        return float(abs(A).sum(axis=0).max()) if A.shape[1] else 0.0
    return float(np.max(np.sum(np.abs(A), axis=0))) if A.size else 0.0


def _dogleg(r, b, d, delta):
    """``__dogleg__`` of fsolve.m."""
    x = _mldivide(r, b)
    xn = _norm(d * x)
    if xn > delta:
        s = _mul(r, b, ta=True) / d
        sn = _norm(s)
        if sn > 0:
            s = (s / sn) / d
            tn = _norm(_mul(r, s))
            snm = (sn / tn) / tn
            if snm < delta:
                bn = _norm(b)
                dxn = delta / xn
                snmd = snm / delta
                t = (bn / sn) * (bn / xn) * snmd
                t -= dxn * snmd ** 2 - np.sqrt((t - dxn) ** 2 + (1 - dxn ** 2) * (1 - snmd ** 2))
                alpha = dxn * (1 - snmd ** 2) / t
            else:
                alpha = 0.0
        else:
            alpha = delta / xn
            snm = 0.0
        x = alpha * x + ((1 - alpha) * min(snm, delta)) * s
    return x


def fsolve(fcn, x0, *, max_iter=400, max_fun_evals=None, tol_fun=1e-6, tol_x=1e-6):
    """``fcn(x, jac)`` returns the residuals (and, with ``jac`` true, ``(residuals, Jacobian)``).  Returns ``(x, fval, info, fjac,
    output)`` with ``output`` a dict (iterations, successful, funcCount); ``fjac`` the last Jacobian."""
    x = np.array(x0, float).ravel()
    n = x.size
    maxfev = 100 * n if max_fun_evals is None else max_fun_evals
    dg = 1.0 / np.ones(n)
    factor = 1
    niter = 1
    nfev = 1
    info = 0
    fval = np.asarray(fcn(x.copy(), False), float).ravel()
    fn = _norm(fval)
    m = fval.size
    macheps = _EPS
    nsuciter = 0
    fjac = None
    delta = xn = 0.0
    while niter < max_iter and nfev < maxfev and not info:
        fval, fjac = fcn(x.copy(), True)
        fval = np.asarray(fval, float).ravel()
        if fjac.shape != (m, n):
            raise ValueError(f"fsolve: Jacobian size should be ({m},{n}), not ({fjac.shape[0]},{fjac.shape[1]})")
        nfev += 1
        if niter == 1:
            xn = _norm(dg * x)
            delta = factor * max(xn, 1)
        lastratio = 0.0
        nfail = 0
        nsuc = 0
        decfac = 0.5
        while niter <= max_iter and nfev < maxfev and not info:
            if _norm1(fjac) < macheps * fjac.shape[0]:
                info = -2
                break
            s = -_dogleg(fjac, fval, dg, delta)
            w = fval + _mul(fjac, s)
            sn = _norm(dg * s)
            if niter == 1:
                delta = min(delta, sn)
            fval1 = np.asarray(fcn(x + s, False), float).ravel()
            fn1 = _norm(fval1)
            nfev += 1
            if fn1 < fn:
                actred = 1 - (fn1 / fn) ** 2
            else:
                actred = -1.0
            t = _norm(w)
            if t < fn:
                prered = 1 - (t / fn) ** 2
                ratio = actred / prered
            else:
                prered = 0.0
                ratio = 0.0
            if ratio < min(max(0.1, 0.8 * lastratio), 0.9):
                nsuc = 0
                nfail += 1
                delta *= decfac
                decfac **= 1.4142
                if fn <= tol_fun * n * xn:
                    info = 1
                elif delta <= 1e1 * macheps * xn:
                    info = -3
                    break
            else:
                lastratio = ratio
                decfac = 0.5
                nfail = 0
                nsuc += 1
                if abs(1 - ratio) <= 0.1:
                    delta = 1.4142 * sn
                elif ratio >= 0.5 or nsuc > 1:
                    delta = max(delta, 1.4142 * sn)
            if ratio >= 1e-4:
                x = x + s
                xn = _norm(dg * x)
                fval = fval1
                fn = fn1
                nsuciter += 1
            niter += 1
            if fn <= tol_fun * n * xn:
                info = 1
            elif ratio >= 1e-4:
                if sn <= tol_x * xn:
                    info = 2
                elif actred < tol_fun:
                    info = 3
            # updating is off: ``if (! updating || ...) break``
            break
    return x, fval, info, fjac, {"iterations": niter, "successful": nsuciter, "funcCount": nfev}
