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


def _fdjac(fcn, x, fvec, typicalx, cdif):
    """``__fdjac__ (fcn, x, fvec, typicalx, cdif)`` of Octave 8.4 (private to scripts/optimization), for a vector function: the
    forward (or central) finite-difference Jacobian, steps ``sqrt(eps)`` (``eps^(1/3)``) times ``max (abs (x), typicalx)``.
    ``fcn(x)`` returns the residual vector."""
    x = np.asarray(x, float).ravel()
    n = x.size
    fvec = np.asarray(fvec, float).ravel()
    fjac = np.zeros((fvec.size, n))
    if cdif:
        err = max(_EPS, 0.0) ** (1.0 / 3.0)
        h = err * np.maximum(np.abs(x), typicalx)
        for i in range(n):
            x1 = x.copy()
            x2 = x.copy()
            x1[i] += h[i]
            x2[i] -= h[i]
            fjac[:, i] = (np.asarray(fcn(x1), float).ravel() - np.asarray(fcn(x2), float).ravel()) / (x1[i] - x2[i])
    else:
        err = np.sqrt(max(_EPS, 0.0))
        signp = np.sign(x)
        signp[signp == 0] = 1.0
        h = err * signp * np.maximum(np.abs(x), typicalx)
        for i in range(n):
            x1 = x.copy()
            x1[i] += h[i]
            fjac[:, i] = (np.asarray(fcn(x1), float).ravel() - fvec) / (x1[i] - x[i])
    return fjac


def _guarded(fcn):
    """fsolve.m's ``guarded_eval`` (``FunValCheck`` on, real equations)."""
    def g(x, jac):
        out = fcn(x, jac)
        fx = out[0] if jac else out
        jx = out[1] if jac else None
        fx = np.asarray(fx)
        if np.iscomplexobj(fx) or (jx is not None and np.iscomplexobj(jx)):
            raise ValueError("fsolve: non-real value encountered")
        if np.any(np.isnan(fx)):
            raise ValueError("fsolve: NaN value encountered")
        if np.any(np.isinf(fx)):
            raise ValueError("fsolve: Inf value encountered")
        return out
    return g


def fsolve(fcn, x0, *, max_iter=400, max_fun_evals=None, tol_fun=1e-6, tol_x=1e-6, jacobian=True, fin_diff_type="forward",
           typical_x=None, auto_scaling=False, fun_val_check=False):
    """``fcn(x, jac)`` returns the residuals (and, with ``jac`` true, ``(residuals, Jacobian)``).  Returns ``(x, fval, info, fjac,
    output)`` with ``output`` a dict (iterations, successful, funcCount); ``fjac`` the last Jacobian.

    Options as Octave's ``optimset`` names them: ``Jacobian`` (``jacobian``: on, the default here, or off: ``__fdjac__`` with
    ``FinDiffType`` and ``TypicalX``, counting ``(1 + cdif) * n`` evaluations), ``AutoScaling``, ``FunValCheck``, ``MaxIter``,
    ``MaxFunEvals`` (default ``100 * n``), ``TolFun``, ``TolX``.  ``Updating`` and ``ComplexEqn`` are not ported, and neither
    are non-square systems (callers refuse them)."""
    x = np.array(x0, float).ravel()
    n = x.size
    has_jac = bool(jacobian)
    cdif = str(fin_diff_type).lower() == "central"
    typicalx = np.ones(n) if typical_x is None or np.size(typical_x) == 0 else np.broadcast_to(np.asarray(typical_x, float).ravel(), (n,)).copy()
    if fun_val_check:
        fcn = _guarded(fcn)
    maxfev = 100 * n if max_fun_evals is None else max_fun_evals
    dg = 1.0 / typicalx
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
        if has_jac:
            fval, fjac = fcn(x.copy(), True)
            fval = np.asarray(fval, float).ravel()
            if fjac.shape != (m, n):
                raise ValueError(f"fsolve: Jacobian size should be ({m},{n}), not ({fjac.shape[0]},{fjac.shape[1]})")
            nfev += 1
        else:
            fjac = _fdjac(lambda y: fcn(y, False), x.copy(), fval, typicalx, cdif)
            nfev += (1 + int(cdif)) * n
        if auto_scaling:
            # norm (fjac, "columns").'
            jcn = np.array([_norm(fjac[:, j].toarray().ravel() if sparse.issparse(fjac) else fjac[:, j]) for j in range(n)])
            if niter == 1:
                dg = jcn.copy()
                dg[dg == 0] = 1.0
            else:
                dg = np.maximum(0.1 * dg, jcn)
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


class FsolveOptionError(NotImplementedError):
    """An option of ``optimset``/``optimoptions`` for fsolve that pydyn's port does not honour (it is refused, not ignored)."""


#: options Octave's fsolve.m does not read (``Display`` is "accepted but not honoured under Octave", as dynare_solve.m notes)
_NO_EFFECT = {"display", "diagnostics"}


def parse_fsolve_options(spec):
    """``fsolve_options = ('Name', value, ...)`` (Dynare's string, a dict, or a sequence) as a dict with lower-case names."""
    from .estimation import _parse_optim
    return {str(k).lower(): v for k, v in _parse_optim(spec).items()}


def fsolve_kwargs(opts, base, where="fsolve"):
    """The keyword arguments of :func:`fsolve` after ``optimset (options, opts...)``: ``base`` are the options the caller set
    first (Dynare: ``MaxFunEvals``, ``MaxIter``, ``TolFun``, ``TolX``, ``Jacobian``), ``opts`` the user's (a dict from
    :func:`parse_fsolve_options`), which override them.  Options the port cannot honour (``Updating`` on, ``ComplexEqn`` on,
    ``OutputFcn``) raise :class:`FsolveOptionError`."""
    kw = dict(base)

    def num(v, name):
        if isinstance(v, str):
            from .estimation import eval_matrix_expression
            v = eval_matrix_expression(v, name)
        a = np.asarray(v, float)
        return a

    def onoff(v, name):
        t = str(v).strip().lower()
        if t in ("on", "true", "1"):
            return True
        if t in ("off", "false", "0"):
            return False
        raise FsolveOptionError(f"{where}: invalid value {v!r} of the option {name!r} (expected 'on' or 'off')")
    for k, v in (opts or {}).items():
        if k in _NO_EFFECT:
            continue
        if k == "maxiter":
            kw["max_iter"] = float(num(v, k).ravel()[0])
        elif k == "maxfunevals":
            a = num(v, k)
            kw["max_fun_evals"] = None if a.size == 0 else float(a.ravel()[0])
        elif k == "tolfun":
            kw["tol_fun"] = float(num(v, k).ravel()[0])
        elif k == "tolx":
            kw["tol_x"] = float(num(v, k).ravel()[0])
        elif k == "jacobian":
            kw["jacobian"] = onoff(v, "Jacobian")
        elif k == "findifftype":
            t = str(v).strip().lower()
            if t not in ("forward", "central"):
                raise FsolveOptionError(f"{where}: invalid value {v!r} of the option 'FinDiffType'")
            kw["fin_diff_type"] = t
        elif k == "typicalx":
            a = num(v, k)
            kw["typical_x"] = None if a.size == 0 else a.ravel()
        elif k == "autoscaling":
            kw["auto_scaling"] = onoff(v, "AutoScaling")
        elif k == "funvalcheck":
            kw["fun_val_check"] = onoff(v, "FunValCheck")
        elif k == "updating":
            if onoff(v, "Updating"):
                raise FsolveOptionError(f"{where}: fsolve option Updating='on' (Broyden updates of the Jacobian) is not supported by pydyn")
        elif k == "complexeqn":
            if onoff(v, "ComplexEqn"):
                raise FsolveOptionError(f"{where}: fsolve option ComplexEqn='on' (complex equations) is not supported by pydyn")
        elif k == "outputfcn":
            if not (isinstance(v, str) and v.strip() in ("", "[]")) and np.size(v) != 0:
                raise FsolveOptionError(f"{where}: fsolve option OutputFcn is not supported by pydyn")
        else:
            raise FsolveOptionError(f"{where}: fsolve option {k!r} is not supported by pydyn (supported: TolX, TolFun, MaxIter, "
                                    "MaxFunEvals, Jacobian, FinDiffType, TypicalX, AutoScaling, FunValCheck; Display and "
                                    "Diagnostics have no effect under Octave)")
    if kw.get("max_iter") is not None and not isinstance(kw["max_iter"], (int, float)):
        kw["max_iter"] = float(kw["max_iter"])
    return kw
