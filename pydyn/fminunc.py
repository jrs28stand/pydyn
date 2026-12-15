# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
#
# Port of Octave 8.4's fminunc.m (scripts/optimization/fminunc.m, Copyright (C) 2008-2023 The Octave Project Developers,
# GPL-3.0-or-later) and of its private helper __fdjac__.m (finite-difference Jacobian), with cholupdate (the rank-one
# Cholesky update/downdate of qrupdate that Octave's cholupdate calls) written out in numpy.  Modified in 2026 for Python
# (this file keeps the algorithm, defaults, finite-difference steps and stopping rules of the original).
"""Dynare's ``mode_compute = 3`` / ``osr(opt_algo=3)``: ``fminunc`` as Octave runs it (the reference pydyn is validated
against runs Dynare under Octave 8.4).  MATLAB's own ``fminunc`` is closed source and takes other steps."""
from __future__ import annotations

import numpy as np

from .refblas import ddot as _dot, gemv_n as _gemv_n, gemv_t as _gemv_t, norm2 as _norm

__all__ = ["fminunc", "cholupdate", "fdjac", "dynare_fminunc_options"]

_EPS = np.finfo(float).eps


def _utsolve(A, b):
    """``A \\ b`` for upper-triangular ``A`` as Octave does it (reference ``dtrtrs`` -> ``dtrsm('L','U','N','N')``)."""
    b = np.array(b, float).ravel()
    for k in range(A.shape[0] - 1, -1, -1):
        if b[k] != 0.0:
            b[k] = b[k] / A[k, k]
            b[:k] = b[:k] - b[k] * A[:k, k]
    return b


def _ltsolve(A, b):
    """``A \\ b`` for lower-triangular ``A`` (reference ``dtrsm('L','L','N','N')``)."""
    b = np.array(b, float).ravel()
    n = A.shape[0]
    for k in range(n):
        if b[k] != 0.0:
            b[k] = b[k] / A[k, k]
            b[k + 1:] = b[k + 1:] - b[k] * A[k + 1:, k]
    return b


def _utsolve_t(A, b):
    """``A' \\ b`` for upper-triangular ``A`` (reference ``dtrsv('U','T','N')``, qrupdate's first step of a downdate)."""
    b = np.array(b, float).ravel()
    for j in range(A.shape[0]):
        t = b[j]
        for i in range(j):
            t = t - A[i, j] * b[i]
        b[j] = t / A[j, j]
    return b


def _givens(f, g):
    """LAPACK (3.10 and later) dlartg: c, s, r with [c s; -s c] [f; g] = [r; 0]."""
    from .lapack_ref import dlartg
    return dlartg(f, g)


def cholupdate(R, x, sign="+"):
    """``[R1, err] = cholupdate (R, x, op)`` for upper-triangular ``R``: ``R1' * R1 = R' * R + x * x'`` (op ``"+"``) or
    ``R' * R - x * x'`` (op ``"-"``).  ``err`` is 0, or 1 when the downdate would make the matrix indefinite (R is then
    returned unchanged, as the library leaves it unusable and fminunc resets it), or 2 when R is singular."""
    R = np.array(R, float, copy=True)
    x = np.array(x, float).ravel().copy()
    n = R.shape[0]
    if sign == "+":
        for i in range(n):
            c, s, r = _givens(R[i, i], x[i])
            R[i, i] = r
            if i + 1 < n:
                Ri = R[i, i + 1:].copy()
                xi = x[i + 1:].copy()
                R[i, i + 1:] = c * Ri + s * xi
                x[i + 1:] = c * xi - s * Ri
            if R[i, i] < 0:
                R[i, :] = -R[i, :]
        return R, 0
    # downdate (qrupdate dch1dn): solve R' p = x, then rotate
    if np.any(np.diag(R) == 0):
        return R, 2
    p = _utsolve_t(R, x)
    from .lapack_ref import _dnrm2
    rho = _dnrm2(p)
    if rho >= 1.0:
        return R, 1
    rho = np.sqrt(1.0 - rho * rho)
    w = np.zeros(n)
    c = np.zeros(n)
    s = np.zeros(n)
    for i in range(n - 1, -1, -1):
        c[i], s[i], rho = _givens(rho, p[i])
    # apply the stored rotations column by column (qrupdate dch1dn)
    for i in range(n):
        ri = 0.0
        for j in range(i, -1, -1):
            t = c[j] * ri + s[j] * R[j, i]
            R[j, i] = c[j] * R[j, i] - s[j] * ri
            ri = t
        if R[i, i] < 0:
            R[:i + 1, i] = -R[:i + 1, i]
    return R, 0


def fdjac(fcn, x, fvec, typicalx, cdif, err=0.0, batch=None):
    """``__fdjac__ (fcn, x, fvec, typicalx, cdif)`` for a scalar objective: the forward (or central) finite-difference
    gradient with Octave's steps (``sqrt(eps)`` or ``eps^(1/3)`` times ``max(|x|, typicalx)``).  ``batch(points)``, if given,
    returns ``[fcn(q) for q in points]`` for all the points of the gradient at once (in the order of Octave's loop: ``x + h_i``,
    then ``x - h_i`` with central differences, for i = 1, ..., n); the arithmetic is the same either way."""
    x = np.asarray(x, float)
    n = x.size
    g = np.zeros(n)
    if cdif:
        e = max(_EPS, err) ** (1.0 / 3.0)
        h = e * np.maximum(np.abs(x), typicalx)
        x1s, x2s = [], []
        for i in range(n):
            x1 = x.copy()
            x2 = x.copy()
            x1[i] += h[i]
            x2[i] -= h[i]
            x1s.append(x1)
            x2s.append(x2)
        if batch is not None:
            v = [float(f) for f in batch([q for pair in zip(x1s, x2s) for q in pair])]
            f1, f2 = v[0::2], v[1::2]
        else:
            f1, f2 = [], []
            for i in range(n):
                f1.append(fcn(x1s[i]))
                f2.append(fcn(x2s[i]))
        for i in range(n):
            g[i] = (f1[i] - f2[i]) / (x1s[i][i] - x2s[i][i])
    else:
        e = np.sqrt(max(_EPS, err))
        signp = np.sign(x)
        signp[signp == 0] = 1.0
        h = e * signp * np.maximum(np.abs(x), typicalx)
        x1s = []
        for i in range(n):
            x1 = x.copy()
            x1[i] += h[i]
            x1s.append(x1)
        f1 = [float(f) for f in batch(x1s)] if batch is not None else [fcn(q) for q in x1s]
        for i in range(n):
            g[i] = (f1[i] - fvec) / (x1s[i][i] - x[i])
    return g


def _doglegm(r, g, d, delta):
    """``__doglegm__``: the double-dogleg trust-region step."""
    b = _ltsolve(np.ascontiguousarray(r.T), g)               # r' \ g: Octave sees a lower-triangular matrix
    x = _utsolve(r, b)
    xn = _norm(d * x)
    if xn > delta:
        s = g / d
        sn = _norm(s)
        if sn > 0:
            s = (s / sn) / d
            tn = _norm(_gemv_n(r, s))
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


def fminunc(fcn, x0, *, grad_obj=False, fin_diff_type="forward", max_iter=400, max_fun_evals=None, tol_fun=1e-6,
            tol_x=1e-6, typical_x=None, auto_scaling=False, trace=None, batch=None):
    """Octave's ``fminunc`` (options ``GradObj``, ``FinDiffType``, ``MaxIter``, ``MaxFunEvals``, ``TolFun``, ``TolX``,
    ``TypicalX``, ``AutoScaling``; Octave's own defaults for those not given: ``MaxIter`` 400, ``MaxFunEvals``
    ``100 * n``, ``TolFun`` and ``TolX`` as the arguments here).  ``fcn(x)`` returns the value, or ``(value, gradient)`` when
    ``grad_obj`` (then it is only called with the gradient requested).  Returns ``(x, fval, info, output)`` with
    ``output`` a dict of ``iterations``, ``successful`` and ``funcCount``.  ``trace(niter, delta, grad, hesr, s)``, if given,
    is called after every trust-region step is computed (verification hook, tools/verify_optimisers).  ``batch(points)``, if
    given, returns ``[fcn(q) for q in points]`` for the points of one finite-difference gradient (see :func:`fdjac`; with
    ``grad_obj`` there is none), so that they can be evaluated at once, by worker processes for ``UseParallel``."""
    x = np.array(x0, float).ravel()
    n = x.size
    cdif = str(fin_diff_type).lower() == "central"
    maxfev = 100 * n if max_fun_evals is None else max_fun_evals
    typicalx = np.ones(n) if typical_x is None or np.size(typical_x) == 0 else np.asarray(typical_x, float).ravel()
    autoscale = bool(auto_scaling)
    dg = None if autoscale else 1.0 / typicalx
    tolx, tolf = tol_x, tol_fun
    factor = 0.1
    niter = 1
    nfev = 0
    info = 0
    if grad_obj:
        def f_only(v):
            return float(fcn(v)[0])
    else:
        def f_only(v):
            return float(fcn(v))
    fval = f_only(x)
    nsuciter = 0
    lastratio = 0.0
    grad = None
    hesr = None
    w = s = None
    xn = delta = 0.0
    while niter < max_iter and nfev < maxfev and not info:
        grad0 = grad
        if grad_obj:
            fval, g = fcn(x)
            fval = float(fval)
            grad = np.asarray(g, float).ravel()
            nfev += 1
        else:
            grad = fdjac(f_only, x, fval, typicalx, cdif, batch=batch)
            nfev += (1 + int(cdif)) * n
        if niter == 1:
            hesr = np.eye(n)
        else:
            y = grad - grad0
            sBs = _dot(w, w)
            Bs = _gemv_t(hesr, w)
            sy = _dot(y, s)
            theta = 0.8 / max(1 - sy / sBs, 0.8)
            r = theta * y + (1 - theta) * Bs
            hesr, _ = cholupdate(hesr, r / np.sqrt(_dot(s, r)), "+")
            hesr, err = cholupdate(hesr, Bs / np.sqrt(sBs), "-")
            if err:
                hesr = np.eye(n)
        if autoscale:
            d2f = np.array([_norm(hesr[:, j]) for j in range(hesr.shape[1])])   # norm (hesr, "columns"): Octave's accumulator
            dg = d2f if niter == 1 else np.maximum(0.1 * dg, d2f)
        if niter == 1:
            xn = _norm(dg * x)
            delta = factor * max(xn, 1.0)
        if _norm(grad) <= tolf * n * xn:
            info = 1
            break
        suc = False
        decfac = 0.5
        while not suc and niter <= max_iter and nfev < maxfev and not info:
            s = -_doglegm(hesr, grad, dg, delta)
            if trace is not None:
                trace(niter, delta, grad, hesr, s)
            sn = _norm(dg * s)
            if niter == 1:
                delta = min(delta, sn)
            fval1 = f_only(x + s)
            nfev += 1
            if fval1 < fval:
                actred = (fval - fval1) / (abs(fval1) + abs(fval))
            else:
                actred = -1.0
            w = _gemv_n(hesr, s)
            t = 0.5 * _dot(w, w) + _dot(grad, s)
            if t < 0:
                prered = -t / (abs(fval) + abs(fval + t))
                ratio = actred / prered
            else:
                prered = 0.0
                ratio = 0.0
            if ratio < min(max(0.1, 0.8 * lastratio), 0.9):
                delta *= decfac
                decfac **= 1.4142
                if delta <= 10 * _EPS * xn:
                    info = -3
                    break
            else:
                lastratio = ratio
                decfac = 0.5
                if abs(1 - ratio) <= 0.1:
                    delta = 1.4142 * sn
                elif ratio >= 0.5:
                    delta = max(delta, 1.4142 * sn)
            if ratio >= 1e-4:
                x = x + s
                xn = _norm(dg * x)
                fval = fval1
                nsuciter += 1
                suc = True
            niter += 1
            if ratio >= 1e-4:
                if sn <= tolx * xn:
                    info = 2
                elif actred < tolf:
                    info = 3
    return x, float(fval), info, {"iterations": niter, "successful": nsuciter, "funcCount": nfev}


def dynare_fminunc_options(optim=None, grad_obj=False, where="mode_compute=3") -> dict:
    """The keyword arguments of :func:`fminunc` that ``dynare_minimize_objective.m`` (case 3) builds under Octave:
    ``optimset('display','iter','MaxFunEvals',100000,'TolFun',1e-8,'TolX',1e-6)`` updated with the ``optim`` string
    (names as ``optimset`` takes them, case-insensitively) and ``GradObj`` on for ``analytic_derivation``.  Options that
    Octave's fminunc does not read are refused, except ``Display``/``verbosity`` (output only) and Dynare's
    ``FiniteDifferenceType``, which Octave's optimset warns about and fminunc ignores (``FinDiffType`` is its name)."""
    import warnings
    kw = {"max_fun_evals": 100000, "tol_fun": 1e-8, "tol_x": 1e-6, "grad_obj": bool(grad_obj)}
    for k, v in dict(optim or {}).items():
        lk = str(k).lower()
        if lk == "maxiter":
            kw["max_iter"] = float(v)
        elif lk == "maxfunevals":
            kw["max_fun_evals"] = float(v)
        elif lk == "tolfun":
            kw["tol_fun"] = float(v)
        elif lk == "tolx":
            kw["tol_x"] = float(v)
        elif lk == "findifftype":
            kw["fin_diff_type"] = str(v)
        elif lk == "gradobj":
            kw["grad_obj"] = str(v).lower() == "on"
        elif lk == "autoscaling":
            kw["auto_scaling"] = str(v).lower() == "on"
        elif lk == "typicalx":
            kw["typical_x"] = v
        elif lk in ("display", "verbosity"):
            pass
        elif lk == "finitedifferencetype":
            warnings.warn("optimset: unrecognized option: FiniteDifferenceType (Octave's fminunc knows FinDiffType; "
                          "the option has no effect, as in Octave)")
        else:
            raise NotImplementedError(f"optim: {k!r} with {where} (Octave's fminunc) is not supported")
    return kw
