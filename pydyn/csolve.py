# This file is part of pydyn.
#
# It is a Python port of Dynare 7.2's matlab/optimization/csolve.m (Copyright (C) 1993-2007 Christopher Sims,
# 2007-2023 Dynare Team, https://www.dynare.org), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``csolve.m`` (Sims): Newton steps with a backtracking line search on ``sum(abs(f))``, statement for statement.

``csolve(FUN, x, gradfun, crit, itmax, varargin)``: ``gradfun=[]`` means the numerical Jacobian ``(FUN(x + delta e_i) - f0) / delta``
(``delta = 1e-6``).  The arithmetic follows Octave 8.4 when :func:`pydyn.reflapack.exact` is on (``sum`` adds left to right,
``norm`` is Octave's scaled accumulation, ``A\\b`` and ``rcond`` are LAPACK's through :mod:`pydyn.reflapack`): a run of
``find_c`` of ``optimal_policy/Ramsey/ramsey_ex_aux`` then stops at the same point as Dynare's.  The random search that
``csolve`` falls back on (no progress for an odd iteration after the third: ``dx0 = norm(x)./randn(size(x))``) draws from
the generator ``randn`` (a callable ``n -> array``); Dynare draws from the global normal stream.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from . import reflapack as _rl
from . import refblas as _rb


def _sum(v):
    """Octave's ``sum`` of a vector: left to right."""
    v = np.asarray(v, float).ravel()
    if _rl.exact():
        return float(np.cumsum(v)[-1]) if v.size else 0.0
    return float(np.sum(v))


def _norm(v):
    v = np.asarray(v, float).ravel()
    if _rl.exact():
        return float(_rb.norm2(v)) if v.size else 0.0
    return float(np.linalg.norm(v))


def _rcond(A):
    if sparse.issparse(A):                   # rcond (full (A)), compared with 1e-12
        if _rl.regroup() and A.shape[0] <= 4000:
            from .steady import _rcond_sparse
            return _rcond_sparse(A, 1e-12)
        A = A.toarray()
    if _rl.exact():
        return float(_rl.rcond(A))
    with np.errstate(all="ignore"):
        try:
            c = np.linalg.cond(A, 1) if np.all(np.isfinite(A)) else np.inf
        except np.linalg.LinAlgError:
            return 0.0
    return 0.0 if not np.isfinite(c) or c == 0 else 1.0 / c


def _solve(A, b):
    """``A \\ b`` (Octave: LU/Cholesky of the matrix type, least squares only after an exact zero pivot)."""
    if _rl.exact():
        return _rl.mldivide(A, b)
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, b, rcond=None)[0]


def csolve(fun, x, gradfun=None, crit=1e-6, itmax=100, randn=None):
    """Returns ``(x, rc)``: ``rc = 0`` converged (``sum(abs(f)) < crit``), 1 to 3 line-search failures, 4 ``itmax`` reached.
    ``fun(x)`` returns the residual vector; ``gradfun(x)`` returns ``(f, grad)``."""
    delta, alpha = 1e-6, 1e-3
    x = np.array(x, float).ravel()
    nv = x.size
    tvec = delta * np.eye(nv)
    f0 = np.asarray(fun(x), float).ravel()
    af0 = _sum(np.abs(f0))
    af00 = af0
    itct = 0
    rc = 0
    while True:
        if itct > 3 and af00 - af0 < crit * max(1.0, af0) and itct % 2 == 1:
            randomize = True
        else:
            if gradfun is None:
                grad = np.zeros((nv, nv))
                for i in range(nv):
                    grad[:, i] = (np.asarray(fun(x + tvec[:, i]), float).ravel() - f0) / delta
            else:
                f0, grad = gradfun(x)
                f0 = np.asarray(f0, float).ravel()
                if not sparse.issparse(grad):
                    grad = np.asarray(grad, float).reshape(nv, nv) if np.size(grad) == nv * nv else np.asarray(grad, float)
            if np.isrealobj(grad):
                if sparse.issparse(grad):
                    # a sparse gradient (the stacked problem of perfect foresight): rcond (full (grad)); sparse + full is full; a sparse
                    # grad is solved by Octave's sparse \\
                    if _rcond(grad) < 1e-12:
                        grad = grad.toarray() + tvec
                        dx0 = -_solve(grad, f0)
                    else:
                        from .block_decomposed import _spsolve
                        dx0 = -_spsolve(grad, f0)
                else:
                    if _rcond(grad) < 1e-12:
                        grad = grad + tvec
                    dx0 = -_solve(grad, f0)
                randomize = False
            else:
                randomize = True
        if randomize:
            if randn is None:
                randn = np.random.default_rng(0).standard_normal
            dx0 = _norm(x) / np.asarray(randn(nv), float)
        lam, lammin = 1.0, 1.0
        fmin, xmin, afmin = f0, x, af0
        dxsize = _norm(dx0)
        factor, shrink, subdone = 0.6, True, False
        while not subdone:
            dx = lam * dx0
            f = np.asarray(fun(x + dx), float).ravel()
            af = _sum(np.abs(f))
            if af < afmin:
                afmin, fmin, lammin, xmin = af, f, lam, x + dx
            if (lam > 0 and af0 - af < alpha * lam * af0) or (lam < 0 and af0 - af < 0):
                if not shrink:
                    factor = factor ** 0.6
                    shrink = True
                if abs(lam * (1 - factor)) * dxsize > 0.1 * delta:
                    lam = factor * lam
                elif lam > 0 and factor == 0.6:           # i.e., we've only been shrinking
                    lam = -0.3
                else:
                    subdone = True
                    rc = (2 if factor == 0.6 else 1) if lam > 0 else 3
            elif lam > 0 and af - af0 > (1 - alpha) * lam * af0:
                if shrink:
                    factor = factor ** 0.6
                    shrink = False
                lam = lam / factor
            else:                                          # good value found
                subdone = True
                rc = 0
        itct += 1
        x = xmin
        f0 = fmin
        af00 = af0
        af0 = afmin
        if itct >= itmax:
            return x, 4
        if af0 < crit:
            return x, 0
