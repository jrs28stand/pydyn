# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
#
# Port of Dynare 7.2's matlab/perfect-foresight-models/solve_stacked_problem.m and solve_stacked_linear_problem.m
# (Copyright (C) 2015-2026 Dynare Team, GPL-3.0-or-later), modified in 2026 for Python.
"""``stack_solve_algo = 7``: the stacked perfect foresight problem solved by ``dynare_solve`` with the solver of ``options_.solve_algo``.

:func:`solve_stacked_problem` is ``solve_stacked_problem.m`` (residuals and sparse Jacobian of the stacked system through
``perfect_foresight_problem``, the controlled-paths wrapper of the same file) and :func:`solve_stacked_linear_problem` is
``solve_stacked_linear_problem.m`` (``linear_perfect_foresight_problem`` around the steady state); both call
:func:`pydyn.steady.dynare_solve` with ``tolf = options_.dynatol.f``, ``tolx = options_.dynatol.x``, ``maxit = options_.simul.maxit``.
The calls of the residual function (and so the iterates of the solver) are those of Dynare: :data:`TRACE`, a list, records the
argument of every call for tests."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .reflapack import regroup

#: set to a list to record (a copy of) the argument of every evaluation of the stacked problem
TRACE = None

#: values of ``options_.solve_algo`` that ``dynare_solve`` runs here (MCP solvers 10 and 11: see pydyn.perfect_foresight)
SOLVE_ALGOS = (0, 1, 2, 3, 4, 9, 12, 13, 14)
#: largest stacked problem solve_algo 13 and 14 take (dense Jacobian)
DENSE_MAX = 6000


class _Problem:
    """``f(z)`` of dynare_solve: residuals and sparse Jacobian."""

    def __init__(self, fn, part=None):
        self.fn = fn
        self._part = part
        self.calls = 0
        self.last = None
        self.fsolve_fvec = None

    def __call__(self, z):
        if TRACE is not None:
            TRACE.append(np.array(z, float))
        self.calls += 1
        out = self.fn(np.asarray(z, float), True)
        self.last = out
        return out

    def part(self, j1, j2, z):
        """The equations ``j1`` as a function of the unknowns ``j2`` (both sorted; the others as in ``z``) that evaluates the periods of ``j1``
        only, or None (see ``perfect_foresight._Stacked.part``)."""
        if self._part is None or TRACE is not None or not regroup():
            return None
        self.calls += 1
        return self._part(j1, j2, z)

    def residuals(self, z):
        if TRACE is not None:
            TRACE.append(np.array(z, float))
        self.calls += 1
        out = self.fn(np.asarray(z, float), False)
        self.last = out
        return out[0]


def _solve(f, z, o, stream=None, model=None):
    algo = o["solve_algo"]
    algo = 4 if algo is None else int(algo)
    if algo not in SOLVE_ALGOS:
        raise NotImplementedError(f"stack_solve_algo=7 with solve_algo={algo} is not available in pydyn's port of dynare_solve "
                                  f"(available: {', '.join(map(str, SOLVE_ALGOS))}; 10 is the LMMCP solver, which the lmmcp "
                                  "option runs)")
    from .steady import dynare_solve
    target = f
    if algo in (13, 14):
        # block_trust_region (the MEX file's trust region) is ported for dense Jacobians
        if len(z) > DENSE_MAX:
            raise NotImplementedError(f"stack_solve_algo=7 with solve_algo={algo} for a stacked problem of {len(z)} unknowns (pydyn's "
                                      f"port of block_trust_region takes a dense Jacobian: at most {DENSE_MAX} unknowns)")

        def target(y):
            r, A = f(y)
            return r, A.toarray()
    x, err, _ = dynare_solve(target, z, o["dynatol.f"], o["dynatol.x"], o["simul.maxit"], algo, stream=stream, run=model)
    if algo == 0 and getattr(f, "fsolve_fvec", None) is not None:
        res = f.fsolve_fvec                          # fsolve's fval
    elif f.calls == 1:
        res = f.last[0]                              # the initial guess solves the problem (or cannot be evaluated): no more evaluations
    else:
        res = f(x)[0]                                # dynare_solve.m ends with [fvec, fjac] = feval (f, x)
    return x, err, res


def solve_stacked_problem(model, problem, endo, exo, periods, o, cp=None, boundaries=None, norm_inf=None, stream=None):
    """``solve_stacked_problem.m`` (not the mixed complementarity branch).  Returns ``(endo, success, maxerror, exo)``."""
    lag, n = model.info["maximum_lag"], model.n_endo
    endo = endo.copy()
    exo = exo.copy()
    y0, yT = boundaries(model, endo, periods)
    problem.lu.restart()
    Z = endo[lag:lag + periods].copy()
    T = periods

    if cp is None:
        X = exo[lag:lag + T]

        def fn(z, jac):
            res, A = problem(z.reshape(T, n), y0, yT, X, jac=jac)
            return res, A
    else:
        for p in range(T):
            ex, en = cp[p]["exogenize_id"], cp[p]["endogenize_id"]
            if ex:
                Z[p, ex] = exo[lag + p, en]

        def fn(z, jac):
            y = z.reshape(T, n).copy()
            X = exo[lag:lag + T].copy()
            for p in range(T):
                ex, en = cp[p]["exogenize_id"], cp[p]["endogenize_id"]
                if ex:
                    X[p, en] = y[p, ex]
                    y[p, ex] = cp[p]["values"]
            res, A = problem(y, y0, yT, X, jac=jac)
            if jac:
                from .perfect_foresight import _controlled_substitute
                A = _controlled_substitute(model, problem, A, y, y0, yT, X, cp)
            return res, A

    f = _Problem(fn, None if cp is not None else lambda j1, j2, z: problem.part(j1, j2, z.reshape(T, n), y0, yT, X))
    z, err, res = _solve(f, Z.ravel(), o, stream, model)
    y = z.reshape(T, n).copy()
    if cp is not None:
        for p in range(T):
            ex, en = cp[p]["exogenize_id"], cp[p]["endogenize_id"]
            if ex:
                exo[lag + p, en] = y[p, ex]
                y[p, ex] = cp[p]["values"]
    endo[lag:lag + T] = y
    residuals = np.zeros_like(endo)
    residuals[lag:lag + T] = np.asarray(res, float).reshape(T, n)
    maxerror = norm_inf(residuals)
    return endo, not err, maxerror, exo


def solve_stacked_linear_problem(model, problem, endo, exo, periods, ss, xss, params, o, nocheck, boundaries=None, stream=None):
    """``solve_stacked_linear_problem.m``.  Returns ``(endo, success)``."""
    lag, n = model.info["maximum_lag"], model.n_endo
    y0, yT = boundaries(model, endo, periods)
    problem.lu.restart()
    Z = endo[lag:lag + periods]
    y3 = np.tile(ss, 3)
    d1 = model.dynamic_resid(y3, xss, params, ss)
    vals = model.dynamic_jac_values(y3, xss, params, ss)
    J = sparse.csr_matrix((vals, (model.jac_rows, model.jac_cols)), shape=(n, 3 * n + model.n_exo))
    if not nocheck and np.max(np.abs(d1)) > 1e-12:
        raise ValueError("Jacobian is not evaluated at the steady state!")
    z = Z - ss
    x = exo - xss
    d0, dT = y0 - ss, yT - ss
    T = periods
    A_const = problem.assemble(np.tile(vals, (T, 1)), T)           # linear_perfect_foresight_problem.m: the same blocks in every period

    def fn(zz, jac):
        full = np.vstack([d0[None, :], zz.reshape(T, n), dT[None, :]])
        zmat = np.hstack([full[:-2], full[1:-1], full[2:], x[lag:lag + T]])
        res = (J @ zmat.T).T.ravel()
        return res, (A_const if jac else None)

    f = _Problem(fn)
    zs, err, _ = _solve(f, z.ravel(), o, stream, model)
    out = endo.copy()
    out[lag:lag + T] = zs.reshape(T, n) + ss
    return out, not err
