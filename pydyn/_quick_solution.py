# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The solution at one parameter vector for the plain case of an estimation, without the layers of the general functions.

An evaluation of the likelihood of a small model spends most of its time not in arithmetic but between the functions that do it.  For a model with a
compiled ``steady_state_model`` block (or a linear one that its initial values solve), solved with the QZ decomposition at order 1, :class:`QuickSolution` does what
``steady.steady_state`` and ``Estimation._solve_from_steady_state`` do in the same order with the same numbers (tests/test_quick_solution.py: bit
for bit), on Python lists and with one call of the compiled code.  It gives a finished solution or, where the Blanchard-Kahn or the rank condition
fails, the error of the general solver; whatever else happens (an error, a residual above the tolerance, a value that is not finite) gives None, and the
general functions then run from the start and decide.
"""
from __future__ import annotations

import math
from operator import is_ as _is

import numpy as np

from . import _ckernel, bytecode, optimal_policy, steady
from . import model as _model
from . import options as _opt
from . import perturbation as _pt

_STEADY_STATE = steady.steady_state


def _tokens(est):
    """What the choice of the plain case rests on, compared object by object at every call."""
    m, o = est.model, est.options
    d = m.__dict__
    return (m, m.steady_state_model, m.steady_state_fn, m._ff, m.jac_rows, m.jac_cols, m._det_view, est._state_var, est._loggable,
            d.get("_reduction_default"), d.get("steady_state"), d.get("static_resid"), d.get("dynamic_jac"), d.get("dynamic_jac_values"),
            getattr(m, "steady_state_file", None),
            est.__dict__.get("_aim"), o["loglinear"], o["qz_criterium"], o["qz_zero_threshold"], steady.COMPILE_BLOCK, steady.DYNARE_CHECKS,
            steady.steady_state, _model.CODEGEN)


class QuickSolution:
    def __init__(self, est, tokens):
        self.tokens = tokens
        self.ok = False
        m = est.model
        if (m.steady_state_fn is not None or not steady.COMPILE_BLOCK or not steady.DYNARE_CHECKS or steady.WARM_START
                or m.steady_state_model is None and getattr(m, "steady_state_file", None) is not None
                or steady.steady_state is not _STEADY_STATE or _model.CODEGEN != "fast" or m._det_view is not None or m.n_exo_det
                or getattr(m, "_ext_names", None) or getattr(m, "functions", None)
                or getattr(m, "_reduction_default", None) is not None or getattr(est, "_aim", False)
                or any(tokens[i] is not None for i in range(10, 14))            # methods replaced on the model
                or optimal_policy.is_ramsey(m) or optimal_policy.is_discretionary(m) or bytecode.uses_bytecode(m)
                or not _ckernel.quick_ready()):
            return
        try:
            self.block = None if m.steady_state_model is None else steady._compiled_block(m)[0]
        except (SyntaxError, NotImplementedError):
            return
        n, k = m.n_endo, m.n_exo
        if tuple(m.jac_dims) != (n, 3 * n + k):
            return
        self.n, self.k = n, k
        self.resid, self.jac = m._ff["static_resid"], m._ff["dynamic_jac"]
        self.pos = np.asarray(m.jac_rows, np.int64) * (3 * n + k) + np.asarray(m.jac_cols, np.int64)
        if self.pos.size and not 0 <= self.pos.min() <= self.pos.max() < n * (3 * n + k):
            return
        self.is_state = np.zeros(n, np.uint8)
        self.is_state[est._state_var] = 1
        self.loggable = np.array(est._loggable, np.uint8)
        self.log_at = np.flatnonzero(self.loggable).tolist() if est.options["loglinear"] else []
        from .perturbation import QZ_ZERO_THRESHOLD, SOLVER
        if SOLVER != "reduced":
            return
        zt = est.options["qz_zero_threshold"]
        self.qz, self.zt = float(est.options["qz_criterium"]), QZ_ZERO_THRESHOLD if zt is None else float(zt)
        self.marks = None
        self.ok = True

    def _start(self, m):
        """The initial values and the exogenous variables as lists, and the tolerance of the residual check (None: not the plain case)."""
        iv = m.initval
        marks = [m.exo_names, m.endo_names, *iv, *iv.values()]
        if self.marks is None or len(marks) != len(self.marks) or not all(map(_is, marks, self.marks)):
            self.y0 = np.array([iv.get(v, 0.0) for v in m.endo_names]).tolist()
            self.x = np.asarray(m.exo_steady(), float).tolist()
            self.marks = marks
        res = _opt._kept(m, _opt.STEADY_KINDS)[2].get(("steady_state", getattr(m, "_dynare_solve_algo", None)))
        if res is None:                                          # steady_state has not run with these options yet
            return None
        tol, check, _, _, _ = res[0]
        if not res[1]:
            return None
        return min(tol, 1e-8) if check else math.inf             # steady(nocheck), and the estimations with a diffuse filter: no check

    def steady(self, m, p_in):
        """``steady_state(m, p_in)`` as lists, or None."""
        tol = self._start(m)
        if tol is None:
            return None
        p0 = p_in.tolist()
        y, p, x = list(self.y0), list(p0), self.x
        try:
            if self.block is None:
                # no steady_state_model: only where the initial values solve the static model exactly (a linear model in deviations):
                # every algorithm returns them unchanged
                r = self.resid(y, x, p, None)
                return (y, p) if not any(r) else None
            self.block(y, x, p)
            if not math.isfinite(sum(y)):                     # (a sum that overflows: the general code)
                return None
            if p != p0:                                       # (a NaN that the block left alone is the same object: equal)
                if not (math.isfinite(sum(p)) and math.isfinite(sum(p0))):
                    return None
                if not max(abs(a - b) for a, b in zip(p, p0)) > 1e-12:
                    p = p0
            r = self.resid(y, x, p, None) if tol < math.inf else ()
            if len(r) and not (math.isfinite(sum(r)) and max(r) <= tol and -min(r) <= tol):
                return None
            return [float(v) for v in y], [float(v) for v in p]
        except (*_model.FAST_ERRORS, UnboundLocalError):
            return None

    def solution(self, y, p):
        """``(ys, G, H, params)`` of ``Estimation._solve_from_steady_state`` from lists, or None."""
        for i in self.log_at:
            if not y[i] >= 1e-16:
                return None
        try:
            v = np.array(self.jac(y * 3, self.x, p, y), dtype=float)
        except _model.FAST_ERRORS:
            return None
        ys = np.array(y)
        r = _ckernel.quick_solution(self.n, self.k, v, self.pos, self.qz, self.zt, self.is_state, ys if self.log_at else None, self.loggable)
        if r is None:
            return None
        if len(r) == 4:                          # no solution: the errors of perturbation._solve_compiled, without a second decomposition
            st, eig, (_, npred, nboth, nfwrd, sdim), rc = r
            if st == 2:
                raise _pt._zero_eigenvalue_error(eig)
            if st == 3:
                raise _pt._bk_error(eig, sdim, npred + nboth, nboth + nfwrd, self.qz)
            raise _pt._rank_error(eig, sdim, rc)
        return (ys, *r, np.array(p))


    def jacobian(self, y, p):
        """``model.dynamic_jac`` at the steady state from lists (dense), or None."""
        try:
            v = np.array(self.jac(y * 3, self.x, p, y), dtype=float)
        except _model.FAST_ERRORS:
            return None
        if v.shape != self.pos.shape:
            return None
        g = np.zeros(self.n * (3 * self.n + self.k))
        g[self.pos] = v
        return g.reshape(self.n, 3 * self.n + self.k)


class _OfModel:
    """What :class:`QuickSolution` reads of an estimation, for a model alone (the steady state and the Jacobian only)."""

    options = {"loglinear": False, "qz_criterium": 1.0, "qz_zero_threshold": None}
    _state_var = np.zeros(0, int)

    def __init__(self, model):
        self.model, self._loggable = model, np.zeros(model.n_endo, bool)

    def __reduce__(self):                             # a copied or pickled model makes its own
        return _none, ()


def _none():
    return None


def steady_and_jacobian(model, params):
    """``(ys, params, J)`` for ``perturbation.first_order``: ``steady_state`` and ``dynamic_jac`` without their layers, bit for bit; or None."""
    e = model.__dict__.get("_quick_of_model")         # kept on the model, so that it goes with it (a table of models would keep them all)
    if e is None or e.model is not model:
        e = model._quick_of_model = _OfModel(model)
    q = quick(e)
    if q is None:
        return None
    s = q.steady(model, np.asarray(params, float))
    J = None if s is None else q.jacobian(*s)
    return None if J is None else (np.array(s[0]), np.array(s[1]), J)


def quick(est):
    """The :class:`QuickSolution` of an estimation, or None when it is not the plain case."""
    t = _tokens(est)
    q = est.__dict__.get("_quick")
    if q is None or not all(map(_is, q.tokens, t)):
        q = est.__dict__["_quick"] = QuickSolution(est, t)
    return q if q.ok else None
