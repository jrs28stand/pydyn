# This file is part of pydyn.
#
# The numerical solvers below (dynare_solve, _trust_region, _trust_region_f08, _dogleg, the random
# restarts) are a Python port of parts of Dynare 7.2 (Copyright (C) 2001-2026 Dynare Team,
# https://www.dynare.org), modified in 2026: matlab/optimization/dynare_solve.m,
# matlab/optimization/trust_region.m, matlab/optimization/solve1.m and lnsrch1.m, mex/sources/block_trust_region/{trust_region.f08,mexFunction.f08,
# dulmage_mendelsohn.f08}, all GPL-3.0-or-later.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Steady-state computation."""
from __future__ import annotations

import bisect
import math
import os
import re
import weakref

import numpy as np
from ._lazy import optimize
from .dynare_bugs import dynare_bug
from scipy import sparse

from . import matlab
from . import options as _opt
from .expr import FAST_ERRORS, FAST_NAMESPACE, NAMESPACE, Translator, safe_name
from . import _ckernel
from .stacked_lu import carry


class SteadyStateError(ValueError):
    """The steady state cannot be computed.  ``code`` and ``info2`` are Dynare's ``info(1)`` and ``info(2)`` for the same
    failure (``evaluate_steady_state.m``, ``evaluate_steady_state_file.m``, ``resol.m``): 20 (not found) unless the
    failure is one Dynare reports otherwise (19, 21, 22, 23, 24, 26); ``info2`` NaN where Dynare sets none."""

    def __init__(self, message, code=20, info2=float("nan")):
        super().__init__(message)
        self.code, self.info2 = int(code), float(info2)


class SteadyStateCodeError(SteadyStateError):
    """MATLAB code of the steady state (a steady-state file, a helper of the block) stops with an error or uses something pydyn
    lacks: the message says which, not Dynare's "impossible to find the steady state"."""
    dynare_error = True


class SteadyStateOptionError(SteadyStateError):
    """An ``error()`` of Dynare's steady-state code about the options (solve_algo out of range, ...), not an info code: its message
    is Dynare's own (pydyn.dynare_errors leaves it as it is)."""
    dynare_error = True


#: compile the steady_state_model block once per model instead of translating and eval-ing every
#: assignment at each call (PYDYN_SS_COMPILE=0 restores the interpreted version)
COMPILE_BLOCK = os.environ.get("PYDYN_SS_COMPILE", "1") != "0"
#: numerical steady states: start Newton from the previous solution of the same model when no
#: guess is given, falling back to the search from initval. Off by default because with several
#: steady states the result could then depend on the order of a parameter loop.
WARM_START = os.environ.get("PYDYN_SS_WARMSTART", "0") == "1"


def _resolver(model):
    # the arrays have names no variable of the block can have: a block-local variable called x, y
    # or params must not hide them
    def resolve(name, shift):
        if name in model._ie:
            return f"_Y_[{model._ie[name]}]"
        if name in model._ix:
            return f"_X_[{model._ix[name]}]"
        if name in model._ip:
            return f"_P_[{model._ip[name]}]"
        return None
    return resolve


def _local(name):
    """Python name of a block-local variable (never one of the names the generated code uses)."""
    name = safe_name(name)
    return name + "_" if name in ("_Y_", "_X_", "_P_", "_ssm") or name in NAMESPACE else name


def _pkg(model, rhs):
    """The right-hand side with package function calls (``pkg.sub.fn(``) under the names they are registered with."""
    for dotted, mangled in (getattr(model, "package_names", None) or {}).items():
        rhs = re.sub(r"(?<![\w.])" + re.escape(dotted) + r"(?=\s*\()", mangled, rhs)
    return rhs


def _compiled_block(model):
    """The steady_state_model block as one function ``f(y, x, params)`` working in place, bound
    to Python-float and to numpy functions (see expr.FAST_NAMESPACE)."""
    key = id(model.steady_state_model)
    cached = model.__dict__.get("_ssm_compiled")
    if cached is not None and cached[0] == key:
        return cached[1]
    if getattr(model, "matlab_functions", None):
        raise NotImplementedError("blocks that call MATLAB helper functions are interpreted")
    tr = Translator(_resolver(model))
    lines, assigned = ["def _ssm(_Y_, _X_, _P_):"], set()
    for lhs, rhs in model.steady_state_model:
        if not isinstance(lhs, str) or not lhs.isidentifier():
            raise NotImplementedError(f"multiple-output steady-state assignment: {lhs}")
        if lhs in model._ie:
            target = f"_Y_[{model._ie[lhs]}]"
        elif lhs in model._ip:
            target = f"_P_[{model._ip[lhs]}]"
        else:
            target = safe_name(lhs)
            assigned.add(target)
        lines.append(f"    {target} = {tr(_pkg(model, rhs))}")
    code = compile("\n".join(lines) + "\n", f"<pydyn steady_state_model:{model.json_dir}>", "exec")
    fns = []
    for base in (FAST_NAMESPACE, NAMESPACE):
        ns = dict(base)
        ns.update(model.functions)
        exec(code, ns)  # noqa: S102 - generated from the model
        fns.append(ns["_ssm"])
    # a name assigned in the block is local to the generated function for all of it; the
    # interpreted version is kept for blocks that read such a name before assigning it
    model._ssm_compiled = (key, tuple(fns))
    return model._ssm_compiled[1]


def _octave_block(model):
    """The compiled steady_state_model block bound to Octave's scalar semantics (pydyn.octave_complex), or None."""
    from . import octave_complex as _oc
    if not _oc.available() or getattr(model, "functions", None):
        return None
    cached = model.__dict__.get("_ssm_octave")
    if cached is not None and cached[0] == id(model.steady_state_model):
        return cached[1]
    try:
        fast, _ = _compiled_block(model)
    except (SyntaxError, NotImplementedError):
        return None
    import types
    ns = _oc.namespace(FAST_NAMESPACE)
    fn = types.FunctionType(fast.__code__, ns, "_ssm", fast.__defaults__, fast.__closure__)
    model._ssm_octave = (id(model.steady_state_model), fn)
    return fn


def _seqsum(v):
    s = 0.0
    for a in np.asarray(v, float).ravel().tolist():
        s += a
    return s


def _nan_max(v):
    """Octave's ``max`` of a vector: NaN only if every element is NaN."""
    v = np.asarray(v, float)
    k = ~np.isnan(v)
    return float(np.max(v[k])) if k.any() else math.nan


def _with_point(err, ys, params):
    """The steady state and parameters evaluate_steady_state.m returns with its info code (steady.m stores them in oo_.steady_state
    and M_.params; under noprint the run goes on with them)."""
    err.ys, err.params = np.array(ys, float), np.array(params, float)
    return err


def _dynare_steady_state_file(model, params, x, check, tol):
    """``evaluate_steady_state_file.m`` and the end of ``evaluate_steady_state.m`` for a steady_state_model block, as Dynare
    7.2 runs them under Octave, the block's arithmetic included: where the block gives non-finite (in Octave: complex or NaN)
    values the block and the static residuals are evaluated with Octave's scalar semantics (:mod:`pydyn.octave_complex`).
    Returns ``(ys, params)`` (real; a complex steady state whose squared imaginary parts sum to less than 1e-7 is replaced
    by its real part, as Dynare does) or raises :class:`SteadyStateError` with Dynare's code and ``info(2)``:
    19 (residuals above ``solve_tolf``; ``info(2)`` = their sum of squares), 22 (NaN residuals or steady state),
    21 (complex; ``info(2)`` = sum of the squared imaginary parts), 24/23 (NaN/complex parameters written by the block)."""
    from . import octave_complex as _oc
    p_in = np.array(params, float)
    ys, p1, err = None, None, None
    try:
        with matlab.steady_context(model, params):
            ys, p1 = _from_steady_state_model(model, params, x)
    except SteadyStateError as exc:
        err = exc
    real_ok = ys is not None and np.isfinite(ys).all()
    if real_ok and not np.isfinite(p1).all():              # a parameter that was never set, and that the block leaves alone, is no reason
        odd = ~np.isfinite(p1)
        real_ok = p1.shape == p_in.shape and np.array_equal(p1[odd], p_in[odd], equal_nan=True)
    fn = None if real_ok else _octave_block(model)
    if fn is None:
        if err is not None:
            raise err
        if not real_ok:
            bad = [v for v, ok in zip(model.endo_names, np.isfinite(ys)) if not ok]
            raise SteadyStateError(f"steady_state_model gives non-finite values for: {bad}")
        if check:                                     # the usual case (real values, tests passed), decided without the steps below
            unchanged = p1.tobytes() == p_in.tobytes()
            if unchanged or (np.isfinite(p1).all() and np.isfinite(p_in).all()):
                used = p1 if not unchanged and np.abs(p1 - p_in).max() > 1e-12 else p_in
                rre = np.asarray(static_residuals(model, ys, x, used), float)
                if rre.size and np.isfinite(rre).all():
                    mx = float(np.abs(rre).max())
                    if mx <= tol and mx <= 1e-8:
                        return ys, used
        yre, yim, pre, pim = ys, np.zeros_like(ys), p1, np.zeros_like(p1)
    else:
        yl, pl = _oc.wrap(np.array([model.initval.get(v, 0.0) for v in model.endo_names])), _oc.wrap(p_in)
        try:
            with np.errstate(all="ignore"):
                fn(yl, _oc.wrap(np.asarray(x, float)), pl)
        except (NotImplementedError, TypeError, ValueError, ArithmeticError):
            if err is not None:
                raise err from None
            bad = [v for v, ok in zip(model.endo_names, np.isfinite(ys)) if not ok]
            raise SteadyStateError(f"steady_state_model gives non-finite values for: {bad}") from None
        yre, yim = _oc.unwrap(yl)
        pre, pim = _oc.unwrap(pl)
    # evaluate_steady_state_file.m: parameters updated by the block
    pnan0, pnan1 = np.isnan(p_in), np.isnan(pre) & (pim == 0)
    with np.errstate(all="ignore"):
        upd = (np.max(np.hypot(pre - p_in, pim)) > 1e-12 if p_in.size else False) or not np.array_equal(pnan0, pnan1)
    if upd and np.isnan(pre[~pnan0]).any():
        raise SteadyStateError("steady_state_model: the parameters it computes contain NaN (info 24)", 24)
    if upd and np.any(pim != 0):
        # info(2) = sum(imag(params).^2, 'omitnan') of the parameters *before* the update, which are real: 0
        raise SteadyStateError("steady_state_model: the parameters it computes are complex (info 23)", 23, 0.0)
    params_used = pre if upd else p_in
    if check:
        if fn is None:
            rre = np.asarray(static_residuals(model, yre, x, params_used), float)
            rim = np.zeros_like(rre)
            if not np.isfinite(rre).all():          # in Octave a log of a negative variable is complex, not NaN
                try:
                    rre, rim = model.octave_values("static_resid", yre, x, params_used, None)
                except NotImplementedError:
                    pass
        else:
            try:
                rre, rim = model.octave_values("static_resid", yre + 1j * yim if np.any(yim) else yre, x, params_used, None)
            except NotImplementedError:
                rre, rim = np.asarray(model.static_resid(yre, x, params_used), float), np.zeros(len(yre))
        absr = np.where(rim == 0, np.abs(rre), np.hypot(rre, rim))
        if any(rim != 0):
            from . import octave_complex as _oc2
            absr = np.array([_oc2.oabs(_oc2.OV(a, b)).re for a, b in zip(rre.tolist(), rim.tolist())])
        mx = _nan_max(absr)
        if mx > tol:
            ss2 = 0.0
            for a, b in zip(rre.tolist(), rim.tolist()):       # residuals' * residuals (zdotc/ddot: sequential)
                ss2 += a * a - (-b) * b
            raise _with_point(SteadyStateError(f"steady state not found: max |residual| = {mx:.3e} (info 19)", 19, ss2), yre, params_used)
        if np.any(np.isnan(rre) | np.isnan(rim)):
            err = _with_point(SteadyStateError("the static residuals at the steady state contain NaN (info 22)", 22), yre, params_used)
            err.scalar_info = True                     # evaluate_steady_state_file.m sets info(1) only
            raise err
    if (yim != 0).any():
        s2 = _seqsum(yim * yim)
        if not s2 < 1e-7:
            raise _with_point(SteadyStateError(f"the steady state is complex (info 21): sum of squared imaginary parts {s2:.3e}", 21,
                                               s2), yre, params_used)
    if np.isnan(yre).any():
        raise _with_point(SteadyStateError("the steady state contains NaN (info 22)", 22), yre, params_used)
    if check and fn is None and not rim.any():
        res = _nan_max(np.abs(rre))
        if res > 1e-8:
            from . import options as _opt
            _opt.warn_once(model, f"steady state accepted with max |residual| = {res:.1e} "
                                  f"(tolerance {tol:.1e}, as in Dynare); results are only that accurate")
    return yre, params_used


def static_residuals(model, y, x, params):
    """evaluate_static_model.m: the residuals of the static model, from Dynare's bytecode MEX file (``evaluate``) when the model has
    the bytecode option, else from the generated static_resid function."""
    from . import bytecode as _bc
    if _bc.uses_bytecode(model):
        return _bc.static_residual(model, y, x, params)
    return model.static_resid(y, x, params)


def _warn_block_interpreted(model, exc):
    """The steady_state_model block is evaluated line by line, not compiled (README, "Steady states in Python").  Python's warning
    registry shows the message once; a call made while warnings are silenced does not use that up."""
    from .dynare_bugs import warn_outer
    why = str(exc) if isinstance(exc, NotImplementedError) else f"{type(exc).__name__}: {exc}"
    warn_outer("the steady_state_model block is evaluated line by line instead of being compiled once (" + why + "). The "
                  "results are the same but each evaluation is slower; during an estimation it runs on every likelihood "
                  "evaluation. For speed, pass an equivalent Python function as steady_state_fn=... to pydyn.dynare() or "
                  "pydyn.Model() (README, \"Steady states in Python\").", matlab.InterpretedCodeWarning, stacklevel=2)


def _from_steady_state_model(model, params, x=None):
    """Evaluate a ``steady_state_model`` block. May update parameters (returns a copy)."""
    params = np.array(params, float)
    # as in Dynare, variables the block does not set keep their initval (default 0)
    y = np.array([model.initval.get(v, 0.0) for v in model.endo_names])
    x = model.exo_steady() if x is None else x
    if COMPILE_BLOCK:
        try:
            fast, slow = _compiled_block(model)
        except (SyntaxError, NotImplementedError) as exc:      # several outputs, MATLAB helpers: interpreted
            fast = slow = None
            _warn_block_interpreted(model, exc)
        if fast is not None:
            try:
                yl, pl = y.tolist(), params.tolist()
                fast(yl, np.asarray(x, float).tolist(), pl)
                return np.array(yl, dtype=float), np.array(pl, dtype=float)
            except UnboundLocalError:
                return _from_steady_state_model_interpreted(model, params, x, y)
            except FAST_ERRORS:
                pass
            try:
                y2, p2 = y.copy(), params.copy()
                slow(y2, x, p2)
                return y2, p2
            except UnboundLocalError:
                pass
    return _from_steady_state_model_interpreted(model, params, x, y)


def _block_statements(model):
    """The steady_state_model block for :func:`_from_steady_state_model_interpreted`: ``(code, first, names)``.  ``code`` runs statement by
    statement in one name space, as evaluating the texts one after the other does; ``first[k]`` is the line on which statement ``k`` begins;
    ``fail``: the statements that cannot be translated, with their errors."""
    tr, lines, first, fail = Translator(_resolver(model)), [], [], {}
    for k, (lhs, rhs) in enumerate(model.steady_state_model):
        first.append(len(lines) + 1)
        multiple = isinstance(lhs, (list, tuple))
        if not multiple and (not isinstance(lhs, str) or not lhs.isidentifier()):
            lines.append(f"_BAD_({k})")
            continue
        try:
            text = tr(_pkg(model, rhs)).lstrip(" \t")
            compile(text, "<string>", "eval")                                            # one expression, as eval() asks for
        except Exception as exc:                 # noqa: BLE001 - raised when its turn comes: a statement before it may stop the block
            fail[k] = exc
            lines.append(f"_BAD_({k})")
            continue
        if multiple:                                                                    # [a, b] = f(...)
            lines += [f"with _NARGOUT_({len(lhs)}):", f"    _V_ = ({text}", "    )", f"_MANY_({k}, _V_)"]
        elif lhs in model._ie:
            lines.append(f"_Y_[{model._ie[lhs]}] = ({text})")
        elif lhs in model._ip:
            lines.append(f"_P_[{model._ip[lhs]}] = ({text})")
        else:
            lines.append(f"{safe_name(lhs)} = ({text})")
    return compile("\n".join(lines) + "\n", "<steady_state_model>", "exec"), first, fail


def _from_steady_state_model_interpreted(model, params, x, y):
    block = model.steady_state_model
    kept = model.__dict__.get("_ssm_codes")
    if kept is None or kept[0] is not block:
        kept = model._ssm_codes = (block, *_block_statements(model))
    _, code, first, fail = kept
    ns = dict(NAMESPACE)
    ns.update(model.functions)

    def store(lhs, val):
        if lhs in model._ie:
            y[model._ie[lhs]] = val
        elif lhs in model._ip:
            params[model._ip[lhs]] = val
        else:
            ns[safe_name(lhs)] = val

    def many(k, vals):
        lhs, rhs = block[k]
        if not isinstance(vals, (list, tuple)) or len(vals) < len(lhs):
            raise SteadyStateError(f"steady_state_model: {rhs[:60]} does not return {len(lhs)} values")
        for name, val in zip(lhs, vals):
            store(name, val)

    def bad(k):
        if k in fail:
            raise fail[k]
        raise NotImplementedError(f"multiple-output steady-state assignment: {block[k][0]}")

    ns.update(_Y_=y, _X_=x, _P_=params, _NARGOUT_=matlab.nargout, _MANY_=many, _BAD_=bad)
    try:
        exec(code, ns)  # noqa: S102 - generated from the model
    except (matlab.Unsupported, matlab.MatlabError) as exc:
        tb = exc.__traceback__
        while tb is not None and tb.tb_frame.f_code is not code:
            tb = tb.tb_next
        rhs = block[bisect.bisect_right(first, tb.tb_lineno) - 1][1]
        if isinstance(exc, matlab.Unsupported):
            raise SteadyStateCodeError(f"steady_state_model: a MATLAB function called in {rhs[:60]!r} cannot be "
                                       f"interpreted ({exc}); pass a Python function in Model(..., functions=...)") from None
        raise SteadyStateCodeError(f"steady_state_model: MATLAB error in {rhs[:60]!r}: {exc}") from None
    return y, params


def steady_state_file_fn(model):
    """The model's ``<name>_steadystate.m`` as a steady-state function (interpreted or translated by
    ``pydyn.matlab``), or None if there is no such file."""
    if model.steady_state_file is None:
        return None
    fn = getattr(model, "_steady_state_file_fn", None)
    if fn is None or fn.path != model.steady_state_file:
        fn = model._steady_state_file_fn = matlab.SteadyStateFile(model.steady_state_file)
    return fn


def _solve_auxiliary_jointly(model, ys, x, params, idx, rows):
    """Set the auxiliary variables ``idx`` (in place) by solving their static equations ``rows`` together, the other
    variables held fixed. The preprocessor's set_auxiliary_variables does this in dependency order; the equation of
    an auxiliary variable of the expectation operator or of a nested lead/lag does not always sit in the row of its own
    index (EXPECTATION(1)(.. EXPECTATION(3)(..)) creates auxiliary variables that define each other), so a variable-by-variable
    update leaves some NaN. Returns False (``ys`` unchanged) if the system is singular or the residuals do not vanish."""
    idx, rows = np.asarray(idx, int), np.asarray(rows, int)
    y = ys.copy()
    y[idx] = np.where(np.isfinite(y[idx]), y[idx], 0.0)
    with np.errstate(all="ignore"):
        for _ in range(4):
            r = model.static_resid(y, x, params)[rows]
            if not np.isfinite(r).all():
                return False
            if np.max(np.abs(r), initial=0.0) < 1e-14:
                break
            J = model.static_jac(y, x, params)[np.ix_(rows, idx)]
            try:
                step = np.linalg.solve(J, r)
            except np.linalg.LinAlgError:
                return False
            y[idx] -= step
        r = model.static_resid(y, x, params)[rows]
    if not (np.isfinite(r).all() and np.max(np.abs(r), initial=0.0) < 1e-10 * max(1.0, np.max(np.abs(y[idx])))):
        return False
    ys[idx] = y[idx]
    return True


def fill_auxiliary(model, ys, x, params):
    """Set auxiliary variables (added by the preprocessor for leads/lags > 1 etc.) from their
    defining equations, which are linear in the auxiliary variable itself, except those of
    ``var(log)`` (type 7), set to the log of their variable as Dynare's set_auxiliary_variables does."""
    # Lagrange multipliers of Ramsey models (type 6) have no defining equation
    aux = [d["endo_index"] - 1 for d in model.raw.get("aux_vars", []) if d.get("type") != 6]
    rows = aux
    if len(aux) < len(model.raw.get("aux_vars", [])):
        from .optimal_policy import _aux_rows
        rows = _aux_rows(model, aux).tolist()
    ys = ys.copy()
    # var(log) x: the model has x = exp(LOG_x), not linear in LOG_x; Dynare's set_auxiliary_variables
    # sets LOG_x = log(x) (the preprocessor's orig_expr), which the Newton steps below would not give
    logs = {d["endo_index"] - 1: d["orig_index"] - 1 for d in model.raw.get("aux_vars", [])
            if d.get("type") == 7 and d.get("orig_index") is not None}
    free = [(i, r) for i, r in zip(aux, rows) if i not in logs]
    for i in logs:
        with np.errstate(all="ignore"):
            ys[i] = np.log(ys[logs[i]]) if ys[logs[i]] >= 0 else np.nan
    if free and _solve_auxiliary_jointly(model, ys, x, params, [i for i, _ in free], [r for _, r in free]):
        return ys
    for _ in range(2 if aux else 0):
        for i, row in zip(aux, rows):
            if i in logs:
                with np.errstate(all="ignore"):
                    ys[i] = np.log(ys[logs[i]]) if ys[logs[i]] >= 0 else np.nan
                continue
            ys[i] = 0.0 if not np.isfinite(ys[i]) else ys[i]
            r = model.static_resid(ys, x, params)[row]
            ys[i] -= r / model.static_jac(ys, x, params)[row, i]
    return ys


#: steady_state_model blocks follow evaluate_steady_state_file.m (Dynare's error codes, complex values as in Octave);
#: PYDYN_SS_DYNARE_CHECKS=0 restores the earlier real-only evaluation
DYNARE_CHECKS = os.environ.get("PYDYN_SS_DYNARE_CHECKS", "1") != "0"

#: Dynare's default tolerance on the steady-state residuals (options_.solve_tolf = eps^(1/3))
DYNARE_TOLF = float(np.finfo(float).eps ** (1.0 / 3.0))

#: seed of the random restarts of the numerical steady-state search (see _random_starts). Dynare
#: draws from MATLAB's/Octave's generator, so the restart points are not Dynare's.
RESTART_SEED = 0
#: at most this many solver runs from random restart points (Dynare runs its solver once, from the
#: first draw that gives finite residuals and Jacobian)
RESTART_SOLVES = 10
#: residuals below this at the initial guess: the guess is returned as it is (the solver is not run)
EXACT = 1e-14
#: Dynare's default steady-state algorithm (options_.solve_algo)
DYNARE_SOLVE_ALGO = 4


def _resolve_options(model, tol, check, maxit, solve_algo, tolx):
    """The arguments of :func:`steady_state` left out, from the options of the .mod file: ``(tol, check, maxit, solve_algo, tolx)``."""
    from . import options as _opt
    so = _opt.steady_options(model)          # steady and check options, accumulated in file order
    if tol is None:
        tol = so.get("solve_tolf")
        if tol is None:                      # options_.solve_tolf = ... written by MATLAB lines of the .mod file
            tol = _opt.matlab_option(model, "solve_tolf", default=DYNARE_TOLF)
        tol = float(np.asarray(tol).reshape(-1)[0])
    if check is None:
        check = not so.get("steadystate.nocheck", False)
    if maxit is None and so.get("steady.maxit") is not None:
        maxit = int(so["steady.maxit"])
    if solve_algo is None and so.get("solve_algo") is not None:
        solve_algo = int(so["solve_algo"])
    if solve_algo is None and getattr(model, "_dynare_solve_algo", None) is not None:
        # pydyn.dynare(): every steady-state evaluation (resol, estimation, forecast, smoother, ...) is Dynare's
        # evaluate_steady_state from the live oo_.steady_state (the guess, via initval) with options_.solve_algo,
        # so a point that already satisfies tolf is kept, not polished to machine precision
        solve_algo = int(model._dynare_solve_algo)
    ported = solve_algo is not None and int(solve_algo) in DYNARE_SOLVE_ALGOS
    # tolx is used by the ported algorithms, and by the default search when it runs Dynare's
    # solve_algo=4 (structurally singular Jacobian, see _singular_default)
    if tolx is None and (ported or solve_algo is None):
        tx = so.get("solve_tolx")
        if tx is None:
            tx = _opt.matlab_option(model, "solve_tolx")
        if tx is not None:
            tolx = float(np.asarray(tx).reshape(-1)[0])
    return tol, check, maxit, solve_algo, tolx


def steady_state(model, params=None, guess=None, tol=None, check=None, exo=None, maxit=None, solve_algo=None,
                 tolx=None):
    """Return ``(ys, params)``.

    Uses a Python steady-state function, the ``steady_state_model`` block or a steady-state ``.m``
    file when the model has one, otherwise solves the static model numerically from ``initval``
    (or ``guess``). The residuals are then checked against ``tol``: by default the ``tolf`` given
    to ``steady`` in the .mod file, else Dynare's default (about 6e-6). A residual above 1e-8 that
    passes is reported in a warning. ``check=False`` (or ``steady(nocheck)``) skips the test.

    Numerical search: a guess whose residuals are below 1e-14 is returned unchanged; when the
    residuals or the Jacobian at the guess are not finite, the search restarts from random guesses
    as Dynare's ``dynare_solve`` does (with pydyn's own random stream, seed ``RESTART_SEED``: a
    model with several steady states can end at another one than Dynare; a warning says when this
    happened). ``maxit`` (default: ``steady(maxit=...)`` of the .mod file, else unlimited as before)
    bounds the solver's iterations. ``solve_algo`` (default: the .mod file's): 4, 9, 13 and 14 run
    pydyn's port of Dynare's algorithm (with ``tolx``, default ``steady(tolx=...)`` or eps^(2/3), and
    Dynare's maxit default 50); for the other values pydyn's own search is used, with a warning unless
    Newton's method from the same guess reaches the same root. Without ``solve_algo`` pydyn's own
    search runs (it polishes the root to 1e-14, where Dynare's default solve_algo=4 stops at ``tol``),
    except when the static Jacobian at the guess is structurally singular (typically a continuum of
    steady states, e.g. a unit root): the point found then depends on the algorithm, so Dynare's
    default solve_algo=4 is run as it is (blocks that hold at the guess keep their values; an error
    where Dynare fails).
    """
    from . import options as _opt
    args = (tol, check, maxit, solve_algo, tolx)
    if all(a is None for a in args):
        # the usual call: everything comes from the options of the statements, worked out once for each state of them
        res = _opt.derived(model, _opt.STEADY_KINDS, ("steady_state", getattr(model, "_dynare_solve_algo", None)),
                           lambda: [_resolve_options(model, *args), False])
    else:
        res = [_resolve_options(model, *args), False]
    tol, check, maxit, solve_algo, tolx = res[0]
    if not res[1]:
        res[1] = True
        _opt.warn_unused(model, "steady", {"solve_tolf", "steadystate.nocheck", "homotopy_mode", "homotopy_steps",
                                           "steady.maxit", "solve_algo", "markowitz", "fsolve_options"}
                         | ({"solve_tolx"} if solve_algo is None or int(solve_algo) in DYNARE_SOLVE_ALGOS else set()), "steady_state")
    params = model.params if params is None else np.asarray(params, float)
    x = model.exo_steady() if exo is None else np.asarray(exo, float)
    from . import optimal_policy
    if optimal_policy.is_ramsey(model):          # dyn_ramsey_static.m (multipliers by least squares)
        return optimal_policy.ramsey_steady_state(model, params, guess, x, tol=tol, tolx=tolx, solve_algo=solve_algo)
    if model.steady_state_fn is None and model.steady_state_model is not None and DYNARE_CHECKS:
        return _dynare_steady_state_file(model, params, x, check, tol)
    with np.errstate(all="ignore"):
        ys, params = _steady_state(model, params, guess, x, tol=tol, maxit=maxit, solve_algo=solve_algo, tolx=tolx)
    if check:
        r_ = np.abs(static_residuals(model, ys, x, params))
        if solve_algo is not None and int(solve_algo) == 10:
            from .perfect_foresight import complementarity_conditions, has_complementarity
            if has_complementarity(model):       # dynare_solve.m: the residual of an equation whose variable sits on a bound is ignored
                lb_, ub_, order_ = complementarity_conditions(model, params)
                eps_ = np.finfo(float).eps
                onb = (np.isfinite(lb_) | np.isfinite(ub_)) & ((ys <= lb_ + eps_) | (ys >= ub_ - eps_))
                r_[order_[onb]] = 0.0
        res = np.max(r_)
        from_file = model.steady_state_fn is None and model.steady_state_model is None and steady_state_file_fn(model) is not None
        dynare_search = (model.steady_state_fn is None and model.steady_state_model is None and not from_file
                         and solve_algo is not None and int(solve_algo) in DYNARE_SOLVE_ALGOS)
        if dynare_search:
            # evaluate_steady_state.m trusts dynare_solve.m's errorflag (each algorithm's own stopping rule: fsolve's errorcode 1
            # at a residual above solve_tolf, for one): it does not check the residual again, so the point is accepted
            pass
        elif from_file and np.isnan(r_).any() and not _nan_max(r_) > tol:      # MATLAB's max ignores the NaN residuals
            err = _with_point(SteadyStateError("the static residuals at the steady state contain NaN (info 22)", 22), ys, params)
            err.scalar_info = True
            raise err
        elif not res < tol and from_file:
            # evaluate_steady_state_file.m: info = [19, residuals'*residuals]
            from .refblas import ddot
            rr = np.asarray(static_residuals(model, ys, x, params), float).ravel()
            raise _with_point(SteadyStateError(f"steady state not found: max |residual| = {res:.3e} (info 19)", 19,
                                               float(ddot(rr, rr))), ys, params)
        elif not res < tol:
            raise SteadyStateError(f"steady state not found: max |residual| = {res:.3e}")
        if res > 1e-8:
            _opt.warn_once(model, f"steady state accepted with max |residual| = {res:.1e} "
                                  f"(tolerance {tol:.1e}, as in Dynare); results are only that accurate")
    return ys, params


def _warn_once(model, message):
    import warnings
    seen = model.__dict__.setdefault("_warned", set())
    if message not in seen:
        seen.add(message)
        warnings.warn(message, UserWarning, stacklevel=4)


def _finite_at(model, y, x, params):
    """dynare_solve.m's test of a starting point: residuals and Jacobian finite (pydyn's model
    functions return NaN where MATLAB would return a complex number)."""
    if not np.isfinite(y).all():
        return False
    r = model.static_resid(y, x, params)
    if not np.isfinite(r).all():
        return False
    return bool(np.all(np.isfinite(model.static_jac(y, x, params))))


def _redraw_index(y0, replicate=False, run=None):
    """The entries of a non-evaluable guess that dynare_solve.m redraws. Its comments (lines 53 and 82) say the variables at
    their default value 0, and the all-zero branch redraws everything; the code takes ``find(x)``, the NON-ZERO entries (NaN
    included), so it overwrites the user's starting values and keeps the zeros that usually cause the failure (Dynare bug
    ``backward-initial-guess-redraw``, the id JDyn gave it). pydyn redraws the zero and the non-finite entries, or every entry
    when there are neither; ``replicate`` reproduces ``find(x)``."""
    y0 = np.asarray(y0, float)
    n = len(y0)
    nz = np.flatnonzero(np.where(np.isnan(y0), 1.0, y0))     # MATLAB's find(x): NaN counts as non-zero
    dyn = nz if np.any(y0[~np.isnan(y0)]) else np.arange(n)  # Octave: any([0; NaN]) is false
    fix = np.flatnonzero((y0 == 0) | ~np.isfinite(y0))
    fix = fix if fix.size else np.arange(n)
    if np.array_equal(dyn, fix):
        return fix
    return dyn if dynare_bug("backward-initial-guess-redraw", replicate, run) else fix


def _randomize_on(model):
    """``options_.solve_randomize_initial_guess`` (true unless a MATLAB line of the .mod file sets it to false)."""
    if not hasattr(model, "matlab_options_log"):
        return True
    v = _opt.matlab_option(model, "solve_randomize_initial_guess", default=True)
    return bool(np.all(np.asarray(v)))


def _random_draws(ok, y0, stream=None, replicate=False, run=None):
    """The randomised initial guesses of Dynare's dynare_solve.m (options_.solve_randomize_initial_guess,
    on by default): the entries ``idx`` are redrawn, first as rand*10, then randn*10, then -rand*10,
    up to 10*len(idx)+1 times each, keeping the draws ``y`` for which ``ok(y)`` (residuals and
    Jacobian finite). ``idx`` is given by :func:`_redraw_index` (the zero and non-finite entries; Dynare's
    ``find(x)`` with ``replicate``). Draws come from numpy's generator with
    seed RESTART_SEED, not from Dynare's stream, unless ``stream`` (a pydyn.octave_rng.OctaveRandom) is given: then
    they are Dynare's (``rand(k, 1)*10``, ``randn(k, 1)*10``, ``-rand(k, 1)*10`` from Octave's generators)."""
    y0 = np.array(y0, float)
    idx = _redraw_index(y0, replicate, run)
    k = len(idx)
    if stream is not None:
        draws = (lambda: stream.rand((k, 1)).ravel() * 10, lambda: stream.randn((k, 1)).ravel() * 10,
                 lambda: -stream.rand((k, 1)).ravel() * 10)
    else:
        rng = np.random.default_rng(RESTART_SEED)
        draws = (lambda: rng.random(k) * 10, lambda: rng.standard_normal(k) * 10, lambda: -rng.random(k) * 10)
    for draw in draws:
        for _ in range(10 * k + 1):
            y = y0.copy()
            y[idx] = draw()
            with np.errstate(all="ignore"):
                good = ok(y)
            if good:
                yield y


def _random_starts(model, y0, x, params):
    return _random_draws(lambda y: _finite_at(model, y, x, params), y0,
                         replicate=bool(getattr(model, "_replicate_dynare_bugs", False)), run=model)


def _solve_from(model, y0, x, params, maxit):
    """scipy's hybrid Powell method from ``y0``, then Newton steps to polish the root. With
    ``maxit`` the hybrid method gets maxit+1 function evaluations (about maxit iterations) and the
    polish only runs on a point whose residuals are already below Dynare's tolerance."""
    kw = {} if maxit is None else {"options": {"maxfev": int(maxit) + 1}}
    sol = optimize.root(lambda y: model.static_resid(y, x, params),
                        y0, jac=lambda y: model.static_jac(y, x, params),
                        method="hybr", tol=1e-13, **kw)
    ys = sol.x
    if maxit is not None:
        r = model.static_resid(ys, x, params)
        if not (np.isfinite(r).all() and np.max(np.abs(r)) < DYNARE_TOLF):
            return ys
    for _ in range(50):
        r = model.static_resid(ys, x, params)
        if not np.isfinite(r).all() or not np.isfinite(ys).all():
            return None
        if np.max(np.abs(r)) < EXACT:
            break
        try:
            ys = ys - np.linalg.solve(model.static_jac(ys, x, params), r)
        except np.linalg.LinAlgError:
            ys = ys - np.linalg.lstsq(model.static_jac(ys, x, params), r, rcond=None)[0]
    return ys


def _converged(model, ys, x, params, tol):
    if ys is None or not np.isfinite(ys).all():
        return False
    r = model.static_resid(ys, x, params)
    return bool(np.isfinite(r).all() and np.max(np.abs(r)) < tol)


def _fsolve_options(model):
    """options_.fsolve_options (``steady(fsolve_options=(...))``, or MATLAB code that set it), as a dict; None if empty."""
    from . import options as _opt
    v = _opt.steady_options(model).get("fsolve_options")
    if v is None:
        v = _opt.matlab_option(model, "fsolve_options")
    if v is None or (isinstance(v, (str, list, tuple)) and len(v) == 0) or (isinstance(v, np.ndarray) and v.size == 0):
        return None
    from .fsolve import parse_fsolve_options
    return parse_fsolve_options(v) or None


def _validate_solve_algo(model, a):
    """The checks Dynare makes before it solves the static model without bytecode (evaluate_steady_state.m, dynare_solve.m); the
    values pydyn does not run are refused, never replaced by its own search."""
    from . import blocks as _blocks
    mo = _blocks.model_block_options(model)
    block = "block" in mo and "bytecode" not in mo
    if a < 0 or a > 14:
        raise SteadyStateOptionError("STEADY: solve_algo must be between 0 and 14")
    if a == 5:
        if block:
            raise SteadyStateOptionError("STEADY: you can't use solve_algo = 5 without bytecode option")
        raise SteadyStateOptionError("DYNARE_SOLVE: option solve_algo must be one of [0:4,6:14]")
    if a == 11:
        raise SteadyStateOptionError("steady state: solve_algo=11 (PATH) is not available in Dynare under Octave (STEADY: you can't use "
                               "solve_algo = 11 under Octave), nor without the separately installed PATH solver, nor in pydyn")
    if block and a in (6, 7, 8):
        raise SteadyStateOptionError(f"steady state: solve_algo={a} with model(block) runs solve_one_boundary.m on the static blocks in "
                               "Dynare, which pydyn does not do (it has solve_algo 0-4, 9, 10, 12-14 there)")


def check_dynare_solve_algo(a, where="dynare_solve"):
    """What Dynare's ``dynare_solve`` does with ``options_.solve_algo = a`` where pydyn runs it (perfect foresight of purely
    backward / forward / static models, backward-model simulation and inversion): True when pydyn runs Dynare's algorithm
    (``DYNARE_SOLVE_ALGOS``, 7 and 8 with scipy's GMRES / BiCGStab); Dynare's own error for 5; a refusal naming the value for 10
    (lmmcp needs the bounds ``options_.lmmcp.lb/ub`` or complementarity conditions), 11 (PATH) and the values outside 0-14."""
    a = int(a)
    if a in DYNARE_SOLVE_ALGOS:
        return True
    if a == 5 or a < 0 or a > 14:
        raise ValueError("DYNARE_SOLVE: option solve_algo must be one of [0:4,6:14]")
    raise NotImplementedError(f"{where}: solve_algo={a} is not available in pydyn (10: lmmcp, which needs complementarity "
                              "conditions; 11: the PATH solver)")


def _live_linear(model):
    """``options_.linear`` as it stands under pydyn.dynare()."""
    v = (getattr(model, "matlab_options", None) or {}).get("linear")
    return bool(model.linear) if v is None else bool(np.ravel(v)[0])


def _linear_model(model, y0, x, params):
    """evaluate_steady_state.m for ``options_.linear``: one step ``ys_init - jacob\\fvec``, whatever ``solve_algo`` is."""
    r = np.asarray(model.static_resid(y0, x, params), float).ravel()
    if not np.isfinite(r).all():
        raise _not_found(model, r, x, params, "steady state not found (linear model: the residuals are not finite)")
    if not np.max(np.abs(r), initial=0.0) > 1e-12:
        return np.array(y0, float)
    from scipy import sparse
    from . import reflapack as _rl
    from .optimal_policy import _mldivide
    J = np.asarray(model.static_jac(y0, x, params), float)
    step = None
    if _rl.spqr_available() and (_rl.exact() or np.linalg.cond(J, 1) > 1 / _EPS):      # singular (a continuum of steady states):
        S = sparse.csc_matrix(J)                                                       # the point is that of Octave's sparse \
        S.eliminate_zeros()
        step = _rl.sparse_mldivide(S, r)
    ys = y0 - (_mldivide(J, r) if step is None or not np.isfinite(step).all() else np.ravel(step))
    if _nan_max(np.abs(static_residuals(model, ys, x, params))) > 1e-6:
        raise _not_found(model, ys, x, params, "steady state not found (is the model truly linear?)")
    return ys


def _numerical(model, y0, x, params, tol, maxit, solve_algo=None, tolx=None):
    """The numerical search (Dynare: dynare_solve.m called by evaluate_steady_state.m). With a
    ``solve_algo`` pydyn has ported (PORTED_SOLVE_ALGOS) Dynare's algorithm is run as it is, with
    Dynare's defaults maxit=50 and tolx=eps^(2/3); otherwise pydyn's own search."""
    from . import blocks as _blocks
    from . import bytecode as _bc
    from . import options as _opt
    if _bc.uses_bytecode(model):
        # evaluate_steady_state.m, options_.bytecode: Dynare's bytecode MEX file (never pydyn's own search)
        mk = getattr(model, "_markowitz_override", None)
        if mk is None:
            mk = _opt.steady_options(model).get("markowitz")
        if mk is None:                                  # options_.markowitz = ...; written in the .mod file
            mk = _opt.matlab_option(model, "markowitz")
            mk = None if mk is None else float(np.asarray(mk).reshape(-1)[0])
        ys, failed = _bc.steady_state_solve(model, y0, x, params, tol, _EPS ** (2 / 3) if tolx is None else float(tolx), maxit,
                                            solve_algo, markowitz=mk, stream=getattr(model, "_dynare_stream", None),
                                            replicate_dynare_bugs=bool(getattr(model, "_replicate_dynare_bugs", False)))
        if failed:
            raise _not_found(model, ys, x, params, "steady state not found (bytecode, solve_algo="
                                                     f"{4 if solve_algo is None else int(solve_algo)})")
        return ys
    if solve_algo is None and not model.linear and not user_jacobian_flag(model):
        solve_algo = DYNARE_SOLVE_ALGO               # pydyn's own search would use the analytic Jacobian
    if solve_algo is not None:
        _validate_solve_algo(model, int(solve_algo))
    if getattr(model, "_dynare_solve_algo", None) is not None and _live_linear(model) and \
            "block" not in _blocks.model_block_options(model):
        return _linear_model(model, y0, x, params)
    if model.linear and _finite_at(model, y0, x, params) and structurally_singular(model.static_jac(y0, x, params)):
        ys = _linear_singular(model, y0, x, params)
        if ys is not None:
            return ys
    if solve_algo is not None and (int(solve_algo) <= 4 or int(solve_algo) >= 9) and int(solve_algo) in DYNARE_SOLVE_ALGOS:
        mo = _blocks.model_block_options(model)
        if "block" in mo and "bytecode" not in mo:
            # model(block): evaluate_steady_state.m solves the blocks of the preprocessor's decomposition one after the other
            ys, failed = _blocks.solve_static_blocks(model, y0, x, params, tol, _EPS ** (2 / 3) if tolx is None else float(tolx),
                                                     50 if maxit is None else int(maxit), int(solve_algo),
                                                     stream=getattr(model, "_dynare_stream", None))
            if failed:
                raise _not_found(model, ys, x, params, f"steady state not found (solve_algo={int(solve_algo)}, block decomposition)")
            return ys
    if solve_algo is not None and int(solve_algo) in DYNARE_SOLVE_ALGOS:
        def fun(y):
            return model.static_resid(y, x, params), model.static_jac(y, x, params)
        ys, err, restarted = dynare_solve(fun, y0, tol, _EPS ** (2 / 3) if tolx is None else float(tolx),
                                          50 if maxit is None else int(maxit), int(solve_algo),
                                          stream=getattr(model, "_dynare_stream", None),
                                          replicate_dynare_bugs=bool(getattr(model, "_replicate_dynare_bugs", False)), run=model,
                                          fsolve_options=_fsolve_options(model))
        if restarted and getattr(model, "_dynare_stream", None) is not None:
            pass                                          # the draws are Dynare's (the run's Octave stream)
        elif restarted:
            _warn_once(model, "steady state: the residuals or the Jacobian are not finite at the initial guess, so the "
                              "search restarted from random guesses, as Dynare's dynare_solve does; pydyn's random draws "
                              f"(seed {RESTART_SEED}) differ from Dynare's, so with several steady states the one found "
                              "can differ from Dynare's")
        if err:
            raise _not_found(model, ys, x, params, f"steady state not found (solve_algo={int(solve_algo)}, as Dynare's dynare_solve)")
        return ys
    if solve_algo is not None and int(solve_algo) == 10:
        from .perfect_foresight import complementarity_conditions, lmmcp
        # evaluate_steady_state.m with solve_algo=10: lmmcp on static_mcp_problem, with the bounds of static_complementarity_conditions
        # (infinite for a model without complementarity conditions); the equations are reordered so that equation order[i] is
        # paired with variable i, and Dynare ignores the residuals of equations whose variable sits on a bound
        lb, ub, order = complementarity_conditions(model, params)

        def fun(y, jac):
            F = np.asarray(model.static_resid(y, x, params), float)[order]
            return F, (sparse.csc_matrix(model.static_jac(y, x, params)[order]) if jac else None)
        ys, F, flag, _ = lmmcp(fun, y0, lb, ub, tolfun=None)
        if flag != 1 or not np.isfinite(ys).all():
            raise SteadyStateError("steady state not found (solve_algo=10, lmmcp did not converge)")
        return ys
    if np.isfinite(y0).all():
        r0 = model.static_resid(y0, x, params)
        if np.isfinite(r0).all() and np.max(np.abs(r0), initial=0.0) < EXACT:
            return y0.copy()                                     # already a solution: never move away from it
    if _finite_at(model, y0, x, params):
        if structurally_singular(model.static_jac(y0, x, params)):
            return _singular_default(model, y0, x, params, tol, maxit, tolx)
        ys = _solve_from(model, y0, x, params, maxit)
        if ys is None:
            raise SteadyStateError("steady state not found: non-finite values during the search")
        return ys
    solves, last = 0, None
    if not _randomize_on(model):
        raise SteadyStateError("steady state not found: the residuals or the Jacobian are not finite at the initial guess "
                               "(options_.solve_randomize_initial_guess = false)")
    for start in _random_starts(model, y0, x, params):
        if solves == 0:
            _warn_once(model, "steady state: the residuals or the Jacobian are not finite at the initial guess, so the "
                              "search restarted from random guesses, as Dynare's dynare_solve does; pydyn's random draws "
                              f"(seed {RESTART_SEED}) differ from Dynare's, so with several steady states the one found "
                              "can differ from Dynare's")
        solves += 1
        if structurally_singular(model.static_jac(start, x, params)):
            try:
                return _singular_default(model, start, x, params, tol, maxit, tolx)
            except SteadyStateError:
                last = start if last is None else last
                if solves >= RESTART_SOLVES:
                    break
                continue
        ys = _solve_from(model, start, x, params, maxit)
        if _converged(model, ys, x, params, tol):
            return ys
        last = ys if ys is not None else last
        if solves >= RESTART_SOLVES:
            break
    if solves == 0:
        raise SteadyStateError("steady state not found: the residuals or the Jacobian are not finite at the initial "
                               "guess nor at any of the random restart points")
    if last is None:
        raise SteadyStateError("steady state not found: non-finite values during the search")
    return last


def _linear_singular(model, y0, x, params):
    """evaluate_steady_state.m for ``model(linear)``: ``ys = ys_init - jacob\\fvec``, where the Jacobian is singular (a unit root):
    Octave's sparse ``\\`` then gives the minimum-norm least-squares step.  None with model(block), which has its own loop, or where
    SuiteSparse's SPQR is missing."""
    from . import blocks as _blocks
    if "block" in _blocks.model_block_options(model):
        return None
    f = np.asarray(model.static_resid(y0, x, params), float)
    if np.max(np.abs(f), initial=0.0) <= 1e-12:
        return y0.copy()
    from .reflapack import sparse_dmsolve
    step = sparse_dmsolve(sparse.csc_matrix(np.asarray(model.static_jac(y0, x, params), float)), f)
    if step is None:
        return None
    ys = y0 - step
    if np.max(np.abs(model.static_resid(ys, x, params))) > 1e-6:
        raise _not_found(model, ys, x, params, "STEADY: No steady state for your model could be found (linear model)")
    return ys


def structurally_singular(jac):
    """True when the structure of ``jac`` (its non-zero entries, as in Octave's sparse Jacobian) has
    no zero-free diagonal under any permutation: dmperm then has non-square blocks."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import structural_rank
    S = np.asarray(jac) != 0
    return S.shape[0] != S.shape[1] or structural_rank(csr_matrix(S)) < S.shape[0]


def _singular_default(model, y0, x, params, tol, maxit, tolx):
    """The default search when the static Jacobian at the guess is structurally singular (typically
    a continuum of steady states: a unit root makes its static equation 0 = 0). The steady state
    found then depends on the algorithm, so pydyn runs its port of Dynare's default solve_algo=4 as
    it is (no polishing, which would move along the continuum): the blocks that already hold at the
    guess keep their values, as in Dynare, and the point reached is Dynare's."""
    def fun(y):
        return model.static_resid(y, x, params), model.static_jac(y, x, params)
    ys, err, _ = dynare_solve(fun, y0, tol, _EPS ** (2 / 3) if tolx is None else float(tolx),
                              50 if maxit is None else int(maxit), DYNARE_SOLVE_ALGO, randomize=False,
                              replicate_dynare_bugs=bool(getattr(model, "_replicate_dynare_bugs", False)), run=model)
    if err:
        raise SteadyStateError(
            "steady state not found: the static model's Jacobian is structurally singular (a continuum of steady "
            "states, e.g. a unit root?) and Dynare's default solver (solve_algo=4, trust region on the "
            "Dulmage-Mendelsohn blocks), which pydyn runs as it is in this case, does not converge from this guess "
            "(Dynare 7.2 fails here too: with such a Jacobian its block loop solves the blocks after the first one for "
            "shifted columns); pydyn does not choose another point of the continuum. Give initval values at which "
            "more of the equations hold, or a steady_state_model block")
    return ys


def _newton_reaches(model, y0, ys, x, params, maxit=50):
    """Does plain Newton from ``y0`` converge to ``ys``? (Dynare's solve_algo values are Newton-type
    methods; from a guess where Newton converges they find the same root.)"""
    y = np.array(y0, float)
    for _ in range(maxit):
        r = model.static_resid(y, x, params)
        if not np.isfinite(r).all():
            return False
        if np.max(np.abs(r)) < 1e-12:
            break
        try:
            y = y - np.linalg.solve(model.static_jac(y, x, params), r)
        except np.linalg.LinAlgError:
            return False
    else:
        return False
    return bool(np.all(np.abs(y - ys) <= 1e-8 * np.maximum(1.0, np.abs(ys))))


def _check_solve_algo(model, solve_algo, y0, ys, x, params):
    """pydyn's own search (solve_algo not given: the API without Dynare's options) is the only one left that needs a check;
    every solve_algo value is run as Dynare runs it or refused (``_validate_solve_algo``)."""
    return


def _steady_state(model, params, guess, x, tol=DYNARE_TOLF, maxit=None, solve_algo=None, tolx=None):
    # precedence: Python function given by the caller, steady_state_model block, steady-state .m file
    fn = model.steady_state_fn
    if fn is None and model.steady_state_model is None:
        fn = steady_state_file_fn(model)
    if fn is not None:
        try:
            out = fn(model, params.copy(), x)
        except matlab.Unsupported as exc:
            raise SteadyStateCodeError(
                f"{model.steady_state_file.name} cannot be interpreted ({exc}): pass an equivalent "
                "function as Model(..., steady_state_fn=...)") from None
        if isinstance(out, tuple):
            ys, p = np.asarray(out[0], float), np.atleast_1d(np.asarray(out[1], float)).ravel(order="F")
            if p.size != params.size:
                raise SteadyStateCodeError(f"the steady-state function returned {p.size} parameters, the model has {params.size}")
            params = p
        else:
            ys = np.asarray(out, float)
        n_orig = model.raw.get("orig_endo_nbr", model.n_endo)
        if ys.shape == (n_orig,) and n_orig < model.n_endo:
            ys = np.concatenate([ys, np.full(model.n_endo - n_orig, np.nan)])
        if ys.shape != (model.n_endo,):
            raise SteadyStateError(f"steady_state_fn returned {ys.shape}, expected ({n_orig},) or ({model.n_endo},)")
        ys = fill_auxiliary(model, ys, x, params)
    elif model.steady_state_model is not None:
        with matlab.steady_context(model, params):      # MATLAB helpers may read "global M_"
            ys, params = _from_steady_state_model(model, params, x)
        if np.any(~np.isfinite(ys)):
            bad = [v for v, ok in zip(model.endo_names, np.isfinite(ys)) if not ok]
            raise SteadyStateError(f"steady_state_model gives non-finite values for: {bad}")
    else:
        if guess is None and WARM_START:
            prev = model.__dict__.get("_ss_prev")
            if prev is not None and np.array_equal(prev[0], x):
                ys = _newton(model, prev[1], x, params)
                if ys is not None:
                    model._ss_prev = (np.array(x, float), ys.copy())
                    return ys, params
        if guess is None:
            y0 = np.array([model.initval.get(v, 0.0) for v in model.endo_names])
            y0 = fill_auxiliary(model, y0, x, params)      # as Dynare does before solving
        else:
            # evaluate_steady_state.m sets the auxiliary variables of any starting point
            y0 = fill_auxiliary(model, np.asarray(guess, float), x, params)
        ys = _numerical(model, y0, x, params, tol, maxit, solve_algo, tolx)
        _check_solve_algo(model, solve_algo, y0, ys, x, params)
        if WARM_START and guess is None:
            model._ss_prev = (np.array(x, float), ys.copy())
    return ys, params


def _newton(model, ys, x, params, maxit=8, tol=1e-14):
    """A few Newton steps from a nearby solution; None unless they converge."""
    for _ in range(maxit):
        r = model.static_resid(ys, x, params)
        if not np.isfinite(r).all():
            return None
        if np.max(np.abs(r)) < tol:
            return ys
        try:
            ys = ys - np.linalg.solve(model.static_jac(ys, x, params), r)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(ys).all():
            return None
    return None


# ----------------------------------------------------------------------------------- Dynare's solvers
_EPS = float(np.finfo(float).eps)


def _fast_solve_fn():
    """The batched LU solve behind ``scipy.linalg.solve`` of scipy 1.18 (automatic structure detection, ``check_finite=False``), called
    without the Python argument handling that costs several times the solve of a small matrix; None for any other scipy."""
    try:
        import scipy
        from scipy.linalg import _batched_linalg
        if scipy.__version__.split(".")[:2] == ["1", "18"] and hasattr(_batched_linalg, "_solve"):
            return _batched_linalg._solve
    except Exception:                      # noqa: BLE001
        pass
    return None


_FAST_SOLVE = _fast_solve_fn()


def _octave_solve(r, b):
    """Octave's dense ``r \\ b``: LU, or a least-squares solution (LAPACK gelsd) when the matrix is
    singular to machine precision (Octave's Matrix::solve falls back to lssolve)."""
    if _FAST_SOLVE is not None and type(r) is np.ndarray and type(b) is np.ndarray and r.dtype == np.float64 \
            and b.dtype == np.float64 and r.ndim == 2 and b.ndim == 1 and r.shape[0] == r.shape[1] == b.shape[0] > 0 \
            and r.flags.aligned and b.flags.aligned and r.dtype.isnative:
        if r.shape[0] == 1:                # scalar system: scipy divides (and raises "singular" for a zero) before any LAPACK call
            if r[0, 0] != 0:
                return b / r[:, 0]
        else:
            try:
                x, err = _FAST_SOLVE(r, b[:, None], -1, False, False, False, False)
            except Exception:              # noqa: BLE001 - whatever the full path does with it
                err = True
            if not err:                    # no singularity / ill-conditioning / LAPACK warning: scipy.linalg.solve returns exactly this
                return x[:, 0]
    import warnings
    from scipy import linalg
    with warnings.catch_warnings():
        warnings.simplefilter("error", linalg.LinAlgWarning)
        try:
            return linalg.solve(r, b, check_finite=False)
        except (linalg.LinAlgError, linalg.LinAlgWarning, ValueError):
            pass
    with np.errstate(all="ignore"):
        try:
            return linalg.lstsq(r, b, lapack_driver="gelsd", check_finite=False)[0]
        except (linalg.LinAlgError, ValueError):
            return np.full(len(b), np.nan)


_LA = {}


def _la():
    """The linear-algebra kernels of ``trust_region.m``: Octave 8.4's (``reflapack``/``refblas``: ``\\`` of the matrix type, ``norm`` as
    the scaled accumulator, products as sequential sums) in Octave mode, numpy's otherwise.  Built once per mode (a trust region
    solve of a small system calls this for every iteration)."""
    from . import reflapack as _rl
    exact = bool(_rl.exact())
    k = _LA.get(exact)
    if k is None:
        k = _LA[exact] = _la_build()
    return k


def _la_build():
    from . import reflapack as _rl
    from scipy import sparse as _sp
    kernels = _la_dense()

    def solve(A, b):
        # a sparse Jacobian (the stacked problem of perfect_foresight): Octave's sparse ``\\`` (UMFPACK, band solvers)
        if _sp.issparse(A):
            from .block_decomposed import _spsolve
            return _spsolve(A, b)
        return kernels[0](A, b)

    def mul(A, B, ta=False):
        if _sp.issparse(A):
            B = np.asarray(B, float)
            return np.asarray((A.T if ta else A) @ B)
        return kernels[2](A, B, ta)

    def colsq(A):
        if _sp.issparse(A):
            C = _sp.csc_matrix(A)                          # the squares of each column added one after the other
            n = C.shape[1]
            return np.bincount(np.repeat(np.arange(n), np.diff(C.indptr)), weights=C.data ** 2, minlength=n)
        return kernels[3](A)
    return solve, kernels[1], mul, colsq


def _norm2(v):
    """``float(np.linalg.norm(v))`` of a float vector without the dispatch (numpy's own: the square root of ``v.dot(v)``)."""
    if type(v) is np.ndarray and v.dtype == np.float64:
        v = v.ravel()
        return float(np.sqrt(v.dot(v)))
    return float(np.linalg.norm(v))


def _la_dense():
    from . import reflapack as _rl
    if _rl.exact():
        from . import refblas as _rb

        def mul(A, B, ta=False):
            if type(A) is np.ndarray and type(B) is np.ndarray and A.shape == (1, 1) and B.shape == (1,) \
                    and A.dtype == np.float64 and B.dtype == np.float64:
                return A.reshape(1) * B          # a scalar operand: mtimes multiplies elementwise
            B = np.asarray(B, float)
            out = _rl.mtimes(np.asarray(A, float), B, ta=ta)
            return out.reshape(-1) if B.ndim == 1 else out

        def colsum_sq(A):
            if A.shape[0] == 1:                  # one row: the running sum of one product
                return np.array([float(v) for v in (A[0] * A[0]).tolist()])
            return np.array([float(np.cumsum(A[:, j] * A[:, j])[-1]) for j in range(A.shape[1])])

        def solve(A, b):
            if type(A) is np.ndarray and type(b) is np.ndarray and A.shape == (1, 1) and b.shape == (1,) \
                    and A.dtype == np.float64 and b.dtype == np.float64:
                return b / A[0, 0]               # scalar \ vector: elementwise division
            return _rl.mldivide(A, b)
        return solve, lambda v: float(_rb.norm2(v)) if np.size(v) else 0.0, mul, colsum_sq
    return (_octave_solve, _norm2, lambda A, B, ta=False: (A.T if ta else A) @ B,
            lambda A: np.sum(A * A, axis=0))


def _dogleg(r, b, d, delta, la=None):
    """Subfunction dogleg of trust_region.m (``la``: the kernels of :func:`_la`, when the caller has them)."""
    solve, norm, mul, _ = _la() if la is None else la
    x = solve(r, b)
    qnorm = norm(d * x)
    if qnorm <= delta:
        return x
    s = mul(r, b, ta=True) / d
    gnorm = norm(s)
    if gnorm > 0:
        s = (s / gnorm) / d
        temp0 = norm(mul(r, s))
        temp0 = temp0 * temp0
        sgnorm = gnorm / temp0 if temp0 != 0 else math.inf          # Inf in Octave, not an error
        if sgnorm < delta:
            bnorm = norm(b)
            temp1 = delta / qnorm
            temp2 = sgnorm / delta
            temp0 = bnorm * bnorm * temp2 / (gnorm * qnorm)
            temp0 = temp0 - temp1 * temp2 * temp2 + float(np.sqrt((temp0 - temp1) ** 2 + (1.0 - temp1 * temp1) * (1.0 - temp2 * temp2)))
            alpha = temp1 * (1.0 - temp2 * temp2) / temp0
        else:
            alpha = 0.0
    else:
        alpha = delta / qnorm
        sgnorm = 0.0
    if alpha > 0:
        return alpha * x + (1.0 - alpha) * min(sgnorm, delta) * s
    return min(sgnorm, delta) * s


def _finite(*arrays):
    for a in arrays:
        if not np.isfinite(a if type(a) is np.ndarray else (a.data if sparse.issparse(a) else a)).all():
            return False
    return True


def _sub(J, j1, j2):
    """``J(j1, j2)`` of a dense or sparse Jacobian."""
    if sparse.issparse(J):
        A, J = J, sparse.csr_matrix(J)
        if len(j1) == J.shape[0] and np.array_equal(j1, np.arange(J.shape[0])) and len(j2) == J.shape[1] and \
                np.array_equal(j2, np.arange(J.shape[1])):
            return carry(sparse.csc_matrix(J), A)
        return sparse.csc_matrix(J[np.asarray(j1)][:, np.asarray(j2)])
    return J[np.asarray(j1, dtype=np.intp)[:, None], np.asarray(j2, dtype=np.intp)]


def _sub_ix(J, j1, j2, i1, i2):
    """``_sub`` with the index arrays of the dense case built once by the caller (``i1`` the rows as a column of intp, ``i2`` the columns)."""
    if type(J) is np.ndarray:
        return J[i1, i2]
    if hasattr(J, "stacked_lu") and J.format == "csc" and J.has_sorted_indices and len(i2) == J.shape[1] and len(i1) == J.shape[0] and \
            np.array_equal(i2, np.arange(len(i2))) and np.array_equal(i1[:, 0], i2):
        return J                                                # the whole of a stacked problem's matrix
    return _sub_sparse(J, i1[:, 0], i2)


_CSR = (None, None)         # the last sparse Jacobian (a weak reference) and its rows: the blocks of one Jacobian are taken one by one


def _rows(J):
    """The sparse ``J`` by rows (converted once per Jacobian)."""
    global _CSR
    ref, R = _CSR
    if ref is None or ref() is not J:
        R = sparse.csr_matrix(J)
        R.sum_duplicates()                                  # sorts the columns of each row too
        _CSR = (weakref.ref(J), R)
    return R


def _sub_sparse(J, i1, i2):
    """``_sub`` of a sparse Jacobian: the same csc matrix, from the rows of ``J``."""
    R = _rows(J)
    m, k = len(i1), len(i2)
    if k > 64 or m > 64:
        return _sub(R, i1, i2)
    cols = {c: n for n, c in enumerate(i2.tolist())}
    if len(cols) != k:
        return _sub(R, i1, i2)
    ptr, ind, dat = R.indptr, R.indices, R.data
    ent = []
    for a, r in enumerate(i1.tolist()):
        for q in range(ptr[r], ptr[r + 1]):
            b = cols.get(int(ind[q]))
            if b is not None:
                ent.append((b, a, dat[q]))
    ent.sort(key=lambda e: e[:2])
    indptr = np.zeros(k + 1, np.int32)
    for b, _, _ in ent:
        indptr[b + 1] += 1
    return sparse.csc_matrix((np.array([e[2] for e in ent], float), np.array([e[1] for e in ent], np.int32), np.cumsum(indptr, dtype=np.int32)),
                             shape=(m, k))


def _element(J, i, j):
    """``J(i, j)`` as a float."""
    if type(J) is np.ndarray:
        return J.item(i, j)
    if not sparse.issparse(J):
        return float(J[i, j])
    R = _rows(J)
    v = 0.0
    for q in range(R.indptr[i], R.indptr[i + 1]):
        if R.indices[q] == j:
            v = float(R.data[q])
    return v


class _General(Exception):
    """The block of one equation needs the general code (a zero derivative)."""


def _trust_region_1(fun, x, i, j, tolf, tolx, maxiter, factor):
    """:func:`_trust_region` for one equation ``i`` in one unknown ``j``, in floats: the same operations in the same order, so the same
    bits (the division for the solve; the norm of one element is sqrt(v*v) or, in Octave mode, abs(v)).  Raises _General or
    ZeroDivisionError where a zero makes the matrix routines do something else than divide."""
    from . import reflapack as _rl
    if _rl.exact():
        norm = abs
    else:
        def norm(v):
            return math.sqrt(v * v)
    finite = math.isfinite
    radiusfactor, actualreductionthreshold, relativereductionthreshold = 0.5, 0.001, 0.1
    x = np.array(x, float)
    errorflag, it, info, delta, ncsucc, ncslow = True, 1, 0, 0.0, 0, 0
    xinit = x.copy()
    try:
        out = fun(x)
        fval, a = float(out[0][i]), _element(out[1], i, j)
    except (ArithmeticError, ValueError):
        return x, True, 0
    fnorm = norm(fval)
    if not (finite(fval) and finite(a)):
        return x, True, 0
    if fnorm < tolf:
        return x, False, -1
    d = xnorm = 0.0
    while it <= maxiter and not info:
        if a == 0.0:
            raise _General
        fjacnorm = math.sqrt(a * a)
        xj = x.item(j)
        if it == 1:
            d = 1.0 if fjacnorm < _EPS else fjacnorm
            xnorm = norm(d * xj)
            delta = xnorm * factor if xnorm > 0 else factor
        else:
            d = max(0.1 * d, fjacnorm)
            xnorm = norm(d * xj)
        # _dogleg
        p = fval / a
        if not finite(p):
            raise _General
        qnorm = norm(d * p)
        if not qnorm <= delta:
            g = a * fval / d
            gnorm = norm(g)
            if gnorm > 0:
                g = (g / gnorm) / d
                temp0 = norm(a * g)
                temp0 = temp0 * temp0
                sgnorm = gnorm / temp0 if temp0 != 0 else math.inf          # Inf in Octave, not an error
                if sgnorm < delta:
                    bnorm = norm(fval)
                    temp1 = delta / qnorm
                    temp2 = sgnorm / delta
                    temp0 = bnorm * bnorm * temp2 / (gnorm * qnorm)
                    temp0 = temp0 - temp1 * temp2 * temp2 + math.sqrt((temp0 - temp1) ** 2 + (1.0 - temp1 * temp1) * (1.0 - temp2 * temp2))
                    alpha = temp1 * (1.0 - temp2 * temp2) / temp0
                else:
                    alpha = 0.0
            else:
                alpha = delta / qnorm
                sgnorm = 0.0
            if alpha > 0:
                p = alpha * p + (1.0 - alpha) * min(sgnorm, delta) * g
            else:
                p = min(sgnorm, delta) * g
        pnorm = norm(d * p)
        xx = x.copy()
        x0 = x
        xx[j] = xj - p
        ww = fval - a * p
        try:
            fval1 = float(fun(xx)[0][i])
        except (ArithmeticError, ValueError):
            delta *= radiusfactor
            it += 1
            continue
        if not finite(fval1):
            delta *= radiusfactor
            it += 1
            continue
        fnorm1 = norm(fval1)
        if fnorm1 < tolf:
            x = xx
            errorflag = False
            info = 1
            continue
        actualreduction = 1.0 - (fnorm1 / fnorm) ** 2 if fnorm1 < fnorm else -1.0
        tt = norm(ww)
        predictedreduction = 1.0 - (tt / fnorm) ** 2 if tt < fnorm else 0.0
        ratio = actualreduction / predictedreduction if predictedreduction > 0 else 0.0
        if it == 1:
            delta = min(delta, pnorm)
        if ratio < relativereductionthreshold:
            ncsucc = 0
            delta *= radiusfactor
        else:
            ncsucc += 1
            if abs(ratio - 1.0) < relativereductionthreshold:
                delta = pnorm / radiusfactor
            elif ratio >= radiusfactor or ncsucc > 1:
                delta = max(delta, pnorm / radiusfactor)
        if ratio > 1e-4:
            x = xx
            fval = fval1
            xnorm = norm(d * x.item(j))
            fnorm = fnorm1
        ncslow += 1
        if actualreduction >= actualreductionthreshold:
            ncslow = 0
        it += 1
        if it == maxiter:
            info, x = 2, xinit
            continue
        if delta < tolx * xnorm:
            info, x, errorflag = 3, xinit, True
            continue
        if tolx > 0 and max(0.1 * delta, pnorm) <= 10 * float(np.spacing(xnorm)) * xnorm:
            info, x, errorflag = 5, xinit, True
            continue
        if ncslow == 15:
            info, x, errorflag = 4, xinit, True
            continue
        a0 = a
        try:
            a = _element(fun(x)[1], i, j)
        except (ArithmeticError, ValueError):
            x, a = x0, a0
            delta *= radiusfactor
            continue
        if not finite(a):
            x, a = x0, a0
            delta *= radiusfactor
    return x, errorflag, info


def _trust_region(fun, x, j1, j2, tolf, tolx, maxiter, factor=1.0):
    """matlab/optimization/trust_region.m (solve_algo 4 and 9): returns (x, errorflag, info).
    ``fun(x)`` returns the full residual vector and Jacobian."""
    if len(j1) == 1 and len(j2) == 1:
        try:
            return _trust_region_1(fun, x, int(j1[0]), int(j2[0]), tolf, tolx, maxiter, factor)
        except (_General, ZeroDivisionError, OverflowError):
            pass
    radiusfactor, actualreductionthreshold, relativereductionthreshold = 0.5, 0.001, 0.1
    la = _la()
    _solve, _norm, _mul, _colsq = la
    i1, i2 = np.asarray(j1, dtype=np.intp)[:, None], np.asarray(j2, dtype=np.intp)
    x = np.array(x, float)
    errorflag, it, info, delta, ncsucc, ncslow = True, 1, 0, 0.0, 0, 0
    xinit = x.copy()
    try:
        fv, fj = fun(x)
    except (ArithmeticError, ValueError):
        return x, True, 0
    fval, fjac = fv[j1], _sub_ix(fj, j1, j2, i1, i2)
    fnorm = _norm(fval)
    if not _finite(fval, fjac):
        return x, True, 0
    if fnorm < tolf:
        return x, False, -1
    fjacnorm_ = None
    xnorm = 0.0
    while it <= maxiter and not info:
        fjacnorm = np.sqrt(_colsq(fjac))
        if it == 1:
            fjacnorm_ = fjacnorm.copy()
            fjacnorm_[fjacnorm < _EPS] = 1.0
            xnorm = _norm(fjacnorm_ * x[j2])
            delta = xnorm * factor if xnorm > 0 else factor
        else:
            fjacnorm_ = np.maximum(0.1 * fjacnorm_, fjacnorm)
            xnorm = _norm(fjacnorm_ * x[j2])
        p = _dogleg(fjac, fval, fjacnorm_, delta, la)
        pnorm = _norm(fjacnorm_ * p)
        xx = x.copy()
        x0 = x.copy()
        xx[j2] = x[j2] - p
        ww = fval - _mul(fjac, p)
        try:
            fval1 = fun(xx)[0][j1]
        except (ArithmeticError, ValueError):
            delta *= radiusfactor
            it += 1
            continue
        if not _finite(fval1):
            delta *= radiusfactor
            it += 1
            continue
        fnorm1 = _norm(fval1)
        if fnorm1 < tolf:
            x = xx
            errorflag = False
            info = 1
            continue
        actualreduction = 1.0 - (fnorm1 / fnorm) ** 2 if fnorm1 < fnorm else -1.0
        tt = _norm(ww)
        predictedreduction = 1.0 - (tt / fnorm) ** 2 if tt < fnorm else 0.0
        ratio = actualreduction / predictedreduction if predictedreduction > 0 else 0.0
        if it == 1:
            delta = min(delta, pnorm)
        if ratio < relativereductionthreshold:
            ncsucc = 0
            delta *= radiusfactor
        else:
            ncsucc += 1
            if abs(ratio - 1.0) < relativereductionthreshold:
                delta = pnorm / radiusfactor
            elif ratio >= radiusfactor or ncsucc > 1:
                delta = max(delta, pnorm / radiusfactor)
        if ratio > 1e-4:
            x = xx
            fval = fval1
            xnorm = _norm(fjacnorm_ * x[j2])
            fnorm = fnorm1
        ncslow += 1
        if actualreduction >= actualreductionthreshold:
            ncslow = 0
        it += 1
        if it == maxiter:
            info, x = 2, xinit
            continue
        if delta < tolx * xnorm:
            info, x, errorflag = 3, xinit, True
            continue
        if tolx > 0 and max(0.1 * delta, pnorm) <= 10 * np.spacing(xnorm) * xnorm:
            info, x, errorflag = 5, xinit, True
            continue
        if ncslow == 15:
            info, x, errorflag = 4, xinit, True
            continue
        fjac0 = fjac
        try:
            fjac = _sub_ix(fun(x)[1], j1, j2, i1, i2)
        except (ArithmeticError, ValueError):
            x, fjac = x0, fjac0
            delta *= radiusfactor
            continue
        if not _finite(fjac):
            x, fjac = x0, fjac0
            delta *= radiusfactor
    return x, errorflag, info


def _f08_kernels():
    """The BLAS and LAPACK calls of trust_region.f08 (``norm2`` of gfortran, ``dgemv``, ``dgesv`` of the reference libraries the MEX
    file is linked with) in Octave mode; numpy's otherwise.  Returns ``(norm2, gemv, gesv)``; ``gesv`` returns None for a singular
    matrix."""
    from . import reflapack as _rl
    if not _rl.exact():
        def gemv(t, A, x, y=None):
            r = (A.T if t == "T" else A) @ x
            return r if y is None else y + r

        def gesv(r, b):
            from scipy import linalg
            try:
                lu = linalg.lu_factor(r, check_finite=False)
                if np.any(np.diag(lu[0]) == 0):
                    return None
                return linalg.lu_solve(lu, b, check_finite=False)
            except (linalg.LinAlgError, ValueError):
                return None
        return lambda v: float(np.linalg.norm(v)), gemv, gesv
    import ctypes

    def norm2(v):                       # libgfortran's NORM2: running scale and sum of squares of x / scale
        scale, res = 1.0, 0.0
        for a in np.abs(np.asarray(v, float).ravel()):
            if a != 0:
                if scale < a:
                    q = scale / a
                    res = 1.0 + res * (q * q)
                    scale = a
                else:
                    q = a / scale
                    res += q * q
        return float(scale * np.sqrt(res))

    def gemv(t, A, x, y=None):
        blas = _rl._LIBS[0]
        A = np.asarray(A, float, order="F")
        x = np.ascontiguousarray(np.asarray(x, float).ravel())
        m, n = A.shape
        out = np.zeros(n if t == "T" else m) if y is None else np.array(y, float)
        blas.dgemv_(_rl._ch(t), _rl._i(m), _rl._i(n), _rl._d(1.0), _rl._ptr(A), _rl._i(max(1, m)), _rl._ptr(x), _rl._i(1),
                    _rl._d(0.0 if y is None else 1.0), _rl._ptr(out), _rl._i(1), _rl._ONE)
        return out

    def gesv(r, b):
        n = r.shape[0]
        LU, ipiv, info = _rl._getrf(r)
        if info != 0:
            return None
        X = _rl._f(np.asarray(b, float).reshape(-1, 1))
        inf2 = ctypes.c_int(0)
        _rl._LIBS[1].dgetrs_(_rl._ch("N"), _rl._i(n), _rl._i(1), _rl._ptr(LU), _rl._i(max(1, n)), _rl._iptr(ipiv), _rl._ptr(X),
                             _rl._i(max(1, n)), ctypes.byref(inf2), _rl._ONE)
        return X.ravel()
    return norm2, gemv, gesv


def _gelsd(A, b):
    """LAPACK's dgelsd with rcond = -1 (machine precision), which scipy.linalg.lstsq no longer accepts."""
    from scipy.linalg import lapack
    A, b = np.asarray(A, float), np.asarray(b, float).reshape(-1, 1)
    m, n = A.shape
    rhs = np.zeros((max(m, n), 1), order="F")
    rhs[:m] = b
    lwork, iwork, _ = lapack.dgelsd_lwork(m, n, 1, cond=-1.0)
    x, _, _, info = lapack.dgelsd(A, rhs, int(lwork), int(iwork), cond=-1.0)
    if info:
        raise np.linalg.LinAlgError("dgelsd did not converge")
    return x[:n, 0]


def _trust_region_f08(fun, x, tolx, tolf, maxiter, factor):
    """trust_region_solve of mex/sources/block_trust_region/trust_region.f08 (solve_algo 13 and 14),
    on the system ``fun(x) -> (fvec, fjac)``; x is updated in place. Returns info.  In Octave mode the norms, matrix-vector products
    and the LU solve are the ones of the MEX file's libraries (gfortran's norm2, dgemv, dgesv)."""
    maxslowiter = 15
    norm2, gemv, gesv = _f08_kernels()

    def dogleg(r, b, d, delta, gn):
        xn = norm2(d * gn)
        if xn <= delta:
            return gn.copy()
        s = gemv("T", r, b) / d
        sn = norm2(s)
        if sn > 0:
            s = s / sn / d
            t = gemv("N", r, s)
            tn = norm2(t)
            snm = sn / tn ** 2
            if snm < delta:
                bn, dxn, snmd = norm2(b), delta / xn, snm / delta
                tmp = (bn / sn) * (bn / xn) * snmd
                alpha = dxn * (1 - snmd ** 2) / (tmp - dxn * snmd ** 2 + np.sqrt((tmp - dxn) ** 2 + (1 - dxn ** 2) * (1 - snmd ** 2)))
            else:
                alpha = 0.0
        else:
            alpha = delta / xn
            snm = 0.0
        return alpha * gn + ((1 - alpha) * min(snm, delta)) * s

    def gauss_newton(r, b):
        from scipy import linalg
        g = gesv(r, b)
        if g is not None:
            return g
        return _gelsd(r, b)

    niter, ncsucc, ncslow, info = 1, 0, 0, 0
    fvec, fjac = fun(x)
    fn = norm2(fvec)
    jcn = np.array([norm2(fjac[:, c]) for c in range(fjac.shape[1])])
    recompute_gn, gn = True, None
    if np.isnan(fvec).any() or np.isnan(fjac).any():
        return 0
    if fn < tolf:
        return -1
    dg = None
    delta = 0.0
    while info == 0:
        dg = np.where(jcn != 0, jcn, 1.0) if niter == 1 else np.maximum(0.1 * dg, jcn)
        xnorm = norm2(dg * x)
        if niter == 1:
            delta = (xnorm if xnorm > 0 else 1.0) * factor
        if recompute_gn:
            with np.errstate(all="ignore"):
                gn = gauss_newton(fjac, fvec)
        recompute_gn = False
        with np.errstate(all="ignore"):
            p = -dogleg(fjac, fvec, dg, delta, gn)
        pnorm = norm2(dg * p)
        x2 = x + p
        fvec2 = fun(x2)[0]
        fn2 = norm2(fvec2)
        if fn2 < tolf:
            x[:] = x2
            info = 1
            continue
        actred = 1 - (fn2 / fn) ** 2 if fn2 < fn else -1.0
        w = gemv("N", fjac, p, fvec)
        t = norm2(w)
        prered = 1 - (t / fn) ** 2 if t < fn else 0.0
        ratio = actred / prered if prered > 0 else 0.0
        if niter == 1:
            delta = min(delta, pnorm)
        if ratio < 0.1:
            delta /= 2
            ncsucc = 0
        else:
            ncsucc += 1
            if abs(1 - ratio) <= 0.1:
                delta = 2 * pnorm
            elif ratio >= 0.5 or ncsucc > 1:
                delta = max(delta, 2 * pnorm)
        if ratio >= 1e-4:
            x0 = x.copy()
            x[:] = x2
            fvec, fjac = fun(x)
            recompute_gn = True
            fn = norm2(fvec)
            jcn = np.array([norm2(fjac[:, c]) for c in range(fjac.shape[1])])
            if np.isnan(fvec).any() or np.isnan(fjac).any():
                x[:] = x0
                fvec, fjac = fun(x)
                recompute_gn = True
                fn = norm2(fvec)
                jcn = np.array([norm2(fjac[:, c]) for c in range(fjac.shape[1])])
                delta /= 2
                ncslow += 1
                niter += 1
                continue
            xnorm = norm2(dg * x)
        ncslow += 1
        if actred >= 0.001:
            ncslow = 0
        niter += 1
        if niter == maxiter:
            info = 2
            continue
        if delta <= tolx * xnorm:
            info = 3
            continue
        if tolx > 0 and max(0.1 * delta, pnorm) <= 10 * _EPS * xnorm:
            info = 5
            continue
        if ncslow == maxslowiter:
            info = 4
    return info


def _dm_blocks(jac):
    """Square diagonal blocks of the Dulmage-Mendelsohn (block upper triangular) decomposition of
    the structure of ``jac`` (MATLAB's dmperm), in the order Dynare solves them (the last block of
    the upper triangular form first, so that each block only depends on blocks already solved).
    None when the matrix is structurally singular (Dynare then has non-square blocks)."""
    from scipy.sparse import csgraph, csr_matrix
    n = jac.shape[0]
    S = csr_matrix(jac != 0)
    match = csgraph.maximum_bipartite_matching(S, perm_type="column")      # match[i]: column of row i
    if np.any(match < 0):
        return None
    rowof = np.empty(n, np.intp)
    rowof[match] = np.arange(n)
    coo = S.tocoo()
    G = csr_matrix((np.ones(coo.nnz), (coo.row, rowof[coo.col])), shape=(n, n))
    nb, labels = csgraph.connected_components(G, directed=True, connection="strong")
    # order the strongly connected components so that dependencies come first (iterative DFS)
    deps = [set() for _ in range(nb)]
    for i, k in zip(coo.row, rowof[coo.col]):
        if labels[i] != labels[k]:
            deps[labels[i]].add(labels[k])
    order, state = [], np.zeros(nb, int)
    for root in range(nb):
        if state[root]:
            continue
        stack = [(root, iter(sorted(deps[root])))]
        state[root] = 1
        while stack:
            node, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                stack.pop()
                state[node] = 2
                order.append(node)
            elif not state[nxt]:
                state[nxt] = 1
                stack.append((nxt, iter(sorted(deps[nxt]))))
    blocks = []
    for b in order:
        rows = np.flatnonzero(labels == b)
        blocks.append((rows, match[rows]))
    return blocks



# ------------------------------------------------------------------- Dulmage-Mendelsohn (dmperm)
# Port of CSparse (Copyright (c) 2006-2022, Timothy A. Davis, LGPL-2.1-or-later): cs_dmperm.c,
# cs_maxtrans.c (with cs_augment), cs_scc.c, cs_dfs.c, cs_transpose.c, as called by Octave's dmperm
# (seed 0, no random permutation). Only the structure is used, as Octave drops the zeros of the
# sparse Jacobian built by the static_g1 files.
#: structures with more columns than this go through the compiled loops of _ckernels/stacked_lu.c (the same permutations)
CS_COMPILED = 40


def _cs_csc(S):
    """CSC structure (column pointers, row indices sorted) of a boolean matrix."""
    from scipy import sparse as _sp
    if _sp.issparse(S):
        C = _sp.csc_matrix(S)
        C.eliminate_zeros()
        C.sort_indices()
        return C.shape[0], C.shape[1], C.indptr.tolist(), C.indices.tolist()
    S = np.asarray(S, bool)
    m, n = S.shape
    Ai, Ap = [], [0]
    for j in range(n):
        rows = np.flatnonzero(S[:, j]).tolist()
        Ai.extend(rows)
        Ap.append(len(Ai))
    return m, n, Ap, Ai


def _cs_transpose(m, n, Ap, Ai):
    """cs_transpose (structure only): rows of the result sorted."""
    cnt = [0] * m
    for i in Ai:
        cnt[i] += 1
    Cp = [0] * (m + 1)
    for i in range(m):
        Cp[i + 1] = Cp[i] + cnt[i]
    w = Cp[:-1].copy()
    Ci = [0] * len(Ai)
    for j in range(n):
        for p in range(Ap[j], Ap[j + 1]):
            q = w[Ai[p]]
            w[Ai[p]] += 1
            Ci[q] = j
    return n, m, Cp, Ci


def _cs_maxtrans(m, n, Ap, Ai):
    """cs_maxtrans with seed 0: (jmatch[m], imatch[n])."""
    n2 = sum(1 for j in range(n) if Ap[j] < Ap[j + 1])
    rowseen = [0] * m
    k = 0
    for j in range(n):
        for p in range(Ap[j], Ap[j + 1]):
            rowseen[Ai[p]] = 1
            k += (j == Ai[p])
    if k == min(m, n):
        jmatch = [i if i < k else -1 for i in range(m)]
        imatch = [j if j < k else -1 for j in range(n)]
        return jmatch, imatch
    m2 = sum(rowseen)
    trans = m2 < n2
    if trans:
        cm, cn, Cp, Ci = _cs_transpose(m, n, Ap, Ai)
    else:
        cm, cn, Cp, Ci = m, n, Ap, Ai
    jm = _ckernel.cs_augment(cm, cn, Cp, Ci) if cn > CS_COMPILED else None
    done, jm = jm is not None, [-1] * cm if jm is None else jm
    w = [-1] * cn
    cheap = Cp[:cn].copy()
    js, is_, ps = [0] * cn, [0] * cn, [0] * cn
    for kk in range(0 if done else cn):                   # cs_augment(kk, ...)
        found, i, head = False, -1, 0
        js[0] = kk
        while head >= 0:
            j = js[head]
            if w[j] != kk:
                w[j] = kk
                p = cheap[j]
                while p < Cp[j + 1] and not found:
                    i = Ci[p]
                    found = jm[i] == -1
                    p += 1
                cheap[j] = p
                if found:
                    is_[head] = i
                    break
                ps[head] = Cp[j]
            p = ps[head]
            while p < Cp[j + 1]:
                i = Ci[p]
                if w[jm[i]] == kk:
                    p += 1
                    continue
                ps[head] = p + 1
                is_[head] = i
                head += 1
                js[head] = jm[i]
                break
            if p == Cp[j + 1]:
                head -= 1
        if found:
            for p in range(head, -1, -1):
                jm[is_[p]] = js[p]
    im = [-1] * cn
    for i in range(cm):
        if jm[i] >= 0:
            im[jm[i]] = i
    return (im, jm) if trans else (jm, im)


def _cs_bfs(n, Cp, Ci, wi, wj, queue, imatch, jmatch, mark):
    tail = 0
    for j in range(n):
        if imatch[j] >= 0:
            continue
        wj[j] = 0
        queue[tail] = j
        tail += 1
    head = 0
    while head < tail:
        j = queue[head]
        head += 1
        for p in range(Cp[j], Cp[j + 1]):
            i = Ci[p]
            if wi[i] >= 0:
                continue
            wi[i] = mark
            j2 = jmatch[i]
            if wj[j2] >= 0:
                continue
            wj[j2] = mark
            queue[tail] = j2
            tail += 1


def _cs_scc(n, Ap, Ai):
    """cs_scc: (p, r) of a square structure given in CSC (row order as stored)."""
    _, _, ATp, ATi = _cs_transpose(n, n, Ap, Ai)
    if n > CS_COMPILED:
        c = _ckernel.cs_scc(n, Ap, Ai, ATp, ATi)
        if c is not None:
            return c
    p = [0] * n
    r = [0] * (n + 2)

    def dfs(j, Gp, Gi, marked, top, out):          # cs_dfs: finished nodes go to out[top-1], out[top-2], ...
        head = 0
        st = [0] * (n + 1)
        ps = [0] * (n + 1)
        st[0] = j
        while head >= 0:
            j = st[head]
            if not marked[j]:
                marked[j] = True
                ps[head] = Gp[j]
            done = True
            for q in range(ps[head], Gp[j + 1]):
                i = Gi[q]
                if marked[i]:
                    continue
                ps[head] = q
                head += 1
                st[head] = i
                done = False
                break
            if done:
                head -= 1
                top -= 1
                out[top] = j
        return top

    marked = [False] * n
    top = n
    fin = [0] * n
    for i in range(n):
        if not marked[i]:
            top = dfs(i, Ap, Ai, marked, top, fin)
    marked = [False] * n
    top = n
    nb = n
    for k in range(n):
        i = fin[k]
        if marked[i]:
            continue
        r[nb] = top
        nb -= 1
        top = dfs(i, ATp, ATi, marked, top, p)
    r[nb] = 0
    rr = [r[k] for k in range(nb, n + 1)]
    nb = n - nb
    blk = [0] * n
    for b in range(nb):
        for k in range(rr[b], rr[b + 1]):
            blk[p[k]] = b
    rcopy = rr.copy()
    for i in range(n):
        p[rcopy[blk[i]]] = i
        rcopy[blk[i]] += 1
    return p, rr[:nb + 1], nb


_DMPERM = {}            # the last results of dmperm by structure: a model solved period by period has the same one every time


def dmperm(S):
    """:func:`_dmperm`, kept for the dense structures met last."""
    if type(S) is not np.ndarray or S.size > 250000:
        return _dmperm(S)
    key = (S.shape, np.packbits(S != 0).tobytes())
    out = _DMPERM.get(key)
    if out is None:
        out = _dmperm(S)
        for a in out:
            a.flags.writeable = False
        if len(_DMPERM) >= 16:
            _DMPERM.clear()
        _DMPERM[key] = out
    return out


def _dmperm(S):
    """Octave's ``[p, q, r, s] = dmperm(S)`` for the structure ``S`` (boolean matrix), 0-based: a
    port of CSparse's cs_dmperm with seed 0, which Octave calls. ``A(p, q)`` is block upper
    triangular, block k has rows ``p[r[k]:r[k+1]]`` and columns ``q[s[k]:s[k+1]]``; when ``A`` is
    structurally singular the first block (more columns than rows) and the last one (more rows than
    columns) are not square. Checked against Octave 8.4's dmperm on 600 random structures (identical)."""
    m, n, Ap, Ai = _cs_csc(S)
    jmatch, imatch = _cs_maxtrans(m, n, Ap, Ai)
    wi, wj = [-1] * m, [-1] * n
    p, q = [0] * m, [0] * n
    _cs_bfs(n, Ap, Ai, wi, wj, q, imatch, jmatch, 1)
    _, _, ATp, ATi = _cs_transpose(m, n, Ap, Ai)
    _cs_bfs(m, ATp, ATi, wj, wi, p, jmatch, imatch, 3)
    cc, rr = [0] * 5, [0] * 5
    # cs_unmatched(n, wj, q, cc, 0)
    kr = cc[0]
    for i in range(n):
        if wj[i] == 0:
            q[kr] = i
            kr += 1
    cc[1] = kr

    def matched(set_, mark):
        kc, kr = cc[set_], rr[set_ - 1]
        for j in range(n):
            if wj[j] != mark:
                continue
            p[kr] = imatch[j]
            q[kc] = j
            kr += 1
            kc += 1
        cc[set_ + 1] = kc
        rr[set_] = kr
    matched(1, 1)
    matched(2, -1)
    matched(3, 3)
    kr = rr[3]
    for i in range(m):
        if wi[i] == 0:
            p[kr] = i
            kr += 1
    rr[4] = kr
    # fine decomposition of C = A(p, q) restricted to R2 x C2, entries in stored (original row) order
    pinv = [0] * m
    for k in range(m):
        pinv[p[k]] = k
    nc = cc[3] - cc[2]
    Cp, Ci = [0], []
    for k in range(cc[2], cc[3]):
        j = q[k]
        for t in range(Ap[j], Ap[j + 1]):
            i = pinv[Ai[t]]
            if rr[1] <= i < rr[2]:
                Ci.append(i - rr[1])
        Cp.append(len(Ci))
    ps, rs, nb1 = _cs_scc(nc, Cp, Ci)
    q[cc[2]:cc[3]] = [q[ps[k] + cc[2]] for k in range(nc)]
    p[rr[1]:rr[1] + nc] = [p[ps[k] + rr[1]] for k in range(nc)]
    r, s = [0], [0]
    nb2 = 0
    if cc[2] > 0:
        nb2 += 1
        r, s = [0, None], [0, None]
    for k in range(nb1):
        if nb2 >= len(r):
            r.append(None); s.append(None)
        r[nb2] = rs[k] + rr[1]
        s[nb2] = rs[k] + cc[2]
        nb2 += 1
    if rr[2] < m:
        if nb2 >= len(r):
            r.append(None); s.append(None)
        r[nb2] = rr[2]
        s[nb2] = cc[3]
        nb2 += 1
    if nb2 >= len(r):
        r.append(None); s.append(None)
    r[nb2] = m
    s[nb2] = n
    return np.array(p), np.array(q), np.array(r[:nb2 + 1]), np.array(s[:nb2 + 1])


class DynareSolveError(ArithmeticError):
    """An error that Dynare's solvers raise with ``error()`` (not an ``errorflag`` return): the caller's ``try``/``catch`` (if any)
    handles it, otherwise the run stops."""


def _lnsrch1(func, xold, fold, g, p, stpmax, tolx, j1=None, j2=None):
    """matlab/optimization/lnsrch1.m (``j1``, ``j2``: the equations and unknowns of the block, 0-based; default all): returns
    ``(x, f, fvec, check)``. As in Dynare, after a failed search ``x`` is the last trial point, not ``xold``."""
    alf, alam = 1e-4, np.float64(1.0)
    x = np.array(xold, float)
    j2 = np.arange(len(xold)) if j2 is None else np.asarray(j2, int)
    nn = len(j2)
    p = np.array(p, float)
    summ = np.sqrt(_dot(p, p))
    if not np.isfinite(summ):
        raise DynareSolveError("Some element of Newton direction isn't finite. Jacobian maybe singular or there is a problem "
                               "with initial values")
    if summ > stpmax:
        p = p * stpmax / summ
    slope = _dot(g, p)
    test = np.max(np.abs(p) / np.maximum(np.abs(xold[j2]), 1.0)) if nn else 0.0
    alamin = tolx / test if test != 0 else np.inf
    if alamin > 0.1:
        alamin = 0.1
    alam2 = f2 = fold2 = np.nan
    f, fvec = fold, None
    while True:
        if alam < alamin:
            return x, f, fvec, 1
        x = np.array(xold, float)
        x[j2] = xold[j2] + alam * p
        fvec = np.asarray(func(x)[0], float)
        if j1 is not None:
            fvec = fvec[j1]
        f = 0.5 * _dot(fvec, fvec)
        if np.isnan(fvec).any():
            alam = alam / 2
            alam2, f2, fold2 = alam, f, fold
        else:
            if f <= fold + alf * alam * slope:
                return x, f, fvec, 0
            if alam == 1:
                tmplam = -slope / (2 * (f - fold - slope))
            else:
                rhs1 = f - fold - alam * slope
                rhs2 = f2 - fold2 - alam2 * slope
                a = (rhs1 / (alam ** 2) - rhs2 / (alam2 ** 2)) / (alam - alam2)
                b = (-alam2 * rhs1 / (alam ** 2) + alam * rhs2 / (alam2 ** 2)) / (alam - alam2)
                if a == 0:
                    tmplam = -slope / (2 * b)
                else:
                    disc = (b ** 2) - 3 * a * slope
                    if disc < 0:
                        raise DynareSolveError("Roundoff problem in nlsearch")
                    tmplam = (-b + np.sqrt(disc)) / (3 * a)
                if tmplam > 0.5 * alam:
                    tmplam = 0.5 * alam
            alam2, f2, fold2 = alam, f, fold
            alam = max(tmplam, 0.1 * alam) if not np.isnan(tmplam) else 0.1 * alam      # Octave's max ignores NaN


def _dot(a, b):
    """``a' * b`` of two column vectors: Octave's ddot in Octave mode, numpy's otherwise."""
    from . import reflapack as _rl
    if _rl.exact():
        from . import refblas as _rb
        return _rb.ddot(a, b)
    return float(np.dot(a, b))


def _rcond_estimate(A, anorm):
    """``1 / condest (A)`` of a sparse matrix by Hager's and Higham's estimate of the norm of the inverse as LAPACK's dlacn2 makes it, on a
    sparse LU factorisation; NaN where that fails.  Never below the exact value, but for rounding."""
    from scipy.sparse import linalg as _sl
    n = A.shape[0]
    try:
        lu = _sl.splu(A)
        x, est, last = np.full(n, 1.0 / n), 0.0, -1
        for _ in range(5):
            y = lu.solve(x)
            new = float(np.abs(y).sum())
            if last >= 0 and not new > est:
                break
            est = new
            z = lu.solve(np.where(y >= 0, 1.0, -1.0), trans="T")
            j = int(np.argmax(np.abs(z)))
            if j == last or not abs(z[j]) > z @ x:
                break
            x, last = np.zeros(n), j
            x[j] = 1.0
        v = 1.0 + np.arange(n) / max(n - 1.0, 1.0)
        v[1::2] *= -1.0
        est = max(est, 2.0 * float(np.abs(lu.solve(v)).sum()) / (3.0 * n))
    except (RuntimeError, ValueError):
        return np.nan
    c = anorm * est
    return 1.0 / c if np.isfinite(c) and c > 0 else np.nan


#: from this many unknowns on the condition of a sparse matrix is estimated before it is computed
RCOND_ESTIMATE = 100


def _rcond_sparse(A, limit=None):
    """``1 / condest (A)`` of a sparse square matrix: the exact 1-norm condition number up to 4000 unknowns, Higham's estimate
    (scipy's onenormest of the inverse) above.  ``limit``: the caller only asks whether the number is below it; an estimate more than
    1000 times ``limit`` then answers for the exact one (the default mode)."""
    from scipy import sparse as _sp
    from scipy.sparse import linalg as _sl
    A = _sp.csc_matrix(A)
    n = A.shape[0]
    if n == 0:
        return np.inf
    anorm = float(abs(A).sum(axis=0).max())
    with np.errstate(all="ignore"):
        if n <= 4000:
            if limit is not None and n >= RCOND_ESTIMATE:
                from .reflapack import regroup
                r = _rcond_estimate(A, anorm) if regroup() and np.isfinite(A.data).all() else np.nan
                if r > 1000 * limit:
                    return r
            from . import reflapack as _rl
            if _rl.exact():
                return float(_rl.rcond(A.toarray()))
            c = np.linalg.cond(A.toarray(), 1)
            return 1.0 / c if np.isfinite(c) and c > 0 else 0.0
        try:
            lu = _sl.splu(A)
            Ainv = _sl.LinearOperator(A.shape, matvec=lu.solve, rmatvec=lambda v: lu.solve(v, trans="T"),
                                      matmat=lu.solve, dtype=float)
            inv_norm = _sl.onenormest(Ainv)
        except RuntimeError:
            return 0.0
    return 1.0 / (anorm * inv_norm) if anorm * inv_norm > 0 else 0.0


def _solve1(fun, x, tolf, tolx, maxit, j1=None, j2=None, size=None):
    """matlab/optimization/solve1.m (``solve_algo`` 1, 2 and 12) with the analytic Jacobian (``j1``, ``j2``: the equations and
    unknowns of the block, 0-based; default all; ``size``: ``x' * x`` where ``x`` is only a part of the unknowns): Newton's
    method with the line search of lnsrch1 (a Levenberg-Marquardt direction when the Jacobian is nearly singular).
    ``fun(x)`` returns the residuals and the Jacobian. Returns ``(x, errorflag, errorcode)``. The reciprocal condition number
    of the Jacobian is the exact 1-norm one (Octave: ``rcond`` for a full, ``1/condest`` for a sparse matrix, estimates of it;
    only the comparison with sqrt(eps) uses it)."""
    from . import reflapack as _rl
    ex = _rl.exact()
    solve, _, mul, _ = _la()
    x = np.array(x, float)
    j1 = np.arange(len(x)) if j1 is None else np.asarray(j1, int)
    j2 = np.arange(len(x)) if j2 is None else np.asarray(j2, int)
    nn = len(j1)
    stpmx = 100.0
    fvec = np.asarray(fun(x)[0], float)[j1]
    if not np.isfinite(fvec).all():
        return x, True, 0
    f = 0.5 * _dot(fvec, fvec)
    if np.max(np.abs(fvec), initial=0.0) < tolf * tolf:
        return x, False, -1
    stpmax = stpmx * max(np.sqrt(_dot(x, x) if size is None else size), nn)
    errorflag = False
    for _ in range(int(maxit)):
        fvec, fjac = fun(x)
        from scipy import sparse as _sp
        sparse_jac = _sp.issparse(fjac)
        fvec, fjac = np.asarray(fvec, float)[j1], (_sub(fjac, j1, j2) if sparse_jac else np.asarray(fjac, float)[np.ix_(j1, j2)])
        g = mul(fjac, fvec, ta=True)
        if sparse_jac:
            rcond_fjac = _rcond_sparse(fjac, np.sqrt(_EPS))       # solve1.m: 1 / condest (fjac) for a sparse matrix
            if rcond_fjac < np.sqrt(_EPS):
                fjac = fjac.toarray()
        elif ex:
            rcond_fjac = _rl.rcond(fjac)
        else:
            with np.errstate(all="ignore"):
                try:
                    cond = np.linalg.cond(fjac, 1)
                except np.linalg.LinAlgError:
                    cond = np.inf
                rcond_fjac = 1.0 / cond if np.isfinite(cond) and cond > 0 else 0.0
        if rcond_fjac < np.sqrt(_EPS):
            fjac2 = mul(fjac, fjac, ta=True)
            temp = np.max(np.sum(np.abs(fjac2), axis=0))
            if temp > 0:
                p = -solve(fjac2 + np.sqrt(nn * _EPS) * temp * np.eye(nn), mul(fjac, fvec, ta=True))
            else:
                return x, True, 5
        else:
            with np.errstate(all="ignore"):
                try:
                    p = -solve(fjac, fvec)
                except np.linalg.LinAlgError:
                    p = np.full(nn, np.inf)
        xold, fold = x, f
        x, f, fvec, lnsearchflag = _lnsrch1(fun, xold, fold, g, p, stpmax, tolx, j1, j2)
        if lnsearchflag:
            errorflag = True
            den = max(f, 0.5 * nn)
            scale = max(np.max(np.abs(x[j2])) if nn else 0.0, 1.0)          # max([abs(x(j2)') ones(1,nn)]) is a scalar
            if np.max(np.abs(g) * scale) / den < tolx:
                if np.max(np.abs(x[j2] - xold[j2]) / scale) < tolx:
                    return x, True, 3
            else:
                return x, True, 4
        elif np.max(np.abs(fvec), initial=0.0) < tolf:
            return x, errorflag, 1
    return x, True, 2


def _incomplete_lu(model):
    """``options_.steady.incomplete_lu``: Dynare's default (``ilutp``, droptol 1e-10, udiag true) with what the MATLAB lines set."""
    from . import options as _opt
    from .iter_solve import STEADY_ILU
    v = _opt.matlab_option(model, "steady.incomplete_lu") if model is not None else None
    if v is None:                              # pydyn.dynare(): options_ as it stands
        v = (getattr(model, "matlab_options", None) or {}).get("steady", {}).get("incomplete_lu")
    return {**STEADY_ILU, **v} if isinstance(v, dict) else dict(STEADY_ILU)


def _newton_solve(fun, x, tolf, maxit, solve_algo=6, run=None):
    """matlab/optimization/newton_solve.m with ``solve_algo=6`` (Newton's method, the inner linear system solved by ``fjac\\fvec``), 7
    (GMRES) or 8 (BiCGStab) with an ``ilu`` preconditioner of ``options_.steady.incomplete_lu`` (scipy's solvers, noticed once per
    run: :func:`pydyn.iter_solve.newton_inner_solve`), and the analytic Jacobian (``jacobian_flag`` true).  ``fun(x)`` returns the residuals and the Jacobian.  Returns
    ``(x, errorflag, errorcode)``; a non-finite residual at the start stops with errorcode 0 (newton_solve.m prints which
    equations), an initial guess that is a solution gives errorcode -1.  Its checks for NaN and complex residuals are those of the
    .m file (it tests ``idNan`` twice, so complex residuals are not caught; pydyn's are real)."""
    solve, _, _, _ = _la()
    x = np.array(x, float)

    def update(x):
        fvec, fjac = fun(x)
        return np.asarray(fvec, float).ravel(), fjac
    fvec, fjac = update(x)
    if np.isinf(fvec).any():
        print("newton_solve: during the resolution of the non-linear system, the evaluation of the following equation(s) resulted "
              "in a non-finite number:")
        print(np.isinf(fvec).astype(int))
        return x, True, 0
    if np.isnan(fvec).any():
        print("newton_solve: during the resolution of the non-linear system, the evaluation of the following equation(s) resulted "
              "in a nan:")
        print(np.isnan(fvec).astype(int))
        return x, True, 0
    if np.max(np.abs(fvec), initial=0.0) < tolf:
        return x, False, -1                                  # the initial guess is a solution
    ilu = _incomplete_lu(run) if solve_algo in (7, 8) else None
    for _ in range(int(maxit)):
        if solve_algo in (7, 8):
            from .iter_solve import newton_inner_solve
            p = newton_inner_solve(fjac, fvec, solve_algo, ilu, run)
        elif hasattr(fjac, "toarray"):
            from .block_decomposed import _spsolve
            p = _spsolve(fjac, fvec)
        else:
            with np.errstate(all="ignore"):
                try:
                    p = solve(np.asarray(fjac, float), fvec)
                except np.linalg.LinAlgError:
                    p = np.full(len(x), np.inf)
        x = x - p
        fvec, fjac = update(x)
        if np.max(np.abs(fvec), initial=0.0) < tolf:
            return x, False, 1
    return x, True, 2


def _not_found(model, ys, x, params, message):
    """evaluate_steady_state.m when the solver fails: info = [20, resid'*resid] at the point it returned, 22 when that is NaN."""
    try:
        r = np.asarray(model.static_resid(np.asarray(ys, float), x, params), float).ravel()
        from .refblas import ddot
        info2 = float(ddot(r, r)) if r.size else 0.0
    except Exception:                                # noqa: BLE001 - no point to evaluate: Dynare's NaN
        info2 = float("nan")
    err = SteadyStateError(message, 22 if np.isnan(info2) else 20, info2)
    err.ys = np.array(ys, float)                       # what evaluate_steady_state returns in oo_.steady_state (steady.m)
    return err


def _own_periods(part, tolf, tolx, maxit, factor, line_search=False):
    """``f(j1, j2, x)``: :func:`_trust_region` (``line_search``: :func:`_solve1`) on the block of the equations ``j1`` and the unknowns ``j2`` of a stacked problem, with a function
    that evaluates the periods of ``j1`` only (``part``: see ``stacked_solve._Problem.part``).  The equations and unknowns go in the order
    of the periods, which the algorithm does not depend on but for rounding.  Returns ``(x, errorflag)``, None where ``part`` does not
    take the block."""
    def f(j1, j2, x):
        if len(j1) > 1:
            j1, j2 = np.sort(j1), np.sort(j2)
        g = part(j1, j2, x)
        if g is None:
            return None
        k = np.arange(len(j1)) if line_search or len(j1) > 1 else (0,)
        if line_search:
            z, err, _ = _solve1(g, x[j2], tolf, tolx, maxit, k, k, size=_dot(x, x))        # the step limit takes the norm of all unknowns
        elif len(k) == 1:
            try:
                z, err, _ = _trust_region_1(g, x[j2], 0, 0, tolf, tolx, maxit, factor)
            except (_General, ZeroDivisionError, OverflowError):
                return None
        else:
            z, err, _ = _trust_region(g, x[j2], k, k, tolf, tolx, maxit, factor)
        x = x.copy()
        x[j2] = z
        return x, err
    return f


#: False: every evaluation that dynare_solve asks for is made, also at a point just evaluated (for the replays of Octave's evaluations)
REMEMBER = True


class _Remember:
    """``fun`` with its last two values: Dynare evaluates the residuals again at the point where the block before ended."""

    def __init__(self, fun):
        self.fun = fun
        self.k1 = self.k2 = self.v1 = self.v2 = None

    def __call__(self, x):
        k = x.tobytes()
        if k == self.k1:
            return self.v1
        if k == self.k2:
            self.k1, self.k2, self.v1, self.v2 = k, self.k1, self.v2, self.v1
            return self.v1
        out = self.fun(x)
        self.k1, self.k2, self.v1, self.v2 = k, self.k1, out, self.v1
        return out

    def __getattr__(self, name):
        return getattr(self.fun, name)


def user_jacobian_flag(model):
    """options_.jacobian_flag as the .mod file left it (dynare_solve.m reads it: ``false`` makes every solver take forward
    differences).  True without ``model``, when never set, and inside method_of_moments (default_option_mom_values.m sets it)."""
    if model is None or getattr(model, "_jacobian_flag_forced", False):
        return True
    v = getattr(model, "matlab_options", {}).get("jacobian_flag")
    return True if v is None else bool(np.all(np.asarray(v)))


def refuse_numerical_jacobian(model, where):
    """A port of dynare_solve that has the analytic Jacobian only must not run where Dynare would take forward differences."""
    if not user_jacobian_flag(model):
        raise NotImplementedError(f"options_.jacobian_flag = false with {where}: Dynare computes this Jacobian by finite "
                                  "differences, which pydyn has not ported there (remove the line, or set it to true)")


def _gstep(model):
    """options_.gstep(1), the smallest step of the forward differences (default_option_values.m: 1e-2)."""
    v = getattr(model, "matlab_options", {}).get("gstep")
    return 1e-2 if v is None else float(np.asarray(v, float).reshape(-1)[0])


class _ForwardDifference:
    """The residuals of ``fun`` with the Jacobian that solve1.m, trust_region.m, newton_solve.m and dynare_solve.m compute when
    ``jacobian_flag`` is false: forward differences with steps ``max(|x|, gstep(1))*eps^(1/3)``."""

    def __init__(self, fun, gstep):
        self.fun = getattr(fun, "residuals", None) or (lambda y: fun(y)[0])
        self.gstep = gstep

    def residuals(self, y):
        return np.asarray(self.fun(y), float).ravel()

    def __call__(self, y):
        y = np.array(y, float)
        f = self.residuals(y).copy()
        dh = np.maximum(np.abs(y), self.gstep) * _EPS ** (1 / 3)
        J = np.zeros((len(f), len(y)))
        for j in range(len(y)):
            z = y.copy()
            z[j] += dh[j]
            J[:, j] = (self.residuals(z) - f) / dh[j]
        return f, J


def dynare_solve(fun, x, tolf, tolx, maxit, solve_algo=4, factor=1.0, randomize=True, stream=None, replicate_dynare_bugs=False,
                 run=None, fsolve_options=None, jacobian_flag=True):
    """matlab/optimization/dynare_solve.m for ``solve_algo`` 1 and 12 (solve1.m: Newton with a line search), 4 (Dulmage-Mendelsohn blocks, then the
    whole system, with trust_region.m), 9 (trust_region.m on the whole system), 13 and 14 (the
    block_trust_region MEX, with and without the block decomposition). ``fun(x)`` returns the
    residuals and the dense Jacobian. Returns ``(x, errorflag, restarted)``.

    As in Dynare: a guess whose residuals are below ``tolf`` is returned unchanged; when the
    residuals or the Jacobian are not finite at the guess, new guesses are drawn (see
    _random_starts; pydyn's draws are not Dynare's unless ``stream`` is given). solve_algo 4 uses the exact blocks and block
    order of Octave's dmperm (see dmperm), including Dynare's handling of the non-square blocks of a
    structurally singular Jacobian. solve_algo 13 solves such a Jacobian without the block
    decomposition.

    With ``run`` (the model), ``options_.jacobian_flag = false`` written in the .mod file makes the Jacobian of every solver the
    forward-difference one (13 and 14 are then an error, as in Dynare).

    ``jacobian_flag=False`` (options_.jacobian_flag as dyn_ramsey_static sets it): ``fun.residuals`` (required) is the residual function;
    solve_algo 0 and 3 then use fsolve's finite-difference Jacobian and csolve's numerical gradient, as Dynare does; for the
    other algorithms ``fun(x)`` must return Dynare's forward-difference Jacobian (``max(|x|, gstep)*eps^(1/3)``), which is the
    one that solve1, trust_region and newton_solve compute themselves."""
    x = np.array(x, float)
    n = len(x)
    forced_off = jacobian_flag and not user_jacobian_flag(run)      # the .mod file's own options_.jacobian_flag = false
    if forced_off:
        if solve_algo in (13, 14):
            raise ValueError("DYNARE_SOLVE: option solve_algo=13 needs computed Jacobian")     # its text for 14 too
        fun, jacobian_flag = _ForwardDifference(fun, _gstep(run)), False
    residuals = None if jacobian_flag else fun.residuals
    if REMEMBER and solve_algo in (2, 4, 9):
        fun = _Remember(fun)
    # dynare_solve.m evaluates the Jacobian here only when it has one (jacobian_flag): the two tests below look at it only then
    with np.errstate(all="ignore"):
        fvec, fjac = fun(x) if jacobian_flag else (residuals(x), None)
    restarted = False
    if _finite(fvec) and np.max(np.abs(fvec), initial=0.0) < tolf:
        return x, False, False

    def usable(y):
        return _finite(*fun(y)) if jacobian_flag else _finite(residuals(y))
    randomize = randomize and _randomize_on(run)
    if randomize and not (_finite(fvec, fjac) if jacobian_flag else _finite(fvec)):
        # (with options_.solve_randomize_initial_guess = false dynare_solve.m goes on into the solver from this guess)
        start = next(_random_draws(usable, x, stream, replicate_dynare_bugs, run), None)
        if start is None:
            return x, True, False
        x, restarted = start, True
        if jacobian_flag:
            with np.errstate(all="ignore"):
                fvec, fjac = fun(x)
    if not jacobian_flag and solve_algo in (2, 4):
        with np.errstate(all="ignore"):
            fjac = fun(x)[1]                                  # dynare_solve.m, for dmperm
    allidx = np.arange(n)
    with np.errstate(all="ignore"):
        if solve_algo == 9:
            x, err, _ = _trust_region(fun, x, allidx, allidx, tolf, tolx, maxit, factor)
            return x, err, restarted
        if solve_algo in (7, 8) and forced_off:
            raise ValueError("ilu: A must be a sparse square matrix")   # newton_solve.m: the forward differences are a full matrix
        if solve_algo in (6, 7, 8):                  # newton_solve.m: sparse LU (6), ilu-preconditioned GMRES (7) / BiCGStab (8) inner solver
            x, err, _ = _newton_solve(fun, x, tolf, maxit, solve_algo, run)
            return x, err, restarted
        if solve_algo in (1, 12):                    # solve1.m on the whole system
            x, err, _ = _solve1(fun, x, tolf, tolx, maxit)
            return x, err, restarted
        if solve_algo in (2, 4):
            # solve_algo=2 is solve_algo=4 with solve1.m (Newton with a line search) in place of trust_region.m
            solver = ((lambda f_, x_, j1_, j2_: _solve1(f_, x_, tolf, tolx, maxit, j1_, j2_)) if solve_algo == 2 else
                      (lambda f_, x_, j1_, j2_: _trust_region(f_, x_, j1_, j2_, tolf, tolx, maxit, factor)))
            # [j1, j2, r, s] = dmperm(fjac), blocks from the last to the first. dynare_solve.m selects the rows j1(j) AND the
            # columns j2(j) with j = r(i):r(i+1)-1, although the columns of block i are j2(s(i):s(i+1)-1)
            # ('dynare-solve-block-columns' in docs/DYNARE_BUGS.md): when the Jacobian is structurally
            # singular (a continuum of steady states, e.g. a unit root whose static equation is 0 = 0) the leading block has
            # more columns than rows, so Dynare's trust region runs on its first r(2)-1 columns only and the other blocks get
            # columns shifted by the difference. pydyn selects the block's own columns; ``replicate_dynare_bugs`` runs Dynare's.
            j1, j2, r, s = dmperm(fjac != 0)
            err = False
            part = getattr(fun, "part", None)
            if part is not None:                         # a stacked problem: a block evaluates its own periods only
                part = _own_periods(part, tolf, tolx, maxit, factor, solve_algo == 2)
            for i in range(len(r) - 2, -1, -1):
                j = np.arange(r[i], r[i + 1])
                blocklength, blockcolumns = r[i + 1] - r[i], s[i + 1] - s[i]
                if blockcolumns != blocklength:
                    if np.linalg.norm(fun(x)[0][j1[j]]) < tolf:      # block already satisfied: skipped
                        err = False
                        continue
                if blockcolumns >= blocklength:
                    cols = j2[j]
                    if blockcolumns != blocklength and not dynare_bug("dynare-solve-block-columns", replicate_dynare_bugs, run):
                        cols = j2[s[i]:s[i + 1]]
                    z = part(j1[j], cols, x) if part is not None and blockcolumns == blocklength else None
                    if z is not None:
                        x, err = z
                    else:
                        x, err, _ = solver(fun, x, j1[j], cols)
                else:                                                # "non-square block" error
                    err = True
                if err:
                    return x, True, restarted
            fvec = fun(x)[0]
            if not np.max(np.abs(fvec)) > tolf:
                return x, False, restarted
            x, err, _ = solver(fun, x, allidx, allidx)
            return x, err, restarted
        if solve_algo == 0:                          # Octave's fsolve (Jacobian on, MaxFunEvals 50000, MaxIter maxit, TolFun tolf, TolX tolx)
            from .fsolve import fsolve, fsolve_kwargs
            res_only = getattr(fun, "residuals", None) or (lambda y: fun(y)[0])
            # options4fsolve: MaxFunEvals 50000, MaxIter maxit, TolFun tolf, TolX tolx, Jacobian on; options_.fsolve_options comes
            # last, "so that the user can override Dynare"
            kw = fsolve_kwargs(fsolve_options, dict(max_iter=maxit, max_fun_evals=50000, tol_fun=tolf, tol_x=tolx,
                                                    jacobian=bool(jacobian_flag)), "fsolve_options")
            if kw["jacobian"] and not jacobian_flag:
                raise NotImplementedError("fsolve_options asks for Jacobian='on' but the residual function has no Jacobian "
                                          "(Dynare's fsolve would fail on it)")
            x, fv, code, _, _ = fsolve(lambda y, jac: fun(y) if jac else res_only(y), x, **kw)
            try:
                fun.fsolve_fvec = fv                 # dynare_solve.m returns fsolve's fval: no further evaluation
            except AttributeError:
                pass
            if code == 1:
                err = False
            elif code > 1:
                err = bool(np.max(np.abs(fv)) > tolf)
            else:
                err = True
            return x, err, restarted
        if solve_algo == 3:                          # csolve (Sims) with the analytic gradient
            from .csolve import csolve
            res_only = getattr(fun, "residuals", None) or (lambda y: fun(y)[0])
            rnd = None if stream is None else (lambda k: stream.randn((k, 1)).ravel())
            x, rc = csolve(res_only, x, fun if jacobian_flag else None, tolf, maxit, randn=rnd)
            return np.array(x, float), rc != 0, restarted
        if solve_algo in (13, 14):
            blocks = _dm_blocks(fjac) if solve_algo == 13 else None
            info = 0
            if blocks is not None:
                for rows, cols in blocks:
                    def sub(z, rows=rows, cols=cols):
                        y = x.copy()
                        y[cols] = z
                        fv, fj = fun(y)
                        return fv[rows], fj[np.ix_(rows, cols)]
                    z = x[cols].copy()
                    info = _trust_region_f08(sub, z, tolx, tolf, maxit, factor)
                    x[cols] = z
                fvec = fun(x)[0]
                if np.max(np.abs(fvec)) > tolf:
                    info = _trust_region_f08(fun, x, tolx, tolf, maxit, factor)
                elif len(blocks) > 1:
                    info = 1
            else:
                info = _trust_region_f08(fun, x, tolx, tolf, maxit, factor)
            return x, info not in (1, -1), restarted
    raise NotImplementedError(f"solve_algo={solve_algo} is not available in pydyn's port of dynare_solve")


#: values of solve_algo that pydyn runs as Dynare does
PORTED_SOLVE_ALGOS = (2, 4, 9, 13, 14)
#: values of solve_algo that dynare_solve above runs (the others of PORTED_SOLVE_ALGOS are those the steady-state code relies on)
DYNARE_SOLVE_ALGOS = (0, 1, 2, 3, 4, 6, 7, 8, 9, 12, 13, 14)
