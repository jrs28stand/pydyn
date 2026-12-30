# This file is part of pydyn.
#
# It is a Python port of parts of Dynare 7.2 (Copyright (C) 1996-2026 Dynare Team,
# https://www.dynare.org), modified in 2026:
#   matlab/perfect-foresight-models/perfect_foresight_setup.m, make_ex_.m, make_y_.m,
#   perfect_foresight_solver.m (homotopy loop, scenario construction, linearization fallbacks),
#   perfect_foresight_solver_core.m, sim1.m, sim1_linear.m, linear_perfect_foresight_problem.m,
#   sim1_purely_backward.m, sim1_purely_forward.m, sim1_purely_static.m, solve_stacked_problem.m,
#   perfect_foresight_mcp_problem.m, compute_maxerror.m, lin_solve.m and lin_solve_robust (in sim1.m),
#   controlled_paths_by_period.m, controlled_paths_substitute_stacked_jacobian.m,
#   perfect_foresight_with_expectation_errors_setup.m, perfect_foresight_with_expectation_errors_solver.m,
#   matlab/histvalf.m, matlab/histvalf_initvalf.m,
#   and the way the preprocessor executes initval, endval, histval, shocks and mshocks
#   (preprocessor/src/NumericalInitialization.cc, Shocks.cc, ModelTree.cc for the ordering of
#   complementarity conditions), all GPL-3.0-or-later;
#   matlab/lmmcp/lmmcp.m (Copyright (C) 2005 Christian Kanzow and Stefania Petra, 2013 Christophe
#   Gouel, 2014-2022 Dynare Team: "Unlimited permission is granted to everyone to use, copy, modify
#   or distribute this software").
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Deterministic (perfect foresight) simulation.

``perfect_foresight(model)`` does what ``perfect_foresight_setup`` followed by
``perfect_foresight_solver`` do in Dynare 7.2 (or the ``perfect_foresight_with_expectation_errors``
pair when the .mod file uses it), reading initial and terminal conditions, shocks and options
from the .mod file:

* ``initval``, ``endval``, ``steady``, ``histval``, ``shocks`` (periods/values), ``mshocks``,
  ``shocks(learnt_in=...)``, ``endval(learnt_in=...)`` are replayed in the order of the file, so
  that the content of Dynare's ``oo_.steady_state``, ``oo_.exo_steady_state``,
  ``oo_.initial_steady_state`` at ``perfect_foresight_setup`` is reproduced. In particular,
  without ``steady`` after ``initval`` the path starts from (and, without ``endval``, ends at)
  the values written in ``initval``, which need not be a steady state.
* Solvers: Newton with a sparse LU factorisation on the stacked system (``sim1``, with Dynare's
  ``robust_lin_solve`` fallbacks), one linear solve for ``model(linear)`` / ``linear_approximation``,
  period-by-period solvers for purely backward, purely forward and static models (pydyn's port of
  Dynare's trust-region ``dynare_solve``), Dynare 7's homotopy on the size of the shocks with its two
  linearization fallbacks (terminal steady states with the ported ``steady_solve_algo``), and the
  LMMCP algorithm of Kanzow and Petra for models with complementarity conditions
  (``perfect_foresight_solver(lmmcp)``).
* ``perfect_foresight_controlled_paths`` (exogenize / endogenize), ``initval_file``,
  ``histval_file`` and ``perfect_foresight_setup(datafile=...)`` (.m, .mat, .csv files),
  vector values in deterministic ``shocks`` / ``mshocks``, and MATLAB code that reads or writes
  ``oo_.steady_state`` / ``oo_.exo_steady_state`` before the setup command.

Layout of the result: ``endo`` has one row per period and ``maximum_lag + periods + maximum_lead``
rows, i.e. it is the transpose of Dynare's ``oo_.endo_simul``: with lags and leads row 0 is the
initial condition (period 0), rows 1..periods the simulation and the last row the terminal
condition. A model without lags has no initial row, a model without leads no terminal row. Leads
and lags beyond one period are carried by the auxiliary variables the preprocessor adds (extra
columns, not extra rows), as in Dynare. ``exo`` has the same rows.
"""
from __future__ import annotations

import os
import re
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .dynare_bugs import dynare_bug
from . import options as _opt
from . import blocks as _blk
from . import block_decomposed as _bd
from . import bytecode as _bc
from . import dates as _dates
from .expr import NAMESPACE
from . import iter_solve as _iter
from . import stacked_lu as _slu
from .steady import (static_residuals, DYNARE_SOLVE_ALGO, DYNARE_TOLF, PORTED_SOLVE_ALGOS, dynare_solve, fill_auxiliary,
                     steady_state)

#: "vector": residuals and Jacobian of all periods in one vectorised numpy evaluation, assembled
#: on a fixed sparsity pattern; "loop": one evaluation of the generated functions per period
#: (the fallback used automatically when a model function cannot be evaluated on arrays).
#: Environment variable PYDYN_PF_STACKED.
STACKED = os.environ.get("PYDYN_PF_STACKED", "vector")

#: column ordering SuperLU uses for the stacked Jacobian. The matrix is block tridiagonal, so the
#: natural order keeps the fill inside the band and saves the ordering step: measured 3 times faster
#: than COLAMD on a 40-variable model with 1000 periods, the same on a 198-variable model with 200
#: periods. Environment variable PYDYN_PF_LU (NATURAL, COLAMD, MMD_AT_PLUS_A).
LU_ORDERING = os.environ.get("PYDYN_PF_LU", "NATURAL")

#: Dynare's own default of options_.dynatol.f
DYNARE_PF_TOLF = 1e-5
#: the default tolerance on the residuals when neither the .mod file nor the caller gives ``tolf``: Dynare's (Jacob, 8 Dec: pydyn
#: used a stricter 1e-9 until then; set ``tolf`` for more accurate paths)
DEFAULT_TOLF = DYNARE_PF_TOLF


class PerfectForesightError(Exception):
    """Raised when no solution is found; ``result`` holds the last iterate (status False)."""

    def __init__(self, message, result=None):
        super().__init__(message)
        self.result = result


@dataclass
class PerfectForesightResult:
    """Outcome of a deterministic simulation (see the module docstring for the layout)."""
    endo: np.ndarray                 # (maximum_lag + periods + maximum_lead, n_endo): oo_.endo_simul'
    exo: np.ndarray                  # same rows, n_exo columns: oo_.exo_simul
    iterations: int = 0              # oo_.deterministic_simulation.iterations (see perfect_foresight)
    max_residual: float = np.nan     # oo_.deterministic_simulation.error
    status: bool = True              # oo_.deterministic_simulation.status
    endo_names: list = field(default_factory=list)
    exo_names: list = field(default_factory=list)
    periods: int = 0
    maximum_lag: int = 1
    maximum_lead: int = 1
    steady_state: np.ndarray | None = None            # oo_.steady_state (terminal)
    initial_steady_state: np.ndarray | None = None    # oo_.initial_steady_state (None without endval)
    exo_steady_state: np.ndarray | None = None
    initial_exo_steady_state: np.ndarray | None = None
    params: np.ndarray | None = None
    homotopy_completion_share: float = 1.0
    homotopy_iterations: int = 0
    homotopy_linearization: bool = False
    homotopy_marginal_linearization: bool = False
    solver: str = ""
    info: dict = field(default_factory=dict)

    def __getitem__(self, name):
        if name in self.endo_names:
            return self.endo[:, self.endo_names.index(name)]
        return self.exo[:, self.exo_names.index(name)]

    def paths(self, deviation=None, exo=False, simulation_only=False) -> dict:
        """Dict name -> path. ``deviation``: None (levels), "initial" or "terminal" (difference
        from that steady state, i.e. Dynare's ``oo_.initial_steady_state`` or ``oo_.steady_state``;
        without ``endval`` both are the same). ``exo=True`` adds the exogenous variables,
        ``simulation_only=True`` drops the initial and terminal rows."""
        if deviation not in (None, "initial", "terminal"):
            raise ValueError("deviation must be None, 'initial' or 'terminal'")
        rows = slice(self.maximum_lag, self.maximum_lag + self.periods) if simulation_only else slice(None)
        base = bx = 0.0
        if deviation is not None:
            initial = deviation == "initial" and self.initial_steady_state is not None
            base = self.initial_steady_state if initial else self.steady_state
            bx = self.initial_exo_steady_state if initial else self.exo_steady_state
        y = (self.endo - base)[rows]
        out = {v: y[:, i] for i, v in enumerate(self.endo_names)}
        if exo:
            x = (self.exo - bx)[rows]
            out.update({v: x[:, i] for i, v in enumerate(self.exo_names)})
        return out

    def deviations(self, from_="initial", **kw) -> dict:
        return self.paths(deviation=from_, **kw)


# ----------------------------------------------------------------------------------- options
_SOLVER_KEYS = {
    "tolf": "dynatol.f", "tolx": "dynatol.x", "maxit": "simul.maxit", "stack_solve_algo": "stack_solve_algo",
    "no_homotopy": "no_homotopy", "linear_approximation": "linear_approximation",
    "endogenous_terminal_period": "endogenous_terminal_period", "lmmcp": "lmmcp.status",
    "homotopy_initial_step_size": "simul.homotopy_initial_step_size",
    "homotopy_min_step_size": "simul.homotopy_min_step_size",
    "homotopy_step_size_increase_success_count": "simul.homotopy_step_size_increase_success_count",
    "homotopy_max_completion_share": "simul.homotopy_max_completion_share",
    "homotopy_linearization_fallback": "simul.homotopy_linearization_fallback",
    "homotopy_marginal_linearization_fallback": "simul.homotopy_marginal_linearization_fallback",
    "homotopy_exclude_varexo": "simul.homotopy_exclude_varexo",
    "steady_tolf": "simul.steady_tolf", "constant_simulation_length": "pfwee.constant_simulation_length",
    "steady_solve_algo": "simul.steady_solve_algo", "steady_maxit": "simul.steady_maxit",
    "steady_tolx": "simul.steady_tolx", "solve_algo": "solve_algo",
    "markowitz": "markowitz", "minimal_solving_periods": "minimal_solving_periods", "steady_markowitz": "simul.steady_markowitz",
    "noprint": "noprint", "robust_lin_solve": "simul.robust_lin_solve",
    "allow_nonfinite_values": "simul.allow_nonfinite_values",
    "preconditioner": "simul.preconditioner", "iter_tol": "simul.iter_tol", "iter_maxit": "simul.iter_maxit",
    "gmres_restart": "simul.gmres_restart", "block_diagonal_lu_maxlu": "simul.block_diagonal_lu_maxlu",
    "block_diagonal_lu_nperiods": "simul.block_diagonal_lu_nperiods", "block_diagonal_lu_nlu": "simul.block_diagonal_lu_nlu",
    "block_diagonal_lu_relu": "simul.block_diagonal_lu_relu", "check_jacobian_singularity": "simul.check_jacobian_singularity",
}
_SETUP_KEYS = {"periods": "periods", "endval_steady": "simul.endval_steady",
               "first_simulation_period": "simul.first_simulation_period",
               "last_simulation_period": "simul.last_simulation_period",
               "endval_steady_nocheck": "simul.endval_steady_nocheck", "datafile": "datafile"}
_DEFAULTS = {
    "dynatol.f": None, "dynatol.x": 1e-5, "simul.maxit": 50, "stack_solve_algo": 0, "no_homotopy": False,
    "linear_approximation": False, "endogenous_terminal_period": False, "lmmcp.status": False,
    "simul.homotopy_initial_step_size": 1.0, "simul.homotopy_min_step_size": 1e-3,
    "simul.homotopy_step_size_increase_success_count": 3, "simul.homotopy_max_completion_share": 1.0,
    "simul.homotopy_linearization_fallback": False, "simul.homotopy_marginal_linearization_fallback": 0.0,
    "simul.homotopy_exclude_varexo": [], "simul.steady_tolf": None, "pfwee.constant_simulation_length": False,
    "noprint": False, "periods": None, "simul.endval_steady": False, "simul.endval_steady_nocheck": False,
    "datafile": None, "simul.robust_lin_solve": False, "simul.allow_nonfinite_values": False,
    "simul.steady_solve_algo": None, "simul.steady_maxit": 50, "simul.steady_tolx": None, "solve_algo": None,
    "simul.first_simulation_period": None, "simul.last_simulation_period": None,
    "markowitz": None, "minimal_solving_periods": None, "simul.steady_markowitz": None,
    "simul.preconditioner": "first_iter_lu", "simul.iter_tol": None, "simul.iter_maxit": 500, "simul.gmres_restart": 100,
    "simul.block_diagonal_lu_maxlu": 20000, "simul.block_diagonal_lu_nperiods": 0, "simul.block_diagonal_lu_nlu": 0,
    "simul.block_diagonal_lu_relu": 0.5, "simul.check_jacobian_singularity": False, "simul.incomplete_lu": None,
}
#: options that Dynare itself only uses with bytecode (pydyn passes them to the bytecode MEX file, see pydyn.bytecode); for a
#: model without the bytecode option Dynare does not read them either
_NOTES = {
    "markowitz": "markowitz only matters for Dynare's bytecode solvers",
    "minimal_solving_periods": "minimal_solving_periods only matters for Dynare's bytecode solvers",
    "simul.steady_markowitz": "steady_markowitz only matters for Dynare's bytecode solvers",
}


def _resolve_options(model, pfwee, kw):
    names = (("perfect_foresight_with_expectation_errors_setup", "perfect_foresight_with_expectation_errors_solver")
             if pfwee else ("perfect_foresight_setup", "perfect_foresight_solver"))
    setup, solver = (_statement_options(model, n) for n in names)
    o = dict(_DEFAULTS)
    o.update({k: v for k, v in setup.items() if k in _DEFAULTS})
    o.update({k: v for k, v in solver.items() if k in _DEFAULTS})
    o["replicate_dynare_bugs"] = bool(getattr(model, "_replicate_dynare_bugs", False))        # for lin_solve.m's steps
    given = set(setup) | set(solver)
    for k, v in kw.items():
        key = _SOLVER_KEYS.get(k) or _SETUP_KEYS.get(k)
        if key is None:
            raise TypeError(f"perfect_foresight() got an unexpected keyword argument '{k}'")
        if v is not None:
            o[key] = v
            given.add(key)
    # options_.<x> = ... written by MATLAB lines of the .mod file (as those before the solver statement left them) apply
    # to the options the solver statement and the caller did not give
    before = _opt.last_statement_index(model, names[1])
    for key in _opt.PF_MATLAB_FLAGS:
        if key not in given:
            v = _opt.matlab_option(model, key, before)
            if v is not None and np.size(v):
                v = np.asarray(v).reshape(-1)[0]
                o[key] = bool(v) if isinstance(_DEFAULTS[key], bool) else float(v)
                given.add(key)
    for key in ("stack_solve_algo", "solve_algo", "dynatol.f", "dynatol.x", "simul.maxit", "simul.iter_tol", "simul.iter_maxit",
                "simul.gmres_restart", "simul.block_diagonal_lu_maxlu", "simul.block_diagonal_lu_nperiods",
                "simul.block_diagonal_lu_nlu", "simul.block_diagonal_lu_relu"):
        if key not in given:
            v = _opt.matlab_option(model, key, before)
            if v is not None:
                try:
                    o[key] = float(np.asarray(v).reshape(-1)[0]) if key.startswith(("dynatol", "simul")) else int(np.asarray(v).reshape(-1)[0])
                except (TypeError, ValueError, IndexError):
                    raise ValueError(f"options_.{key} set by MATLAB code in the .mod file is not a number") from None
                given.add(key)
    for key in ("simul.preconditioner", "simul.incomplete_lu"):
        if key not in given:
            v = _opt.matlab_option(model, key, before)
            if v is not None:
                o[key] = v
    if o["simul.iter_tol"] is not None and np.size(o["simul.iter_tol"]) == 0:
        o["simul.iter_tol"] = None
    if o["stack_solve_algo"] == 7 and o["solve_algo"] in (10, 11) and not o["lmmcp.status"]:
        # perfect_foresight_solver_core.m: stack_solve_algo=7 with solve_algo=10 (LMMCP) solves the stacked problem as the
        # lmmcp option does; with solve_algo=11 Dynare runs the PATH solver (mcppath)
        if o["solve_algo"] == 11:
            raise NotImplementedError("stack_solve_algo=7 with solve_algo=11 (the PATH solver, mcppath) is not implemented; "
                                      "solve_algo=10 (lmmcp) is")
        o["lmmcp.status"] = True
    excl = o["simul.homotopy_exclude_varexo"]
    if isinstance(excl, dict):
        excl = excl.get("symbol_list", [])
    o["simul.homotopy_exclude_varexo"] = [excl] if isinstance(excl, str) else list(excl or [])
    from . import bytecode as _bc
    o["_bytecode"] = _bc.uses_bytecode(model)
    if o["dynatol.f"] is None:
        o["dynatol.f"] = DEFAULT_TOLF                                   # Dynare's default, with or without bytecode
    o["dynatol.f"], o["dynatol.x"], o["simul.maxit"] = float(o["dynatol.f"]), float(o["dynatol.x"]), int(o["simul.maxit"])
    for k in ("simul.homotopy_initial_step_size", "simul.homotopy_min_step_size", "simul.homotopy_max_completion_share"):
        o[k] = float(o[k])
    m = o["simul.homotopy_marginal_linearization_fallback"]
    o["simul.homotopy_marginal_linearization_fallback"] = 0.01 if m is True else float(m or 0.0)
    # stack_solve_algo: the values Dynare has (perfect_foresight_solver_core.m), the ones pydyn runs, and the refusals
    algo = int(o["stack_solve_algo"])
    if "stack_solve_algo" in given and not (algo == 7 and o["lmmcp.status"]):
        if not 0 <= algo <= 10:
            raise ValueError("stack_solve_algo must be between 0 and 10")
        if algo in (8, 9, 10) and not o["_bytecode"]:           # with bytecode: Dynare's own error ("bytecode is not compatible")
            raise NotImplementedError(
                f"stack_solve_algo={algo} selects " + {8: "the sparse direct solver ParU (SuiteSparse)", 9: "the sparse direct solver PARDISO",
                                                       10: "PARDISO with a CGS iteration after the first Newton step"}[algo] +
                ", an external library that pydyn does not provide (and that Dynare under Octave cannot run either). Mathematically it "
                "solves the same Newton steps as stack_solve_algo=0 (the sparse LU of the stacked Jacobian): rerun with stack_solve_algo=0")
    if o["simul.preconditioner"] not in ("first_iter_lu", "block_diagonal_lu", "incomplete_lu"):
        raise ValueError(f"unknown simul.preconditioner '{o['simul.preconditioner']}'")
    for st, src in zip(names, (setup, solver)):
        notes = [f"{k} ({_NOTES[k]})" for k in src if k in _NOTES and not o["_bytecode"]]
        other = sorted(k for k in src if k not in _DEFAULTS and k not in _NOTES and k not in _opt.COSMETIC
                       and k != "stack_solve_algo")
        if notes or other:
            _opt.warn_once(model, f"perfect_foresight does not act on these {st} options from the .mod file: "
                                  + "; ".join(notes + other), stacklevel=4)
    return o


def _statement_options(model, name):
    """Options of the last statement ``name`` of the .mod file (in the results mode, ``pydyn.results``: the
    options of options_ that the live workspace holds, in ``model._live_statement_options``)."""
    live = getattr(model, "_live_statement_options", None)
    if live is not None:
        return dict(live.get(name, {}))
    out = {}
    for st in model.statements:
        if st.get("statementName") == name:
            out = st.get("options", {}) or {}
    return dict(out)


def _check_homotopy_options(o):
    """Argument checks of perfect_foresight_solver.m."""
    init, mn, mx = (o["simul.homotopy_initial_step_size"], o["simul.homotopy_min_step_size"],
                    o["simul.homotopy_max_completion_share"])
    lin, marg = o["simul.homotopy_linearization_fallback"], o["simul.homotopy_marginal_linearization_fallback"]
    if o["no_homotopy"] and (init != 1 or mx != 1 or lin or marg != 0):
        raise ValueError("the no_homotopy option is incompatible with homotopy_initial_step_size, "
                         "homotopy_max_completion_share, homotopy_linearization_fallback and "
                         "homotopy_marginal_linearization_fallback")
    for nm, v in (("homotopy_initial_step_size", init), ("homotopy_min_step_size", mn),
                  ("homotopy_max_completion_share", mx), ("homotopy_marginal_linearization_fallback", marg)):
        if not 0 <= v <= 1:
            raise ValueError(f"{nm} must be in the [0,1] interval")
    if init < mn:
        raise ValueError("homotopy_initial_step_size must be greater than or equal to homotopy_min_step_size")
    if lin and marg > 0:
        raise ValueError("homotopy_linearization_fallback and homotopy_marginal_linearization_fallback "
                         "cannot be used together")
    if mx < 1 and not lin and marg == 0:
        raise ValueError("homotopy_max_completion_share is less than 1, so homotopy_linearization_fallback or "
                         "homotopy_marginal_linearization_fallback must also be given")


# ----------------------------------------------------------------------------------- setup
class _Workspace:
    """What Dynare holds when perfect_foresight_setup runs (oo_ and M_ fields used by it)."""

    def __init__(self, model, params):
        n, nx = model.n_endo, model.n_exo
        self.params = np.array(model.params if params is None else params, float)
        self.ss, self.xss = np.zeros(n), np.zeros(nx)          # oo_.steady_state, oo_.exo_steady_state
        self.ss0 = self.xss0 = None                            # oo_.initial_(exo_)steady_state
        self.det_shocks = []            # (exo index, first period, last period, value, type)
        self.learnt_shocks = []         # dicts: learnt_in, exo, p1, p2, type, value
        self.learnt_endval = []         # dicts: learnt_in, exo, type, value
        self.endo_histval = self.exo_histval = None
        self.controlled = []            # M_.perfect_foresight_controlled_paths: dicts exogenize_id, endogenize_id,
                                        # periods (1-based), value, learnt_in
        self.initval_series = None      # oo_.initval_series (initval_file, perfect_foresight_setup(datafile=...))
        self.initval_periods = None     # options_.periods set by initval_file
        self.dirty = True               # values set by initval/endval since the last steady
        self.pfwee = False
        self.has_setup = False


def _is_setup(st):
    return st.get("statementName") in ("perfect_foresight_setup", "perfect_foresight_with_expectation_errors_setup")


def _number(model, expr):
    try:
        return float(model.eval_expr(expr))
    except Exception:  # noqa: BLE001 - MATLAB matrices, workspace functions: the interpreter knows them
        return float(model._value(expr))


def _period(v, what):
    """A period: an int, or a pydyn.dates.Date converted later (``_undate``, with first_simulation_period)."""
    if isinstance(v, (int, np.integer)) or (isinstance(v, str) and re.fullmatch(r"\s*-?\d+\s*", v)):
        return int(v)
    if _dates.is_date_value(v):
        return _dates.Date.parse(v[0] if isinstance(v, (list, tuple)) else v)
    raise NotImplementedError(f"{what} given as an expression that is neither an integer nor a date ({v!r})")


def _shock_period(v):
    """A period of a shocks/mshocks block: an int, or a pydyn.dates.Date converted later (``_undate``)."""
    return _period(v, "period")


def simulation_periods(o):
    """get_simulation_periods.m: ``(periods, first_simulation_period, last_simulation_period)`` from the
    options ``periods``, ``simul.first_simulation_period`` and ``simul.last_simulation_period`` (dates or
    None)."""
    first, last = o.get("simul.first_simulation_period"), o.get("simul.last_simulation_period")
    first = None if first in (None, "", []) else _dates.Date.parse(first[0] if isinstance(first, list) else first)
    last = None if last in (None, "", []) else _dates.Date.parse(last[0] if isinstance(last, list) else last)
    periods = o.get("periods")
    if periods is not None and int(periods) > 0:
        periods = int(periods)
        if first is not None and last is not None:
            if periods != last - first + 1:
                raise ValueError("Options first_simulation_period, last_simulation_period and periods are inconsistent")
        elif first is not None:
            last = first + periods - 1
        elif last is not None:
            first = last - periods + 1
    else:
        if first is None or last is None:
            if first is None and last is None:
                return None, None, None
            raise ValueError("Options first_simulation_period and last_simulation_period must be set when periods is "
                             "not provided")
        periods = last - first + 1
    return periods, first, last


def _undate(ws, first, last):
    """Dated periods (make_ex_.m, controlled_paths_by_period.m, perfect_foresight_with_expectation_errors_setup.m):
    period index = date - first_simulation_period + 1.  Covers the periods of shocks/mshocks, the learnt_in values and
    periods of learnt shocks, endval(learnt_in=...) and perfect_foresight_controlled_paths."""
    def conv(p, what):
        if not isinstance(p, _dates.Date):
            return p
        if first is None:
            raise PerfectForesightError(f"{what} is specified using a date but neither first_simulation_period nor "
                                        "last_simulation_period option was passed")
        try:
            return p - first + 1
        except _dates.DateError as exc:
            raise PerfectForesightError(str(exc)) from None
    for d in ws.learnt_endval:
        d["learnt_in"] = conv(d["learnt_in"], "learnt_in")
    for d in ws.learnt_shocks:
        d["learnt_in"] = conv(d["learnt_in"], "learnt_in")
        d["p1"], d["p2"] = conv(d["p1"], "a period"), conv(d["p2"], "a period")
    for c in ws.controlled:
        c["learnt_in"] = conv(c["learnt_in"], "learnt_in")
        if c.get("dated") is not None:
            p1, p2 = (conv(p, "a period of perfect_foresight_controlled_paths") for p in c.pop("dated"))
            c["periods"] = list(range(p1, p2 + 1))
    out = []
    for j, p1, p2, val, typ in ws.det_shocks:
        if isinstance(p1, _dates.Date) or isinstance(p2, _dates.Date):
            if last is None:
                raise PerfectForesightError("PERFECT_FORESIGHT_SETUP: temporary shocks are specified using dates but "
                                            "neither first_simulation_period nor last_simulation_period option was passed")
            p1, p2 = (p - first + 1 if isinstance(p, _dates.Date) else p for p in (p1, p2))
            if p1 <= 0:
                raise PerfectForesightError("make_ex_: some shocks are set at a date before the first simulation period")
        out.append((j, p1, p2, val, typ))
    ws.det_shocks = out


def steady_command_algo(model):
    """The solve_algo Dynare uses for a ``steady`` command of the file: the one given to ``steady``,
    else Dynare's default 4 (pydyn runs its port of that algorithm, so that a numerical steady
    state stops where Dynare's does)."""
    algo = model.options.get("steady", {}).get("solve_algo")
    return DYNARE_SOLVE_ALGO if algo is None else int(algo)


def _replay(model, params=None, steady=None, extra_learnt_shocks=(), extra_learnt_endval=(), upto=None, live=None):
    """Replay the statements of the .mod file up to the last perfect_foresight_setup.

    ``upto`` (the results mode, ``pydyn.results``): only the statements up to that index are replayed, and
    ``live`` (a dict with ``ss``, ``xss``, ``ss0``, ``xss0``: the contents of oo_.steady_state,
    oo_.exo_steady_state, oo_.initial_steady_state, oo_.initial_exo_steady_state when the command runs, and of
    M_.det_shocks, M_.learnt_shocks, M_.learnt_endval, M_.endo_histval, M_.exo_histval) replaces
    the steady states, shocks and initial values the replay would compute: the steady-state commands of the file are not replayed."""
    if getattr(model, "n_exo_det", 0):
        raise NotImplementedError("perfect foresight with varexo_det variables is not supported; declare them "
                                  "with varexo (in a perfect foresight model they behave like any exogenous variable)")
    sts = model.statements
    idx = [i for i, st in enumerate(sts) if _is_setup(st) and (upto is None or i <= upto)]
    last = idx[-1] if idx else (len(sts) - 1 if upto is None else upto)
    ws = _Workspace(model, params)
    ws.has_setup = bool(idx)
    force = (not idx) if steady is None else bool(steady)
    if live is not None:
        steady, force = False, False
    never = steady is False
    ie, ix = model._ie, model._ix
    stored_values = getattr(model, "_stmt_values", {})
    events = {}
    for k, what, values in getattr(model, "_oo_events", []):
        events.setdefault(k, []).append((what, values))

    def run_steady(command=False):
        """A ``steady`` command of the file runs Dynare's algorithm (pydyn's port), so that a numerical
        steady state stops where Dynare's does; a steady state pydyn adds (``steady=True``, files
        without perfect_foresight_setup) uses pydyn's own search, polished to 1e-14."""
        with np.errstate(all="ignore"):
            guess = fill_auxiliary(model, ws.ss, ws.xss, ws.params)
        ws.ss, ws.params = steady_state(model, ws.params, guess=guess, exo=ws.xss,
                                        solve_algo=steady_command_algo(model) if command else None)
        ws.dirty = False

    def set_values(st):
        stored = stored_values.get(id(st), {})
        for d in st.get("vals", []):
            name = d["name"]
            # the values Dynare holds after the block, as computed by the model loader (the
            # expressions may refer to MATLAB variables and to oo_ at that point of the file)
            val = float(stored[name]) if name in stored else _number(model, d["value"])
            if name in ie:
                ws.ss[ie[name]] = val
            elif name in ix:
                ws.xss[ix[name]] = val
        # the driver the preprocessor writes sets the auxiliary variables right after the block
        with np.errstate(all="ignore"):
            ws.ss = fill_auxiliary(model, ws.ss, ws.xss, ws.params)
        ws.dirty = True

    def apply_events(k):
        for what, values in events.get(k, ()):
            if what == "unknown":
                unknown.append(values)
                continue
            unknown.clear()
            names, vec = (model.endo_names, ws.ss) if what == "steady_state" else (model.exo_names, ws.xss)
            for i, name in enumerate(names):
                vec[i] = values[name]
            ws.dirty = True

    # the parameters as they stood at each statement (the caller's own changes of model.params, or params=, hold throughout)
    calib = getattr(model, "_calibration_at", {}) if params is None and live is None and model._loaded_params is not None else {}
    if calib:
        by_user = ~((model.params == model._loaded_params) | (np.isnan(model.params) & np.isnan(model._loaded_params)))
        known = [calib[id(st)][0] for st in sts if id(st) in calib]
        last_p = np.where(by_user, model.params, known[0]) if known else ws.params
        ws.params = last_p.copy()

    def calibrate(st):
        nonlocal last_p
        if id(st) not in calib:
            return None
        p, exo = calib[id(st)]
        p = np.where(by_user, model.params, p)
        moved = ~((p == last_p) | (np.isnan(p) & np.isnan(last_p)))
        if moved.any():
            ws.params = np.where(moved, p, ws.params)
            last_p = p
        return exo

    unknown = []
    from_file = False                               # a histval_file block has run
    apply_events(-1)
    for i, st in enumerate(sts[:last + 1]):
        moved_exo = calibrate(st) if calib else None
        kind = st.get("statementName")
        if unknown and kind in ("initval", "endval", "steady", "histval", "perfect_foresight_setup",
                                "perfect_foresight_with_expectation_errors_setup", "shocks", "mshocks"):
            raise NotImplementedError(f"the {kind} statement follows MATLAB code that changed oo_.steady_state in a way "
                                      f"pydyn cannot reproduce ({unknown[-1]})")
        if kind == "initval":
            set_values(st)
        elif kind == "endval" and "learnt_in" in st:
            known = stored_values.get(id(st), {}).get("learnt")          # evaluated where the block stands
            for k, d in enumerate(st.get("vals", [])):
                ws.learnt_endval.append(dict(learnt_in=_period(st["learnt_in"], "learnt_in"), exo=ix[d["name"]],
                                             type=d.get("type", "level"),
                                             value=known[k] if known is not None else _number(model, d["value"])))
        elif kind == "endval":
            if force and ws.dirty and ws.ss0 is None:
                run_steady()
            if ws.ss0 is None:
                ws.ss0, ws.xss0 = ws.ss.copy(), ws.xss.copy()
            set_values(st)
        elif kind == "load_params_and_steady_state":
            stored = stored_values.get(id(st), {})
            for d in st.get("values", []):
                if d["name"] in ie and d["name"] in stored:
                    ws.ss[ie[d["name"]]] = stored[d["name"]]
                elif d["name"] in ix and d["name"] in stored:
                    ws.xss[ix[d["name"]]] = stored[d["name"]]
            ws.dirty = True
        elif kind == "steady" and not never:
            for name, x in (moved_exo or {}).items():
                ws.xss[ix[name]] = x
            run_steady(command=True)
        elif kind == "histval":
            if live is None or "endo_histval" not in live:                    # else M_.endo_histval is read below
                _histval(model, ws, st, stored_values.get(id(st), {}))
        elif kind in ("shocks", "mshocks") and "learnt_in" in st:
            lin = _period(st["learnt_in"], "learnt_in")
            if st.get("overwrite"):
                ws.learnt_shocks = [d for d in ws.learnt_shocks if d["learnt_in"] != lin]
            known = stored_values.get(id(st), {}).get("learnt")
            known = iter(known) if known is not None else None
            for d in st.get("learnt_shocks", []):
                for v in d["values"]:
                    ws.learnt_shocks.append(dict(learnt_in=lin, exo=ix[d["var"]], p1=_period(v["period1"], "period"),
                                                 p2=_period(v["period2"], "period"), type=v.get("type", "level"),
                                                 value=next(known) if known is not None else _number(model, v["value"])))
        elif kind in ("shocks", "mshocks") and not st.get("surprise"):
            if st.get("overwrite"):
                ws.det_shocks = []
            typ = "level" if kind == "shocks" else ("multiply_initial_steady_state" if st.get("relative_to_initval")
                                                    else "multiply_steady_state")
            stored = stored_values.get(id(st), {})
            for d in st.get("deterministic_shocks", []):
                if d["var"] not in ix:
                    raise NotImplementedError(f"shock on {d['var']}: deterministic exogenous variables are not supported")
                known = stored.get(d["var"], [])
                for k, v in enumerate(d["values"]):
                    p1, p2 = _shock_period(v["period1"]), _shock_period(v["period2"])
                    val = known[k] if k < len(known) else _number(model, v["value"])
                    ws.det_shocks.append((ix[d["var"]], p1, p2, val, typ))
        elif kind == "initval_file":
            ws.initval_series, ws.initval_periods = histvalf_initvalf(model, "INITVAL", st.get("options", {}), st.get("_series"))
        elif kind == "histval_file":
            from_file = True
            _histvalf(model, ws, st.get("options", {}), st.get("_series"))
        elif kind == "perfect_foresight_controlled_paths":
            stored = stored_values.get(id(st), {})
            lin = _period(st.get("learnt_in", 1), "learnt_in")
            if st.get("overwrite"):
                ws.controlled = [c for c in ws.controlled if c["learnt_in"] != lin]
            for i, path in enumerate(st.get("paths", [])):
                if path["exogenize"] not in ie or path["endogenize"] not in ix:
                    raise ValueError(f"perfect_foresight_controlled_paths: {path['exogenize']} must be endogenous and "
                                     f"{path['endogenize']} exogenous")
                for k, v in enumerate(path["values"]):
                    p1, p2 = _period(v["period1"], "period"), _period(v["period2"], "period")
                    val = stored[(i, k)] if (i, k) in stored else _number(model, v["value"])
                    dated = isinstance(p1, _dates.Date) or isinstance(p2, _dates.Date)
                    ws.controlled.append(dict(exogenize_id=ie[path["exogenize"]], endogenize_id=ix[path["endogenize"]],
                                              periods=None if dated else list(range(p1, p2 + 1)), value=val, learnt_in=lin,
                                              dated=(p1, p2) if dated else None))
        elif kind == "shock_paths" and live is not None and not st.get("controlled_paths"):
            pass              # pydyn.dynare() runs the block itself (results_sp.py: the functions the preprocessor writes)
        elif kind == "smoother2histval" and live is not None:
            pass              # it has written M_.endo_histval
        elif kind in ("shock_paths", "smoother2histval"):
            raise NotImplementedError(f"{kind} is not implemented in pydyn.perfect_foresight")
        elif _is_setup(st):
            ws.pfwee = kind != "perfect_foresight_setup"
            datafile = (st.get("options") or {}).get("datafile")
            if datafile and not ws.pfwee:
                # perfect_foresight_setup(datafile=...) is initval_file(datafile=...) followed by the setup
                ws.initval_series, ws.initval_periods = histvalf_initvalf(model, "INITVAL", {"datafile": datafile})
        if i < last:
            apply_events(i)
    if calib:                                       # up to the command that solves the model
        for st in sts[last + 1:]:
            if not st.get("statementName", "").startswith("perfect_foresight"):
                continue
            calibrate(st)
            break
        else:
            if not idx:
                ws.params = np.where(by_user | (model._loaded_params != last_p), model.params, ws.params)
    if force and ws.dirty:
        run_steady()
    if live is not None:
        ws.ss, ws.xss = np.array(live["ss"], float), np.array(live["xss"], float)
        ws.ss0 = None if live.get("ss0") is None else np.array(live["ss0"], float)
        ws.xss0 = None if live.get("xss0") is None else np.array(live["xss0"], float)
        ws.dirty = False
        for k in ("det_shocks", "learnt_shocks", "learnt_endval"):              # what M_ holds now
            if k in live:
                setattr(ws, k, list(live[k]))
        if live.get("endo_histval") is not None:
            ws.endo_histval = live["endo_histval"]
            ws.exo_histval = live["exo_histval"] if live.get("exo_histval") is not None else ws.xss.copy()
        elif "endo_histval" in live and not from_file:
            ws.endo_histval = ws.exo_histval = None
    for d in extra_learnt_shocks:
        d = dict(d)
        p = d.pop("periods", None)
        if p is not None:
            d["p1"], d["p2"] = (p, p) if np.isscalar(p) else (p[0], p[-1])
        d["exo"] = ix[d.pop("var")] if "var" in d else d["exo"]
        d.setdefault("type", "level")
        ws.learnt_shocks.append(d)
    for d in extra_learnt_endval:
        d = dict(d)
        d["exo"] = ix[d.pop("var")] if "var" in d else d["exo"]
        d.setdefault("type", "level")
        ws.learnt_endval.append(d)
    return ws


_SIMPLE_AUX = re.compile(r"\s*([A-Za-z_]\w*)\s*(?:\(\s*(-?\d+)\s*\))?\s*")


def _histval(model, ws, st, stored=None):
    """M_.endo_histval and M_.exo_histval as the histval block and dynamic_set_auxiliary_series
    build them. Variables the block does not mention are 0 in period 0 (not their steady state)."""
    info = model.info
    L = int(info.get("orig_maximum_lag_with_diffs_expanded", info.get("orig_maximum_lag", 1)))
    if info["maximum_lag"] == 0:
        return                                    # M_.endo_histval has no column: ignored by Dynare
    if L < 1:
        return
    # the dseries also has a column of zeros for each Lagrange multiplier of a Ramsey model
    mults = [model.endo_names[a["endo_index"] - 1] for a in model.raw.get("aux_vars", []) if a.get("type") == 6]
    series = {v: np.zeros(L) for v in model.orig_endo_names + mults + model.exo_names}      # dates -L+1 .. 0
    for d in st.get("vals", []):
        lag = int(d["lag"])
        if not -L < lag <= 0:
            raise ValueError(f"histval: {d['name']}({lag}) is outside the lags of the model")
        if d["name"] in series:
            key = (d["name"], lag)
            series[d["name"]][L - 1 + lag] = stored[key] if stored and key in stored else _number(model, d["value"])
    defs = {eq.get("lhs"): eq.get("rhs") for eq in model.raw.get("model", []) if isinstance(eq, dict)}
    for a in model.raw.get("aux_vars", []):
        name = model.endo_names[a["endo_index"] - 1]
        if a.get("type") == 6:
            continue
        mo = _SIMPLE_AUX.fullmatch(str(defs.get(name, "")))
        if a.get("type") not in (0, 1, 2, 3) or mo is None or mo.group(1) not in series:
            from .backward import histval_matrices          # log(), diff(), expectation ...: from the equations of the model
            values = {(d["name"], int(d["lag"])): (stored or {}).get((d["name"], int(d["lag"])), None) for d in st.get("vals", [])}
            values = {k: series[k[0]][L - 1 + k[1]] if v is None else v for k, v in values.items() if k[0] in series}
            h, x = histval_matrices(model, values, model.params, np.zeros(model.n_endo))
            ws.endo_histval, ws.exo_histval = h[:, -1], x[:, -1]
            return
        src, shift = series[mo.group(1)], int(mo.group(2) or 0)
        out = np.full(L, np.nan)
        for t in range(L):
            if 0 <= t + shift < L:
                out[t] = src[t + shift]
        series[name] = out
    h = np.array([series[v][-1] for v in model.endo_names])
    ws.endo_histval = np.where(np.isnan(h), 0.0, h)
    ws.exo_histval = np.array([series[v][-1] for v in model.exo_names])


# ----------------------------------------------------------------------------------- initval_file, histval_file
def _read_datafile(model, name):
    """The variables of a data file, as dseries reads them: ``.m`` (a script defining the series as
    vectors, run by pydyn.matlab), ``.mat`` (vectors), ``.csv`` (a header line with the names; a first
    column without a name, or named date/period/time, holds the dates and is dropped). Without an
    extension Dynare tries .m, .mat, .xls, .xlsx in that order. Excel files are not read."""
    from pathlib import Path
    base = model.json_dir.parents[2]
    path = Path(str(name).strip("'\""))
    if not path.is_absolute():
        path = base / path
    if not path.suffix:
        for ext in (".m", ".mat", ".xls", ".xlsx"):
            if path.with_suffix(ext).is_file():
                path = path.with_suffix(ext)
                break
        else:
            raise FileNotFoundError(f"datafile {name}: none of {path.name}.{{m,mat,xls,xlsx}} exists")
    ext = path.suffix.lower()
    out = {}
    if ext == ".mat":
        from scipy.io import loadmat
        try:
            data = loadmat(str(path), squeeze_me=False)
        except (ValueError, TypeError, NotImplementedError) as exc:
            raise ValueError(f"datafile {path.name} is not a MAT-file scipy can read (MATLAB v4-v7; not v7.3 nor "
                             f"Octave's text format): {exc}") from None
        if "DATA__" in data and "NAMES__" in data:                 # a dseries saved by dseries.save (smoother2histval's outfile)
            names = [str(np.ravel(x)[0]) if isinstance(x, np.ndarray) and x.size else str(x) for x in np.ravel(data["NAMES__"])]
            arr = np.atleast_2d(np.asarray(data["DATA__"], float))
            if arr.shape[1] != len(names):
                raise ValueError(f"datafile {path.name}: DATA__ has {arr.shape[1]} columns for {len(names)} names")
            return {n: arr[:, i].copy() for i, n in enumerate(names)}
        for k, v in data.items():
            if k.startswith("__") or k.endswith("__") or not isinstance(v, np.ndarray) or v.dtype.kind not in "fiub":
                continue
            if v.ndim == 2 and min(v.shape) == 1:
                out[k] = np.asarray(v, float).ravel()
    elif ext == ".m":
        from . import matlab
        ws = matlab.run(path.read_text(errors="replace"), directory=path.parent)
        for k, v in ws.items():
            if isinstance(v, (np.ndarray, float, np.floating)):
                a = np.asarray(v)
                if a.dtype.kind in "fiub" and (a.ndim < 2 or min(a.shape) == 1):
                    out[k] = np.asarray(a, float).ravel()
    elif ext == ".csv":
        import csv
        with open(path, newline="") as fh:
            rows = [r for r in csv.reader(fh) if r and any(c.strip() for c in r)]
        head = [c.strip() for c in rows[0]]
        first_is_date = head[0] == "" or re.fullmatch(r"(?i)dates?|periods?|time", head[0]) is not None
        for j in (range(1, len(head)) if first_is_date else range(len(head))):
            out[head[j]] = np.array([float(r[j]) if j < len(r) and r[j].strip() not in ("", "NaN", "nan") else np.nan
                                     for r in rows[1:]])
    else:
        raise NotImplementedError(f"datafile {path.name}: {ext} files are not read by pydyn (use .m, .mat or .csv)")
    lengths = {len(v) for v in out.values()}
    if len(lengths) > 1:
        raise ValueError(f"datafile {path.name}: the series have different lengths {sorted(lengths)}")
    return out


def _aux_series(model, series, nobs):
    """dynamic_set_auxiliary_series: the auxiliary variables for leads and lags, computed from the
    series of the variables they stand for (NaN where the shift leaves the sample)."""
    defs = {eq.get("lhs"): eq.get("rhs") for eq in model.raw.get("model", []) if isinstance(eq, dict)}
    for a in model.raw.get("aux_vars", []):
        name = model.endo_names[a["endo_index"] - 1]
        if a.get("type") == 6:
            continue
        mo = _SIMPLE_AUX.fullmatch(str(defs.get(name, "")))
        if a.get("type") not in (0, 1, 2, 3) or mo is None or mo.group(1) not in series:
            from .backward import aux_series                # log(), diff(), expectation ...: from the equations of the model
            Y = np.array([series.get(v, np.full(nobs, np.nan)) for v in model.endo_names])
            X = np.array([series[v] for v in model.exo_names]).reshape(model.n_exo, nobs).T
            Y = aux_series(model, Y, X, model.params, np.zeros(model.n_endo))
            series.update(zip(model.endo_names, Y))
            return series
        src, shift = series[mo.group(1)], int(mo.group(2) or 0)
        out = np.full(nobs, np.nan)
        for t in range(nobs):
            if 0 <= t + shift < nobs:
                out[t] = src[t + shift]
        series[name] = out
    return series


def _int_option(v, what):
    if isinstance(v, (list, tuple)) and len(v) == 1:
        v = v[0]
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer()):
        return int(v)
    if isinstance(v, str) and re.fullmatch(r"\s*\d+\s*", v):
        return int(v)
    raise NotImplementedError(f"{what} given as a date ({v!r}): dates are not supported")


def _given(options, key):
    v = options.get(key)
    return v is not None and not (isinstance(v, (list, tuple)) and len(v) == 0)


def histvalf_initvalf(model, caller, options, series=None):
    s, p, _ = _histvalf_initvalf(model, caller, options, series)
    return s, p


def _histvalf_initvalf(model, caller, options, series=None):
    """matlab/histvalf_initvalf.m: the series of an initval_file / histval_file statement (or of
    perfect_foresight_setup(datafile=...)), with the auxiliary variables, restricted to
    first_obs..last_obs; returns ``(series, p)``, ``p`` being the number of simulation periods it
    implies. ``caller`` is "INITVAL" or "HISTVAL". Observations are numbered from 1 as in Dynare;
    options given as dates are refused."""
    options = dict(options or {})
    if series is None:
        if "series" in options:
            raise NotImplementedError(f"{caller.lower()}_file(series=...) reads a dseries object of the MATLAB workspace, "
                                      "which pydyn does not have: pass the data as a Python dict instead (pydyn.dynare() "
                                      "binds the dseries of the .mod file's workspace itself)")
        datafile = options.get("datafile") or options.get("filename")
        if not datafile:
            raise ValueError(f"{caller.lower()}_file: no datafile")
        series = _read_datafile(model, datafile)
    else:
        series = {k: np.asarray(v, float).ravel() for k, v in dict(series).items()}
    missing = [v for v in model.orig_endo_names + model.exo_names if v not in series]
    if missing:
        raise ValueError(f"{caller}_FILE: some variables are missing: {missing}")
    nobs0 = len(series[(model.orig_endo_names + model.exo_names)[0]])
    series = _aux_series(model, dict(series), nobs0)
    info = model.info
    L, F = int(info.get("orig_maximum_lag", 1)), int(info.get("orig_maximum_lead", 1))
    nobs = _int_option(options["nobs"], "nobs") if _given(options, "nobs") else 0
    if nobs and caller == "HISTVAL":
        raise ValueError("the nobs option does not make sense with histval_file")
    first_present = False
    if _given(options, "first_obs"):
        first = _int_option(options["first_obs"], "first_obs")
        if first < 1:
            raise ValueError(f"{caller}_FILE: first_obs must be a positive number")
        if first > nobs0:
            raise ValueError(f"{caller}_FILE: first_obs = {first} is larger than the number of observations in the "
                             f"data file ({nobs0})")
        if _given(options, "first_simulation_period") and \
                first != _int_option(options["first_simulation_period"], "first_simulation_period") - L:
            raise ValueError(f"{caller}_FILE: first_obs and first_simulation_period are inconsistent with a maximum "
                             f"lag of {L} periods")
        first_present = True
    else:
        first = 1
    if not first_present and _given(options, "first_simulation_period"):
        fsp = _int_option(options["first_simulation_period"], "first_simulation_period")
        if fsp < L:
            raise ValueError(f"{caller}_FILE: first_simulation_period = {fsp} must be larger than the maximum lag ({L})")
        if fsp > nobs0:
            raise ValueError(f"{caller}_FILE: first_simulation_period is larger than the number of observations ({nobs0})")
        first, first_present = fsp - L, True
    if _given(options, "last_obs"):
        last = _int_option(options["last_obs"], "last_obs")
        if last > nobs0:
            raise ValueError(f"{caller}_FILE: last_obs = {last} is larger than the number of observations in the "
                             f"dataset ({nobs0})")
        if first_present:
            if nobs > 0 and last != first + nobs - 1:
                raise ValueError(f"{caller}_FILE: FIRST_OBS, LAST_OBS and NOBS contain inconsistent information. "
                                 "Use only two of these options.")
            if caller == "HISTVAL" and last != first + L - 1:
                raise ValueError(f"{caller}_FILE: the number of observations given by FIRST_OBS and LAST_OBS differs from "
                                 f"the maximum number of lags in the model ({L}).")
        elif nobs > 0:
            first = last - nobs + 1
        elif caller == "HISTVAL":
            first = last - L + 1
            if first < 1:
                raise ValueError("HISTVAL_FILE: the number of observations in the file before LAST_OBS is less than the "
                                 f"maximum number of lags in the model ({L}).")
    elif nobs > 0:
        last = first + nobs - 1
    elif caller == "HISTVAL":
        last = first + L - 1
        if last > nobs0:
            raise ValueError("HISTVAL_FILE: the number of observations in the file after FIRST_OBS is less than the "
                             f"maximum number of lags in the model ({L}).")
    else:
        last = nobs0
    if _given(options, "last_simulation_period"):
        if caller == "HISTVAL":
            raise ValueError("last_simulation_period does not make sense with histval_file")
        lsp = _int_option(options["last_simulation_period"], "last_simulation_period")
        if lsp <= last - F:
            last = lsp + F
        else:
            raise ValueError(f"{caller}_FILE: LAST_SIMULATION_PERIOD is too large compared to the available data.")
        p = lsp - (first + L) + 1
    else:
        p = (last - F) - (first + L) + 1
    if not 1 <= first <= last <= nobs0:
        raise ValueError(f"{caller}_FILE: observations {first} to {last} are outside the data (1 to {nobs0})")
    return {k: v[first - 1:last] for k, v in series.items()}, p, first


def _histvalf(model, ws, options, series=None):
    """matlab/histvalf.m: M_.endo_histval and M_.exo_histval from histval_file data."""
    s, _ = histvalf_initvalf(model, "HISTVAL", options, series)
    L = int(model.info.get("orig_maximum_lag", 1))
    if len(next(iter(s.values()))) != L:
        raise ValueError("histval_file: number of observations does not correspond to the number of lags in the model")
    if model.info["maximum_lag"] == 0:
        return
    # after the auxiliary variables the model has one lag: the last observation is period 0
    # NaN (as in Dynare) for the auxiliary leads of period 0, which the data do not determine and
    # the model does not use
    ws.endo_histval = np.array([s[v][-1] for v in model.endo_names], float)
    ws.exo_histval = np.array([s[v][-1] for v in model.exo_names], float)


def controlled_paths_by_period(model, ws, periods, info_period=None):
    """matlab/perfect-foresight-models/controlled_paths_by_period.m: for each simulation period the
    exogenized endogenous variables, the endogenized exogenous variables and the values (lists),
    or None without perfect_foresight_controlled_paths. ``info_period``: only the paths learnt by
    then (expectation errors)."""
    if not ws.controlled:
        return None
    out = [dict(exogenize_id=[], endogenize_id=[], values=[], learnt_in=[]) for _ in range(periods)]
    for c in ws.controlled:
        if info_period is not None and c["learnt_in"] > info_period:
            continue
        if info_period is not None and any(p < c["learnt_in"] for p in c["periods"]):
            raise ValueError(f"perfect_foresight_controlled_paths(learnt_in={c['learnt_in']}): the periods are "
                             "inconsistent with the learnt_in value")
        for p in c["periods"]:
            if not 1 <= p <= periods:
                raise PerfectForesightError(f"perfect_foresight_controlled_paths: period {p} is outside the simulation")
            d = out[p - 1]
            idx = [i for i in range(len(d["exogenize_id"])) if d["exogenize_id"][i] == c["exogenize_id"]
                   and d["endogenize_id"][i] == c["endogenize_id"] and d["learnt_in"][i] < c["learnt_in"]]
            if not idx:
                d["exogenize_id"].append(c["exogenize_id"])
                d["endogenize_id"].append(c["endogenize_id"])
                d["values"].append(c["value"])
                d["learnt_in"].append(c["learnt_in"])
            else:
                d["values"][idx[0]] = c["value"]
                d["learnt_in"][idx[0]] = c["learnt_in"]
    for p, d in enumerate(out, 1):
        for key, names, what in (("exogenize_id", model.endo_names, "exogenized"), ("endogenize_id", model.exo_names, "endogenized")):
            ids = d[key]
            dup = [i for i in ids if ids.count(i) > 1]
            if dup:
                raise PerfectForesightError(f"perfect_foresight_controlled_paths: variable {names[dup[0]]} is {what} two "
                                            f"times in period {p}")
    for j, p1, p2, _, _ in ws.det_shocks:
        for p in range(p1, p2 + 1):
            if 1 <= p <= periods and j in out[p - 1]["endogenize_id"]:
                raise PerfectForesightError(f"Exogenous variable {model.exo_names[j]} is present in both the shocks and "
                                            f"the perfect_foresight_controlled_paths in period {p}")
    return out


def _make_paths(model, ws, periods):
    """make_ex_.m and make_y_.m: oo_.exo_simul and oo_.endo_simul (one row per period)."""
    lag, lead = model.info["maximum_lag"], model.info["maximum_lead"]
    rows = lag + periods + lead
    if ws.endo_histval is not None and ws.ss0 is not None and ws.initval_series is None:
        raise PerfectForesightError("histval and endval cannot be used simultaneously")
    if ws.initval_series is not None:
        # make_y_.m / make_ex_.m with oo_.initval_series
        L = int(model.info.get("orig_maximum_lag", lag))
        sl = slice(L - lag, L + periods + lead)
        n_have = len(next(iter(ws.initval_series.values())))
        if n_have < L + periods + lead:
            raise PerfectForesightError(f"the initval_file data has {n_have} observations, {L + periods + lead} are needed "
                                        f"(maximum lag {L} + {periods} periods + maximum lead {lead})")
        y = np.array([ws.initval_series[v][sl] for v in model.endo_names]).T.reshape(rows, model.n_endo)
        x = np.array([ws.initval_series[v][sl] for v in model.exo_names]).T.reshape(rows, model.n_exo)
        if ws.endo_histval is not None and lag:
            if ws.ss0 is not None:
                raise PerfectForesightError("histval and endval cannot be used simultaneously")
            x[:lag] = ws.exo_histval
            y[:lag] = ws.endo_histval
    else:
        x = np.tile(ws.xss, (rows, 1))
        y = np.tile(ws.ss, (rows, 1))
        if ws.ss0 is not None:
            x[:lag] = ws.xss0
            y[:lag] = ws.ss0
        if ws.endo_histval is not None and lag:
            x[:lag] = ws.exo_histval
            y[:lag] = ws.endo_histval
    msg = [model.exo_names[j] for j, p1, p2, _, _ in ws.det_shocks if p2 > periods or p1 > periods]
    if msg:
        raise PerfectForesightError("a shock is dated after the end of the simulation: at least one expected value for "
                                    f"{', '.join(sorted(set(msg)))} has been declared after the terminal period")
    for j, p1, p2, val, typ in ws.det_shocks:
        k1, k2 = p1 + lag - 1, p2 + lag - 1                      # 0-based rows
        if k1 < 0:
            raise PerfectForesightError("the model does not have lags, so you cannot set values for period 0")
        if typ == "multiply_steady_state":
            val = ws.xss[j] * val
        elif typ == "multiply_initial_steady_state":
            if ws.xss0 is None:
                raise PerfectForesightError("option relative_to_initval of mshocks cannot be used without an endval block")
            val = ws.xss0[j] * val
        x[k1:k2 + 1, j] = val
    return y, x


def exo_path(model, periods):
    """Exogenous path from initval/endval/histval and the deterministic ``shocks``/``mshocks``
    blocks (levels), as ``perfect_foresight_setup`` builds ``oo_.exo_simul``. Dated shocks use the
    first_simulation_period of the perfect_foresight_setup statement."""
    ws = _replay(model, steady=False)
    so = _statement_options(model, "perfect_foresight_setup")
    _, first, last = simulation_periods({"periods": periods, "simul.first_simulation_period":
                                         so.get("simul.first_simulation_period"),
                                         "simul.last_simulation_period": so.get("simul.last_simulation_period")})
    _undate(ws, first, last)
    return _make_paths(model, ws, int(periods))[1]


# ----------------------------------------------------------------------------------- model functions
def _get_power_deriv_vec(x, p, k):
    """get_power_deriv for arrays (one element per period)."""
    dxp = x ** (p - k)
    q = p
    for _ in range(int(k)):                    # getPowerDeriv.m lowers the exponent one at a time (expr._get_power_deriv)
        dxp = dxp * q
        q = q - 1
    special = (np.abs(x) < 1e-12) & (p >= 0) & (k > p) & (np.abs(p - np.round(p)) < 1e-12)
    return np.where(special, 0.0, dxp) if np.any(special) else dxp


def _vector_functions(model):
    """The generated model functions bound to a numpy namespace that accepts one array per
    variable (inputs of shape (n, T)); None if they cannot be built."""
    fns = model.__dict__.get("_pf_vector_functions")
    if fns is None:
        try:
            ns = dict(NAMESPACE)
            ns["get_power_deriv"] = _get_power_deriv_vec
            ns.update(model.functions)
            ns["np"] = np
            model._bind_external(ns)
            exec(compile(model.source, f"<pydyn-vector:{model.json_dir}>", "exec"), ns)  # noqa: S102 - generated from the model
            fns = (ns["dynamic_resid"], ns["dynamic_jac"])
        except Exception:  # noqa: BLE001
            fns = False
        model.__dict__["_pf_vector_functions"] = fns
    return fns or None


class _Stacked:
    """Residuals and Jacobian of the stacked system F(y[t-1], y[t], y[t+1], x[t]) = 0, t = 1..T.

    ``eq_index`` reorders the equations within each period (complementarity problems)."""

    def __init__(self, model, params, ss, eq_index=None, stacked=None):
        self.model, self.params, self.ss = model, np.asarray(params, float), ss
        self.n = n = model.n_endo
        self.eq_index = None if eq_index is None else np.asarray(eq_index, np.intp)
        endo = model.jac_cols < 3 * n
        self.endo = endo
        self.er, self.ec = model.jac_rows[endo], model.jac_cols[endo]
        if self.eq_index is not None:
            pos = np.empty(n, np.intp)
            pos[self.eq_index] = np.arange(n)
            self.er = pos[self.er]
        self.mode = STACKED if stacked is None else stacked
        self.vector = _vector_functions(model) if self.mode == "vector" else None
        self._patterns = {}
        self.evaluations = 0
        self.lu = _slu.StackedLU(n)

    def _pattern(self, T):
        p = self._patterns.get(T)
        if p is None:
            n = self.n
            tt = np.arange(T)[:, None]
            gr, gc = tt * n + self.er[None, :], (tt - 1) * n + self.ec[None, :]
            keep = (gc >= 0) & (gc < T * n)
            pat = sparse.csc_matrix((np.arange(1, keep.sum() + 1, dtype=float), (gr[keep], gc[keep])), shape=(T * n, T * n))
            ok = pat.nnz == keep.sum()            # no duplicate entries: the data vector maps one to one
            perm = pat.data.astype(np.intp) - 1 if ok else None
            p = self._patterns[T] = (keep, pat.indices.copy(), pat.indptr.copy(), perm, gr[keep], gc[keep])
        return p

    def _values(self, full, X, jac):
        """(res (T, n), vals (T, nnz) or None): vectorised if possible, else one call per period."""
        m, T = self.model, full.shape[0] - 2
        ss = self.ss
        if self.vector is not None:
            try:
                yy = np.concatenate([full[:-2].T, full[1:-1].T, full[2:].T])
                out = []
                for fn in self.vector[:2 if jac else 1]:
                    vals = fn(yy, X.T, self.params, ss)
                    a = np.empty((T, len(vals)))
                    for i, v in enumerate(vals):
                        a[:, i] = v
                    out.append(a)
                return out[0], (out[1] if jac else None)
            except (ValueError, TypeError, IndexError):
                self.vector = None                # e.g. a function that does not accept arrays
        # period by period, the periods at once through the generated code's batch form (the same values bit for bit)
        yy = np.concatenate([full[:-2], full[1:-1], full[2:]], axis=1)
        with np.errstate(all="ignore"):
            res = m.dynamic_resid_batch(yy, X, self.params, ss)
            return res, (m.dynamic_jac_values_batch(yy, X, self.params, ss) if jac else None)

    def __call__(self, Y, y0, yT, X, jac=True):
        """``Y`` (T, n), ``X`` (T, n_exo). Returns (res of length T n, sparse Jacobian or None)."""
        T, n = Y.shape
        self.evaluations += 1
        full = np.vstack([y0[None, :], Y, yT[None, :]])
        with np.errstate(all="ignore"):
            res, vals = self._values(full, X, jac)
        if self.eq_index is not None:
            res = res[:, self.eq_index]
        if not jac:
            return res.ravel(), None
        return res.ravel(), self.assemble(vals, T)

    def part(self, j1, j2, Y, y0, yT, X):
        """The equations ``j1`` of the stacked system as a function of its unknowns ``j2`` (sorted positions, as many as equations), the others
        as in ``Y``: ``g(z)`` returns their residuals and Jacobian, from an evaluation of the periods of ``j1`` alone."""
        n, m = self.n, self.model
        t0, t1 = int(j1[0]) // n, int(j1[-1]) // n
        frame = np.concatenate([(y0 if t0 == 0 else Y[t0 - 1])[None, :], Y[t0:t1 + 1], (yT if t1 + 1 == len(Y) else Y[t1 + 1])[None, :]])
        flat, at = frame.reshape(-1), j2 - (t0 - 1) * n
        if at[0] < 0 or at[-1] >= flat.size:
            return None                                     # an unknown that these periods do not contain
        if len(j1) == 1:                                     # one equation of one period, in floats
            e = int(j1[0]) - t0 * n
            k = np.flatnonzero((self.er == e) & (self.ec == at[0]))
            if k.size != 1:
                return None
            e, k, x, c = e if self.eq_index is None else int(self.eq_index[e]), int(np.flatnonzero(self.endo)[k[0]]), X[t0], int(at[0])
            jac = np.empty((1, 1))

            def one(z):
                flat[c] = z[0]
                r = m.dynamic_resid(flat, x, self.params, self.ss)
                jac[0, 0] = m.dynamic_jac_values(flat, x, self.params, self.ss)[k]
                return np.array([r[e]]), jac
            return one
        T, N = t1 + 1 - t0, len(j1)
        rmap, cmap = np.full(T * n, -1), np.full(flat.size, -1)
        rmap[j1 - t0 * n], cmap[at] = np.arange(N), np.arange(N)
        tt = np.arange(T)[:, None]
        gr, gc = rmap[(tt * n + self.er[None, :]).ravel()], cmap[(tt * n + self.ec[None, :]).ravel()]
        keep = np.flatnonzero((gr >= 0) & (gc >= 0))
        order = keep[np.lexsort((gr[keep], gc[keep]))]
        if order.size > 1 and not ((np.diff(gc[order]) > 0) | (np.diff(gr[order]) > 0)).all():
            return None                                     # two entries at one place
        indices, indptr = gr[order].astype(np.int32), np.concatenate([[0], np.cumsum(np.bincount(gc[order], minlength=N))]).astype(np.int32)
        rows, Xt = j1 - t0 * n, X[t0:t1 + 1]
        per = np.bincount(at // n - 1, minlength=T) if at[0] >= n and at[-1] < (T + 1) * n else np.zeros(1)
        lu = _slu.StackedLU(int(per[0])) if per[0] and (per == per[0]).all() else None

        def g(z):
            flat[at] = z
            with np.errstate(all="ignore"):
                r, vals = self._values(frame, Xt, True)
            if self.eq_index is not None:
                r = r[:, self.eq_index]
            A = sparse.csc_matrix((vals[:, self.endo].ravel()[order], indices, indptr), shape=(N, N))
            A.has_canonical_format = True
            return r.ravel()[rows], (A if lu is None else lu.mark(A))
        return g

    def assemble(self, vals, T):
        """Stacked Jacobian from the structural non-zeros ``vals`` (T, nnz) of each period."""
        n = self.n
        keep, indices, indptr, perm, gr, gc = self._pattern(T)
        v = vals[:, self.endo]
        if perm is not None:
            return self.lu.mark(sparse.csc_matrix((v[keep][perm], indices, indptr), shape=(T * n, T * n)))
        return self.lu.mark(sparse.csc_matrix((v[keep], (gr, gc)), shape=(T * n, T * n)))


def _solve_peeled(A, b, check=True):
    """``A \\ b`` for a sparse square ``A`` after the elimination of the row singletons (an equation with one unknown left
    determines it; this cascades along an exogenous process or any recursive chain), then SuperLU on what remains.
    UMFPACK, behind Octave's ``\\``, removes singletons before it orders the matrix, so that a part of the problem that is
    trivially decoupled (the auxiliary variables Dynare adds for a lag or lead of an exogenous variable, a chain of equations
    that follow from the exogenous paths) does not change the arithmetic of the coupled part; SuperLU alone does, which
    made two formulations of the same model differ by rounding (rbc_det_stack_solve_algo_7_exo_lag/_exo_lead check them
    against rbc_det to 1e-30)."""
    n = A.shape[0]
    Ar = A.tocsr()
    Ar.sum_duplicates()
    Ar.eliminate_zeros()
    Ar.sort_indices()
    cnt = np.diff(Ar.indptr)
    if b.ndim != 1 or n < 2 or not (cnt == 1).any():
        return _checked_splu(A.tocsc(), check).solve(b)
    ip, ind, dat = Ar.indptr.tolist(), Ar.indices.tolist(), Ar.data.tolist()
    Ac = Ar.tocsc()
    cptr, crow = Ac.indptr.tolist(), Ac.indices.tolist()
    left = cnt.tolist()
    rdone = bytearray(n)
    cdone = bytearray(n)
    x = [0.0] * n
    bl = b.tolist()
    todo = [i for i in range(n) if left[i] == 1]
    peeled = 0
    while todo:
        i = todo.pop()
        if rdone[i] or left[i] != 1:
            continue
        acc, piv, jj = bl[i], 0.0, -1
        for k in range(ip[i], ip[i + 1]):
            c = ind[k]
            if cdone[c]:
                acc -= dat[k] * x[c]
            else:
                piv, jj = dat[k], c
        if jj < 0 or piv == 0.0:
            continue
        x[jj] = acc / piv
        rdone[i] = 1
        cdone[jj] = 1
        peeled += 1
        for k in range(cptr[jj], cptr[jj + 1]):
            r = crow[k]
            if not rdone[r]:
                left[r] -= 1
                if left[r] == 1:
                    todo.append(r)
    if peeled == 0:
        return _checked_splu(A.tocsc(), check).solve(b)
    xs = np.array(x)
    rem_r = np.flatnonzero(np.frombuffer(bytes(rdone), np.uint8) == 0)
    rem_c = np.flatnonzero(np.frombuffer(bytes(cdone), np.uint8) == 0)
    if rem_r.size != rem_c.size:
        return _checked_splu(A.tocsc(), check).solve(b)
    if rem_r.size:
        done_c = np.flatnonzero(np.frombuffer(bytes(cdone), np.uint8) == 1)
        rhs = b[rem_r] - Ar[rem_r][:, done_c] @ xs[done_c]
        xs[rem_c] = _checked_splu(Ar[rem_r][:, rem_c].tocsc(), check).solve(rhs)
    return xs


_SQRT_EPS = float(np.sqrt(np.finfo(float).eps))


def _checked_splu(A, check=True):
    """SuperLU's factors, or RuntimeError where the matrix is singular to machine precision by UMFPACK's measure (the ratio of the
    smallest to the largest pivot), as it is where SuperLU meets a zero pivot (the only test without ``check``)."""
    lu = splu(A, permc_spec=LU_ORDERING)
    if not check:
        return lu
    d = np.abs(lu.U.diagonal())
    if not d.min() / d.max() + 1.0 != 1.0:
        raise RuntimeError("matrix singular to machine precision")
    return lu


def _lu_solve(A, b, check=True):
    """A \\ b with a sparse LU factorisation (singletons first, as UMFPACK does: see _solve_peeled).  Where the matrix is singular
    Octave warns and goes on with a least-squares solution: so does _singular_solve. A matrix or right-hand side that is not finite
    is not handed to SuperLU (it corrupts the heap on NaN input).  The matrix of a stacked problem goes to :mod:`pydyn.stacked_lu`
    first, where another order of the elimination is allowed."""
    x = _slu.solve_marked(A, b, check)
    if x is not None:
        return x
    if not (np.all(np.isfinite(A.data)) and np.all(np.isfinite(b))):
        from . import reflapack
        x = None
        if reflapack.available():                              # the entries that Octave's solver leaves finite are used by lin_solve.m
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                x = reflapack.sparse_mldivide(A, np.asarray(b, float))
        return np.full(b.shape, np.nan) if x is None else x
    try:
        with np.errstate(all="ignore"):
            x = _solve_peeled(A, b, check)
        if np.all(np.isfinite(x)):
            return x
    except (RuntimeError, ValueError):
        pass
    return _singular_solve(A, b)


def _singular_solve(A, b):
    """Octave's ``A \\ b`` of a singular sparse matrix (dmsolve, with the libraries Octave uses), else pydyn's least-squares
    substitute (_backslash)."""
    from . import reflapack
    if reflapack.available():
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            x = reflapack.sparse_mldivide(A, np.asarray(b, float))
        if x is not None:
            return x
    return _backslash(A, b)


def _newton_solve(A, b, check=True):
    """``A \\ b`` of a Newton step of the stacked problem: in Octave mode Octave's own sparse solver (UMFPACK as Octave calls it, the band
    routines, see pydyn.reflapack.sparse_mldivide), which is bit for bit the ``A \\ b`` of ``sim1.m`` and of ``solve1.m`` (the stacked
    problem solved by stack_solve_algo=7 with solve_algo=1 is then the same iteration as stack_solve_algo=0); otherwise _lu_solve."""
    from . import reflapack
    if reflapack.exact():
        from .block_decomposed import _spsolve
        return _spsolve(A, b)
    return _lu_solve(A, b, check)


def _backslash(A, b):
    """Octave's ``A\\b`` for a square sparse matrix: an LU solve; Octave warns when the matrix is
    singular to machine precision and still returns a solution of a consistent system. pydyn then
    factorises A + delta I (delta = 1e-10 max|A|) and refines the solution against A (measured on the
    singular Jacobian of Dynare's Irreversible_investment test: the same solution as Octave's to 3e-15),
    falling back to a least-squares solve (LAPACK gelsy up to 6000 unknowns, LSQR above)."""
    A = sparse.csc_matrix(A)
    if not (np.all(np.isfinite(A.data)) and np.all(np.isfinite(b))):
        return np.full(np.shape(b), np.nan)
    try:
        with np.errstate(all="ignore"):
            x = _checked_splu(A.tocsc()).solve(b)
        if np.all(np.isfinite(x)):
            return x
    except (RuntimeError, ValueError):
        pass
    nb = np.linalg.norm(b)
    with np.errstate(all="ignore"):
        try:
            delta = 1e-10 * float(abs(A).max())
            lu = splu((A + delta * sparse.eye(A.shape[0], format="csc")).tocsc(), permc_spec=LU_ORDERING)
            x = lu.solve(b)
            best, rbest = x, np.linalg.norm(b - A @ x)
            for _ in range(30):
                x = x + lu.solve(b - A @ x)
                r = np.linalg.norm(b - A @ x)
                if not r < rbest:
                    break
                best, rbest = x, r
                if rbest <= 1e-15 * nb:
                    break
            if np.all(np.isfinite(best)) and rbest <= 1e-10 * nb:
                return best
        except (RuntimeError, ValueError):
            pass
        from scipy import linalg
        if A.shape[0] <= 6000:
            M = A.toarray()
            if np.all(np.isfinite(M)) and np.all(np.isfinite(b)):
                return linalg.lstsq(M, b, lapack_driver="gelsy", check_finite=False)[0]
            return np.full(b.shape, np.nan)
        return sparse.linalg.lsqr(A, b, atol=1e-14, btol=1e-14, iter_lim=10 * A.shape[0])[0]


def _octave_backslash(A, b):
    """``A \\ b`` of the sparse Jacobian as ``sim1.m`` computes it.  Octave mode: Octave's own solver (``reflapack.sparse_mldivide``,
    UMFPACK as Octave calls it, the singular case included: the dmsolve result and the "matrix singular to machine precision" warning),
    non-finite entries kept.  Otherwise ``_lu_solve``."""
    from . import reflapack
    A = sparse.csc_matrix(A)
    if reflapack.exact():
        x = reflapack.sparse_mldivide(A, np.asarray(b, float))
        if x is not None:
            return x
        return _backslash(A, b)
    return _lu_solve(A, np.asarray(b, float))


def _pinv(M):
    from . import reflapack
    if not np.isfinite(M).all():                  # Octave's singular values are then NaN: no error, a matrix of NaN
        return np.full(M.shape[::-1], np.nan)
    if reflapack.available():
        return reflapack.pinv(M)
    return np.linalg.pinv(M)


def _lin_solve_robust(A, b, allow_nonfinite=False, o=None):
    """lin_solve_robust of Dynare's sim1.m (option robust_lin_solve), statement for statement: ``A\\b``, BiCGSTAB from it, from zero, GMRES
    from the better of the two, from zero, and finally the pseudo-inverse; the iterative solvers are the ports of Octave 8.4's
    ``bicgstab.m`` and ``gmres.m`` (pydyn.krylov), ``pinv`` is Octave's (reflapack.pinv) and ``A\\b`` Octave's sparse solver (see
    ``_octave_backslash``), with the singular-matrix warning off as in Dynare.  Returns ``x`` (the pair ``(x, flag)`` with ``info=True``)."""
    from . import krylov
    from . import reflapack
    b = np.asarray(b, float).reshape(-1, 1)
    A = sparse.csc_matrix(A)
    if _iter.zero_step(b.ravel(), o or {}):                  # then x = 0 is a solution
        return np.zeros(b.shape[0])

    def clean(x):
        return x if allow_nonfinite else np.where(np.isfinite(x), x, 0.0)

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")                      # warning ("off", "Octave:singular-matrix") of sim1.m's robust mode
        x = clean(_octave_backslash(A, b.ravel()).reshape(-1, 1))
        x, flag, relres, _, _ = krylov.bicgstab(A, b, None, None, None, None, x)
        if flag == 0:
            return x.ravel()
        old_x, old_relres = x, relres
        x, flag, relres, _, _ = krylov.bicgstab(A, b)
        if flag == 0:
            return x.ravel()
        x = clean(x)
        if old_relres < relres:
            x = old_x
        x, flag, relres, _, _ = krylov.gmres(A, b, None, None, None, None, None, x)
        if flag == 0:
            return x.ravel()
        x = clean(x)
        old_x, old_relres = x, relres
        x, flag, relres, _, _ = krylov.gmres(A, b)
        if flag == 0:
            return x.ravel()
        x = clean(x)
        if old_relres < relres:
            x, relres = old_x, old_relres
        old_x, old_relres = x, relres
        x = clean(_pinv(A.toarray()) @ b if not reflapack.exact() else reflapack.mtimes(_pinv(A.toarray()), b))
        r = b - krylov._matvec(A, x)
        relres = krylov._norm(r) / krylov._norm(b)
        if old_relres < relres:
            x, relres = old_x, old_relres
    return x.ravel()


def _nan(n):
    return np.full(n, np.nan)


def _boundaries(model, endo, periods):
    lag, lead = model.info["maximum_lag"], model.info["maximum_lead"]
    y0 = endo[lag - 1].copy() if lag > 0 else _nan(model.n_endo)
    yT = endo[lag + periods].copy() if lead > 0 else _nan(model.n_endo)
    return y0, yT


def _maxerror(model, problem, endo, exo, periods):
    """compute_maxerror.m (the infinity norm keeps NaN, unlike max(abs()))."""
    lag = model.info["maximum_lag"]
    y0, yT = _boundaries(model, endo, periods)
    res, _ = problem(endo[lag:lag + periods], y0, yT, exo[lag:lag + periods], jac=False)
    return _norm_inf(res)


def _norm_inf(v):
    v = np.abs(v)
    return float(np.nan) if np.isnan(v).any() else (float(v.max()) if v.size else 0.0)


# ----------------------------------------------------------------------------------- solvers
def _controlled_substitute(model, problem, A, Y, y0, yT, X, cp):
    """controlled_paths_substitute_stacked_jacobian.m: in each period, the columns of the exogenized
    endogenous variables become the derivatives with respect to the endogenized exogenous variables."""
    n, T = model.n_endo, Y.shape[0]
    keep = np.ones(A.shape[1])
    S_rows, S_cols, S_vals = [], [], []
    todo = [p for p in range(T) if cp[p]["exogenize_id"]]
    if todo:                                 # the Jacobians of all these periods at once
        full = np.vstack([y0[None, :], Y, yT[None, :]])
        with np.errstate(all="ignore"):
            G = model.dynamic_jac_batch(np.concatenate([full[:-2], full[1:-1], full[2:]], axis=1)[todo], np.asarray(X, float)[todo],
                                        problem.params, problem.ss)
    for p, g1 in zip(todo, G if todo else ()):
        ex, en = cp[p]["exogenize_id"], cp[p]["endogenize_id"]
        for e, x in zip(ex, en):
            keep[p * n + e] = 0.0
            col = g1[:, 3 * n + x]
            if problem.eq_index is not None:
                col = col[problem.eq_index]
            nz = np.flatnonzero(col)
            S_rows.extend(p * n + nz)
            S_cols.extend([p * n + e] * len(nz))
            S_vals.extend(col[nz])
    S = sparse.csc_matrix((S_vals, (S_rows, S_cols)), shape=A.shape)
    return _slu.carry((A @ sparse.diags(keep)).tocsc() + S, A)


def check_jacobian_for_singularity(jacob, endo_names, tol=None, out=print):
    """``check_Jacobian_for_singularity`` of sim1.m: the rank of the stacked Jacobian and, when it is singular, the collinear variables
    and equations (``null`` of the Jacobian and of its transpose).  ``tol``: options_.jacobian_tolerance (None: the default of rank)."""
    from scipy import linalg
    jacob = np.asarray(jacob.toarray() if sparse.issparse(jacob) else jacob, float)
    n_vars = jacob.shape[1]
    sv = linalg.svdvals(jacob)
    if tol is None:
        tol = max(jacob.shape) * (sv[0] if sv.size else 0.0) * np.finfo(float).eps
    rank = int(np.sum(sv > tol))
    if rank >= jacob.shape[0]:
        out("sim1:  The Jacobian of the dynamic model has full rank.")
        return rank
    out("sim1:  The Jacobian of the dynamic model is singular")
    out(f"sim1:  there is {n_vars - rank} collinear relationships between the variables and the equations")
    names = list(endo_names)

    def null(M):
        u, sv_, vh = linalg.svd(M)
        r = int(np.sum(sv_ > tol))
        return vh[r:].T

    ncol = null(jacob)
    for i in range(ncol.shape[1]):
        if ncol.shape[1] > 1:
            out(f"Relation {i + 1}")
        out("Collinear variables:")
        for j in range(1, 11):
            k = np.flatnonzero(np.abs(ncol[:, i]) > 10.0 ** -j)
            if np.max(np.abs(jacob[:, k] @ ncol[k, i])) < 1e-6:
                break
        out("\n".join(names[kk % len(names)] for kk in k))
    neq = null(jacob.T)
    for i in range(neq.shape[1]):
        if neq.shape[1] > 1:
            out(f"Relation {i + 1}")
        out("Collinear equations")
        for j in range(1, 11):
            k = np.flatnonzero(np.abs(neq[:, i]) > 10.0 ** -j)
            if np.max(np.abs(jacob[k, :].T @ neq[k, i])) < 1e-6:
                break
        for kk in k:
            out(f"Equation {kk % len(names) + 1:5d}, period {kk // len(names) + 1:5d}")
    return rank


def _sim1(model, problem, endo, exo, periods, o, log, cp=None):
    """sim1.m: Newton's method on the stacked system. ``cp``: controlled paths by period
    (perfect_foresight_controlled_paths); then the endogenized exogenous variables are solved for
    and returned in ``exo``. Returns (endo, success, maxerror, iterations, exo)."""
    lag, n = model.info["maximum_lag"], model.n_endo
    endo = endo.copy()
    exo = exo.copy()
    if cp is not None:
        for p in range(periods):
            if cp[p]["exogenize_id"]:
                endo[lag + p, cp[p]["exogenize_id"]] = cp[p]["values"]
        if o["endogenous_terminal_period"]:
            raise ValueError("The endogenous_terminal_period option not available with perfect_foresight_controlled_paths")
    y0, yT = _boundaries(model, endo, periods)
    Y = endo[lag:lag + periods].copy()
    X = exo[lag:lag + periods]
    T, tolf, maxit = periods, o["dynatol.f"], o["simul.maxit"]
    it, converged, err = 1, False, np.nan
    first_iter_lu = None
    problem.lu.restart()
    while not converged and it <= maxit:
        res, A = problem(Y, y0, yT, X[:T])
        if cp is not None:
            A = _controlled_substitute(model, problem, A, Y, y0, yT, X, cp)
        if it == 1 and o["simul.check_jacobian_singularity"]:
            check_jacobian_for_singularity(A, model.endo_names, o.get("jacobian_tolerance"))
        if o["endogenous_terminal_period"] and it > 1:
            for k in range(T):
                if _norm_inf(res[k * n:(k + 1) * n]) < tolf / 1e7:
                    if k + 1 < T:
                        keep = (k + 1) * n
                        res, A = res[:keep], _slu.carry(A[:keep, :keep], A)
                        yT = Y[k + 1].copy()
                        endo[lag + k + 1:lag + T] = Y[k + 1:]
                        Y, T = Y[:k + 1], k + 1
                    break
        err = _norm_inf(res)
        log(f"Iter: {it},\t err. = {err:g}")
        if err < tolf:
            converged = True
        else:
            if o["simul.robust_lin_solve"]:
                dy = -_lin_solve_robust(A, res, o["simul.allow_nonfinite_values"], o).reshape(T, n)
            elif int(o["stack_solve_algo"]) in (2, 3):
                mdy, first_iter_lu = _iter.lin_solve(A, res, o, first_iter_lu, periods=periods, model=model)
                dy = -np.asarray(mdy).reshape(T, n)
            else:
                if _iter.zero_step(res, o):
                    dy = np.zeros((T, n))                               # lin_solve.m: "then x = 0 is a solution"
                else:
                    dy = -_newton_solve(A, res, check=it == 1).reshape(T, n)     # the pivots are compared once per simulation
                if not o["simul.allow_nonfinite_values"]:
                    dy[~np.isfinite(dy)] = 0.0                          # lin_solve.m
            Y = Y + dy
            if cp is not None:
                for p in range(T):
                    ex, en = cp[p]["exogenize_id"], cp[p]["endogenize_id"]
                    if en:
                        Y[p, ex] = cp[p]["values"]
                        X[p, en] = X[p, en] + dy[p, ex]
        it += 1
    endo[lag:lag + T] = Y
    if o["endogenous_terminal_period"]:
        err = _maxerror(model, problem, endo, exo, periods)
    success = bool(converged and np.all(np.isfinite(Y)))
    return endo, success, err, it, exo          # it: Dynare's count, residual evaluations + 1


def _sim1_linear(model, problem, endo, exo, periods, ss, xss, params, o, nocheck, cp=None):
    """sim1_linear.m: one linear solve around the (terminal) steady state (with controlled paths
    ``cp`` as in _sim1). Returns (endo, success, maxerror, iterations, exo)."""
    lag, n = model.info["maximum_lag"], model.n_endo
    endo = endo.copy()
    if cp is not None:
        for p in range(periods):
            if cp[p]["exogenize_id"]:
                endo[lag + p, cp[p]["exogenize_id"]] = cp[p]["values"]
    y3 = np.tile(ss, 3)
    d1 = model.dynamic_resid(y3, xss, params, ss)
    if not nocheck and not np.max(np.abs(d1)) <= DYNARE_TOLF:
        raise PerfectForesightError("linear_approximation: the Jacobian is not evaluated at the steady state "
                                    f"(max |residual| at oo_.steady_state = {np.max(np.abs(d1)):.3e})")
    vals = model.dynamic_jac_values(y3, xss, params, ss)
    J = sparse.csr_matrix((vals, (model.jac_rows, model.jac_cols)), shape=(n, 3 * n + model.n_exo))
    dy, dx = endo - ss, exo - xss
    y0, yT = _boundaries(model, dy, periods)
    y0, yT = np.nan_to_num(y0), np.nan_to_num(yT)        # absent lag/lead columns are structural zeros

    def residuals(Y):
        full = np.vstack([y0[None, :], Y, yT[None, :]])
        z = np.hstack([full[:-2], full[1:-1], full[2:], dx[lag:lag + periods]])
        return (J @ z.T).T.ravel()

    Y = dy[lag:lag + periods].copy()
    res = residuals(Y)
    problem.lu.restart()
    A = problem.assemble(np.tile(vals, (periods, 1)), periods)
    if cp is not None:
        A = _controlled_substitute(model, problem, A, np.tile(ss, (periods, 1)), ss, ss, np.tile(xss, (periods, 1)), cp)
    small = np.linalg.norm(res) < _iter.LIN_SOLVE_ZERO and np.any(res)
    if small and dynare_bug("lin-solve-zero-step", o.get("replicate_dynare_bugs", False)):
        step = np.zeros((periods, n))           # lin_solve.m returns x = 0; there is no second iteration, whatever dynatol.f
    elif int(o["stack_solve_algo"]) in (2, 3) and not small:
        step = -np.asarray(_iter.lin_solve(A, res, o, None, periods=periods, model=model)[0]).reshape(periods, n)
    elif small and int(o["stack_solve_algo"]) in (2, 3):         # the model is linear: the solution scales with the shocks
        scale = float(np.max(np.abs(res)))
        step = -scale * np.asarray(_iter.lin_solve(A, res / scale, o, None, periods=periods, model=model)[0]).reshape(periods, n)
    else:
        step = -_newton_solve(A, res).reshape(periods, n)
        if not o["simul.allow_nonfinite_values"]:
            step[~np.isfinite(step)] = 0.0                              # lin_solve.m
    Y = Y + step
    if cp is not None:
        for p in range(periods):
            ex, en = cp[p]["exogenize_id"], cp[p]["endogenize_id"]
            if en:
                Y[p, ex] = np.asarray(cp[p]["values"]) - ss[ex]
                dx[lag + p, en] = dx[lag + p, en] + step[p, ex]
    err = _norm_inf(residuals(Y))
    success = bool(np.all(np.isfinite(Y)) and np.isfinite(err))
    out = endo.copy()
    out[lag:lag + periods] = Y + ss
    return out, success, err, None, dx + xss             # iter = [] (not an iterative solver)


def _solve_period(model, guess, fixed_lag, fixed_lead, x, params, ss, o):
    """One period of a purely backward, purely forward or static model: dynare_solve with
    options_.solve_algo (Dynare's default 4; pydyn's port of it), tolf = dynatol.f, tolx =
    dynatol.x, maxit = simul.maxit, for every solve_algo that dynare_solve implements (0-4, 6, 9, 12-14). Dynare's error
    for 5; a refusal for 7, 8, 10 and 11. There is no fallback solver."""
    n = model.n_endo
    tolf, maxit = o["dynatol.f"], o["simul.maxit"]

    def stack(z):
        return np.concatenate([fixed_lag, z, fixed_lead])

    def f(z):
        return model.dynamic_resid(stack(z), x, params, ss)

    def jac(z):
        return model.dynamic_jac(stack(z), x, params, ss)[:, n:2 * n]

    algo = o.get("solve_algo")
    algo = steady_command_algo(model) if algo is None else int(algo)
    from .steady import check_dynare_solve_algo
    check_dynare_solve_algo(algo, "perfect_foresight (purely backward / forward / static model)")
    if True:
        pair = model.stacked_evaluator(fixed_lag, fixed_lead, x, params, ss, n, 2 * n)
        if pair is not None and algo != 4:            # blocks of one equation evaluated alone: checked for trust_region.m only
            pair.part = None
        with np.errstate(all="ignore"):               # once for all the evaluations of the solve
            z, err, restarted = dynare_solve(pair or (lambda z: (f(z), jac(z))), guess, tolf, o["dynatol.x"], maxit, algo,
                                             stream=o.get("_rng"),
                                             replicate_dynare_bugs=bool(getattr(model, "_replicate_dynare_bugs", False)), run=model)
        if restarted and o.get("_rng") is None:
            _opt.warn_once(model, "perfect_foresight: a period's initial guess gave non-finite residuals, so the solver "
                                  "restarted from random guesses as Dynare's dynare_solve does (pydyn's draws differ "
                                  "from Dynare's)")
        return (np.array(guess, float), False) if err else (z, True)


def _sim1_recursive_blocks(model, endo, exo, periods, params, ss, o):
    """sim1_purely_backward.m, sim1_purely_forward.m and sim1_purely_static.m with ``solve_algo`` 12 or 14: per period the
    blocks of the preprocessor's time-recursive decomposition (:mod:`pydyn.blocks`), the recursive variables evaluated and
    the feedback variables of the simultaneous blocks solved with ``dynare_solve``. A failing solver clears ``success``
    (backward and static models go on, as Dynare does; the forward one too)."""
    from . import blocks as _blk
    n, lag = model.n_endo, model.info["maximum_lag"]
    endo = endo.copy()
    nan = _nan(n)
    try:
        bm = _blk.block_model(model)
    except _blk.BlockError as exc:
        raise ValueError(str(exc)) from None
    solve = _blk.solver(o, o.get("_rng"), model)
    backward = model.info["maximum_endo_lag"] > 0
    forward = model.info["maximum_endo_lead"] > 0
    success = True
    with np.errstate(all="ignore"):
        if backward:
            for it in range(lag, lag + periods):
                y = endo[it - 1]
                yd, failed = bm.run_period(np.concatenate([y, y, nan]), exo[it], params, ss, 1, solve)
                success = success and not failed
                endo[it] = yd[n:2 * n]
        elif forward:
            for it in range(lag + periods - 1, lag - 1, -1):
                yf = endo[it + 1]
                yd, failed = bm.run_period(np.concatenate([nan, yf, yf]), exo[it], params, ss, 2, solve)
                success = success and not failed
                endo[it] = yd[n:2 * n]
        else:
            y = endo[0]
            for it in range(periods):
                yd, failed = bm.run_period(np.concatenate([nan, y, nan]), exo[it], params, ss, 1, solve)
                success = success and not failed
                y = yd[n:2 * n]
                endo[it] = y
    return endo, success


def _sim1_recursive(model, endo, exo, periods, params, ss, o):
    """sim1_purely_backward.m, sim1_purely_forward.m, sim1_purely_static.m."""
    algo = o.get("solve_algo")
    if algo is not None and int(algo) in (12, 14):
        return _sim1_recursive_blocks(model, endo, exo, periods, params, ss, o)
    n, lag = model.n_endo, model.info["maximum_lag"]
    endo = endo.copy()
    nan = _nan(n)
    backward = model.info["maximum_endo_lag"] > 0
    forward = model.info["maximum_endo_lead"] > 0
    success = True
    if backward:
        for it in range(lag, lag + periods):
            y = endo[it - 1]
            endo[it], ok = _solve_period(model, y, y, nan, exo[it], params, ss, o)
            if not ok:
                success = False
                break
    elif forward:
        for it in range(lag + periods - 1, lag - 1, -1):
            yf = endo[it + 1]
            endo[it], ok = _solve_period(model, yf, nan, yf, exo[it], params, ss, o)
            if not ok:
                success = False
                break
    else:
        y = endo[0]
        for it in range(periods):
            y, ok = _solve_period(model, y, nan, nan, exo[it], params, ss, o)
            success = success and ok
            endo[it] = y
    return endo, success


# ----------------------------------------------------------------------------------- LMMCP
def complementarity_conditions(model, params=None):
    """(lower bounds, upper bounds, equation ordering) from the complementarity conditions of the
    model (``[mcp = 'r > 0']`` tags or the ``⟂`` syntax), as Dynare's
    ``dynamic_complementarity_conditions`` and ``M_.dynamic_mcp_equations_reordering``.
    Equation ``eq_index[i]`` is paired with variable ``i``."""
    n = model.n_endo
    lb, ub = np.full(n, -np.inf), np.full(n, np.inf)
    order = list(range(n))
    saved = model.params
    try:
        if params is not None:
            model.params = np.asarray(params, float)
        eqs = [eq for eq in model.raw.get("model", []) if isinstance(eq, dict)]
        for i, eq in enumerate(eqs):
            if "mcp" in (eq.get("tags") or {}) and not eq.get("complementarity_condition"):
                raise NotImplementedError("an [mcp=...] tag the preprocessor did not turn into a complementarity "
                                          "condition")
            cc = eq.get("complementarity_condition")
            if not cc:
                continue
            if len(eqs) != n or cc["variable"] not in model._ie:
                raise NotImplementedError("complementarity condition on something else than an endogenous variable")
            v = model._ie[cc["variable"]]
            if cc.get("lower_bound") not in (None, ""):
                lb[v] = model.eval_expr(cc["lower_bound"])
            if cc.get("upper_bound") not in (None, ""):
                ub[v] = model.eval_expr(cc["upper_bound"])
            j = order.index(i)
            order[v], order[j] = order[j], order[v]
    finally:
        model.params = saved
    return lb, ub, np.array(order, np.intp)


def has_complementarity(model):
    return any(isinstance(eq, dict) and (eq.get("complementarity_condition") or "mcp" in (eq.get("tags") or {}))
               for eq in model.raw.get("model", []))


def _lmmcp_phi(x, F, lb, ub, l1, l2, idx):
    n = len(x)
    y = np.zeros(2 * n)
    with np.errstate(all="ignore"):
        phi_u = np.sqrt((ub - x) ** 2 + F ** 2) - ub + x + F
        I = idx == 0
        y[:n][I] = -l1 * F[I]
        y[n:][I] = -l2 * F[I]
        I = idx == 1
        y[:n][I] = l1 * (-x[I] + lb[I] - F[I] + np.sqrt((x[I] - lb[I]) ** 2 + F[I] ** 2))
        y[n:][I] = l2 * np.maximum(0, x[I] - lb[I]) * np.maximum(0, F[I])
        I = idx == 2
        y[:n][I] = -l1 * phi_u[I]
        y[n:][I] = l2 * np.maximum(0, ub[I] - x[I]) * np.maximum(0, -F[I])
        I = idx == 3
        y[:n][I] = l1 * (np.sqrt((x[I] - lb[I]) ** 2 + phi_u[I] ** 2) - x[I] + lb[I] - phi_u[I])
        y[n:][I] = l2 * (np.maximum(0, x[I] - lb[I]) * np.maximum(0, F[I])
                         + np.maximum(0, ub[I] - x[I]) * np.maximum(0, -F[I]))
    return y


class _DPhiPattern:
    """``[l1 (diag(Db) DF + diag(Da)); l2 (diag(s) DF + diag(e))]`` for Jacobians ``DF`` with the same positions: the same numbers as the sparse
    products and sums, entries that happen to be zero kept, so that the normal equations of all steps have the same positions, too."""

    def __init__(self, DF):
        n = DF.shape[0]
        self.key = DF.indptr, DF.indices
        k = np.arange(n)
        cols = np.repeat(k, np.diff(DF.indptr))
        U = sparse.coo_matrix((np.ones(DF.nnz + n), (np.concatenate([DF.indices, k]), np.concatenate([cols, k]))), shape=DF.shape).tocsc()
        U.sort_indices()
        code = np.repeat(k, np.diff(U.indptr)).astype(np.int64) * n + U.indices
        self.at = np.searchsorted(code, cols.astype(np.int64) * n + DF.indices)              # the places of DF and of the diagonal in U
        self.diag = np.searchsorted(code, k.astype(np.int64) * n + k)
        self.nnz, self.rows = U.nnz, DF.indices
        shift = np.repeat(U.indptr[:-1], np.diff(U.indptr)) + np.arange(U.nnz)
        self.first, self.second = shift, shift + np.repeat(np.diff(U.indptr), np.diff(U.indptr))
        ind = np.empty(2 * U.nnz, U.indices.dtype)
        ind[self.first], ind[self.second] = U.indices, U.indices + n
        self.indices, self.indptr, self.shape = ind, 2 * U.indptr, (2 * n, n)

    def fits(self, DF):
        return np.array_equal(self.key[0], DF.indptr) and np.array_equal(self.key[1], DF.indices)

    def __call__(self, DF, Da, Db, s, e, l1, l2):
        out = np.empty(2 * self.nnz)
        for place, d, c, w in ((self.first, Da, Db, l1), (self.second, e, s, l2)):
            v = np.zeros(self.nnz)
            v[self.at] = c[self.rows] * DF.data
            v[self.diag] += d
            out[place] = w * v
        H = sparse.csc_matrix((out, self.indices, self.indptr), shape=self.shape)
        H.has_canonical_format = True
        return H


def _lmmcp_dphi(x, F, DF, lb, ub, l1, l2, idx, pattern=None):
    """An element of the C-subdifferential of Phi (subfunction DPhi of lmmcp.m).  ``pattern``: a list with the last :class:`_DPhiPattern`."""
    n, null = len(x), 1e-8
    with np.errstate(all="ignore"):
        beta_l = (np.abs(x - lb) <= null) & (np.abs(F) <= null)
        beta_u = (np.abs(ub - x) <= null) & (np.abs(F) <= null)
        z = (beta_l | beta_u).astype(float)
        alpha_l = (x - lb >= -null) & (F >= -null)
        alpha_u = (ub - x >= -null) & (F <= null)
        DFz = DF @ z
        Da, Db = np.zeros(n), np.zeros(n)
        s, e = np.zeros(n), np.zeros(n)                      # H2 = diag(s) DF + diag(e)
        I0, I1, I2, I3 = idx == 0, idx == 1, idx == 2, idx == 3
        Db[I0] = -1
        s[I0] = -1
        denz = np.maximum(null, np.sqrt(z ** 2 + DFz ** 2))
        if I1.any():
            den1 = np.maximum(null, np.sqrt((x - lb) ** 2 + F ** 2))
            a = I1 & ~beta_l
            Da[a], Db[a] = (x[a] - lb[a]) / den1[a] - 1, F[a] / den1[a] - 1
            b = I1 & beta_l
            Da[b], Db[b] = z[b] / denz[b] - 1, DFz[b] / denz[b] - 1
            a = I1 & alpha_l
            s[a], e[a] = x[a] - lb[a], F[a]
        if I2.any():
            den1 = np.maximum(null, np.sqrt((ub - x) ** 2 + F ** 2))
            a = I2 & ~beta_u
            Da[a], Db[a] = (ub[a] - x[a]) / den1[a] - 1, -F[a] / den1[a] - 1
            b = I2 & beta_u
            Da[b], Db[b] = -z[b] / denz[b] - 1, -DFz[b] / denz[b] - 1
            a = I2 & alpha_u
            s[a], e[a] = x[a] - ub[a], F[a]
        if I3.any():
            phi = -ub + x + F + np.sqrt((ub - x) ** 2 + F ** 2)
            den1 = np.maximum(null, np.sqrt((x - lb) ** 2 + phi ** 2))
            den3 = np.maximum(null, np.sqrt((ub - x) ** 2 + F ** 2))
            den4 = np.maximum(null, np.sqrt(z ** 2))
            ai, bi, ci, di = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
            a = I3 & ~beta_u
            ci[a], di[a] = (x[a] - ub[a]) / den3[a] + 1, F[a] / den3[a] + 1
            b = I3 & beta_u
            ci[b], di[b] = 1 + z[b] / denz[b], 1 + DFz[b] / denz[b]
            a = I3 & ~beta_l
            ai[a], bi[a] = (x[a] - lb[a]) / den1[a] - 1, phi[a] / den1[a] - 1
            b = I3 & beta_l
            ai[b], bi[b] = z[b] / den4[b] - 1, (ci[b] * z[b] + di[b] * DFz[b]) / den4[b] - 1
            Da[I3], Db[I3] = ai[I3] + bi[I3] * ci[I3], bi[I3] * di[I3]
            a = I3 & alpha_l & alpha_u
            s[a], e[a] = 2 * x[a] - lb[a] - ub[a], 2 * F[a]
            a = I3 & alpha_l & ~alpha_u
            s[a], e[a] = x[a] - lb[a], F[a]
            a = I3 & ~alpha_l & alpha_u
            s[a], e[a] = x[a] - ub[a], F[a]
    if pattern is not None and np.isfinite(DF.data).all():
        if not pattern or not pattern[0].fits(DF):
            pattern[:] = [_DPhiPattern(DF)]
        return pattern[0](DF, Da, Db, s, e, l1, l2)
    H1 = sparse.diags(Db) @ DF + sparse.diags(Da)
    H2 = sparse.diags(s) @ DF + sparse.diags(e)
    return sparse.vstack([l1 * H1, l2 * H2]).tocsc()


def _least_squares(H, rhs, mu=None, slu=None):
    """min |H d - rhs| (H is 2n x n). Small problems (n < 100, as in lmmcp.m) use a dense
    regularised least-squares solve; large ones the normal equations with one refinement step (``slu``: the solver for them)."""
    n = H.shape[1]
    with np.errstate(all="ignore"):
        if mu is not None:
            M = np.vstack([H.toarray(), np.sqrt(mu) * np.eye(n)])
            if not np.all(np.isfinite(M)):
                return np.full(n, np.nan)
            return np.linalg.lstsq(M, np.concatenate([rhs, np.zeros(n)]), rcond=None)[0]
        N = (H.T @ H).tocsc()
        if slu is not None:
            d = slu.solve(N, H.T @ rhs, check=False)
            if d is not None:
                e = slu.more(H.T @ (rhs - H @ d))
                if e is not None and np.all(np.isfinite(d + e)):
                    return d + e
        try:
            lu = splu(N)
            d = lu.solve(H.T @ rhs)
            d = d + lu.solve(H.T @ (rhs - H @ d))
        except (RuntimeError, ValueError):
            d = np.full(n, np.nan)
        if not np.all(np.isfinite(d)):
            d = sparse.linalg.lsqr(H, rhs, atol=1e-14, btol=1e-14, iter_lim=20 * n)[0]
        return d


def lmmcp(fun, x, lb, ub, tolfun=None, maxiter=500, log=None):
    """Port of Dynare's ``lmmcp.m`` (Kanzow and Petra's semismooth least-squares method for mixed
    complementarity problems, with the projected Levenberg-Marquardt preprocessor).

    ``fun(x, jac)`` returns ``(F, DF)`` (``DF`` sparse, or None when ``jac`` is False). Solves
    lb = x => F >= 0, lb < x < ub => F = 0, x = ub => F <= 0. Returns (x, F, exitflag, iterations)
    with exitflag 1 when the merit function 0.5 |Phi|^2 is below 0.5 tolfun^2."""
    beta, Big, delta, deltamin, eta, kwatch, lambda1, m = 0.55, 1e10, 5.0, 1.0, 0.95, 20, 0.1, 10
    null, presteps, sigma, sigma1, sigma2, tmin = 1e-10, 20, 1e-4, 0.5, 2.0, 1e-12
    tolfun = float(np.sqrt(np.finfo(float).eps)) if tolfun is None else float(tolfun)
    eps2, lambda2 = 0.5 * tolfun ** 2, 1 - lambda1
    log = log or (lambda s: None)
    x = np.maximum(lb, np.minimum(np.asarray(x, float), ub))
    n = len(x)
    idx = np.zeros(n, int)
    idx[(lb > -Big) & (ub > Big)] = 1
    idx[(lb < -Big) & (ub < Big)] = 2
    idx[(lb > -Big) & (ub < Big)] = 3
    small = n < 100

    def phi(x, F):
        return _lmmcp_phi(x, F, lb, ub, lambda1, lambda2, idx)

    def dphi(x, F, DF):
        return _lmmcp_dphi(x, F, DF, lb, ub, lambda1, lambda2, idx, None if slu is None else pattern)

    def psi(P):
        v = 0.5 * float(P @ P)
        return v if np.isfinite(v) else np.inf

    def direction(DPhi, Phi, k, scale):
        mu = None
        if small:
            mu = 1e-16
            with np.errstate(all="ignore"):
                N = (DPhi.T @ DPhi).toarray()
                if not np.all(np.isfinite(N)) or np.linalg.cond(N, 1) > 1e25:
                    mu = scale / (k + 1)
        return _least_squares(DPhi, -Phi, mu, slu)

    Fx, DFx = fun(x, True)
    # a stacked problem in the default mode: its normal equations have the same periods
    from .reflapack import regroup
    slu, pattern = getattr(DFx, "stacked_lu", None), []
    slu = None if slu is None or small or not regroup() else _slu.StackedLU(slu.n)
    Phix = phi(x, Fx)
    normPhix, Psix = float(np.linalg.norm(Phix)), psi(Phix)
    DPhix = dphi(x, Fx, DFx)
    DPsix = DPhix.T @ Phix
    start = (x.copy(), Fx, DFx, Phix, Psix, DPhix, DPsix)
    k = k_main = 0
    aux = np.zeros(m)
    aux[0] = Psix
    MaxPsi = Psix
    best = (k, x.copy(), Fx, Phix, Psix, DPhix, DPsix)
    # ---- preprocessor: projected Levenberg-Marquardt steps
    normp = 1.0
    while k < presteps and Psix > eps2 and normp > null:
        k += 1
        p = direction(DPhix, Phix, k, 1e-6)
        normp = float(np.linalg.norm(p))
        if not np.isfinite(normp):
            break
        lbnew = np.maximum(np.minimum(lb - x, 0), -delta)
        ubnew = np.minimum(np.maximum(ub - x, 0), delta)
        d = np.maximum(lbnew, np.minimum(p, ubnew))
        x = x + d
        Fx, DFx = fun(x, True)
        Phinew = phi(x, Fx)
        normnew = float(np.linalg.norm(Phinew))
        if normnew <= eta * normPhix:
            delta = max(deltamin, sigma2 * delta)
        elif normnew > 5 * eta * normPhix:
            delta = max(deltamin, sigma1 * delta)
        Phix, Psix, normPhix = Phinew, psi(Phinew), normnew
        DPhix = dphi(x, Fx, DFx)
        DPsix = DPhix.T @ Phix
        log(f"{k:4d} {Psix:24.5e} (preprocessor)")
    if Psix < eps2:
        return x, Fx, 1, k
    x, Fx, DFx, Phix, Psix, DPhix, DPsix = start
    x = x.copy()
    # ---- main algorithm: Levenberg-Marquardt direction with a nonmonotone Armijo rule
    while k < maxiter and Psix > eps2:
        d = direction(DPhix, Phix, k, 1e-1)
        if not np.all(np.isfinite(d)):
            break
        t = 1.0
        xnew = x + d
        Fnew, _ = fun(xnew, False)
        Phinew = phi(xnew, Fnew)
        Psinew = psi(Phinew)
        const = sigma * float(DPsix @ d)
        while not Psinew <= MaxPsi + const * t and t > tmin:
            t *= beta
            xnew = x + t * d
            Fnew, _ = fun(xnew, False)
            Phinew = phi(xnew, Fnew)
            Psinew = psi(Phinew)
        x, Phix, Psix = xnew, Phinew, Psinew
        Fx, DFx = fun(x, True)
        DPhix = dphi(x, Fx, DFx)
        DPsix = DPhix.T @ Phix
        k += 1
        k_main += 1
        aux[k_main % m] = Psix
        MaxPsi = Psix if k_main <= 5 else float(aux.max())
        if Psix < best[4]:
            best = (k, x.copy(), Fx, Phix, Psix, DPhix, DPsix)
        elif k - best[0] > kwatch:
            _, x, Fx, Phix, Psix, DPhix, DPsix = best
            x = x.copy()
            MaxPsi = Psix
        log(f"{k:4d} {Psix:24.5e} {t:11.7g}")
    if Psix <= eps2:
        flag = 1
    elif k >= maxiter:
        flag = 0
    else:
        flag = -1
    return x, Fx, flag, k


def _solve_mcp(model, problem, endo, exo, periods, lb, ub, o, log):
    """solve_stacked_problem.m with solve_algo=10 (LMMCP), then dynare_solve's and its own
    treatment of the residuals of equations whose variable sits on a bound."""
    lag, n = model.info["maximum_lag"], model.n_endo
    y0, yT = _boundaries(model, endo, periods)
    X = exo[lag:lag + periods]
    LB, UB = np.tile(lb, periods), np.tile(ub, periods)

    def fun(z, jac):
        return problem(z.reshape(periods, n), y0, yT, X, jac=jac)

    z, F, flag, it = lmmcp(fun, endo[lag:lag + periods].ravel(), LB, UB, tolfun=o.get("lmmcp.tolfun"),
                           maxiter=o.get("lmmcp.maxiter", 500), log=log)
    eps = np.finfo(float).eps
    bounded = np.isfinite(LB) | np.isfinite(UB)
    F = np.where(bounded & ((z <= LB + eps) | (z >= UB - eps)), 0.0, F)
    out = endo.copy()
    out[lag:lag + periods] = z.reshape(periods, n)
    return out, flag == 1 and bool(np.all(np.isfinite(z))), _norm_inf(F), it


# ----------------------------------------------------------------------------------- driver
class _Sim:
    """State of one perfect_foresight_solver call (the fields of oo_ and M_ it reads)."""

    def __init__(self, model, params, endo, exo, ss, xss, ss0, xss0, o, verbose=False, stacked=None, cp=None):
        self.model, self.params, self.o = model, params, o
        self.cp = cp                    # controlled paths by period (None without perfect_foresight_controlled_paths)
        self.endo, self.exo = endo, exo
        self.ss, self.xss, self.ss0, self.xss0 = ss, xss, ss0, xss0
        self.verbose = verbose
        self.stacked = stacked
        info = model.info
        self.lag, self.lead = info["maximum_lag"], info["maximum_lead"]
        self.mcp = None
        if o["lmmcp.status"]:
            if o["linear_approximation"] or o.get("linear"):
                raise NotImplementedError("lmmcp together with model(linear) or linear_approximation is not implemented")
            self.mcp = complementarity_conditions(model, params)
        self._problems = {}

    def log(self, s):
        if self.verbose:
            print(s)

    def problem(self, ss):
        key = ss.tobytes()
        p = self._problems.get(key)
        if p is None:
            if len(self._problems) > 4:
                self._problems.clear()
            p = self._problems[key] = _Stacked(self.model, self.params, ss,
                                               None if self.mcp is None else self.mcp[2], self.stacked)
        return p

    def _check_jacobian_singularity_warnings(self, has_lag, has_lead):
        """The warnings of perfect_foresight_solver_core.m for options_.simul.check_jacobian_singularity (the check itself is sim1.m's)."""
        o, m = self.o, self.model
        if not o["simul.check_jacobian_singularity"]:
            return
        pre = "perfect_foresight_solver: check_jacobian_singularity is not compatible with "
        block = _bc.uses_block(m)
        if block:
            _opt.warn_once(m, pre + "the block model-option and will be ignored.", stacklevel=5)
        elif o.get("linear") and int(o["stack_solve_algo"]) == 0:
            _opt.warn_once(m, pre + "the linear model-option when stack_solve_algo=0 and will be ignored.", stacklevel=5)
        if o["_bytecode"]:
            _opt.warn_once(m, pre + "bytecode and will be ignored.", stacklevel=5)
        if o["linear_approximation"]:
            _opt.warn_once(m, pre + "the linear_approximation option and will be ignored.", stacklevel=5)
        if o["lmmcp.status"]:
            _opt.warn_once(m, pre + "the lmmcp option and will be ignored.", stacklevel=5)
        if not (has_lag and has_lead):
            _opt.warn_once(m, pre + "purely backward or forward models and will be ignored.", stacklevel=5)
        if int(o["stack_solve_algo"]) not in (0, 2, 3, 8, 9, 10):
            _opt.warn_once(m, "perfect_foresight_solver: check_jacobian_singularity is only compatible with stack_solve_algo=[0,2,3,8,9,10] "
                              "and will be ignored.", stacklevel=5)

    # perfect_foresight_solver_core.m
    def core(self, endo, exo, ss, xss, periods, cp=None):
        """perfect_foresight_solver_core.m. Returns (endo, success, maxerror, iterations, exo); ``exo``
        differs from the input only with controlled paths ``cp``."""
        m, o, info = self.model, self.o, self.model.info
        has_lag, has_lead = info["maximum_endo_lag"] > 0, info["maximum_endo_lead"] > 0
        self._check_jacobian_singularity_warnings(has_lag, has_lead)
        if o["_bytecode"]:
            return self._core_bytecode(endo, exo, ss, periods, cp)
        linear = o["linear_approximation"]
        algo = 7 if self.mcp is not None or o["lmmcp.status"] else int(o["stack_solve_algo"])
        if linear and algo not in (0, 7):
            raise ValueError("perfect_foresight_solver: option linear_approximation is only available with stack_solve_algo option "
                             "equal to 0 or 7")
        if o["endogenous_terminal_period"] and algo != 0:
            raise ValueError("perfect_foresight_solver: option endogenous_terminal_period is only available with stack_solve_algo "
                             "option equal to 0")
        if cp is not None and algo not in (0, 1, 2, 3, 6, 7, 8, 9, 10):
            raise ValueError("perfect_foresight_controlled_paths or shock_paths+exogenize is only available with stack_solve_algo "
                             "option equal to 0, 1, 2, 3, 6, 7, 8, 9, 10")
        block = _bc.uses_block(m)
        if block:
            for name, on in (("linear_approximation", linear), ("endogenous_terminal_period", o["endogenous_terminal_period"])):
                if on:
                    raise ValueError(f"perfect_foresight_solver: option {name} is not available with the block option")
            if cp is not None:
                raise ValueError("perfect_foresight_controlled_paths or shock_paths+exogenize is not available with the block option")
            if (algo in _bd.SUPPORTED or algo == 7) and self.mcp is None and not o["lmmcp.status"]:
                self.solver = "block decomposed (stack_solve_algo=%d)" % algo
                if algo in (2, 3) and not _iter.exact_factors(o):
                    _opt.warn_once(m, _iter.NOTICE.format(algo=algo, name="GMRES" if algo == 2 else "BiCGStab"), stacklevel=5)
                try:
                    return self._block_decomposed(endo, exo, ss, periods, algo)
                except _blk.BlockComplexError as exc:
                    # Dynare goes on with complex values here (no error); pydyn's interpreter of MATLAB has none, and the whole model
                    # is no longer re-solved with another method (Jacob, 15 Dec: refused)
                    raise NotImplementedError("solve_block_decomposed_problem: a block function computes a complex number (" + str(exc) +
                                              "); Dynare goes on with complex values, which pydyn does not have. Refused: pydyn does "
                                              "not solve the model with another method instead") from None
        if (linear or o["endogenous_terminal_period"]) and not (has_lag and has_lead):
            name = "linear_approximation" if linear else "endogenous_terminal_period"
            raise ValueError(f"option {name} is not available with purely backward, purely forward or static models")
        if o.get("linear") and has_lag and has_lead and algo in (0, 2, 3, 7, 8, 9, 10):
            linear = True
        problem = self.problem(ss)
        if cp is not None:
            if self.mcp is not None:
                raise NotImplementedError("perfect_foresight_controlled_paths is not available for mixed-complementarity "
                                          "problems (as in Dynare)")
            if not (has_lag and has_lead):
                raise ValueError("perfect_foresight_controlled_paths is not available with purely backward, purely "
                                 "forward or static models (as in Dynare)")
        if self.mcp is not None:
            self.solver = "lmmcp"
            return (*_solve_mcp(m, problem, endo, exo, periods, self.mcp[0], self.mcp[1], o, self.log), exo)
        if not (has_lag and has_lead):
            self.solver = "period by period"
            y, success = _sim1_recursive(m, endo, exo, periods, self.params, ss, o)
            return y, success, _maxerror(m, problem, y, exo, periods), None, exo      # iter = [] (not an iterative solver)
        if algo in (1, 6):
            self.solver = "LBJ (stack_solve_algo=%d)" % algo
            return self._lbj(problem, endo, exo, ss, periods, cp)
        nocheck = bool(m.options.get("steady", {}).get("steadystate.nocheck", False))
        if algo == 7:
            from . import stacked_solve as _ss
            so = dict(o)
            if so["solve_algo"] is None:
                so["solve_algo"] = steady_command_algo(m)
            stream = getattr(m, "_dynare_stream", None)
            if linear:
                if cp is not None:
                    raise ValueError("The combination of the linear or linear_approximation option, stack_solve_algo=7 and "
                                     "perfect_foresight_controlled_paths or shock_paths+exogenize is not supported")
                self.solver = "stacked linear (stack_solve_algo=7, solve_algo=%s)" % so["solve_algo"]
                y, ok = _ss.solve_stacked_linear_problem(m, problem, endo, exo, periods, ss, xss, self.params, so, nocheck,
                                                         boundaries=_boundaries, stream=stream)
                return y, ok, _maxerror(m, problem, y, exo, periods), None, exo
            self.solver = "stacked dynare_solve (stack_solve_algo=7, solve_algo=%s)" % so["solve_algo"]
            y, ok, err, exo2 = _ss.solve_stacked_problem(m, problem, endo, exo, periods, so, cp, boundaries=_boundaries,
                                                         norm_inf=_norm_inf, stream=stream)
            return y, ok, err, None, exo2
        if algo not in (0, 2, 3):
            raise ValueError("Invalid value of stack_solve_algo option!")
        if linear:
            self.solver = "linear"
            return _sim1_linear(m, problem, endo, exo, periods, ss, xss, self.params, o, nocheck, cp)
        self.solver = "stacked Newton" + {2: " with GMRES (Octave's gmres.m, ported)", 3: " with BiCGStab (Octave's bicgstab.m, ported)"}.get(algo, "")
        return _sim1(m, problem, endo, exo, periods, o, self.log, cp)

    def _block_decomposed(self, endo, exo, ss, periods, algo, bytecode=False):
        """solve_block_decomposed_problem.m (``options_.block``: every ``stack_solve_algo`` without the bytecode option, 1 and 6 with
        it).  The error of the result is the largest error of the blocks, as in Dynare.  Returns (endo, success, maxerror,
        iterations, exo)."""
        m, o = self.model, self.o
        bm = _blk.block_model(m, time_recursive=False)
        if bm.time_recursive:
            raise ValueError("Internal error: can't perform stacked perfect foresight simulation with time-recursive block "
                             "decomposition")
        info = m.info
        oo = dict(o)
        oo["stack_solve_algo"] = algo
        oo["verbosity"] = getattr(self, "verbose", 0)
        y, ok, err, status = _bd.solve_block_decomposed_problem(
            bm, np.ascontiguousarray(np.asarray(endo, float).T), np.asarray(exo, float), self.params, ss, oo, periods,
            int(info["maximum_lag"]), int(info["maximum_lead"]), model=m, bytecode=bytecode, log=self.log)
        self.block_status = status + [None] * (len(bm.blocks) - len(status))     # None: not reached
        return np.ascontiguousarray(y.T), bool(ok), err, None, exo

    def _lbj(self, problem, endo, exo, ss, periods, cp, bytecode=False):
        """sim1_lbj.m (stack_solve_algo = 1 and 6): the model's own functions, or the bytecode MEX file's ``evaluate`` with
        ``options_.bytecode``.  Returns (endo, success, maxerror, iterations, exo)."""
        from . import lbj
        m, o, params = self.model, self.o, self.params
        lli = np.asarray(m.lead_lag_incidence)
        n, lag = m.n_endo, m.info["maximum_lag"]
        cols = np.flatnonzero((lli > 0).ravel(order="F"))
        ssv = np.asarray(ss, float)
        if bytecode:
            from . import bytecode as bc

            def dyn(Y, X, it):
                r, g1 = bc.evaluate_period(m, Y[:, it - 1:it + 2], X[it - 1:it + 2], params, ssv)
                return r, g1, None
        else:
            def dyn(Y, X, it):
                yy = Y[:, it - 1:it + 2].T.ravel()
                with np.errstate(all="ignore"):
                    r = m.dynamic_resid(yy, X[it], params, ssv)
                    jf = m.dynamic_jac(yy, X[it], params, ssv)
                return r, jf[:, cols], jf
        y, x, ok, it = lbj.sim1_lbj(endo, exo, lli, lag, periods, dyn, cp, o["simul.maxit"], o["dynatol.x"], self.log)
        if bytecode:
            from . import bytecode as bc
            err = _norm_inf(bc.residuals(m, y, x, params, ssv, periods))
        else:
            err = _maxerror(m, problem, y, x, periods)
        return y, ok, err, it, x

    def _core_bytecode(self, endo, exo, ss, periods, cp):
        """perfect_foresight_solver_core.m for ``options_.bytecode``: the checks that stop Dynare, then the bytecode MEX file
        (Dynare's own, see pydyn.bytecode) with ``block_decomposed`` for ``block``, then compute_maxerror.m (the MEX file's
        ``evaluate``).  Nothing is solved by pydyn's own solvers."""
        from . import bytecode as bc
        m, o = self.model, self.o
        o_algo = 7 if self.mcp is not None or o["lmmcp.status"] else int(o["stack_solve_algo"])
        if o["linear_approximation"]:
            raise ValueError("perfect_foresight_solver: option linear_approximation is not available with the bytecode option")
        if o["endogenous_terminal_period"]:
            raise ValueError("perfect_foresight_solver: option endogenous_terminal_period is not available with the bytecode option")
        if cp is not None or self.cp is not None:
            raise ValueError("perfect_foresight_controlled_paths or shock_paths+exogenize is not available with the bytecode option")
        if o.get("simul.check_jacobian_singularity"):
            _opt.warn_once(m, "perfect_foresight_solver: check_jacobian_singularity is not compatible with bytecode and will "
                              "be ignored.", stacklevel=4)
        block = bc.uses_block(m)
        if block and bc.time_recursive(m):
            raise ValueError("Internal error: can't perform stacked perfect foresight simulation with time-recursive block "
                             "decomposition")
        bc.refuse_unsupported(o_algo, block=block)
        if o_algo == 7:
            raise PerfectForesightError("bytecode: Bytecode: Can't use option stack_solve_algo=7")
        if o_algo in (1, 6) and block:
            self.solver = "block decomposed (stack_solve_algo=%d) with the bytecode evaluations" % o_algo
            return self._block_decomposed(endo, exo, ss, periods, o_algo, bytecode=True)
        if o_algo in (1, 6) and not block:
            self.solver = "LBJ (stack_solve_algo=%d) with the bytecode evaluations" % o_algo
            return self._lbj(None, endo, exo, ss, periods, None, bytecode=True)
        self.solver = "bytecode" + (" (block)" if block else "")
        markowitz = bc.DEFAULT_MARKOWITZ if o["markowitz"] is None else float(o["markowitz"])
        msp = bc.DEFAULT_MINIMAL_SOLVING_PERIODS if o["minimal_solving_periods"] is None else int(o["minimal_solving_periods"])
        algo = o["solve_algo"]
        y, ok = bc.simulate(m, endo, exo, self.params, ss, periods, stack_solve_algo=o_algo, tolf=o["dynatol.f"],
                            maxit=o["simul.maxit"], markowitz=markowitz, minimal_solving_periods=msp,
                            solve_algo=DYNARE_SOLVE_ALGO if algo is None else int(algo), block=block, verbose=self.verbose)
        res = bc.residuals(m, y, exo, self.params, ss, periods)
        return y, ok, _norm_inf(res), None, exo

    def steady(self, guess, x):
        """The terminal steady state of create_scenario: evaluate_steady_state with options_.simul's
        steady_solve_algo (Dynare's default 4), steady_maxit, steady_tolf and steady_tolx."""
        o = self.o
        # perfect_foresight_solver.m sets options_.markowitz = options_.simul.steady_markowitz (default 0.5) for this computation
        self.model._markowitz_override = 0.5 if o["simul.steady_markowitz"] is None else float(o["simul.steady_markowitz"])
        try:
            tol = DYNARE_TOLF if o["simul.steady_tolf"] is None else float(o["simul.steady_tolf"])
            algo = o["simul.steady_solve_algo"]
            with np.errstate(all="ignore"):
                ys, _ = steady_state(self.model, self.params, guess=guess, exo=x, tol=tol,
                                     check=not o["simul.endval_steady_nocheck"],
                                     solve_algo=DYNARE_SOLVE_ALGO if algo is None else int(algo),
                                     maxit=int(o["simul.steady_maxit"]), tolx=o["simul.steady_tolx"])
        except Exception:  # noqa: BLE001 - any failure of the steady-state computation
            return None
        finally:
            self.model._markowitz_override = None
        return ys if np.all(np.isfinite(ys)) else None

    # create_scenario of perfect_foresight_solver.m
    def scenario(self, share, shareorig, endoorig, exoorig, endobase, exobase, recompute, endo, ss, xss, periods,
                 exo_cur=None):
        """Returns (steady_success, endo, exo, ss, xss, controlled paths for this share)."""
        lag, lead = self.lag, self.lead
        w = share / shareorig
        saved_exo = exoorig if exo_cur is None else exo_cur          # guess values of the endogenized exogenous
        exo = exoorig * w + exobase * (1 - w)
        for name in self.o["simul.homotopy_exclude_varexo"]:
            if name not in self.model._ix:
                raise ValueError("homotopy_exclude_varexo must only contain exogenous variable names")
            j = self.model._ix[name]
            exo[:, j] = exoorig[:, j]
        endo = endo.copy()
        endo[:lag] = w * endoorig[:lag] + (1 - w) * endobase[:lag]
        last = range(lag + periods, lag + periods + lead)
        ok = True
        if recompute:
            saved = endo[lag + periods:].copy()
            for j in last:
                ys = self.steady(endo[j], exo[j])
                if ys is None:
                    ys = self.steady(self.ss if self.ss0 is None else self.ss0, exo[j])
                if ys is None:
                    endo[lag + periods:] = saved
                    ok = False
                    break
                endo[j] = ys
            ss, xss = endo[-1].copy(), exo[-1].copy()
        else:
            endo[lag + periods:] = w * endoorig[lag + periods:] + (1 - w) * endobase[lag + periods:]
        cp = None
        if self.cp is not None:
            cp = []
            for p, c in enumerate(self.cp):
                c = dict(c)
                if c["exogenize_id"]:
                    c["values"] = list(np.asarray(c["values"], float) * share
                                       + endobase[p, c["exogenize_id"]] * (1 - share))
                    exo[lag + p, c["endogenize_id"]] = saved_exo[lag + p, c["endogenize_id"]]
                cp.append(c)
        return ok, endo, exo, ss, xss, cp

    # homotopy_loop of perfect_foresight_solver.m
    def homotopy(self, max_share, shareorig, endoorig, exoorig, endobase, exobase, recompute, periods):
        o, lag, lead = self.o, self.lag, self.lead
        completed, step, counter, iteration = 0.0, min(o["simul.homotopy_initial_step_size"], max_share), 0, 0
        endo, exo, ss, xss = endoorig.copy(), exoorig.copy(), self.ss, self.xss
        maxerror, solver_iter = np.nan, None
        sim = slice(lag, lag + periods)
        while step > o["simul.homotopy_min_step_size"]:
            iteration += 1
            saved_endo, saved_exo = endo, exo
            new_share = completed + step
            if new_share > max_share:
                new_share = max_share
                step = new_share - completed
            ok, endo, exo, ss, xss, cp = self.scenario(new_share, shareorig, endoorig, exoorig, endobase, exobase,
                                                       recompute, endo, ss, xss, periods, exo)
            success = False
            self.block_status = None          # solve_block_decomposed_problem.m's per_block_status: that of the last iteration
            if ok:
                if completed == 0 and not (iteration == 1 and new_share == shareorig):
                    # guess: the terminal steady state (the base scenario for models without leads)
                    endo[sim] = endo[lag + periods] if lead > 0 else endobase[sim]
                    if cp is not None:
                        exo[sim] = exobase[sim]
                endo, success, maxerror, solver_iter, exo = self.core(endo, exo, ss, xss, periods, cp)
            else:
                maxerror, solver_iter = np.nan, None
            if o["no_homotopy"] or (iteration == 1 and success and new_share == 1):
                if success:
                    completed = new_share
                break
            if iteration == 1:
                self.log("Entering the homotopy method iterations...")
            self.log(f"{iteration}\t | {new_share:1.5f}\t | {'succeeded' if success else 'failed'}\t | {maxerror:e}")
            if success:
                completed = new_share
                if completed >= max_share:
                    break
                counter += 1
                n_inc = o["simul.homotopy_step_size_increase_success_count"]
                if n_inc > 0 and counter >= n_inc:
                    counter = 0
                    step *= 2
            else:
                endo, exo = saved_endo, saved_exo
                counter = 0
                step /= 2
        return completed, endo, exo, ss, xss, iteration, maxerror, solver_iter

    # perfect_foresight_solver.m
    def solve(self, periods, prev=None):
        """``prev``: the raw simulations (sim1, sim2) of the previous information period, reused by
        perfect_foresight_with_expectation_errors_solver with marginal linearization."""
        m, o, lag, lead = self.model, self.o, self.lag, self.lead
        _check_homotopy_options(o)
        for c in self.cp or ():
            for j in c["endogenize_id"]:
                if m.exo_names[j] in o["simul.homotopy_exclude_varexo"]:
                    raise PerfectForesightError(f"Exogenous {m.exo_names[j]} cannot be in the homotopy_exclude_varexo option and a "
                                                "perfect_foresight_controlled_paths or shock_paths+exogenize block at the same time")
        rows = lag + periods + lead
        if self.endo.shape != (rows, m.n_endo) or self.exo.shape != (rows, m.n_exo):
            raise ValueError(f"endo and exo must have {rows} rows (maximum_lag + periods + maximum_lead)")
        base_ss, base_x = (self.ss, self.xss) if self.ss0 is None else (self.ss0, self.xss0)
        base_x = np.zeros(m.n_exo) if base_x is None else base_x          # a model without varexo
        endobase, exobase = np.tile(base_ss, (rows, 1)), np.tile(base_x, (rows, 1))
        if o["simul.endval_steady"]:
            if lead == 0:
                raise ValueError("option endval_steady cannot be used on a purely backward or static model")
            recompute = True
        elif o.get("_shock_paths"):                 # perfect_foresight_solver.m: ~isempty(M_.shock_paths)
            recompute = True
        elif self.ss0 is not None:
            recompute = True
            tol = DYNARE_TOLF if o["simul.steady_tolf"] is None else float(o["simul.steady_tolf"])
            for j in range(lag + periods, rows):
                with np.errstate(all="ignore"):
                    r = _norm_inf(static_residuals(m, self.endo[j], self.exo[j], self.params))
                if not r <= tol:
                    recompute = False
                    break
        else:
            recompute = False
        if prev is None:
            shareorig, endoorig, exoorig = 1.0, self.endo, self.exo
        else:
            shareorig, endoorig = prev["sim1"]["share"], prev["sim1"]["endo"]
            exoorig = shareorig * self.exo + (1 - shareorig) * exobase
        max_share = o["simul.homotopy_max_completion_share"]
        completed, endo, exo, ss, xss, iteration, maxerror, solver_iter = self.homotopy(
            max_share, shareorig, endoorig, exoorig, endobase, exobase, recompute, periods)
        # oo_.exo_simul is left as perfect_foresight_setup built it unless the simulation fails
        out = dict(endo=endo, exo=self.exo, ss=self.ss, xss=self.xss, status=False, linearization=False,
                   marginal=False, share=completed, homotopy_iterations=iteration, iterations=solver_iter,
                   recompute=recompute, blocks=self.block_status)
        marg = o["simul.homotopy_marginal_linearization_fallback"]
        controlled = self.cp is not None
        if completed == 1:
            out.update(status=True)
            if recompute:
                out["ss"] = ss
            if controlled:
                out["exo"] = exo
        elif o["simul.homotopy_linearization_fallback"] and completed > 0:
            out["sim1"] = dict(endo=endo, exo=exo, share=completed, ss=ss, xss=xss)
            out["endo"] = endobase + (endo - endobase) / completed
            if recompute:
                out["ss"] = out["endo"][-1].copy()
            if controlled:
                out["exo"] = exobase + (exo - exobase) / completed
            maxerror = _maxerror(m, self.problem(out["ss"]), out["endo"], out["exo"], periods)
            out.update(status=True, linearization=True)
        elif marg > 0 and completed > marg:
            out["sim1"] = dict(endo=endo, exo=exo, share=completed, ss=ss, xss=xss)
            if prev is None:
                shareorig, endoorig, exoorig = 1.0, self.endo, self.exo
            else:
                shareorig, endoorig = prev["sim2"]["share"], prev["sim2"]["endo"]
                exoorig = shareorig * self.exo + (1 - shareorig) * exobase
            extra_share = completed - marg
            ok, e_endo, e_exo, e_ss, e_xss, e_cp = self.scenario(extra_share, shareorig, endoorig, exoorig, endobase,
                                                                 exobase, recompute, endo, ss, xss, periods, exo)
            if ok:
                e_endo, ok, _, _, e_exo = self.core(e_endo, e_exo, e_ss, e_xss, periods, e_cp)
            if not ok:
                share2, e_endo, e_exo, e_ss, e_xss, _, _, _ = self.homotopy(
                    extra_share, shareorig, endoorig, exoorig, endobase, exobase, recompute, periods)
                ok = share2 == extra_share
            if ok:
                out["sim2"] = dict(endo=e_endo, exo=e_exo, share=extra_share, ss=e_ss, xss=e_xss)
                out["endo"] = endo + (endo - e_endo) * (1 - completed) / marg
                if recompute:
                    out["ss"] = out["endo"][-1].copy()
                if controlled:
                    out["exo"] = exo + (exo - e_exo) * (1 - completed) / marg
                maxerror = _maxerror(m, self.problem(out["ss"]), out["endo"], out["exo"], periods)
                out.update(marginal=True)
            else:
                out.update(ss=ss, xss=xss, exo=exo)
            out["status"] = bool(ok)
        else:
            out.update(ss=ss, xss=xss, exo=exo)
        out["maxerror"] = maxerror
        return out


def _model_is_linear(model):
    """``model(linear)``: Model.linear (read from the .mod file, the preprocessor's JSON does not have it)."""
    return bool(getattr(model, "linear", False))


def _pfwee_information(model, ws, periods, datafile):
    """perfect_foresight_with_expectation_errors_setup.m: ``shocks_info[exo, real time, information
    time]`` and ``terminal_info[exo, information time]``."""
    nx = model.n_exo
    terminal = np.full((nx, periods), np.nan)
    shocks = np.full((nx, periods, periods), np.nan)
    if datafile:
        path = model.json_dir.parents[2] / datafile
        with open(path) as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        names = [s.strip() for s in lines[0].split(",")][1:]
        raw = np.array([[float(s) if s.strip() else np.nan for s in ln.split(",")[1:]] for ln in lines[1:]])
        if raw.shape[0] - 2 != periods:
            raise ValueError(f"the number of rows in {datafile} does not match the periods setting")
        for i, name in enumerate(names):
            j, p = model._ix[name], int(raw[0, i])
            shocks[j, p - 1:, p - 1] = raw[p:-1, i]
            terminal[j, p - 1] = raw[-1, i]
        return shocks, terminal
    terminal[:, 0] = ws.xss
    shocks[:, :, 0] = ws.xss[:, None]
    for j, p1, p2, val, typ in ws.det_shocks:
        if typ == "multiply_steady_state":
            val = ws.xss[j] * val
        elif typ == "multiply_initial_steady_state":
            if ws.xss0 is None:
                raise PerfectForesightError("option relative_to_initval of mshocks cannot be used without an endval block")
            val = ws.xss0[j] * val
        if p1 < 1 or p2 > periods:
            raise PerfectForesightError("a shock is dated outside the simulation")
        shocks[j, p1 - 1:p2, 0] = val
    for p in range(periods):
        if p > 0:
            terminal[:, p] = terminal[:, p - 1]
            shocks[:, :, p] = shocks[:, :, p - 1]
        for d in ws.learnt_endval:
            if d["learnt_in"] != p + 1:
                continue
            j, v = d["exo"], d["value"]
            if d["type"] == "level":
                terminal[j, p] = v
            elif d["type"] == "add":
                terminal[j, p] = terminal[j, p - 1] + v
            elif d["type"] == "multiply":
                terminal[j, p] = terminal[j, p - 1] * v
            else:
                raise ValueError(f"unknown type {d['type']} in endval(learnt_in=...)")
            shocks[j, p:, p] = terminal[j, p]
        for d in ws.learnt_shocks:
            if d["learnt_in"] != p + 1:
                continue
            j, v, sl = d["exo"], d["value"], slice(d["p1"] - 1, d["p2"])
            if d["p1"] < 1 or d["p2"] > periods:
                raise PerfectForesightError("a learnt shock is dated outside the simulation")
            if d["type"] == "level":
                shocks[j, sl, p] = v
            elif d["type"] == "add":
                shocks[j, sl, p] = shocks[j, sl, p - 1] + v
            elif d["type"] == "multiply":
                shocks[j, sl, p] = shocks[j, sl, p - 1] * v
            elif d["type"] == "multiply_steady_state":
                shocks[j, sl, p] = terminal[j, p] * v
            else:
                raise ValueError(f"unknown type {d['type']} in shocks(learnt_in=...)")
    return shocks, terminal


def _solve_pfwee(model, ws, periods, o, verbose, stacked, datafile, setup=None):
    """perfect_foresight_with_expectation_errors_solver.m.  ``setup`` = (shocks_info, terminal_info, endo_simul,
    exo_simul) as the setup command left them in oo_ (``pydyn.dynare()``: endo_simul is [periods x n_endo]);
    None builds them here."""
    lag, lead = model.info["maximum_lag"], model.info["maximum_lead"]
    if setup is None:
        shocks, terminal = _pfwee_information(model, ws, periods, datafile)
        ws_plain = ws
        saved = ws.det_shocks
        ws_plain.det_shocks = []                   # the setup command builds the paths without the shocks
        endo_simul, exo_simul = _make_paths(model, ws_plain, periods)
        ws.det_shocks = saved
    else:
        shocks, terminal = setup[0].copy(), setup[1].copy()
        endo_simul, exo_simul = setup[2].copy(), setup[3].copy()
    o = dict(o)
    if lead > 0:
        o["simul.endval_steady"] = True
    ss, xss = ws.ss.copy(), ws.xss.copy()
    ss0, xss0 = (ss.copy(), xss.copy()) if ws.ss0 is None else (ws.ss0, ws.xss0)
    const = bool(o["pfwee.constant_simulation_length"])
    cps = None
    if ws.controlled:                              # controlled_paths_by_period(M_, options_, info_period), every period
        if const:
            raise PerfectForesightError("Option constant_simulation_length is incompatible with "
                                        "perfect_foresight_controlled_paths or shock_paths+exogenize block")
        try:
            cps = [controlled_paths_by_period(model, ws, periods, q) for q in range(1, periods + 1)]
        except ValueError as exc:
            raise PerfectForesightError(str(exc)) from None
    info_period, increment, share0 = 1, 0, None
    out, solves = None, []
    marg = o["simul.homotopy_marginal_linearization_fallback"]
    while info_period <= periods:
        p = info_period - 1
        xss = terminal[:, p].copy()
        if const and increment > 0:
            endo_simul = np.vstack([endo_simul, np.tile(ss, (increment, 1))])
            exo_simul = np.vstack([exo_simul, np.full((increment, model.n_exo), np.nan)])
        endo = endo_simul[p:].copy()
        exo = exo_simul[p:].copy()
        sim_length = periods if const else periods - p
        known = periods - p
        exo[lag:lag + known] = shocks[:, p:, p].T
        exo[lag + known:] = xss
        prev = None
        if info_period > 1 and share0 is not None and share0 < 1 and marg > 0 and "sim1" in out and "sim2" in out:
            prev = {k: dict(endo=out[k]["endo"][increment:], exo=out[k]["exo"][increment:], share=out[k]["share"])
                    for k in ("sim1", "sim2")}
        cp = None
        if cps is not None and any(d["endogenize_id"] for d in cps[p][p:]):
            cp = cps[p][p:]                        # (otherwise [], as perfect_foresight_solver expects)
        sim = _Sim(model, ws.params, endo, exo, ss, xss, ss0, xss0, o, verbose, stacked, cp)
        out = sim.solve(sim_length, prev)
        out["solver"] = getattr(sim, "solver", "")
        solves.append((info_period, out["iterations"], out["maxerror"]))
        if not out["status"]:
            out["endo_full"], out["exo_full"] = endo_simul, exo_simul
            raise PerfectForesightError("perfect_foresight_with_expectation_errors_solver: failed to compute the solution "
                                        f"for information available at period {info_period}", out)
        if share0 is None:
            share0 = out["share"]
            o["simul.homotopy_max_completion_share"] = share0
        elif out["share"] != share0:
            raise PerfectForesightError("could not find a solution for information available at period "
                                        f"{info_period} with the same homotopy completion share as period 1")
        ss = out["ss"]
        endo_simul[p:] = out["endo"]
        exo_simul[p:] = out["exo"]
        increment = 1
        while (info_period + increment <= periods
               and np.array_equal(terminal[:, p], terminal[:, p + increment])
               and np.array_equal(shocks[:, p + increment:, p], shocks[:, p + increment:, p + increment])
               and (cps is None or cps[p][p + increment:] == cps[p + increment][p + increment:])):
            increment += 1
        info_period += increment
    out = dict(out)
    out.update(endo=endo_simul, exo=exo_simul, ss=ss, xss=xss, ss0=ss0, xss0=xss0, solves=solves,
               shocks_info=shocks, terminal_info=terminal, sim_length=sim_length)
    return out


def perfect_foresight(model, periods=None, params=None, exo=None, y_init=None, y_term=None,
                      guess=None, tol=None, maxit=None, *, steady=None, expectation_errors=None,
                      learnt_shocks=None, learnt_endval=None, raise_on_failure=True, verbose=False,
                      stacked=None, lmmcp_tolfun=None, lmmcp_maxiter=None, initval_series=None,
                      initval_options=None, histval_series=None, histval_options=None,
                      **options) -> PerfectForesightResult:
    """Deterministic simulation: Dynare's ``perfect_foresight_setup`` + ``perfect_foresight_solver``
    (or the ``perfect_foresight_with_expectation_errors`` pair).

    Everything is read from the .mod file and can be overridden:

    ``periods``, ``params``; ``exo`` (full path, ``maximum_lag + periods + maximum_lead`` rows),
    ``y_init`` / ``y_term`` (initial and terminal conditions), ``guess`` (``periods`` rows);
    ``tol`` or ``tolf`` (default: the file's ``tolf``, else Dynare's 1e-5),
    ``maxit``, ``tolx``, ``no_homotopy``, ``homotopy_initial_step_size``, ``homotopy_min_step_size``,
    ``homotopy_step_size_increase_success_count``, ``homotopy_max_completion_share``,
    ``homotopy_linearization_fallback``, ``homotopy_marginal_linearization_fallback``,
    ``homotopy_exclude_varexo``, ``linear_approximation``, ``endogenous_terminal_period``,
    ``lmmcp``, ``endval_steady``, ``endval_steady_nocheck``, ``steady_tolf``,
    ``constant_simulation_length``, ``stack_solve_algo``.

    ``steady``: None follows the .mod file when it has a ``perfect_foresight_setup`` command (a
    ``steady`` command after ``initval``/``endval`` makes the path start from/end at a steady state,
    otherwise the values of the block are used as they are), and computes the steady states when
    the file has no such command; True always computes them; False never does.

    ``expectation_errors``: None follows the file; with ``learnt_shocks`` (dicts with ``learnt_in``,
    ``var``, ``periods``, ``value`` and optionally ``type``: level, add, multiply,
    multiply_steady_state) and ``learnt_endval`` (``learnt_in``, ``var``, ``value``, ``type``) news
    can be added from Python: the counterpart of ``shocks(learnt_in=...)`` / ``endval(learnt_in=...)``.

    With complementarity conditions in the model and the ``lmmcp`` option the stacked problem is
    solved with the LMMCP algorithm (``lmmcp_tolfun``: tolerance on the 2-norm of its merit vector,
    default sqrt(eps) as in Dynare, where ``tolf`` and ``maxit`` are not used for this solver).

    ``initval_file`` / ``histval_file`` statements and ``perfect_foresight_setup(datafile=...)`` read
    .m, .mat and .csv files (options first_obs, last_obs, nobs, first_simulation_period,
    last_simulation_period as numbers). From Python: ``initval_series`` / ``histval_series`` (a dict
    name -> 1-d array, or the name of such a file) with ``initval_options`` / ``histval_options``
    (the same options as a dict) act like those statements placed just before the setup command.

    Raises ``PerfectForesightError`` when no solution is found (``raise_on_failure=False`` returns
    the result with ``status`` False instead, like Dynare).
    """
    if tol is not None:
        options.setdefault("tolf", tol)
    if maxit is not None:
        options["maxit"] = maxit
    if periods is not None:
        options["periods"] = periods
    ws = _replay(model, params, steady, learnt_shocks or (), learnt_endval or ())
    for data, opts, caller in ((initval_series, initval_options, "INITVAL"), (histval_series, histval_options, "HISTVAL")):
        if data is None:
            if opts is not None:
                raise ValueError(f"{caller.lower()}_options given without {caller.lower()}_series")
            continue
        _opt.check_names(opts or (), ("datafile", "filename", "series", "nobs", "first_obs", "last_obs", "first_simulation_period",
                                      "last_simulation_period"), f"{caller.lower()}_options")
        opts = dict(opts or {})
        if isinstance(data, dict):
            src = data
        else:
            src, opts["datafile"] = None, str(data)
        if caller == "INITVAL":
            ws.initval_series, ws.initval_periods = histvalf_initvalf(model, caller, opts, src)
        else:
            _histvalf(model, ws, opts, src)
    pfwee = ws.pfwee if expectation_errors is None else bool(expectation_errors)
    if expectation_errors is None and (learnt_shocks or learnt_endval):
        pfwee = True
    if not pfwee and (ws.learnt_shocks or ws.learnt_endval) and ws.has_setup:
        _opt.warn_once(model, "shocks(learnt_in=...) / endval(learnt_in=...) blocks are only used by the "
                              "perfect_foresight_with_expectation_errors commands; they are ignored here, as in Dynare")
    o = _resolve_options(model, pfwee, options)
    if o["periods"] is None:
        o["periods"] = _statement_options(model, "perfect_foresight_setup").get("periods") or \
            _statement_options(model, "perfect_foresight_with_expectation_errors_setup").get("periods")
    if options.get("datafile") and not pfwee:         # perfect_foresight(model, datafile=...): as in the setup command
        ws.initval_series, ws.initval_periods = histvalf_initvalf(model, "INITVAL", {"datafile": options["datafile"]})
    if o["periods"] is None and ws.initval_periods is not None:
        o["periods"] = ws.initval_periods                 # options_.periods set by initval_file
    sim_periods, first_date, last_date = simulation_periods(o)      # dates: first/last_simulation_period
    if o["periods"] is None and sim_periods is not None:
        o["periods"] = sim_periods
    _undate(ws, first_date, last_date)
    if o["periods"] is None:
        raise ValueError("periods not given and not set in the .mod file")
    T = int(o["periods"])
    o["linear"] = _model_is_linear(model)
    if lmmcp_tolfun is not None:
        o["lmmcp.tolfun"] = float(lmmcp_tolfun)
    else:
        try:                                         # options_.lmmcp.TolFun = ... written in the .mod file
            o["lmmcp.tolfun"] = float(model.matlab_options["lmmcp"]["TolFun"])
        except Exception:  # noqa: BLE001
            pass
    if lmmcp_maxiter is not None:
        o["lmmcp.maxiter"] = int(lmmcp_maxiter)
    if has_complementarity(model) and not o["lmmcp.status"]:
        _opt.warn_once(model, "the model has complementarity conditions but perfect_foresight_solver is used without "
                              "the lmmcp option: as in Dynare the conditions are ignored and the unconstrained path "
                              "is computed (pass lmmcp=True to impose them)")
    info = model.info
    lag, lead = info["maximum_lag"], info["maximum_lead"]
    if pfwee:
        if exo is not None or y_init is not None or y_term is not None or guess is not None:
            raise NotImplementedError("exo, y_init, y_term and guess cannot be combined with expectation errors")
        out = _solve_pfwee(model, ws, T, o, verbose, stacked, o["datafile"])
        ss0, xss0 = out["ss0"], out["xss0"]
    else:
        endo, x = _make_paths(model, ws, T)
        rows = lag + T + lead
        if exo is not None:
            x = np.array(exo, float)
            if x.shape != (rows, model.n_exo):
                raise ValueError(f"exo must have shape ({rows}, {model.n_exo})")
        if y_init is not None:
            if not lag:
                raise ValueError("the model has no lag: there is no initial condition")
            endo[:lag] = np.asarray(y_init, float)
        if y_term is not None:
            if not lead:
                raise ValueError("the model has no lead: there is no terminal condition")
            endo[lag + T:] = np.asarray(y_term, float)
        if guess is not None:
            g = np.asarray(guess, float)
            if g.shape != (T, model.n_endo):
                raise ValueError(f"guess must have shape ({T}, {model.n_endo})")
            endo[lag:lag + T] = g
        cp = controlled_paths_by_period(model, ws, T)
        sim = _Sim(model, ws.params, endo, x, ws.ss, ws.xss, ws.ss0, ws.xss0, o, verbose, stacked, cp)
        out = sim.solve(T)
        out["solver"] = getattr(sim, "solver", "")
        ss0, xss0 = ws.ss0, ws.xss0
    extra = {k: out[k] for k in ("solves", "shocks_info", "terminal_info", "recompute") if k in out}
    extra["tolf"] = o["dynatol.f"]
    res = PerfectForesightResult(
        endo=out["endo"], exo=out["exo"], iterations=int(out["iterations"] or 0), max_residual=float(out["maxerror"]),
        status=bool(out["status"]), endo_names=list(model.endo_names), exo_names=list(model.exo_names), periods=T,
        maximum_lag=lag, maximum_lead=lead, steady_state=out["ss"], initial_steady_state=ss0,
        exo_steady_state=out["xss"], initial_exo_steady_state=xss0, params=ws.params,
        homotopy_completion_share=float(out["share"]), homotopy_iterations=int(out["homotopy_iterations"]),
        homotopy_linearization=bool(out["linearization"]), homotopy_marginal_linearization=bool(out["marginal"]),
        solver=out.get("solver", ""), info=extra)
    if not res.status and raise_on_failure:
        raise PerfectForesightError(
            f"failed to solve the perfect foresight model (max residual {res.max_residual:.2e} after "
            f"{res.iterations} iterations of the last attempt, homotopy completed {res.homotopy_completion_share:.3g} "
            f"of the shocks in {res.homotopy_iterations} iterations)", res)
    return res


def unanticipated_shocks(model, surprises, periods=None, **kw) -> PerfectForesightResult:
    """A sequence of unanticipated shocks: ``surprises`` is a list of ``(period, {exo: value})``;
    each shock hits in ``period`` and is learnt in that same period (agents expect the exogenous
    variables to stay at their steady state afterwards). Shorthand for
    ``perfect_foresight(model, learnt_shocks=[...])``, i.e. Dynare's ``shocks(learnt_in=p)`` blocks
    with ``perfect_foresight_with_expectation_errors_solver``."""
    learnt = [dict(learnt_in=int(p), var=name, periods=int(p), value=float(v), type="level")
              for p, shocks in surprises for name, v in shocks.items()]
    return perfect_foresight(model, periods, learnt_shocks=learnt, expectation_errors=True, **kw)


# reachable as attributes of the function too: ``pydyn.perfect_foresight`` is the function, which
# hides this module in the package namespace
perfect_foresight.Result = PerfectForesightResult
perfect_foresight.unanticipated_shocks = unanticipated_shocks
perfect_foresight.lmmcp = lmmcp
perfect_foresight.complementarity_conditions = complementarity_conditions
perfect_foresight.exo_path = exo_path
