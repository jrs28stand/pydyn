# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# The order of operations and the fields written follow Dynare 7.2 (matlab/steady.m, matlab/check.m,
# matlab/stochastic_solver/stoch_simul.m, irf.m, simult.m, matlab/moments/*.m; Copyright (C) Dynare Team,
# GPL-3.0-or-later).
"""Dynare's commands on the live workspace of :mod:`pydyn.results`: each calls the existing pydyn function and
writes what Dynare writes into ``M_``, ``options_`` and ``oo_`` (names, shapes and orientation included)."""
from __future__ import annotations

import warnings

import numpy as np

from . import dseries as _ds
from . import matlab as _ml
from .figures import _together
from .matlab import Cell, MatlabError, Struct, Unsupported, farr, _F
from .model import ModelError
from .perturbation import BlanchardKahnError, LoglinearError, SolverOptionError, dr_ordering
from .steady import SteadyStateError


def cp_used(cp):
    return bool(cp)


def controlled_paths_struct(cp):
    """``controlled_paths_by_period(M_, options_)``: a periods x 1 struct array (ids from 1, ``[]`` where nothing is controlled)."""
    R = _R()
    fields = ("exogenize_id", "endogenize_id", "values", "learnt_in")
    one = {"exogenize_id": 1.0, "endogenize_id": 1.0}
    elems = [Struct((f, R.row(np.asarray(d[f], float) + one.get(f, 0.0))) for f in fields) for d in cp]
    return _ml.struct_array((len(cp), 1), elems, list(fields))


def block_status_struct(status):
    """``per_block_status`` of solve_block_decomposed_problem.m: a 1 x nblocks struct array, ``[]`` in the blocks after a failed one."""
    R = _R()
    fields = ("success", "error", "iterations", "iter")             # Dynare declares 'iterations' and fills 'iter'
    elems = [Struct((f, R.empty()) for f in fields) for _ in status]
    for e, s in zip(elems, status):
        if s is None:
            continue
        e["success"], e["error"] = np.bool_(bool(s["success"])), _F(float(s["error"]))
        if s["iter"] is not None:
            e["iter"] = _F(float(s["iter"]))
    return _ml.struct_array((1, len(status)), elems, list(fields))


def _R():
    from . import results
    return results


def _pfmod():
    import importlib
    return importlib.import_module(__package__ + ".perfect_foresight")      # the package attribute is the function


def _hessian_eq_zero(model):
    from .optimal_policy import _hessian_eq_zero as f
    return f(model)


class CommandsMixin:
    """Methods of :class:`pydyn.results.Results` that run Dynare's commands."""

    # ------------------------------------------------------------------ option access
    def opt(self, name, default=None):
        """options_.<name> as a Python value (``default`` when absent or empty)."""
        R = _R()
        v = R.struct_get(self.options_, name)
        if v is None or (isinstance(v, np.ndarray) and v.size == 0) or (isinstance(v, str) and not v):
            return default
        return R.py_value(v)

    def _opt_scalar(self, name):
        """options_.<name> as a float (or the flag as a bool: 0/1 is a float too), None if unset."""
        v = self.opt(name)
        if v is None:
            return None
        v = np.ravel(v)
        return float(v[0]) if v.size else None

    def opt_raw(self, name):
        return _R().struct_get(self.options_, name)

    def opt_flag(self, name):
        v = self.opt(name, False)
        return bool(v[0]) if isinstance(v, list) and v else bool(v)

    def _info_error(self, command, exc):
        """The ResultsError of Dynare's ``print_info``: get_error_message's text for the info vector the exception carries
        (pydyn.dynare_errors), pydyn's own text where it carries none."""
        from .dynare_errors import get_error_message, info_from_exception
        R = _R()
        info = info_from_exception(exc)
        if info is None or not info[0]:
            return R.ResultsError(f"{command}: {exc}", matlab_message=str(exc))
        q = self.opt("qz_zero_threshold", None)
        msg = get_error_message(info, {"linear": float(self.opt_flag("linear")), "qz_zero_threshold": 1e-6 if q is None else q},
                                list(self.model.param_names))
        return R.ResultsError(f"{command}: {msg}{getattr(exc, 'advice', '')}", matlab_message=msg)

    def _refresh_options(self, st):
        """Write the statement's options into options_ and let the model's option dicts follow."""
        self.write_options(st.get("options"))
        self._pull_options()

    # ------------------------------------------------------------------ steady
    def st_steady(self, st):
        """``steady``: oo_.steady_state (and M_.params, where a steady-state file or block sets parameters)."""
        R = _R()
        m = self.model
        if st.get("options"):
            m._accumulate_options("steady", st["options"])
        self._refresh_options(st)
        self.pull()
        mode = int(self._opt_scalar("homotopy_mode") or 0)
        if st.get("options", {}).get("homotopy_mode"):
            self._homotopy_left = mode
        elif mode and mode == getattr(self, "_homotopy_left", None):
            # options_.homotopy_mode stays for the later steady commands of the file, which walk again in Dynare.  (A value that
            # the file itself assigns to options_.homotopy_mode, other than the one left there, is a request: it is honoured)
            from .dynare_bugs import dynare_bug
            if not dynare_bug("homotopy-mode-persists", getattr(m, "_replicate_dynare_bugs", False), m):
                mode = 0
        if mode:
            self._homotopy_walk(self._homotopy_plan(), mode)
            self.push()
            self.push_steady()
            self.pull()
        self.compute_steady(command=True)
        self.print_steady_state()

    def _homotopy_plan(self):
        """``hv`` of steady.m: the rows of options_.homotopy_values, with ``from_initval_to_endval`` a row for every other exogenous
        variable, from its value before the endval block to the present one."""
        R = _R()
        m = self.model

        def stop(msg):
            raise R.ResultsError(f"steady: {msg}", matlab_message=msg)
        hv = R.struct_get(self.options_, "homotopy_values")
        if hv is None:
            stop("STEADY: a homotopy_setup block must be present when the homotopy_mode option is specified")
        if self._steadystate_flag():
            stop("STEADY: Can't use homotopy when providing a steady state external file")
        hv = np.asarray(farr(hv), float).reshape(-1, 4)
        names = {4: ("p", list(m.param_names)), 1: ("x", list(m.exo_names)), 2: ("x", list(m.exo_det_names))}
        plan = [{"kind": names[int(t)][0], "name": names[int(t)][1][int(k) - 1], "old": float(a), "new": float(b)}
                for t, k, a, b in hv.tolist()]
        if self.opt_flag("homotopy_from_initval_to_endval"):
            x0 = np.asarray(farr(self.oo_["initial_exo_steady_state"]), float).ravel(order="F")
            if not x0.size:
                stop("HOMOTOPY_SETUP: the from_initval_to_endval option cannot be used without an endval block")
            given = {d["name"] for d in plan}
            plan += [{"kind": "x", "name": v, "old": float(a), "new": float(m._oo.get(v, 0.0))}
                     for v, a in zip(m.exo_names, x0) if v not in given]
        return plan

    def _homotopy_walk(self, plan, mode):
        """``homotopy1/2/3`` of steady.m: the steady state is computed along the path from the initial to the final values."""
        from . import homotopy_steady as _hs
        from .steady import SteadyStateError, steady_state
        R = _R()
        m = self.model
        steps = int(self._opt_scalar("homotopy_steps") or 0)
        algo = int(self.opt("solve_algo", 4))

        def get(kind, name):
            return float(m.params[m._ip[name]]) if kind == "p" else float(m._oo.get(name, 0.0))

        def put(kind, name, v):
            if kind == "p":
                m.params[m._ip[name]] = v
            else:
                m._oo[name] = m.initval[name] = float(v)

        def evaluate():
            xs = np.array([m._oo.get(v, 0.0) for v in m.exo_names], float)
            ys0 = np.array([m._oo.get(v, 0.0) for v in m.endo_names], float)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ys, p = steady_state(m, params=m.params.copy(), exo=xs, guess=ys0, solve_algo=algo)
            except SteadyStateError as exc:
                ys = getattr(exc, "ys", None)
                if mode != 3 and ys is not None:              # homotopy1/2 write the point of a failed step into oo_.steady_state
                    m._oo.update(zip(m.endo_names, np.asarray(ys, float).tolist()))
                return False
            m.params[:] = p
            for name, v in zip(m.endo_names, ys):
                m._oo[name] = float(v)
            return True

        def save():
            return (m.params.copy(), {n: m._oo.get(n, 0.0) for n in [*m.exo_names, *m.exo_det_names]},
                    {n: m._oo.get(n, 0.0) for n in m.endo_names})

        def restore(snap):
            m.params[:] = snap[0]
            for d in snap[1:] if mode == 3 else snap[1:2]:
                for n, v in d.items():
                    m._oo[n] = float(v)
            for n, v in snap[1].items():
                m.initval[n] = float(v)

        values = [{k: d[k] for k in ("kind", "name", "old", "new")} for d in plan]
        ops = _hs.Ops(get=get, set=put, evaluate=evaluate, save=save, restore=restore)
        try:
            code = _hs.MODES[mode](values, steps, ops)
        except ValueError as exc:
            raise R.ResultsError(f"steady: {exc}") from None
        if code:
            if not self.opt_flag("homotopy_force_continue"):
                raise R.ResultsError("steady: Homotopy step failed", matlab_message="Homotopy step failed")

    def compute_steady(self, command=True):
        """Dynare's evaluate_steady_state at the live calibration; writes oo_.steady_state and M_.params."""
        from .steady import SteadyStateError, steady_state
        from .perfect_foresight import steady_command_algo
        R = _R()
        m = self.model
        algo = self.opt("solve_algo", 4)
        xs = np.array([m._oo.get(v, 0.0) for v in m.exo_names], float)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ys, p = steady_state(m, params=m.params.copy(), exo=xs, solve_algo=int(algo))     # Dynare's evaluate_steady_state also runs the solver for resol/estimation (not pydyn's polishing search)
        except SteadyStateError as exc:
            # steady.m: print_info(info, options_.noprint); under noprint Dynare goes on with oo_.steady_state and M_.params as
            # evaluate_steady_state returned them (pydyn has them for the numerical search and the steady-state file / block
            # checks: info 19, 21, 22; other failures still stop)
            failed = getattr(exc, "ys", None)
            if not (command and self.opt_flag("noprint") and failed is not None and failed.size == m.n_endo):
                raise self._info_error("steady", exc) from None
            ys = failed
            p = np.asarray(getattr(exc, "params", m.params), float).copy()
        m.params[:] = p
        for name, v in zip(m.endo_names, ys):
            m._oo[name] = float(v)
        self.push()
        self.push_steady()
        return ys

    # ------------------------------------------------------------------ check
    def st_check(self, st):
        """The driver's ``oo_.dr.eigval = check(M_, options_, oo_);``"""
        self._refresh_options(st)
        self.pull()
        eig, _, info = self.compute_check()
        self.print_check(eig, info)
        R = _R()
        dr = self.oo_.get("dr")
        self.set_oo("dr", R.struct_set(dr if isinstance(dr, Struct) else Struct(), "eigval", R.col(eig, True)))

    def compute_check(self):
        """check.m at the live structs: ``(eigenvalues, result, info)``."""
        from .dynare_errors import info_vector
        from .perturbation import first_order
        m = self.model
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sol = first_order(m, qz_criterium=self._qz(), aim=False)     # check.m: resol(1, ...), task 1: never AIM
        except (BlanchardKahnError, SteadyStateError, LoglinearError) as exc:
            # check.m: print_info(info, 0) for every failure but the Blanchard-Kahn conditions (3, 4) and QZ's (2, after the
            # eigenvalues are displayed).  resol(1, ...) returns from dyn_first_order_solver.m after the Blanchard-Kahn test (task 1):
            # the rank condition (info 5) is not an error there, only dr.full_rank = 0 ("The rank condition is NOT verified."),
            # and check goes on (checked with Octave 8.4)
            eig = getattr(exc, "eigenvalues", None)
            if eig is None and isinstance(getattr(exc, "partial", None), dict):
                eig = exc.partial.get("eigval")
            info = info_vector(exc) or (None,)
            if eig is None or info[0] not in (3, 4, 5):
                raise self._info_error("check", exc) from None
            return self._eigval(eig), False, (0.0,) if info[0] == 5 else info
        return self._eigval(sol.eigenvalues), True, (0.0,)

    def _qz(self):
        q = self.opt("qz_criterium")
        return float(q) if q is not None and not isinstance(q, list) else 1.0 + 1e-6

    @staticmethod
    def _eigval(eig):
        e = np.asarray(eig)
        from . import reflapack as _rl
        if _rl.exact():                     # Octave mode: mjdgges's alpha./beta as Dynare stores them (huge, or Inf where beta = 0)
            return e
        big = np.abs(e) > 1e15
        if np.any(big):
            e = e.copy() if np.iscomplexobj(e) else e.astype(float)
            e[big] = np.where(e[big].real > 0, np.inf, -np.inf)
        return e

    # ------------------------------------------------------------------ stoch_simul
    def st_stoch_simul(self, st):
        # the preprocessor's StochSimulStatement::writeOutput: "options_.k_order_solver = true;" before the options when the
        # statement sets k_order_solver or order >= 3 (#844); the flag stays for the later commands (an estimation at order 2
        # then solves with k_order_pert as well)
        so = st.get("options") or {}
        try:
            o3 = int(float(np.ravel(so.get("order", 0))[0])) >= 3
        except (TypeError, ValueError):
            o3 = False
        if o3 or str(so.get("k_order_solver", "")).lower() in ("true", "1"):
            self.set_options("k_order_solver", np.bool_(True))
        self._refresh_options(st)
        self.pull()
        self.stoch_simul_run(list(st.get("symbol_list") or []))

    def _undo_logged_steady(self):
        """stoch_simul.m (lines 103-107): a steady state logged by an earlier stoch_simul is undone first.  Dynare goes by
        options_.logged_steady_state, which stays 1 once a loglinear stoch_simul has run, whatever oo_ holds since."""
        rep = bool(getattr(self.model, "_replicate_dynare_bugs", False))
        if not self.ss_is_logged():
            if self._flag_kept or self.ss_flag():
                from .dynare_bugs import dynare_bug
                if dynare_bug("loglinear-flag-not-cleared", rep, self.model):
                    self._exp_steady(np.ones(self.model.n_endo, bool))
                    return
                self._flag_kept = False
                self.set_options("logged_steady_state", _F(0.0))
            return
        # Dynare takes the exponential of every variable, the auxiliary variables of exogenous leads and lags (never logged) included
        k = self.log_variable_mask()
        if not k.all():
            from .dynare_bugs import dynare_bug
            if dynare_bug("loglinear-flag-not-cleared", rep, self.model):
                k = np.ones(self.model.n_endo, bool)
        self._exp_steady(k)
        self._flag_kept = True
        self._clear_logged_flag()

    def _clear_logged_flag(self):
        """options_.logged_steady_state = 0, except in replicate mode: Dynare leaves it at 1 (bug loglinear-flag-not-cleared, which
        warns where the flag does harm)."""
        if not getattr(self.model, "_replicate_dynare_bugs", False):                  # bookkeeping of the flag only
            self.set_options("logged_steady_state", _F(0.0))

    def _exp_steady(self, k):
        R = _R()
        ss = np.asarray(farr(self.oo_["steady_state"]), float).ravel(order="F").copy()
        dr = self.oo_.get("dr")
        with np.errstate(over="ignore"):
            if isinstance(dr, Struct) and "ys" in dr:
                y = np.asarray(farr(dr["ys"]), float).ravel(order="F").copy()
                y[k] = np.exp(y[k])
                self.set_oo("dr.ys", R.col(y))
            ss[k] = np.exp(ss[k])
        self.set_oo("steady_state", R.col(ss))               # also ends the logged state

    def _estimation_init_logged(self):
        """The logged steady state at a command that reaches dynare_estimation_init.m without going through dynare_estimation.m
        (calib_smoother's evaluate_smoother.m, prior's cli/prior.m, a direct call): Dynare does not undo it (registered bug
        ``estimation-init-logged-steady-state``).  pydyn undoes it (the steady state is solved from the levels); with
        ``replicate_dynare_bugs`` it is kept and True is returned: the caller then runs :meth:`_estimation_init_steady_from_logged`."""
        from .dynare_bugs import dynare_bug
        if not self.ss_is_logged():
            self._clear_logged_flag()
            return False
        if dynare_bug("estimation-init-logged-steady-state",
                                              getattr(self.model, "_replicate_dynare_bugs", False), self.model):
            return True
        self._undo_logged_steady()
        return False

    def _estimation_init_steady_from_logged(self, command, params):
        """dynare_estimation_init.m (line 512) with the logged oo_.steady_state as the starting point (replicate path): the
        steady state at ``params``, stored in oo_.steady_state (options_.logged_steady_state stays 1, as in Dynare); a failure is
        Dynare's line and print_info(info, 0)."""
        from .steady import SteadyStateError, steady_state
        R = _R()
        m = self.model
        raw = np.asarray(farr(self.oo_.get("steady_state", np.zeros((self.model.n_endo, 1)))), float).ravel(order="F")
        xs = np.array([m._oo.get(v, 0.0) for v in m.exo_names], float)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ys, _ = steady_state(m, params=np.asarray(params, float).copy(), guess=raw, exo=xs,
                                     solve_algo=int(self.opt("solve_algo", 4)))
        except SteadyStateError as exc:
            print("\ndynare_estimation_init:: The steady state at the initial parameters cannot be computed.")
            raise self._info_error(command, exc) from None
        for name, v in zip(m.endo_names, ys):
            m._oo[name] = float(v)
            m.initval[name] = float(v)
        self.set_oo("steady_state", R.col(ys))
        self._last_ss = (np.asarray(ys, float).copy(), self._last_ss[1] if self._last_ss else np.zeros(0))

    def ss_flag(self):
        v = self.options_.get("logged_steady_state")
        return v is not None and bool(np.asarray(farr(v), float).ravel()[0])

    def _log_steady(self):
        """stoch_simul.m (lines 111-115): with loglinear, oo_.dr.ys and oo_.steady_state are logged for display."""
        R = _R()
        k = self.log_variable_mask()
        dr = self.oo_["dr"]
        y = np.asarray(farr(dr["ys"]), float).ravel(order="F").copy()
        y[k] = np.log(y[k])
        self.set_oo("dr.ys", R.col(y))
        ss = np.asarray(farr(self.oo_["steady_state"]), float).ravel(order="F").copy()
        ss[k] = np.log(ss[k])
        self.I.globals["oo_"] = R.struct_set(self.oo_, "steady_state", R.col(ss))     # not set_oo: the flag stays on
        self._last_ss = (ss.copy(), self._last_ss[1] if self._last_ss else np.zeros(0))
        self._ss_logged = True
        self.set_options("logged_steady_state", _F(1.0))

    def _reduction_spec(self, order):
        """``dr=cycle_reduction`` / ``dr=logarithmic_reduction`` (options_.dr_cycle_reduction, options_.dr_logarithmic_reduction,
        their ``_tol`` and ``_maxiter``) as :func:`pydyn.perturbation.solve_linear_re` takes them, or None for QZ.  As in
        dyn_first_order_solver.m the cycle reduction wins if both flags are set (the flags persist from one stoch_simul to the
        next), and ``aim_solver`` is tried first (stochastic_solvers.m).  At order 2 the reduction replaces the QZ of the first-order
        part of ``dyn_second_order_solver.m``'s solution (:mod:`pydyn.second_order`); the k-order library cannot take it (an error with
        ``k_order_solver``, as in Dynare)."""
        R = _R()
        cr, lr = self.opt_flag("dr_cycle_reduction"), self.opt_flag("dr_logarithmic_reduction")
        if not (cr or lr) or (order == 1 and self.opt_flag("aim_solver")) or self.opt_flag("discretionary_policy"):
            return None
        if order == 1 and not self.model.info["maximum_endo_lead"]:   # stochastic_solvers.m: its code for backward models solves nothing
            return None
        kind = "cycle" if cr else "logarithmic"
        if self.opt_flag("k_order_solver") or order >= 3:             # k_order_pert.m (the preprocessor sets k_order_solver for order > 2)
            raise R.ResultsError(f"stoch_simul: Option dr={kind}_reduction is not compatible with k_order_solver")
        base = f"dr_{kind}_reduction"
        tol, maxiter = self.opt(base + "_tol"), self.opt(base + "_maxiter")
        spec = {"kind": kind, "tol": float(np.ravel(tol)[0]), "maxiter": float(np.ravel(maxiter)[0])}
        # Dynare 7.2's mex cycle_reduction checks the residual whenever it is given max_it (its fifth argument doubles as the
        # "check" object), which dyn_first_order_solver.m always does: reproduced only under replicate_dynare_bugs
        spec["check"] = bool(kind == "cycle" and getattr(self.model, "_replicate_dynare_bugs", False))
        spec["dynare_call"] = kind == "cycle"      # a residual above the tolerance is then a case of the Dynare bug (warned about)
        spec["replicate"] = bool(getattr(self.model, "_replicate_dynare_bugs", False))      # a logarithmic reduction without solution
        return spec

    def _set_reduction_default(self, kind):
        """``estimation`` and ``osr``: every first-order solve of the statement runs ``options_.dr_cycle_reduction`` /
        ``dr_logarithmic_reduction`` (set by ``dr=`` of this statement or left by an earlier one), as dyn_first_order_solver.m
        reads them (``model._reduction_default``: :func:`pydyn.perturbation.first_order`, :meth:`Estimation._solve_from_steady_state`).
        ramsey_policy goes through :meth:`stoch_simul_run`; discretionary_policy_1.m replaces the solver and ignores ``dr=``.  At
        order >= 2 pydyn's solutions come from the k-order library, which cannot start from a reduction-based first-order
        solution: refused."""
        R = _R()
        self.model._reduction_default = None
        spec = self._reduction_spec(1)
        if spec is not None and int(self._opt_scalar("order") or 1) >= 2:
            raise R.ResultsError(f"<{kind}>: dr={spec['kind']}_reduction at order >= 2 is not available (pydyn's order-2 solutions "
                                 "here come from the k-order library, which cannot start from a reduction-based first-order solution)")
        self.model._reduction_default = spec

    def _dynare_second_order(self, order, reduction):
        """True if the order-2 solution comes from Dynare's MATLAB solver (dyn_second_order_solver.m) rather than the C++ k-order
        library: never with ``k_order_solver`` (set in the .mod file, or by the preprocessor for order > 2); always with
        ``dr=cycle_reduction``/``logarithmic_reduction`` (the library takes no reduction-based first-order solution); otherwise
        as ``pydyn.dynare(order2_solver=...)`` says."""
        from .second_order import resolve_order2_solver
        if order != 2 or self.opt_flag("k_order_solver"):
            return False
        return reduction is not None or resolve_order2_solver(self.model) == "dynare"

    @staticmethod
    def _keep_dr_fields(old, new):
        """resol.m preserves these fields of its dr argument."""
        if isinstance(old, Struct) and isinstance(new, Struct):
            for k in ("restrict_var_list", "restrict_columns", "obs_var"):
                if k in old and k not in new:
                    new[k] = old[k]

    def _check_model(self):
        """check_model.m on the live M_ (Dynare's errors)."""
        from .estimation import _consistent_covariances
        M = self.M_
        for name, neg, cov in (("Sigma_e", "negative shock variances", "structural errors"),
                               ("H", "negative measurement error variances", "measurement errors")):
            S = np.atleast_2d(np.asarray(farr(M[name]), float))
            if np.any(np.diag(S) < 0):
                msg = f"You have specified {neg}. That is not allowed."
            elif S.size and not _consistent_covariances(S):
                msg = (f"The specified covariances for the {cov} are not consistent with the variances as they imply a "
                       "correlation larger than +-1")
            else:
                continue
            raise _R().ResultsError(f"stoch_simul: {msg}", matlab_message=msg)
        from .skew_normal import BOUND
        if (np.abs(self.model.Skew_e[:, 3]) > BOUND).any():
            msg = f"Skewness parameters are larger than theoretical bound of skew normal distribution of ±{BOUND:f}."
            raise _R().ResultsError(f"stoch_simul: {msg}", matlab_message=msg)

    @staticmethod
    def _k_order_failure(exc, ys):
        """k_order_pert.m: any error of the k-order solver, the Blanchard-Kahn conditions included, is info 9, and its message is
        shown (options_.verbosity)."""
        from .korder import KOrderError
        if not isinstance(exc, KOrderError) or exc.info is None:
            print(exc)
            err = KOrderError(str(exc))
            err.info = (9.0,)
            exc = err
        exc.ys, exc.partial = ys, None
        return exc

    def _resol(self, order):
        """resol(0, M_, options_, ...) (or discretionary_policy_1) at the live structs and ``order`` (local_order): ``(oo_.dr, the
        rules as pydyn's functions take them, the first-order solution, exception)``; where Dynare returns an info code, the
        exception that carries it, with the ``dr`` resol returns.  An ``error()`` of Dynare's solver is raised."""
        R = _R()
        from .korder import KOrderError, k_order
        from .optimal_policy import OptimalPolicyError
        from .second_order import second_order
        from .perturbation import first_order, check_aim_solver
        m = self.model
        pruning, loglinear = self.opt_flag("pruning"), self.opt_flag("loglinear")
        disc = self.opt_flag("discretionary_policy")
        kos = self.opt_flag("k_order_solver") and not disc
        qz = self._qz()
        dres = sol = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            try:
                if disc:
                    dres = self._discretionary_solution(qz)
                    dr = dres.dr
                    sol = type("DiscSol", (), {"params": np.asarray(dr["params"], float)})
                else:
                    # stochastic_solvers.m / k_order_pert.m: aim_solver with order >= 2, or with k_order_solver (``order`` is
                    # already local_order here)
                    check_aim_solver(m, order, k_order_solver=self.opt_flag("k_order_solver"))
                    reduction = self._reduction_spec(order)
                    sol = first_order(m, qz_criterium=qz, loglinear=loglinear, reduction=reduction)
                    dr = sol.as_dr()
                if (order >= 2 or kos) and not disc:
                    if self._dynare_second_order(order, reduction):
                        # stochastic_solvers.m without k_order_solver: dyn_first_order_solver.m + dyn_second_order_solver.m
                        dr = second_order(m, sol=sol, pruning=pruning, loglinear=loglinear)
                    else:
                        dr = k_order(m, order=order, pruning=pruning, k_order_solver=kos)
                    dr["order"] = order
            except (BlanchardKahnError, SteadyStateError) as exc:
                if getattr(exc, "dynare_error", False):
                    raise self._info_error("stoch_simul", exc) from None
                if kos and isinstance(exc, BlanchardKahnError):
                    exc = self._k_order_failure(exc, (exc.partial or {}).get("ys"))
                return self._failed_dr(exc, qz), None, None, exc
            except OptimalPolicyError as exc:                    # discretionary_policy_1.m's info codes
                if getattr(exc, "info", None) is None:
                    raise R.ResultsError(f"stoch_simul: {exc}", matlab_message=str(exc)) from None
                return self._set_state_space(self.oo_.get("dr")), None, None, exc
            except LoglinearError as exc:
                return self._failed_dr(exc, qz), None, None, exc
            except SolverOptionError as exc:                     # an error() of Dynare's solver, whatever noprint says
                raise R.ResultsError(f"stoch_simul: {exc}", matlab_message=getattr(exc, "matlab_message", str(exc))) from None
            except KOrderError as exc:
                exc = self._k_order_failure(exc, None if sol is None else sol.steady_state)
                return self._failed_dr(exc, qz), None, None, exc
        # resol.m: dr.ys is the steady state evaluated at the current M_.params (in levels with loglinear, dr1.m), not oo_.steady_state
        # (which stoch_simul leaves alone: a stoch_simul(M_, options_, oo_, var_list_) after set_parameters_locally differs)
        new_dr = self._discretionary_dr(dres) if disc else self._make_dr(
            sol, dr, order, qz, ys=getattr(sol, "steady_state", None) if loglinear and order == 1 else None)
        return new_dr, dr, sol, None

    def stoch_simul_run(self, var_list):
        R = _R()
        if not (self.opt_flag("partial_information") and getattr(self.model, "_replicate_dynare_bugs", False)):   # (stoch_simul.m skips it there)
            self._undo_logged_steady()
        from .korder import KOrderError, k_order
        from .second_order import second_order
        from .moments import theoretical_moments, stoch_simul_moments, solve as _solve
        from .perturbation import first_order, check_aim_solver
        from .simulate import irf as _irf, simulate
        m = self.model
        info = m.info
        order = int(self.opt("order", 2))
        if self.opt_flag("linear"):
            order = 1
        if order == 0:
            raise R.ResultsError("stoch_simul: The order of the Taylor approximation cannot be 0!")
        if m.n_exo == 0:
            raise R.ResultsError("stoch_simul: does not support having no varexo in the model. As a workaround you "
                                 "could define a dummy exogenous variable.")
        if int(self.opt("solve_algo", 4)) in (10, 11):
            msg = "perturbation solutions are not compatible with mixed complementarity problems and their solvers"
            raise R.ResultsError(f"stoch_simul: {msg}", matlab_message=f"stoch_simul:: {msg}")
        replic = 1 if order == 1 else int(self.opt("replic", 50))
        if order != 1 and m.max_deriv_order < 2 and any(x.get("statementName") == "extended_path" for x in m.statements):
            msg = ("the preprocessor writes no second derivatives for a file with an extended_path command (Dynare stops there too): "
                   "use stoch_simul(order=1), or another file for extended_path")
            raise R.ResultsError(f"stoch_simul(order={order}): {msg}", matlab_message="structure has no member 'hessian_eq_zero'")
        if order != 1 and (m.max_deriv_order < 2 or _hessian_eq_zero(m)):       # M_.hessian_eq_zero (stoch_simul.m)
            warnings.warn("stoch_simul: using order = 1 because Hessian is equal to zero")
            order = 1
            replic = 1
        pruning = self.opt_flag("pruning")
        loglinear = self.opt_flag("loglinear")
        partial = self.opt_flag("partial_information")           # stoch_simul.m: PI_PCL_solver
        if partial and order != 1:
            warnings.warn("stoch_simul:: forcing order=1 since you are using partial_information")
            order = 1
        disc = self.opt_flag("discretionary_policy")
        qz = self._qz()
        names = list(var_list) if var_list else list(m.orig_endo_names)
        # varlist_indices: unique names, in the order given
        seen, uniq = set(), []
        for v in names:
            if v not in m._ie:
                raise R.ResultsError(f"stoch_simul: {v} isn't an endogenous variable")
            if v not in seen:
                seen.add(v)
                uniq.append(v)
        names = uniq
        ivar = np.array([m._ie[v] for v in names], int)
        self.set_oo("var_list", R.cellstr(names))
        periods = int(self.opt("periods", 0))
        lag, lead = int(info["maximum_lag"]), int(info["maximum_lead"])
        xs = np.asarray(farr(self.oo_["exo_steady_state"]), float).ravel(order="F")
        self.set_oo("exo_simul", R.mat(np.ones((max(periods, 1) + lag + lead, 1)) @ xs.reshape(1, -1)))
        self._check_model()
        if partial:
            self._stoch_simul_partial(names, ivar)               # results_pinfo.py
            return
        # --- the decision rules
        old_dr = self.oo_.get("dr")
        new_dr, dr, sol, exc = self._resol(order)
        if exc is not None:
            from .dynare_errors import info_vector
            self._info = info_vector(exc) or (9.0,)
            if self.opt_flag("noprint"):      # stoch_simul.m: print_info(info, options_.noprint) is silent and stoch_simul returns
                self.set_oo("dr", new_dr)     # ... with oo_.dr = what resol returned
                warnings.warn(f"{self._info_error('stoch_simul', exc)} Nothing is computed; with noprint, Dynare goes on "
                              "without a word.")
                if loglinear:                 # stoch_simul.m takes the logs before it returns: -Inf for a level of zero
                    y = np.asarray(farr(self.oo_["steady_state"]), float).ravel()
                    if np.all(y[self.log_variable_mask()] >= 0):          # (Dynare's logs of negative levels are complex)
                        self.set_oo("dr.ys", R.col(y.copy()))             # resol.m has set dr.ys before it fails
                        with np.errstate(divide="ignore"):
                            self._log_steady()
                return
            raise self._info_error("stoch_simul", exc) from None      # print_info(info, options_.noprint)
        self._info = (0.0,)
        if loglinear and order > 1:
            raise R.ResultsError("stoch_simul: loglinear is only available at order 1")
        m.params[:] = sol.params
        self.push()
        if not disc:
            self._keep_dr_fields(old_dr, new_dr)
        self.set_oo("dr", new_dr)
        if loglinear and not disc:
            self._log_steady()
        self.tex_model_summary()                    # stoch_simul.m: the TeX tables of the shocks' covariance (options_.TeX)
        self.print_model_summary()
        if order <= 2:
            self.print_decision_rules(names)
        if len(m.Skew_e) and order > 1:
            from .skewed_kalman import warn_ignored
            if order > 2:
                warn_ignored(m, "stoch_simul: the constant of the decision rules at order 3 and above")
            if periods == 0 and not self.opt_flag("nomoments"):
                warn_ignored(m, f"stoch_simul: theoretical moments at order {order}")
            if int(self.opt("irf", 40)) > 0:
                warn_ignored(m, "stoch_simul: the draws of the impulse responses at order > 1")
        # --- simulation
        Sigma = np.array(m.Sigma_e, float)
        ys = np.asarray(dr["ys"], float)
        shocks_used = None
        if periods > 0:
            drop = int(self.opt("drop", 100))
            if periods <= drop:
                warnings.warn("STOCH_SIMUL error: The horizon of simulation is shorter than the number of observations "
                              "to be dropped. Either increase periods or decrease drop.")
                return
            replic_sim = int(self.opt("simul_replic", 1))
            if replic_sim > 1 and self.shocks.get(self._n_simul + 1) is not None:
                raise R.ResultsError("stoch_simul: simul_replic > 1 with shocks given to pydyn.dynare()")
            self.update_csn("stoch_simul")
            draws = self._draw_shocks(periods, replic_sim)
            shocks_used = draws[0]
            y0 = ys
            hv = self.M_.get("endo_histval")
            if isinstance(hv, np.ndarray) and hv.size:
                y0 = np.asarray(hv, float).ravel(order="F")
                if loglinear:                       # stoch_simul.m: y0 = log_variable(1:endo_nbr, M_.endo_histval, M_)
                    from .forecast import _histval_state
                    y0 = _histval_state(m, y0)
            ys_all = []
            for sh in draws:                       # simult.m: one simulation per replication, the first one is oo_.endo_simul
                y = simulate(dr, sh, order=order, pruning=pruning, y0=y0)
                if int(info["maximum_lag"]) == 0:  # simult_ gives iter + maximum_lag columns, simult drops the first: one fewer here
                    y = y[1:]                      # no states: simult_ gives ghu*ex_' for all iter periods, the first is dropped
                ys_all.append(y)
            y = ys_all[0]
            shocks_used = draws[-1]                # oo_.exo_simul is the last replication's draw (simult.m overwrites it each time)
            self.set_oo("exo_simul", R.mat(shocks_used))
            if int(info["maximum_lag"]) == 0:
                shocks_used = shocks_used[1:]      # the moments' one-shock simulations then have the same length (exo_simul keeps all)
            if replic_sim > 1:
                self._write_simul_file(ys_all)
            self._sim_y0 = y0               # disp_moments.m starts its one-shock simulations (variance decomposition) from the same y0
            self.set_oo("endo_simul", R.mat(y.T))
        # --- moments
        if not self.opt_flag("nomoments"):
            self._moments(dr, names, ivar, order, pruning, shocks_used)
        # --- impulse responses
        irf = int(self.opt("irf", 40))
        if irf > 0:
            self._irfs(dr, names, ivar, irf, order, pruning, replic, Sigma)
        if self.opt_flag("SpectralDensity.trigger"):
            self._spectral_density(names, ivar, order)
        self.set_oo("gui.ran_stoch_simul", np.bool_(True))

    def _spectral_density(self, names, ivar, order):
        """UnivariateSpectralDensity.m: oo_.SpectralDensity.freqs (ngrid x 1) and .density (nvar x ngrid), the spectral density of
        the selected variables (HP- or band-pass filtered when hp_filter / bandpass_filter is set) on the grid
        0:pi/(ngrid-1):pi, ngrid = filtered_theoretical_moments_grid.  Order > 1: Dynare prints a message and returns."""
        R = _R()
        if order > 1:
            return
        if self.opt("one_sided_hp_filter", 0):
            raise R.ResultsError("stoch_simul: UnivariateSpectralDensity:: spectral density estimate not available with one-sided "
                                 "HP filter (Dynare stops with this error)")
        m = self.model
        dr = self.oo_["dr"]
        ghx, ghu = np.asarray(farr(dr["ghx"]), float), np.asarray(farr(dr["ghu"]), float)
        order_var = np.asarray(farr(dr["order_var"]), int).ravel() - 1
        iv = np.empty(len(order_var), int)
        iv[order_var] = np.arange(len(order_var))
        _, _, cnt = dr_ordering(m.lead_lag_incidence)
        nst, nsp = cnt["nstatic"], cnt["npred"] + cnt["nboth"]
        ikx = nst + np.arange(nsp)
        A, ghu1 = ghx[ikx, :], ghu[ikx, :]
        if nsp and np.max(np.abs(np.linalg.eigvals(A))) >= 1 - 1e-12:
            raise R.ResultsError("stoch_simul: SpectralDensity.trigger for a model with unit roots (Dynare restricts the "
                                 "variables with lyapunov_symm's unstable subspace) is not supported")
        iky = iv[np.asarray(ivar, int)]
        aa, bb = ghx[iky, :], ghu[iky, :]
        ngrid = int(self.opt("filtered_theoretical_moments_grid", 512))
        freqs = np.arange(ngrid) * (np.pi / (ngrid - 1)) if ngrid > 1 else np.zeros(1)     # Octave's range 0:pi/(ngrid-1):pi
        if ngrid > 1:
            freqs[-1] = np.pi
        if self.opt_flag("bandpass.indicator"):
            lo, hi = self.opt("bandpass.passband", [6, 32])[1], max(2, self.opt("bandpass.passband", [6, 32])[0])
            gain = ((freqs >= 2 * np.pi / lo) & (freqs <= 2 * np.pi / hi)).astype(float)
        elif self.opt("hp_filter", 0):
            lam = float(self.opt("hp_filter", 0))
            gain = 4 * lam * (1 - np.cos(freqs)) ** 2 / (1 + 4 * lam * (1 - np.cos(freqs)) ** 2)
        else:
            gain = np.ones(ngrid)
        Sigma = np.array(m.Sigma_e, float)
        IA, IE = np.eye(A.shape[0]), np.eye(m.n_exo)
        nv = len(iky)
        f = np.zeros((nv, ngrid))
        for ig, w in enumerate(freqs):
            tpos, tneg = np.exp(1j * w), np.exp(-1j * w)
            left = np.vstack([np.linalg.solve(IA - A * tneg, ghu1), IE]) if nsp else IE
            right = np.hstack([ghu1.T @ np.linalg.inv(IA - A.T * tpos), IE]) if nsp else IE
            fo = (1 / (2 * np.pi)) * (left @ Sigma @ right)
            L = np.hstack([aa * tneg, bb]) if nsp else bb
            Rr = np.vstack([aa.T * tpos, bb.T]) if nsp else bb.T
            g = L @ fo @ Rr
            f[:, ig] = np.real(np.diag(gain[ig] ** 2 * g))
        out = R.rstruct("oo_.SpectralDensity")
        out["freqs"] = R.col(freqs)
        out["density"] = R.mat(f)
        self.set_oo("SpectralDensity", out)

    def _draw_shocks(self, periods, replic=1):
        """The shocks of the simulation(s) of one stoch_simul: a list of ``replic`` arrays (simult.m draws them one after the other)."""
        R = _R()
        m = self.model
        self._n_simul += 1
        given = self.shocks.get(self._n_simul)
        if given is not None:
            g = np.asarray(given, float)
            if g.shape != (periods, m.n_exo):
                raise R.ResultsError(f"the shocks given for stoch_simul number {self._n_simul} must be {periods}x{m.n_exo}")
            return [g]
        Sigma = np.array(m.Sigma_e, float)
        active = np.nonzero(np.diag(Sigma) != 0)[0]
        out = []
        if len(m.Skew_e) and len(active):                # simult.m: draws from the skew normal distribution
            from . import skew_normal as _sn
            csn = _sn.update_specification(Sigma, m.Skew_e)
            k = np.ix_(active, active)
            for _ in range(replic):
                shocks = np.zeros((periods, m.n_exo))
                shocks[:, active] = _sn.rand(periods, csn.mu[active], csn.Sigma[k], csn.Gamma[k], csn.nu[active], csn.Delta[k], self.rng).T
                out.append(shocks)
            return out
        for _ in range(replic):
            shocks = np.zeros((periods, m.n_exo))
            if len(active):
                z = self.rng.randn((len(active), periods))                           # randn(nxs, periods)'
                from . import reflapack as _rl
                if _rl.exact():                  # transpose(randn(nxs, periods))*chol_S with Octave's chol and product
                    chol, p_ = _rl.chol(Sigma[np.ix_(active, active)])
                    if p_:
                        raise R.ResultsError("chol: input matrix must be positive definite")
                    shocks[:, active] = _rl.mtimes(np.ascontiguousarray(z.T), chol)
                else:
                    chol = np.linalg.cholesky(Sigma[np.ix_(active, active)]).T        # chol(): upper factor
                    shocks[:, active] = z.T @ chol
            out.append(shocks)
        return out

    def _write_simul_file(self, ys_all):
        """simult.m with simul_replic > 1: <name>/Output/<name>_simul holds each replication's endo_simul (without the initial
        value) as raw float64, column-major (fwrite).  Not overwritten unless pydyn.dynare() wrote it."""
        base = self.model.json_dir.parents[1]
        path = base / "Output" / f"{base.name}_simul"
        led = self.gfx.ledger
        if not led.may_write(path):
            raise _R().ResultsError(f"stoch_simul: {path.name} exists and was not written by pydyn.dynare(); it is not overwritten")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            for y in ys_all:
                fh.write(np.ascontiguousarray(np.asarray(y, "<f8").T).tobytes(order="F"))
        led.record(path)

    def _set_state_space(self, old):
        """``dr = set_state_space(dr, M_)``: adds ``order_var`` and ``inv_order_var``."""
        R = _R()
        m = self.model
        order_var, _, _ = dr_ordering(m.lead_lag_incidence)
        order_var = np.asarray(order_var, int)
        inv = np.empty(m.n_endo, int)
        inv[order_var] = np.arange(m.n_endo)
        dr = R.rstruct("oo_.dr")
        if isinstance(old, Struct):
            dr.update(old)
        dr["order_var"] = R.col(order_var + 1)
        dr["inv_order_var"] = R.row(inv + 1)
        return dr

    def set_state_space_dr(self):
        self.set_oo("dr", self._set_state_space(self.oo_.get("dr")))

    def fn_set_state_space(self, args, nargout):
        if len(args) != 2 or not isinstance(args[1], Struct):
            raise MatlabError("Invalid call to set_state_space")
        if nargout > 1:
            raise Unsupported("set_state_space with more than one output", "results")
        return [self._set_state_space(args[0])]

    def _failed_dr(self, exc, qz):
        """``oo_.dr`` after a failed solution (``info(1) ~= 0``), as ``resol`` returns it to ``stoch_simul``: ``set_state_space``'s
        ``inv_order_var`` and ``order_var``, then, if the steady state was evaluated and the first-order solver ran, what
        ``stochastic_solvers.m`` / ``dyn_first_order_solver.m`` had stored when they returned the error code: ``ys``,
        ``ghx = []``, ``ghu = []``, ``state_var`` and, once the QZ decomposition was done, ``eigval``, ``sdim``, ``edim``
        (a purely backward model: also ``ghx``, ``ghu``, ``full_rank``).  Fields of failures pydyn does not carry the
        partial state of (steady-state failure, loglinear models) are left out."""
        R = _R()
        m = self.model
        n = m.n_endo
        order_var, _, _ = dr_ordering(m.lead_lag_incidence)
        order_var = np.asarray(order_var, int)
        inv = np.empty(n, int)
        inv[order_var] = np.arange(n)
        D = R.rstruct("oo_.dr")
        D["inv_order_var"] = R.row(inv + 1)
        D["order_var"] = R.col(order_var + 1)
        part = getattr(exc, "partial", None)
        if part is None or self.opt_flag("loglinear"):
            ys = getattr(exc, "ys", None)           # [dr.ys, M_.params, info] = evaluate_steady_state(...)
            if ys is not None:
                D["ys"] = R.col(np.asarray(ys, float))
            return D
        D["ys"] = R.col(np.asarray(part["ys"], float))
        if part.get("aim"):                 # AIM_first_order_solver.m: dr.ghx, dr.ghu and dr.eigval once AIM has solved, else nothing
            if "ghx" in part:
                D["ghx"] = R.mat(np.asarray(part["ghx"], float))
                D["ghu"] = R.mat(np.asarray(part["ghu"], float))
                D["eigval"] = R.col(np.asarray(part["eigval"]), True)
            return D
        backward = "ghx" in part
        D["ghx"] = R.mat(np.asarray(part["ghx"], float)) if backward else R.mat(np.zeros((0, 0)))
        D["ghu"] = R.mat(np.asarray(part["ghu"], float)) if backward else R.mat(np.zeros((0, 0)))
        D["state_var"] = R.row(np.asarray(part["state_var"], int) + 1)
        if "eigval" in part:
            D["eigval"] = R.col(self._eigval(part["eigval"]), True)
        if "full_rank" in part:
            D["full_rank"] = _F(part["full_rank"])
        for k in ("sdim", "edim"):
            if k in part:
                D[k] = _F(part[k])
        return D

    def _make_dr(self, sol, dr, order, qz, ys=None):
        R = _R()
        m = self.model
        n = m.n_endo
        order_var = np.asarray(sol.order_var, int)
        inv = np.empty(n, int)
        inv[order_var] = np.arange(n)
        _, _, cnt = dr_ordering(m.lead_lag_incidence)
        reduced = sol.eigenvalues is None           # solved by cycle/logarithmic reduction: Dynare computes no eigenvalues
        ghx = np.asarray(dr["ghx"], float)
        nst, nsp = cnt["nstatic"], cnt["npred"] + cnt["nboth"]
        if order == 1 and not m.info["maximum_endo_lead"] and nsp and np.isfinite(ghx).all():
            # stochastic_solvers.m, backward models: dr.eigval = eig(kalman_transition_matrix(...)), in LAPACK's order
            from . import reflapack as _rl
            A_ = ghx[nst:nst + nsp, :nsp]
            eig = _rl.eig(A_) if _rl.exact() else (np.linalg.eigvalsh if np.array_equal(A_, A_.T) else np.linalg.eigvals)(A_)
        else:
            eig = None if reduced else self._eigval(sol.eigenvalues)
        if order == 1 and self.opt_flag("aim_solver"):
            # AIM_first_order_solver.m: dr.eigval = eig(kalman_transition_matrix(dr, nstatic+(1:nspred), 1:nspred)),
            # i.e. the nspred eigenvalues of the predetermined-variables transition matrix in LAPACK order (pydyn.aim)
            eig_aim = (np.asarray(sol.eigenvalues) if sol.eigenvalues is not None and len(sol.eigenvalues) == nsp
                       else np.linalg.eigvals(ghx[nst:nst + nsp, :nsp]))
        else:
            eig_aim = None
        D = R.rstruct("oo_.dr")
        D["inv_order_var"] = R.row(inv + 1)
        D["order_var"] = R.col(order_var + 1)
        ys_dr = np.asarray(dr["ys"], float)
        loglin = self.opt_flag("loglinear")
        if loglin:                  # dr1.m: ys stays in levels and gx, Gy are the derivatives before the log transformation
            # resol passes the steady state it has just evaluated (at the parameters of its M_ argument)
            ys_dr = (np.asarray(ys, float).ravel(order="F") if ys is not None
                     else np.asarray(farr(self.oo_["steady_state"]), float).ravel(order="F"))
        D["ys"] = R.col(ys_dr)
        D["ghx"] = R.mat(ghx)
        D["ghu"] = R.mat(np.asarray(dr["ghu"], float))
        if eig_aim is not None:             # AIM_first_order_solver.m fills dr.ghx, dr.ghu and dr.eigval only
            D["eigval"] = R.col(eig_aim, True)
        elif order < 3 and not self.opt_flag("k_order_solver"):       # k_order_pert.m's dr has none of these
            D["state_var"] = R.row(np.asarray(sol.state_var, int) + 1)
            if not reduced:
                D["eigval"] = R.col(eig, True)
                sdim = int(np.sum(np.abs(eig) < qz))
                D["sdim"] = _F(sdim)
                D["edim"] = _F(len(eig) - sdim)
            if order == 1 and not m.info["maximum_endo_lead"]:         # stochastic_solvers.m: the simplified code of backward models
                D["full_rank"] = _F(1)
            gx, Gy = ghx[nst + cnt["npred"]:, :], ghx[nst:nst + nsp, :]
            sgx = getattr(sol, "gx", None)
            if sgx is not None and not loglin and np.shape(sgx) == gx.shape:
                gx = np.asarray(sgx, float)          # dyn_first_order_solver.m's gx: its mixed rows are not ghx's (those are hx's)
            if loglin:
                yo = ys_dr[order_var].copy()
                # get_all_variables_but_lagged_leaded_exogenous: the auxiliary variables of lags/leads of exogenous variables
                # (types 2 and 3) stay in levels, i.e. are not scaled by their (zero) steady state
                exo_aux = [a["endo_index"] - 1 for a in m.raw.get("aux_vars", []) if a.get("type") in (2, 3)]
                if exo_aux:
                    yo[np.isin(order_var, exo_aux)] = 1.0
                gx = gx * yo[nst + cnt["npred"]:, None] / yo[None, nst:nst + nsp]
                Gy = Gy * yo[nst:nst + nsp, None] / yo[None, nst:nst + nsp]
            D["gx"] = R.mat(gx)
            D["Gy"] = R.mat(Gy)
        if order >= 2:
            for k in ("ghxx", "ghuu", "ghxu", "ghs2"):
                D[k] = R.mat(np.asarray(dr[k], float))
        if order == 2 and not self.opt_flag("k_order_solver"):
            D["fuu"] = R.mat(np.asarray(dr["fuu"], float)) if "fuu" in dr else R.col(self._dr_fuu(dr, sol))
        if order >= 3:
            for k in ("ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss"):
                D[k] = R.mat(np.asarray(dr[k], float))
        self.refused = {k: v for k, v in self.refused.items() if k[0] != "oo_.dr"}
        if order == 2 and self.opt_flag("k_order_solver"):
            self.refuse("oo_.dr", ["fuu"], "only dyn_second_order_solver.m stores it (k_order_solver=true runs the C++ solver)")
        gk = [f"g_{i}" for i in range(order + 1) if f"g_{i}" in dr]          # k_order_perturbation's folded tensors
        for k in gk:
            D[k] = R.mat(np.asarray(dr[k], float).reshape(n, -1, order="F"))
        if gk and self.opt_flag("pruning") and all(f"pruning_g_{i}" in dr for i in range(order + 1)):
            # k_order_pert.m: dr.pruning = the unfolded tensors g_0 ... g_k of the pruned rule (k_order_perturbation.cc)
            D["pruning"] = Struct({f"g_{i}": R.mat(np.asarray(dr[f"pruning_g_{i}"], float).reshape(n, -1, order="F"))
                                   for i in range(order + 1)})
        if order >= 3:
            self.refuse("oo_.dr", [f"g_{i}" for i in range(order + 1) if f"g_{i}" not in gk]
                        + ([] if "pruning" in D or not self.opt_flag("pruning") else ["pruning"]),
                        "k_order_perturbation's derivative tensors and pruned state space")
        if m.n_exo_det and not self.opt_flag("k_order_solver") and order <= 2:
            D.update(self._exo_det_rules(dr, order))
        return D

    def _exo_det_rules(self, dr, order):
        """The "exogenous deterministic variables" part of stochastic_solvers.m (``pydyn.varexo_det``): ``oo_.dr.exo_det_length``,
        ``ghud`` and, at order 2, ``ghxud``, ``ghudud`` and ``ghuud`` (cell arrays, as Dynare stores them; its ``ghuud`` is a row)."""
        R = _R()
        from . import varexo_det as xd
        try:
            x = xd.decision_rules(self.model, dict(dr))
        except ValueError as exc:                  # var_exo_det not implemented for purely forward/backward models
            raise R.ResultsError(f"stoch_simul: {exc}") from None
        L = int(x["exo_det_length"])
        Lc = len(x["ghud"])                       # max(L, 1): Dynare's ghud{1} = ... grows an empty cell(0, 1)
        out = {"exo_det_length": _F(L), "ghud": Cell([R.mat(a) for a in x["ghud"]], (Lc, 1))}
        if order == 2:
            out["ghxud"] = Cell([R.mat(a) for a in x["ghxud"]], (Lc, 1))
            out["ghudud"] = Cell([R.mat(x["ghudud"][(j, i)]) if (j, i) in x["ghudud"] else np.zeros((0, 0))
                                  for i in range(Lc) for j in range(Lc)], (Lc, Lc))
            out["ghuud"] = Cell([R.mat(a) for a in x["ghuud"]], (1, Lc))
        return out

    def _dr_fuu(self, dr, sol):
        """oo_.dr.fuu (dyn_second_order_solver.m): the forward-looking terms of the second-order shock effect before the
        mean correction, (g1(:,ilead) ghuu(klead,:) + g2(:,ilead,ilead) (ghu(klead,:) x ghu(klead,:))) vec(Sigma_e), by equation."""
        m = self.model
        n = m.n_endo
        order_var, _, cnt = dr_ordering(m.lead_lag_incidence)
        order_var = np.asarray(order_var, int)
        ys = np.asarray(dr["ys"], float)
        params = np.asarray(sol.params, float)
        x = m.exo_steady()
        klead = np.arange(cnt["nstatic"] + cnt["npred"], n)
        ilead = 2 * n + order_var[klead]
        g1 = m.dynamic_jac(np.tile(ys, 3), x, params, ys)
        rows, cols, vals = m.dynamic_sparse_derivs(2, np.tile(ys, 3), x, params, ys)
        nl = len(klead)
        pos = {int(c): i for i, c in enumerate(ilead)}
        Hl = np.zeros((n, nl, nl))
        for r, (c1, c2), v in zip(rows, cols, vals):
            i, j = pos.get(int(c1)), pos.get(int(c2))
            if i is None or j is None:
                continue
            Hl[r, i, j] += v
            if int(c1) != int(c2):
                Hl[r, j, i] += v
        Bu = np.asarray(dr["ghu"], float)[klead, :]
        Sig = np.asarray(m.Sigma_e, float)
        ghuu = np.asarray(dr["ghuu"], float)[klead, :]
        return g1[:, ilead] @ (ghuu @ Sig.ravel(order="F")) + np.einsum("eij,ia,jb,ab->e", Hl, Bu, Bu, Sig)

    # ------------------------------------------------------------------ moments
    def _moments(self, dr, names, ivar, order, pruning, shocks_used):
        R = _R()
        from .moments import simulated_moments, theoretical_moments
        m = self.model
        periods = int(self.opt("periods", 0))
        kw = dict(order=order, pruning=pruning, ar=int(self.opt("ar", 5)), nodecomposition=self.opt_flag("nodecomposition"),
                  nocorr=self.opt_flag("nocorr"), qz_criterium=self._qz())
        hp = self.opt("hp_filter", 0)
        if hp:
            kw["hp_filter"] = float(hp)
        ohp = self.opt("one_sided_hp_filter", 0)
        if ohp:
            kw["one_sided_hp_filter"] = float(ohp)
        if self.opt_flag("bandpass.indicator"):
            kw["bandpass_filter"] = tuple(self.opt("bandpass.passband", [6, 32]))
            kw["bandpass_K"] = int(self._opt_scalar("bandpass.K") or 0)
        if periods and sum(k in kw for k in ("hp_filter", "one_sided_hp_filter", "bandpass_filter")) > 1:
            # get_filtered_time_series.m (an earlier command's filter option stays set)
            msg = "disp_moments:: You cannot use more than one filter at the same time"
            raise R.ResultsError(f"stoch_simul: {msg}", matlab_message=msg)
        if hp and "bandpass_filter" in kw and not self.opt_flag("noprint"):
            from .dynare_bugs import warn_outer
            warn_outer(f"stoch_simul: hp_filter={float(hp):g} is still set from an earlier command: the theoretical moments are "
                       "band-pass filtered only, in Dynare 7.2 and in pydyn", UserWarning)
        cvd = self.opt("conditional_variance_decomposition")
        if cvd:
            kw["conditional_variance_decomposition"] = cvd if isinstance(cvd, list) else [cvd]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            if periods == 0:
                if (order == 3 and not pruning) or order > 3:
                    return                         # stoch_simul.m: no theoretical moments at order 3 unpruned nor above 3
                mom = theoretical_moments(m, dr, names, **kw)
            else:
                y = np.asarray(farr(self.oo_["endo_simul"]), float).T
                mom = simulated_moments(y, ivar=ivar, shocks=shocks_used, dr=dr, model=m, y0=getattr(self, "_sim_y0", None),
                                        rng=self.rng, **kw)
        oo = self.oo_
        theoretical = periods == 0
        self.tex_moments(mom, names, ivar, order)    # disp_th_moments.m / disp_moments.m: the TeX tables (options_.TeX)
        self.print_moments(mom, names, ivar, order)
        self.set_oo("mean", R.col(mom.mean))
        self.set_oo("var", R.mat(mom.var))
        if theoretical:
            nar = int(self.opt("ar", 5))
            items = [np.zeros((0, 0)) if g is None else R.mat(g) for g in mom.gamma_y]
            filtered = bool(hp) or self.opt_flag("bandpass.indicator")
            single_shock_vd = (m.n_exo == 1 and not self.opt_flag("nodecomposition") and len(items) > nar + 1
                               and mom.gamma_y[nar + 1] is not None and not filtered)
            if single_shock_vd:      # one shock: compute_variance_decomposition.m returns ones(size(ghu,1),1): a row per endogenous variable
                items[nar + 1] = R.mat(np.ones((m.n_endo, 1)))
            # th_autocovariances gives a column; the pruned state-space moments (order >= 2, pruning) a row
            shape = (1, len(items)) if (pruning and order >= 2) else (len(items), 1)
            prior = self.oo_.get("gamma_y") if hasattr(self.oo_, "get") else None
            if pruning and order >= 2 and isinstance(prior, Cell) and prior.items and 1 in prior.shape:
                # disp_th_moments_pruned_state_space.m assigns oo_.gamma_y{1}, oo_.gamma_y{i+1} (and {ar+2}) one by one into the
                # cell array a previous stoch_simul left: cells beyond those it sets keep their old values and the old shape
                merged = list(prior.items)
                for k, it in enumerate(items):
                    if k < len(merged):
                        merged[k] = it
                    else:
                        merged.append(it)
                items = merged
                shape = prior.shape if len(merged) == len(prior.items) else \
                    ((1, len(merged)) if prior.shape[0] == 1 else (len(merged), 1))
            self.set_oo("gamma_y", Cell(items, shape))
        if mom.autocorr and (not theoretical or mom.stationary.any()):
            cells = [R.mat(a) for a in mom.autocorr]
            # disp_th_moments.m and disp_moments.m assign oo_.autocorr{i} one by one, so Dynare keeps the cells of an earlier run
            # with a longer ar; pydyn does so with replicate_dynare_bugs only (no warning: the owner's ruling)
            old = self.oo_.get("autocorr") if getattr(m, "_replicate_dynare_bugs", False) else None
            if isinstance(old, Cell):
                cells += list(old.items)[len(cells):]
            self.set_oo("autocorr", Cell(cells, (1, len(cells))))
        if mom.corr is not None and self.opt_flag("contemporaneous_correlation"):
            self.set_oo("contemporaneous_correlation", R.mat(mom.corr))
        if mom.skewness is not None:
            self.set_oo("skewness", R.col(mom.skewness))
            self.set_oo("kurtosis", R.col(mom.kurtosis))
        if theoretical and m.n_exo == 1 and not self.opt_flag("nodecomposition") and not (order > 1 and self.opt_flag("pruning")):
            if mom.stationary.any():
                self.set_oo("variance_decomposition", R.mat(100.0 * np.ones((len(ivar) if filtered else m.n_endo, 1))))
        elif mom.variance_decomposition is not None and (m.n_exo > 1 or not theoretical):
            self.set_oo("variance_decomposition", R.mat(mom.variance_decomposition))
        if mom.variance_decomposition_me is not None:
            self.set_oo("variance_decomposition_ME", R.mat(mom.variance_decomposition_me))
        if mom.conditional_variance_decomposition is not None:
            if theoretical:
                # disp_th_moments.m: (nvar, nsteps, nexo) fractions; _ME is (nobs, nsteps, nexo + 1) or []
                self.set_oo("conditional_variance_decomposition", R.mat(mom.conditional_variance_decomposition))
                me = mom.conditional_variance_decomposition_me
                self.set_oo("conditional_variance_decomposition_ME", R.mat(me) if me is not None else np.zeros((0, 0)))
            else:
                self.refuse("oo_", ["conditional_variance_decomposition", "conditional_variance_decomposition_ME"],
                            "Dynare computes it with theoretical moments only (periods = 0)")

    # ------------------------------------------------------------------ irfs
    @_together
    def _irfs(self, dr, names, ivar, irf, order, pruning, replic, Sigma):
        R = _R()
        from .moments import get_lower_cholesky_covariance
        from .simulate import irf as _irf
        m = self.model
        cs = get_lower_cholesky_covariance(Sigma, float(self.opt("add_tiny_number_to_cholesky", 1e-14)))
        shocks = self.opt("irf_shocks")
        if shocks:
            # getIrfShocksIndx.m: unique() sorts the indices and drops repeats, so the IRFs (and the random draws of order >= 2)
            # follow the declaration order of the shocks, not the order listed in irf_shocks
            sel = sorted({m._ix[s] for s in (shocks if isinstance(shocks, list) else [shocks])})
        else:
            sel = list(range(m.n_exo))
        relative = self.opt_flag("relative_irf")
        drop = int(self.opt("drop", 100))
        irfs = Struct()
        old = self.oo_.get("irfs")
        if isinstance(old, Struct):
            irfs.update(old)
        nx = m.n_exo
        active = np.nonzero(np.diag(Sigma) != 0)[0]
        self.tex_irf_open()                          # stoch_simul.m: <name>/graphs/<name>_IRF.tex, the eps-loader (options_.TeX)
        for i in sel:
            if not cs[i, i] > 5e-7:
                continue
            impulse = cs[:, i] / cs[i, i] / 100 if (order > 1 and relative) else cs[:, i]
            draws = None
            if order > 1 and not m.max_deriv_order < 2:
                draws = np.stack([self.rng.randn((irf + drop, len(active))) for _ in range(replic)], axis=2)
            y = _irf(dr, impulse, Sigma_e=Sigma, periods=irf, order=order, pruning=pruning, drop=drop,
                     replic=replic, draws=draws).T                      # n x irf
            if relative and order == 1:
                y = 100 * y / cs[i, i]
            rows = []
            thr = float(self.opt("impulse_responses.plot_threshold", 1e-10))
            for j, name in zip(ivar, names):
                irfs[f"{name}_{m.exo_names[i]}"] = R.row(y[j, :])
                if np.max(np.abs(y[j, :])) >= thr:
                    rows.append((name, y[j, :]))
            self.fig_irf(m.exo_names[i], rows)
            self.tex_irf_shock(m.exo_names[i], len(rows), relative)
        self.tex_irf_close()
        self.set_oo("irfs", irfs)

    # ------------------------------------------------------------------ perfect foresight
    #: option keys of the perfect-foresight commands that pydyn reads (see pydyn.perfect_foresight)
    def _pf_options(self):
        """Tell perfect_foresight's option reader to use the options of the live workspace (Dynare's defaults
        included: its tolerance on the residuals, ``dynatol.f``, is 1e-5)."""
        R = _R()
        pf = _pfmod()
        keys = set(pf._SOLVER_KEYS.values()) | set(pf._SETUP_KEYS.values())
        legacy = {}
        for k in keys:
            v = self.opt_raw(k)
            if v is None or isinstance(v, Struct) or (isinstance(v, np.ndarray) and v.size == 0):
                continue
            pv = R.py_value(v)
            if k == "periods" and not pv:
                continue
            if k in ("stack_solve_algo", "solve_algo", "simul.steady_solve_algo", "simul.steady_maxit", "markowitz",
                     "minimal_solving_periods", "simul.steady_markowitz") and \
                    k not in self.touched:
                continue                                  # defaults: nothing to report
            legacy[k] = pv
        for k, v in self.model.options["stoch_simul"].items():
            if k in self._stmt_keys.get("perfect_foresight", ()) and k not in legacy:
                legacy[k] = v
        names = ("perfect_foresight_setup", "perfect_foresight_solver", "perfect_foresight_with_expectation_errors_setup",
                 "perfect_foresight_with_expectation_errors_solver")
        self.model._live_statement_options = {n: dict(legacy) for n in names}

    def _sim_live(self):
        R = _R()
        m, oo = self.model, self.oo_
        ss = self.oo_steady_levels()
        xss = np.asarray(farr(oo["exo_steady_state"]), float).ravel(order="F") if m.n_exo else np.zeros(0)
        ss0, xss0 = oo.get("initial_steady_state"), oo.get("initial_exo_steady_state")
        ss0 = None if isinstance(ss0, np.ndarray) and ss0.size == 0 else np.asarray(farr(ss0), float).ravel(order="F")
        xss0 = None if isinstance(xss0, np.ndarray) and xss0.size == 0 else np.asarray(farr(xss0), float).ravel(order="F")
        return dict(ss=ss, xss=xss, ss0=ss0, xss0=xss0)

    def st_perfect_foresight_setup(self, st):
        self._datafile_initval_series(st)
        self._stmt_keys.setdefault("perfect_foresight", set()).update(st.get("options", {}) or {})
        self._refresh_options(st)
        self._pf_options()
        self.pull()
        self.pf_setup()

    def pf_setup(self, kind="perfect_foresight_setup"):
        R = _R()
        pf = _pfmod()
        m = self.model
        self._pf_options()
        paths = getattr(self, "_shock_paths", None)
        if paths and any(e["contains_endval"] for e in paths):         # a permanent shock: the steady states of before are the initial ones
            self.set_oo("initial_steady_state", self.oo_["steady_state"])
            self.set_oo("initial_exo_steady_state", self.oo_["exo_steady_state"])
        live = self._sim_live()
        ws = pf._replay(m, params=m.params.copy(), steady=False, upto=self.last_k, live={**live, **self._det_live()})
        o = pf._resolve_options(m, False, {})
        if o["periods"] is None and ws.initval_periods is not None:
            o["periods"] = ws.initval_periods
        sim_periods, first_date, last_date = pf.simulation_periods(o)
        if o["periods"] is None and sim_periods is not None:
            o["periods"] = sim_periods
        pf._undate(ws, first_date, last_date)
        if o["periods"] is None:
            raise R.ResultsError("perfect_foresight_setup: the number of periods is not given (options_.periods)")
        T = int(o["periods"])
        try:
            endo, x = pf._make_paths(m, ws, T)
            if paths:
                if first_date is None and any(e["contains_date"] for e in paths):
                    raise pf.PerfectForesightError("the shock_paths block contains dates but neither first_simulation_period nor "
                                                   "last_simulation_period option was passed")
                x = self._pf_shock_paths(x, T, first_date)
            self._pf_cp = pf.controlled_paths_by_period(m, ws, T)
        except pf.PerfectForesightError as exc:
            raise R.ResultsError(f"perfect_foresight_setup: {exc}") from None
        self.set_oo("endo_simul", R.mat(endo.T))
        self.set_oo("exo_simul", R.mat(x))
        ds = self.oo_.get("deterministic_simulation")
        ds = ds.clone() if isinstance(ds, Struct) else Struct()
        ds["controlled_paths_by_period"] = R.empty() if not cp_used(self._pf_cp) else controlled_paths_struct(self._pf_cp)
        self.set_oo("deterministic_simulation", ds)
        self._pf_ws = ws

    def st_perfect_foresight_solver(self, st):
        self._stmt_keys.setdefault("perfect_foresight", set()).update(st.get("options", {}) or {})
        self._refresh_options(st)
        self._pf_options()
        self.pull()
        self.pf_solve(set_series=not st.get("function_call"))

    def pf_solve(self, set_series=True):
        R = _R()
        pf = _pfmod()
        m = self.model
        self._pf_options()
        live = self._sim_live()
        o = pf._resolve_options(m, False, {})
        ws = getattr(self, "_pf_ws", None)
        if o["periods"] is None and ws is not None and ws.initval_periods is not None:
            o["periods"] = ws.initval_periods
        sim_periods, first_date, last_date = pf.simulation_periods(o)
        if o["periods"] is None and sim_periods is not None:
            o["periods"] = sim_periods
        if o["periods"] is None:
            raise R.ResultsError("perfect_foresight_solver: the number of periods is not given (options_.periods)")
        T = int(o["periods"])
        lag, lead = m.info["maximum_lag"], m.info["maximum_lead"]
        rows = lag + T + lead
        E = self.oo_["endo_simul"]
        X = self.oo_["exo_simul"]
        E = np.asarray(farr(E), float) if isinstance(E, (np.ndarray, np.floating)) else None
        if E is None or E.shape != (m.n_endo, rows):
            raise R.ResultsError("perfect_foresight_solver: 'oo_.endo_simul' has wrong size. Did you run "
                                 "'perfect_foresight_setup'?")
        X = np.asarray(farr(X), float)
        if m.n_exo and X.shape != (rows, m.n_exo):
            raise R.ResultsError("perfect_foresight_solver: 'oo_.exo_simul' has wrong size. Did you run "
                                 "'perfect_foresight_setup'?")
        o["linear"] = pf._model_is_linear(m)
        o["_shock_paths"] = bool(getattr(self, "_shock_paths", None))
        if pf.has_complementarity(m) and not o["lmmcp.status"]:
            warnings.warn("the model has complementarity conditions but perfect_foresight_solver is used without "
                          "the lmmcp option: the conditions are ignored, as in Dynare")
        lm = R.struct_get(self.options_, "lmmcp.TolFun")
        if lm is not None and not (isinstance(lm, np.ndarray) and lm.size == 0):
            o["lmmcp.tolfun"] = float(lm)
        cp = getattr(self, "_pf_cp", None)
        if cp is None and ws is not None:
            cp = pf.controlled_paths_by_period(m, ws, T)
        sim = pf._Sim(m, m.params.copy(), E.T.copy(), X.copy(), live["ss"], live["xss"], live["ss0"], live["xss0"], o,
                      False, None, cp)
        try:
            out = sim.solve(T)
        except pf.PerfectForesightError as exc:
            raise R.ResultsError(f"perfect_foresight_solver: {exc}") from None
        self.set_oo("endo_simul", R.mat(out["endo"].T))
        if m.n_exo:
            self.set_oo("exo_simul", R.mat(out["exo"]))
        if not out["status"] or self._pf_recomputed(o, live):
            self.set_oo("steady_state", R.col(out["ss"]))
            if m.n_exo:
                self.set_oo("exo_steady_state", R.col(out["xss"]))
            self._last_ss = (np.asarray(out["ss"], float).copy(), np.asarray(out["xss"], float).copy())
            for v, x in zip(m.endo_names, out["ss"]):
                m._oo[v] = float(x)
        ds = self.oo_.get("deterministic_simulation")
        ds = ds.clone() if isinstance(ds, Struct) else Struct()
        ds["status"] = np.bool_(bool(out["status"]))
        ds["error"] = _F(out["maxerror"])
        ds["homotopy_completion_share"] = _F(out["share"])
        ds["homotopy_iterations"] = _F(out["homotopy_iterations"])
        if out.get("iterations") is not None and not o.get("lmmcp.status"):      # not written by solve_stacked_problem.m's lmmcp branch
            ds["iterations"] = _F(out["iterations"])
        if out.get("blocks"):
            ds["block"] = block_status_struct(out["blocks"])
        self._homotopy_fallback_fields(ds, out)
        self.set_oo("deterministic_simulation", ds)
        self.set_oo("gui.ran_perfect_foresight", np.bool_(bool(out["status"])))
        self.print_perfect_foresight(out["status"])
        if set_series:              # only the statement asks for [oo_, Simulated_time_series]
            self._set_simulated_time_series(first_date)
        return out

    # ------------------------------------------------------------------ perfect foresight with expectation errors
    def st_perfect_foresight_with_expectation_errors_setup(self, st):
        self._stmt_keys.setdefault("perfect_foresight", set()).update(st.get("options", {}) or {})
        self._refresh_options(st)
        self._pf_options()
        self.pull()
        self.pfwee_setup()

    def _pfwee_workspace(self, what):
        """The replayed model workspace (shocks/endval(learnt_in) blocks, steady states of the live oo_) and the
        simulation periods, for the two pfwee commands."""
        R = _R()
        pf = _pfmod()
        m = self.model
        self._pf_options()
        live = self._sim_live()
        ws = pf._replay(m, params=m.params.copy(), steady=False, upto=self.last_k, live={**live, **self._det_live()})
        o = pf._resolve_options(m, True, {})
        try:
            sim_periods, first_date, last_date = pf.simulation_periods(o)
        except ValueError as exc:
            raise R.ResultsError(f"{what}: {exc}") from None
        if o["periods"] is None and sim_periods is not None:
            o["periods"] = sim_periods
        if o["periods"] is None:
            raise R.ResultsError(f"{what}: the number of periods is not given (options_.periods)")
        try:
            pf._undate(ws, first_date, last_date)
        except pf.PerfectForesightError as exc:
            raise R.ResultsError(f"{what}: {exc}") from None
        return pf, ws, o, int(o["periods"]), first_date

    @staticmethod
    def _pfwee_controlled_grid(cps, T):
        """oo_.pfwee.controlled_paths_by_period: ``struct('exogenize_id', cell(T, T), 'endogenize_id', ..., 'values', ...,
        'learnt_in', ...)``; column q is ``controlled_paths_by_period(M_, options_, q)`` (rows: real time).  A field that was
        never appended to stays ``[]`` (0x0); otherwise it is a row vector (1-based ids)."""
        R = _R()

        def row(vals, one_based=False):
            if not vals:
                return R.empty()
            return R.row(np.asarray(vals, float) + (1.0 if one_based else 0.0))
        elems = []
        for q in range(T):                       # column-major: real time varies fastest
            col = cps[q]
            for p in range(T):
                d = col[p] if col is not None else None
                elems.append(Struct(exogenize_id=row(d["exogenize_id"] if d else [], True),
                                    endogenize_id=row(d["endogenize_id"] if d else [], True),
                                    values=row(d["values"] if d else []),
                                    learnt_in=row(d["learnt_in"] if d else [])))
        return _ml.StructGrid((T, T), elems)

    def pfwee_setup(self):
        R = _R()
        m = self.model
        init = self.oo_.get("initval_series")
        if isinstance(init, _ds.DSeries) and not init.nobs:
            init = None
        if init is not None and not (isinstance(init, np.ndarray) and init.size == 0):
            raise R.ResultsError("perfect_foresight_with_expectation_errors_setup: cannot be used in conjunction with "
                                 "initval_file")
        pf, ws, o, T, first_date = self._pfwee_workspace("perfect_foresight_with_expectation_errors_setup")
        datafile = o.get("datafile")
        try:
            if getattr(self, "_shock_paths", None) and not datafile:
                shocks, terminal = self._pfwee_shock_paths(T, first_date)
            else:
                shocks, terminal = pf._pfwee_information(m, ws, T, datafile)
            saved = ws.det_shocks
            ws.det_shocks = []                              # the setup command builds the paths without the shocks
            endo, x = pf._make_paths(m, ws, T)
            ws.det_shocks = saved
            cps = [pf.controlled_paths_by_period(m, ws, T, q)        # controlled_paths_by_period(M_, options_, p): the checks
                   for q in range(1, T + 1)]
        except (pf.PerfectForesightError, ValueError, OSError) as exc:
            raise R.ResultsError(f"perfect_foresight_with_expectation_errors_setup: {exc}") from None
        info = Struct()
        info["terminal_info"] = R.mat(terminal)
        info["shocks_info"] = shocks if shocks.ndim == 3 and m.n_exo != 1 or shocks.size == 0 else shocks.reshape(shocks.shape)
        info["controlled_paths_by_period"] = self._pfwee_controlled_grid(cps, T)
        self.set_oo("pfwee", info)
        self.set_oo("endo_simul", R.mat(endo.T))
        self.set_oo("exo_simul", R.mat(x))
        self._pfwee_setup_data = (shocks.copy(), terminal.copy())

    def st_perfect_foresight_with_expectation_errors_solver(self, st):
        self._stmt_keys.setdefault("perfect_foresight", set()).update(st.get("options", {}) or {})
        self._refresh_options(st)
        self._pf_options()
        self.pull()
        self.pfwee_solve()

    def pfwee_solve(self):
        R = _R()
        m = self.model
        what = "perfect_foresight_with_expectation_errors_solver"
        info = self.oo_.get("pfwee")
        if not isinstance(info, Struct) or "shocks_info" not in info:
            raise R.ResultsError(f"{what}: oo_.pfwee is not set: run perfect_foresight_with_expectation_errors_setup first")
        pf, ws, o, T, first_date = self._pfwee_workspace(what)
        if o["pfwee.constant_simulation_length"] and o.get("simul.last_simulation_period"):
            raise R.ResultsError(f"{what}: Options constant_simulation_length and last_simulation_period cannot be "
                                 "used together")
        shocks = np.asarray(info["shocks_info"], float)
        terminal = np.asarray(farr(info["terminal_info"]), float).reshape(m.n_exo, -1)
        shocks = shocks.reshape(m.n_exo, T, T)
        lag, lead = m.info["maximum_lag"], m.info["maximum_lead"]
        E = np.asarray(farr(self.oo_["endo_simul"]), float)
        X = np.asarray(farr(self.oo_["exo_simul"]), float).reshape(-1, m.n_exo)
        if E.shape != (m.n_endo, lag + T + lead) or X.shape[0] != lag + T + lead:
            raise R.ResultsError(f"{what}: oo_.endo_simul or oo_.exo_simul has the wrong size; was the setup command run "
                                 "with the same periods?")
        o["linear"] = pf._model_is_linear(m)
        steady0 = (self.oo_steady_levels().copy(),
                   np.asarray(farr(self.oo_["exo_steady_state"]), float).copy() if m.n_exo else np.zeros(0))
        try:
            out = pf._solve_pfwee(m, ws, T, o, False, None, None, setup=(shocks, terminal, E.T.copy(), X.copy()))
        except pf.PerfectForesightError as exc:
            raise R.ResultsError(f"{what}: {exc}") from None
        self.set_oo("endo_simul", R.mat(out["endo"].T))
        self.set_oo("exo_simul", R.mat(out["exo"]))
        self.set_oo("steady_state", R.col(out["ss"]))
        self.set_oo("exo_steady_state", R.col(out["xss"]))
        init0 = self.oo_.get("initial_steady_state")
        if init0 is None or (isinstance(init0, np.ndarray) and init0.size == 0):
            self.set_oo("initial_steady_state", R.col(steady0[0]))
            self.set_oo("initial_exo_steady_state", R.col(steady0[1]))
        self._last_ss = (np.asarray(out["ss"], float).copy(), np.asarray(out["xss"], float).copy())
        for v, x in zip(m.endo_names, out["ss"]):
            m._oo[v] = float(x)
        # (options_.simul.endval_steady and options_.periods are changed on the function's local copy of options_ only)
        ds = self.oo_.get("deterministic_simulation")
        ds = ds.clone() if isinstance(ds, Struct) else Struct()
        ds["status"] = np.bool_(bool(out["status"]))
        ds["error"] = _F(out["maxerror"])
        ds["homotopy_completion_share"] = _F(out["share"])
        ds["homotopy_iterations"] = _F(out["homotopy_iterations"])
        if out.get("iterations") is not None and not o.get("lmmcp.status"):      # not written by solve_stacked_problem.m's lmmcp branch
            ds["iterations"] = _F(out["iterations"])
        ds["controlled_paths_by_period"] = R.empty()
        self._homotopy_fallback_fields(ds, out)
        self.set_oo("deterministic_simulation", ds)
        self.set_oo("gui.ran_perfect_foresight", np.bool_(bool(out["status"])))
        self.print_perfect_foresight(out["status"])
        self._set_simulated_time_series(first_date)

    @staticmethod
    def _homotopy_fallback_fields(ds, out):
        """perfect_foresight_solver.m records the raw simulations of a marginal linearization in
        oo_.deterministic_simulation.sim1/sim2 (endo_simul, exo_simul, steady_state, exo_steady_state, homotopy_completion_share)."""
        R = _R()
        if out.get("linearization"):
            ds["homotopy_linearization"] = np.bool_(True)
        if out.get("marginal"):
            ds["homotopy_marginal_linearization"] = np.bool_(True)
        for key in ("sim1", "sim2"):
            raw = out.get(key)
            if raw is None:
                continue
            if raw.get("ss") is None:
                ds[key] = _ml.Tainted(f"the raw simulations of a homotopy fallback ({key}) are not stored by pydyn")
                continue
            sub = R.rstruct(f"oo_.deterministic_simulation.{key}")
            sub["endo_simul"] = R.mat(np.asarray(raw["endo"], float).T)
            sub["exo_simul"] = R.mat(np.asarray(raw["exo"], float))
            sub["steady_state"] = R.col(np.asarray(raw["ss"], float))
            sub["exo_steady_state"] = R.col(np.asarray(raw["xss"], float))
            sub["homotopy_completion_share"] = _F(float(raw["share"]))
            ds[key] = sub

    def make_paths(self, which):
        """make_ex_.m / make_y_.m on the live oo_: oo_.exo_simul (with the shocks block's temporary shocks) or
        oo_.endo_simul, from the steady states and the histval/endval blocks."""
        R = _R()
        m = self.model
        pf, ws, o, T, _ = self._pfwee_workspace("make_ex_" if which == "ex" else "make_y_")
        if ws.controlled:
            raise R.ResultsError("make_ex_: perfect_foresight_controlled_paths and shock_paths blocks are not handled here")
        try:
            endo, x = pf._make_paths(m, ws, T)
        except pf.PerfectForesightError as exc:
            raise R.ResultsError(f"make_{which}_: {exc}") from None
        if which == "ex":
            self.set_oo("exo_simul", R.mat(x))
        else:
            self.set_oo("endo_simul", R.mat(endo.T))

    def evaluate_steady_state(self, ys_init, exo_ss, check=True):
        """evaluate_steady_state.m (no steady-state file): the static model solved from ``ys_init`` at the exogenous
        steady state ``exo_ss``, with options_.solve_algo, options_.steady.maxit and options_.solve_tolf (the check flag of the
        fifth argument only matters to steady-state files, which pydyn.dynare() does not combine with this call)."""
        R = _R()
        from .steady import SteadyStateError
        try:
            return self._evaluate_ss(ys_init, exo_ss, check)
        except SteadyStateError as exc:
            raise R.ResultsError(f"evaluate_steady_state: {exc}") from None

    def _evaluate_ss(self, ys_init, exo_ss, check=True):
        from .steady import DYNARE_SOLVE_ALGO, DYNARE_TOLF, steady_state
        m = self.model
        algo = self.opt("solve_algo", DYNARE_SOLVE_ALGO)
        tol = self.opt("solve_tolf", None)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            return steady_state(m, m.params.copy(), guess=np.asarray(ys_init, float).ravel(),
                                exo=np.asarray(exo_ss, float).ravel(), tol=DYNARE_TOLF if tol is None else float(tol),
                                check=bool(check), solve_algo=int(algo), maxit=int(self.opt("steady.maxit", 50)))

    def _ss_start(self):
        """The live oo_.steady_state (levels), else the initval values: ys_init of evaluate_steady_state."""
        m = self.model
        if "steady_state" in self.oo_ and np.asarray(farr(self.oo_["steady_state"])).size == m.n_endo:
            return self.oo_steady_levels()
        return np.array([m._oo.get(v, 0.0) for v in m.endo_names], float)

    def _set_simulated_time_series(self, first_date):
        """``[oo_, Simulated_time_series] = perfect_foresight_solver(...)``: construct_simulation_dseries.m (a dseries of
        the original endogenous variables and the exogenous variables from first_simulation_period - maximum_lag; the
        default first period is 1Y, or, after initval_file, ``oo_.initval_series.dates(1)`` + orig_maximum_lag - 1, and the
        result is then merged with oo_.initval_series, whose values fill the dates before and after the simulation)."""
        m = self.model
        init_series = self.oo_.get("initval_series")
        if isinstance(init_series, _ds.DSeries) and not init_series.nobs:
            init_series = None
        if init_series is not None and not isinstance(init_series, _ds.DSeries) and not (
                isinstance(init_series, np.ndarray) and init_series.size == 0):
            self.I.base.vars["Simulated_time_series"] = _ml.Tainted("oo_.initval_series is not a dseries of pydyn")
            return
        if isinstance(init_series, np.ndarray):
            init_series = None
        from .dates import Date
        if first_date is not None:
            first = first_date
        elif init_series is not None:
            first = init_series.init + (int(m.info.get("orig_maximum_lag", 1)) - 1)
        else:
            first = Date(1, 1)
        nor = len(m.orig_endo_names)
        E = np.asarray(farr(self.oo_["endo_simul"]), float)
        X = np.asarray(farr(self.oo_["exo_simul"]), float) if m.n_exo else np.zeros((E.shape[1], 0))
        init = first - m.info["maximum_lag"]
        names = list(m.orig_endo_names) + list(m.exo_names)
        ds = _ds.DSeries(np.hstack([E[:nor].T, X]), names, init)
        if init_series is not None:                       # merge(oo_.initval_series{names{:}}, ts)
            missing = [n for n in names if n not in init_series.names]
            if missing:
                raise _R().ResultsError(f"construct_simulation_dseries: oo_.initval_series has no variable {missing[0]}")
            lo = min(init_series.init, ds.init)
            hi = max(init_series.init + (init_series.nobs - 1), ds.init + (ds.nobs - 1))
            n_q = int(hi - lo) + 1
            order = sorted(names)                           # unique() sorts the names
            q = np.full((n_q, len(order)), np.nan)
            for c, n in enumerate(order):
                k_o, k_p = init_series.names.index(n), names.index(n)
                o0 = int(init_series.init - lo)
                q[o0:o0 + init_series.nobs, c] = init_series.data[:, k_o]
                p0 = int(ds.init - lo)
                seg = ds.data[:, k_p]                        # the simulation takes precedence where it is not NaN
                q[p0:p0 + ds.nobs, c] = np.where(np.isnan(seg), q[p0:p0 + ds.nobs, c], seg)
            ds = _ds.DSeries(q, order, lo)
        self.I.base.vars["Simulated_time_series"] = ds

    def _pf_recomputed(self, o, live):
        return bool(o["simul.endval_steady"]) or live["ss0"] is not None
