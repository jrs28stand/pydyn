# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# Behaviour follows Dynare 7.2 (matlab/ep/extended_path.m, extended_path_initialization.m, extended_path_shocks.m and the
# ExtendedPathStatement of the preprocessor; Copyright (C) Dynare Team, GPL-3.0-or-later).
"""``extended_path`` (statement and function) on the live workspace of :mod:`pydyn.results`."""
from __future__ import annotations

import importlib
import warnings

import numpy as np

from . import dseries as _ds
from .dates import Date as _Date
from . import extended_path as _ep
from . import extended_path_stoch as _sep
from . import matlab as _ml
from .matlab import MatlabError, Struct, Unsupported, farr, _F


def _R():
    from . import results
    return results


def _pfmod():
    return importlib.import_module(__package__ + ".perfect_foresight")


def _empty(v):
    return isinstance(v, np.ndarray) and v.size == 0


#: places where Dynare 7.2 looks wrong and no ruling has been given: pydyn does as Dynare in both modes (a key taken out of this set
#: gives the default mode the corrected behaviour)
AS_DYNARE = {
    "mc_initial_first_column",        # extended_path_mc.m: replication i starts from initialconditions(:,1), not (:,i)
}


def _as_dynare(key, model):
    """True where Dynare's behaviour is used: the key is in AS_DYNARE, or the run replicates Dynare."""
    return key in AS_DYNARE or bool(getattr(model, "_replicate_dynare_bugs", False))


class ExtendedPathMixin:
    # ------------------------------------------------------------------------------ the statement
    def st_extended_path(self, st):
        """``extended_path(periods=N, ...)``: the options are written into ``options_`` (``periods`` is the sample size), then
        ``[Simulated_time_series, oo_] = extended_path([], N, [], options_, M_, oo_)``."""
        opts = dict(st.get("options", {}) or {})
        periods = opts.pop("periods", None)
        if periods is None:
            raise _R().ResultsError("the 'periods' option of 'extended_path' is mandatory")
        self._refresh_options({"options": opts})
        hyb = opts.get("ep.stochastic.hybrid_order")
        if hyb is not None and int(float(hyb)) > 2:
            self.set_options("k_order_solver", np.bool_(True))
        self.pull()
        ts, oo = self._extended_path(np.zeros((0, 0)), float(periods), np.zeros((0, 0)))
        self.set_global("oo_", oo)
        self.vars["Simulated_time_series"] = ts

    # ------------------------------------------------------------------------------ the function
    def fn_extended_path(self, args, nargout):
        """``[ts, oo_] = extended_path(initialconditions, samplesize, exogenousvariables, options_, M_, oo_)``."""
        if len(args) != 6:
            raise MatlabError("Invalid call to extended_path")
        if not all(isinstance(a, Struct) for a in args[3:6]):
            raise MatlabError("extended_path: the last three arguments must be options_, M_ and oo_")
        saved = {k: self.I.globals[k] for k in ("M_", "options_", "oo_")}
        try:
            for k, v in zip(("options_", "M_", "oo_"), args[3:6]):
                self.set_global(k, v)
            self.pull()
            ts, oo = self._extended_path(args[0], args[1], args[2])
        finally:
            for k, v in saved.items():
                self.I.globals[k] = v
        return [ts, oo][:max(nargout, 1)]

    # ------------------------------------------------------------------------------ the work
    def _extended_path(self, initial, samplesize, exogenous):
        R = _R()
        pf = _pfmod()
        _ds.HOST = self
        m = self.model
        n, nx = m.n_endo, m.n_exo
        info = m.info
        c = self._ep_prepare(initial, samplesize, "extended_path")
        sample, order, o, ss, xss, y0 = c["sample"], c["order"], c["o"], c["ss"], c["xss"], c["y0"]
        ep_periods, algo, hybrid_order, o_ = c["ep_periods"], c["algo"], c["hybrid_order"], c["o_"]
        sim = c["sim"]
        # --- the shocks
        dist = o_("ep.innovation_distribution", "gaussian")
        if self.opt("ep.set_dynare_seed_to_default", 1):
            self.rng.u, self.rng.n = _ml._mt_stream(_F(0)), _ml._mt_stream(_F(0))
        if _empty(exogenous):
            if dist != "gaussian":
                raise Unsupported(f"extended_path: options_.ep.innovation_distribution = '{dist}'", "function")
            from .skewed_kalman import warn_ignored
            warn_ignored(m, "extended_path")
            try:
                shocks = _ep.draw_shocks(self.rng, m.Sigma_e, sample)
            except np.linalg.LinAlgError:
                raise MatlabError("chol: the covariance matrix of the structural innovations is not positive definite") from None
        else:
            if dist == "gaussian" and np.any(np.asarray(xss) != 0):
                raise MatlabError("extended_path: a Gaussian innovation_distribution is incompatible with non-mean 0 exogenous variables.")
            shocks = np.asarray(farr(exogenous), float)
            if shocks.shape[1] != nx or shocks.shape[0] < sample:
                raise MatlabError("extended_path: the exogenous variables must have one column per exogenous variable and at least "
                                  "as many rows as the sample size")
        first = c["first"]
        h_correction = c["h_correction"]
        try:
            with np.errstate(all="ignore"):
                if order > 0:
                    res = _sep.run(m, m.params.copy(), ss, xss, m.Sigma_e, {
                        "periods": ep_periods, "order": order, "nodes": int(o_("ep.stochastic.quadrature.nodes", 5)),
                        "IntegrationAlgorithm": o_("ep.stochastic.IntegrationAlgorithm", "Tensor-Gaussian-Quadrature"),
                        "algo": algo, "h_correction": h_correction},
                        sample, y0, shocks, o, log=self.warnings.append, first_order=c["first_order"])
                else:
                    res = _ep.run(m, sim, {"periods": ep_periods}, sample, y0, shocks, ss, xss,
                                  no_homotopy=bool(self.opt_flag("no_homotopy")), log=self.warnings.append,
                                  first_order=c["first_order"])
        except (_ep.EPError, _sep.SEPError, NotImplementedError, ValueError) as exc:
            raise Unsupported(f"extended_path: {exc}", "function") from None
        lag = int(info["maximum_lag"])
        oo = self.oo_.clone()
        ep = oo.get("extended_path")
        ep = ep.clone() if isinstance(ep, Struct) else Struct()
        ep["status"] = np.bool_(bool(res.status))
        oo["extended_path"] = ep
        if c["first_order_dr"] is not None:
            oo["dr"] = c["first_order_dr"]                # resol's rule: extended_path_initialization.m puts it in oo_.dr
        if hybrid_order > 1:
            # extended_path_initialization.m: oo_.dr = set_state_space(oo_.dr, M_)
            from .perturbation import dr_ordering
            order_var, _sv, _cnt = dr_ordering(m.lead_lag_incidence)
            inv = np.empty(n, int)
            inv[order_var] = np.arange(n)
            old = oo.get("dr")
            dr = old.clone() if isinstance(old, Struct) else Struct()
            dr["order_var"] = R.col(order_var + 1)
            dr["inv_order_var"] = R.row(inv + 1)
            oo["dr"] = dr
        oo["endo_simul"] = R.mat(res.endo.T)
        oo["exo_simul"] = R.mat(res.exo)
        ts = _ds.DSeries(res.endo, list(m.endo_names), first)
        return ts, oo

    def _ep_prepare(self, initial, samplesize, name):
        """The checks and the set-up that ``extended_path.m`` and ``extended_path_mc.m`` (through ``extended_path_initialization.m``)
        share, up to the random draws."""
        R = _R()
        pf = _pfmod()
        m = self.model
        n, nx = m.n_endo, m.n_exo
        info = m.info
        if m.n_exo_det:
            raise MatlabError("Extended path does not support varexo_det.")
        sample = _ml.scalar(samplesize, "extended_path: samplesize")
        if sample != int(sample) or sample < 1:
            raise MatlabError("extended_path: samplesize must be a positive integer")
        sample = int(sample)
        if info["maximum_lag"] == 0:
            raise MatlabError("(Stochastic) Extended path is not supported for purely forward-looking models.")
        o_ = self.opt
        order = int(o_("ep.stochastic.order", 0))
        ep_periods = int(o_("ep.periods", 200))
        if info["maximum_lead"] == 0:
            if order > 0:
                raise MatlabError("Stochastic extended path does not support purely backward-looking models.")
            ep_periods = 1
        if int(info.get("maximum_lag", 1)) != 1:
            raise Unsupported("extended_path for a model with maximum_lag > 1", "function")
        hybrid_order = int(o_("ep.stochastic.hybrid_order", 0))
        algo = int(o_("ep.stochastic.algo", 0))
        if order > 0:
            if algo not in (0, 1):
                raise MatlabError("get_block_world_nbr: This case is not supposed to happen. Please contact the developers.")
            if self.opt_flag("lmmcp.status") and int(o_("ep.solve_algo", 9)) != 10:
                warnings.warn("extended_path: the lmmcp option has no effect with order > 0, as in Dynare 7.2 (the stochastic extended "
                              "path reads options_.ep.solve_algo only): set options_.ep.solve_algo = 10 to impose the complementarity "
                              "conditions")
        cpb = self.M_.get("perfect_foresight_controlled_paths")
        if cpb is not None and not _empty(cpb):
            raise MatlabError("extended_path: command is not compatible with perfect_foresight_controlled_paths block.")
        live = self._sim_live()
        ss, xss = live["ss"], live["xss"]
        # --- initial conditions
        if _empty(initial):
            eh = np.asarray(farr(self.M_["endo_histval"]), float)
            if eh.size == 0:
                y0 = np.asarray(ss, float).copy()
            else:
                if eh.size != n:
                    raise Unsupported("extended_path: M_.endo_histval with several columns", "function")
                y0 = eh.reshape(-1, order="F")
        else:
            y0 = np.asarray(farr(initial), float).reshape(-1, order="F")
            if y0.size != n:
                raise MatlabError("extended_path: the initial conditions must be a vector with one value per endogenous variable")
        # --- options of the perfect-foresight solver
        self._pf_options()
        o = pf._resolve_options(m, False, {})
        o["dynatol.f"] = float(o_("dynatol.f", 1e-5))              # Dynare's defaults (default_option_values.m)
        o["dynatol.x"] = float(o_("dynatol.x", 1e-5))
        o["trust_region_initial_step_bound_factor"] = float(o_("trust_region_initial_step_bound_factor", 1.0))
        o["simul.maxit"] = int(o_("ep.maxit", 500))
        o["solve_algo"] = int(o_("ep.solve_algo", 9))
        o["stack_solve_algo"] = int(o_("ep.stack_solve_algo", 7))
        o["periods"] = ep_periods
        o["linear"] = pf._model_is_linear(m)
        if o["solve_algo"] == 11:
            raise Unsupported("extended_path with ep.solve_algo = 11 (the PATH solver)", "function")
        if o["solve_algo"] == 10:
            o["lmmcp.status"] = True
        lm = o_("lmmcp.TolFun", None)
        if lm is not None:
            o["lmmcp.tolfun"] = float(lm)
        ip = o_("initial_period", None)
        if ip is None or (isinstance(ip, float) and np.isnan(ip)):
            first = _Date(1, 1)
        elif isinstance(ip, str):
            first = _Date.parse(ip)
        else:
            raise MatlabError("extended_path: option initial_period be a date.")
        h_correction = None
        if hybrid_order:
            h_correction = self._hybrid_correction(hybrid_order)
        sim = pf._Sim(m, m.params.copy(), np.zeros((0, n)), np.zeros((0, nx)), ss, xss, None, None, o, False, None, None)
        fo_dr = fo_new = None
        if self.opt_flag("ep.use_first_order_solution_as_initial_guess"):
            fo_dr, fo_new = self._ep_first_order(ss)
        return dict(sample=sample, order=order, o=o, ss=ss, xss=xss, y0=y0, ep_periods=ep_periods, algo=algo,
                    hybrid_order=hybrid_order, o_=o_, sim=sim, first=first, h_correction=h_correction,
                    first_order=fo_dr, first_order_dr=fo_new)

    # ------------------------------------------------------------------------------ the first-order rule as initial guess
    def _ep_first_order(self, ss):
        """``extended_path_initialization.m`` with ``ep.use_first_order_solution_as_initial_guess``: ``options_.order = 1``, ``oo_.dr =
        set_state_space(dr, M_)`` and ``resol(...)`` at the steady state; ``info(1) ~= 0`` goes to ``print_info``, which stops with the
        error message unless ``options_.noprint`` (then Dynare goes on with the unusable ``oo_.dr`` and fails in ``simult_``:
        refused here).  Returns ``(the rule for extended_path.first_order_guess, oo_.dr as resol returns it)``."""
        from .perturbation import BlanchardKahnError, first_order
        from .steady import SteadyStateError
        m = self.model
        if int(self.model.info["maximum_lag"]) != 1:
            raise Unsupported("extended_path for a model with maximum_lag > 1", "function")
        if self.opt_flag("loglinear"):
            raise Unsupported("ep.use_first_order_solution_as_initial_guess with loglinear", "function")
        qz = self._qz()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sol = first_order(m, ys=np.asarray(ss, float), params=m.params.copy(), qz_criterium=qz)
        except (BlanchardKahnError, SteadyStateError) as exc:
            code = int(getattr(exc, "info", (0,))[0]) if getattr(exc, "info", None) else 0
            if code in (3, 4):                                  # dyn_first_order_solver.m: the Blanchard-Kahn counts
                stmts = self.model.statements[:max(self.last_k, -1) + 1]
                qz_set = (self.opt("qz_criterium") is not None
                          or any(st.get("statementName") in ("stoch_simul", "check") for st in stmts))
                from .dynare_bugs import dynare_bug
                rep = bool(getattr(self.model, "_replicate_dynare_bugs", False))
                obscure = "=: nonconformant arguments (op1 is 1x1, op2 is 0x0)"
                if not qz_set and dynare_bug("ep-first-order-guess-empty-qz-criterium", rep, self.model):
                    # options_.qz_criterium is still [] (stoch_simul and check set it): info(2) = temp'*temp fails on an empty temp
                    raise MatlabError(obscure) from None
                if self.opt_flag("noprint") and dynare_bug("ep-first-order-guess-noprint", rep, self.model):
                    # print_info is silent, oo_.dr has no ghu and simult_ stops at y_(order_var,:) = dr.ghu*...
                    raise MatlabError(obscure) from None
                raise MatlabError("Blanchard & Kahn conditions are not satisfied: "
                                  + ("no stable equilibrium." if code == 3 else "indeterminacy.")) from None   # get_error_message.m
            raise Unsupported(f"ep.use_first_order_solution_as_initial_guess when resol fails ({exc}): Dynare's message "
                              "(get_error_message.m) is not reproduced for this failure", "function") from None
        dr = sol.as_dr()
        new = self._make_dr(sol, dr, 1, qz)
        from .perturbation import dr_ordering
        _ov, _sv, cnt = dr_ordering(m.lead_lag_incidence)
        order_var = np.asarray(sol.order_var, int)
        nstat = int(cnt["nstatic"])
        return dict(ys=np.asarray(sol.ys, float), order_var=order_var, ghx=np.asarray(sol.ghx, float), ghu=np.asarray(sol.ghu, float),
                    nstatic=nstat, nspred=len(sol.state_var)), new

    # ------------------------------------------------------------------------------ the hybrid correction
    def _hybrid_correction(self, hybrid_order):
        """``pfm.h_correction`` of ``extended_path_initialization.m`` and ``solve_stochastic_perfect_foresight_model_{0,1}.m``: the
        rule of order ``hybrid_order`` (``resol`` with ``options.order = hybrid_order``), then with ``hybrid_order = 2`` half its
        constant (``0.5*ghs2``) and above 2 its constant ``g_0`` (k-order solver), in declaration order; ``hybrid_order = 1``
        adds nothing (Dynare warns).  The order-2 rule comes from the k-order library once ``options_.k_order_solver`` is set
        (the preprocessor sets it for any ``extended_path(hybrid > 2)`` statement, for the rest of the file), else from
        Dynare's MATLAB second-order solver."""
        if hybrid_order == 1:
            self.warnings.append("extended_path:: hybrid=1 is equivalent to hybrid=0 (option value must be an integer greater "
                                 "than 1 to be effective).")
            return np.zeros(self.model.n_endo)
        if hybrid_order < 0:
            raise MatlabError("extended_path: options_.ep.stochastic.hybrid_order must be non-negative")
        from .korder import KOrderError, k_order
        from .second_order import order2_rules
        from .perturbation import BlanchardKahnError
        m = self.model
        live = self._sim_live()
        kos = self.opt_flag("k_order_solver")
        if hybrid_order > 2 and not kos:
            raise MatlabError("You need to set k_order_solver for order>2")                 # stochastic_solvers.m
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kw = dict(ys=np.asarray(live["ss"], float), params=m.params.copy(), Sigma_e=np.asarray(m.Sigma_e, float))
                if hybrid_order == 2:
                    dr = order2_rules(m, solver="korder" if kos else None, **kw)
                else:
                    dr = k_order(m, order=hybrid_order, pruning=self.opt_flag("pruning"), **kw)
        except (KOrderError, BlanchardKahnError) as exc:
            raise MatlabError(f"extended_path: the decision rule of order {hybrid_order} (hybrid correction) cannot be computed: "
                              f"{exc}") from None
        h = np.zeros(m.n_endo)
        ov = np.asarray(dr["order_var"], int)
        if hybrid_order == 2:
            h[ov] = 0.5 * np.asarray(dr["ghs2"], float).ravel()
        else:
            h[ov] = np.asarray(dr["g_0"], float).ravel()
        return h

    # ------------------------------------------------------------------------------ extended_path_mc
    def fn_extended_path_mc(self, args, nargout):
        """``Simulations = extended_path_mc(initialconditions, samplesize, replic, exogenousvariables, options_, M_, oo_)``: ``replic``
        extended-path simulations (order 0) with shocks drawn one replication after the other."""
        if len(args) != 7:
            raise MatlabError("Invalid call to extended_path_mc")
        if not all(isinstance(a, Struct) for a in args[4:7]):
            raise MatlabError("extended_path_mc: the last three arguments must be options_, M_ and oo_")
        saved = {k: self.I.globals[k] for k in ("M_", "options_", "oo_")}
        try:
            for k, v in zip(("options_", "M_", "oo_"), args[4:7]):
                self.set_global(k, v)
            self.pull()
            out = self._extended_path_mc(args[0], args[1], args[2], args[3])
        finally:
            for k, v in saved.items():
                self.I.globals[k] = v
        return [out][:max(nargout, 1)]

    def _extended_path_mc(self, initial, samplesize, replic, exogenous):
        pf = _pfmod()
        _ds.HOST = self
        m = self.model
        n, nx = m.n_endo, m.n_exo
        R = int(_ml.scalar(replic, "extended_path_mc: replic"))
        given = None
        if not _empty(initial):              # one column, or one per replication
            given = np.atleast_2d(np.asarray(farr(initial), float))
            if given.shape[0] != n:
                raise MatlabError("extended_path: the initial conditions must have one row per endogenous variable")
        c = self._ep_prepare(initial if given is None else _R().mat(given[:, :1]),
                             samplesize, "extended_path_mc")
        sample, order, o, ss, xss, y0 = c["sample"], c["order"], c["o"], c["ss"], c["xss"], c["y0"]
        o_ = c["o_"]
        if order > 0:
            raise Unsupported("extended_path_mc with a stochastic extended path (options_.ep.stochastic.order > 0: Dynare's own "
                              "function does not set up the tree there)", "function")
        init = y0.reshape(-1, 1) if given is None else given
        if init.shape[1] == 1:
            init = np.tile(init, (1, R))
        elif init.shape[1] != R:
            raise MatlabError("extended_path_mc: Wrong size. Number of columns in first argument should match the value of the third argument!")
        # extended_path_mc.m starts every replication from the first column (initialconditions(:,1)), whatever the others hold
        if _as_dynare("mc_initial_first_column", m):
            if np.any(init != init[:, :1]):
                self.warnings.append("extended_path_mc: every replication starts from the first column of the initial conditions, "
                                     "as in Dynare 7.2")
            init = np.tile(init[:, :1], (1, R))
        if _empty(exogenous):
            exo3 = None
        else:
            exo3 = np.asarray(farr(exogenous), float)
            if exo3.ndim < 3 or exo3.shape[2] != R:
                raise MatlabError("extended_path_mc: Wrong dimensions. Fourth argument must be a 3D array with as many pages as the value "
                                  "of the third argument!")
        dist = o_("ep.innovation_distribution", "gaussian")
        pos = np.flatnonzero(np.diag(np.asarray(m.Sigma_e, float)) > 0)
        k_eff = pos.size
        if self.opt("ep.set_dynare_seed_to_default", 1):
            self.rng.u, self.rng.n = _ml._mt_stream(_F(0)), _ml._mt_stream(_F(0))
        data = np.full((n, sample + 1, R), np.nan)
        vexo = np.full((k_eff, sample + 1, R), np.nan)
        info = np.full(R, np.nan)
        for i in range(R):
            if exo3 is None:
                if dist != "gaussian":
                    raise Unsupported(f"extended_path_mc: options_.ep.innovation_distribution = '{dist}'", "function")
                try:
                    shocks = _ep.draw_shocks(self.rng, m.Sigma_e, sample)
                except np.linalg.LinAlgError:
                    raise MatlabError("chol: the covariance matrix of the structural innovations is not positive definite") from None
            else:
                if dist == "gaussian" and np.any(np.asarray(xss) != 0):
                    raise MatlabError("extended_path: a Gaussian innovation_distribution is incompatible with non-mean 0 exogenous variables.")
                shocks = exo3[:, :, i]
                if shocks.shape[1] != nx or shocks.shape[0] < sample:
                    raise MatlabError("extended_path_mc: the exogenous variables must have one column per exogenous variable and "
                                      "at least as many rows as the sample size")
            if k_eff != nx:
                raise MatlabError("extended_path_mc: =: nonconformant arguments (the innovations of the periods are stored in "
                                  "a vector with one row per shock with a positive variance)")
            try:
                with np.errstate(all="ignore"):
                    res = _ep.run(m, c["sim"], {"periods": c["ep_periods"]}, sample, init[:, i], shocks, ss, xss,
                                  no_homotopy=bool(self.opt_flag("no_homotopy")), log=self.warnings.append,
                                  first_order=c["first_order"])
            except (_ep.EPError, NotImplementedError, ValueError) as exc:
                raise Unsupported(f"extended_path_mc: {exc}", "function") from None
            path = res.endo                                    # (lag + sample) x n, NaN from the period that failed
            data[:, :, i] = path.T
            vexo[:, 0, i] = 0.0
            if res.status:
                filled = sample
            else:
                bad = np.flatnonzero(~np.isfinite(path).all(axis=1))
                filled = int(bad[0]) if bad.size else sample   # periods 2 .. failing period are stored
            vexo[:, 1:filled + 1, i] = shocks[:filled][:, pos].T
            info[i] = 1.0 if res.status else 0.0
            if not res.status:
                self.warnings.append(f"extended_path_mc: No convergence of the (stochastic) perfect foresight solver (in period "
                                     f"{filled + 1}, iteration {i + 1})!")
        out = Struct()
        out["innovations"] = vexo
        out["data"] = data
        out["info"] = info.reshape(-1, 1)
        return out
