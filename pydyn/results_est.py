# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# The fields written follow Dynare 7.2 (matlab/kalman/store_smoother_results.m, matlab/estimation/
# dynare_estimation_1.m, matlab/calib_smoother.m; Copyright (C) Dynare Team, GPL-3.0-or-later).
"""``estimation`` (mode, smoother) and ``calib_smoother`` on the live workspace of :mod:`pydyn.results`."""
from __future__ import annotations

import os
import re
import contextlib
import math
import warnings
from pathlib import Path

import numpy as np

from . import matlab as _ml
from . import options as _opt
from .dynare_bugs import dynare_bug, quiet_numerics
from .perturbation import BlanchardKahnError as _BlanchardKahnError, dr_ordering
from .steady import SteadyStateError as _SteadyStateError
from .samplers import SamplerError as _SamplerError
from .matlab import Cell, MatlabError, Struct, Tainted, Unsupported, farr, truth, _F
from .results_post import PosteriorAnalysisMixin, ConvergenceMixin, DiscretionaryMixin, ModeCheckMixin, FileOutputMixin, EstimationChecksMixin, \
    ModelComparisonMixin


def _R():
    from . import results
    return results

def R_empty():
    return np.zeros((0, 0))


def _num2str_value(x):
    """The number Octave's ``num2str (x)`` writes for a real non-integer scalar: ``max (floor (log10 (abs (x))) + 5, 5)``
    significant digits (16 at most), read back."""
    import math
    if x == int(x) and abs(x) < 1e15:
        return float(x)
    d = math.floor(math.log10(abs(x))) if x != 0 and math.isfinite(x) else 0
    d = min(max(d + 5, 5), 16)
    return float("%.*g" % (d, x))


class CovarianceDraws:
    """The covariance arrays (n x n x periods) of the posterior draws, by blocks of rows.  Above ``IN_MEMORY`` bytes they are in a temporary file, as
    Dynare keeps them in files."""

    IN_MEMORY = 1 << 30

    def __init__(self, shape, draws):
        self.count, size = 0, (shape[0], draws) + tuple(shape[1:])
        self._file = None
        if 8 * int(np.prod(size, dtype=float)) > self.IN_MEMORY:
            import tempfile
            try:
                self._file = tempfile.TemporaryFile(prefix="pydyn_draws_")
                os.posix_fallocate(self._file.fileno(), 0, 8 * int(np.prod(size, dtype=float)))       # no room: said now, not by a signal later
                self.x = np.memmap(self._file, dtype=float, mode="r+", shape=size)
            except (OSError, AttributeError, ValueError):
                self._file = None
        if self._file is None:
            self.x = np.empty(size)

    def add(self, a):
        self.x[:, self.count] = np.asarray(a, float)
        self.count += 1

    def blocks(self):
        """For each row: columns x periods x draws."""
        for row in self.x:
            yield np.moveaxis(np.array(row[:self.count]), 0, -1)[None]


#: the real-time decomposition runs the smoother on growing samples, the ensemble smoother on that of the estimation
_REALTIME_ENKF = ("the ensemble smoother of obc_filter='enkf' runs on the whole sample only; write parameter_set=calibration (after the "
                  "estimation M_.params holds the estimates), which uses OccBin's piecewise smoother")


class EstimationMixin(PosteriorAnalysisMixin, ConvergenceMixin, DiscretionaryMixin, ModeCheckMixin, FileOutputMixin, EstimationChecksMixin,
                      ModelComparisonMixin):
    # ------------------------------------------------------------------ smoother results
    def _store_smoother(self, res, nk_filtered):
        """oo_.SmoothedVariables, ... as matlab/kalman/store_smoother_results.m writes them (columns, T x 1)."""
        R = _R()
        m = self.model
        self._smooth_prefilter = int(res.options.get("prefilter", 0) or 0) == 1
        self._smooth_res = res                      # what forecasts.run(..., 'smoother') starts from
        sel = self._selected_variables()            # None, or (names, declaration-order columns of the k-step arrays)
        for f in ("Smoother", "SmoothedVariables", "UpdatedVariables", "FilteredVariables",
                  "FilteredVariablesKStepAhead", "FilteredVariablesShockDecomposition",
                  "FilteredVariablesKStepAheadVariances", "SmoothedShocks", "SmoothedMeasurementErrors"):
            self._drop_oo(f)
        sm = R.rstruct("oo_.Smoother")
        sm["occbin"] = np.bool_(False)
        sm["loglinear"] = np.bool_(bool(res.loglinear))
        sm["SteadyState"] = R.col(res.SteadyState)
        sm["TrendCoeffs"] = R.col(res.TrendCoeffs if res.TrendCoeffs is not None else np.zeros(m.n_endo))
        trend = R.rstruct("oo_.Smoother.Trend")
        for v in m.endo_names:
            trend[v] = R.col(res.Trend.get(v, np.zeros(res.nobs)))
        sm["Trend"] = trend
        const = R.rstruct("oo_.Smoother.Constant")
        keep = set(sel[0]) | set(m.varobs) if sel else None          # the observed variables' constants are always stored
        for v in m.endo_names:
            if v in res.Constant and (keep is None or v in keep):
                const[v] = R.col(res.Constant[v])
        sm["Constant"] = const
        init = R.rstruct("oo_.Smoother.Init_State")
        for v in m.endo_names:
            if v in res.Init_State and (sel is None or v in sel[0]):
                init[v] = _F(float(res.Init_State[v]))
        if res.Init_State_Vector is not None:
            sm["Init_State"] = init
        if res.Init_State_Vector is not None:          # the inversion filter's smoother has no initial state
            sm["Init_State_Vector"] = R.col(res.Init_State_Vector)
        if res.Variance is not None:                   # options_.filter_covariance (n_endo x n_endo x T+1)
            sm["Variance"] = R.mat(res.Variance)
        if res.State_uncertainty is not None:          # options_.smoothed_state_uncertainty
            sm["State_uncertainty"] = R.mat(res.State_uncertainty)
            sm["Init_State_uncertainty"] = R.mat(res.Init_State_uncertainty)
        self.set_oo("Smoother", sm)
        for field, src in (("SmoothedVariables", res.SmoothedVariables), ("UpdatedVariables", res.UpdatedVariables)):
            s = R.rstruct("oo_." + field)
            for v in m.endo_names:
                if v in src and (sel is None or v in sel[0]):
                    s[v] = R.col(src[v])
            self.set_oo(field, s)
        if nk_filtered and res.FilteredVariables:
            s = R.rstruct("oo_.FilteredVariables")
            for v in m.endo_names:
                if v in res.FilteredVariables and (sel is None or v in sel[0]):
                    s[v] = R.col(res.FilteredVariables[v])
            self.set_oo("FilteredVariables", s)
            if res.FilteredVariablesKStepAhead is not None:     # (steps, n_endo, T + max step), declaration order
                fk, fv = res.FilteredVariablesKStepAhead, res.FilteredVariablesKStepAheadVariances
                if sel is not None:
                    # store_smoother_results.m: the saved variables in decision-rule order, then A(:,p,:) = A with
                    # p = sort permutation of their declaration positions (literally, as Dynare does)
                    dec = np.array(sel[1], int)                              # declaration indices, ascending dr position
                    p = np.argsort(dec, kind="stable")
                    sub = fk[:, dec, :]
                    fk = np.empty_like(sub)
                    fk[:, p, :] = sub
                self.set_oo("FilteredVariablesKStepAhead", R.mat(fk))
                if fv is not None:
                    if sel is not None:         # PK(steps, saved, saved, :) permuted in both variable dimensions like aK
                        sub = fv[:, dec, :, :][:, :, dec, :]
                        fv = np.empty_like(sub)
                        fv[:, p[:, None], p[None, :], :] = sub
                    self.set_oo("FilteredVariablesKStepAheadVariances", R.mat(fv))
            if self.opt_flag("filter_decomposition") and res.FilteredVariablesShockDecomposition is not None:
                fd = res.FilteredVariablesShockDecomposition        # (steps, n_endo, shocks, T + max step), declaration order
                if sel is not None:                                  # the saved variables, permuted like aK
                    sub = fd[:, dec, :, :]
                    fd = np.empty_like(sub)
                    fd[:, p, :, :] = sub
                self.set_oo("FilteredVariablesShockDecomposition", R.mat(fd))
        s = R.rstruct("oo_.SmoothedShocks")
        for v in m.exo_names:
            s[v] = R.col(res.SmoothedShocks[v])
        self.set_oo("SmoothedShocks", s)
        # store_smoother_results.m: unless M_.H is the scalar 0 (zeros(1, 1) equals 0; a larger zero matrix does not)
        zero_h = len(res.varobs) > 1 and getattr(m, "_me_declared", False)
        if (getattr(self, "_H_matrix", False) or zero_h) and not res.SmoothedMeasurementErrors:
            s = R.rstruct("oo_.SmoothedMeasurementErrors")
            for v in res.varobs:
                s[v] = R.col(np.zeros(res.nobs))
            self.set_oo("SmoothedMeasurementErrors", s)
        if res.me_cov is not None and np.any(np.asarray(res.me_cov, float) != 0) and res.SmoothedMeasurementErrors:
            s = R.rstruct("oo_.SmoothedMeasurementErrors")
            for v in res.varobs:
                s[v] = R.col(res.SmoothedMeasurementErrors[v])
            self.set_oo("SmoothedMeasurementErrors", s)

    def _refuse_selected_variables(self, est, mh_replic):
        """selected_variables_only: the classical smoother (store_smoother_results.m) and the posterior smoother's draws (pm3.m
        on the saved variables, which are the variables of the estimation list) are reproduced; the covariance arrays of the
        restricted state space are not."""
        R = _R()
        self._mh_eff = mh_replic if est.prior.is_bayesian else 0         # dynare_estimation_init.m: no priors, no Metropolis
        sel = self._selected_variables()
        if sel is None:
            return
    def _selected_variables(self):
        """options_.selected_variables_only (dynare_estimation_init.m): the variables of the estimation / calib_smoother
        list (names; declaration indices in decision-rule order) that the smoother results keep, or None for all.
        Classical forecasts without a posterior ignore the option."""
        if not self.opt_flag("selected_variables_only"):
            return None
        if int(self.opt("forecast", 0) or 0) > 0 and int(getattr(self, "_mh_eff", None) if getattr(self, "_mh_eff", None) is not None
                                                      else np.max(np.atleast_1d(self.opt("mh_replic", 0) or 0))) == 0 \
                and not self.opt_flag("load_mh_file"):
            return None
        m = self.model
        names = list(getattr(self, "_sel_vars", None) or [])
        from .perturbation import dr_ordering
        order_var = dr_ordering(m.lead_lag_incidence)[0]
        inv = np.empty(m.n_endo, int)
        inv[order_var] = np.arange(m.n_endo)
        dec = sorted({m._ie[v] for v in names}, key=lambda i: inv[i])
        return [m.endo_names[i] for i in dec], dec

    def _estimation_order(self, st, *kinds):
        """options_.order is a stoch_simul default (2) here; estimation and the smoothers work at the order the
        statement gives, else at 1 (dynare_estimation_init)."""
        if "order" not in (st.get("options") or {}):
            for k in kinds:
                self.model.options.get(k, {}).pop("order", None)
                self.model._options_parsed.get(k, {}).pop("order", None)

    def _drop_oo(self, name):
        oo = self.oo_
        if name in oo:
            d = {k: v for k, v in oo.items() if k != name}
            R = _R()
            self.set_global("oo_", R.tag_tree(Struct(d), "oo_"))

    def _smoother_options(self, kind):
        """Keywords of pydyn.smoother.smooth that the live options_ give (the model's option dicts follow options_)."""
        return {}

    def _init_filter_options(self):
        """dynare_estimation_init.m: filter_step_ahead requires filtered_vars and the reverse (filter_step_ahead = 1),
        and options_.nk = max(options_.filter_step_ahead)."""
        fsa = self.opt("filter_step_ahead", None)
        fsa = [] if fsa is None else (fsa if isinstance(fsa, list) else [fsa])
        if not self.opt_flag("filtered_vars") and fsa:
            self.set_options("filtered_vars", np.bool_(True))
        if self.opt_flag("filtered_vars") and (not fsa or fsa == [0]):
            self.set_options("filter_step_ahead", np.float64(1))
            fsa = [1]
        if fsa != [0]:                              # max([]) = []
            self.set_options("nk", np.float64(max(fsa)) if fsa else np.zeros((0, 0)))

    def _particle_options_left(self):
        """check_particle_filter_options.m: the keys of ``particle_filter_options`` as fields of options_.particle, and the name of
        the filter's function."""
        from .samplers import read_key_value_string
        names = {"sis": "sequential_importance_particle_filter", "apf": "auxiliary_particle_filter", "gf": "gaussian_filter",
                 "gmf": "gaussian_mixture_filter", "cpf": "conditional_particle_filter", "nlkf": "nonlinear_kalman_filter"}
        out = {}
        alg = str(self.opt("particle.filter_algorithm", "sis")).lower()
        if alg in names:
            out["particle.algorithm"] = names[alg]
        for key, val in read_key_value_string(self.opt("particle.particle_filter_options", "") or ""):
            field = {"unscented_alpha": "unscented.alpha", "unscented_beta": "unscented.beta",
                     "unscented_kappa": "unscented.kappa"}.get(key, key)
            if isinstance(val, str) and val.lower() in ("true", "false"):
                val = val.lower() == "true"
            out["particle." + field] = _R().option_value(val)
        return out

    # ------------------------------------------------------------------ calib_smoother
    def st_calib_smoother(self, st):
        from .smoother import smooth, SmootherError
        R = _R()
        self._refresh_options(st)
        kept_logged = self._estimation_init_logged()    # evaluate_smoother.m does not undo it (a Dynare bug, corrected by default)
        if "parameter_set" not in (st.get("options") or {}):
            self.set_options("parameter_set", "calibration")     # the preprocessor's CalibSmootherStatement
        fo = self.opt("first_obs", None)
        if fo is None or (np.ndim(fo) == 0 and fo != fo):
            self.set_options("first_obs", np.float64(1))        # dynare_estimation_init sets it; calib_smoother returns before
                                                                # dynare_estimation_1 resets it to NaN
        self._init_filter_options()
        self.set_M("dname", self.name)                 # dynare_estimation_init.m, called with an empty dname
        self.pull()
        self._estimation_order(st, "calib_smoother", "estimation")
        self._sel_vars = list(self._estimation_var_list(st))
        self._mh_eff = None
        m = self.model
        if kept_logged:                             # replicate_dynare_bugs: dynare_estimation_init.m from the logged values
            params0 = m.params
            if m.estimated_entries():
                from .estimation import Estimation
                with quiet_numerics():
                    e0 = Estimation(m)
                params0 = e0.calibration(e0.x0)["params"]
            self._estimation_init_steady_from_logged("calib_smoother", params0)
        self._refuse_unfaithful_smoother()
        if any("var" in e and e["var"] in m.varobs for e in m.estimated_entries()):
            self._H_matrix = True                   # set_prior.m: M_.H = zeros(nvarobs, nvarobs) if it was the scalar 0
        occ = self._occbin_run_options("calib_smoother")
        kw = self._parameter_set(self.opt("parameter_set", None), "calib_smoother")
        try:
            with quiet_numerics():
                res = smooth(m, smoother_redux=bool(self.opt_flag("smoother_redux")), **kw, **({} if occ is None else {"occbin": occ}))
        except (_BlanchardKahnError, _SteadyStateError) as exc:      # DsgeSmoother.m: print_info(info, options_.noprint)
            raise self._smoother_info_error("calib_smoother", exc) from None
        except (SmootherError, NotImplementedError) as exc:
            raise R.ResultsError(f"calib_smoother: {exc}", matlab_message=getattr(exc, "matlab_message", None)) from None
        params0, Sigma0 = m.params.copy(), np.array(m.Sigma_e, float)
        m.params[:] = np.asarray(res.params, float)
        if res.Sigma_e is not None:
            m.Sigma_e = np.asarray(res.Sigma_e, float)
        self.push()
        self._solve_dr_at_current()
        est_ = self._set_prior_if_any()
        self._store_smoother_results(res, bool(self.opt_flag("filtered_vars")), calib=True)
        self.fig_classical_smoother(res, 0 if est_ is None else self._estimated_me_count(est_))
        # CalibSmootherStatement::writeOutput sets smoother and order = 1; evaluate_smoother.m returns the options_ of
        # dynare_estimation_init.m.  They stay for the commands and MATLAB lines that follow
        self.set_options("smoother", np.bool_(True))
        self.set_options("order", _F(1.0))
        self._options_after_init(est_, res.smoothed.shape[0])
        # DsgeSmoother.m sets the parameters (those of the steady-state file included) in its own copy of M_
        m.params[:], m.Sigma_e = params0, Sigma0
        self.push()
        self.set_oo("gui", R.struct_set(self.oo_["gui"], "ran_calib_smoother", np.bool_(True)))

    def _estimation_without_parameters(self, st):
        """``estimation`` without an estimated_params block (dynare_estimation_init.m: empty estim_params_): the smoother at the
        calibrated model, which the statement needs (``Estimation: the 'estimated_params' block is mandatory (unless you are
        running a smoother)``).  Maximisation and sampling have nothing to act on."""
        from .smoother import smooth, SmootherError
        R = _R()
        if not self.opt_flag("smoother"):
            raise R.ResultsError("Estimation: the 'estimated_params' block is mandatory (unless you are running a smoother)",
                                 matlab_message="Estimation: the 'estimated_params' block is mandatory (unless you are running a smoother)")
        mc = self.opt("mode_compute", None)
        if (mc is not None and int(np.max(np.atleast_1d(mc))) != 0) or self.opt("mode_file", None):
            # (mh_replic is of no consequence: the sampler needs priors, dynare_estimation_1.m: any(pshape > 0) && mh_replic)
            raise R.ResultsError("estimation without an estimated_params block: only the smoother at the calibrated parameters "
                                 "(mode_compute=0, no mode_file) is supported")
        if int(self.opt("forecast", 0) or 0) > 0:
            raise R.ResultsError("estimation without an estimated_params block: forecast is not supported")
        m = self.model
        occ = self._occbin_run_options("estimation")
        if not len(m.Skew_e) or self._opt_scalar("kalman_algo") == 5:      # (dynare_estimation_init.m stops otherwise)
            self.update_csn("estimation")                                  # dynare_estimation_1.m: set_all_parameters
        try:
            with quiet_numerics():
                res = smooth(m, smoother_redux=bool(self.opt_flag("smoother_redux")), **({} if occ is None else {"occbin": occ}))
        except (_BlanchardKahnError, _SteadyStateError) as exc:      # DsgeSmoother.m: print_info(info, options_.noprint)
            raise self._smoother_info_error("estimation", exc) from None
        except (SmootherError, NotImplementedError) as exc:
            raise R.ResultsError(f"estimation: smoother: {exc}", matlab_message=getattr(exc, "matlab_message", None)) from None
        m.params[:] = np.asarray(res.params, float)
        if res.Sigma_e is not None:
            m.Sigma_e = np.asarray(res.Sigma_e, float)
        self.push()
        self._est_left.update(est=None, nobs=res.smoothed.shape[0], early=True)
        # dynare_estimation_1.m restores mode_compute and mh_replic at its end only, not at the return after the smoother
        self._est_left.setdefault("options", {}).update(mode_compute=_F(0.0), mh_replic=_F(0.0))
        self._solve_dr_at_current()
        self._set_prior_if_any()
        self._store_smoother_results(res, bool(self.opt_flag("filtered_vars")))
        self.fig_classical_smoother(res, 0)
        self.set_oo("gui", R.struct_set(self.oo_["gui"], "ran_estimation", np.bool_(True)))

    # ------------------------------------------------------------------ OccBin smoother (occbin.DSGE_smoother)
    def _occbin_linear_likelihood(self):
        """``options_.occbin.likelihood.status = false``: an estimation of an OccBin model with the linear filter."""
        status = self.opt("occbin.likelihood.status", None)
        return status is not None and not bool(np.all(status))

    def _occbin_run_options(self, what):
        """The OccBin options of an estimation / calib_smoother run (``occbin_setup`` and ``occbin_solver`` statements run so far,
        and ``options_.occbin.*`` lines of the .mod file), or None for a model without occbin_constraints.  As
        dynare_estimation_init.m, the content of the earlier shocks(surprise) blocks is deleted."""
        from . import occbin_filter as _of
        m = self.model
        if not getattr(m, "occbin_constraints", None):
            return None
        over = {}
        for k in _of.DEFAULTS:                     # options_.occbin as it stands: occbin_setup and occbin_solver have written theirs
            v = self.opt(f"occbin.{k}", None)
            if v is not None:
                over[k] = v
        stm = list(getattr(self, "_occ_stmts", []))
        o = _of.occbin_options(m, over, what=what, statements=stm)
        from . import occbin_ppf as _ppf
        if what == "calib_smoother" and _ppf.requested(o):
            from .dynare_bugs import warn_outer
            warn_outer("calib_smoother: options_.occbin.filter.particle.status and .init_periods_using_particles act on the likelihood "
                       "of the piecewise Kalman filter only; the smoother does not use them (as in Dynare 7.2)", UserWarning)
        self._delete_surprise_shocks()
        if o.get("smoother.inversion_filter"):
            # dynare_estimation_init.m: the inversion filter supports neither filter_step_ahead / filtered_vars, nor filter_covariance,
            # nor smoothed_state_uncertainty: they are switched off (in options_ too)
            off = []
            if self.opt("nk", None) not in (None, []) or self.opt("filter_step_ahead", None):
                off.append("filter_step_ahead and filtered_variables")
                self.set_options("nk", R_empty())
                self.set_options("filter_step_ahead", R_empty())
                self.set_options("filtered_vars", _F(0.0))
            for key in ("filter_covariance", "smoothed_state_uncertainty"):
                if self.opt_flag(key):
                    off.append(key)
                    self.set_options(key, np.bool_(False))
            for name in off:
                print(f"dynare_estimation_init: the inversion filter does not support {name}. Disabling the option.")
            if off:
                self.pull()                         # the smoothers that follow read them, those of the chain's draws too
        return o

    def _occbin_regime_grid(self, regimes, name, k):
        """A regime history (``(regime, regimestart)`` per constraint and period) as Dynare's struct array
        ``struct('regime', .., 'regimestart', ..)`` (``regime1``, ``regimestart1``, ... with two constraints)."""
        elems = []
        for rh in regimes:
            d = Struct()
            for j in range(k):
                reg, start = rh[j]
                suf = "" if k == 1 else str(j + 1)
                d["regime" + suf] = np.array([[bool(x) for x in reg]], dtype=bool)
                d["regimestart" + suf] = np.array([[float(x) for x in start]], float)
            elems.append(d)
        return _ml.StructGrid((1, len(elems)), elems)

    def _store_smoother_results(self, res, nk_filtered, calib=False):
        """store_smoother_results.m, and for the OccBin smoother what dynare_estimation_1.m (estimation) or evaluate_smoother.m
        (calib_smoother) write besides: occbin.DSGE_smoother's fields, the inversion filter's regime history (estimation only) or
        error flag (calib_smoother only).  Nothing is stored where the smoother did not succeed."""
        sm = getattr(res, "occbin", None)
        if sm is None:
            return self._store_smoother(res, nk_filtered)
        R = _R()
        if res.occbin_ivf:
            failed = sm.error_flag in (303, 304, 306)
            if calib:                                  # evaluate_smoother.m: error_flag is set, regime_history is not assigned
                occ = self.oo_.get("occbin")
                occ = occ if isinstance(occ, Struct) else R.rstruct("oo_.occbin")
                prev = occ.get("smoother")
                prev = prev if isinstance(prev, Struct) else R.rstruct("oo_.occbin.smoother")
                prev = R.struct_set(prev, "error_flag", _F(1.0 if failed else 0.0))
                self.set_oo("occbin", R.struct_set(occ, "smoother", prev))
            if failed:
                self.warnings.append("IVF: smoother did not succeed. No results will be written to oo_.")
                return
            self._store_smoother(res, nk_filtered)
            if not calib:                              # dynare_estimation_1.m assigns oo_.occbin.smoother.regime_history
                self._store_occbin_smoother(res)
            else:                                      # store_smoother_results.m: oo_.Smoother.occbin = options_.occbin.smoother.status
                self.set_oo("Smoother", R.struct_set(self.oo_["Smoother"], "occbin", np.bool_(True)))
            return
        if sm.error_flag != 0:
            self.warnings.append("OccBin: smoother did not succeed. No results will be written to oo_.")
            self._store_occbin_smoother(res)           # DSGE_smoother has set its own fields by then
            return
        self._store_smoother(res, nk_filtered)
        self._store_occbin_smoother(res)
        self._note_smoother_window(res)

    def _note_smoother_window(self, res):
        """A short smoother_check_ahead_periods: the simulation with the smoothed shocks is run with it and with 200 periods."""
        from .occbin import OccbinError, short_window_message
        from .occbin_filter import _sim_kwargs
        sm, ob = res.occbin, res.occbin_model
        sim = _sim_kwargs(self._occbin_run_options("calib_smoother"), "smoother")
        n = sim["check_ahead_periods"]
        if n >= 200 or np.isfinite(sim["max_check_ahead_periods"]) or not isinstance(sm.smoothed0, np.ndarray):
            return
        sim["periods"] = len(sm.shocks)
        regimes = [[(list(r), list(s)) for r, s in e] for e in sm.regime_history[:len(sm.shocks)]]
        paths = []
        for k in (n, 200):
            try:
                paths.append(ob.simulate(sm.shocks, init=sm.smoothed0, init_regime=regimes, **{**sim, "check_ahead_periods": k}).piecewise)
            except (OccbinError, ValueError):
                return
        gap = float(np.max(np.abs(paths[0] - paths[1])))
        if gap > 1e-9:
            short_window_message("OccBin smoother", "smoother_check_ahead_periods", n,
                                 f"the path of the smoothed shocks differs by up to {gap:.2g} from that with 200 periods.")

    def _store_occbin_smoother(self, res):
        """oo_.occbin.smoother and oo_.occbin.linear_smoother (DSGE_smoother.m) after the smoother ran."""
        sm = getattr(res, "occbin", None)
        if sm is None:
            return
        R = _R()
        m = self.model
        ob = res.occbin_model
        k = ob.k
        sset = R.struct_set
        s = self.oo_.get("Smoother")             # (none yet where the first smoother of the run failed)
        self.set_oo("Smoother", sset(s if isinstance(s, Struct) else R.rstruct("oo_.Smoother"), "occbin", np.bool_(True)))
        occ = self.oo_.get("occbin")
        occ = R.rstruct("oo_.occbin") if not isinstance(occ, Struct) else occ
        if res.occbin_ivf:       # oo_.occbin.smoother.regime_history only; the other fields stay what an earlier run left
            prev = occ.get("smoother")
            prev = prev if isinstance(prev, Struct) else R.rstruct("oo_.occbin.smoother")
            prev = sset(prev, "regime_history", self._occbin_regime_grid(sm.regime_history,
                                                                         "oo_.occbin.smoother.regime_history", k))
            self.set_oo("occbin", sset(occ, "smoother", prev))
            return
        d = sm.dr
        n, T = len(m.endo_names), sm.smoothed.shape[0]
        ov = np.asarray(d["order_var"], int)

        def cols(vals, order=None):        # (T, n_endo) -> Struct of columns
            out = R.rstruct("x")
            for i, v in enumerate(m.endo_names):
                out[v] = R.col(vals[:, i])
            return out
        ys = np.asarray(sm.ys, float)
        lin = R.rstruct("oo_.occbin.linear_smoother")
        c0 = np.tile(ys, (T, 1))
        c0[:, res.obs_index] = res.obs_constant
        c0 = c0 + np.column_stack([res.Trend[v] for v in m.endo_names])       # observation_trends
        lin["SmoothedVariables"] = cols(sm.linear_smoothed + c0, None)
        lin["UpdatedVariables"] = cols(sm.linear_updated + c0, None)
        lsh = R.rstruct("x")
        for i, v in enumerate(m.exo_names):
            lsh[v] = R.col(sm.linear_shocks[:, i])
        lin["SmoothedShocks"] = lsh
        lin["alphahat"] = R.mat(d["lin_alphahat"])
        lin["etahat"] = R.mat(d["lin_etahat"])
        lin["epsilonhat"] = R.mat((np.asarray(res.data, float) - sm.linear_smoothed[:, res.obs_index]).T)
        lin["ahat"] = R.mat(d["lin_ahat"])
        lin["SteadyState"] = R.col(ys)
        lin["trend_coeff"] = R.col(res.TrendCoeffs[res.obs_index])
        lin["aK"] = d["lin_aK"]                              # nk x endo_nbr x (T + nk)
        lin["T0"] = R.mat(d["T0"])
        lin["R0"] = R.mat(d["R0"])
        lin["decomp"] = R.empty() if d.get("lin_decomp") is None else R.mat(np.asarray(d["lin_decomp"], float)[:, ov])     # steps x endo_nbr x exo_nbr x (T + nk)
        lin["alphahat0"] = R.col(d["lin_alphahat0"])
        lin["state_uncertainty0"] = R.mat(d["lin_V0"]) if d.get("lin_V0") is not None else R.empty()
        # DSGE_smoother.m: the linear smoother's results with options_.occbin.smoother.linear_smoother only, the piecewise
        # smoother's variables, shocks and matrices with .store_results only
        if self.opt("occbin.smoother.linear_smoother", None) is None or self.opt_flag("occbin.smoother.linear_smoother"):
            occ["linear_smoother"] = lin
        sm_ = R.rstruct("oo_.occbin.smoother")
        sm_["regime_history"] = self._occbin_regime_grid(sm.regime_history, "oo_.occbin.smoother.regime_history", k)
        sm_["realtime_regime_history"] = self._occbin_regime_grid(sm.realtime_regime_history,
                                                                  "oo_.occbin.smoother.realtime_regime_history", k)
        grids = [self._occbin_regime_grid(h, "", k) for h in sm.regime_history_iter]      # one row per iteration
        sm_["regime_history_iter"] = _ml.struct_array((len(grids), T + 1), [g.elems[t] for t in range(T + 1) for g in grids],
                                                      grids[0].fields)
        sm_["error_flag"] = _F(float(sm.error_flag))
        sm_["warning_flag"] = _F(float(sm.warning_flag))
        store = self.opt("occbin.smoother.store_results", None) is None or self.opt_flag("occbin.smoother.store_results")
        if sm.error_flag == 0 and store:
            for fld, src, dst in (("SmoothedVariables", res.SmoothedVariables, m.endo_names),
                                  ("UpdatedVariables", res.UpdatedVariables, m.endo_names),
                                  ("SmoothedShocks", res.SmoothedShocks, m.exo_names)):
                st_ = R.rstruct("x")
                for v in dst:
                    st_[v] = R.col(src[v])
                sm_[fld] = st_
            sm_["alphahat"] = R.mat(d["alphahat"])
            sm_["etahat"] = R.mat(d["etahat"])
            sm_["epsilonhat"] = R.mat(np.asarray(res.measurement_errors, float).T)
            sm_["ahat"] = R.mat(d["ahat"])
            sm_["SteadyState"] = R.col(ys)
            sm_["trend_coeff"] = R.col(res.TrendCoeffs[res.obs_index])
            sm_["aK"] = d["aK"][:, :, :d["aK_periods"]] if "aK_periods" in d and d["aK"].shape[0] == 1 and not self.opt("nk", None) \
                else d["aK"]                             # Dynare's grows with the periods without filter_step_ahead: it ends where the pass stopped
            if d["TT"] is not None:
                sm_["T0"] = R.mat(np.moveaxis(d["TT"], 0, -1))
                sm_["R0"] = R.mat(np.moveaxis(d["RR"], 0, -1))
                sm_["C0"] = R.mat(np.moveaxis(d["CC"], 0, -1))
            if sm.piecewise is not None:
                sim = R.rstruct("oo_.occbin.smoother.simul")
                sim["piecewise"] = R.mat(sm.piecewise)
                if not self.opt_flag("occbin.smoother.piecewise_only"):
                    sim["linear"] = R.mat(sm.linear)
                sm_["simul"] = sim
        occ["smoother"] = sm_
        self.set_oo("occbin", occ)

    def _refuse_unfaithful_smoother(self):
        R = _R()
        for key in ("occbin.smoother.status",):
            # occbin_constraints sets it to true (occbin.set_default_options); a value the .mod file gives is not acted upon
            if self.opt_flag(key) != bool(self._left_options.get(key, False)):
                raise R.ResultsError(f"the smoother option {key} is not supported by pydyn.dynare()")

    def _solve_dr_at_current(self):
        """oo_.dr and oo_.steady_state at the live calibration (Dynare's resol before the smoother)."""
        from .perturbation import first_order
        R = _R()
        self.compute_steady(command=False)
        if self.opt_flag("discretionary_policy"):         # compute_decision_rules.m
            self.set_oo("dr", self._discretionary_dr(self._discretionary_solution(self._qz())))
            self._set_restrict_fields()
            return
        if self.opt_flag("k_order_solver"):             # resol.m: k_order_pert.m at order 1, with its g_0 and g_1
            _, dr, sol, exc = self._resol(1)
            if exc is not None:
                raise self._info_error("resol", exc) from None
        else:
            sol = first_order(self.model, qz_criterium=self._qz(), loglinear=self.opt_flag("loglinear"))
            dr = sol.as_dr()
        self.set_oo("dr", self._make_dr(sol, dr, 1, self._qz()))
        self._set_restrict_fields()

    # ------------------------------------------------------------------ estimation
    def _sample_vector(self, key):
        """options_.nobs / options_.first_obs as a sorted vector (dynare_estimation.m sorts them); empty when unset."""
        v = self.opt(key, None)
        if v is None:
            return np.zeros(0)
        if isinstance(v, str):                  # a dates first_obs (first_obs = dates('801Y')): one value, not a vector
            return np.zeros(1)
        v = np.atleast_1d(np.asarray(v, float)).ravel()
        return np.sort(v[~np.isnan(v)])

    def st_estimation(self, st):
        """``dynare_estimation.m``: a vector-valued ``nobs`` (recursive estimation) or ``first_obs`` (rolling window) runs
        ``dynare_estimation_1`` once per sample end / start, with ``M_.dname = <dname>_<value>``, keeps each run's ``oo_`` in
        ``oo_recursive_{value}`` and, for a recursive estimation with ``forecast``, collects the forecasts of the sample ends in
        ``oo_.RecursiveForecast``.  A scalar (or 1x1) option is the single estimation.  ``<dname>`` is ``options_.dirname`` (the
        ``dirname`` option, else the name of the .mod file): all the files of the estimation go to that folder."""
        R = _R()
        raw = (st.get("options") or {})
        if "dirname" in raw:
            self.set_options("dirname", str(raw["dirname"]))
        dirname = self.opt("dirname", None) or self.name
        if Path(dirname).is_absolute() or ".." in Path(dirname).parts:
            raise R.ResultsError(f"estimation: dirname={dirname} is not a folder below the .mod file's folder")
        self.set_M("dname", dirname)
        def vec_given(k):
            v = raw.get(k)
            return isinstance(v, (list, tuple)) and len(v) > 1
        if not (vec_given("nobs") or vec_given("first_obs") or self._sample_vector("nobs").size > 1
                or self._sample_vector("first_obs").size > 1):
            return self._st_estimation_1(st)
        self._refresh_options(st)
        nobs, first_obs = self._sample_vector("nobs"), self._sample_vector("first_obs")
        nn, nf = nobs.size, first_obs.size
        if nn != 1 and nf != 1 and min(nn, nf) > 0:           # an option left unset is the scalar default (first_obs=1)
            raise R.ResultsError("estimation: You cannot simultaneously do rolling window and recursive estimation",
                                 matlab_message="You cannot simultaneously do rolling window and recursive estimation")
        import copy
        horizon = int(self.opt("forecast", 0) or 0)
        dname = str(self.M_["dname"]) if isinstance(self.M_.get("dname"), str) else self.model.json_dir.parents[1].name
        mode_file0 = self.opt("mode_file", None)
        recursive = {}
        n_runs = max(nn, nf)
        restart = int(self.opt("recursive_estimation_restart", 0) or 0)
        for i in range(n_runs):
            if nn > 1:
                self.set_options("nobs", np.float64(nobs[i]))
                key = int(nobs[i])
            else:
                self.set_options("first_obs", np.float64(first_obs[i]))
                key = int(first_obs[i])
            self.set_M("dname", f"{dname}_{key}")
            self._st_estimation_1(st, refreshed=True)
            mc0 = self.opt("mode_compute", None)
            nonzero = mc0 is None or not str(mc0).strip().lstrip("-").isdigit() or int(float(mc0)) != 0
            if i == 0 and nonzero:
                self.set_options("mode_file", f"{self.M_['dname']}/Output/{self.model.json_dir.parents[1].name}_mode")
            for _ in range(restart):
                self._st_estimation_1(st, refreshed=True)
            recursive[key] = copy.deepcopy(self.oo_)
        top = max(recursive)
        cell = [recursive.get(k + 1, np.zeros((0, 0))) for k in range(top)]
        self.vars["oo_recursive_"] = R.Cell(cell, (1, top))
        if nn > 1 and horizon > 0:
            self._recursive_forecasts(nobs, recursive, horizon)
        self.set_options("mode_file", mode_file0 if mode_file0 is not None else np.zeros((0, 0)))
        self.set_oo("gui", R.struct_set(self.oo_["gui"], "ran_estimation", np.bool_(True)))

    def _recursive_forecasts(self, nobs, recursive, horizon):
        """The second half of ``dynare_estimation.m``: ``oo_.RecursiveForecast.{Mean,HPDinf,HPDsup}`` (and, with a posterior
        sample, ``HPDTotalinf``/``HPDTotalsup``) hold, for each selected variable, the forecast of every sample end as a row.
        The figure Dynare draws from them (``<dname of the last run>/graphs/<fname>_RecursiveForecasts_<k>``) is drawn unless ``nograph``."""
        R = _R()
        mh_replic = int(np.max(np.atleast_1d(self.opt("mh_replic", 0) or 0)))
        names = list(self._sel_vars) if self._sel_vars else list(self.model.endo_names)
        rf = {k: {} for k in (("Mean", "HPDinf", "HPDsup", "HPDTotalinf", "HPDTotalsup") if mh_replic > 0
                              else ("Mean", "HPDinf", "HPDsup"))}
        for v in names:
            for k in rf:
                rf[k][v] = np.zeros((len(nobs), horizon))
            for j, nj in enumerate(nobs):
                oo = recursive[int(nj)]
                if mh_replic > 0 and "MeanForecast" not in oo:          # OccBin: no solution for any draw (_join_piecewise_forecasts)
                    for k in rf:
                        rf[k][v][j, :] = np.nan
                    continue
                if mh_replic > 0:
                    src = {"Mean": oo["MeanForecast"]["Mean"], "HPDinf": oo["MeanForecast"]["HPDinf"],
                           "HPDsup": oo["MeanForecast"]["HPDsup"], "HPDTotalinf": oo["PointForecast"]["HPDinf"],
                           "HPDTotalsup": oo["PointForecast"]["HPDsup"]}
                else:
                    src = {k: oo["forecast"][k] for k in ("Mean", "HPDinf", "HPDsup")}
                for k in rf:
                    rf[k][v][j, :] = np.ravel(np.asarray(src[k][v], float))
        out = Struct()
        for k in rf:
            sub = Struct()
            for v in names:
                sub[v] = R.mat(rf[k][v])
            out[k] = sub
        self.set_oo("RecursiveForecast", out)
        if self.fig_on():
            est = self._est_ctx["est"]                  # the last run's: its dataset is Dynare's dataset_info.rawdata
            self.fig_recursive_forecasts(names, nobs, horizon, rf, mh_replic, (np.asarray(est.rawdata, float), list(est.varobs)))

    def _options_after_init(self, est, calib_nobs=None):
        """What ``dynare_estimation_init.m`` leaves in options_ (the caller gets the struct back), for the statements and MATLAB
        lines that follow.  ``est``: the Estimation, None without estimated parameters."""
        n = 0 if est is None else len(est.names)
        if self.opt("mh_jscale", None) is None:
            self.set_options("mh_jscale", _F(2.38 / np.sqrt(n) if n else np.inf))
        self.leave_options("posterior_sampler_options.dime.nchain", _F(5.0 * n))
        self.leave_options("number_of_observed_variables", _F(float(len(self.model.varobs))))
        if est is not None and not est.prior.is_bayesian:
            self.set_options("mh_replic", _F(0.0))                      # maximum likelihood: no Metropolis
        ka = self.opt("kalman_algo", 0)
        if self.opt_flag("estimate_initial_states_endogenous_prior"):
            self.set_options("Harvey_scale_factor", _F(0.0))
            self.set_options("lik_init", _F(2.0))
        if self.opt_flag("diffuse_filter") or ka in (3, 4):
            self.set_options("lik_init", _F(3.0))
        if self.opt("posterior_sampler_options.posterior_sampling_method", None) == "slice" and not self.opt("prior_trunc", 0):
            self.set_options("prior_trunc", _F(1e-10))
        if calib_nobs is not None:
            self.set_options("nobs", _F(float(calib_nobs)))

    def _st_estimation_1(self, st, refreshed=False):
        """One estimation; options_ is then what ``dynare_estimation_1.m`` leaves (options_ is a global there)."""
        self._est_left = {}
        if not refreshed:
            self._refresh_options(st)
        fo = self.opt("first_obs", None)
        first_obs_nan = fo is None or (np.ndim(fo) == 0 and fo != fo)
        params0 = np.array(self.model.params, float)
        self._resampling_of_statement(st)
        self._say_sample_options_unused(st)
        try:
            out = self._st_estimation_run(st)
            self._keep_declared_parameters(params0)
            return out
        finally:
            left = self._est_left
            if "est" in left:                       # the data and the parameters were read (dynare_estimation_init.m)
                self._options_after_init(left["est"], left.get("nobs"))
                for key, val in left.get("options", {}).items():
                    (self.leave_options if key == "particle.algorithm" else self.set_options)(key, val)
                # dynare_estimation_1.m resets an unset first_obs at its end only, not at the return after the smoother
                self.set_options("first_obs", _F(1.0) if first_obs_nan and left.get("early") else
                                 _F(np.nan) if first_obs_nan else self.opt_raw("first_obs"))

    def _resampling_of_statement(self, st):
        """``estimation(resampling=...)``.  The preprocessor writes nothing for ``systematic``, and for ``none`` or ``generic`` it switches
        systematic resampling off and its own flag on, but not the other one's (resampling-systematic-ignored).  The option of the
        statement is the one that counts, unless Dynare's bugs are reproduced; without it options_ stays as it is."""
        status = "particle.resampling.status."
        given = st.get("options") or {}
        asked = next((k for k in ("generic", "none") if given.get(status + k)), None) or self._resampling_systematic(st)
        if asked is None:
            return

        def effective(flags):                # what the filters do with the flags
            return "systematic" if flags["systematic"] else tuple(k for k in ("generic", "none") if flags[k])
        now = {k: bool(np.all(farr(self.opt(status + k, k == "systematic")))) for k in ("systematic", "generic", "none")}
        want = {k: k == asked for k in now}
        if effective(now) != effective(want):
            from .dynare_bugs import dynare_bug
            if dynare_bug("resampling-systematic-ignored", getattr(self.model, "_replicate_dynare_bugs", False), self.model):
                return
            self.write_options({status + k: v for k, v in want.items()})
            self._pull_options()

    def _resampling_systematic(self, st):
        """'systematic' if the statement asks for it: the JSON file does not say so, the text of the .mod file does."""
        from .epilogue import macro_expanded_text
        from .preprocessor import _blank_comments_and_strings
        ask = r"\bresampling\s*=\s*systematic\b"
        try:
            text = macro_expanded_text(self.mod_file)
        except (OSError, RuntimeError):
            return None
        if not re.search(ask, text):
            return None
        text = _blank_comments_and_strings(text)
        found = re.findall(r"(?:^|;)\s*estimation\b\s*(\([^;]*?\))?[^;()]*;", text, re.M)
        sts = [s for s in self.model.statements if s.get("statementName") == "estimation"]
        mine = next((i for i, s in enumerate(sts) if s is st), None)
        if mine is None or len(found) != len(sts):
            from .dynare_bugs import warn_outer
            warn_outer("estimation: the .mod file has resampling=systematic, but pydyn cannot tell which estimation command it belongs to; "
                       "write options_.particle.resampling.status.systematic = true; before that command", UserWarning)
            return None
        return "systematic" if re.search(ask, found[mine]) else None

    def _say_sample_options_unused(self, st):
        """With the ``data`` command makedataset.m takes the sample from that command alone."""
        given = [k for k in ("first_obs", "nobs") if k in (st.get("options") or {})]
        if given and self.model.declared.dataset and not self.opt("datafile", None):
            from .dynare_bugs import warn_outer
            warn_outer(f"estimation({', '.join(given)}): no effect with the data command, in Dynare 7.2 or in pydyn: give "
                       "first_obs, last_obs or nobs in data(...)", UserWarning)

    def _keep_declared_parameters(self, params0):
        """dynare_estimation_1.m leaves M_ = set_all_parameters(xparam1, estim_params_, M_): only the estimated parameters change.  Those
        the steady state sets keep the value they had (the likelihood and the smoothers work on copies of M_)."""
        m = self.model
        k = np.ones(len(params0), bool)
        k[[m._ip[e["param"]] for e in m.estimated_entries() if "param" in e]] = False
        if not np.array_equal(m.params[k], params0[k], equal_nan=True):
            m.params[k] = params0[k]
            self.push()

    def _say_slice_unused(self, st, prior_start):
        """The options of the statement that the slice sampler does not read."""
        given = st.get("options") or {}
        unused = [k for k in ("mh_jscale", "mh_init_scale", "mh_init_scale_factor") if k in given]
        if "mode_compute" in given and str(given.get("mode_compute")) == "6" and "mh_jscale" in unused:
            unused.remove("mh_jscale")
        from .dynare_bugs import warn_outer
        if unused:
            warn_outer(f"estimation({', '.join(unused)}): no effect with the slice sampler, in Dynare 7.2 or in pydyn", UserWarning)
        if prior_start and str(given.get("mode_compute", 0)) != "0":
            warn_outer(f"estimation(mode_compute={given['mode_compute']}): no effect with the slice sampler, in Dynare 7.2 or in pydyn: "
                       "no mode search is made unless posterior_sampler_options=('slice_initialize_with_mode',1)", UserWarning)

    def _st_estimation_run(self, st):
        from .estimation import Estimation, EstimationError
        from .smoother import smooth, SmootherError
        R = _R()
        if str((st.get("options") or {}).get("diffuse_filter")).lower() == "true":
            # the preprocessor (EstimationStatement::writeOutput, #400): no check of the steady state in diffuse filter mode;
            # the option stays set in options_ for the statements that follow
            self._refresh_options({"options": {"steadystate.nocheck": True}})
        self._undo_logged_steady()                  # dynare_estimation.m: a steady state logged by stoch_simul(loglinear) is undone
        self._flag_kept = False                     # ... and the global options_.logged_steady_state is cleared (line 76)
        self.set_options("logged_steady_state", 0.0)
        fsa_given = self.opt("filter_step_ahead")   # as check_list_of_variables.m sees it, before dynare_estimation_init.m
        self._init_filter_options()
        self.pull()
        self._estimation_order(st, "estimation")
        m = self.model
        mh_replic = int(np.max(np.atleast_1d(self.opt("mh_replic", 0) or 0)))
        h_fc = int(self.opt("forecast", 0) or 0)
        st_vars = self._estimation_var_list(st)
        self._sel_vars = list(st_vars)
        # dynare_estimation.m: options_.varlist = var_list (check_list_of_variables.m).  With no list, no consider_* option and none of
        # the outputs that need one (Bayesian IRFs, moments_varendo, smoother, filter_step_ahead, forecast) Dynare asks for nothing
        # and the list stays empty (0 x 1 cell); pydyn's st_vars (all original endogenous variables) is then only its internal list
        no_list_needed = (not st.get("symbol_list") and not self.opt("endo_vars_for_moment_computations_in_estimation", None)
                          and not (self.opt_flag("bayesian_irf") or self.opt_flag("moments_varendo") or self.opt_flag("smoother")
                                   or fsa_given or self.opt("forecast")))
        # check_list_of_variables.m: the observed variables for a DSGE-VAR with bayesian_irf
        dsge_var_irf = "dsge_prior_weight" in m.param_names and self.opt_flag("bayesian_irf")
        self.set_options("varlist", R.cellstr(list(m.varobs)) if dsge_var_irf else R.Cell([], (0, 1)) if no_list_needed
                         else R.cellstr([str(x) for x in st_vars]))
        self._est_syms = [str(x) for x in (st.get("symbol_list") or [])]      # what the .mod file listed (not the default list)
        self.vars["var_list_"] = R.cellstr([str(x) for x in (st.get("symbol_list") or [])])      # the driver's var_list_
        ord_ = (st.get("options") or {}).get("order")
        if ord_ is None:
            # EstimationStatement::writeOutput (the preprocessor's ComputingTasks.cc): an estimation statement without order=
            # writes options_.order = 1 into the driver, so everything after it (compute_moments_varendo, a later stoch_simul
            # without order=) sees order 1, not stoch_simul's default 2
            self.set_options("order", np.float64(1.0))
        ord_ = int(float(ord_[0] if isinstance(ord_, (list, tuple)) else ord_)) if ord_ is not None else 1
        self._set_reduction_default("estimation")             # (reads options_.order)
        particle = ord_ >= 2                                  # the preprocessor then writes options_.particle.status = true
        left = self._est_left.setdefault("options", {})       # set once the run is over: the code below reads options_ too
        if particle:
            left["particle.status"] = np.bool_(True)
            self._est_left["early"] = True          # the function returns before its last lines (first_obs stays 1)
            if ord_ > 2:
                left["k_order_solver"] = np.bool_(True)
            left.update(self._particle_options_left())
        if self.opt_flag("particle.status") and not particle:
            from .options import written_matlab_options
            if "particle.status" not in written_matlab_options(m):
                # left there by an earlier estimation at order > 1; Dynare then stops in the nonlinear likelihood (noted bug
                # order-1-after-order-2)
                from .dynare_bugs import warn_outer
                self.set_options("particle.status", np.bool_(False))
                warn_outer("estimation: this estimation is at order 1 after one at a higher order, and uses the Kalman filter. In Dynare 7.2 "
                           "options_.particle.status stays on after the first and the second stops (docs/DYNARE_BUGS.md, "
                           "#dynare-bug-order-1-after-order-2)", UserWarning)
        if self.opt_flag("particle.status") and not particle:
            raise R.ResultsError("estimation: options_.particle.status with order=1 selects Dynare's nonlinear likelihood "
                                 "at a first-order approximation, which pydyn does not implement")
        mh_prior_start = self.opt_flag("mh_posterior_mode_estimation")
        # check_posterior_sampler_options.m (first call, dynare_estimation_init.m): the slice sampler without
        # slice_initialize_with_mode sets mh_posterior_mode_estimation=true, mode_compute=0 and cova_compute=0 for the mode stage
        # (no optimiser, no Hessian, the prior mode as xparam1) and resets the flag before the chains, so that the posterior
        # analysis runs; the posterior mode is then the draw with the highest kernel (marginal_density.m, fill_mh_mode.m)
        slice_prior = False
        if mh_replic > 0 and self.opt("posterior_sampler_options.posterior_sampling_method", None) == "slice":
            from .samplers import read_key_value_string
            kv = dict(read_key_value_string(self.opt("posterior_sampler_options.sampling_opt", "") or ""))
            slice_prior = not kv.get("slice_initialize_with_mode",
                                     self._opt_scalar("posterior_sampler_options.slice.slice_initialize_with_mode") or 0)
        if mh_replic > 0 and self.opt("posterior_sampler_options.posterior_sampling_method", None) == "slice":
            self._say_slice_unused(st, slice_prior)
        if slice_prior:
            mh_prior_start = True
        if mh_prior_start and not slice_prior and not (particle and mh_replic == 0):
            raise R.ResultsError("estimation option mh_posterior_mode_estimation is only supported with a particle filter "
                                 "(order >= 2) and mh_replic=0, where Dynare starts from the prior mode and runs no chain; "
                                 "with mh_replic > 0 it takes the posterior mode from the chain")
        self._refuse_unfaithful_smoother()
        if not m.estimated_entries():
            return self._estimation_without_parameters(st)
        smc = self.opt("posterior_sampler_options.posterior_sampling_method", None) in ("hssmc", "dsmh")
        method_ = self.opt("posterior_sampler_options.posterior_sampling_method", None)
        online = method_ == "online"
        dime = method_ == "dime_mcmc" or online       # (treated alike below: no mode search, mh_replic = 0)
        if online:                                    # check_posterior_sampler_options.m
            mh_replic = 0
            self.set_options("mh_replic", _F(0.0))
            left.update({"load_mh_file": np.bool_(False), "mode_compute": _F(0.0), "cova_compute": _F(0.0),
                         "mh_replic": _F(0.0)})
        if method_ == "dime_mcmc":                                    # dynare_estimation_1.m: issmc, no mode search and no load_mh_file
            mh_replic = 0                           # (issmc: options_.mh_replic = 0, so the classical smoother runs too)
            self.set_options("mh_replic", _F(0.0))
            left.update({"load_mh_file": np.bool_(False), "mode_compute": _F(0.0), "mh_replic": _F(0.0)})
            if float(self.opt("prior_trunc", 1e-10) or 0):
                print("estimation: DIME requires no prior truncation. Resetting options_.prior_trunc=0.")
                self.set_options("prior_trunc", _F(0.0))
                left.update({"prior_trunc": _F(0.0)})
        if method_ == "slice" and not float(self.opt("prior_trunc", 1e-10) or 0):        # dynare_estimation_init.m
            text = "dynare_estimation_init: slice requires bounded support. Setting options_.prior_trunc=1e-10."
            from .options import written_matlab_options
            if "prior_trunc" in (st.get("options") or {}) or "prior_trunc" in written_matlab_options(self.model):
                from .dynare_bugs import warn_outer        # a 0 the file wrote: a warning, which quiet=True does not hide
                warn_outer(text, UserWarning)
            else:                                          # 0 is Dynare's default: its printed line, on every slice run
                print(f"\n{text}\n")
        if smc or slice_prior:                      # check_posterior_sampler_options.m, dynare_estimation_1.m
            left.update({"mode_compute": _F(0.0), "cova_compute": _F(0.0)})
        if smc:
            left.update({"mh_replic": _F(0.0), "load_mh_file": np.bool_(False)})
        if smc and self.opt_flag("dsge_var"):
            raise R.ResultsError("estimation: dsge_var with an SMC sampler (hssmc, dsmh) is not supported by pydyn.dynare()")
        old_dr = self.oo_.get("dr")                  # what a preceding check / stoch_simul left
        try:
            with quiet_numerics():
                if particle:
                    from .nonlinear_estimation import NonlinearEstimation
                    est = NonlinearEstimation(m)
                    est.global_rng = self.rng             # nonlinear_filter_initialization=2 draws from the run's stream
                    est.k_order_solver = self.opt_flag("k_order_solver")   # e.g. left by an earlier stoch_simul(order=3)
                    self._refuse_outputs_without_extensions(est, h_fc)
                elif getattr(m, "occbin_constraints", None):
                    from .occbin_estimation import OccbinEstimation
                    self._occbin_estimation_checks()
                    est = OccbinEstimation(m, occbin=self._occbin_run_options("estimation"),
                                           linear_likelihood=self._occbin_linear_likelihood())
                    est.global_rng = self.rng             # csolve's random search of the inversion filter (occbin-inversion-filter-rng)
                else:
                    est = Estimation(m)
                if online and not particle:          # order 1: the filter still reads options_.particle
                    est.online_particle = (float(self.opt("particle.resampling.threshold", 0.5)),
                                           (int(self.opt("particle.initialization", 1)),
                                            float(self.opt("particle.initial_state_prior_std", 0.1))))
                if (smc or dime) and est.options["mode_file"]:
                    # check_mode_file.m: xparam1 is the file's; these samplers compute no mode, so oo_ gets none
                    est.x0 = np.asarray(est.load_mode(est.options["mode_file"], partial=True)[0], float)
                self._refuse_selected_variables(est, mh_replic)
                if getattr(m, "occbin_constraints", None) and not particle:
                    self._refuse_later_commands(est, searches=str(est.options["mode_compute"]) != "0" or bool(est.options["mode_file"])
                                                or smc or dime or slice_prior,
                                                chains=mh_replic > 0 or smc or dime or bool(self.opt_flag("load_mh_file")))
                if h_fc > 0 and not particle:
                    self._refuse_forecast_that_would_fail(est, searches=str(est.options["mode_compute"]) != "0"
                                                          or bool(est.options["mode_file"]) or smc or dime or slice_prior,
                                                          chains=mh_replic > 0 or smc or dime or bool(self.opt_flag("load_mh_file")))
                self._attach_prior_restrictions(est)
                if getattr(m, "occbin_constraints", None) and not particle and str(est.options["mode_compute"]) == "0" \
                        and not ((mh_replic > 0 or smc or dime or self.opt_flag("load_mh_file")) and est.prior.is_bayesian):
                    # no optimiser and no chain: the evaluation at the given vector is the result (a periodic solution says so)
                    est.periodic_final = np.array(est.load_mode(est.options["mode_file"], partial=True)[0]
                                                  if est.options["mode_file"] else est.x0, float)
                if hasattr(est, "remarks"):
                    est.remarks(np.asarray(est.x0, float), "initial values")
                self._initial_estimation_checks(est)
                if particle and not smc and not dime and str(est.options["mode_compute"]) != "11":
                    self._particle_check_likelihood(est)
                mc_ = est.options["mode_compute"]
                mode_file = est.options["mode_file"]
                if particle and self.opt_flag("smoother") and getattr(est, "particle", None) is not None \
                        and est.particle.filter_algorithm == "enkf":
                    from .dynare_bugs import warn_outer
                    warn_outer("estimation: the smoother option does nothing with filter_algorithm=enkf: call smoother(theta) of a "
                               "pydyn.nonlinear_estimation.NonlinearEstimation object for the ensemble smoother", UserWarning)
                theta = est.x0
                mode = None
                x_start = None
                if mc_ is None:
                    mc_ = 5                                   # Dynare's default
                if mh_prior_start:
                    # dynare_estimation_1.m: no optimiser, no smoother; xparam1 is the prior mode (the prior mean where it is
                    # undefined or outside the bounds); with mh_replic=0 no chain runs and set_all_parameters(xparam1) ends it
                    from .samplers import prior_mode
                    theta = prior_mode(est.prior)
                    k = np.isnan(theta)
                    theta[k] = est.prior.p1[k]
                    out_ = (theta < est.lb) | (theta > est.ub)
                    theta[out_] = est.prior.p1[out_]
                    mc_, mode_file = 0, None
                if smc or dime:
                    # dynare_estimation_1.m: issmc -> options_.mode_compute = 0 (no optimiser), mh_replic = 0, load_mh_file = false
                    mc_ = 0
                est.optimizer_options = self.options_
                if isinstance(mc_, str) and not mc_.strip().lstrip("-").isdigit():
                    # mode_compute=<name of a function>: dynare_minimize_objective.m calls feval(name, objective, start_value)
                    mode = est.mode(mode_compute=self._user_minimizer(est, mc_), rng=self.rng)
                    theta = mode.x
                elif int(mc_) != 0 or (mode_file and not (smc or dime)):
                    # dynare_estimation_init.m: check_mode_file sets xparam1 (the optimiser's start) from the mode file
                    x_start = est.load_mode(mode_file, partial=True)[0] if (mode_file and int(mc_) != 0) else None
                    h_start = None
                    if mode_file and int(mc_) != 0:
                        try:                             # check_mode_file.m: hh of the file is the optimiser's Initial_Hessian
                            h_start = est.load_mode(mode_file)[1]
                        except EstimationError:
                            h_start = None
                    mode = est.mode(mode_compute=int(mc_), rng=self.rng, x0=x_start, hessian0=h_start)
                    theta = mode.x
                    if int(mc_) != 0:                    # dynare_estimation_1.m saves <fname>/Output/<fname>_mode.mat
                        if mode.scale is not None:       # mode_compute=6: the scale gmhmaxlik tuned
                            self._set_optimal_scale(est, mode.scale)
                        self._save_mode_file(est, mode)
        except (EstimationError, NotImplementedError) as exc:
            raise R.ResultsError(f"estimation: {exc}") from None
        # dynare_estimation_init: options_.nobs = dataset_.nobs, the dataset makedataset built: with dsge_var it starts
        # dsge_varlag observations before first_obs (the VAR's initial conditions), so it has nobs + dsge_varlag rows
        self.set_options("nobs", _F(float(est.nobs + self._dsge_var_initial_conditions(est))))
        self._est_left["est"] = est
        if est.options["heteroskedastic_filter"]:        # dynare_estimation_init.m: M_.heteroskedastic_shocks.Qvalue, .Qscale
            from . import heteroskedastic
            try:
                qv, qs = heteroskedastic.q_arrays(est.model, est.nobs, int(est.options_first_obs),
                                                  getattr(est, "first_date", None))
            except ValueError as exc:
                raise R.ResultsError(f"estimation: {exc}", matlab_message=str(exc)) from None
            self.set_M("heteroskedastic_shocks.Qvalue", R.mat(qv))
            self.set_M("heteroskedastic_shocks.Qscale", R.mat(qs))
            if self.opt("forecast", 0):
                heteroskedastic.forecast_note(est.model, qv, qs, np.asarray(self.M_["Sigma_e"], float), self)
        self._set_likelihood_at_initial_parameters(est, mode_file)
        self._set_prior(est)
        if self.opt_flag("plot_priors") and np.any(np.asarray(est.prior.shape) > 0):
            self.fig_priors(est)
        mc = None
        if mh_prior_start or smc or online:  # oo_.posterior.optimization.* stay empty (dynare_estimation_1.m: mode only if ~issmc)
            post = R.rstruct("oo_.posterior")
            opt = R.rstruct("oo_.posterior.optimization")
            for k_ in ("mode", "Variance", "log_density"):
                opt[k_] = np.zeros((0, 0))
            post["optimization"] = opt
            self.set_oo("posterior", post)
        if mode is not None:
            self._set_mode(est, mode, mode.x, no_density=bool(mode_file) and self._mode_compute_is_zero(mc_))
            if self.opt_flag("mode_check.status"):
                self._mode_check(est, mode.x)
        elif particle and not smc and not dime and not mh_prior_start:
            # dynare_estimation_1.m with a nonlinear filter and mode_compute=0: the smoother branch is for order 1 only, so the
            # function goes on; the mode is the starting value, without density or Hessian (cova_compute must be off)
            if est.options.get("cova_compute", True):
                raise R.ResultsError("estimation: nonlinear filter with mode_compute=0 and cova_compute: Dynare computes "
                                     "the Hessian of the starting values there; not supported by pydyn.dynare()")
            ml = bool(np.all(np.asarray(est.prior.shape) == 0))
            post = R.rstruct("oo_.posterior")
            opt = R.rstruct("oo_.posterior.optimization")
            opt["mode"] = R.col(theta)
            opt["Variance"] = np.zeros((0, 0))
            opt["log_density"] = np.zeros((0, 0))
            post["optimization"] = opt
            self.set_oo("posterior", post)
            if hasattr(est, "remarks"):
                est.remarks(np.asarray(theta, float), "mode")
            self._add_oo("mle_mode" if ml else "posterior_mode", self._param_tree(est, theta, "oo_." + ("mle_mode" if ml else "posterior_mode")))
            nm = "mle_std_at_mode" if ml else "posterior_std_at_mode"
            tree = self._param_tree(est, np.full(len(est.names), np.nan), "oo_." + nm)
            self._add_oo(nm, tree)
        # dynare_estimation_1.m returns right after the smoother when mode_compute=0 and there is no mode file: no MCMC
        # (order 1 only; the nonlinear filters go on)
        early = mode is None and not smc and not dime and not slice_prior and not particle
        self._est_left["early"] = early or particle
        load_mh = bool(self.opt_flag("load_mh_file")) and not smc and not dime
        given = st.get("options") or {}
        asked = [k for k in ("mh_replic", "load_mh_file") if given.get(k) not in (None, False, 0, "0")]
        if early and asked and not mh_prior_start and est.prior.is_bayesian:
            from .dynare_bugs import warn_outer
            warn_outer(f"estimation({', '.join(asked)}): no Metropolis chain is run, in Dynare 7.2 or in pydyn: with mode_compute=0 "
                       "and no mode_file the run ends after the smoother. Give mode_file=, or a mode_compute other than 0",
                       UserWarning)
        if (mh_replic > 0 or smc or dime or load_mh) and not early and est.prior.is_bayesian:    # any(pshape>0) && (mh_replic || load_mh_file)
            if mh_replic > 0 and mode_file and not (smc or dime or slice_prior) and getattr(mode, "hessian", None) is not None \
                    and not est.options.get("cova_compute", True) and not load_mh \
                    and est.options.get("posterior_sampling_method") != "slice" \
                    and est.options.get("mcmc_jumping_covariance") in (None, "hessian"):
                from .dynare_bugs import warn_outer
                warn_outer("estimation: with cova_compute=0 Dynare 7.2 does not start the Metropolis chain (\"MCMC cannot start\"); "
                           "pydyn takes the Hessian of the mode_file for the proposal and goes on", UserWarning)
            try:
                with quiet_numerics():
                    mc = self._run_chains(est, mode)
                    if (smc or dime) and self.opt_flag("smc_posterior_mode_estimation"):
                        self._smc_mode_only(est, mc, old_dr, mc_)
                        return
                    theta = self._set_posterior(est, mc, mode)
                    if not smc and not dime and ("posterior_mode" not in self.oo_ or mh_replic > 0
                                    and est.options["posterior_sampling_method"] == "slice"):
                        self._set_mh_mode(est, mc)
            except (EstimationError, NotImplementedError, ValueError, _SamplerError) as exc:
                raise R.ResultsError(f"estimation: {exc}") from None
        theta_final = theta
        if mh_prior_start:
            theta = est.x0          # oo_.dr and oo_.steady_state stay those of the initial values (no solve at the prior mode)

        def _apply_theta(theta):
            cal = est.calibration(theta, correlation_me=True)
            m.params[:] = np.asarray(cal["params"], float)
            m.Sigma_e = np.asarray(cal["Sigma_e"], float)
            if est._groups["cx"]:                          # set_all_parameters.m stores the estimated correlations
                C = np.array(est._corr0, float)
                o = len(est._groups["vx"]) + len(est._groups["vn"])
                for i, (_, (k1, k2), _) in enumerate(est._groups["cx"]):
                    C[k1, k2] = C[k2, k1] = np.asarray(theta, float)[o + i]
                m.Correlation_matrix = C
            if "Skew_e" in cal:
                m.Skew_e = np.array(cal["Skew_e"], float)
            self.update_csn("estimation")                  # set_all_parameters.m, with or without skewed shocks
            Hc = cal.get("H")
            if Hc is not None and (est._groups["vn"] or est._groups["cn"]) and m.varobs:
                # the estimated measurement-error covariances become the model's (calibrated covariances are kept)
                m.set_me_H(np.asarray(Hc, float), m.varobs, np.asarray(cal["Correlation_matrix_ME"], float))
            self.push()
            if Hc is not None and np.any(np.asarray(Hc, float) != 0):
                self.set_M("H", R.mat(np.atleast_2d(np.asarray(Hc, float))))
                if est._groups["vn"] or est._groups["cn"]:        # set_all_parameters stores M_.Correlation_matrix_ME then
                    self.set_M("Correlation_matrix_ME", R.mat(np.atleast_2d(np.asarray(cal["Correlation_matrix_ME"], float))))

        _apply_theta(theta)
        from .estimation import _persistent_state_kept
        with _persistent_state_kept(m):
            # dynare_estimation_1.m solves nothing here (oo_.dr comes from the smoothers): the solution pydyn computes for
            # oo_.dr must not move the starting point discretionary_policy_1.m keeps (persistent Hold) for the next solves.
            # Since Dynare does not solve here, a point where the model has no solution (a posterior mean in the indeterminacy
            # region) does not stop the run: oo_.dr stays as it was, for the smoothers to set
            try:
                self._solve_dr_at_current()
            except _BlanchardKahnError:
                pass
        # dynare_estimation_init.m: the steady state at xparam1 as check_mode_file.m leaves it (read before the optimiser: a
        # mode_file that is also this run's own Output/<fname>_mode.mat has been overwritten by now)
        self._steady_at_init(est, x_start if x_start is not None else (est.mode_file_start(mode_file) if mode_file else None))
        if mh_prior_start:              # set_all_parameters(xparam1) at the prior mode: M_ changes, oo_.dr does not
            _apply_theta(theta_final)
            theta = theta_final
        if dime and mc is not None:
            if online:
                self._set_metropolis_smc(mc)             # GetPosteriorMeanVariance.m: sums over the particles / their number
                self.fig_online(mc.online)
            else:
                self._set_metropolis_dime(est, mc)
            self.tex_posterior_mean(est)
            self.fig_prior_posterior(est)
        elif mc is not None and not smc:
            self._mcmc_diagnostics(est, mc)
            self._set_metropolis(est, mc)
            self.tex_posterior_mean(est)
            self.fig_prior_posterior(est)
        elif mc is not None:
            self._set_metropolis_smc(mc)
        pending, self._pending_table = getattr(self, "_pending_table", None), None
        if pending is not None:
            self.print_posterior_table(*pending)
        if mc is not None and not smc and load_mh and self.opt_flag("load_results_after_load_mh"):
            self._load_results_after_load_mh()
        if mc is not None:
            self._posterior_analysis(est, mc, st_vars, st)
        if particle:
            # dynare_estimation_1.m: smoothed and filtered objects of a posterior sample need a particle smoother, which Dynare
            # does not have; after the mode and the sample the function returns (no classical smoother, no forecast)
            if mc is not None and (self.opt_flag("smoother") or self.opt("filter_step_ahead") or self.opt_flag("filtered_vars")
                                   or h_fc > 0):
                raise R.ResultsError("estimation: Particle Smoothers are not yet implemented.")
            if mc is None:
                self._warn_no_particle_outputs(est, h_fc)
            self._partial_dr(old_dr)
            self.set_oo("gui", R.struct_set(self.oo_["gui"], "ran_estimation", np.bool_(True)))
            self._est_ctx = {"est": est, "mode": mode, "mc": mc, "theta": theta}
            self.fig_occbin_ppf(est)
            self._install_dataset_objects()
            return
        # pydyn's particle filter for a bound has no smoother: the run ends with what it has (the mode search and the chains are
        # not thrown away for it) and says what is missing
        no_smoother = getattr(est, "obc_filter", None) == "particle" and not est.inversion_filter
        posterior_stats = not no_smoother and mc is not None and (self.opt_flag("smoother") or bool(self.opt("filter_step_ahead"))
                                                                 or self.opt_flag("filtered_vars") or h_fc > 0)
        bayes_smoother = not no_smoother and mc is not None and self.opt_flag("smoother") and not dime
        # an SMC sampler leaves mh_replic=0, so Dynare runs the classical smoother (and forecasts.run) after the posterior one and
        # overwrites its results
        if bayes_smoother and smc and dynare_bug("smc-smoother-overwritten", getattr(self.model, "_replicate_dynare_bugs", False),
                                                 self.model):
            bayes_smoother = False
        if posterior_stats:
            self._posterior_statistics(est, mc, st_vars, h_fc)
        if no_smoother:
            if not (early and not self.opt_flag("smoother")):
                self._warn_no_bound_smoother()
            self._solve_dr_at_current()                 # what the smoother would leave: a later forecast needs it
        elif bayes_smoother or (early and not self.opt_flag("smoother")):
            # no classical smoother (dynare_estimation_1.m): nothing recomputes oo_.dr, which keeps what the commands
            # before estimation left, plus the state-space ordering of dynare_estimation_init
            self._partial_dr(old_dr)
        else:                         # options_.frequentist_smoother is true by default: classical smoother at the estimates
            if not self.opt_flag("frequentist_smoother") or self.opt_flag("partial_information"):        # (dynare_estimation_1.m)
                if h_fc > 0 and mc is None:
                    raise R.ResultsError("estimation: forecast without the classical smoother (frequentist_smoother=0)")
                # dynare_estimation_1.m: without the classical smoother nothing recomputes oo_.dr either
                self._partial_dr(old_dr)
            else:
                try:
                    with quiet_numerics():
                        res = smooth(m, estimation=est, theta=theta, smoother_redux=bool(self.opt_flag("smoother_redux")),
                                     **self._dsge_var_smoother_sample(est),
                                     **({"occbin": est.occbin_options} if getattr(m, "occbin_constraints", None) else {}))
                except (_BlanchardKahnError, _SteadyStateError) as exc:      # DsgeSmoother.m: print_info(info, options_.noprint)
                    raise self._smoother_info_error("estimation", exc) from None
                except (SmootherError, NotImplementedError) as exc:
                    raise R.ResultsError(f"estimation: smoother: {exc}", matlab_message=getattr(exc, "matlab_message", None)) from None
                self._store_smoother_results(res, bool(self.opt_flag("filtered_vars")) or bool(self.opt("filter_step_ahead")))
                if mh_prior_start and mc is not None:
                    # the classical smoother runs at xparam1 = the posterior mean (dynare_estimation_1.m) and DsgeSmoother returns
                    # the decision rules solved there as oo_.dr (oo_.steady_state is not touched); until now dr was the one at
                    # the initial values of the slice sampler's prior start
                    keep_ss = self.oo_.get("steady_state")
                    self._solve_dr_at_current()
                    if keep_ss is not None:
                        self.set_oo("steady_state", keep_ss)
                self.fig_classical_smoother(res, self._estimated_me_count(est))
                if h_fc > 0 and (mc is None or dime or smc):
                    self._forecast_at_mode(res, st_vars, h_fc)
        self.set_oo("gui", R.struct_set(self.oo_["gui"], "ran_estimation", np.bool_(True)))
        self._est_ctx = {"est": est, "mode": mode, "mc": mc, "theta": theta}      # what conditional_forecast's parameter sets read
        self.fig_occbin_ppf(est)
        self._install_dataset_objects()

    def _load_results_after_load_mh(self, folder="Output", suffix="_results", inside=None):
        """``options_.load_results_after_load_mh`` with ``load_mh_file`` (dynare_estimation_1.m): the fields set by
        mcmc_diagnostics, marginal_density, GetPosteriorParametersStatistics, PlotPosteriorDistributions and
        GetPosteriorMeanVariance are taken from ``<fname>/Output/<fname>_results.mat`` (the ``oo_`` saved by an earlier
        run) instead of what the loaded draws give.  pydyn has recomputed them from the loaded draws by now; they are
        replaced, so ``oo_`` ends as Dynare's does (the file is read like Dynare's ``load(..., 'oo_')``)."""
        from scipy.io import loadmat
        R = _R()
        path = self.dname_dir() / folder / f"{self.name}{suffix}.mat"
        try:
            old = R.mat_value(loadmat(str(path), squeeze_me=False, chars_as_strings=True, struct_as_record=True)["oo_"])
        except (OSError, KeyError, ValueError) as exc:
            raise R.ResultsError(f"estimation: load_results_after_load_mh: cannot read oo_ from {path.name} ({exc})") from None
        if inside is not None and isinstance(old, Struct):              # mom.run: the fields of oo_.mom
            old = old.get(inside)
        if not isinstance(old, Struct):
            raise R.ResultsError(f"estimation: load_results_after_load_mh: oo_ of {path.name} is not a struct")
        if "convergence" in old:
            self.set_oo("convergence", old["convergence"])
        for f in ("posterior_mode", "posterior_std_at_mode", "posterior_mean", "posterior_hpdinf", "posterior_hpdsup",
                  "posterior_median", "posterior_variance", "posterior_std", "posterior_deciles", "posterior_density",
                  "prior_density"):
            if f in old:
                self.set_oo(f, old[f])
        md = old.get("MarginalDensity")
        if isinstance(md, Struct) and "ModifiedHarmonicMean" in md:
            self.set_oo("MarginalDensity.ModifiedHarmonicMean", md["ModifiedHarmonicMean"])
        po = old.get("posterior")
        if isinstance(po, Struct) and "metropolis" in po:
            self.set_oo("posterior.metropolis", po["metropolis"])

    @staticmethod
    def _mode_compute_is_zero(mc):
        """``mode_compute = 0`` (not the name of a user minimiser, which is not a number)."""
        try:
            return float(mc) == 0
        except (TypeError, ValueError):
            return False

    def _set_optimal_scale(self, est, scale):
        """dynare_estimation_1.m after ``mode_compute=6``: ``save ([M_.dname '/Output/' M_.fname
        '_optimal_mh_scale_parameter.mat'], 'Scale')``, ``options_.mh_jscale = Scale`` (``bayestopt_.jscale(:)`` too: the
        sampler of this statement takes the scale from the mode)."""
        R = _R()
        self.set_options("mh_jscale", _F(float(scale)))
        name = f"{self.model.json_dir.parents[1].name}_optimal_mh_scale_parameter.mat"
        if not self._write_output_mat(name, {"Scale": float(scale)}):
            self.warnings.append(f"estimation: Output/{name} exists and was not written by pydyn.dynare() (or was changed "
                                 "since); it was not overwritten, so a later scale_file= reads the old file, not this scale")

    def _save_mode_file(self, est, mode):
        """``save([M_.dname '/Output/' M_.fname '_mode.mat'], 'xparam1', 'hh', 'parameter_names', 'fval')`` (``hh`` with
        cova_compute or mode_compute 5 and 6): the file the later ``mode_file=`` of the same or another .mod file reads."""
        R = _R()
        data = {"xparam1": R._to_mat_file(R.col(np.asarray(mode.x, float)), "xparam1"),
                "parameter_names": R._to_mat_file(R.cellstr(list(est.names)), "parameter_names"),
                "fval": float(-mode.log_posterior)}
        if mode.hessian is not None and (est.options.get("cova_compute", True) or int(est.options["mode_compute"] or 0) in (5, 6)):
            data["hh"] = np.asarray(mode.hessian, float)
        name = f"{self.model.json_dir.parents[1].name}_mode.mat"
        if not self._write_output_mat(name, data):
            # Dynare would overwrite it; pydyn never overwrites a file it did not write, so a later mode_file= of this
            # name reads the old file, not this estimation's mode: say so
            self.warnings.append(f"estimation: Output/{name} exists and was not written by pydyn.dynare() (or was changed "
                                 "since); it was not overwritten, so a later mode_file= reads the old file, not this mode")

    # ------------------------------------------------------------------ forecasts after estimation
    def _estimation_var_list(self, st):
        """The variables after ``estimation`` (dynare_estimation.m: check_list_of_variables.m): repeated names are
        dropped; without a list the endogenous variables chosen by consider_all_endogenous... or, for the outputs that
        need one, all original endogenous variables (what Dynare takes with nointeractive, or when its prompt reads
        nothing)."""
        R = _R()
        m = self.model
        names = [str(x) for x in (st.get("symbol_list") or [])]
        unknown = [v for v in names if v not in m.endo_names]
        if unknown:
            raise R.ResultsError("estimation: The following symbols are not endogenous variables: " + " ".join(unknown))
        out = list(dict.fromkeys(names))
        if out:
            return out
        orig = list(m.endo_names[:m.raw.get("orig_endo_nbr", m.n_endo)])
        kind = self.opt("endo_vars_for_moment_computations_in_estimation", None)
        if kind == "all_endogenous_variables":
            return orig
        if kind == "all_endogenous_and_auxiliary_variables":
            return list(m.endo_names)
        if kind == "only_observed_variables":
            return list(m.varobs)
        return orig

    def _forecast_at_mode(self, res, var_list, horizon):
        """oo_.forecast = forecasts.run(var_list_, M_, options_, oo_, 'smoother', dataset_info) after the classical smoother
        at the mode (or at the estimates): the forecast from the end-of-sample smoothed state."""
        from .forecast import forecast_at
        R = _R()
        from .options import linear_rules
        cs = self.opt("forecasts.conf_sig", 0.9)
        self._note_linear_forecast("estimation(forecast=...)")
        try:
            with quiet_numerics(), linear_rules(self.model):
                fc = forecast_at(self.model, smoothed=res, horizon=horizon, conf_sig=float(cs), var_list=list(var_list))
        except (NotImplementedError, ValueError, KeyError) as exc:
            raise R.ResultsError(f"estimation: forecast: {exc}") from None
        self._store_forecast(fc)
        self._sd_paths = {**self.__dict__.get("_sd_paths", {}), "forecast": {"smoothed": res, "horizon": horizon}}

    def _forecast_struct(self, fc):
        R = _R()
        out = R.rstruct("oo_.forecast")
        for key in ("Mean", "HPDinf", "HPDsup", "HPDinf_ME", "HPDsup_ME", "Exogenous"):
            d = getattr(fc, key)
            if d:
                s = R.rstruct(f"oo_.forecast.{key}")
                for v, x in d.items():
                    s[v] = R.col(x)
                out[key] = s
        return out

    def _store_forecast(self, fc):
        self.set_oo("forecast", self._forecast_struct(fc))
        self.fig_forecast(fc)

    def _run_chains(self, est, mode):
        """The Metropolis chains with Dynare's random numbers (seeded from set_dynare_seed); afterwards the results'
        shared random streams are those of the last chain, as in Dynare (posterior_sampler.m loads each chain's own
        generator states into the global generators)."""
        R = _R()
        seed = float(self.seed)
        if not (seed == np.floor(seed) and 0 <= seed < 2 ** 32 - 1):
            raise R.ResultsError(f"estimation: the seed {seed} of the random generators is not an integer in [0, 2^32 - 1)")
        from . import posterior as _post
        from . import samplers
        kw = {"dynare_start": True}           # the slice sampler starts where Dynare's does, although mode= is passed
        kind = est.options.get("mcmc_jumping_covariance")
        if isinstance(kind, str) and kind not in ("hessian", "prior_variance", "identity_matrix"):
            # set_mcmc_jumping_covariance.m: the matrix of the user's file is a Hessian (Dynare inverts it; pydyn only with replicate_dynare_bugs)
            kw["cov"] = _post.jumping_covariance(est, kind, replicate_dynare_bugs=getattr(self.model, "_replicate_dynare_bugs", False),
                                                 run=self.model)
        if est.options.get("estimate_initial_states_endogenous_prior"):
            kw["init_stream"] = self.rng           # posterior_sampler_initialization.m draws the initial states with the global stream
        smc = est.options["posterior_sampling_method"] in ("hssmc", "dsmh")
        if smc:
            mc = est.sample(mode=mode, rng="octave", seed=int(seed), **kw)
        elif est.options["posterior_sampling_method"] == "online":
            from . import online as _online
            res = est.sample(mode=mode, rng="octave", seed=int(seed), **kw)
            self._save_online(res)
            mc = res.as_mcmc()
            mc.online, mc.final_rng, mc.particles = res, res.final_rng, res.particles
        elif est.options["posterior_sampling_method"] == "dime_mcmc":
            from . import dime as _dime
            res = est.sample(mode=mode, rng="octave", seed=int(seed), **kw)
            _dime.save(res, self.gfx.write_mat, self.dname_dir().name)
            mc = res.as_mcmc()
            mc.dime, mc.final_rng = res, res.final_rng
        else:
            # posterior_sampler.m: the chains and their files <fname>/metropolis/ (pydyn.mh_files), then CutSample.m
            from . import mh_files
            replic = int(np.max(np.atleast_1d(est.options["mh_replic"] or 0)))
            sm = est.options["posterior_sampler_options"]
            use_mh_cov = bool(samplers.sampler_options(est.options["posterior_sampling_method"], sm, est, warn=False)
                              .get("use_mh_covariance_matrix", 0))
            if self.opt_flag("mh_tune_jscale.status"):
                self._tune_jscale(est, mode, kw)
            report = getattr(est, "periodic_reporting", None)          # OccBin: periodic solutions met by the chains
            with report("chains", mode if mode is not None else est.x0) if report else contextlib.nullcontext():
                mc = mh_files.run_session(self, est, mode, seed, kw, replic, int(est.options["mh_nblck"]),
                                          bool(self.opt_flag("load_mh_file")), bool(self.opt_flag("mh_recover")), use_mh_cov)
            self.print_sampler_summary(mh_files.MHStore(self).load_last_record(),
                                       int(math.ceil(float(self.opt("MaxNumberOfBytes", 1e8)) / (est.n + 2) / 8)))
            mh_files.cut_sample(self, est, float(est.options["mh_drop"]))
        fr = getattr(mc, "final_rng", None)
        if fr is not None:
            self.rng.u, self.rng.n = fr.u, fr.n
            self.I.rng_unknown = None
        return mc

    def _tune_jscale(self, est, mode, kw):
        """dynare_estimation_1.m, ``mh_tune_jscale``: options_.mh_jscale and bayestopt_.jscale from calibrate_mh_scale_parameter.m, run
        with the shared random stream before the chains."""
        from . import posterior as _post
        from . import samplers
        from .dynare_bugs import warn_outer
        R = _R()
        method = est.options["posterior_sampling_method"]
        est.options["mh_tune_jscale"] = None
        if method != "random_walk_metropolis_hastings":
            self.warnings.append("mh_tune_jscale is only available with Random Walk Metropolis Hastings!")
            return
        # calibrate_mh_scale_parameter.m goes by options_.posterior_sampler_options.rwmh, which only a MATLAB line changes, not the
        # proposal_distribution of posterior_sampler_options=(...) (registered bug tune-jscale-student)
        if str(self.opt("posterior_sampler_options.rwmh.proposal_distribution", "")) == "rand_multivariate_student":
            raise R.ResultsError("estimation: mh_tune_jscale with options_.posterior_sampler_options.rwmh.proposal_distribution="
                                 "'rand_multivariate_student': Dynare 7.2 stops there (calibrate_mh_scale_parameter.m compares the two names "
                                 "with ==, which needs strings of one length)", matlab_message="nonconformant arguments (op1 is 1x25, op2 is 1x24)")
        spec = samplers.sampler_options(method, est.options["posterior_sampler_options"], est, warn=False)
        if spec.get("proposal_distribution", "rand_multivariate_normal") != "rand_multivariate_normal":
            warn_outer("mh_tune_jscale tunes the scale with the Gaussian proposal, as in Dynare 7.2, although the chains use the "
                       "Student proposal of posterior_sampler_options", UserWarning)
        cov = kw.get("cov")
        if cov is None:
            cov = _post.jumping_covariance(est, est.options["mcmc_jumping_covariance"], getattr(mode, "inv_hessian", None))
        opt = {k: float(self.opt("mh_tune_jscale." + k, d)) for k, d in
               (("target", 0.33), ("maxiter", 200000), ("stepsize", 1000), ("rho", 0.7), ("c1", 0.02), ("c2", 0.05), ("c3", 4))}
        scale = _post.tune_jscale(est, mode.x, cov, guess=self.opt("mh_tune_jscale.guess", None), stream=self.rng, **opt)
        self.set_options("mh_jscale", _F(scale))
        est.options["mh_jscale"] = scale
        est.jscale_individual = np.full(est.n, np.nan)

    def _dynare_subsample(self, mc, B, npar, exact_random=False):
        """get_posterior_subsample.m, draw for draw: per draw ``ceil(rand*mh_nblck)`` then ``ceil(rand*draws per chain)``
        from the uniform stream, the sample ordered by (mh file, chain) with Dynare's file size
        ``ceil(MaxNumberOfBytes/(npar+2)/8)``; when B equals the kept draws per chain prior_posterior_statistics
        takes the first B pooled draws instead (GetAllPosteriorDraws)."""
        nb, total = mc.draws.shape[0], mc.draws.shape[1]
        drop = self._mc_drop(mc)
        first = int(np.floor(drop * total))                         # 0-based index of FirstDraw
        per_chain = total - first
        lp = getattr(mc, "log_posterior", None)
        self._subsample_logpost = None
        if B == per_chain and not exact_random:
            pooled = mc.draws[:, first:, :].reshape(-1, mc.draws.shape[2])
            if hasattr(mc, "log_marginal_density"):
                self._subsample_logpost = np.array(mc.log_posterior[:B], float)
            elif lp is not None:
                self._subsample_logpost = np.array(np.asarray(lp)[:, first:].ravel()[:B], float)
            return np.array(pooled[:B], float)
        if getattr(mc, "dime", None) is not None:
            return self._dime_subsample(mc, B)
        if hasattr(mc, "log_marginal_density"):
            # get_posterior_subsample.m: hssmc draws particles with replacement, unsorted; it has no branch for dsmh (Dynare stops:
            # dsmh-no-subsample).  Both samplers end with equally weighted particles.
            k = np.ceil(self.rng.u.uniforms(B) * per_chain).astype(int) - 1
            self._subsample_logpost = np.array(mc.log_posterior[k], float)
            return np.array(mc.particles[k], float)
        if getattr(mc, "online", None) is not None:
            raise _R().ResultsError("estimation: Dynare 7.2 stops here: get_posterior_subsample.m has no branch for the online "
                                    "sampler ('pdraws' undefined). bayesian_irf and moments_varendo do not work with it, and "
                                    "smoother / forecast only with sub_draws equal to the number of particles")
        max_runs = int(np.ceil(float(self.opt("MaxNumberOfBytes", 1e8)) / (npar + 2) / 8))
        u = self.rng.u.uniforms(2 * B)
        chain = np.ceil(u[0::2] * nb).astype(int)                   # 1-based
        draw = np.ceil(u[1::2] * per_chain).astype(int)
        absolute = first + draw                                     # FirstDraw + DrawNumber - 1, 1-based
        mhfile = -(-absolute // max_runs)
        order = np.lexsort((np.arange(B), chain, mhfile))           # sortrows(SampleAddress, [3 2]) is stable
        chain, absolute = chain[order], absolute[order]
        if lp is not None:
            self._subsample_logpost = np.array(np.asarray(lp)[chain - 1, absolute - 1], float)
        return np.array(mc.draws[chain - 1, absolute - 1, :], float)

    def _posterior_statistics(self, est, mc, var_list, horizon, prior_params=None):
        """prior_posterior_statistics('posterior', ...): the smoother (and the forecasts) at the sub-draws and the posterior
        moments of the results (pm3.m): oo_.SmoothedVariables, UpdatedVariables, SmoothedShocks, SmoothedMeasurementErrors,
        Constant, Smoother.{TrendCoeff, Init_State, Trend}, FilteredVariables and the k-step ahead ones, and
        oo_.MeanForecast, PointForecast and PointForecastME, with Dynare's draws and shocks."""
        from .forecast import posterior_forecast
        from .smoother import smooth, SmootherError
        R = _R()
        if prior_params is not None:
            # prior_posterior_statistics('prior', ...): B = options_.prior_draws draws of the priors (the caller drew them)
            B = int(prior_params.shape[0])
            if B == 0:
                return
        else:
            nb, total = mc.draws.shape[0], mc.draws.shape[1]
            drop = self._mc_drop(mc)
            per_chain = total - int(np.floor(drop * total))
            sub = self.opt("sub_draws", None)
            B = int(min(float(self.opt("posterior_max_subsample_draws", 1200)), np.ceil(per_chain * nb))) if sub is None else int(sub)
            self.set_options("sub_draws", np.float64(B))                 # set_number_of_subdraws.m
            if B == 0:
                return
            if B > per_chain * nb * nb:
                raise R.ResultsError("estimation: I cannot compute the posterior statistics! (sub_draws is greater than "
                                     "the number of available draws in the MCMC)")
            if getattr(mc, "final_rng", None) is None:
                raise R.ResultsError("estimation: the posterior statistics draw random numbers from the state the posterior "
                                     "sampler leaves; pydyn reproduces it only for the Metropolis-Hastings-type samplers")
        fsa = self.opt("filter_step_ahead", None)
        fsa = [] if fsa is None else (fsa if isinstance(fsa, list) else [fsa])
        fsa = [int(k) for k in fsa if k]
        m = self.model
        ensemble = getattr(est, "obc_filter", None) == "enkf" and not est.inversion_filter
        if ensemble:                                # smooth() says that the ensemble smoother does not give them
            fsa = []
        bands = [] if ensemble else [k for k in ("smoothed_state_uncertainty", "filter_covariance") if self.opt_flag(k)]
        if prior_params is not None:
            npar, params = prior_params.shape[1], np.array(prior_params, float)
        else:
            npar = mc.draws.shape[2]
            params = self._dynare_subsample(mc, B, npar)
        # pm3.m's densities: the bandwidths are corrected for the repeats of the B parameter draws behind the values
        from . import posterior as _post_kd
        self._pm3_repeats = _post_kd.repeated_draws(params, est) if self.opt_flag(
            "estimation.moments_posterior_density.indicator") else None
        sm = R.rstruct("oo_.Smoother")
        if isinstance(self.oo_.get("Smoother"), Struct):
            # prior_posterior_statistics.m only sets oo_.Smoother.loglinear and pm3.m adds the posterior moments field by field:
            # what an earlier classical smoother stored (SteadyState, TrendCoeffs, Trend.<variable>, Constant ...) stays
            sm.update(self.oo_["Smoother"])
        sm["loglinear"] = np.bool_(self.opt_flag("loglinear"))
        self.set_oo("Smoother", sm)
        mcs = float(self.opt("mh_conf_sig", 0.9))
        smoothers, loaded, stores = [], {}, {}
        covs = (["Variance"] if "filter_covariance" in bands else []) + (
            ["State_uncertainty"] if "smoothed_state_uncertainty" in bands and self.opt_flag("smoother") else [])
        # prior_posterior_statistics_core.m's opts_local (line 205): its qz_criterium is loosened by a draw that fails with info 3/4
        # and stays so for the next draws
        qz_local = [float(est.options["qz_criterium"])]
        occ = self._occbin_run_options("estimation") if getattr(m, "occbin_constraints", None) else None
        piecewise = self._posterior_piecewise(est, horizon) if occ is not None and horizon else None
        forecasts, no_forecast = [], None
        try:
            with quiet_numerics():
                from .optimal_policy import is_discretionary
                disc = is_discretionary(m)
                for b in range(B):
                    if disc:
                        # prior_posterior_statistics_core.m solves the model at the draw (compute_decision_rules) before
                        # DsgeSmoother solves it again (dynare_resolve): under discretion each solution starts from the
                        # previous one (discretionary_policy_1.m's persistent Hold), so the first solve matters
                        from .perturbation import first_order
                        cal_ = est.calibration(np.asarray(params[b], float))
                        first_order(m, params=cal_["params"], qz_criterium=qz_local[0],
                                    loglinear=bool(est.options["loglinear"]))
                    r_ = self._posterior_draw_smoother(smooth, est, params[b], qz_local, loaded, occ)
                    if r_ is not None:
                        for name in covs:                  # 2.9 MB each for 40 variables and 230 quarters: not kept with the draw
                            a = getattr(r_, name)
                            if stores.get(name) is None:
                                stores[name] = CovarianceDraws(np.shape(a), B)
                            stores[name].add(a)
                        r_.Variance = r_.State_uncertainty = None
                        smoothers.append(r_)
                        if piecewise is not None and no_forecast is None:      # here: the draw's random numbers come in Dynare's order
                            try:
                                forecasts.append(posterior_forecast(est, params=params[b], rng=self.rng, horizon=horizon,
                                                                    var_list=list(var_list), mh_conf_sig=mcs, smoothers=[r_],
                                                                    keep_draws=True, piecewise=piecewise))
                            except R.ResultsError:
                                raise
                            except (NotImplementedError, ValueError) as exc:
                                no_forecast = exc
        except (_BlanchardKahnError, _SteadyStateError) as exc:
            # prior_posterior_statistics_core.m: the draw's message, then DsgeSmoother's print_info(info, options_.noprint)
            from .dynare_errors import get_error_message, info_from_exception
            info = info_from_exception(exc)
            if info and info[0]:
                print("\nprior_posterior_statistics: One of the draws failed with the error:\n"
                      f"{get_error_message(info, self._error_options(), list(m.param_names))}")
                print("prior_posterior_statistics: This should not happen. Please contact the developers.")
            raise self._smoother_info_error("estimation", exc) from None
        except (SmootherError, NotImplementedError, ValueError) as exc:
            raise R.ResultsError(f"estimation: posterior smoother: {exc}") from None
        if not smoothers:
            raise R.ResultsError("estimation: the OccBin smoother failed for every draw")
        endo, exo, obs = list(m.endo_names), list(m.exo_names), list(m.varobs)
        vl = list(var_list)
        cols = [endo.index(v) for v in vl]
        gend = smoothers[0].nobs
        if prior_params is None and fsa:                # what a later sensitivity(ppost=1, rmse=1) reads
            from .gsa_rmse import store_posterior_files
            store_posterior_files(self, est, params, self._subsample_logpost, smoothers)

        # prior_posterior_statistics_core.m adds log(SteadyState) to every variable under loglinear, also to the auxiliary
        # variables of exogenous leads and lags (the smoother of store_smoother_results.m leaves those in levels: for a zero
        # steady state this is -Inf)
        pdelta = {id(r): self._posterior_log_delta(r) for r in smoothers}

        def stack(get, names, adjust=False):
            ix, out = [endo.index(v) for v in names] if adjust else [], None
            for b, r in enumerate(smoothers):
                d = get(r)
                if out is None:
                    out = np.empty((len(smoothers), len(d[names[0]]) if names else 0, len(names)))
                x = out[b].T
                for j, v in enumerate(names):
                    x[j] = d[v]
                if adjust:
                    x += np.asarray(pdelta[id(r)], float)[ix][:, None]
            return out

        if self.opt_flag("smoother"):
            sm_draws = stack(lambda r: r.SmoothedVariables, endo, True)
            self._store_pm3("SmoothedVariables", sm_draws, vl, cols, mcs)
            self._store_pm3("SmoothedShocks", stack(lambda r: r.SmoothedShocks, exo), exo, list(range(len(exo))), mcs)
            sm = self.oo_["Smoother"]
            tc = np.stack([np.asarray(r.TrendCoeffs, float) for r in smoothers])[:, None, :]       # (B, 1, n_endo)
            self._store_pm3("TrendCoeff", tc, vl, cols, mcs, parent="Smoother")
            # a0T + the steady state, and for the observed variables the trend of the first period and the prefilter
            # correction (the classical Init_State has neither)
            def init_state(r):
                if not r.Init_State:                  # the inversion filter's smoother has none (NaN in Dynare)
                    return [np.nan] * len(endo)
                ys = np.log(r.SteadyState) if r.loglinear else np.asarray(r.SteadyState, float)
                return [float(r.Init_State[v]) + pdelta[id(r)][i] + (float(r.Trend[v][0]) + float(r.Constant[v][0]) - ys[i] if v in obs else 0.0)
                        for i, v in enumerate(endo)]
            init = np.stack([init_state(r) for r in smoothers])[:, None, :]
            self._store_pm3("Init_State", init, vl, cols, mcs, parent="Smoother")
            self._smooth_prefilter = int(smoothers[0].options.get("prefilter", 0) or 0) == 1
            self._store_pm3("Constant", stack(lambda r: r.Constant, endo, True), vl, cols, mcs)
            trend = np.stack([np.column_stack([np.asarray(r.Trend[v], float) if v in obs else np.full(gend, np.nan)
                                               for v in endo]) for r in smoothers])    # NaN where the variable is not observed
            self._store_pm3("Trend", trend, vl, cols, mcs, parent="Smoother")
            self._store_pm3("UpdatedVariables", stack(lambda r: r.UpdatedVariables, endo, True), vl, cols, mcs)
            if int(self._estimated_me_count(est)):
                names = ["SE_EOBS_" + v for v in obs]
                me = np.stack([np.column_stack([np.asarray(r.SmoothedMeasurementErrors[v], float) for v in obs])
                               for r in smoothers])
                self._store_pm3("SmoothedMeasurementErrors", me, names, list(range(len(obs))), mcs)
            if "smoothed_state_uncertainty" in bands:        # covariances of all variables, whatever the variable list
                self._store_covariance_bands("State_uncertainty", stores.pop("State_uncertainty"), mcs, "Smoother")
                self._store_covariance_bands("Init_State_uncertainty", [r.Init_State_uncertainty for r in smoothers], mcs,
                                             "Smoother")
        if occ is not None and self.opt_flag("smoother"):
            self._store_occbin_regimes(smoothers, mcs)
        if "filter_covariance" in bands:
            self._store_covariance_bands("FilterCovariance", stores.pop("Variance"), mcs)
        if (self.opt_flag("filtered_vars") and not ensemble) or fsa:
            self._store_filtered(smoothers, vl, cols, fsa, mcs, gend)
        if not horizon:
            return
        try:
            with quiet_numerics():
                if piecewise is not None:
                    pf = self._join_piecewise_forecasts(forecasts, no_forecast)
                    if pf is None:
                        return
                    B = len(pf.mean_draws)
                    if self._pm3_repeats is not None:
                        self._pm3_repeats = _post_kd.repeated_draws(pf.params, est)
                else:
                    pf = posterior_forecast(est, params=params, rng=self.rng, horizon=horizon, var_list=list(var_list),
                                            mh_conf_sig=mcs, smoothers=smoothers, keep_draws=True)
        except (SmootherError, NotImplementedError, ValueError) as exc:
            raise R.ResultsError(f"estimation: posterior forecasts: {exc}") from None
        idx = {v: m._ie[v] for v in var_list}
        self._store_pm3("MeanForecast", pf.mean_draws, vl, [idx[v] for v in vl], mcs)
        self._sd_paths = {**self.__dict__.get("_sd_paths", {}), "MeanForecast": {"mean": np.mean(pf.mean_draws, axis=0), "added": pf.added}}
        # the point forecasts add a path of shocks drawn for each sub-draw: the draws behind the values are the (parameter draw,
        # shock path) pairs, all distinct, so the values have no repeats to correct for (correction 1)
        own = None if self._pm3_repeats is None else _post_kd.repeated_draws(np.arange(B, dtype=float)[:, None], est)
        self._store_pm3("PointForecast", pf.point_draws, vl, [idx[v] for v in vl], mcs, repeats=own)
        H = self.M_.get("H")
        me_declared = not (np.ndim(H) == 0 and float(H) == 0.0) if H is not None else False
        sel = sorted(v for v in set(obs) & set(vl))
        if me_declared and sel:
            if pf.me_draws is None:
                raise R.ResultsError("estimation: posterior forecasts with measurement errors that are all zero are "
                                     "not supported")
            self._store_pm3("PointForecastME", pf.me_draws, sel, [obs.index(v) for v in sel], mcs, repeats=own)

    def _check_piecewise_horizon(self, command, horizon):
        """prior_posterior_statistics_core.m, lines 421-470, calls occbin.forecast with the horizon 8 whatever the option says."""
        n = len(self.model.varobs)
        if horizon != 8 and dynare_bug("occbin-posterior-forecast-horizon", getattr(self.model, "_replicate_dynare_bugs", False), self.model):
            msg = f"operator +: nonconformant arguments (op1 is 9x{n}, op2 is {horizon + 1}x{n})"
            raise _R().ResultsError(f"{command}: {msg} (Dynare 7.2 forecasts an OccBin model for 8 periods at every draw and stops for another "
                                    "horizon; pydyn stops before the search)", matlab_message=msg)

    def _posterior_piecewise(self, est, horizon):
        """The function that :func:`pydyn.forecast.posterior_forecast` calls for the paths of a draw of an OccBin model."""
        from .occbin import Occbin
        from .occbin_forecast import posterior_paths
        R = _R()
        m = self.model
        horizon = int(horizon)
        self._check_piecewise_horizon("prior_posterior_statistics", horizon)
        _, fo = self._occbin_forecast_options(self.I.globals["options_"], horizon)
        rep = bool(getattr(m, "_replicate_dynare_bugs", False))
        ss = np.asarray(farr(self.oo_["steady_state"]), float).ravel(order="F")

        def paths(theta, res, rng):
            cal = est.calibration(np.asarray(theta, float))
            ob = Occbin(m, params=cal["params"], qz_criterium=float(est.options["qz_criterium"]))
            wrong = bool(np.any(ob.ys != 0)) and dynare_bug("occbin-posterior-forecast-horizon", rep, m)
            out = posterior_paths(ob, res, horizon, rng, sigma_e=cal["Sigma_e"], steady_state=ss, replicate=wrong, **fo)
            if out is None and rep:
                msg = "occbin.forecast: forecast simulation failed for a draw of the chain"
                raise R.ResultsError(f"estimation: {msg} (as in Dynare 7.2, where forecast.m returns without its outputs)", matlab_message=msg)
            return out
        return paths

    def _join_piecewise_forecasts(self, parts, exc):
        """One PosteriorForecast from those of the draws, without the draws whose simulation failed; None, with a warning, if there is
        nothing to report (the chains and the smoothed variables are kept)."""
        from dataclasses import replace
        from .dynare_bugs import warn_outer
        good = [p for p in parts if np.isfinite(p.mean_draws).all()]
        if exc is not None or not good:
            for name in ("MeanForecast", "PointForecast", "PointForecastME"):          # those of an earlier estimation
                self.oo_.pop(name, None)
            warn_outer("estimation: no forecasts from the draws of the chain ("
                       + (str(exc) if exc is not None else "the bound has no solution for any of them") + "); the other results are kept",
                       UserWarning)
            return None
        if len(good) < len(parts):
            warn_outer(f"estimation: the forecasts from the chain leave out {len(parts) - len(good)} of {len(parts)} draws: OccBin finds no "
                       "solution there", UserWarning)

        def cat(name):
            return None if getattr(good[0], name) is None else np.concatenate([getattr(p, name) for p in good])
        return replace(good[0], draws=len(good), params=cat("params"), added=np.mean([p.added for p in good], axis=0),
                       mean_draws=cat("mean_draws"), point_draws=cat("point_draws"), me_draws=cat("me_draws"))

    def _store_covariance_bands(self, name, draws, conf, parent=None):
        """pm3.m for the covariance arrays (FilterCovariance, Smoother.State_uncertainty and Init_State_uncertainty):
        oo_.<name> = {Mean, Median, var, post_deciles, HPDinf, HPDsup} over the draws, with Octave's sums and quantiles
        (no HPD interval from fewer than 3 draws, no deciles from fewer than 10)."""
        R = _R()
        if isinstance(draws, CovarianceDraws):              # one block of rows at a time
            parts = [self._covariance_bands(x, conf) for x in draws.blocks()]
            bands = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        else:
            bands = self._covariance_bands(np.stack([np.asarray(d, float) for d in draws], axis=-1), conf)
        s = R.rstruct(f"oo_.{name}")
        for k, v in bands.items():
            s[k] = R.mat(v)
        if parent is None:
            self.set_oo(name, s)
        else:
            old = self.oo_[parent]
            old.pop(name, None)                        # the classical smoother's array of this name is removed first
            self.set_oo(parent, R.struct_set(old, name, s))

    @staticmethod
    def _covariance_bands(x, conf):
        """The moments over the last dimension of ``x``."""
        n = x.shape[-1]
        o = np.sort(x, axis=-1)

        def total(a):
            return np.add.accumulate(a, axis=-1)[..., -1]

        def quantile(p):                      # Octave's quantile, method 5
            t = p * n + 0.5
            k = min(max(int(np.floor(t)), 1), n - 1)
            f = min(max(t - k, 0.0), 1.0)
            return (1 - f) * o[..., k - 1] + f * o[..., k]

        mean = total(x) / n
        dev = x - mean[..., None]
        none = np.full(x.shape[:-1], np.nan)
        return {"Mean": mean, "Median": (o[..., (n - 1) // 2] + o[..., n // 2]) / 2,
                "var": total(dev * dev) / (n - 1) if n > 1 else np.zeros(x.shape[:-1]),
                "post_deciles": np.stack([quantile(q) if n > 9 else none for q in np.arange(1, 10) * 0.1], axis=-1),
                "HPDinf": quantile((1 - conf) / 2) if n > 2 else none, "HPDsup": quantile((1 - conf) / 2 + conf) if n > 2 else none}

    def _posterior_analysis(self, est, mc, var_list, st):
        """After the chains (dynare_estimation_1.m): set_number_of_subdraws, then PosteriorIRF and compute_moments_varendo,
        each drawing its sub-sample from the shared stream before the smoother and forecasts do."""
        R = _R()
        if hasattr(mc, "log_marginal_density"):         # SMC: set_number_of_subdraws.m counts the particles, no error flag
            sub = self.opt("sub_draws", None)
            B = int(min(float(self.opt("posterior_max_subsample_draws", 1200)), mc.particles.shape[0])) if sub is None else int(sub)
            self.set_options("sub_draws", np.float64(B))
            too_many = False
        else:
            B, too_many = self._number_of_subdraws(mc)
        if B == 0:
            return
        if too_many and (self.opt_flag("bayesian_irf") or self.opt_flag("moments_varendo")):
            raise R.ResultsError("estimation: I cannot compute the posterior IRFs or moments! (sub_draws is greater than "
                                 "the number of available draws in the MCMC)")
        if self.opt_flag("bayesian_irf"):
            self._bayesian_irf(est, mc, [str(x) for x in (st.get("symbol_list") or [])], B)
        if self.opt_flag("moments_varendo"):
            self._moments_varendo(est, mc, var_list, B)

    def _partial_dr(self, old_dr):
        """oo_.dr when no smoother recomputes it: the dr before ``estimation`` (a Struct or []) with order_var and
        inv_order_var (set_state_space) and restrict_var_list and restrict_columns."""
        R = _R()
        cur = self.oo_.get("dr")
        dr = R.rstruct("oo_.dr")
        if isinstance(old_dr, Struct):
            dr.update(old_dr)
        for k in ("order_var", "inv_order_var"):
            if isinstance(cur, Struct) and k in cur:
                dr[k] = cur[k]
        self.set_oo("dr", dr)
        self._set_restrict_fields()

    def _estimated_me_count(self, est):
        """estim_params_.nvn: the number of estimated standard deviations of measurement errors."""
        return sum(1 for n in est.names if n.startswith("stderr ") and n[7:] not in self.model.exo_names)

    def _posterior_log_delta(self, r):
        """log(ys) - ys for the variables loglinear leaves in levels (auxiliary variables of exogenous leads and lags), zero
        elsewhere: what the posterior statistics add on top of the smoother's constant."""
        from .perturbation import log_mask
        n = len(r.endo_names)
        if not r.loglinear:
            return np.zeros(n)
        keep = ~log_mask(self.model)
        out = np.zeros(n)
        if keep.any():
            ys = np.asarray(r.SteadyState, float)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[keep] = np.log(ys[keep]) - ys[keep]
        return out

    def _store_filtered(self, smoothers, vl, cols, fsa, mcs, gend):
        """pm3.m on the _filter_step_ahead files: oo_.FilteredVariables (the one-step-ahead forecast; Dynare takes entries 2 to
        gend+1 of the first entry of filter_step_ahead), oo_.Filtered_Variables_<k>_step_ahead, and the Mean-based
        oo_.FilteredVariablesKStepAhead and ...Variances (which Dynare fills with the same means)."""
        from . import posterior as _post
        R = _R()
        arr = np.stack([np.asarray(r.FilteredVariablesKStepAhead, float) + self._posterior_log_delta(r)[None, :, None]
                        for r in smoothers])   # (B, steps, n_endo, gend+max)
        if arr.ndim != 4:
            raise R.ResultsError("estimation: the smoother returned no k-step ahead filtered variables")
        rep = getattr(self.model, "_replicate_dynare_bugs", False)
        if fsa[0] == 1 or dynare_bug("pm3-filtered-variables-step", rep, self.model):
            one = np.transpose(arr[:, 0, :, 1:1 + gend], (0, 2, 1)).copy()
            for b, r in enumerate(smoothers if fsa[0] > 1 else ()):       # the presample columns of that element hold the constant and trend only
                for v in r.varobs:
                    i = r.endo_names.index(v)
                    level = np.log(r.SteadyState[i]) if r.loglinear else r.SteadyState[i]
                    c = np.arange(1, fsa[0])
                    one[b, c - 1, i] += r.Constant[v][c] - level + r.Trend[v][c]
        else:
            one = np.stack([np.stack([np.asarray(r.FilteredVariables[v], float) for v in r.endo_names], axis=1)
                            + self._posterior_log_delta(r)[None, :] for r in smoothers])
        self._store_pm3("FilteredVariables", one, vl, cols, mcs)
        nvar = len(vl)
        kmax = max(fsa)
        means = np.zeros((len(fsa), nvar, gend + kmax))
        variances = np.zeros_like(means)
        for ii, k in enumerate(fsa):
            d = np.transpose(arr[:, ii, :, k:gend + k], (0, 2, 1))                               # (B, gend, n_endo)
            s = self._pm3_struct(f"Filtered_Variables_{k}_step_ahead", d, vl, cols, mcs)
            self.set_oo(f"Filtered_Variables_{k}_step_ahead", s)
            for i, v in enumerate(vl):
                means[ii, i, k:gend + k] = np.asarray(s["Mean"][v], float).ravel()
                variances[ii, i, k:gend + k] = np.asarray(s["Var"][v], float).ravel()
        self.set_oo("FilteredVariablesKStepAhead", R.mat(means))
        self.set_oo("FilteredVariablesKStepAheadVariances", R.mat(
            means.copy() if dynare_bug("pm3-k-step-ahead-variances", rep, self.model) else variances))

    def _drop_posterior_objects(self):
        for f in ("SmoothedVariables", "UpdatedVariables", "FilteredVariables", "SmoothedShocks",
                  "SmoothedMeasurementErrors", "Smoother", "Constant", "FilteredVariablesKStepAhead"):
            self._drop_oo(f)

    def _pm3_struct(self, tag, draws, names, columns, mh_conf_sig, repeats=None):
        """pm3.m's moments of ``draws`` (draws, periods, variables) as the struct oo_.<tag>: {Mean, Median, Var, deciles,
        HPDinf, HPDsup, density}.<variable>. ``repeats``: the :class:`pydyn.posterior.RepeatedDraws` behind the draws (by
        default those of the parameter sub-draws)."""
        from . import posterior as _post
        R = _R()
        ko = {"gridpoints": int(self.opt("estimation.moments_posterior_density.gridpoints", 512)),
              "bandwidth": self.opt("estimation.moments_posterior_density.bandwidth", 0),
              "kernel_function": self.opt("estimation.moments_posterior_density.kernel_function", "gaussian")}
        dens = self.opt_flag("estimation.moments_posterior_density.indicator")
        T = draws.shape[1]
        out = {k: R.rstruct(f"oo_.{tag}.{k}") for k in ("Mean", "Median", "Var", "deciles", "HPDinf", "HPDsup")}
        if dens:
            out["density"] = R.rstruct(f"oo_.{tag}.density")
        for v, c in zip(names, columns):
            if not dens:                              # all periods at once, bit for bit with the per-period calls
                b = _post.posterior_moments_batch(draws[:, :, c], mh_conf_sig)
                out["Mean"][v] = R.col(b["mean"])
                out["Median"][v] = R.col(b["median"])
                out["Var"][v] = R.col(b["variance"])
                out["deciles"][v] = R.mat(np.ascontiguousarray(b["deciles"].T))
                out["HPDinf"][v] = R.col(b["hpd"][:, 0])
                out["HPDsup"][v] = R.col(b["hpd"][:, 1])
                continue
            rd = getattr(self, "_pm3_repeats", None) if repeats is None else repeats
            mom = _post.posterior_moments_series(draws[:, :, c], mh_conf_sig, density=dens, kernel_options=ko, repeats=rd)
            out["Mean"][v] = R.col([x["mean"] for x in mom])
            out["Median"][v] = R.col([x["median"] for x in mom])
            out["Var"][v] = R.col([x["variance"] for x in mom])
            out["deciles"][v] = R.mat(np.column_stack([x["deciles"] for x in mom]))
            out["HPDinf"][v] = R.col([x["hpd"][0] for x in mom])
            out["HPDsup"][v] = R.col([x["hpd"][1] for x in mom])
            if dens:
                d = np.stack([x["density"] for x in mom], axis=2)
                out["density"][v] = R.mat(d[:, :, 0] if T == 1 else d)
        s = R.rstruct(f"oo_.{tag}")
        for k, v in out.items():
            s[k] = v
        return s

    def _store_pm3(self, name, draws, names, columns, mh_conf_sig, parent=None, repeats=None):
        """pm3.m: oo_.<name> (or oo_.<parent>.<name>) from ``draws`` shaped (draws, periods, variables)."""
        R = _R()
        tag = name if parent is None else f"{parent}.{name}"
        s = self._pm3_struct(tag, draws, names, columns, mh_conf_sig, repeats)
        # pm3.m assigns oo_.<name>.Mean.<variable> ... one variable at a time: what an earlier run (or the classical smoother's
        # oo_.Smoother.Trend.<variable>) left in oo_.<name> for other variables, or other fields, stays
        old = self.oo_.get(name) if parent is None else (self.oo_[parent].get(name) if isinstance(self.oo_.get(parent), Struct) else None)
        if isinstance(old, Struct):
            merged = R.rstruct(f"oo_.{tag}")
            merged.update(old)
            for k, sub in s.items():
                prev = old.get(k)
                if isinstance(prev, Struct) and isinstance(sub, Struct):
                    both = R.rstruct(f"oo_.{tag}.{k}")
                    both.update(prev)
                    both.update(sub)
                    merged[k] = both
                else:
                    merged[k] = sub
            s = merged
        if parent is None:
            self.set_oo(name, s)
        else:
            self.set_oo(parent, R.struct_set(self.oo_[parent], name, s))
        if parent is None or name == "Trend":
            self.fig_pm3(name, s, names)

    def _warn_no_particle_outputs(self, est, h_fc):
        """``dynare_estimation_1.m`` returns after the mode when a nonlinear filter is used: the smoother, the filtered variables and
        the forecast that were asked for are not computed, and Dynare does not say so."""
        enkf = est.particle.filter_algorithm == "enkf"                   # (the smoother has its own message then)
        asked = [k for k, on in (("smoother", self.opt_flag("smoother") and not enkf),
                                 ("filtered_vars", self.opt_flag("filtered_vars")),
                                 ("filter_step_ahead", bool(self.opt("filter_step_ahead"))), ("forecast", h_fc > 0)) if on]
        if asked:
            from .dynare_bugs import warn_outer
            warn_outer(f"estimation: {', '.join(asked)} with a nonlinear filter (order={est.order}) is ignored, as in Dynare 7.2, which "
                       "says nothing: nothing is written to oo_ for it. For these results estimate at order=1; for smoothed states "
                       "at order 2 use the ensemble smoother (pydyn.nonlinear_estimation.NonlinearEstimation with "
                       "filter_algorithm='enkf', then .smoother(theta)).", UserWarning)

    def _warn_no_bound_smoother(self):
        """obc_filter='particle' has no smoother: what a run of estimation therefore does not compute."""
        asked = [k for k, on in (("smoother", self.opt_flag("smoother")), ("filtered_vars", self.opt_flag("filtered_vars")),
                                 ("filter_step_ahead", bool(self.opt("filter_step_ahead"))),
                                 ("smoother_redux", self.opt_flag("smoother_redux"))) if on]
        from .dynare_bugs import warn_outer
        warn_outer("estimation: obc_filter='particle' has no smoother" + (f" ({', '.join(asked)} asked for)" if asked else "")
                   + ": the run finishes without the smoothed and filtered variables and shocks (oo_.SmoothedVariables, "
                   "SmoothedShocks, UpdatedVariables, FilteredVariables). The other results are not affected. For "
                   "smoothed values use obc_filter='enkf'; OccbinEstimation(obc_filter='particle').run_filter(theta).filtered "
                   "holds the filtered means.", UserWarning)

    def _refuse_later_commands(self, est, searches, chains):
        """Commands after this estimation of an OccBin model that are bound to fail would lose the mode search and the chains:
        the run stops here instead (pydyn has no way to skip a command and go on).  Only commands that run unconditionally count,
        up to the next estimation; with replicate_dynare_bugs nothing is checked."""
        m = self.model
        if not (searches or chains) or getattr(m, "_replicate_dynare_bugs", False):
            return
        here = getattr(self, "last_k", None)
        later = [k for k in getattr(self, "_unconditional_statements", ()) if here is not None and k > here]
        if not later:
            return
        oo = self.oo_
        occ = oo.get("occbin")
        smoother = occ.get("smoother") if isinstance(occ, Struct) else None
        #: what is there already, or is made by a calib_smoother that comes first
        have_smoothed = isinstance(oo.get("SmoothedVariables"), Struct)
        have_regimes = isinstance(smoother, Struct) and "regime_history" in smoother
        no_smoother = getattr(est, "obc_filter", None) == "particle" and not est.inversion_filter
        missing, stops = [], []
        dr = oo.get("dr")
        # with the smoother of the draws nothing recomputes oo_.dr (dynare_estimation_1.m): it holds what was there before
        have_dr = (isinstance(dr, Struct) and "ghx" in dr) or no_smoother or not (chains and self.opt_flag("smoother"))
        enkf = getattr(est, "obc_filter", None) == "enkf" and not est.inversion_filter
        # options_.parameter_set keeps what a command wrote; after a MATLAB line that names it, what it holds is not known here
        ps = self.opt("parameter_set", None)
        ps_line = next((k for k in range(here + 1, len(m.statements)) if m.statements[k].get("statementName") == "native"
                        and "parameter_set" in str(m.statements[k].get("string", ""))), len(m.statements))
        # after a MATLAB line that chooses another filter, what the later commands find is not known here
        rechosen = next((k for k in range(here + 1, len(m.statements)) if m.statements[k].get("statementName") == "native"
                         and "obc_filter" in str(m.statements[k].get("string", ""))), len(m.statements))
        for k in later:
            st = m.statements[k]
            kind, opts = st.get("statementName"), st.get("options") or {}
            if k > rechosen:
                no_smoother = False
            if kind == "estimation":
                break
            if kind in ("shock_decomposition", "realtime_shock_decomposition", "initial_condition_decomposition"):
                ps = opts.get("parameter_set", ps)
                if no_smoother and ps != "calibration" and k < ps_line:
                    missing.append(kind)
                elif enkf and kind.startswith("realtime") and ps != "calibration" and k < ps_line and k < rechosen:
                    stops.append(f"{kind}: {_REALTIME_ENKF}")
            elif kind == "conditional_forecast" and opts.get("parameter_set") != "calibration":
                if no_smoother:
                    missing.append(f"{kind} (without parameter_set=calibration)")
            elif kind in ("forecast", "conditional_forecast"):
                if not have_dr:
                    stops.append(f"{kind}: the smoother of the draws leaves no decision rules in oo_.dr, as in Dynare 7.2 (put a "
                                 "stoch_simul or a calib_smoother before the command)")
            elif kind in ("stoch_simul", "occbin_solver"):
                have_dr = True
            elif kind == "calib_smoother":
                ps = opts.get("parameter_set", "calibration")
                if no_smoother and str(opts.get("parameter_set", "calibration")) != "calibration":
                    missing.append(f"calib_smoother(parameter_set={opts['parameter_set']})")
                have_smoothed = have_regimes = have_dr = True
            elif kind == "smoother_2_histval" and no_smoother and not have_smoothed:
                missing.append("smoother2histval")
            elif kind == "occbin_write_regimes_xls" and no_smoother and not have_regimes \
                    and str(opts.get("write_regimes.type", "simul")).lower() == "smoother":
                missing.append("occbin_write_regimes(smoother)")
        why = list(dict.fromkeys(stops))
        if missing:
            why.append(f"{', '.join(dict.fromkeys(missing))}: obc_filter='particle' has no smoother (obc_filter='enkf' has one; or run "
                       "calib_smoother at the calibration before these commands)")
        if why:
            raise _R().ResultsError("estimation: the run would fail after this estimation, at " + "; and at ".join(why) + ". pydyn "
                                    "stops before the estimation so that the mode search and the chains are not lost: remove "
                                    "these commands from the file")

    def _refuse_forecast_that_would_fail(self, est, searches, chains):
        """A forecast that pydyn cannot make is refused here, not after the mode search and the chains.  ``searches``: the run
        computes a mode or a sample (without that, dynare_estimation_1.m returns before the forecast unless smoother is set)."""
        R = _R()
        if not (searches or chains or self.opt_flag("smoother")):
            return
        if not chains and (not self.opt_flag("frequentist_smoother") or self.opt_flag("partial_information")):
            raise R.ResultsError("estimation: forecast without the classical smoother (frequentist_smoother=0)")
        if chains and getattr(self.model, "occbin_constraints", None):
            horizon = int(self.opt("forecast", 0) or 0)
            self._check_piecewise_horizon("estimation", horizon)
            self._occbin_forecast_options(self.I.globals["options_"], horizon)       # what is wrong with them is said now
        if getattr(est, "obc_filter", None) == "particle" and not est.inversion_filter:
            raise R.ResultsError("estimation: the forecast option starts from the smoothed state at the end of the sample, and "
                                 "obc_filter='particle' has no smoother: use obc_filter='enkf', or leave the option out")

    def _refuse_outputs_without_extensions(self, est, h_fc):
        """Smoothed variables and forecasts do not exist for the nonlinear filters: Dynare returns without them after the mode, or stops
        after the chains.  With observation_trends, heteroskedastic_filter, endogenous_prior or filter_initial_state (pydyn's extensions) that is said
        before the run starts."""
        ext = est.extensions
        if not ext:
            return
        asked = [k for k, on in (("smoother", self.opt_flag("smoother") and est.particle.filter_algorithm != "enkf"),
                                 ("filtered_vars", self.opt_flag("filtered_vars")), ("filter_step_ahead", bool(self.opt("filter_step_ahead"))),
                                 ("forecast", h_fc > 0)) if on]
        if asked:
            raise _R().ResultsError(f"estimation: {', '.join(asked)} with {', '.join(ext.names)} at order {est.order}: the nonlinear filters "
                                    "have no smoother and no forecast (nor has Dynare); leave the option out. The ensemble filter "
                                    "(options_.particle.enkf = true) has a smoother: NonlinearEstimation.smoother(theta)")

    def _particle_check_likelihood(self, est):
        """initial_estimation_checks.m evaluates the likelihood at the initial values (order > 1, mode_compute ~= 11).
        ``non_linear_dsge_likelihood.m`` saves Octave's generator state before the filter and restores it afterwards, so
        what survives of an evaluation in the global stream is the ``nonlinear_filter_initialization=2`` simulation's
        ``randn(nxs, 5000)``: the code after the estimation (a ``stoch_simul`` with periods) continues behind it.
        Then, as initial_estimation_checks.m (lines 236-267): info 201/202 stop with Dynare's message, a NaN value too, and any
        other failure makes it look at the first-order eigenvalues of check(): a unit root stops the run.  Other failures are
        left to the optimiser / the later calls."""
        from .dynare_errors import get_error_message
        R = _R()

        def fail(msg):
            raise R.ResultsError(f"estimation: {msg}", matlab_message=msg)
        self._particle_init_fval = None
        try:
            with quiet_numerics():
                # the objective (minus the log posterior kernel), as initial_estimation_checks.m keeps it in fval: one
                # evaluation only (a second one would draw a second nonlinear_filter_initialization=2 simulation)
                fval, code, _ = est.objective(np.asarray(est.x0, float))
            self._particle_init_fval = float(fval)
        except Exception:                           # noqa: BLE001 - not a Dynare info code: pydyn goes on
            return
        if code in (201, 202):
            fail(f"initial_estimation_checks:: {get_error_message(code)}.")
        if np.isnan(fval):
            fail("The initial value of the likelihood is NaN")
        if code > 0 and self._unit_root_at_check(est):
            fail("Your model has at least one unit root and you are using a nonlinear filter. Please set "
                 "nonlinear_filter_initialization=3.")

    def _set_likelihood_at_initial_parameters(self, est, mode_file):
        """initial_estimation_checks.m: with options_.debug, oo_.likelihood_at_initial_parameters is the objective
        (minus the log posterior kernel) at the initial values, or at the mode file's values."""
        if not self.opt_flag("debug"):
            return
        R = _R()
        if not mode_file and getattr(self, "_particle_init_fval", None) is not None:
            self.set_oo("likelihood_at_initial_parameters", _F(self._particle_init_fval))
            self._particle_init_fval = None
            return
        try:
            theta0 = est.x0 if not mode_file else est.mode_file_start(mode_file)
            with quiet_numerics():
                fval = est.objective(np.asarray(theta0, float))[0]
        except Exception as exc:                     # noqa: BLE001 - a by-product of the checks
            raise R.ResultsError(f"estimation: the likelihood at the initial parameters cannot be computed: {exc}") from None
        self.set_oo("likelihood_at_initial_parameters", _F(fval))

    def _dsge_var_initial_conditions(self, est):
        """The number of observations makedataset puts before first_obs: ``dsge_var * dsge_varlag`` (dynare_estimation_init.m)."""
        dv = est.options.get("dsge_var")
        return int(est.options.get("dsge_varlag") or 4) if dv is not None and dv is not False else 0

    def _dsge_var_smoother_sample(self, est):
        """With dsge_var Dynare's smoothers run on dataset_ as makedataset built it, i.e. from first_obs - dsge_varlag over
        nobs + dsge_varlag periods (the VAR's initial conditions included); {} otherwise.  (Observation trends would still be
        dated from first_obs in compute_trend_coefficients.m; pydyn dates them from the first smoothed period.)"""
        k = self._dsge_var_initial_conditions(est)
        if not k:
            return {}
        return {"first_obs": int(est.options["first_obs"]) - k, "nobs": int(est.nobs) + k}

    def _estimation_init_steady_state(self, est):
        """oo_.steady_state before the optimiser: dynare_estimation_init.m evaluates the steady state at the initial values
        of the estimated parameters (or at the mode file's) from the live oo_.steady_state and stores it in oo_.steady_state
        (an error if it cannot be computed), and initial_estimation_checks.m (check_steady_state_changes_parameters.m)
        evaluates it again from there.  Every later likelihood evaluation starts its steady-state search from this point
        (dsge_likelihood's endo_steady_state is oo_.steady_state), so with a numerically solved steady state the point
        found, to the last bit, depends on it."""
        from .steady import SteadyStateError, steady_state
        R = _R()
        m = self.model
        mode_file = est.options.get("mode_file")
        theta0 = est.mode_file_start(mode_file) if mode_file else est.x0
        xs = np.array([m._oo.get(v, 0.0) for v in m.exo_names], float)
        cal = est.calibration(np.asarray(theta0, float), correlation_me=True)
        params = np.asarray(cal["params"], float)
        for k in range(2):        # dynare_estimation_init.m, then check_steady_state_changes_parameters.m
            try:
                with quiet_numerics():
                    ys, _ = steady_state(m, params=params.copy(), exo=xs)
            except SteadyStateError as exc:
                if k:                 # check_steady_state_changes_parameters ignores info: oo_.steady_state stays
                    return
                # dynare_estimation_init.m: this line, then print_info(info, 0): Dynare's message for info
                print("\ndynare_estimation_init:: The steady state at the initial parameters cannot be computed.")
                raise self._info_error("estimation", exc) from None
            for name, v in zip(m.endo_names, ys):
                m._oo[name] = float(v)
                m.initval[name] = float(v)
            self.push_steady()

    def _steady_at_init(self, est, theta0=None):
        """oo_.steady_state as dynare_estimation_init leaves it: the steady state at the initial values of the
        estimated parameters, or at the vector of the mode file (M_.params and oo_.dr are at the calibration, or the
        mode)."""
        from .steady import steady_state
        R = _R()
        m = self.model
        with quiet_numerics():
            cal = est.calibration(est.x0 if theta0 is None else theta0, correlation_me=True)
            xs = np.array([m._oo.get(v, 0.0) for v in m.exo_names], float)
            ys, _ = steady_state(m, params=np.asarray(cal["params"], float).copy(), exo=xs)
        self.set_oo("steady_state", R.col(ys))

    def _set_prior_if_any(self):
        """oo_.prior and oo_.steady_state of calib_smoother with an estimated_params block."""
        from .estimation import Estimation
        m = self.model
        if not m.estimated_entries():
            R = _R()                            # Dynare leaves empty prior fields (estimated_params is absent)
            s = R.rstruct("oo_.prior")
            for k in ("mean", "mode", "variance"):
                s[k] = np.zeros((0, 0))
            h = R.rstruct("oo_.prior.hyperparameters")
            h["first"] = np.zeros((0, 0))
            h["second"] = np.zeros((0, 0))
            s["hyperparameters"] = h
            self.set_oo("prior", s)
            return
        try:
            with quiet_numerics():
                est = Estimation(m)
            self._steady_at_init(est)
        except Exception:                       # a by-product here; the smoother does not need it
            return None
        self._set_prior(est)
        if self.opt_flag("plot_priors") and np.any(np.asarray(est.prior.shape) > 0):
            self.fig_priors(est)
        return est

    def _set_prior(self, est, definition=True):
        from .smoother import prior_mode
        R = _R()
        p = est.prior
        s = R.rstruct("oo_.prior")
        s["mean"] = R.col(p.p1)
        pm = np.asarray(prior_mode(p), float).copy()
        pm[np.asarray(p.shape) == 0] = 0.0                       # no prior: Dynare's mode is 0
        s["mode"] = R.col(pm)
        s["variance"] = R.mat(np.diag(np.asarray(p.p2, float) ** 2))
        h = R.rstruct("oo_.prior.hyperparameters")
        h["first"] = R.col(p.p6)
        h["second"] = R.col(p.p7)
        s["hyperparameters"] = h
        self.set_oo("prior", s)
        if definition:                                # set_prior.m
            self._write_prior_definition(est)

    def _add_oo(self, path, tree):
        """``oo_.<path>.<field> = ...`` for every field of ``tree``: Dynare assigns them one by one, so fields that an earlier
        command left stay."""
        def merge(old, new):
            if not isinstance(old, Struct) or not isinstance(new, Struct):
                return new
            out = old.clone()
            for k, v in new.items():
                out[k] = merge(old.get(k), v)
            return out
        self.set_oo(path, merge(_R().struct_get(self.oo_, path), tree))

    def _param_tree(self, est, values, tag):
        """posterior_mode-like struct: parameters, shocks_std, measurement_errors_std, shocks_corr, ..."""
        R = _R()
        groups = {}
        for name, v in zip(est.names, values):
            if name.startswith("stderr "):
                key = "shocks_std" if name[7:] in self.model.exo_names else "measurement_errors_std"
                groups.setdefault(key, {})[name[7:]] = float(v)
            elif name.startswith("corr "):
                a, b = [x.strip() for x in name[5:].split(",")]
                key = "shocks_corr" if a in self.model.exo_names else "measurement_errors_corr"
                groups.setdefault(key, {})[f"{a}_{b}"] = float(v)
            elif name.startswith("skew "):
                groups.setdefault("shocks_skew", {})[name[5:]] = float(v)
            elif name.startswith("init "):                 # estimated initial states: oo_.<field>.init_state.<variable>
                groups.setdefault("init_state", {})[name[5:]] = float(v)
            else:
                groups.setdefault("parameters", {})[name] = float(v)
        out = R.rstruct(tag)
        for key in ("parameters", "shocks_std", "measurement_errors_std", "shocks_corr", "measurement_errors_corr", "shocks_skew", "init_state"):
            if key in groups:
                g = R.rstruct(f"{tag}.{key}")
                for k, v in groups[key].items():
                    g[k] = _F(v)
                out[key] = g
        return out

    def _get_param(self, tree, name):
        m = self.model
        if name.startswith("stderr "):
            return tree["shocks_std" if name[7:] in m.exo_names else "measurement_errors_std"][name[7:]]
        if name.startswith("corr "):
            a, b = [x.strip() for x in name[5:].split(",")]
            return tree["shocks_corr" if a in m.exo_names else "measurement_errors_corr"][f"{a}_{b}"]
        if name.startswith("skew "):
            return tree["shocks_skew"][name[5:]]
        if name.startswith("init "):
            return tree["init_state"][name[5:]]
        return tree["parameters"][name]

    def _put_param(self, tree, name, value):
        m = self.model
        if name.startswith("stderr "):
            g = "shocks_std" if name[7:] in m.exo_names else "measurement_errors_std"
            tree[g][name[7:]] = value
        elif name.startswith("corr "):
            a, b = [x.strip() for x in name[5:].split(",")]
            tree["shocks_corr" if a in m.exo_names else "measurement_errors_corr"][f"{a}_{b}"] = value
        elif name.startswith("skew "):
            tree["shocks_skew"][name[5:]] = value
        elif name.startswith("init "):
            tree["init_state"][name[5:]] = value
        else:
            tree["parameters"][name] = value

    def _set_mode(self, est, mode, theta, no_density=False):
        R = _R()
        ml = bool(np.all(np.asarray(est.prior.shape) == 0))
        post = R.rstruct("oo_.posterior")
        opt = R.rstruct("oo_.posterior.optimization")
        opt["mode"] = R.col(theta)
        invc = getattr(mode, "inv_hessian_complex", None)
        if mode.inv_hessian is not None:
            opt["Variance"] = R.mat(mode.inv_hessian)
        elif invc is not None:                           # indefinite or non-finite Hessian: Dynare's inverse (complex or NaN)
            opt["Variance"] = np.asarray(invc, complex) if np.iscomplexobj(invc) else R.mat(invc)
        else:
            opt["Variance"] = np.zeros((0, 0))
        opt["log_density"] = np.zeros((0, 0)) if no_density else _F(float(mode.log_posterior))   # no fval from a mode file
        post["optimization"] = opt
        self._add_oo("posterior", post)
        self.refuse("oo_.posterior.optimization", ["optimization_info"], "optimizer run time and counters")
        which = "mle_mode" if ml else "posterior_mode"
        self._add_oo(which, self._param_tree(est, mode.x, "oo_." + which))
        inv = mode.inv_hessian if mode.inv_hessian is not None else invc
        if inv is None and not est.options.get("cova_compute", True):       # stdh = NaN(...) in display_estimation_results_table.m
            name_ = "mle_std_at_mode" if ml else "posterior_std_at_mode"
            self._add_oo(name_, self._param_tree(est, np.full(len(est.names), np.nan), "oo_." + name_))
        if inv is not None:
            # display_estimation_results_table.m stores stdh = sqrt(diag(invhess)): MATLAB's sqrt of a negative variance (or of a
            # complex one) is complex, and the field then holds a complex scalar (a real one where the imaginary part is zero)
            std_name = "mle_std_at_mode" if ml else "posterior_std_at_mode"
            tree = self._param_tree(est, np.zeros(len(est.names)), "oo_." + std_name)
            with np.errstate(all="ignore"):
                sd = np.sqrt(np.diag(np.asarray(inv)).astype(complex))
            for name, v in zip(est.names, sd):
                self._put_param(tree, name, _F(float(v.real)) if v.imag == 0 else np.complex128(v))
            self._add_oo(std_name, tree)
            if not ml:
                if mode.inv_hessian is None:
                    md = R.rstruct("oo_.MarginalDensity")
                    md["LaplaceApproximation"] = _F(float("nan"))
                    self._add_oo("MarginalDensity", md)
                else:                                    # NaN where the inverse Hessian is not positive definite (ispd)
                    md = R.rstruct("oo_.MarginalDensity")
                    md["LaplaceApproximation"] = _F(float(mode.laplace))
                    self._add_oo("MarginalDensity", md)
        if not ml and self.opt_flag("dsge_var") and not self.opt_flag("mh_posterior_mode_estimation"):
            self._dsge_var_at_mode(est, mode.x)
        self.tex_estimation_results(est, mode)           # display_estimation_results_table.m: the TeX tables (options_.TeX)
        self._print_mode(est, mode, no_density)

    def _dsge_var_at_mode(self, est, theta):
        """dynare_estimation_1.m (``if options_.dsge_var``, after the posterior mode results): the objective is evaluated once more
        at the mode to store ``oo_.dsge_var.posterior_mode.{PHI_tilde, SIGMA_u_tilde, iXX, prior}`` (outputs 8 to 11 of
        dsge_var_likelihood.m)."""
        R = _R()
        try:
            with quiet_numerics():
                est._dsge_var_minus_loglik(np.asarray(theta, float))
        except Exception as exc:
            raise R.ResultsError(f"estimation: the DSGE-VAR likelihood is not defined at the posterior mode ({exc})") from None
        d = est.last_dsge_var
        pm = R.rstruct("oo_.dsge_var.posterior_mode")
        pm["PHI_tilde"] = R.mat(d["PHI_tilde"])
        pm["SIGMA_u_tilde"] = R.mat(d["SIGMA_u_tilde"])
        pm["iXX"] = R.mat(d["iXX"])
        pr = R.rstruct("oo_.dsge_var.posterior_mode.prior")
        p = d["prior"]
        pr["SIGMA_u_star"] = R.mat(p["SIGMA_u_star"])
        pr["PHI_star"] = R.mat(p["PHI_star"])
        pr["ArtificialSampleSize"] = _F(p["ArtificialSampleSize"])
        pr["DF"] = _F(p["DF"])
        pr["iGXX_star"] = R.mat(p["iGXX_star"])
        pm["prior"] = pr
        top = R.rstruct("oo_.dsge_var")
        top["posterior_mode"] = pm
        self.set_oo("dsge_var", top)

    # ------------------------------------------------------------------ forecast (after stoch_simul)
    def _stored_rules(self, command, order):
        """``oo_.dr`` as it stands, as the dict pydyn's simulation and moment functions take (``order``: the order they are used at).
        A field that is not there is an error, as in Dynare."""
        R = _R()
        m = self.model
        D = self.oo_["dr"]

        def mat(name, S=D):
            if name not in S:
                raise R.ResultsError(f"{command}: oo_.dr.{name} is missing (the decision rules in oo_.dr are of another order)",
                                     matlab_message=f"invalid use of undefined value (oo_.dr.{name})")
            return np.array(np.atleast_2d(farr(S[name])), float)
        ov = mat("order_var").ravel().astype(int) - 1
        _, _, cnt = dr_ordering(m.lead_lag_incidence)
        nst, nsp = cnt["nstatic"], cnt["npred"] + cnt["nboth"]
        dr = {"ys": mat("ys").ravel(order="F"), "order_var": ov, "state_var": ov[nst:nst + nsp], "order": order,
              "ghx": mat("ghx").reshape(m.n_endo, nsp, order="F"), "ghu": mat("ghu").reshape(m.n_endo, m.n_exo, order="F"),
              "pruning": self.opt_flag("pruning"), "params": m.params.copy(), "_counts": dict(cnt)}
        if order >= 2:
            for k in ("ghxx", "ghxu", "ghuu", "ghs2"):
                dr[k] = mat(k).reshape(m.n_endo, -1, order="F")
        if order >= 3:
            for k in ("ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss"):
                if k in D or order == 3:
                    dr[k] = mat(k).reshape(m.n_endo, -1, order="F")
        for i in range(order + 1):
            if f"g_{i}" in D:
                dr[f"g_{i}"] = mat(f"g_{i}").reshape(m.n_endo, -1, order="F")
            if isinstance(D.get("pruning"), Struct) and f"g_{i}" in D["pruning"]:
                dr[f"pruning_g_{i}"] = mat(f"g_{i}", D["pruning"]).reshape(m.n_endo, -1, order="F")
        if "ghud" in D:                                          # varexo_det (pydyn.varexo_det)
            def cells(name):
                return [np.array(np.atleast_2d(farr(x)), float) for x in D[name].items]
            dr["exo_det_length"] = int(R.py_value(D["exo_det_length"]))
            dr["ghud"] = cells("ghud")
            if order == 2 and "ghudud" in D:
                dr["ghxud"], dr["ghuud"] = cells("ghxud"), cells("ghuud")
                L = len(dr["ghud"])
                dr["ghudud"] = {(k % L, k // L): x for k, x in enumerate(cells("ghudud")) if x.size}
        return dr

    def st_forecast(self, st):
        """forecasts.run(var_list_, M_, options_, oo_, 'simul'): the rules in oo_.dr and the options as they stand."""
        from .forecast import _histval_state, forecast
        from .optimal_policy import _hessian_eq_zero
        R = _R()
        self._refresh_options(st)
        self.pull()
        m = self.model
        dr = self.oo_.get("dr")
        if not isinstance(dr, Struct) or not len(dr):
            msg = "forecasts.run: the decision rules have not been computed. Did you forget a stoch_simul-command?"
            raise R.ResultsError(msg, matlab_message=msg)
        if self.opt_flag("prefilter"):
            msg = "forecasts.run: The prefiltering option is not allowed without providing a dataset"
            raise R.ResultsError(msg, matlab_message=msg)
        if np.size(farr(self.M_.get("exo_histval", np.zeros((0, 0))))) and np.size(farr(self.oo_.get("initial_exo_steady_state", np.zeros((0, 0))))):
            msg = "histval and endval cannot be used simultaneously"             # make_ex_.m
            raise R.ResultsError(f"forecast: {msg}", matlab_message=msg)
        order = int(self.opt("order", 2))
        if self.opt_flag("linear") or (order > 1 and "ghxx" not in dr and _hessian_eq_zero(m)):
            order = 1
        # horizon = options_.periods (the statement's own, else that of an earlier stoch_simul), 5 if 0
        periods = int(self.opt("periods", 0) or 0) or 5
        rules = self._stored_rules("forecast", order)
        if m.n_exo_det and self.opt_flag("discretionary_policy"):
            raise R.ResultsError("forecast: discretionary_policy gives no rule for the varexo_det variables (Dynare's discretionary_policy "
                                 "stops with them)")
        if self.opt_flag("loglinear") and not self.ss_flag():            # forecasts.run and simult_.m
            k = self.log_variable_mask()
            rules["ys"][k] = np.log(rules["ys"][k])
        eh = self.M_.get("endo_histval")
        eh = None if eh is None else np.asarray(farr(eh), float)
        y0 = rules["ys"].copy()
        if eh is not None and eh.size:
            y0 = _histval_state(m, eh.reshape(m.n_endo, -1, order="F")[:, -1])       # its logs under loglinear
        self._forecast_start = {"y0": np.array(y0, float), "ys": np.array(rules["ys"], float),
                                "other_mean": order > 1 or bool(m.n_exo_det)}       # for shock_decomposition(forecast_type=...)
        from .options import linear_rules
        self._note_linear_forecast("forecast")
        try:
            with quiet_numerics(), linear_rules(m):
                fc = forecast(m, list(st.get("symbol_list") or []) or None, periods=periods, order=order,
                              pruning=self.opt_flag("pruning"), rng=self.rng, dr=rules, y0=y0,
                              conf_sig=float(self.opt("forecasts.conf_sig", 0.9)), replic=int(self.opt("forecast_replic", 1000)),
                              exo_det_periods=int(self.opt("periods", 0) or 0))
        except (NotImplementedError, ValueError) as exc:
            raise R.ResultsError(f"forecast: {exc}") from None
        out = R.rstruct("oo_.forecast")
        for key in ("Mean", "HPDinf", "HPDsup", "HPDinf_ME", "HPDsup_ME", "Exogenous"):
            d = getattr(fc, key)
            if d:
                s = R.rstruct(f"oo_.forecast.{key}")
                for v, x in d.items():
                    s[v] = R.col(x)
                out[key] = s
        self.set_oo("forecast", out)
        self._sd_paths = {**self.__dict__.get("_sd_paths", {}), "forecast": {"mean": fc.path}}
        self.fig_forecast(fc)

    def _print_mode(self, est, mode, no_density):
        """The tables dynare_estimation_1.m prints after the mode (not for the samplers without a mode stage)."""
        if self.opt_flag("mh_posterior_mode_estimation") or \
                self.opt("posterior_sampler_options.posterior_sampling_method", None) in ("hssmc", "dsmh"):
            return
        shape = np.asarray(est.prior.shape, int)
        ml = bool(np.all(shape == 0))
        if not ml and not np.any(shape > 0):
            return
        inv = mode.inv_hessian if mode.inv_hessian is not None else getattr(mode, "inv_hessian_complex", None)
        if inv is None:
            stdh = np.full(len(est.names), np.nan)
        else:
            with np.errstate(all="ignore"):
                stdh = np.sqrt(np.diag(np.asarray(inv)).astype(complex)).real
        computed = not (no_density or self._mode_compute_is_zero(self.opt("mode_compute", 4)))
        self.print_mode_table(est, mode.x, stdh, "Maximum Likelihood" if ml else "Posterior",
                              -float(mode.log_posterior) if computed else None)
        if not ml and inv is not None:
            self.print_laplace(float("nan") if mode.inv_hessian is None else float(mode.laplace))

    # ------------------------------------------------------------------ shock decompositions
    def _parameter_set(self, ps, what):
        """The arguments of :func:`pydyn.smoother.smooth` for a parameter set, as evaluate_smoother.m: dynare_estimation_init on the live
        options_, data and estimated_params blocks; the parameters are those oo_ holds now (get_posterior_parameters.m), or the
        prior's.  ``{}`` for the calibration."""
        R = _R()
        if ps == "calibration":
            return {}
        fields = {"posterior_mode": ("mode", "posterior_"), "posterior_mean": ("mean", "posterior_"),
                  "posterior_median": ("median", "posterior_"), "mle_mode": ("mode", "mle_"), "prior_mode": None, "prior_mean": None}
        if not isinstance(ps, str) or ps not in fields:
            msg = f"evaluate_smoother: unknown parameter_set option {ps}."
            raise R.ResultsError(f"{what}: {msg}", matlab_message=msg)
        from .estimation import Estimation, EstimationError
        try:
            with quiet_numerics():
                if getattr(self.model, "occbin_constraints", None):
                    from .occbin_estimation import OccbinEstimation
                    est = OccbinEstimation(self.model, occbin=self._occbin_run_options("estimation"),
                                           linear_likelihood=self._occbin_linear_likelihood())
                else:
                    est = Estimation(self.model, order=1)
            if fields[ps] is None:
                from .smoother import prior_mode
                theta = prior_mode(est.prior) if ps == "prior_mode" else est.prior.p1
            else:
                theta = self._get_posterior_parameters(fields[ps][0], est, fields[ps][1])
        except (EstimationError, NotImplementedError) as exc:
            raise R.ResultsError(f"{what}: parameter_set={ps}: {exc}") from None
        return {"estimation": est, "theta": np.asarray(theta, float), "parameter_set": ps, **self._dsge_var_smoother_sample(est)}

    def _decomposition_smoother(self, kind, run=True):
        """The smoother of Dynare's evaluate_smoother(parameter_set, ...) inside shock_decomposition.m,
        initial_condition_decomposition.m and realtime_shock_decomposition.m (``run=False``: its arguments only).  The parameter
        set used is left in ``self._sd_ps``."""
        ps = self._sd_resolve_ps(kind)
        self._sd_ps = ps
        self._refuse_unfaithful_smoother()
        self.pull()
        return self._smoother_at(ps, kind, run, self._note_linear_decomposition, "decompose")

    def _smoother_at(self, ps, kind, run=True, note=None, use="use"):
        """The smoother of the command ``kind`` at the parameter set ``ps``: that of OccBin for a model with occbin_constraints."""
        from .smoother import smooth, SmootherError
        R = _R()
        kw = {"smoother_redux": bool(self.opt_flag("smoother_redux")), **self._parameter_set(ps, kind)}
        occ = self._occbin_run_options("calib_smoother")
        if occ is not None:                      # evaluate_smoother.m runs OccBin's smoother
            kw["occbin"] = occ
            if note is not None:
                note(kind)
        if not run:
            return kw
        try:
            with quiet_numerics():
                res = smooth(self.model, **kw)
        except (_BlanchardKahnError, _SteadyStateError) as exc:      # DsgeSmoother.m: print_info(info, options_.noprint)
            raise self._smoother_info_error(kind, exc) from None
        except (SmootherError, NotImplementedError) as exc:
            raise R.ResultsError(f"{kind}: {exc}") from None
        sm = getattr(res, "occbin", None)
        if sm is not None and (sm.error_flag in (303, 304, 306) if res.occbin_ivf else sm.error_flag != 0):
            raise R.ResultsError(f"{kind}: OccBin's smoother did not succeed (error {int(sm.error_flag)}), so there is nothing to {use}")
        return res

    def _note_linear_forecast(self, kind):
        """The forecasts of an OccBin model are linear, as in Dynare: said once."""
        if not getattr(self.model, "occbin_constraints", None):
            return
        from .dynare_bugs import warn_outer
        warn_outer(f"{kind}: the forecast is linear, as in Dynare 7.2: it uses the rules of the reference regime and does not take "
                   f"occbin_constraints into account, so a variable can pass its bound. occbin.forecast(...) in a MATLAB line, or "
                   "pydyn.occbin_forecast.occbin_forecast, gives forecasts that respect the bound", UserWarning, key="occbin-linear-forecast")

    def _note_linear_decomposition(self, kind):
        from .dynare_bugs import warn_outer
        what = "variables" if kind == "initial_condition_decomposition" else "shocks"
        warn_outer(f"{kind}: the smoothed series take occbin_constraints into account, but the contributions of the {what} are "
                   "computed with the linear rules of the reference regime, as in Dynare 7.2: what the bound does is in the remainder ("
                   + ("the contribution of all shocks" if kind == "initial_condition_decomposition" else "'Initial values'")
                   + "). OccBin's own decomposition uses the rules of each period's regime: "
                   "oo_ = occbin.shock_decomposition(oo_,M_,options_); after calib_smoother", UserWarning, key="occbin-linear-decomposition")

    # ------------------------------------------------------------------ with_epilogue
    def _epilogue_augment(self, params=None, zss=None):
        """``[zout, zss] = epilogue_shock_decomposition(z, M_, oo_)`` as a function of ``z`` (endo_nbr x terms x periods); and
        ``zss``, the steady states of the endogenous and epilogue variables.  The components, in levels, go through
        ``epilogue_dynamic`` one by one; the difference between the epilogue of the smoothed series and the sum of the
        components is shared out in proportion to their absolute values."""
        from .epilogue import Epilogue
        m = self.model
        epi = Epilogue(m, mod_file=self.mod_file)
        used = set().union(*epi._uses)
        ivar = [i for i, v in enumerate(m.endo_names) if v in used]              # M_.epilogue_var_list_
        names = epi.names
        if zss is None:
            dr = self.oo_.get("dr")
            zss = dr["ys"] if isinstance(dr, Struct) and "ys" in dr else self.oo_["steady_state"]
        zss = np.asarray(farr(zss), float).ravel()
        params = np.asarray(farr(self.M_["params"]) if params is None else params, float).ravel()
        yss = epi.static({m.endo_names[i]: np.array([zss[i]]) for i in ivar}, params)
        yss = np.array([np.ravel(yss[n])[0] for n in names])

        def augment(z):
            y = np.full((len(names), z.shape[1], z.shape[2]), np.nan)
            for k in range(z.shape[1]):
                out = epi.dynamic({m.endo_names[i]: z[i, k, :] + zss[i] for i in ivar}, params)
                y[:, k, :] = np.vstack([out[n] for n in names]) - yss[:, None]
            with np.errstate(all="ignore"):
                for k in range(len(names)):
                    t = y[k]
                    total, size = t[0].copy(), np.abs(t[0])
                    for r in range(1, t.shape[0] - 1):                   # sum(ytmp(1:end-1,:)), rows in order
                        total, size = total + t[r], size + np.abs(t[r])
                    res = t[-1] - total
                    t[:-1] += res[None, :] * (np.abs(t[:-1]) / size[None, :])
            return np.concatenate([z, y], axis=0)

        return augment, np.concatenate([zss, yss])

    def _epilogue_info(self, zss, keep=False):
        info = self.oo_.get("shock_decomposition_info")
        if not (keep and isinstance(info, Struct) and "epilogue_steady_state" in info):
            self._decomp_info("epilogue_steady_state", _R().col(zss))

    def _decomp_names(self, varlist):
        """plot_shock_decomposition.m / squeeze: ``(names, epilogue)``, the variables a list may name: the endogenous variables,
        followed by the epilogue variables when the list (or what was squeezed) has one of them."""
        M = self.M_
        endo = list(M["endo_names"].items)
        info = self.oo_.get("shock_decomposition_info")
        epi = []
        names = M.get("epilogue_names")
        epi = list(names.items) if isinstance(names, Cell) else []
        squeezed = isinstance(info, Struct) and "i_var" in info and \
            np.max(np.asarray(farr(info["i_var"]), float)) > int(M["orig_endo_nbr"])
        if epi and (squeezed or any(v in epi for v in varlist)):
            allv = endo + epi
            return Cell(allv, (len(allv), 1)), True
        return M["endo_names"], False

    def _decomp_info(self, path, value):
        R = _R()
        info = self.oo_.get("shock_decomposition_info")
        info = info if isinstance(info, Struct) else R.rstruct("oo_.shock_decomposition_info")
        self.set_oo("shock_decomposition_info", R.struct_set(info, path, value))

    def st_shock_decomposition(self, st):
        """shock_decomposition.m: oo_.shock_decomposition (endo_nbr x exo_nbr + 2 x T) and
        oo_.shock_decomposition_info.parameter_set."""
        from .smoother import shock_decomposition
        R = _R()
        self._refresh_options(st)
        kind = "shock_decomposition"
        self._refuse_squeezed(kind, ("realtime_conditional_shock_decomposition", "realtime_forecast_shock_decomposition",
                                     "realtime_shock_decomposition", "conditional_shock_decomposition", "initval_decomposition"),
                              "shock_decomposition::squeezed shock decompositions are already stored in oo_")
        ft = self.opt("shock_decomp.forecast_type", None)
        ft = ft if isinstance(ft, str) and ft else None
        ahead = self._sd_forecast_periods(kind)
        if ft is not None and ahead:
            raise R.ResultsError(f"{kind}: options_.shock_decomp.forecast_periods = {ahead} and forecast_type={ft} cannot be combined: "
                                 "each adds a forecast after the sample. Leave out forecast_type to decompose the forecast that "
                                 "continues the sample, or set options_.shock_decomp.forecast_periods = 0; before this command to "
                                 "decompose the stored forecast")
        epilogue = self.opt_flag("shock_decomp.with_epilogue")
        plot = not self.opt_flag("no_graph.shock_decomposition")
        if plot and (self.opt("plot_shock_decomp.init2shocks", None) or self.opt_flag("plot_shock_decomp.realtime")):
            raise R.ResultsError(f"{kind}: plot_shock_decomposition with init2shocks or realtime writes more to oo_ "
                                 "than pydyn.dynare() follows")
        if ft is not None:
            self._sd_forecast_inputs(ft)           # the checks that precede the smoother in shock_decomposition.m
        res = self._decomposition_smoother(kind)
        ps = self._sd_ps
        self._sd_initial_date = self._decomp_initial_date(res)
        if ft is not None:
            self._sd_forecast(st, res, ft, ps)
        else:
            with quiet_numerics():
                sd = shock_decomposition(self.model, res, init_state=int(self.opt("shock_decomp.init_state", 0) or 0),
                                         forecast_periods=ahead)
            z = sd.z
            if epilogue:
                augment, zss = self._epilogue_augment(zss=res.SteadyState)
                z = augment(z)
                self._epilogue_info(zss)
            self.set_oo("shock_decomposition", R.mat(z))
            self._sd_added_periods = {**self.__dict__.get("_sd_added_periods", {}), "shock_decomposition": ahead}
            self.unrefuse("oo_", ["shock_decomposition"])
            self._decomp_info("parameter_set", ps)
        if plot:
            # plot_shock_decomposition.m (called unless nograph) records the plotted variables in oo_
            from .matlab import BUILTINS
            m = self.model
            names = list(st.get("symbol_list") or []) or list(m.endo_names[:int(self.M_["orig_endo_nbr"])])
            i_var = BUILTINS["varlist_indices"](self.I, [Cell(names, (len(names), 1)), self._decomp_names(names)[0]], 1)
            i_var = np.asarray(farr(i_var), float).reshape(-1, 1)
            info = self.oo_.get("plot_shock_decomposition_info")
            info = info if isinstance(info, Struct) else R.rstruct("oo_.plot_shock_decomposition_info")
            if "i_var" in info:
                i_var = np.unique(np.concatenate([i_var.ravel(), np.asarray(farr(info["i_var"]), float).ravel()])).reshape(-1, 1)
            self.set_oo("plot_shock_decomposition_info", R.struct_set(info, "i_var", R.mat(i_var)))
            self.fig_shock_decomposition(i_var.ravel(), forecast_type=ft, first_date=self._sd_initial_date)
        self.set_oo("gui", R.struct_set(self.oo_["gui"], "ran_shock_decomposition", np.bool_(True)))

    def _refuse_squeezed(self, kind, fields, msg):
        """The error of the decomposition commands once squeeze_shock_decomposition has run."""
        info = self.oo_.get("shock_decomposition_info")
        if isinstance(info, Struct) and "i_var" in info and any(f in self.oo_ for f in fields):
            raise _R().ResultsError(f"{kind}: {msg}", matlab_message=msg)

    def st_squeeze_shock_decomposition(self, st):
        """squeeze_shock_decomposition.m: the decompositions stored in oo_ keep the listed variables, those of the earlier
        plots and nothing else (``oo_.shock_decomposition_info.i_var``)."""
        from .matlab import BUILTINS
        R = _R()
        names = [str(x) for x in (st.get("symbol_list") or [])]
        info = self.oo_.get("plot_shock_decomposition_info")
        my = []
        if self.opt_flag("shock_decomp.with_epilogue"):
            eps_ = self.M_["epilogue_names"]
            allnames_ = list(self.M_["endo_names"].items) + list(eps_.items)
            endo_names = Cell(allnames_, (len(allnames_), 1))
        else:
            endo_names = self.M_["endo_names"]
            allnames_ = list(endo_names.items)
        if names:
            iv = BUILTINS["varlist_indices"](self.I, [Cell(names, (len(names), 1)), endo_names], 1)
            my += [int(x) for x in np.asarray(farr(iv), float).ravel()]
        if isinstance(info, Struct) and "i_var" in info:
            my += [int(x) for x in np.asarray(farr(info["i_var"]), float).ravel()]
        from .q2a import q2a_of
        chosen = [str(allnames_[i - 1]) for i in my]
        for e in [e for e in q2a_of(self) or [] if str(e.get("qname", "")) in chosen]:
            # the auxiliary variable of a kept variable's annual squeeze is kept too
            if "aux" not in e and dynare_bug("q2a-entry-without-aux-stops", getattr(self.model, "_replicate_dynare_bugs", False),
                                             self.model):
                raise R.ResultsError("squeeze_shock_decomposition: options_.plot_shock_decomp.q2a has no field aux (Dynare "
                                     "stops: give aux=0 where there is none)")
            if isinstance(e.get("aux"), Struct):
                iv = BUILTINS["varlist_indices"](self.I, [Cell([str(e["aux"]["y"])], (1, 1)), endo_names], 1)
                my += [int(x) for x in np.asarray(farr(iv), float).ravel()]
        if not my:
            print("Nothing has been squeezed: there is no list of variables for it!")
            return
        allv = [str(allnames_[i - 1]) for i in my]
        iv = BUILTINS["varlist_indices"](self.I, [Cell(allv, (len(allv), 1)), endo_names], 1)
        iv = np.asarray(farr(iv), float).reshape(-1, 1)
        k = iv.ravel().astype(int) - 1
        self.set_oo("plot_shock_decomposition_info", R.struct_set(info if isinstance(info, Struct) else
                                                                  R.rstruct("oo_.plot_shock_decomposition_info"), "i_var", R.mat(iv)))
        self._decomp_info("i_var", R.mat(iv))
        for f in ("shock_decomposition", "initval_decomposition"):
            if f in self.oo_:
                self.set_oo(f, R.mat(np.asarray(self.oo_[f])[k]))
        for f in ("realtime_conditional_shock_decomposition", "realtime_forecast_shock_decomposition", "realtime_shock_decomposition",
                  "conditional_shock_decomposition"):
            if isinstance(self.oo_.get(f), Struct):
                s = self.oo_[f].clone()
                for name in list(s):
                    s[name] = R.mat(np.asarray(s[name])[k])
                self.set_oo(f, s)

    def st_plot_shock_decomposition(self, st):
        """``plot_shock_decomposition.m``: the figures (plain decompositions) and the variables recorded in oo_."""
        from .matlab import BUILTINS
        R = _R()
        # set_default_plot_shock_decomposition_options
        empty = np.zeros((0, 0))
        for key, val in (("use_shock_groups", ""), ("colormap", ""), ("graph_format", "eps"), ("detail_plot", np.bool_(False)),
                         ("init2shocks", empty), ("interactive", np.bool_(False)), ("screen_shocks", np.bool_(False)),
                         ("steadystate", np.bool_(False)), ("type", ""), ("fig_name", ""), ("write_xls", np.bool_(False)),
                         ("realtime", np.float64(0)), ("vintage", np.float64(0)), ("plot_init_date", empty),
                         ("plot_end_date", empty), ("diff", np.bool_(False)), ("flip", np.bool_(False)),
                         ("max_nrows", np.float64(6)), ("forecast_length", empty)):
            self.set_options("plot_shock_decomp." + key, val)
        self.set_options("shock_decomp.forecast_type", empty)
        self._refresh_options(st)
        realtime = int(self.opt("plot_shock_decomp.realtime", 0) or 0)
        if realtime and "realtime_shock_decomposition" not in self.oo_:
            raise R.ResultsError("plot_shock_decomposition: realtime: run realtime_shock_decomposition first")
        if not realtime and "shock_decomposition" not in self.oo_:
            raise R.ResultsError("plot_shock_decomposition: oo_.shock_decomposition is missing: run shock_decomposition first")
        names = list(st.get("symbol_list") or [])
        m = self.model
        i_var = np.asarray(self._plot_decomp_indices(names), float).reshape(-1, 1)
        info0 = self.oo_.get("shock_decomposition_info")
        if names and not (isinstance(info0, Struct) and "i_var" in info0):
            info = self.oo_.get("plot_shock_decomposition_info")
            info = info if isinstance(info, Struct) else R.rstruct("oo_.plot_shock_decomposition_info")
            iv = i_var
            if "i_var" in info:
                iv = np.unique(np.concatenate([i_var.ravel(), np.asarray(farr(info["i_var"]), float).ravel()])).reshape(-1, 1)
            self.set_oo("plot_shock_decomposition_info", R.struct_set(info, "i_var", R.mat(iv)))
        self.fig_shock_decomposition(i_var.ravel())

    def _plot_decomp_indices(self, names):
        """The variables plot_shock_decomposition.m draws, as 1-based rows of the decomposition.  After
        squeeze_shock_decomposition the rows are those of oo_.shock_decomposition_info.i_var."""
        from .matlab import BUILTINS
        allnames = names or list(self.model.endo_names[:int(self.M_["orig_endo_nbr"])])
        kept = self.squeezed_names()
        if kept is not None and any(n not in kept for n in allnames):
            self._recompute_squeezed()
            kept = None
        among = self._decomp_names(allnames)[0] if kept is None else Cell(kept, (len(kept), 1))
        iv = BUILTINS["varlist_indices"](self.I, [Cell(allnames, (len(allnames), 1)), among], 1)
        return np.asarray(farr(iv), float).ravel()

    def _recompute_squeezed(self):
        """plot_shock_decomposition.m, a variable whose results squeeze_shock_decomposition removed: the decompositions
        are computed again, without figures."""
        warnings.warn("shock decomp results for some input variable was not stored: I recompute all decompositions",
                      stacklevel=2)
        info = self.oo_["shock_decomposition_info"].clone()
        del info["i_var"]
        self.set_oo("shock_decomposition_info", info)
        self.set_options("no_graph.shock_decomposition", np.bool_(True))
        realtime = "realtime_shock_decomposition" in self.oo_ or \
            bool(int(self.opt("plot_shock_decomp.realtime", 0) or 0))
        self.st_shock_decomposition({"symbol_list": []})
        if realtime:
            self.st_realtime_shock_decomposition({"symbol_list": []})
        if "initval_decomposition" in self.oo_:
            self._initval_decomposition("initial_condition_decomposition", self._sd_added("initval_decomposition"))

    def squeezed_names(self):
        """M_.endo_names(oo_.shock_decomposition_info.i_var) (with the epilogue's names where i_var reaches them)."""
        info = self.oo_.get("shock_decomposition_info")
        if not (isinstance(info, Struct) and "i_var" in info):
            return None
        iv = np.asarray(farr(info["i_var"]), int).ravel()
        allnames = [str(x) for x in self.M_["endo_names"].items]
        if iv.max() > int(self.M_["orig_endo_nbr"]) and "epilogue_names" in self.M_:
            allnames += [str(x) for x in self.M_["epilogue_names"].items]
        return [allnames[i - 1] for i in iv]

    def st_initial_condition_decomposition(self, st):
        """initial_condition_decomposition.m: oo_.initval_decomposition (endo_nbr x endo_nbr + 2 x T)."""
        empty = np.zeros((0, 0))
        for key, val in (("colormap", ""), ("graph_format", "eps"), ("fig_name", ""), ("detail_plot", np.bool_(False)),
                         ("init2shocks", empty), ("steadystate", np.bool_(False)), ("write_xls", np.bool_(False)),
                         ("type", ""), ("plot_init_date", empty), ("plot_end_date", empty), ("diff", np.bool_(False)),
                         ("flip", np.bool_(False)), ("max_nrows", np.float64(6))):
            self.set_options("initial_condition_decomp." + key, val)         # set_default_initial_condition_decomposition_options
        self.set_options("initial_condition_decomp.with_epilogue", np.bool_(self.opt_flag("shock_decomp.with_epilogue")))
        self._refresh_options(st)
        kind = "initial_condition_decomposition"
        ahead = self._sd_forecast_periods(kind)
        # Dynare keeps the decomposition it has (and only plots it again)
        if "initval_decomposition" not in self.oo_ or ahead != self._sd_added("initval_decomposition"):
            self._initval_decomposition(kind, ahead)
        self._plot_initval_decomposition(st)

    def _initval_decomposition(self, kind, ahead):
        """oo_.initval_decomposition, computed and stored."""
        from .smoother import initial_condition_decomposition
        R = _R()
        self._refuse_squeezed(kind, ("initval_decomposition",), "options_.shock_decomp.forecast_periods has changed after "
                              "squeeze_shock_decomposition: set it before the first initial_condition_decomposition")
        res = self._decomposition_smoother(kind)
        self._sd_initial_date = self._decomp_initial_date(res)       # options_.initial_date: the dates of the figures and xls
        with quiet_numerics():
            icd = initial_condition_decomposition(self.model, res, forecast_periods=ahead)
        z = icd.z
        if self.opt_flag("initial_condition_decomp.with_epilogue"):
            augment, zss = self._epilogue_augment()
            z = augment(z)
            self._epilogue_info(zss, keep=True)
        self.set_oo("initval_decomposition", R.mat(z))
        self._sd_added_periods = {**self.__dict__.get("_sd_added_periods", {}), "initval_decomposition": ahead}
        self.unrefuse("oo_", ["initval_decomposition"])
        self._decomp_info("initval_decomposition.parameter_set", self._sd_ps)

    def _plot_initval_decomposition(self, st):
        """The plot of initial_condition_decomposition.m: plot_shock_decomposition on the initial-condition decomposition
        with the endogenous variables as the components."""
        if not (self.fig_on() or self.opt_flag("initial_condition_decomp.write_xls")):
            return
        from .matlab import BUILTINS
        for key in ("colormap", "nodisplay", "graph_format", "fig_name", "detail_plot", "init2shocks", "steadystate", "write_xls",
                    "type", "plot_init_date", "plot_end_date", "diff", "flip", "max_nrows"):
            v = self.opt_raw("initial_condition_decomp." + key)       # as Dynare, empty values too
            if v is not None:
                self.set_options("plot_shock_decomp." + key, v)
        self.set_options("plot_shock_decomp.realtime", np.float64(0))
        self.set_options("plot_shock_decomp.use_shock_groups", "")
        names = list(st.get("symbol_list") or [])
        self.fig_shock_decomposition(self._plot_decomp_indices(names), init_cond=True)

    def st_realtime_shock_decomposition(self, st):
        """realtime_shock_decomposition.m: oo_.realtime_shock_decomposition, .conditional_shock_decomposition,
        .realtime_forecast_shock_decomposition (with forecast) and .realtime_conditional_shock_decomposition
        (structs of time_<j> and pool fields, each endo_nbr x exo_nbr + 2 x periods)."""
        from .smoother import realtime_shock_decomposition, SmootherError
        R = _R()
        self._refresh_options(st)
        kind = "realtime_shock_decomposition"
        self._refuse_squeezed(kind, ("realtime_conditional_shock_decomposition", "realtime_forecast_shock_decomposition",
                                     "realtime_shock_decomposition", "shock_decomposition", "conditional_shock_decomposition",
                                     "initval_decomposition"),
                              "realtime_shock_decomposition::squeezed shock decompositions are already stored in oo_")
        nobs = self.opt("nobs", None)
        if nobs is None or nobs != nobs:
            raise R.ResultsError(f"{kind}: the nobs-option must be set.", matlab_message=f"{kind}: the nobs-option must be set.")
        ahead = self._sd_forecast_periods(kind)
        if ahead:
            from .forecast_decomp import warn_realtime
            warn_realtime(ahead)
        kw = self._decomposition_smoother(kind, run=False)
        if getattr(kw.get("estimation"), "obc_filter", None) == "enkf":
            raise R.ResultsError(f"{kind}: {_REALTIME_ENKF}")
        augment = None
        if self.opt_flag("shock_decomp.with_epilogue"):
            params = kw["estimation"].calibration(kw["theta"])["params"] if "theta" in kw else None
            augment, zss = self._epilogue_augment(params=params)
        try:
            with quiet_numerics():
                qz = self.opt("qz_criterium", None)                   # (check and stoch_simul leave it empty)
                rt = realtime_shock_decomposition(self.model, epilogue=augment,
                                                  _qz_unset=qz is None or np.size(qz) == 0, **kw)
        except (SmootherError, NotImplementedError, ValueError) as exc:
            raise R.ResultsError(f"{kind}: {exc}") from None

        self._decomp_initial_date(rt)                                  # the dates of the figures that follow

        def put(field, d, info):
            if not d:
                return
            cur = self.oo_.get(field)
            s = cur.clone() if isinstance(cur, Struct) else R.rstruct("oo_." + field)
            for k in sorted((k for k in d if k != "pool"), key=lambda k: int(k.split("_")[1])) + \
                    (["pool"] if "pool" in d else []):
                s[k] = R.mat(d[k])
            self.set_oo(field, s)
            self.unrefuse("oo_", [field])
            if info:
                self._decomp_info(f"{field}.parameter_set", self._sd_ps)
        if augment is not None:
            self._epilogue_info(zss, keep=True)
        put("realtime_conditional_shock_decomposition", rt.realtime_conditional, True)
        put("realtime_shock_decomposition", rt.realtime, True)
        put("conditional_shock_decomposition", rt.conditional, True)
        put("realtime_forecast_shock_decomposition", rt.realtime_forecast, True)
        self.set_oo("gui", R.struct_set(self.oo_["gui"], "ran_realtime_shock_decomposition", np.bool_(True)))


    def _posterior_occbin_draw(self, run, est):
        """prior_posterior_statistics_core.m's OccBin smoother of one draw.  With smoothed_state_uncertainty the initial state is
        drawn from its smoothed distribution and the smoother run again from that known state (lines 273-325).  None for a draw
        whose smoother fails (Dynare prints the reason and leaves the draw out)."""
        res = run()
        sm = res.occbin
        o = est.options
        known = int(o["lik_init"]) == 2 and float(o["Harvey_scale_factor"]) == 0
        if not res.occbin_ivf and sm.error_flag == 0 and self.opt_flag("smoothed_state_uncertainty") and not known:
            from . import reflapack as _rl
            from .perturbation import dr_ordering
            ov, _sv, cnt = dr_ordering(self.model.lead_lag_incidence)
            state = np.asarray(ov, int)[cnt["nstatic"]:cnt["nstatic"] + cnt["npred"] + cnt["nboth"]]      # dr.state_var
            ys = np.asarray(sm.ys, float)
            mean = np.asarray(sm.smoothed0, float)[state]
            V = np.asarray(res.Init_State_uncertainty, float)[np.ix_(state, state)]
            V = 0.5 * (V + V.T)
            if _rl.exact():
                U, s, _ = _rl.svd_full(V)
            else:
                U, s, _ = np.linalg.svd(V)
            keep = np.flatnonzero(np.asarray(s, float) > float(o["kalman_tol"]))
            root = U[:, keep] * np.sqrt(np.asarray(s, float)[keep])[None, :]

            def draw():
                return root @ np.asarray(self.rng.randn(keep.size), float).ravel() + mean

            def from_state(x, values_without_steady_state=False):
                dev = -ys.copy()           # M_local.endo_initial_state.values is zero but for the states
                dev[state] = x - ys[state] if values_without_steady_state else x
                return run(_occbin_initial_state=dev, lik_init=2, Harvey_scale_factor=0.0)

            x = draw() if keep.size else mean
            niter, failed = 0, True
            while failed and niter < 10:
                niter += 1
                r2 = from_state(x)
                flag = r2.occbin.error_flag
                if flag:
                    if keep.size and niter == 1:      # "first check if smoother mean works": if it does, draw again (the else below)
                        # (the draws add the steady state of the states, Dynare's retry from the mean does not)
                        without = bool(np.any(ys[state] != 0)) and dynare_bug("occbin-mean-retry-without-steady-state", getattr(self.model, "_replicate_dynare_bugs", False), self.model)
                        r2 = from_state(mean, without)
                        flag = r2.occbin.error_flag
                    if flag and niter in (1, 10):
                        r2 = run()
                        flag = r2.occbin.error_flag
                    else:                             # also when the retry from the mean has just worked
                        x = draw() if keep.size else mean
                        flag = 1
                failed = bool(flag)
            res = r2
            sm = res.occbin
        if sm.error_flag != 0:
            from .dynare_errors import get_error_message
            print("\nprior_posterior_statistics: One of the draws failed with the error:\n"
                  f"{get_error_message([sm.error_flag, 0, 0, 0], self._error_options(), list(self.model.param_names))}")
            return None
        return res

    def _store_occbin_regimes(self, smoothers, mcs):
        """pm3.m for ``_occbin_regime`` and ``_occbin_realtime_regime``: per period, the duration and the start of the binding
        regime over the draws.  With two constraints pm3.m's third column (duration2) is computed as a start (``j==1`` picks the
        duration, any other column the start): registered bug occbin-posterior-duration2.  For a draw whose regimes cycle
        (warning_flag 321) the smoother steps back to the regimes its smoothed shocks and variables belong to; Dynare's posterior
        loop skips that step and stores the last ones tried: registered bug occbin-posterior-periodic-regimes."""
        R = _R()
        k = smoothers[0].occbin_model.k
        gend = smoothers[0].nobs
        names = ["duration", "start"] if k == 1 else ["duration1", "start1", "duration2", "start2"]

        def stored(entry):                  # what the bands are built from: per constraint, the first binding period and the end
            return [(next((st[i] for i, v in enumerate(reg) if v == 1), None), st[-1]) for reg, st in entry]

        for field, attr in (("Occbin_Regime", "regime_history"), ("Occbin_Realtime_Regime", "realtime_regime_history")):
            if any(not len(getattr(r.occbin, attr)) for r in smoothers):          # the ensemble smoother has no real-time regimes
                continue
            X = np.zeros((len(smoothers), gend, len(names)))
            for b, r in enumerate(smoothers):
                hist = getattr(r.occbin, attr)
                if attr == "regime_history" and r.occbin.warning_flag == 321:
                    # prior_posterior_statistics_core.m calls DSGE_smoother without dataset_, so the step back to the regimes of
                    # the iteration before (which r.occbin.regime_history holds) is skipped and the last ones tried are stored
                    last = r.occbin.regime_history_iter[-1]
                    if any(stored(last[t]) != stored(hist[t]) for t in range(gend)) and dynare_bug(
                            "occbin-posterior-periodic-regimes", getattr(self.model, "_replicate_dynare_bugs", False), self.model):
                        hist = last
                for t in range(gend):
                    for j in range(len(names)):
                        reg, start = hist[t][j // 2]
                        on = [i for i, v in enumerate(reg) if v == 1]
                        first = start[on[0]] - 1 if on else 0
                        if names[j].startswith("start"):
                            X[b, t, j] = first
                            continue
                        X[b, t, j] = start[-1] - 1
                        if j == 2 and first != X[b, t, j] and dynare_bug(
                                "occbin-posterior-duration2", getattr(self.model, "_replicate_dynare_bugs", False), self.model):
                            X[b, t, j] = first
            s = self._pm3_struct(f"Smoother.{field}", X, names, list(range(len(names))), mcs, None)
            s.pop("density", None)
            self.set_oo("Smoother", R.struct_set(self.oo_["Smoother"], field, s))
            self.fig_pm3(field, s, names)

    def _posterior_draw_smoother(self, smooth, est, theta, qz_local, loaded=None, occbin=None):
        """One draw of prior_posterior_statistics_core.m's smoother (lines 229-239 and 338): compute_decision_rules with
        opts_local; on info 3 or 4 opts_local.qz_criterium becomes 1 + (qz_criterium - 1) * 10 (kept for the later draws) and the
        rules are computed again; a remaining failure prints the draw's message and DsgeSmoother's print_info stops the run.
        Dynare's second compute_decision_rules call passes oo_ for dr and no steady state, so under Octave it stops with
        "'endo_steady_state' undefined" (registered bug posterior-draw-qz-retry, reproduced with replicate_dynare_bugs).  ``loaded``: a dict that keeps the data file's
        contents from one draw of a loop to the next."""
        from .dynare_bugs import dynare_bug
        from .dynare_errors import get_error_message, info_from_exception
        R = _R()
        m = self.model
        kw = dict(smoother_redux=bool(self.opt_flag("smoother_redux")), _loaded=loaded, **self._dsge_var_smoother_sample(est))

        if occbin is not None:
            kw["occbin"] = occbin

        def plain(**more):
            return smooth(m, estimation=est, theta=theta, qz_criterium=qz_local[0], **{**kw, **more})

        def run():
            return plain() if occbin is None else self._posterior_occbin_draw(plain, est)
        try:
            return run()
        except _BlanchardKahnError as exc:
            info = info_from_exception(exc)
            if not info or int(info[0]) not in (3, 4):
                raise
            if dynare_bug("posterior-draw-qz-retry", getattr(m, "_replicate_dynare_bugs", False), m):
                msg = "'endo_steady_state' undefined"
                raise R.ResultsError(f"estimation: {msg} (prior_posterior_statistics_core.m's retry after info {int(info[0])} at "
                                     "a draw calls compute_decision_rules without the steady state)", matlab_message=msg) from None
            qz_local[0] = 1.0 + (qz_local[0] - 1.0) * 10.0
        try:
            return run()
        except (_BlanchardKahnError, _SteadyStateError) as exc:
            info = info_from_exception(exc)
            if info and info[0]:
                print("\nprior_posterior_statistics: One of the draws failed with the error:\n"
                      f"{get_error_message(info, self._error_options(), list(m.param_names))}")
                print("prior_posterior_statistics: This should not happen. Please contact the developers.")
            raise self._smoother_info_error("estimation", exc) from None

    def _smoother_info_error(self, command, exc):
        """DsgeSmoother.m (line 151) when the model cannot be solved: print_info(info, options_.noprint), then ``return`` before
        its output ``trend_addition`` is set, so under noprint the caller stops on it (Octave 8.4: "'trend_addition' undefined")."""
        if not self.opt_flag("noprint"):
            return self._info_error(command, exc)
        R = _R()
        msg = "'trend_addition' undefined"
        return R.ResultsError(f"{command}: {msg} (DsgeSmoother returns before setting its outputs when the model cannot be solved "
                              f"and noprint is set: {exc})", matlab_message=msg)

    def st_rplot(self, st):
        """``rplot(var_list_)``."""
        self.fig_rplot([str(x) for x in (st.get("symbol_list") or [])])

    def st_occbin_graph(self, st):
        """``occbin.graph(M_, options_, options_occbin_, oo_, var_list_)``."""
        opts = st.get("options") or {}
        ss = opts.get("graph.steady_state", True)             # noconstant sets it to false (deviations from the steady state)
        if isinstance(ss, str):
            ss = ss.strip().lower() not in ("false", "0")
        self.fig_occbin([str(x) for x in (st.get("symbol_list") or [])], bool(ss))

    # ------------------------------------------------------------------ optimal policy
    def st_ramsey_model(self, st):
        """ramsey_model: the preprocessor already wrote the planner's first-order conditions; pydyn.steady_state
        routes such models to the Ramsey steady state."""
        self.model._exec_statement(st)
        self.write_options(st.get("options"))          # RamseyModelStatement::writeOutput (instruments, ...)

    def st_evaluate_planner_objective(self, st):
        from .optimal_policy import _hessian_eq_zero, evaluate_planner_objective, OptimalPolicyError
        R = _R()
        if st.get("options"):
            self._refresh_options(st)          # options_.ramsey.periods / drop are written before the call, and stay
        self.pull()
        if self.opt_flag("ramsey_policy") and _ml.truth(self.oo_["gui"]["ran_perfect_foresight"]):
            return self._planner_objective_perfect_foresight()
        # get_initial_state reads M_.endo_histval as it stands when the statement runs (not the file's last histval block)
        hv = self.M_.get("endo_histval")
        hv = np.asarray(farr(hv), float) if isinstance(hv, np.ndarray) and hv.size else np.zeros(0)
        if hv.ndim == 2 and hv.shape[1] > 1:
            hv = hv[:, -1]
        try:
            with quiet_numerics():
                u0 = None
                es = self.oo_.get("exo_simul")
                if isinstance(es, (int, float, np.number)):      # a 1x1 assignment (one shock, one period)
                    es = np.atleast_2d(float(es))
                if not self.model.det_shocks and isinstance(es, np.ndarray) and es.size:
                    # get_initial_state: u = oo_.exo_simul(1,:)' (the first simulated shock of stoch_simul with periods > 0)
                    u0 = np.asarray(farr(es), float)[0]
                order = int(self.opt("order", 2))
                kw = {}
                D = self.oo_.get("dr")
                if not isinstance(D, Struct) or "ys" not in D:
                    raise OptimalPolicyError("evaluate_planner_objective requires decision rules to have previously been computed "
                                             "(e.g. by stoch_simul or discretionary_policy)")
                if order <= 2 and not self.opt_flag("loglinear"):
                    lq = self.opt_flag("discretionary_policy") or _hessian_eq_zero(self.model)
                    kw = dict(dr=self._stored_rules("evaluate_planner_objective", 1 if lq else order),
                              params=self.model.params.copy())
                if order > 2:
                    # options_.ramsey.periods / drop and the run's random stream (k_order_mean's simulation)
                    dr = self._k_order_dr_for_welfare(order)
                    kw = dict(dr=dr, rng=self.rng, periods=int(self.opt("ramsey.periods", 10000)),
                              drop=int(self.opt("ramsey.drop", 1000)), pruning=self.opt_flag("pruning"))
                pv = evaluate_planner_objective(self.model, order=order, u=u0, histval=hv.ravel(), **kw)
        except (OptimalPolicyError, NotImplementedError, ValueError) as exc:
            raise R.ResultsError(f"evaluate_planner_objective: {exc}") from None
        out = R.rstruct("oo_.planner_objective_value")
        if pv.zero_initial_multiplier is not None:
            c = R.rstruct("oo_.planner_objective_value.conditional")
            c["zero_initial_multiplier"] = _F(float(pv.zero_initial_multiplier))
            c["steady_initial_multiplier"] = _F(float(pv.steady_initial_multiplier))
            out["conditional"] = c
        else:
            out["conditional"] = _F(float(pv.conditional))
        out["unconditional"] = _F(float(pv.unconditional))
        self.set_oo("planner_objective_value", out)
        self.print_welfare(out)

    def _planner_objective_perfect_foresight(self):
        """The deterministic case of evaluate_planner_objective.m: the objective summed along oo_.endo_simul."""
        from types import SimpleNamespace
        from .optimal_policy import evaluate_planner_objective_perfect_foresight, OptimalPolicyError
        R = _R()
        try:
            pv = evaluate_planner_objective_perfect_foresight(
                self.model, SimpleNamespace(endo=np.asarray(farr(self.oo_["endo_simul"]), float).T, params=self.model.params))
        except (OptimalPolicyError, NotImplementedError, ValueError) as exc:
            raise R.ResultsError(f"evaluate_planner_objective: {exc}") from None
        out = R.rstruct("oo_.planner_objective_value")
        out["conditional"], out["unconditional"] = _F(float(pv.conditional)), _F(float(pv.unconditional))
        self.set_oo("planner_objective_value", out)

    def _k_order_dr_for_welfare(self, order):
        """oo_.dr as evaluate_planner_objective reads it at order > 2: the rule of the last stoch_simul (ys, order_var, the folded
        tensors g_0 ... g_k), as a dict."""
        R = _R()
        D = self.oo_.get("dr")
        if not isinstance(D, Struct) or "ys" not in D:
            raise R.ResultsError("evaluate_planner_objective requires decision rules to have previously been computed (e.g. by "
                                 "stoch_simul or discretionary_policy)")
        out = {"ys": np.asarray(farr(D["ys"]), float).ravel(),
               "order_var": np.asarray(farr(D["order_var"]), float).ravel().astype(int) - 1,
               "ghx": np.asarray(farr(D["ghx"]), float), "ghu": np.asarray(farr(D["ghu"]), float), "order": order}
        for i in range(order + 1):
            if f"g_{i}" not in D:
                raise R.ResultsError(f"evaluate_planner_objective: oo_.dr.g_{i} is missing (k_order_welfare and k_order_mean "
                                     "need the k-order rule of the same order)")
            out[f"g_{i}"] = np.asarray(farr(D[f"g_{i}"]), float)
        return out

    def st_ramsey_policy(self, st):
        """ramsey_policy = ramsey_model + stoch_simul + evaluate_planner_objective (the options are stoch_simul's)."""
        self.model._exec_statement(st)
        self.st_stoch_simul(st)
        self.set_oo("steady_state", self.oo_["dr"]["ys"])          # the driver: oo_.steady_state = oo_.dr.ys
        self.st_evaluate_planner_objective({**st, "options": {}})

    def st_osr(self, st):
        """osr: optimal simple rule parameters (pydyn.optimal_policy.osr), then stoch_simul at the optimum."""
        from .optimal_policy import osr, OptimalPolicyError
        R = _R()
        m = self.model
        m._exec_statement(st)
        self._refresh_options(st)
        self.pull()
        self._set_reduction_default("osr")
        algo = self.opt("osr.opt_algo", 4)
        m._osr_options = {"osr.opt_algo": algo if isinstance(algo, str) else int(np.ravel(algo)[0]), "optim_opt": self.opt("optim_opt", ""),
                          **{k: self.opt_flag(k) for k in ("analytic_derivation", "silent_optimizer", "noprint")}}
        kinds = [x["statementName"] for x in m.statements]
        es0 = self.oo_.get("exo_simul")
        if m.det_shocks and "planner_objective" in kinds and kinds.index("planner_objective") < kinds.index("osr") \
                and not (isinstance(es0, np.ndarray) and es0.size):
            # osr.objective -> evaluate_planner_objective -> get_initial_state tests oo_.exo_simul(1,:) before it reads
            # M_.det_shocks, and oo_.exo_simul stays empty until a stoch_simul has run (registered Dynare bug)
            if dynare_bug("planner-objective-det-shocks-empty-exo-simul", getattr(m, "_replicate_dynare_bugs", False), m):
                raise R.ResultsError("evaluate_planner_objective: oo_(1,_): out of bound 0 (dimensions are 0x0)")
        try:
            with quiet_numerics():
                # osr.run: options_.osr.maxit / options_.osr.tolf (deprecated, also when a MATLAB line of the .mod file sets
                # them) become 'MaxIter' / 'TolFun' of optim_opt, written with num2str
                maxit_, tolf_ = self.opt("osr.maxit"), self.opt("osr.tolf")
                maxit_ = None if maxit_ is None else int(float(np.ravel(maxit_)[0]))
                tolf_ = None if tolf_ is None else _num2str_value(float(np.ravel(tolf_)[0]))
                if self._printing():
                    self._say("", "OPTIMAL SIMPLE RULE")
                res = osr(m, order=int(self.opt("order", 1)) if st.get("options", {}).get("order") is not None else None,
                          rng=self.rng, maxit=maxit_, tolf=tolf_)
        except (OptimalPolicyError, NotImplementedError, ValueError) as exc:
            raise R.ResultsError(f"osr: {exc}", matlab_message=getattr(exc, "matlab_message", None)) from None
        self.push()
        o = R.rstruct("oo_.osr")
        o["error_indicator"] = _F(float(res.error_indicator))
        o["objective_function"] = _F(float(res.objective_function))
        p = R.rstruct("oo_.osr.optim_params")
        for k, v in res.optim_params.items():
            p[k] = _F(float(v))
        o["optim_params"] = p
        self.set_oo("osr", o)
        self.refuse("oo_.osr", ["optimization_info"], "optimizer run time and counters")
        self.print_osr(res.optim_params, res.objective_function)
        self.st_stoch_simul(st)
        if self.opt("qz_criterium") is None:
            self.set_options("qz_criterium", _F(1 + 1e-6))      # +osr/run.m sets it in the options_ it returns

    # ------------------------------------------------------------------ posterior statistics of the draws
    def _set_posterior(self, est, mc, mode):
        """Posterior mean (the parameters Dynare sets after the draws); fills oo_.posterior_* and the
        marginal density. Returns the posterior mean vector."""
        from .posterior import posterior_statistics, modified_harmonic_mean
        R = _R()
        smc = hasattr(mc, "log_marginal_density")
        dime = getattr(mc, "dime", None)
        online = getattr(mc, "online", None)
        if smc:         # GetAllPosteriorDraws.m: all the particles (no burn-in), as one chain
            mc_smc, mc = mc, mc.as_mcmc()
        stats = posterior_statistics(mc, est, drop=0.0 if smc or dime is not None or online is not None
                                     else est.options.get("mh_drop"))
        self._posterior_stats = stats
        for field, vals in (("posterior_mean", stats.mean), ("posterior_hpdinf", stats.hpd_inf),
                            ("posterior_hpdsup", stats.hpd_sup), ("posterior_median", stats.median),
                            ("posterior_variance", stats.variance), ("posterior_std", stats.std)):
            self._add_oo(field, self._param_tree(est, vals, "oo_." + field))
        dec = self._param_tree(est, [0.0] * len(est.names), "oo_.posterior_deciles")
        den = self._param_tree(est, [0.0] * len(est.names), "oo_.posterior_density")
        for j, name in enumerate(est.names):
            self._put_param(dec, name, R.col(stats.deciles[j]))
            self._put_param(den, name, R.mat(np.asarray(stats.density[j], float)))
        self._add_oo("posterior_deciles", dec)
        self._add_oo("posterior_density", den)
        if dime is not None:            # no marginal density; the mode is the best point of all iterations
            self._set_dime_mode(est, dime)
            return np.asarray(stats.mean, float)
        if online is not None:          # no marginal density, no mode
            self._pending_table = (est, stats)       # printed after mcmc_diagnostics, as Dynare
            return np.asarray(stats.mean, float)
        md = self.oo_.get("MarginalDensity")
        new = R.rstruct("oo_.MarginalDensity")
        if isinstance(md, Struct):
            new.update(md)
        md = new
        if smc:         # dynare_estimation_1.m: oo_.MarginalDensity.hssmc / .dsmh; marginal_density.m is not called
            md[mc_smc.method] = _F(float(mc_smc.log_marginal_density))
            self.set_oo("MarginalDensity", md)
            self._pending_table = (est, stats)       # printed after mcmc_diagnostics, as Dynare
            return np.asarray(stats.mean, float)
        try:
            tol = _opt.matlab_option(self.model, "marginal_data_density.harmonic_mean.tolerance", default=0.01)
            weighting = modified_harmonic_mean(mc, drop=est.options.get("mh_drop"), tolerance=float(np.asarray(tol).ravel()[0]))
            mhm, moments = float(weighting.value), (weighting.mean, weighting.covariance)
        except np.linalg.LinAlgError:
            from .posterior import pooled_draws, _recursive_moments
            moments = _recursive_moments(pooled_draws(mc, est.options.get("mh_drop")))
            mhm = np.inf                      # a singular covariance of the draws (a very short chain): Octave's inv gives Inf
        md["ModifiedHarmonicMean"] = _F(mhm)
        self.set_oo("MarginalDensity", md)
        from .gsa_rmse import store_posterior_mean
        store_posterior_mean(self, est, *moments)
        self._pending_table = (est, stats)       # printed after mcmc_diagnostics, as Dynare
        return np.asarray(stats.mean, float)

    def _set_metropolis_smc(self, mc):
        """oo_.posterior.metropolis.{mean, Variance} of an SMC sampler (GetPosteriorMeanVariance.m): the mean and the
        covariance of the final particles, both divided by their number."""
        R = _R()
        P = np.asarray(mc.particles, float).T
        n = P.shape[1]
        mean = P.sum(axis=1) / n
        dm = P - mean[:, None]
        post = self.oo_.get("posterior")
        met = R.rstruct("oo_.posterior.metropolis")
        met["mean"] = R.col(mean)
        met["Variance"] = R.mat(dm @ dm.T / n)
        new = R.rstruct("oo_.posterior")
        if isinstance(post, Struct):
            new.update(post)
        post = new
        post["metropolis"] = met
        self.set_oo("posterior", post)

    def _mc_drop(self, mc):
        """The share of each chain Dynare discards: none of a DIME run's kept draws or of an SMC sampler's particles."""
        if (getattr(mc, "dime", None) is not None or getattr(mc, "online", None) is not None
                or hasattr(mc, "log_marginal_density")):
            return 0.0
        return float(self.opt("mh_drop", 0.5))

    def _set_dime_mode(self, est, res):
        """dynare_estimation_1.m for isdime: oo_.lprob (trace_plot_dime.m, unless nodiagnostic) and the mode of
        compute_posterior_covariance_matrix.m: the point with the highest kernel of all iterations."""
        R = _R()
        if not self.opt_flag("nodiagnostic"):
            self.set_oo("lprob", R.mat(res.lprobs[res.first:]))           # trace_plot_dime.m returns the kept rows
            self.fig_dime_trace(res)
        lp = res.lprobs.ravel(order="F")
        k = int(np.nanargmax(lp))
        niter = res.lprobs.shape[0]
        mode = res.chains[k % niter, k // niter]
        npar = res.chains.shape[2]
        self._add_oo("posterior_mode", self._param_tree(est, mode, "oo_.posterior_mode"))
        self._add_oo("posterior_std_at_mode", self._param_tree(est, np.full(npar, np.nan), "oo_.posterior_std_at_mode"))
        allc = res.chains.reshape(-1, npar, order="F")
        from . import reflapack as _rl
        from .dime import _mean_cov
        cov = _mean_cov(allc)[1]
        names = np.array(list(est.names), dtype=object).reshape(-1, 1)
        self.gfx.write_mat(f"{self.dname_dir().name}/Output/{self.name}_mh_mode",
                           {"xparam1": mode.reshape(-1, 1), "hh": _rl.inv(cov) if _rl.exact() else np.linalg.inv(cov), "fval": float(lp[k]),
                            "parameter_names": names})

    def _smc_mode_only(self, est, mc, old_dr, mc_):
        """``dynare_estimation_1.m``, ``smc_posterior_mode_estimation``: ``compute_posterior_covariance_matrix`` on the particles
        (hssmc) or on all iterations of the chains (dime_mcmc), the point with the highest kernel and the standard deviations into
        ``oo_.posterior_mode`` and ``posterior_std_at_mode``; the function returns there.  With ``dsmh`` and ``online`` it looks for
        Metropolis-Hastings files, which these samplers do not write, and stops."""
        R = _R()
        method = est.options["posterior_sampling_method"]
        if method not in ("hssmc", "dime_mcmc"):
            msg = f"Estimation::load_mh_file: I cannot find any mh-history file in {self.name}/metropolis!"
            raise R.ResultsError(f"estimation: smc_posterior_mode_estimation with {method}: {msg} (Dynare 7.2 stops here)",
                                 matlab_message=msg)
        if method == "hssmc":
            P = np.asarray(mc.particles, float)
            k = int(np.argmax(np.asarray(mc.log_posterior, float)))
            mode, dm = P[k], P - P.sum(axis=0) / len(P)
            std = np.sqrt(np.diag(dm.T @ dm) / len(P))
        else:
            res = mc.dime
            npar = res.chains.shape[2]
            k = int(np.nanargmax(res.lprobs.ravel(order="F")))
            niter = res.lprobs.shape[0]
            mode = res.chains[k % niter, k // niter]
            std = np.sqrt(np.diag(np.atleast_2d(np.cov(res.chains.reshape(-1, npar, order="F"), rowvar=False))))
        self._add_oo("posterior_mode", self._param_tree(est, mode, "oo_.posterior_mode"))
        self._add_oo("posterior_std_at_mode", self._param_tree(est, std, "oo_.posterior_std_at_mode"))
        if method == "hssmc":
            md = R.rstruct("oo_.MarginalDensity")
            md["hssmc"] = _F(float(mc.log_marginal_density))
            self.set_oo("MarginalDensity", md)
        try:                                               # set_state_space.m: oo_.dr.order_var, inv_order_var
            self._solve_dr_at_current()
        except _BlanchardKahnError:
            pass
        self._partial_dr(old_dr)
        self.set_oo("gui", R.struct_set(self.oo_["gui"], "ran_estimation", np.bool_(True)))
        self._est_ctx = {"est": est, "mode": None, "mc": mc, "theta": np.asarray(mode, float)}
        self._install_dataset_objects()

    def _set_metropolis_dime(self, est, mc):
        """GetPosteriorMeanVariance.m for isdime.  It divides by size(chains,1), which is the number of parameters after its
        transpose, not the number of draws (dime-posterior-mean-divisor)."""
        R = _R()
        P = mc.dime.kept().T
        n = P.shape[1]
        if P.shape[0] != n and dynare_bug("dime-posterior-mean-divisor",
                                          getattr(self.model, "_replicate_dynare_bugs", False), self.model):
            n = P.shape[0]
        mean = np.add.accumulate(P, axis=1)[:, -1] / n
        dm = P - mean[:, None]
        post = self.oo_.get("posterior")
        new = R.rstruct("oo_.posterior")
        if isinstance(post, Struct):
            new.update(post)
        met = R.rstruct("oo_.posterior.metropolis")
        met["mean"] = R.col(mean)
        met["Variance"] = R.mat(dm @ dm.T / n)
        new["metropolis"] = met
        self.set_oo("posterior", new)

    def _save_online(self, res):
        """``<dname>/online/parameters_particles-<t>.mat`` and ``parameters_particles_final.mat``."""
        folder = f"{self.dname_dir().name}/online"
        for t, x in enumerate(res.history):
            self.gfx.write_mat(f"{folder}/parameters_particles-{t + 1}", {"xparam": x})
        self.gfx.write_mat(f"{folder}/parameters_particles_final", {"param": res.particles.T})

    def _dime_subsample(self, mc, B):
        """get_posterior_subsample.m for isdime: ``ceil(rand(B,1)*draws)``, with replacement."""
        res = mc.dime
        kept = res.kept()
        idx = np.ceil(self.rng.u.uniforms(B) * len(kept)).astype(int) - 1
        # posterior.lprobs(DrawNumbers): an index into all iterations, while DrawNumbers counts the kept ones
        lp = res.lprobs[res.first:].ravel(order="F")[idx]
        theirs = res.lprobs.ravel(order="F")[idx]
        if not np.array_equal(lp, theirs) and dynare_bug("dime-logpost-index",
                                                         getattr(self.model, "_replicate_dynare_bugs", False), self.model):
            lp = theirs
        self._subsample_logpost = np.array(lp, float)
        return np.array(kept[idx], float)

    # ------------------------------------------------------------------ mode_compute = a user function
    _OBJ = "__pydyn_objective__"

    def _user_minimizer(self, est, name):
        """``mode_compute=name``: ``dynare_minimize_objective.m`` (``otherwise`` branch) needs ``exist(name,'file')`` and calls
        ``[x, fval, exitflag, output] = feval(name, objective_function, start_par_value)``. The function is an interpreted m-file of
        the .mod folder (the sandbox runs no native code); the objective is a handle that gives ``[fval, info, exit_flag]`` as
        ``dsge_likelihood`` does, and ``csminwel1`` (Dynare's m-file) is available to it (:meth:`fn_csminwel1`)."""
        R = _R()
        I = self.I
        sc = I.scope_stack[-1]
        if not re.fullmatch(r"[A-Za-z_]\w*", name) or not (name in sc.funcs or name in I.dir_files()):
            raise R.ResultsError("No minimizer with the provided name detected.", matlab_message="No minimizer with the provided name detected.")

        def run(objective, x0):
            self._user_est = (est, objective)
            h = _ml.Handle(I, name=self._OBJ, files=sc.funcs)
            try:
                r = I.call(name, [h, np.asarray(x0, float).reshape(-1, 1)], 4, sc)
            finally:
                self._user_est = None
            if len(r) < 3:
                raise R.ResultsError(f"{name}: the minimiser must return [x, fval, exitflag, output]")
            out = r[3] if len(r) > 3 else {}
            info = {}
            if isinstance(out, dict):
                for k in ("iterations", "funcCount", "message"):
                    if k in out:
                        v = out[k]
                        info[k] = v if isinstance(v, str) else (float(np.ravel(v)[0]) if np.size(v) else None)
            return np.asarray(r[0], float).ravel(), float(np.ravel(r[1])[0]), float(np.ravel(r[2])[0]), info
        return run

    def fn___pydyn_objective__(self, args, nargout):
        """The objective handle given to a user minimiser: ``[fval, info, exit_flag] = objective(x)`` (info(1) the error code,
        info(4) the penalty, as ``dsge_likelihood.m``)."""
        est, objective = self._user_est
        fv, code, pen = objective(np.asarray(args[0], float).ravel())[:3]
        info = np.zeros((1, 4)); info[0, 0] = code; info[0, 3] = pen if code else 0.0
        return [_F(float(fv) if not code else np.inf), info, _F(0.0 if code else 1.0)]

    def fn_csminwel1(self, args, nargout):
        """``[fh,xh,gh,H,itct,fcount,retcodeh,message] = csminwel1(fcn,x0,H0,grad,crit,nit,method,epsilon,Verbose,Save_files,
        varargin)``: Dynare's csminwel (pydyn.estimation.csminwel) on the objective handle, with the Octave stream of the run for
        the Cliff branch. Extra arguments (the data and structures dsge_likelihood takes) play no role here."""
        from .estimation import csminwel
        R = _R()
        if len(args) < 10:
            raise R.ResultsError("csminwel1: called with too few inputs")
        fcn, x0, H0, grad, crit, nit, method, epsilon = args[:8]
        I = self.I
        if not isinstance(fcn, _ml.Handle):
            raise R.ResultsError("csminwel1: pydyn takes a function handle as the objective")
        if np.size(grad):
            raise R.ResultsError("csminwel1: an analytic gradient (grad=1) is only available through estimation(mode_compute=4, "
                                 "analytic_derivation)")
        if fcn.name == self._OBJ and getattr(self, "_user_est", None):
            objective = self._user_est[1]
            fun = lambda x: tuple(objective(x))[:3]                                    # noqa: E731
        else:
            def fun(x):
                r = I.call_handle(fcn, [np.asarray(x, float).reshape(-1, 1)], 3)
                info = np.ravel(np.asarray(r[1], float))
                return float(np.ravel(r[0])[0]), int(info[0]), float(info[3]) if info.size > 3 else 0.0
        x0 = np.asarray(x0, float).ravel()
        H = np.asarray(H0, float) if np.size(H0) else None
        rng = self.rng
        res = csminwel(fun, x0, H0=H, crit=float(np.ravel(crit)[0]), nit=int(np.ravel(nit)[0]), method=int(np.ravel(method)[0]),
                       epsilon=float(np.ravel(epsilon)[0]), rand=lambda n_: rng.rand((n_, 1)).ravel(),
                       replicate_dynare_bugs=bool(getattr(self.model, "_replicate_dynare_bugs", False)))
        return [_F(float(res["f"])), np.asarray(res["x"], float).reshape(-1, 1), np.asarray(res["g"], float).reshape(-1, 1),
                np.asarray(res["H"], float), _F(float(res["iterations"])), _F(float(res["fcount"])), _F(float(res["retcode"])),
                res["message"]]

    def _set_mh_mode(self, est, mc):
        """``marginal_density.m`` after a slice chain, or without a mode: ``oo_.posterior_mode`` is the draw with the highest kernel
        value (``compute_mh_covariance_matrix.m``: file after file, chain after chain, the first maximum of a file; files start at
        the one holding the first kept draw), ``oo_.posterior_std_at_mode`` is NaN (``fill_mh_mode.m``)."""
        R = _R()
        d = np.asarray(mc.draws, float)
        lp = np.asarray(mc.log_posterior, float)
        nb, T, npar = d.shape
        drop = float(self.opt("mh_drop", 0.5))
        max_runs = int(np.ceil(float(self.opt("MaxNumberOfBytes", 1e8)) / (npar + 2) / 8))
        first_file = int(np.floor(drop * T) // max_runs)             # 0-based file holding the first kept draw
        best, mode = -np.inf, np.full(npar, np.nan)
        for b in range(nb):
            for j in range(first_file, int(np.ceil(T / max_runs))):
                seg = lp[b, j * max_runs:min((j + 1) * max_runs, T)]
                k = int(np.argmax(seg))
                if seg[k] > best:
                    best, mode = seg[k], d[b, j * max_runs + k]
        self._add_oo("posterior_mode", self._param_tree(est, mode, "oo_.posterior_mode"))
        self._add_oo("posterior_std_at_mode", self._param_tree(est, np.full(npar, np.nan), "oo_.posterior_std_at_mode"))

    def _set_metropolis(self, est, mc):
        """oo_.posterior.metropolis.{mean, Variance} as GetPosteriorMeanVariance.m computes them: chain after chain and
        file after file (``ceil(MaxNumberOfBytes/(npar+2)/8)`` draws per file), recursively, the demeaned products
        divided by the number of kept draws (not N - 1) and the mean of the first file's kept draws fixed by
        ``ceil(mh_drop*draws - draws already seen + 1)``.  Dynare demeans every part with the mean of the parts so far; the variance
        is taken around the mean of all kept draws unless its bugs are reproduced (``mh-posterior-variance-parts``)."""
        R = _R()
        d = np.asarray(mc.draws, float)
        nb, T, npar = d.shape
        drop = float(self.opt("mh_drop", 0.5))
        max_runs = int(np.ceil(float(self.opt("MaxNumberOfBytes", 1e8)) / (npar + 2) / 8))
        rep = bool(getattr(self.model, "_replicate_dynare_bugs", False))
        # Dynare starts from the scalar mean 0: with replicate_dynare_bugs the mean stays a scalar while every kept file part is one draw
        mean, var, kept_n = None, np.zeros((npar, npar)), 0
        parts = []
        thr = drop * T
        for i in range(nb):
            seen = 0
            for j in range(int(np.ceil(T / max_runs))):
                x2 = d[i, j * max_runs:min((j + 1) * max_runs, T)]
                nf = x2.shape[0]
                if seen + nf <= thr:
                    seen += nf
                    continue
                if seen < thr:
                    x2 = x2[int(np.ceil(thr - seen + 1)) - 1:]
                k = x2.shape[0]
                # GetPosteriorMeanVariance.m: ``sum(x2)'`` of a file whose kept part is one draw is the sum over the parameters (a
                # scalar), which Dynare adds to every element of the mean; replicate_dynare_bugs keeps it
                one = k == 1 and dynare_bug("mh-posterior-mean-variance", rep, self.model)
                if mean is None:
                    mean = 0.0 if one else np.zeros(npar)
                mean = (kept_n * mean + (x2.sum() if one else x2.sum(axis=0))) / (kept_n + k)
                dm = x2 - mean
                var = (kept_n * var + dm.T @ dm) / (kept_n + k)
                seen += nf
                kept_n += k
                parts.append(x2)
        if len(parts) > 1 and not dynare_bug("mh-posterior-variance-parts", rep, self.model):
            dm = np.concatenate(parts) - mean
            var = dm.T @ dm / kept_n
        if mean is None:                  # no kept part at all: Dynare's scalar 0 (replicate_dynare_bugs) or the zero vector
            mean = 0.0 if rep else np.zeros(npar)
        post = self.oo_.get("posterior")
        met = R.rstruct("oo_.posterior.metropolis")
        met["mean"] = R.col(mean)
        met["Variance"] = R.mat(var)
        new = R.rstruct("oo_.posterior")
        if isinstance(post, Struct):
            new.update(post)
        post = new
        post["metropolis"] = met
        self.set_oo("posterior", post)

    # ------------------------------------------------------------------ functional forms
    def fn_perfect_foresight_problem(self, args, nargout):
        """``res = perfect_foresight_problem(y, y0, yT, exogenousvariables, params, steadystate, periods, M_, options_)``: the
        residuals of the stacked perfect-foresight problem (Dynare's mex of that name; the model is the one being run, whose
        dynamic equations it evaluates with the given parameters and steady state). The Jacobian output is not provided."""
        from .perfect_foresight import _Stacked
        R = _R()
        if len(args) != 9:
            raise Unsupported("perfect_foresight_problem(y, y0, yT, exogenousvariables, params, steadystate, periods, M_, "
                              "options_) needs its nine arguments", "results")
        if nargout > 1:
            raise Unsupported("perfect_foresight_problem: the Jacobian output is not provided by pydyn", "results")
        y, y0, yT, X, params, ss, periods = (np.asarray(farr(a), float) for a in args[:7])
        m = self.model
        lag, lead = int(m.info["maximum_lag"]), int(m.info["maximum_lead"])
        if lag > 1 or lead > 1:
            raise Unsupported("perfect_foresight_problem: models with more than one lag or lead", "results")
        n, T = m.n_endo, int(periods.ravel()[0])
        y, y0, yT = y.ravel(order="F"), y0.ravel(), yT.ravel()
        X = np.atleast_2d(X)
        if y.size != n * T or y0.size != n or yT.size != n or X.shape[0] < T + lag + lead:
            raise Unsupported("perfect_foresight_problem: the sizes of y, y0, yT or the exogenous variables do not match the "
                              "model and periods", "results")
        res, _ = _Stacked(m, params.ravel(), ss.ravel())(y.reshape(T, n), y0, yT, X[lag:lag + T], jac=False)
        return [R.col(res)]

    def fn_mult_elimination(self, args, nargout):
        """``dr = mult_elimination(varlist, M_, options_, oo_)`` (optimal_policy/mult_elimination.m): the decision rule of the
        Ramsey problem with the Lagrange multipliers eliminated, added to oo_.dr as M1..M4 (a table of them is displayed by
        Dynare, which pydyn does not print)."""
        from scipy import linalg as sla
        R = _R()
        if len(args) != 4 or not all(isinstance(a, Struct) for a in args[1:]):
            raise Unsupported("mult_elimination(varlist, M_, options_, oo_) needs a variable list and the three structs", "results")
        _, M, o, oo = args
        dr = oo["dr"].clone() if isinstance(oo["dr"], Struct) else oo["dr"]
        nst, nsp = int(R.py_value(M["nstatic"])), int(R.py_value(M["nspred"]))
        ov = np.asarray(farr(dr["order_var"]), float).ravel().astype(int) - 1
        names = [str(x) for x in M["endo_names"].items] if isinstance(M["endo_names"], Cell) else None
        if names is None:
            raise Unsupported("mult_elimination: M_.endo_names is not a cell array", "results")
        sp = ov[nst:nst + nsp]
        il = np.array([i for i, k in enumerate(sp) if names[k].startswith("MULT_")], int)
        nil = np.array([i for i in range(nsp) if i not in set(il)], int)
        m_nbr, nm_nbr = len(il), len(nil)
        ghx, ghu = np.asarray(farr(dr["ghx"]), float), np.asarray(farr(dr["ghu"]), float)
        rows = np.arange(nst, nst + nsp)
        AA1, AA2 = ghx[:, nil], ghx[:, il]
        A1, A2, B = ghx[np.ix_(rows, nil)], ghx[np.ix_(rows, il)], ghu[rows, :]
        A11, A21, A12, A22 = A1[nil, :], A1[il, :], A2[nil, :], A2[il, :]
        B1, B2 = B[nil, :], B[il, :]
        Q1, R1 = sla.qr(np.vstack([A12, A22]), mode="full")
        n1 = int(np.sum(np.abs(np.diag(R1)) > 1e-8))
        Q1_12, Q1_22 = Q1[:nm_nbr, n1:], Q1[nm_nbr:nm_nbr + m_nbr, n1:]
        Q2, R2, perm = sla.qr(Q1_22.T, mode="full", pivoting=True)
        E2 = np.zeros((m_nbr, m_nbr))
        E2[perm, np.arange(len(perm))] = 1.0
        n2 = int(np.sum(np.abs(np.diag(R2)) > 1e-8))
        R2_1 = np.linalg.inv(R2[:n2, :n2])
        Qn = Q2[:, :n2].T
        QQ = np.hstack([Q1_12.T, Q1_22.T])
        M1 = AA1 - AA2 @ E2 @ np.vstack([R2_1 @ Qn @ Q1_12.T, np.zeros((m_nbr - n2, nm_nbr))])
        M2 = AA2 @ E2 @ np.vstack([R2_1 @ Qn @ QQ @ np.vstack([A11, A21]), np.zeros((m_nbr - n2, len(nil)))])
        M4 = AA2 @ E2 @ np.vstack([R2_1 @ Qn @ QQ @ np.vstack([B1, B2]), np.zeros((m_nbr - n2, B.shape[1]))])
        dr["M1"], dr["M2"], dr["M3"], dr["M4"] = R.mat(M1), R.mat(M2), R.mat(ghu), R.mat(M4)
        return [dr]

    def fn_compute_Pinf_Pstar(self, args, nargout):
        """[Pstar, Pinf] = compute_Pinf_Pstar(mf, T, R, Q, qz_criterium[, restrict_columns]) (estimation/compute_Pinf_Pstar.m)."""
        from . import kalman
        R = _R()
        if len(args) not in (5, 6):
            raise MatlabError("Invalid call to compute_Pinf_Pstar")
        mf = np.asarray(farr(args[0]), float).ravel().astype(int) - 1
        rc = None if len(args) == 5 else np.asarray(farr(args[5]), float).ravel().astype(int) - 1
        Pstar, Pinf = kalman.compute_Pinf_Pstar(mf, np.asarray(farr(args[1]), float), np.asarray(farr(args[2]), float),
                                                np.asarray(farr(args[3]), float), float(farr(args[4]).ravel()[0]), rc)
        return [R.mat(Pstar), R.mat(Pinf)][:max(nargout, 1)]

    def fn_dynare_resolve(self, args, nargout):
        """[A, B, ys, info, dr, params] = dynare_resolve(M_, options_, dr, ys, exo_ss, exo_det_ss) (the 6-argument form):
        compute_decision_rules (resol: the first-order part; a rule asked at a higher order comes back without the higher-order
        fields, which a later read of them refuses) and kalman_transition_matrix(dr, 1:endo_nbr, [nstatic+(1:nspred),
        endo_nbr+(1:size(ghx,2)-nspred)])."""
        R = _R()
        if len(args) != 6 or not all(isinstance(a, Struct) for a in args[:3]):
            raise Unsupported("dynare_resolve: only the form dynare_resolve(M_, options_, dr, ys, exo_ss, exo_det_ss) is supported",
                              "results")
        dr, info, params = self.fn_resol(
            [_F(0.0), args[0], args[1], args[2], args[3], args[4], args[5]], 3, first_order_only=True)
        if float(farr(info).ravel()[0]) > 0:
            e = np.zeros((0, 0))
            return [e, e, e, info, dr, params][:max(nargout, 1)]
        M = args[0]
        n, nst, nsp = int(R.py_value(M["endo_nbr"])), int(R.py_value(M["nstatic"])), int(R.py_value(M["nspred"]))
        ghx, ghu = np.asarray(farr(dr["ghx"]), float), np.asarray(farr(dr["ghu"]), float)
        ic = np.array(list(range(nst, nst + nsp)) + list(range(n, n + ghx.shape[1] - nsp)), int)
        A = np.zeros((n, n))
        A[:, ic] = ghx
        return [R.mat(A), R.mat(ghu), R.col(np.asarray(farr(dr["ys"]), float).ravel(order="F")), info, dr, params][:max(nargout, 1)]

    def fn_resol(self, args, nargout, first_order_only=False):
        """[dr, info, params] = resol(check_flag, M_, options_, dr, ys, exo_steady_state, exo_det_steady_state): the rules at the
        structs passed; a failure is returned as Dynare's info code."""
        from .dynare_errors import info_vector
        from .optimal_policy import _hessian_eq_zero
        from .perturbation import LoglinearError, first_order
        R = _R()
        if len(args) < 6 or not isinstance(args[1], Struct) or not isinstance(args[2], Struct):
            raise Unsupported("resol: unsupported argument list", "results")
        if not isinstance(args[3], Struct) or "order_var" not in args[3]:          # the driver has not called set_state_space
            raise MatlabError("invalid use of a N_-D array in indexed assignment" if not isinstance(args[3], Struct)
                              else "structure has no member 'order_var'")
        m = self.model
        with self._with_structs(M_=args[1], options_=args[2]):
            order = 1 if first_order_only or self.opt_flag("linear") else int(self.opt("order", 2))
            if order != 1 and (m.max_deriv_order < 2 or _hessian_eq_zero(m)):
                order = 1
            oo = self.oo_
            for k, v in (("steady_state", args[4]), ("exo_steady_state", args[5])):
                if np.size(farr(v)):
                    oo = R.struct_set(oo, k, v)
            self.set_global("oo_", oo)
            self.pull()
            p0 = m.params.copy()
            if truth(args[0]):                              # check_flag (task) 1: check.m's solution
                try:
                    with quiet_numerics():
                        sol = first_order(m, qz_criterium=self._qz(), aim=False)
                    dr, exc, p = self._make_dr(sol, sol.as_dr(), 1, self._qz(), ys=sol.steady_state), None, sol.params
                except (_BlanchardKahnError, _SteadyStateError, LoglinearError) as e_:
                    dr, exc, p = self._failed_dr(e_, self._qz()), e_, None
                    if (getattr(e_, "info", None) or (0,))[0] == 5:              # the rank is not an error of task 1
                        dr["full_rank"] = _F(0.0)
                        exc = None
            else:
                try:
                    dr, _, sol, exc = self._resol(order)
                except R.ResultsError as e_:
                    if e_.matlab_message is None:
                        raise
                    raise MatlabError(e_.matlab_message) from None
                p = None if exc is not None else sol.params
            self._keep_dr_fields(args[3], dr)
        info = (0.0,) if exc is None else info_vector(exc)
        if info is None:
            raise MatlabError(str(exc))
        if p is None:
            part = getattr(exc, "partial", None)
            p = part.get("params") if isinstance(part, dict) else getattr(exc, "params", None)
        return [dr, R.row(info), R.col(p0 if p is None else np.asarray(p, float))][:max(nargout, 1)]
