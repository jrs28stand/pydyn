# This file is part of pydyn. It follows the OccBin branches of matlab/estimation/dsge_likelihood.m,
# matlab/+occbin/IVF_posterior.m, matlab/estimation/dynare_estimation_init.m and
# matlab/estimation/initial_estimation_checks.m from Dynare 7.2 (Copyright (C) Dynare Team,
# GPL-3.0-or-later), modified in 2026.
# Released under the GNU General Public License, version 3 or later; see LICENSE. No warranty.
"""Estimation of models with occasionally binding constraints (OccBin), after Dynare 7.2.

:class:`OccbinEstimation` is :class:`pydyn.estimation.Estimation` (data, priors, bounds, parameter
mapping, posterior mode, Hessian, Laplace approximation, Metropolis-Hastings) with the likelihood
replaced by the piecewise Kalman filter (Dynare's default for a model with ``occbin_constraints``)
or by the inversion filter (``occbin_setup(likelihood_inversion_filter)``).
"""
from __future__ import annotations

import contextlib
import functools
import os
import tempfile
import warnings
import weakref

import numpy as np

from . import kalman
from . import reflapack as _rl
from . import obc_options as _op
from . import occbin_filter as _of
from . import occbin_ppf as _ppf
from .dynare_bugs import dynare_bug
from .estimation import Estimation, EstimationError, _DEFAULTS, _Rejected, note_unused_lik_init
from .occbin import OBC_SELECTIONS, Occbin, OccbinError, canonical_obc
from .perturbation import BlanchardKahnError
from .steady import SteadyStateError


_LOGLINEAR_REFUSAL = (
    "loglinear is not supported with OccBin: Dynare 7.2 accepts it but gives incoherent results. +occbin builds the regime "
                    "matrices from the level-model Jacobians evaluated at endo_steady_state (get_deriv.m), which under loglinear is the "
                    "LOGGED steady state, while the base-regime rule oo_.dr is log-linearised. Octave 8.4 run, Dynare 7.2, borrcon model "
                    "with stoch_simul(loglinear) then occbin_solver: a surprise shock of 0.02 gives error_flag 313 where the level model "
                    "solves; with a shock of -0.5 the simulation 'solves' but returns a mixture of level and log quantities (the multiplier "
                    "lb jumps to 85.3 against 0.70 in levels, 0.0082 steady state in levels but -4.81 logged)")


class SlowRouteWarning(UserWarning):
    """A filter runs in Python where compiled code exists: the same result, more slowly."""


class OccbinEstimation(Estimation):
    """Bayesian or maximum-likelihood estimation of an OccBin model.

    Parameters are those of :class:`pydyn.estimation.Estimation`, plus ``occbin``: a dict of
    OccBin options overriding the .mod file's ``occbin_setup`` (keys like ``'likelihood_maxit'`` or
    ``'likelihood.maxit'``; ``'likelihood_inversion_filter': True`` selects the inversion filter).
    The filter is the piecewise Kalman filter unless ``likelihood_inversion_filter`` is set, as in
    Dynare (``options_.occbin.likelihood.status`` is true for every model with ``occbin_constraints``).

    ``obc_method`` (``'occbin'``, default, or ``'news'``), ``obc_horizon`` (news horizon, default 40) and ``obc_selection``
    (``'occbin'`` default, ``'shortest'``, ``'longest'``, ``'min_wedge'``: which solution the news solver returns at a state
    that has several, one constraint only) are as in :meth:`pydyn.Occbin.simulate`; they are read from the
    ``options_.occbin.obc_*`` lines of the .mod file unless given, can be reassigned (``est.obc_method = 'news'``), and
    unknown values are an error.  ``'news'`` replaces OccBin's solver inside the inversion filter
    (:mod:`pydyn.obc_filter`); the piecewise Kalman filter has no news version and refuses it.
    ``obc_milp_time_limit`` (attribute) is the time the news solver may spend on an integer programme at a trial point that
    its cheap checks did not decide (default 0: none; the trial point has failed, as in OccBin).

    Not supported (raise): ``loglinear``, the diffuse filter (``lik_init = 3``), univariate filters
    (``kalman_algo = 2, 4``).  Dynare's particle filter (``occbin={'filter.particle.status': True, ...}``) is :mod:`pydyn.occbin_ppf`.
    """

    handles_occbin = True

    # ``obc_method`` / ``obc_horizon`` / ``obc_selection`` are options of this class, as of ``Occbin.simulate`` and of
    # the native mod-file lines ``options_.occbin.obc_method = 'news';`` etc.  They can be given to the constructor,
    # read from those lines, and changed later by assignment (``est.obc_method = 'news'``); unknown values are an error.
    @property
    def obc_method(self):
        return self._obc_method

    @obc_method.setter
    def obc_method(self, value):
        value = _check_obc_method(value)
        if value == "minnorm":                       # JDyn's name for news with obc_selection='min_wedge'
            self._obc_method, self._obc_selection = canonical_obc(value, getattr(self, "_obc_selection", "occbin"))
        else:
            self._obc_method = value
        if self._obc_method == "news" and getattr(self, "inversion_filter", True) is False and self.obc_filter not in SIMULATED:
            raise EstimationError(_PKF_NEWS_MSG)
        self._periodic_note()

    def _periodic_note(self):
        """What ``likelihood.periodic_solution = true`` does with this method and filter, said once per model."""
        if "occbin_options" not in self.__dict__ or not self.occbin_options["likelihood.periodic_solution"]:
            return
        text = _PERIODIC_NEWS if self._obc_method == "news" else \
            _PERIODIC if not self.inversion_filter and self.obc_filter not in SIMULATED else None
        said = self.model.__dict__.setdefault("_periodic_solution_said", set())
        if text is not None and text not in said:
            from .dynare_bugs import warn_outer
            said.add(text)
            warn_outer(text, UserWarning, stacklevel=4)

    @property
    def obc_horizon(self):
        return self._obc_horizon

    @obc_horizon.setter
    def obc_horizon(self, value):
        self._obc_horizon = _check_obc_horizon(value)

    @property
    def obc_selection(self):
        return self._obc_selection

    @obc_selection.setter
    def obc_selection(self, value):
        self._obc_selection = _check_obc_selection(value)

    #: 'default' (follow occbin_setup), 'piecewise_kalman', 'inversion', 'enkf' or 'particle' (set by the constructor)
    obc_filter = "default"
    #: seconds the news solver's integer programme may use at one trial point of the inversion filter (None: its default)
    obc_milp_time_limit = None
    obc_formulation = "auto"            # 'auto' | 'lcp' | 'regime' | 'hybrid': which news formulation the inversion filter uses (see Occbin.simulate)
    obc_horizon_max = None              # opt-in: retry a trial point that fails with horizon_too_short with the horizon doubled, up to this
    last_failure = None                 # news solver: dict(period, primary, counts, horizon, advice) of the last failed filter run, else None

    def _rng_kw(self):
        """The ``replicate_dynare_bugs`` setting and the run's Octave stream for the inversion filter's csolve."""
        return dict(replicate_dynare_bugs=bool(getattr(self.model, "_replicate_dynare_bugs", False)),
                    stream=getattr(self, "global_rng", None), run=self.model)

    def __init__(self, model, data=None, occbin=None, obc_method=None, obc_horizon=None, obc_selection=None,
                 obc_formulation=None, obc_horizon_max=None, obc_filter=None, obc_order=None, **options):
        if not getattr(model, "occbin_constraints", None):
            raise ValueError("the model has no occbin_constraints block: use pydyn.Estimation")
        #: options_.occbin.likelihood.status = false (a .mod file's setting): the likelihood is the linear filter's
        self.linear_likelihood = bool(options.pop("linear_likelihood", False))
        native = _native_obc_options(model)          # options_.occbin.obc_* lines of the .mod file
        self._obc_method, self._obc_horizon, self._obc_selection = "occbin", 40, "occbin"
        method = native.get("obc_method", "occbin") if obc_method is None else obc_method
        selection = native.get("obc_selection", "occbin") if obc_selection is None else obc_selection
        _check_obc_method(method)
        _check_obc_selection(selection)
        method, selection = canonical_obc(method, selection)       # minnorm = news + min_wedge
        self.obc_method = method
        self.obc_horizon = native.get("obc_horizon", 40) if obc_horizon is None else obc_horizon
        self.obc_selection = selection
        form = native.get("obc_formulation", "auto") if obc_formulation is None else obc_formulation
        self.obc_formulation = _op.parse_string(form, "obc_formulation", ("auto", "lcp", "regime", "hybrid"))
        hmax = native.get("obc_horizon_max") if obc_horizon_max is None else _op.parse_horizon_max(obc_horizon_max)
        if hmax is not None and hmax < self._obc_horizon:
            raise ValueError(f"obc_horizon_max={hmax} is below obc_horizon={self._obc_horizon}")
        self.obc_horizon_max = hmax
        filt = native.get("obc_filter", "default") if obc_filter is None else obc_filter
        self.obc_filter = _op.parse_string(filt, "obc_filter", _op.FILTER_CHOICES)
        _check_unused_native(native, self.obc_filter)
        _say_simulation_only(model)
        given = {k: options.pop(k) for k in list(options) if k.startswith("obc_enkf_")}
        given_pf = {k: options.pop(k) for k in list(options) if k.startswith("obc_pf_")}
        if self.obc_filter not in SIMULATED and obc_order is not None or self.obc_filter != "enkf" and given:
            raise ValueError("obc_order and obc_enkf_* are options of obc_filter='enkf' (obc_order also of 'particle')")
        if self.obc_filter != "particle" and given_pf:
            raise ValueError("obc_pf_* are options of obc_filter='particle'")
        self.obc_order = 1
        if self.obc_filter == "particle":
            from . import obc_pf as _pf
            self.pf_options = _pf.settings(dict({k: v for k, v in native.items() if k.startswith("obc_pf_")}, **given_pf))
            self.obc_order = _op.parse_order(native.get("obc_order", 1) if obc_order is None else obc_order)
            self.enkf_news_options = {"pruning": native["obc_pruning"]} if "obc_pruning" in native else {}
            _pf.refuse(self, native, model)
        elif self.obc_filter == "enkf":
            from . import enkf as _en
            self.enkf_options = _en.settings(dict({k: v for k, v in native.items() if k.startswith("obc_enkf_")}, **given))
            self.obc_order = _op.parse_order(native.get("obc_order", 1) if obc_order is None else obc_order)
            if self.obc_order == 3:
                raise NotImplementedError("obc_order=3 is not available with obc_filter='enkf'")
            if self.obc_order == 1 and ("obc_enkf_start_periods" in native or "obc_enkf_start_periods" in given):
                raise ValueError("obc_enkf_start_periods needs obc_order=2: at order 1 the ensemble starts from the exact distribution, without a simulation")
            #: further arguments of pydyn.obc_ho.HigherOrderNews used by the ensemble filter
            self.enkf_news_options = {}
            if native.get("obc_cubature", False):
                self.enkf_news_options["cubature"] = True
                self.enkf_news_options.update({kw: native[k] for k, kw in _CUBATURE_NATIVE.items() if k in native})
            for key, name in (("obc_linearisation", "linearisation"), ("obc_pruning", "pruning")):
                if key in native:
                    self.enkf_news_options[name] = native[key]
        # the inversion filter is the order-1 news solver: order 2 and cubature are options of the simulation (Occbin.simulate)
        elif (native.get("obc_order", 1) != 1 or native.get("obc_cubature", False)
                or native.get("obc_linearisation", "steady_state") != "steady_state" or native.get("obc_pruning", "dynare") != "dynare"):
            raise ValueError("options_.occbin.obc_order = 2 / obc_cubature = true / obc_linearisation / obc_pruning are simulation options (Occbin.simulate, occbin_solver): "
                             "the inversion filter of OccbinEstimation is the order-1 news solver; remove them from a file that estimates")
        if self.obc_filter in SIMULATED:
            if "obc_check_ahead" in native:
                self.enkf_news_options["check_ahead"] = native["obc_check_ahead"]
            if "obc_milp_time_limit" in native:
                self.obc_milp_time_limit = native["obc_milp_time_limit"]
        # Estimation's data, prior and parameter handling is reused; the likelihood and smoother are
        # replaced below (handles_occbin tells Estimation not to refuse the model).
        super().__init__(model, data, **options)
        o = self.options
        if o["loglinear"]:
            raise NotImplementedError(_LOGLINEAR_REFUSAL)
        if o["lik_init"] == 3:
            raise NotImplementedError("the diffuse filter (lik_init = 3) is not available with OccBin")
        if o["kalman_algo"] in (2, 4) and not self._ivf_requested(occbin):
            raise EstimationError("the piecewise Kalman filter is incompatible with univariate filters "
                                  "(kalman_algo = 2, 4)")
        if o["kalman_algo"] == 5:
            raise EstimationError("the pruned skewed Kalman filter (kalman_algo = 5) is not available with OccBin (Dynare 7.2 runs the piecewise "
                                  "Kalman filter for normal shocks)")
        #: the settings of OccBin's own filters as the file and the caller have them, before obc_filter overrides the choice
        asked = _of.occbin_options(model, dict(occbin or {}), "OccbinEstimation") if self.obc_filter != "default" else {}
        if self.obc_filter in ("inversion", "piecewise_kalman") + SIMULATED:
            occbin = {k: v for k, v in dict(occbin or {}).items()
                      if k not in ("likelihood_inversion_filter", "likelihood.inversion_filter")}
            occbin["likelihood_inversion_filter"] = self.obc_filter == "inversion"
        self.occbin_options = _of.occbin_options(model, occbin, "OccbinEstimation")
        ob = self.occbin_options
        self.inversion_filter = bool(ob["likelihood.inversion_filter"])
        if self.inversion_filter and self._endo_prior is not None and self._dynare_ignores_endogenous_prior("IVF_posterior.m"):
            self._endo_prior = None
        self._periodic_note()
        #: Dynare's particle filter (occbin_ppf.py): the data of its figures, the latest of every kind and period
        self.ppf_figures = {}
        if _ppf.requested(ob):
            if self.obc_filter in SIMULATED:
                raise EstimationError(f"options_.occbin.filter.particle.status (Dynare's particle filter) and obc_filter='{self.obc_filter}' "
                                      "(pydyn's own) exclude each other")
            from .dynare_bugs import warn_outer            # pydyn.dynare() builds this object with warnings off
            if self.inversion_filter:
                warn_outer("Dynare's OccBin particle filter has no effect with the inversion filter "
                           "(options_.occbin.filter.particle.status, .init_periods_using_particles)", UserWarning)
            elif any(ob.get("filter.particle." + k) for k in ("empirical_data_density.status", "diagnostics.status")):
                warn_outer("the particle filter's diagnostics: Dynare 7.2 computes densities and particle statistics and throws them away; "
                              "what remains are its QQ plots (diagnostics.nograph=false). pydyn keeps, per period, est.last_result.particles",
                           UserWarning)
        S = np.array(model.Sigma_e, float)
        if self.inversion_filter:
            note_unused_lik_init(o, "OccBin's inversion filter", "it starts from a given state")
            mapping = ob["likelihood.IVF_shock_observable_mapping"]
            mapping = None if mapping is None or np.size(mapping) == 0 else _of.ivf_mapping(model, mapping)
            if np.any(self._H0 != 0) or self._groups["vn"]:
                raise EstimationError("IVF-filter: Measurement errors are not allowed with the inversion filter.")
            self.ivf_mapping = self._ivf_shocks(mapping)
        self.last_filter = "inversion filter" if self.inversion_filter else "piecewise Kalman filter"
        if self.obc_filter in SIMULATED:
            self.last_filter = "ensemble Kalman filter" if self.obc_filter == "enkf" else "particle filter"
            if o["lik_init"] != 1:
                raise NotImplementedError(f"obc_filter='{self.obc_filter}' starts from the unconditional distribution (lik_init = 1)")
            if self._groups["i"]:
                raise NotImplementedError(f"estimated initial states are not available with obc_filter='{self.obc_filter}'")
            if self._obc_method == "occbin":
                warnings.warn("obc_filter='enkf' with obc_method='occbin' solves every member separately with OccBin's solver: "
                              "set obc_method='news' (much faster)", UserWarning, stacklevel=2)
        self._refuse_or_drop_bound()
        self._say_unused(asked)
        self.last_result = None
        #: how many parameter vectors the piecewise Kalman filter has run at, and at how many the regime search cycled
        self._periodic_counts = _Counts()
        #: the last report of :meth:`mode` or :meth:`sample`: dict(evaluated, cycled, mode_periods)
        self.periodic_report = None
        #: the parameter vector whose evaluation is the result (pydyn.dynare() with mode_compute=0 and no chains), else None
        self.periodic_final = None
        if self._obc_method == "news" and not self.inversion_filter and self.obc_filter not in SIMULATED:
            raise EstimationError(_PKF_NEWS_MSG)

    def _refuse_or_drop_bound(self):
        """conditional_likelihood and dsge_var have no likelihood with an occasionally binding constraint.  Dynare 7.2 computes
        theirs, for the model without the constraint, and says nothing; pydyn stops (the registered bugs reproduce Dynare)."""
        from .dynare_bugs import dynare_bug
        o = self.options
        key = "dsge_var" if o["dsge_var"] not in (None, False) else "conditional_likelihood" if o["conditional_likelihood"] else None
        if key is None:
            return
        if self.obc_filter in SIMULATED:                   # pydyn's own filters: there is no Dynare run to reproduce
            raise NotImplementedError(f"{key} is not available with obc_filter='{self.obc_filter}' (Dynare 7.2 computes it for the "
                                      f"linear model, without the constraint). Remove {key}")
        if self.linear_likelihood:                         # the file asked for the linear likelihood: nothing is left out unasked
            return
        rep = getattr(self.model, "_replicate_dynare_bugs", False)
        if key == "dsge_var":
            reproduce = dynare_bug("occbin-dsge-var-drops-bound", rep, self.model)
        else:
            reproduce = dynare_bug("occbin-conditional-likelihood-drops-bound", rep, self.model)
        if not reproduce:
            why = ("Dynare 7.2 ignores it with the inversion filter" if key == "conditional_likelihood" and self.inversion_filter
                   else "its likelihood is that of the model without the constraint")
            raise EstimationError(f"{key} cannot be combined with occbin_constraints: {why}, so the two cannot both be honoured. "
                                  f"Remove {key} to estimate with the constraint; for the likelihood without it, remove the "
                                  "occbin_constraints block or set options_.occbin.likelihood.status = false")
        # dynare_estimation_1.m: dsge_var_likelihood whatever else is set; the inversion filter comes before conditional_likelihood
        if key == "dsge_var" or not self.inversion_filter:
            self.linear_likelihood = True

    def _say_unused(self, asked):
        """The settings that the chosen likelihood filter does not act on: refused where the result would be another estimator's, else
        said.  ``asked``: the OccBin options as given."""
        from .dynare_bugs import warn_outer
        o, filt = self.options, self.obc_filter
        overridden = []
        if asked.get("likelihood.inversion_filter") and filt in ("piecewise_kalman",) + SIMULATED:
            overridden.append("likelihood.inversion_filter")
        if filt in SIMULATED:
            #: (periodic_solution has its own message; max_rule_size is read by the model's solution)
            used = {"likelihood.periodic_solution", "likelihood.inversion_filter", "likelihood.max_rule_size"}
            overridden += sorted(k for k, v in asked.items() if k.startswith(("likelihood.", "filter.")) and k in _of.DEFAULTS
                                 and k not in used and not _same_setting(v, _of.DEFAULTS[k]))
        if overridden:
            warn_outer("options_.occbin." + ", ".join(overridden) + f": settings of OccBin's own filters, not used by obc_filter='{filt}'",
                       UserWarning)
        if filt not in SIMULATED:
            return
        # the options written in the file's estimation statements (model.options of a run of pydyn.dynare() also holds defaults)
        given = {k for st in getattr(self.model, "statements", ()) or () if st.get("statementName") == "estimation"
                 for k in (st.get("options") or {})}
        from .options import written_matlab_options
        given |= {k for k in written_matlab_options(self.model) if k.startswith("particle.")}          # options_.particle.x = ... lines
        particle = sorted(k for k in given if k.startswith("particle.") or k in ("nonlinear_filter_initialization", "pruning"))
        if particle:
            warn_outer(", ".join(particle) + f": settings of Dynare's nonlinear particle filters, not used by obc_filter='{filt}' "
                       f"(its settings are options_.occbin.obc_{'pf' if filt == 'particle' else 'enkf'}_*)", UserWarning)
        kalman = [k for k in ("kalman_algo", "kalman_tol", "diffuse_kalman_tol", "use_univariate_filters_if_singularity_is_detected",
                              "rescale_prediction_error_covariance") if not _same_setting(o[k], _DEFAULTS[k])]
        if kalman:
            warn_outer(", ".join(kalman) + f": settings of the Kalman filter, not used by obc_filter='{filt}'", UserWarning)
        if self.obc_horizon_max is not None:
            warn_outer(f"obc_horizon_max: not used by obc_filter='{filt}' (the inversion filter retries with a longer horizon; here the "
                       "horizon is obc_horizon)", UserWarning)

    @staticmethod
    def _ivf_requested(occbin):
        return bool(occbin and (occbin.get("likelihood_inversion_filter") or occbin.get("likelihood.inversion_filter")))

    # ------------------------------------------------------------------ model at theta
    def occbin_at(self, theta) -> Occbin:
        """The piecewise-linear model at ``theta`` (raises ``_Rejected`` with Dynare's codes)."""
        try:
            ob = Occbin(self.model, self.model_params(np.asarray(theta, float)),
                        qz_criterium=self.options["qz_criterium"])
        except SteadyStateError as exc:
            raise _Rejected(f"steady state: {exc}", 20) from None
        except BlanchardKahnError as exc:
            code, pen = self._bk_penalty(theta)
            raise _Rejected(f"solution: {exc}", code, pen) from None
        if not (np.all(np.isfinite(ob.P)) and np.all(np.isfinite(ob.Q))):
            raise _Rejected("the decision rule contains NaN or Inf", 6)
        return ob

    def occbin_forecast(self, theta, horizon, endo_histval=None, **kw):
        """``occbin.forecast`` at ``theta``: the OccBin forecast (:func:`pydyn.occbin_forecast.occbin_forecast`)
        from the state ``endo_histval`` (levels, declaration order, e.g. the smoothed state of the last period
        plus the steady state; default: the steady state). The covariance matrix of the shocks is the one at
        ``theta``; ``replic``, ``qmc``, ``rng``, ``shocks``, ``frcst_regimes``, ``maxit``, ``check_ahead_periods``
        and ``conf_sig`` are passed on."""
        from .occbin_forecast import occbin_forecast
        theta = np.asarray(theta, float)
        ob = self.occbin_at(theta)
        kw.setdefault("sigma_e", self.covariances(theta)[0])
        return occbin_forecast(ob, horizon, endo_histval, **kw)

    def _context(self, theta):
        theta = np.asarray(theta, float)
        Q, Hm = self.covariances(theta)
        ob = self.occbin_at(theta)
        r = self._restrict
        mm = len(r)
        Z = np.zeros((len(self.varobs), mm))
        Z[np.arange(len(self.varobs)), self._mf] = 1.0
        ctx = _of._PKFContext(ob, r, Z, Hm, Q, dict(self.occbin_options,
                              rescale_prediction_error_covariance=self.options["rescale_prediction_error_covariance"]))
        ctx.Qv = self._qvec(Q)
        if ctx.Qv is not None and _ppf.requested(self.occbin_options):
            raise NotImplementedError("the OccBin particle filter with heteroskedastic_filter is not supported by pydyn (its "
                                      "particles are drawn with constant shock variances)")
        return ctx, Q, Hm

    def _qvec(self, Q):
        """heteroskedastic_filter: the shock covariances by period (get_Qvec_heteroskedastic_filter.m), else None."""
        if not self.options["heteroskedastic_filter"]:
            return None
        from . import heteroskedastic
        key = (self.nobs, int(self.options_first_obs), getattr(self, "first_date", None))
        if getattr(self, "_het_key", None) != key:
            self._het_arrays = heteroskedastic.q_arrays(self.model, *key)
            self._het_key = key
        return heteroskedastic.qvec(Q, *self._het_arrays)

    def _ivf_variances(self, Q):
        """The inversion filter's :meth:`_qvec`: None too where nothing changes and with ``replicate_dynare_bugs``."""
        Qv = self._qvec(Q)
        if Qv is None:
            return None
        from . import heteroskedastic
        m, used = self.model, np.asarray(self.ivf_mapping, int)
        outside = [i for i in range(Q.shape[0]) if i not in used and np.any(Qv[i, i, :self.nobs] > 0)]
        replicate = bool(getattr(m, "_replicate_dynare_bugs", False))
        if outside and not replicate:
            raise EstimationError(f"IVF-filter: heteroskedastic_shocks gives {m.exo_names[outside[0]]} a variance in some periods, but the shock has none in "
                                  "the shocks block, so that the inversion filter does not use it. It needs the same shocks in every period, one "
                                  "for each observed series: use the piecewise Kalman filter")
        observed = np.zeros((self.nobs, Q.shape[0]), bool)
        observed[:, used] = ~np.isnan(self.data)
        try:
            return heteroskedastic.densities_by_period(Q, Qv, replicate, m, m.exo_names, int(self.options["presample"]), observed)
        except ValueError as exc:
            raise EstimationError(f"IVF-filter: {exc}") from None

    def _observations(self, ob):
        """Data minus the steady state (and trends) of the observed variables, (pp x T)."""
        Y = self.data.T - ob.ys[self._obs_decl][:, None]
        trend = self._trend(ob.params, self.nobs)
        if trend is not None:
            Y = Y - trend
        return Y

    def uses_piecewise_kalman_filter(self):
        """OccBin's piecewise Kalman filter is the likelihood (``options_.occbin.likelihood.status`` without the inversion filter)."""
        return not self.inversion_filter and self.obc_filter not in SIMULATED

    def uses_inversion_filter(self):
        return bool(self.inversion_filter)

    #: set around an evaluation by :meth:`rejection_log_posterior`: ``options_.likelihood_base_value`` (the threshold minus the log
    #: prior) and the unconditional likelihood of draw_init_state_from_smoother.m (no estimated initial states, ``lik_init = 1``)
    _base_value = None
    _unconditional = False

    def rejection_log_posterior(self, theta, threshold, bounds=None, unconditional=False):
        """``-rejection_objective_function(@dsge_likelihood, theta, threshold, ...)``: the log posterior with
        ``options_.likelihood_base_value = threshold - lnprior``, with which the piecewise Kalman filter stops as soon as an upper
        bound of the likelihood falls below it (the value is then that upper bound, below the threshold).  ``unconditional``: the
        likelihood without the estimated initial states (``lik_init = 1``, draw_init_state_from_smoother.m's check)."""
        theta = np.asarray(theta, float)
        if self.inversion_filter or self.obc_filter in SIMULATED:
            return super().rejection_log_posterior(theta, threshold, bounds=bounds, unconditional=unconditional)
        lnprior = self.log_prior(theta)
        self._base_value, self._unconditional = float(threshold - lnprior), bool(unconditional)
        try:
            return self.log_posterior(theta, bounds=bounds)
        finally:
            self._base_value, self._unconditional = None, False

    def unconditional_log_posterior(self, theta, bounds=None):
        """The log posterior without the estimated initial states (``lik_init = 1``, ``estimate_initial_states_endogenous_prior``
        off), as ``draw_init_state_from_smoother.m`` evaluates it."""
        self._unconditional = True
        try:
            return self.log_posterior(np.asarray(theta, float), bounds=bounds)
        finally:
            self._unconditional = False

    def starting_point_scope(self):
        """posterior_sampler_initialization.m evaluates the starting points drawn from the prior with
        ``options_.occbin.likelihood.brute_force_extra_regime_guess = false`` (its own copy of the options)."""
        import contextlib

        @contextlib.contextmanager
        def scope():
            key = "likelihood.brute_force_extra_regime_guess"
            old = self.occbin_options.get(key)
            self.occbin_options[key] = False
            try:
                yield
            finally:
                self.occbin_options[key] = old
        return scope()

    def _block_state(self, ctx, lik_init):
        """The filter's start from a ``filter_initial_state`` block (states of the filter, deviations), or None without a block.  With
        first_period_occbin_update = 1 the filter wants the state of period 0: it predicts period 1 itself.  dsge_likelihood.m gives it the prediction
        already with lik_init = 1 (line 258), 4 and 5, so that the state is moved twice; with lik_init = 2 it gives the state of period 0
        (line 284)."""
        dev = self._filter_initial_state(ctx.ob.ys, ctx.ob.params)
        if dev is None:
            return None
        a = dev[ctx.r]
        moved = _rl.mtimes(ctx.T0, a).ravel() if _rl.exact() else ctx.T0 @ a
        if int(self.occbin_options["likelihood.first_period_occbin_update"]) != 1:
            return moved                                  # the linear filter of the first periods starts from the prediction for period 1
        if lik_init != 2 and not np.array_equal(moved, a) and dynare_bug(
                "occbin-initial-state-moved-twice", getattr(self.model, "_replicate_dynare_bugs", False), self.model):
            return moved
        return a

    def _initial_state(self, ctx, lik_init=None, theta=None):
        """``(a, P)`` that the filter starts from (dsge_likelihood.m, section 3): with first_period_occbin_update = 1 the state of period 0, else
        the prediction for period 1."""
        o = self.options
        mm = ctx.mm
        lik_init = o["lik_init"] if lik_init is None else lik_init
        first = int(self.occbin_options["likelihood.first_period_occbin_update"])
        exact = _rl.exact()
        RQR = _rl.mtimes(_rl.mtimes(ctx.R0, ctx.Q), ctx.R0, tb=True) if exact else ctx.R0 @ ctx.Q @ ctx.R0.T
        P = None
        if lik_init == 4:
            try:
                P = kalman.kalman_steady_state(ctx.T0, RQR, np.asarray(self._mf, int), ctx.H)
            except kalman.KalmanSteadyStateError as exc:
                print(exc)
                print("dsge_likelihood:: I am not able to solve the Riccati equation, so I switch to lik_init=1!")
                lik_init = 1
            else:
                if first == 1:
                    P = _of.riccati_start(ctx, P)
        if lik_init == 1:
            symm = kalman.lyapunov_symm_octave if exact else kalman.lyapunov_symm          # lyapunov_symm.m with Octave's operators
            P = symm(ctx.T0, RQR, o["qz_criterium"], o["lyapunov_complex_threshold"])
        elif lik_init == 2:
            P = o["Harvey_scale_factor"] * np.eye(mm)
            if first != 1 and o["Harvey_scale_factor"] == 0:
                P = ctx.T0 @ P @ ctx.T0.T + RQR
        elif lik_init == 5:
            def unit_roots(smoother):
                return kalman.unit_root_initial_covariance(ctx.T0, ctx.R0, ctx.Q, o["Harvey_scale_factor"],
                                                           lambda T, R, Q: kalman.lyapunov_solver(self.model, T, R, Q, o), smoother=smoother)
            try:
                P = unit_roots(False)                       # as in Estimation: two sizes of the part of the unit roots
                if (P.shape != (mm, mm) or not np.array_equal(P, unit_roots(True))) and not dynare_bug(
                        "lik-init-5-pstar-nunit", bool(getattr(self.model, "_replicate_dynare_bugs", False)), self.model):
                    P = unit_roots(True)
            except kalman.LyapunovError as exc:
                raise EstimationError(str(exc)) from None
            if P.shape != (mm, mm):
                raise EstimationError(f"lik_init=5: the initial covariance is {P.shape[0]} x {P.shape[1]} where the state vector has {mm} elements "
                                      "(Dynare stops with a nonconformant-arguments error)")
        elif lik_init != 4:
            raise NotImplementedError(f"lik_init={o['lik_init']} is not available with OccBin")
        a = self._block_state(ctx, lik_init)
        return np.zeros(mm) if a is None else a, P

    # ------------------------------------------------------------------ filters
    def run_filter(self, theta, periods=True):
        """Run the OccBin filter at ``theta`` and return its result: an
        :class:`pydyn.occbin_filter.InversionFilterResult` or :class:`~pydyn.occbin_filter.PKFResult`
        (with ``.occbin`` the model at ``theta``). Raises ``_Rejected`` when the filter fails.
        ``periods=False``: a value for the sum only is enough (``obc_filter='enkf'``, and ``'particle'`` with series that begin late: less time)."""
        theta = np.asarray(theta, float)
        self.last_failure = None
        Q, Hm = self.covariances(theta)
        self._check_covariances(Q, Hm)
        if self.obc_filter == "enkf" and not self.inversion_filter:
            from . import enkf_estimation
            return self._took(enkf_estimation.run(self, theta, means=periods), "ensemble filter")
        if self.obc_filter == "particle" and not self.inversion_filter:
            from . import obc_pf
            return self._took(obc_pf.run(self, theta, periods), "particle filter")
        if self.inversion_filter:
            ob = self.occbin_at(theta)
            solver = self._news_solver(ob)
            ivf = _of.inversion_filter(ob, self.data, self._obs_decl, self.ivf_mapping, self.occbin_options, solver=solver, check=False,
                                       initial_state=_of.period0_state(self.model, ob.ys, ob.params), **self._rng_kw())
            ivf.occbin = ob
            self._took(ivf, "inversion filter")
            if ivf.error_code:
                self.last_failure = ivf.failure_info
                extra = f"; news solver: {ivf.failure_info['primary']} ({ivf.failure_info['advice']})" if ivf.failure_info else ""
                raise _Rejected(f"inversion filter failed in period {ivf.error_period} (info {ivf.error_code}){extra}{self._explosion(ob)}",
                                ivf.error_code, 1000.0)
            Qv = self._ivf_variances(Q)
            try:
                like, lik = _of.inversion_filter_loglik(ivf, self.data, self._obs_decl, Q, self.ivf_mapping,
                                                        int(self.options["presample"]), Qv)
            except ValueError as exc:
                raise _Rejected(f"inversion filter likelihood (info {exc.args[0]})", exc.args[0], 1000.0) from None
            ivf.LIK, ivf.lik = like, lik
            return ivf
        if self._obc_method != "occbin":
            raise EstimationError(_PKF_NEWS_MSG)
        ctx, Q, Hm = self._context(theta)
        o = self.options
        uncond = bool(self._unconditional)
        lik_init = 1 if uncond else o["lik_init"]
        a, P = self._initial_state(ctx, lik_init, theta)
        base_value = self._base_value
        if self._groups["i"] and not uncond:
            # estimate_initial_states_endogenous_prior (dsge_likelihood.m, lik_init = 2): set_Kalman_starting_values.m puts the
            # estimated period-0 state in a (a_0_given_tm0); with first_period_occbin_update = 1 it is the PKF's first prediction,
            # otherwise T*a
            if not bool(self.occbin_options["likelihood.restrict_state_space"]):
                raise NotImplementedError("estimate_initial_states_endogenous_prior with OccBin likelihood.restrict_state_space = false "
                                          "is refused: Dynare 7.2 writes the initial states at the positions of the restricted state "
                                          "vector (bayestopt_.mf0) into the full one")
            a_tm0 = np.zeros(ctx.mm)
            a_tm0[self._restrict_columns] = self._init_state_deviation(theta, ctx.ob.ys)[self._state_var]
            exact = _rl.exact()
            a = a_tm0 if int(self.occbin_options["likelihood.first_period_occbin_update"]) == 1 else (
                _rl.mtimes(ctx.T0, a_tm0).ravel() if exact else ctx.T0 @ a_tm0)
            lnendo = self._init_state_endogenous_prior(a_tm0, ctx.T0, ctx.R0, ctx.Q)       # dsge_likelihood.m line 845
            self._lnprior_endo_init = lnendo
            if base_value is not None:
                # likelihood_base_value with the option: the base value of the early rejection is that of the conditional likelihood
                lninit = self._init_prior().logpdf(theta[self._i_offset:self._i_offset + len(self._groups["i"])])
                base_value = base_value - lnendo + lninit
        Y = self._observations(ctx.ob)
        filt = _of.piecewise_kalman_filter
        if _ppf.requested(self.occbin_options):
            filt = _ppf.particle_filter
        kw = dict(first_date=getattr(self, "first_date", None), final=self._is_periodic_final(theta))
        res = filt(ctx, Y, a, P, self._data_index, int(o["presample"]), o["kalman_tol"], **kw, base_value=base_value, lik_init=lik_init, harvey=float(o["Harvey_scale_factor"]),
                                          riccati_tol=float(o["riccati_tol"]), no_more_missing=int(self._no_more_missing) + 1)      # (counted from 1)
        res.occbin, res.context = ctx.ob, ctx
        if filt is _of.piecewise_kalman_filter:
            self._took(res, "piecewise Kalman filter")
        self.ppf_figures.update(getattr(res, "figures", None) or {})
        if res.error_code:
            raise _Rejected(f"piecewise Kalman filter failed in period {res.error_period} "
                            f"(occbin error {res.error_code}; info 320){self._explosion(ctx.ob)}", 320, 0.1)
        if not np.isfinite(res.LIK):
            raise _Rejected("the likelihood is NaN or Inf (info 320)", 320, 0.1)
        if filt is _of.piecewise_kalman_filter and not res.rejected_at:
            self._periodic_counts.add(bool(len(res.periodic_periods)))
        return res

    #: which code the last run of the likelihood filter used: "compiled", "compiled (1 of 120 periods in Python)" or "Python: <why>"
    last_route = ""

    def _took(self, res, name):
        """Keep the result's ``route``; say once per model and reason that a filter runs in Python, much more slowly than it could."""
        self.last_route = route = res.route
        if route.startswith("Python: ") and not route.startswith(("Python: PYDYN_", "Python: Octave mode", "Python: the compiled kernels", "Python: obc_method")):
            said = self.model.__dict__.setdefault("_routes_said", set())
            if (name, route) not in said and len(said) < 5:
                said.add((name, route))
                from .dynare_bugs import warn_outer
                warn_outer(f"The {name} runs in Python and not in the compiled code, which is several times faster. The reason: {route[8:]}. This changes the time only, not "
                           "the result. (est.last_route says which code ran.)", SlowRouteWarning)
        return res

    def _explosion(self, ob):
        """The end of a failure's message where a regime guess had exploding rules; a warning the first time that this rejects a vector."""
        if ob.last_explosion is None:
            return ""
        said = self.model.__dict__.setdefault("_rule_explosion_said", [])
        if not said:
            said.append(1)
            from .dynare_bugs import warn_outer
            warn_outer(f"A parameter vector is rejected because {ob.explosion_text()}. In an estimation this is one failed evaluation among many; pydyn says it "
                       "once. The setting is options_.occbin.likelihood.max_rule_size, OccbinEstimation(occbin={'likelihood.max_rule_size': ...}); see docs/OBC_ESTIMATION.md.", UserWarning)
        return "; " + ob.explosion_text()

    def _news_solver(self, ob):
        """The filter's solver at ``ob``: None (OccBin's own) or the news-shock solver."""
        if self._obc_method == "occbin":
            if self._obc_selection != "occbin":
                raise EstimationError("obc_selection other than 'occbin' needs obc_method='news'")
            return None
        from .obc_filter import NewsFilterSolver
        self.last_news_solver = NewsFilterSolver(ob, horizon=self._obc_horizon, selection=self._obc_selection,
                                                 milp_time_limit=self.obc_milp_time_limit, horizon_max=self.obc_horizon_max,
                                                 formulation=self.obc_formulation)
        return self.last_news_solver

    #: the likelihood is the linear filter's (``options_.occbin.likelihood.status = false``, or a replicated Dynare bug): the smoother
    #: stays OccBin's, as in Dynare
    linear_likelihood = False

    def _minus_loglik(self, theta, return_lik=False):
        if self.linear_likelihood:
            return super()._minus_loglik(theta, return_lik=return_lik)
        try:
            with np.errstate(all="ignore"):
                res = self.run_filter(theta) if return_lik or self.obc_filter not in SIMULATED else self.run_filter(theta, periods=False)
        except OccbinError as exc:
            raise _Rejected(f"OccBin solver: {exc}", 320, 0.1) from None
        self.last_result = res
        if return_lik:
            return res.LIK, np.asarray(res.lik)[int(self.options["presample"]):]
        return res.LIK


class _Counts:
    """Evaluations of the filter and those with a cycle, counted also in forked worker processes: a byte per evaluation appended to
    an unnamed temporary file (atomic)."""

    def __init__(self, evaluated=0, cycled=0):
        self.files = []
        for n in (evaluated, cycled):
            f = tempfile.TemporaryFile("a+b", buffering=0)
            f.write(b"." * n)
            weakref.finalize(self, f.close)
            self.files.append(f)

    def add(self, cycled):
        self.files[0].write(b".")
        if cycled:
            self.files[1].write(b".")

    def read(self):
        return tuple(os.fstat(f.fileno()).st_size for f in self.files)

    def __reduce__(self):
        return _Counts, self.read()


@contextlib.contextmanager
def _periodic_reporting(self, what, x=None):
    """Around a mode search or chains: count the evaluations with a periodic solution and report at the end.  Yields a dict; the mode
    is its ``"x"``.  Nested uses report once, at the outermost."""
    found = {"x": x}
    if self.__dict__.get("_periodic_busy"):
        yield found
        return
    before = self._periodic_counts.read()
    self._periodic_busy = True
    try:
        yield found
        after = self._periodic_counts.read()
        self._report_periodic(what, after[0] - before[0], after[1] - before[1], getattr(found["x"], "x", found["x"]))
    finally:
        self._periodic_busy = False


def _with_periodic_report(method, what):
    """:meth:`Estimation.mode` / ``sample`` inside :func:`_periodic_reporting`."""
    @functools.wraps(method)
    def wrapper(self, *args, **kw):
        with self.periodic_reporting(what, None if what == "mode search" else kw.get("mode", args[2] if len(args) > 2 else None)) as found:
            out = method(self, *args, **kw)
            if what == "mode search":
                found["x"] = out
        return out
    return wrapper


def _report_periodic(self, what, evaluated, cycled, x):
    """Warn how many of the vectors evaluated in ``what`` had a cycle, and whether the mode ``x`` has one and where."""
    if not evaluated or self.periodic_final is not None:      # no piecewise Kalman filter; or the first warning is about the result
        return
    if getattr(self.model, "_replicate_dynare_bugs", False):
        return
    periods = None
    if x is not None:
        try:
            with np.errstate(all="ignore"):
                periods = getattr(self.run_filter(np.asarray(x, float)), "periodic_periods", None)
        except (_Rejected, OccbinError):
            pass
    self.periodic_report = dict(evaluated=evaluated, cycled=cycled, mode_periods=periods)
    if not cycled and (periods is None or not len(periods)):
        return
    first = getattr(self, "first_date", None)
    at_mode = "" if periods is None else (
        f" The mode itself has one, in period(s) {_of.period_names(periods, first)}: see docs/DYNARE_BUGS.md, "
        "#dynare-bug-pkf-cycle-two-states." if len(periods) else " The mode itself has none.")
    from .dynare_bugs import warn_outer
    warn_outer(f"piecewise Kalman filter, {what}: the regime search cycled (a periodic solution) at {cycled} of {evaluated} evaluated "
               f"parameter vectors.{at_mode}", _of.PeriodicSolutionWarning)


def _is_periodic_final(self, theta):
    return self.periodic_final is not None and np.array_equal(theta, self.periodic_final)


def _remarks(self, theta, where):
    """Remarks on the piecewise Kalman filter at ``theta`` that do not change a number: a short ``likelihood_check_ahead_periods`` that changes
    the likelihood, and why the likelihood does not exist where a variable is observed exactly at its bound."""
    o = self.occbin_options
    if self.inversion_filter or self.obc_filter in ("enkf", "particle") or self._obc_method != "occbin" or _ppf.requested(o) \
            or _rl.exact():
        return
    key, counts = "likelihood.check_ahead_periods", self._periodic_counts
    short = int(o[key]) < 200 and not np.isfinite(o["likelihood.max_check_ahead_periods"])
    if not short and where != "initial values":
        return
    self._periodic_counts, busy = _Counts(), self.__dict__.get("last_route")           # (these evaluations are not the search's)
    try:
        with np.errstate(all="ignore"):
            try:
                have = self.run_filter(theta).LIK
            except _Rejected as exc:
                if getattr(exc, "args", None) and "error 32" in str(exc) and where == "initial values":
                    self._observed_at_bound()
                return
            if short:
                self.occbin_options = {**o, key: 200}
                want = self.run_filter(theta).LIK
                if abs(want - have) > 1e-8 * max(1.0, abs(want)):
                    from .occbin import short_window_message
                    short_window_message("estimation", "likelihood_check_ahead_periods", o[key],
                                         f"at the {where} the log likelihood differs by {abs(want - have):.3g} from that with 200 periods.")
    except (_Rejected, OccbinError):
        pass
    finally:
        self.occbin_options, self._periodic_counts = o, counts
        self.last_route = busy


def _observed_at_bound(self):
    """Say that a series without measurement error that stays at its lowest or highest value is likely to be at its bound."""
    H = np.asarray(self.covariances(np.asarray(self.x0, float))[1], float)
    names = []
    for j, v in enumerate(self.varobs):
        x = np.asarray(self.data, float)[:, j]
        x = x[np.isfinite(x)]
        if H[j, j] == 0 and x.size and np.ptp(x) > 0 and max(np.sum(np.abs(x - e) <= 1e-9 * np.ptp(x)) for e in (x.min(), x.max())) > 1:
            names.append(v)
    if names:
        from .dynare_bugs import warn_outer
        warn_outer(f"estimation: {', '.join(names)} is observed at the same lowest or highest value in several periods, without measurement error. "
                   "If that is its bound, the likelihood does not exist while the bound binds: the variable has no variance there (Dynare 7.2 stops "
                   "too). Give it a small measurement error (stderr 1e-5, say), or make these observations NaN", UserWarning)


OccbinEstimation.remarks = _remarks
OccbinEstimation._observed_at_bound = _observed_at_bound
OccbinEstimation._is_periodic_final = _is_periodic_final
OccbinEstimation.periodic_reporting = _periodic_reporting
OccbinEstimation._report_periodic = _report_periodic
OccbinEstimation.mode = _with_periodic_report(Estimation.mode, "mode search")
OccbinEstimation.sample = _with_periodic_report(Estimation.sample, "chains")


_PERIODIC = ("likelihood_periodic_solution = true: where the search for the regimes does not converge, the filter goes on, as Dynare's does, "
             "with regimes that violate the constraint. The likelihood of such a parameter vector is finite but can be hundreds or thousands "
             "of log points too low. Without the option such a vector is rejected (docs/OBC_ESTIMATION.md)")

_PERIODIC_NEWS = ("likelihood_periodic_solution = true is not used with obc_method = 'news': the news solver has no such mode. Parameter vectors for which it "
                  "finds no solution are rejected, also those that OccBin's solver would accept with this option (docs/OBC_ESTIMATION.md)")

#: filters that move simulated states: any order, news method, unconditional start
SIMULATED = ("enkf", "particle")
#: native cubature lines -> arguments of ``pydyn.obc_ho.HigherOrderNews``
_CUBATURE_NATIVE = {"obc_periods_of_uncertainty": "periods_of_uncertainty", "obc_qmc_level": "qmc_level", "obc_cubature_regions": "regions",
                    **{f"obc_cubature_{k}": f"cubature_{k}" for k in (
                        "milp_time_limit", "failure_tolerance", "undecided_tolerance", "undecided_period_tolerance",
                        "undecided_min_points", "undecided_run_start")}}
ESTIMATION_NATIVE = (_op.ESTIMATION_FIELDS + _op.ENKF_FIELDS + ("obc_order", "obc_cubature", "obc_linearisation", "obc_pruning",
                                                                "obc_check_ahead", "obc_milp_time_limit") + tuple(_CUBATURE_NATIVE))


_PKF_NEWS_MSG = ("obc_method='news' is implemented for the inversion filter only (occbin_setup(likelihood_inversion_filter)); "
                 "the piecewise Kalman filter needs OccBin's regime matrices. Use obc_method='occbin' or the inversion filter.")


def _check_unused_native(native, filt):
    """``options_.occbin.obc_*`` lines the chosen likelihood filter does not use are never ignored silently: settings of a filter that
    is not selected are errors; simulation settings give a warning, since the same file may also simulate."""
    wrong = [k for k in native if k.startswith("obc_enkf_") and filt != "enkf" or k.startswith("obc_pf_") and filt != "particle"]
    if wrong:
        raise ValueError("options_.occbin." + ", ".join(wrong) + f": settings of a likelihood filter that is not selected (obc_filter={filt!r})")
    unused = [] if filt == "enkf" and native.get("obc_cubature", False) else [k for k in _CUBATURE_NATIVE if k in native]
    if filt not in SIMULATED:
        unused += [k for k in ("obc_check_ahead", "obc_milp_time_limit") if k in native]
    if unused:
        from .dynare_bugs import warn_outer
        warn_outer("options_.occbin." + ", ".join(unused) + ": used by simulations only, not by the estimation's likelihood filter "
                   f"(obc_filter={filt!r})", UserWarning, stacklevel=4)


def _say_simulation_only(model):
    """The ``options_.occbin.obc_*`` lines of the simulated moments and IRFs: no likelihood filter reads them."""
    lines = _op.native_options(model, _op.MOMENT_FIELDS + _op.IRF_FIELDS + ("obc_m_diagnostic",))
    if lines:
        from .dynare_bugs import warn_outer
        warn_outer("options_.occbin." + ", ".join(sorted(lines)) + ": used by simulations only, not by the estimation's likelihood filter",
                   UserWarning, stacklevel=4)


def _check_obc_method(v):
    if not isinstance(v, str) or v not in ("occbin", "news", "minnorm"):
        raise ValueError(f"unknown obc_method {v!r}: use 'occbin', 'news' or 'minnorm'")
    return v


def _check_obc_selection(v):
    if not isinstance(v, str) or v not in OBC_SELECTIONS:
        raise ValueError(f"unknown obc_selection {v!r}: use one of {', '.join(map(repr, OBC_SELECTIONS))}")
    return v


def _check_obc_horizon(v):
    try:
        h = int(np.ravel(v)[0])
    except (TypeError, ValueError, IndexError):
        raise ValueError(f"obc_horizon must be a positive integer, not {v!r}") from None
    if h < 1 or h != np.ravel(v)[0]:
        raise ValueError(f"obc_horizon must be a positive integer, not {v!r}")
    return h


def _native_obc_options(model) -> dict:
    """``options_.occbin.obc_*`` lines of the .mod file that estimation reads: obc_method, obc_horizon, obc_selection, obc_formulation,
    obc_horizon_max (and obc_order / obc_cubature, which it refuses); see ``pydyn.obc_options``."""
    return _op.native_options(model, ESTIMATION_NATIVE)


def _same_setting(a, b):
    """Whether two option values are the same (None and empty are)."""
    empty = [x is None or (not isinstance(x, str) and np.size(x) == 0) for x in (a, b)]
    if any(empty):
        return all(empty)
    return np.array_equal(np.asarray(a), np.asarray(b))


def _occbin_ivf_shocks(self, mapping):
    """:func:`pydyn.occbin_filter.ivf_shocks` for this estimation: a shock has a variance if the model gives it one or it is estimated."""
    variance = np.diag(np.array(self.model.Sigma_e, float)) != 0
    for _, k, _ in self._groups["vx"]:
        variance[k] = True
    try:
        return _of.ivf_shocks(self.model, variance, mapping, list(self.varobs))
    except _of.OccbinError as exc:
        raise EstimationError(str(exc)) from None


OccbinEstimation._ivf_shocks = _occbin_ivf_shocks


def _occbin_smoother_method(self, theta, inversion_filter=None, _no_init_states=False, want_V=False):
    """OccBin smoother at ``theta`` (Dynare's ``calib_smoother``/``estimation(smoother)`` with
    OccBin): the piecewise Kalman smoother (``occbin.DSGE_smoother``), or the inversion filter when
    ``smoother_inversion_filter`` is set (or ``inversion_filter=True``). Returns
    :class:`pydyn.occbin_filter.OccbinSmootherResult` (deviations from the steady state in
    declaration order; ``.ys`` the steady state)."""
    theta = np.asarray(theta, float)
    o = self.options
    ivf = self.occbin_options["smoother.inversion_filter"] if inversion_filter is None else inversion_filter
    if self.obc_filter == "enkf" and not inversion_filter:
        from . import enkf_estimation
        return enkf_estimation.smoother(self, theta)
    if self.obc_filter == "particle" and not inversion_filter:
        raise NotImplementedError("obc_filter='particle' has no smoother: run_filter(theta).filtered holds the filtered means; for "
                                  "smoothed values use obc_filter='enkf'")
    Q, Hm = self.covariances(theta)
    ob = self.occbin_at(theta)
    if ivf:
        mapping = getattr(self, "ivf_mapping", None)
        if mapping is None:
            mapping = self._ivf_shocks(None)
        res = _of.inversion_filter(ob, self.data, self._obs_decl, mapping, self.occbin_options,
                                   solver=self._news_solver(ob), check=False,
                                   initial_state=_of.period0_state(self.model, ob.ys, ob.params), **self._rng_kw())
        return _of.inversion_filter_smoother(res, ob.ys, _of.smoothed_shock_columns(self.model, mapping), ob.n_exo)
    if self._obc_method != "occbin":
        raise EstimationError(_PKF_NEWS_MSG)
    Y = self._observations(ob)
    a0 = None
    if self._groups["i"] and not _no_init_states:
        # estimate_initial_states_endogenous_prior: the period-0 state is the 'init' entries of theta (DsgeSmoother.m with OccBin,
        # lik_init = 2, Harvey_scale_factor = 0): the classical smoother starts from the estimated initial states
        a0 = self._init_state_deviation(theta, ob.ys)
    else:
        a0 = self._filter_initial_state(ob.ys, ob.params)
    return _of.occbin_smoother(ob, Y, Q, Hm, self._obs_decl, self.occbin_options, self._data_index,
                               lik_init=int(o["lik_init"]), qz_criterium=o["qz_criterium"],
                               Harvey_scale_factor=o["Harvey_scale_factor"], kalman_tol=o["kalman_tol"], initial_state=a0, want_V=want_V,
                               Qvec=self._qvec(Q), first_date=getattr(self, "first_date", None), final=self._is_periodic_final(theta))


def _occbin_shock_decomposition_method(self, theta, smoother_result=None, tinit=1, forecast_periods=None):
    """OccBin shock decomposition at ``theta`` (occbin.shock_decomposition): see
    :func:`pydyn.occbin_filter.occbin_shock_decomposition`."""
    sm = self.occbin_smoother(theta) if smoother_result is None else smoother_result
    ob = self.occbin_at(theta)
    m = self.model
    if forecast_periods is None:                   # the setting of the .mod file, which this decomposition refuses
        from .forecast_decomp import forecast_periods as number
        from .options import matlab_option
        ahead = number(matlab_option(m, "shock_decomp.forecast_periods"))
    else:
        ahead = forecast_periods
    return _of.occbin_shock_decomposition(sm, ob.P, ob.Q, m.endo_names, m.exo_names, tinit=tinit, forecast_periods=ahead)


def _occbin_smoother_unconditional(self, theta):
    """``occbin.DSGE_smoother`` as ``draw_init_state_from_smoother.m`` runs it: ``lik_init = 1``, no estimated initial states, smoothed
    state uncertainty."""
    theta = np.asarray(theta, float)
    o = self.options
    Q, Hm = self.covariances(theta)
    ob = self.occbin_at(theta)
    Y = self._observations(ob)
    return _of.occbin_smoother(ob, Y, Q, Hm, self._obs_decl, self.occbin_options, self._data_index, lik_init=1,
                               qz_criterium=o["qz_criterium"], Harvey_scale_factor=o["Harvey_scale_factor"], kalman_tol=o["kalman_tol"],
                               want_V=True, initial_state=self._filter_initial_state(ob.ys, ob.params), Qvec=self._qvec(Q), first_date=getattr(self, "first_date", None))


OccbinEstimation._occbin_smoother_unconditional = _occbin_smoother_unconditional
OccbinEstimation.occbin_smoother = _occbin_smoother_method
OccbinEstimation.smoother = _occbin_smoother_method
OccbinEstimation.occbin_shock_decomposition = _occbin_shock_decomposition_method
