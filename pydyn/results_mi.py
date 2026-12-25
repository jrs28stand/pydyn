# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Dynare's internal routines that ``.mod`` files call from MATLAB lines (``results`` mode): the model's own epilogue
function and the refusals that name what is missing."""
from __future__ import annotations

import numpy as np

from .declared import is_skew
from .matlab import MatlabError, Struct, Unsupported, farr
from .model import with_skewness


def _R():
    from . import results
    return results


class DynareObject:
    """A Dynare global that pydyn does not build in Dynare's layout (``estim_params_``, the estimation outputs ``dataset_``,
    ``bayestopt_`` ...): it can be passed on to the Dynare routines that pydyn provides, any other use is refused."""
    obj_kind = "dynare-object"

    def __init__(self, name, why):
        self.name, self.why = name, why

    def _refuse(self, what):
        from .matlab import Unsupported
        raise Unsupported(f"{self.name}{what}: pydyn does not build Dynare's {self.name} ({self.why})", "results")

    def get_field(self, name):
        self._refuse(f".{name}")

    def ml_index(self, args, brace):
        self._refuse("(...)")

    def snapshot(self):
        return self


_WHY_ESTIM = ("it can only be passed to dynare_estimation_init and initial_estimation_checks")


#: Dynare routines and globals that pydyn does not have, with the missing piece (sizes: Dynare 7.2's matlab/ files)
_MISSING = {
    "cherrypick": "Dynare's cherrypick.m (525 lines: it cuts equations out of the model's JSON, rewrites them and writes a "
                  "new .mod file) is not ported",
    "dyn_ols": "Dynare's dyn_ols (matlab/ols, about 1,800 lines with the equation parser of the JSON model and the "
               "dseries transformations, writing M_.params) is not ported",
    "sur": "Dynare's sur (matlab/ols/sur.m, 258 lines, on top of the equation parser of dyn_ols, about 1,800 lines) is not ported",
    "pooled_ols": "Dynare's pooled_ols (matlab/ols/pooled_ols.m, 236 lines, on top of the equation parser of dyn_ols, "
                  "about 1,800 lines) is not ported",
    "pooled_fgls": "Dynare's pooled_fgls (matlab/ols/pooled_fgls.m, 131 lines, on top of the equation parser of dyn_ols, "
                   "about 1,800 lines) is not ported",
    "surgibbs": "Dynare's surgibbs (235 lines, on top of the equation parser of dyn_ols) is not ported",
    "olsgibbs": "Dynare's olsgibbs (278 lines, on top of the equation parser of dyn_ols) is not ported",
}


class BayesTopt(DynareObject):
    """``bayestopt_`` as ``set_prior.m`` and ``dynare_estimation_init.m`` build it from the estimated_params block and the
    varobs declaration: the prior (``pshape``, ``p1``..``p7``, ``jscale``, ``name``), ``with_trend`` and the restricted state
    space (``mf0``, ``mf1``, ``mf2``, ``mfys``, ``smoother_*``; ``mf`` once a smoother has run).  Fields are computed when read;
    an assignment to a field or any other field is refused."""
    PRIOR_FIELDS = ("pshape", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "jscale", "name")
    STATE_FIELDS = ("mf0", "mf1", "mf2", "mfys", "smoother_var_list", "smoother_saved_var_list", "smoother_restrict_columns",
                    "smoother_mf")
    FIELDS = PRIOR_FIELDS + ("with_trend",) + STATE_FIELDS + ("mf",)

    def __init__(self, res):
        super().__init__("bayestopt_", "pydyn builds the fields " + ", ".join(self.FIELDS))
        self.res = res

    def get_field(self, name):
        if name not in self.FIELDS:
            self._refuse(f".{name}")
        if name in self.STATE_FIELDS or name == "mf":
            return self.res._mi_bayestopt(name)
        if not self.has_field(name):
            raise Unsupported(f"bayestopt_.{name}: the field does not exist at this point of the run", "results")
        return self.res._mi_bayestopt_prior(name)

    def has_field(self, name):
        if name == "mf":                                  # set by the smoother (dynare_estimation_1.m)
            return self.res._mi_smoother_ran()
        return name in self.FIELDS

    def field_names(self):
        return [f for f in self.FIELDS if self.has_field(f)]


class EstimParams(DynareObject):
    """``estim_params_``: the matrices the estimated_params statements executed so far build (var_exo, var_endo, corrx, corrn,
    param_vals in the driver's layout); the other uses are refused."""
    FIELDS = ("var_exo", "var_endo", "corrx", "corrn", "param_vals", "skew_exo")

    def __init__(self, res):
        super().__init__("estim_params_", "pydyn builds only the fields " + ", ".join(self.FIELDS))
        self.res = res

    def get_field(self, name):
        if name not in self.FIELDS:
            self._refuse(f".{name}")
        R = _R()
        m = self.res.model
        rows = {k: [] for k in self.FIELDS}
        ne = len(m.endo_names)
        for e in m.estimated_entries():
            vals = [e[k] for k in ("init_val", "lower_bound", "upper_bound")]
            tail = [float(e["prior_distribution"])] + [e[k] for k in ("mean", "std", "p3", "p4", "jscale")]
            if "param" in e:
                rows["param_vals"].append([m._ip[e["param"]] + 1] + vals + tail)
            elif is_skew(e):
                rows["skew_exo"].append([m._ix[e["var"]] + 1] + vals + tail)
            elif "var" in e:
                v = e["var"]
                if v in m._ix:
                    rows["var_exo"].append([m._ix[v] + 1] + vals + tail)
                else:
                    rows["var_endo"].append([m._ie[v] + 1] + vals + tail)
            else:
                a, b = e["var1"], e["var2"]
                if a in m._ix:
                    rows["corrx"].append([m._ix[a] + 1, m._ix[b] + 1] + vals + tail)
                else:
                    rows["corrn"].append([m._ie[a] + 1, m._ie[b] + 1] + vals + tail)
        width = {"corrx": 11, "corrn": 11}
        return R.mat(np.array(rows[name], float).reshape(len(rows[name]), width.get(name, 10)))

    def has_field(self, name):
        return name in self.FIELDS

    #: the columns after the index columns, as the keys of the estimated_params entries
    COLUMNS = ("init_val", "lower_bound", "upper_bound", "prior_distribution", "mean", "std", "p3", "p4", "jscale")

    def peek_field(self, name, raw=False):
        return self.get_field(name)

    def set_field(self, name, value):
        from .matlab import Unsupported
        raise Unsupported(f"estim_params_.{name}: only elements of its matrices can be assigned (estim_params_.{name}(i,j) = x)",
                          "results")

    def assign_sub(self, name, args, value):
        """``estim_params_.<name>(i,j) = x``: written into the estimated_params entry of row i, which the next estimation reads."""
        from .matlab import Unsupported, assign_index
        m = self.res.model
        old = np.asarray(farr(self.get_field(name)), float)
        new = np.asarray(farr(assign_index(old, args, value)), float)
        first = 2 if name in ("corrx", "corrn") else 1
        changed = () if new.shape != old.shape else np.argwhere(~((new == old) | (np.isnan(new) & np.isnan(old))))
        if new.shape != old.shape or any(j < first or j == first + 3 for _, j in changed):
            raise Unsupported(f"estim_params_.{name}: an assignment that changes its size, the index of a variable or the prior shape",
                              "results")
        m.estimated_entries()                                    # builds the list where the statements have not run one by one
        kind = {"param_vals": lambda e: "param" in e, "skew_exo": is_skew, "var_exo": lambda e: e.get("var") in m._ix and not is_skew(e),
                "var_endo": lambda e: "var" in e and e["var"] not in m._ix,
                "corrx": lambda e: e.get("var1") in m._ix, "corrn": lambda e: "var1" in e and e["var1"] not in m._ix}[name]
        rows = [k for k, e in enumerate(m.declared.estimated) if kind(e)]
        for i, j in changed:
            k = rows[i]
            m.declared.estimated[k] = {**m.declared.estimated[k], self.COLUMNS[j - first]: float(new[i, j])}


class MiMixin:
    def load_partitions(self):
        """``M_.exo_partitions``, ``endo_partitions``, ``param_partitions`` (the attributes of the declarations, written by the
        preprocessor's driver: the second run of :mod:`pydyn.submodels`) and ``M_.observed_exo_names``
        (set_observed_exogenous_variables.m).  Returns the new ``M_``."""
        if not getattr(self, "_mi_partitions", False):
            self._ensure_submodels("M_.*_partitions")
            self._mi_partitions = True
            M = self.M_
            ep = M.get("exo_partitions")
            if isinstance(ep, Struct) and "status" in ep:                      # observed exogenous variables
                names = list(M["exo_names"].items)
                st = ep["status"].items
                M["observed_exo_names"] = _R().cellstr([n for n, s in zip(names, st) if str(s).lower() == "observed"])
        return self.M_

    def reset_estim_params(self):
        if not isinstance(self.I.globals.get("estim_params_"), EstimParams):
            self.I.globals["estim_params_"] = EstimParams(self)

    def _mi_install(self):
        """The Dynare globals estim_params_ and bayestopt_ that the estimation drivers declare."""
        self.I.globals["estim_params_"] = EstimParams(self)
        self.I.globals["bayestopt_"] = BayesTopt(self)
        self.I.base.global_names |= {"estim_params_", "bayestopt_"}
        m = self.model
        if m.varobs:                                    # the driver's header: options_.varobs (cell column), options_.varobs_id (row)
            self.set_options("varobs", _R().cellstr(list(m.varobs)))
            self.set_options("varobs_id", _R().row([m._ie[v] + 1 for v in m.varobs]))
        vx = [str(v) for v in m.raw.get("varexobs", [])]
        if vx:                                          # observed exogenous variables (varexobs): names and declaration indices
            self.set_options("varexobs", _R().cellstr(vx))
            self.set_options("varexobs_id", _R().row([m._ix[v] + 1 for v in vx]))

    def _mi_layout(self):
        """The restricted state space of dynare_estimation_init (decision-rule order, 0-based): order_var, k2 (the union of the
        observed and the predetermined variables), the observed and the predetermined ones."""
        from .perturbation import dr_ordering
        m = self.model
        if not m.varobs:
            raise Unsupported("bayestopt_: the model has no varobs", "results")
        order_var, _sv, cnt = dr_ordering(m.lead_lag_incidence)
        inv = np.empty(m.n_endo, int)
        inv[order_var] = np.arange(m.n_endo)
        obs_decl = np.array([m._ie[v] for v in m.varobs], int)
        obs_dr = inv[obs_decl]
        nst = cnt["nstatic"]
        state_dr = np.arange(nst, nst + cnt["npred"] + cnt["nboth"])
        return order_var, inv, np.union1d(obs_dr, state_dr), obs_decl, obs_dr, state_dr

    def _mi_bayestopt(self, name):
        R = _R()
        _ov, inv, k2, obs_decl, obs_dr, state_dr = self._mi_layout()
        n = self.model.n_endo
        sel = self._selected_variables()
        if sel is None:
            k3 = np.arange(n)
        else:
            k3 = np.array(sorted(int(inv[i]) for i in sel[1]), int)       # dynare_estimation_init.m: k3 in dr order
        svl = np.union1d(k2, k3)                                           # smoother_var_list
        vals = {"mf0": np.searchsorted(k2, state_dr) + 1, "mf1": np.searchsorted(k2, obs_dr) + 1, "mf2": obs_dr + 1,
                "mfys": obs_decl + 1, "smoother_var_list": svl + 1, "smoother_mf": np.searchsorted(svl, obs_dr) + 1,
                "smoother_restrict_columns": np.searchsorted(svl, state_dr) + 1,
                "smoother_saved_var_list": np.searchsorted(svl, k3) + 1, "mf": obs_dr + 1}
        return R.col(np.asarray(vals[name], float))

    def _mi_smoother_ran(self):
        oo = self.oo_
        return any(k in oo for k in ("SmoothedVariables", "SmoothedShocks", "UpdatedVariables"))

    def _mi_bayestopt_prior(self, name):
        """The prior fields of ``bayestopt_`` (``set_prior.m``, ``dynare_estimation_init.m``): one entry per estimated parameter,
        shocks' standard deviations first (see :class:`pydyn.estimation.Estimation`)."""
        R = _R()
        m = self.model
        if name == "with_trend":
            return np.float64(0.0 if m.declared._trends_last is None else 1.0)
        if not m.estimated_entries():                     # dynare_estimation_init: all empty without estimated_params
            return R.empty()
        est = self._prior_estimation("bayestopt_")
        p = est.prior
        if name == "name":
            return R.cellstr(est.names)
        if name == "p5":
            from .smoother import prior_mode
            return R.col(np.asarray(prior_mode(p), float))
        if name == "jscale":
            js, _base = est.jscale()                      # NaN -> options_.mh_jscale (default 2.38/sqrt(n))
            return R.col(js)
        arr = {"pshape": p.shape, "p1": p.p1, "p2": p.p2, "p3": p.p3, "p4": p.p4, "p6": p.p6, "p7": p.p7}[name]
        return R.col(np.asarray(arr, float))

    def _missing(self, name, why):
        def refuse(args, nargout):
            raise Unsupported(f"{name}: {why}", "function")
        return refuse

    def _functions_mi(self):
        return {**{n: self._missing(n, w) for n, w in _MISSING.items()}, **self._functions_mi_()}

    def _functions_mi_(self):
        return {f"{self.name}.epilogue_dynamic": self.fn_epilogue_dynamic,
                "dynare_estimation_init": self.fn_dynare_estimation_init,
                "initial_estimation_checks": self.fn_initial_estimation_checks,
                "prior": self.fn_prior,
                "set_parameters_locally": self.fn_set_parameters_locally,
                "compute_moments_varendo": self.fn_compute_moments_varendo}

    def fn_compute_moments_varendo(self, args, nargout):
        """``oo_ = compute_moments_varendo('prior', options_, M_, oo_, estim_params_[, var_list_])``: Dynare removes
        ``oo_.PriorTheoreticalMoments`` and rebuilds it from the draws of ``prior_sampler`` (``<fname>/prior/draws``, written here
        as Dynare does; the draws come from :mod:`pydyn.prior_sampler`); the moments of the draws that solve go through the
        code of the posterior moments.  The posterior moments are those of the ``estimation`` command (``moments_varendo``)."""
        R = _R()
        if not args or not isinstance(args[0], str) or args[0].lower() not in ("prior", "posterior"):
            raise MatlabError("compute_moments_varendo:: Unknown type!")
        if args[0].lower() != "prior" or len(args) not in (5, 6) or not all(isinstance(a, Struct) for a in args[1:4]):
            raise Unsupported("compute_moments_varendo other than ('prior', options_, M_, oo_, estim_params_[, var_list_])")
        oo = args[3]
        if "PriorTheoreticalMoments" in oo:
            oo = oo.clone()
            del oo["PriorTheoreticalMoments"]
        self.pull()
        print("Estimation::compute_moments_varendo: I'm computing endogenous moments (this may take a while)... ")
        order = int(float(self.opt("order", 1) or 1))
        if order == 1:
            if self.opt_flag("one_sided_hp_filter"):
                print("Estimation::compute_moments_varendo: theoretical moments incompatible with one-sided HP filter. "
                      "Skipping computations.")
                return [oo][:max(nargout, 1)]
        elif not self.opt_flag("pruning"):
            print("Estimation::compute_moments_varendo: theoretical moments at order>1 require pruning. Skipping computations.")
            return [oo][:max(nargout, 1)]
        if len(args) == 6:
            vl = args[5]
            var_list = [str(v) for v in (vl.items if hasattr(vl, "items") and not isinstance(vl, dict) else list(vl))] \
                if not isinstance(vl, str) else [vl]
        else:
            var_list = list(self.model.varobs)          # nargin == 5: options_.varobs
        if not var_list:
            return [oo][:max(nargout, 1)]
        if order != 1:
            raise Unsupported("compute_moments_varendo('prior') at order > 1")
        est = self._prior_estimation("compute_moments_varendo")
        if not est.prior.is_bayesian:
            raise MatlabError("compute_moments_varendo: no prior")
        self._mi_state_space(est)
        self._set_prior(est)
        dsge = self._prior_theoretical_moments(est, var_list)
        oo = R.struct_set(oo, "PriorTheoreticalMoments",
                          R.struct_set(R.rstruct("oo_.PriorTheoreticalMoments"), "dsge", dsge))
        self.unrefuse("oo_", ["PriorTheoreticalMoments"])
        self.display_moment_tables(dsge, var_list, "prior")
        return [oo][:max(nargout, 1)]

    def fn_set_parameters_locally(self, args, nargout):
        """``M_ = set_parameters_locally(M_, xparam1)``: a copy of ``M_`` whose Sigma_e, Correlation_matrix and params are those of the
        estimated-parameter vector (ordered as dynare_estimation_init orders it); the live model is left alone."""
        R = _R()
        if len(args) != 2 or not isinstance(args[0], Struct):
            raise Unsupported("set_parameters_locally(M_, xparam1) with a struct M_ and a vector")
        if nargout > 1:
            raise MatlabError("set_parameters_locally: function called with too many outputs")
        M = args[0]
        ep = self.I.globals.get("estim_params_")
        if not isinstance(ep, EstimParams):
            raise Unsupported("set_parameters_locally: estim_params_ is not the one dynare_estimation_init declares")
        x = np.asarray(R.farr(args[1]), float).ravel(order="F")
        f = {k: np.asarray(R.farr(ep.get_field(k)), float) for k in EstimParams.FIELDS}
        nvx, nvn, ncx, ncn, nsx, npar = (f[k].shape[0] for k in ("var_exo", "var_endo", "corrx", "corrn", "skew_exo", "param_vals"))
        if x.size != nvx + nvn + ncx + ncn + nsx + npar:
            raise MatlabError("Index exceeds the number of array elements")
        Sigma = np.array(R.farr(M["Sigma_e"]), float)
        Corr = np.array(R.farr(M["Correlation_matrix"]), float)
        pairs = {(int(r[0]) - 1, int(r[1]) - 1) for r in f["corrx"]} | {(int(r[1]) - 1, int(r[0]) - 1) for r in f["corrx"]}
        for i, j in zip(*np.nonzero(~np.eye(Sigma.shape[0], dtype=bool) & (Sigma != 0))):
            if (i, j) not in pairs:
                raise Unsupported("set_parameters_locally with calibrated covariances of the shocks")
        for i in range(nvx):
            k = int(f["var_exo"][i, 0]) - 1
            Sigma[k, k] = x[i] ** 2
        o = nvx + nvn
        for i in range(ncx):
            k1, k2 = int(f["corrx"][i, 0]) - 1, int(f["corrx"][i, 1]) - 1
            Corr[k1, k2] = x[i + o]
            Corr[k2, k1] = Corr[k1, k2]
        o = nvx + nvn + ncx + ncn
        table = np.array(R.farr(M["Skew_e"]), float).reshape(-1, 4)
        for i in range(nsx):
            table = with_skewness(table, (int(f["skew_exo"][i, 0]),) * 3, float(x[o + i]))
        o += nsx
        params = np.array(R.farr(M["params"]), float).ravel(order="F")
        if npar:
            params[(f["param_vals"][:, 0] - 1).astype(int)] = x[o:]
        sd = np.diag(np.sqrt(np.diag(Sigma)))
        out = R.struct_set(M, "Sigma_e", R.mat(sd @ Corr @ sd))
        out = R.struct_set(out, "Correlation_matrix", R.mat(Corr))
        shape = np.asarray(R.farr(M["params"])).shape
        out = R.struct_set(out, "params", R.col(params) if shape[1:] == (1,) or shape[0] != 1 else R.row(params))
        return [self._with_csn(R.struct_set(out, "Skew_e", table))]

    def fn_dynare_estimation_init(self, args, nargout):
        """``[dataset_, dataset_info, xparam1, hh, M_, options_, oo_, estim_params_, bayestopt_, bounds] =
        dynare_estimation_init(var_list, fname, [], M_, options_, oo_, estim_params_, bayestopt_)``: runs what the
        ``estimation`` statement runs first (the options, the data, the estimated parameters); the structs M_, options_ and
        oo_ are the live ones, the data and prior objects are :class:`DynareObject` values."""
        import warnings
        from .estimation import Estimation, EstimationError
        R = _R()
        if len(args) != 8 or not all(isinstance(args[i], type(self.M_)) for i in (3, 4, 5)) \
                or args[3] is not self.M_ or args[4] is not self.options_ or args[5] is not self.oo_:
            raise Unsupported("dynare_estimation_init(var_list, fname, [], M_, options_, oo_, estim_params_, bayestopt_) with "
                              "the live M_, options_ and oo_")
        if nargout > 10:
            raise MatlabError("dynare_estimation_init: called with too many outputs")
        st = {"statementName": "estimation", "options": {}, "symbol_list": []}
        self.pull()                        # options_.x = ... lines of the file (options_.diffuse_filter = 1) before _refresh_options re-reads them
        self._refresh_options(st)
        kept_logged = self._estimation_init_logged()    # dynare_estimation_init.m does not undo it (a Dynare bug)
        self._init_filter_options()
        self.pull()
        self._estimation_order(st, "estimation")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est = Estimation(self.model)
        except (EstimationError, NotImplementedError) as exc:
            raise R.ResultsError(f"dynare_estimation_init: {exc}") from None
        if kept_logged:
            self._estimation_init_steady_from_logged("dynare_estimation_init", est.calibration(est.x0)["params"])
        self._mi_est = est
        if not self.opt_flag("dsge_var"):
            self.set_options("nobs", np.float64(float(est.nobs)))
        self._options_after_init(est)
        self._direct_init_options()
        self._mi_state_space(est)
        self._set_prior(est)
        self.push()
        why = "it is an internal object of dynare_estimation_init"
        outs = [DynareObject("dataset_", why), DynareObject("dataset_info", why), DynareObject("xparam1", why),
                DynareObject("hh", why), self.M_, self.options_, self.oo_, DynareObject("estim_params_", _WHY_ESTIM),
                DynareObject("bayestopt_", why), DynareObject("bounds", why)]
        return outs[:max(nargout, 1)]

    def _direct_init_options(self):
        """What a direct call of dynare_estimation_init.m leaves and ``estimation`` puts back: an unset first_obs becomes 1, and
        qz_criterium is the value of select_qz_criterium_value.m."""
        fo = self.opt("first_obs", None)
        if fo is None or (np.ndim(fo) == 0 and fo != fo):
            self.set_options("first_obs", np.float64(1.0))
        qz = self.opt("qz_criterium", None)
        if self.opt("lik_init", 1) != 1:
            if qz is None or qz <= 1:
                self.set_options("qz_criterium", np.float64(1 + 1e-6))
        elif qz is None:
            self.set_options("qz_criterium", np.float64(1 - 1e-6))

    #: sub-commands of ``prior`` and what pydyn does with them: they only display (plot, table, moments) or write the draws and
    #: moment distributions under ``<fname>/prior`` (simulate, moments(distribution), irfs(distribution), optimize)
    _PRIOR_WORDS = ("plot", "table", "moments", "simulate", "optimize", "moments(distribution)", "irfs(distribution)")

    def fn_prior(self, args, nargout):
        """The ``prior`` command (``matlab/cli/prior.m``): ``prior plot table moments simulate optimize moments(distribution)
        irfs(distribution)``.  What it leaves in the workspace is what ``dynare_estimation_init`` leaves (``oo_.prior``, the
        state-space fields of ``oo_.dr``, ``options_.varlist``, ``options_.number_of_observed_variables``); the sub-commands
        display (plot, table, moments, simulate, optimize) or write files under ``<fname>/prior`` (the prior draws of ``simulate``
        and ``moments(distribution)`` and the moments of the draws): see :mod:`pydyn.results_prior`."""
        R = _R()
        words = []
        for a in args:
            if not isinstance(a, str):
                raise MatlabError("prior: the arguments are the names of the sub-commands")
            words.append(a)
        if not words or words == ["help"]:
            return []
        m = self.model
        if not m.estimated_entries():
            self.warnings.append("No prior detected!")
            return []
        est = self._prior_estimation("prior")
        if not est.prior.is_bayesian:
            self.warnings.append("No prior detected!")
            return []
        me_prior = any((n.startswith("stderr ") and n[7:] not in m.exo_names)
                       or (n.startswith("corr ") and n[5:].split(",")[0].strip() not in m.exo_names) for n in est.names)
        if me_prior and not m.varobs:
            self.warnings.append("Prior detected on measurement erros, but no list of observed variables (varobs is missing)!")
            return []
        if not m.varobs:
            raise MatlabError("VAROBS statement is missing!")                  # dynare_estimation_init.m
        # dynare_estimation_init(M_.endo_names, M_.fname, 1, ...): the state space of the restricted problem and the prior fields
        self.set_options("varlist", R.cellstr(list(m.endo_names)))
        self._options_after_init(est)
        self._direct_init_options()
        self._mi_state_space(est)
        self._set_prior(est)
        self.push()
        if not any(w in self._PRIOR_WORDS for w in words):
            raise MatlabError("prior: Unexpected arguments!")
        self._run_prior_words(est, words)
        return []

    def fn_initial_estimation_checks(self, args, nargout):
        """``oo_ = initial_estimation_checks(objective_function, xparam1, dataset_, dataset_info, M_, estim_params_, options_,
        bayestopt_, bounds, oo_)`` after :meth:`fn_dynare_estimation_init`: the checks of initial_estimation_checks.m that
        pydyn has (:meth:`_initial_estimation_checks`), and the steady state at the initial parameters."""
        import warnings
        R = _R()
        est = getattr(self, "_mi_est", None)
        if est is None:
            raise Unsupported("initial_estimation_checks without a preceding dynare_estimation_init", "results")
        if len(args) != 10 or args[4] is not self.M_ or args[6] is not self.options_ or args[9] is not self.oo_:
            raise Unsupported("initial_estimation_checks with arguments other than the live M_, options_ and oo_", "results")
        self.pull()
        # the file may set options_.lik_init after dynare_estimation_init (the likelihood below is evaluated with it)
        li = self.opt("lik_init", None)
        if li is not None and np.ndim(li) == 0 and float(li) in (1, 2, 3, 4, 5):
            est.options["lik_init"] = int(float(li))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._initial_estimation_checks(est)
        if self.opt_flag("debug") and getattr(self, "_init_check_fval", None) is not None:
            self.set_oo("likelihood_at_initial_parameters", np.float64(self._init_check_fval))
        # check_steady_state_changes_parameters: the steady state at the current M_.params (not at the initial values)
        R = _R()
        exo = np.concatenate([np.asarray(farr(self.oo_[k]), float).ravel(order="F") if k in self.oo_ else np.zeros(0)
                              for k in ("exo_steady_state", "exo_det_steady_state")])
        ys, _ = self.evaluate_steady_state(farr(self.oo_["steady_state"]) if "steady_state" in self.oo_ else
                                           np.zeros(self.model.n_endo), exo[:self.model.n_exo],
                                           check=not self.opt_flag("diffuse_filter"))
        self.set_oo("steady_state", R.col(ys))
        self.push()
        return [self.oo_]

    def _set_restrict_fields(self):
        """oo_.dr.restrict_var_list and restrict_columns as dynare_estimation_init.m leaves them (k2 = union of the observed
        variables and the predetermined ones in decision-rule order; restrict_columns the places of the states in k2)."""
        from .perturbation import dr_ordering
        from .matlab import Struct
        R = _R()
        m = self.model
        if not m.varobs:
            return
        order_var, _sv, cnt = dr_ordering(m.lead_lag_incidence)
        inv = np.empty(m.n_endo, int)
        inv[order_var] = np.arange(m.n_endo)
        obs_dr = inv[np.array([m._ie[v] for v in m.varobs], int)]
        nst, npred, nboth = cnt["nstatic"], cnt["npred"], cnt["nboth"]
        state_dr = np.arange(nst, nst + npred + nboth)
        k2 = np.union1d(obs_dr, state_dr)
        nspred = int(float(self.M_["nspred"]))
        ic = np.searchsorted(k2, state_dr) + 1
        dr = self.oo_.get("dr")
        dr = R.rstruct("oo_.dr") if not isinstance(dr, Struct) else dr
        dr = R.struct_set(dr, "restrict_var_list", R.col(k2 + 1))
        dr = R.struct_set(dr, "restrict_columns", R.col(np.concatenate([ic, len(k2) + np.arange(1, nspred - (npred + nboth) + 1)])))
        self.set_oo("dr", dr)

    def _mi_state_space(self, est):
        """oo_.dr after dynare_estimation_init: set_state_space (order_var, inv_order_var) and the restricted state space
        (restrict_var_list: the union of observed and predetermined variables in decision-rule order; restrict_columns)."""
        from .perturbation import dr_ordering
        from .matlab import Struct
        R = _R()
        m = self.model
        order_var, _sv, cnt = dr_ordering(m.lead_lag_incidence)
        inv = np.empty(m.n_endo, int)
        inv[order_var] = np.arange(m.n_endo)
        obs_dr = inv[np.asarray(est._obs_decl, int)]
        nst, npred, nboth = cnt["nstatic"], cnt["npred"], cnt["nboth"]
        state_dr = np.arange(nst, nst + npred + nboth)
        k2 = np.union1d(obs_dr, state_dr)
        nspred = int(float(self.M_["nspred"]))
        ic = np.searchsorted(k2, state_dr) + 1
        dr = R.rstruct("oo_.dr")
        old = self.oo_.get("dr")
        if isinstance(old, Struct):
            dr.update(old)
        dr["order_var"] = R.col(order_var + 1)
        dr["inv_order_var"] = R.row(inv + 1)
        dr["restrict_var_list"] = R.col(k2 + 1)
        dr["restrict_columns"] = R.col(np.concatenate([ic, len(k2) + np.arange(1, nspred - (npred + nboth) + 1)]))
        self.set_oo("dr", dr)

    def fn_epilogue_dynamic(self, args, nargout):
        """``ds = <model>.epilogue_dynamic(params, ds)``: the epilogue variables added to (or updated in) the dseries by the
        definitions of the ``epilogue`` block (the preprocessor's file uses ``from d1 to d2 do ...`` of the dseries class; the
        evaluation is :class:`pydyn.epilogue.Epilogue`, which follows ``from.m``)."""
        from .dseries import DSeries
        from .epilogue import Epilogue
        if len(args) != 2 or not isinstance(args[1], DSeries):
            raise MatlabError(f"{self.name}.epilogue_dynamic: called with (params, ds) where ds is a dseries")
        ds = args[1]
        try:
            epi = Epilogue(self.model, mod_file=self.mod_file)
        except Exception as exc:                                    # an unreadable epilogue block
            raise Unsupported(f"{self.name}.epilogue_dynamic: cannot read the epilogue block ({exc})", "function") from None
        series = {nm: ds.data[:, i] for i, nm in enumerate(ds.names)}
        out = epi.dynamic(series, farr(args[0]).ravel())
        names = list(out)                      # Dynare's order (pydyn.epilogue)
        data = np.column_stack([out[n] for n in names])
        return [DSeries(data, names, ds.init)]
