# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# Behaviour follows Dynare 7.2 (matlab/shock_decomposition/shock_decomposition.m; Copyright (C) Dynare Team,
# GPL-3.0-or-later).
"""``shock_decomposition(forecast_type=...)`` in the results layer: oo_.forecast_shock_decomposition.<type> and
oo_.shock_decomposition_info.forecast.<type>.parameter_set."""
from __future__ import annotations

import warnings

import numpy as np

from .dynare_bugs import dynare_bug
from .matlab import Cell, Struct, farr


def _R():
    from . import results
    return results


def _matlab_error(msg, prefix="shock_decomposition"):
    R = _R()
    return R.ResultsError(f"{prefix}: {msg}", matlab_message=msg)


class ForecastDecompMixin:
    def _sd_resolve_ps(self, kind):
        """options_.parameter_set, with the default of shock_decomposition.m (posterior mean, ML mode, posterior mode)."""
        ps = self.opt("parameter_set", None)
        if ps is not None and not (isinstance(ps, np.ndarray) and ps.size == 0):
            return ps
        for field, name in (("posterior_mean", "posterior_mean"), ("mle_mode", "mle_mode"), ("posterior", "posterior_mode")):
            if field in self.oo_:
                return name
        raise _matlab_error(("realtime_shock_decomposition" if kind == "realtime_shock_decomposition" else "shock_decomposition")
                            + ": option parameter_set is not specified and posterior mode is not available", kind)

    def _sd_forecast_periods(self, kind):
        """``options_.shock_decomp.forecast_periods`` (pydyn's own setting): the periods to add after the sample."""
        from .forecast_decomp import forecast_periods
        s = self.options_.get("shock_decomp")
        try:
            ahead = forecast_periods(s.get("forecast_periods") if isinstance(s, Struct) else None)
        except ValueError as exc:
            raise _R().ResultsError(f"{kind}: {exc}") from None
        if ahead and getattr(self.model, "occbin_constraints", None):
            raise _R().ResultsError(f"{kind}: options_.shock_decomp.forecast_periods is not supported in a model with occbin_constraints: "
                                    "these commands are linear, and the regimes after the sample would have to be worked out. In "
                                    "Python, append rows of NaN to the data and use OccbinEstimation.occbin_smoother and "
                                    "occbin_shock_decomposition")
        return ahead

    def _sd_forecast_inputs(self, ft):
        """The forecasts shock_decomposition.m looks up before the smoother (errors as in Dynare)."""
        R = _R()
        if ft not in ("unconditional", "conditional"):
            raise R.ResultsError(f"shock_decomposition: forecast_type={ft} is not supported by pydyn.dynare()")
        ps = self._sd_resolve_ps("shock_decomposition")
        if ft == "unconditional":
            if ps in ("calibration", "mle_mode"):
                if "forecast" not in self.oo_:
                    raise _matlab_error("Can't find unconditional forecasts in oo_.forecasts. Did you run the "
                                        + ("forecast command?" if ps == "calibration" else "ML estimation with the forecast option?"))
                uf = self.oo_["forecast"]
            else:
                if "MeanForecast" not in self.oo_:
                    raise _matlab_error("Can't find unconditional forecasts in oo_.MeanForecast. Did you run Bayesian "
                                        "estimation with the forecast option?")
                uf = self.oo_["MeanForecast"]
            return uf
        if "conditional_forecast" not in self.oo_:
            raise _matlab_error("Can't find conditional forecasts")
        return self.oo_["conditional_forecast"]

    def _sd_forecast(self, st, res, ft, ps):
        """The decomposition of the forecast of the chosen type (the smoother result ``res`` is the sample's)."""
        from .forecast_decomp import forecast_decomposition, ForecastDecompositionError
        from .matlab import BUILTINS
        R = _R()
        src = self._sd_forecast_inputs(ft)
        m = self.model
        names = [str(x) for x in (st.get("symbol_list") or [])] or list(m.endo_names[:int(self.M_["orig_endo_nbr"])])
        i_var = BUILTINS["varlist_indices"](self.I, [Cell(names, (len(names), 1)), self.M_["endo_names"]], 1)
        i_var = [int(x) - 1 for x in np.asarray(farr(i_var), float).ravel()]
        endo = list(m.endo_names)
        exo = list(m.exo_names)

        rep = getattr(m, "_replicate_dynare_bugs", False)

        def field(s, path, stop=True):
            cur = s
            for p in path:
                if not isinstance(cur, Struct) or p not in cur:
                    if not stop:
                        return None
                    raise _matlab_error(f"reference to non-existent field '{p}'")
                cur = cur[p]
            return np.asarray(farr(cur), float).ravel()

        ys = level = np.asarray(res.SteadyState, float).ravel()
        if res.loglinear and np.any(self._sd_log_ys(res) != level) and not dynare_bug("forecast-decomposition-loglinear", rep, m):
            ys = self._sd_log_ys(res)
        where = ("Mean",) if ft == "unconditional" else ("cond", "Mean")
        cexo = None
        if ft == "conditional":
            cexo = [field(src, ("controlled_exo_variables", "Mean", e), stop=False) for e in exo]
            known = [c for c in cexo if c is not None]
            if len(known) < len(exo) and (not known or dynare_bug("conditional-decomposition-all-shocks", rep, m)):
                field(src, ("controlled_exo_variables", "Mean", exo[[c is None for c in cexo].index(True)]))     # Dynare stops
            cexo = [np.zeros_like(known[0]) if c is None else c for c in cexo]
        stored = {i: field(src, where + (endo[i],), stop=False) for i in range(len(endo))}
        path, added = self._sd_run_forecast(ft, ps, stored)
        means = {i: x for i, x in stored.items() if x is not None and i in i_var}
        rest = [i for i in range(len(endo)) if i not in means]
        # the smoothed variables of a decomposition are deviations from their means and trends; an estimation puts these into its forecasts
        trends = {} if added is None else {i: added[:, i] for i in range(len(endo)) if np.any(added[:, i])}
        if any(i in means for i in trends) and dynare_bug("forecast-decomposition-trend", rep, m):
            trends = {}
        means = {i: x - trends[i] if i in trends else x for i, x in means.items()}
        own = {}
        if rest and any(x is not None for x in stored.values()):
            own = self._sd_other_forecasts(ft, stored, rest, path, rep)
            own = {i: x - trends[i] if i in trends else x for i, x in own.items()}
            # Dynare: zero for the variables that are not in the list, an error for those of the list that the forecast does not hold
            if (any(i in i_var for i in rest) or any(np.any(np.abs(x - ys[i]) > 1e-14 * max(1.0, abs(ys[i]))) for i, x in own.items())) and \
                    dynare_bug("forecast-decomposition-list", rep, m):
                own = {}
        for i in i_var:
            if i not in means and i not in own:
                field(src, where + (endo[i],))
        try:
            z = forecast_decomposition(res.smoothed, res.shocks, res.G, res.H, ft, i_var + sorted(set(own) - set(i_var)), {**means, **own}, ys,
                                       init_state=int(self.opt("shock_decomp.init_state", 0) or 0), controlled_exo=cexo)
        except ForecastDecompositionError as exc:
            raise _matlab_error(str(exc)) from None
        means = {i: means[i] if i in means else own[i] for i in i_var}
        self._sd_forecast_length = len(means[i_var[0]])
        if ps == "calibration":
            self._sd_check_start(res, means, endo, ft)
        if self.opt_flag("shock_decomp.with_epilogue"):
            augment, zss = self._epilogue_augment(zss=res.SteadyState)
            z = augment(z)
            self._epilogue_info(zss)
        cur = self.oo_.get("forecast_shock_decomposition")
        self.set_oo("forecast_shock_decomposition", R.struct_set(cur if isinstance(cur, Struct) else Struct(), ft, R.mat(z)))
        self.unrefuse("oo_", ["forecast_shock_decomposition"])
        self._decomp_info(f"forecast.{ft}.parameter_set", ps)

    def _sd_log_ys(self, res):
        """The steady state in the units of the smoothed variables and of the forecasts: logs under loglinear, but levels for the
        auxiliary variables of exogenous leads and lags."""
        ys = np.asarray(res.SteadyState, float).ravel()
        if res.loglinear:
            from .perturbation import log_mask
            ys = np.where(log_mask(self.model), np.log(np.where(ys > 0, ys, 1.0)), ys)
        return ys

    def _sd_run_forecast(self, ft, ps, stored):
        """``(path, added)`` of the forecast of this run that is in ``stored``, one column per variable: the path itself, and the trends
        and data means that it holds (None: none).  ``(None, None)`` when the forecast in oo_ is another one, or was changed."""
        key = "conditional_forecast" if ft == "conditional" else "forecast" if ps in ("calibration", "mle_mode") else "MeanForecast"
        run = self.__dict__.get("_sd_paths", {}).get(key)
        if run is None:
            return None, None
        if "smoothed" in run:                            # estimation(forecast=N) at the mode: its smoother and horizon
            from .forecast import forecast_at
            from .options import linear_rules
            try:
                with warnings.catch_warnings(), linear_rules(self.model):
                    warnings.simplefilter("ignore")
                    fc = forecast_at(self.model, smoothed=run["smoothed"], horizon=run["horizon"], var_list=list(self.model.endo_names),
                                     shift_bands=True)
            except (NotImplementedError, ValueError, KeyError):
                return None, None
            run = {"mean": fc.path + fc.added, "added": fc.added}
        path = run["mean"]
        for i, x in stored.items():
            if x is not None and (len(x) != len(path) or np.any(np.abs(x - path[:, i]) > 1e-9 * np.maximum(1, np.abs(x)))):
                return None, None
        return path, run.get("added")

    def _sd_other_forecasts(self, ft, stored, rest, path, replicate=False):
        """``{index: path}`` for the variables ``rest``: what the stored forecast holds, else the path of the same run (from the
        same starting state, with the same rules).  NaN, with a warning, where neither is there."""
        out = {i: stored[i] for i in rest if stored[i] is not None}
        missing = [i for i in rest if i not in out]
        if not missing:
            return out
        if path is None:
            L = len(next(x for x in stored.values() if x is not None))
            path = np.full((L, len(stored)), np.nan)
            names = list(self.model.endo_names)
            from .dynare_bugs import warn_outer
            from .forecast_decomp import ForecastDecompositionWarning
            if not replicate:                                # (Dynare's zeros are taken)
                warn_outer(f"shock_decomposition(forecast_type={ft}): there is no forecast of {', '.join(names[i] for i in missing)}. The forecast in "
                           "oo_ was not computed in this run, or it was changed. These variables and their \"Initial values\" are NaN in the forecast "
                           "periods; the contributions of the shocks are given. To have all numbers, name the variables in the command that computes "
                           "the forecast.", ForecastDecompositionWarning, stacklevel=3, key="forecast_type-missing " + ft)
        out.update({i: path[:, i] for i in missing})
        return out

    def _sd_check_start(self, res, means, endo, kind):
        """Warn when the forecast that is decomposed does not continue the sample: the paths of oo_.forecast against the
        forecast from the last smoothed state; a conditional forecast holds its starting values, the first of each path."""
        from .forecast_decomp import continued, warn_other_start
        eh = self.M_.get("endo_histval")
        histval = eh is not None and np.size(farr(eh)) > 0
        ys = self._sd_log_ys(res)                            # under loglinear the forecast is in logs
        idx = list(means)
        start = self.__dict__.get("_forecast_start")
        if kind == "conditional":
            own = np.array([np.asarray(means[i], float)[0] - ys[i] for i in idx])
            now = np.asarray(res.smoothed)[-1][idx]
            gap, size = np.abs(own - now), np.abs(ys[idx]) + np.abs(now)
        elif start is not None and start["other_mean"]:
            # order > 1 or varexo_det: the paths differ for other reasons too, so the starting values of the states are compared
            states = np.asarray(res.solution.state_var, int)
            a = start["y0"][states] - start["ys"][states]
            b, idx = np.asarray(res.smoothed)[-1][states], list(states)
            gap, size = np.abs(a - b), np.abs(ys[states]) + np.abs(b)
        else:
            path = continued(res.smoothed, res.shocks, res.G, len(means[idx[0]]))[0][len(res.smoothed):]
            own = np.array([np.asarray(means[i], float) - ys[i] for i in idx])
            gap = np.max(np.abs(own - path[:, idx].T), axis=1)
            size = np.abs(ys[idx]) + np.max(np.abs(path[:, idx]), axis=0)
        if gap.size and np.any(gap > 1e-7 * np.maximum(size, 1e-3)):
            last = self._sd_initial_date + (len(res.smoothed) - 1)
            when = str(last) if getattr(self, "_sd_sample_date", None) is not None else f"period {len(res.smoothed)}"
            trends = (np.any(res.TrendCoeffs) or res.options.get("prefilter")) and getattr(self.model, "_replicate_dynare_bugs", False)
            warn_other_start(gap, [endo[i] for i in idx], when, histval, self._sd_forecast_length, kind,
                             trends=bool(trends))
