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

import numpy as np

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

        def field(s, path):
            cur = s
            for p in path:
                if not isinstance(cur, Struct) or p not in cur:
                    raise _matlab_error(f"reference to non-existent field '{p}'")
                cur = cur[p]
            return np.asarray(farr(cur), float).ravel()

        try:
            if ft == "unconditional":
                means = {i: field(src, ("Mean", endo[i])) for i in i_var}
                cexo = None
            else:
                means = {i: field(src, ("cond", "Mean", endo[i])) for i in i_var}
                cexo = [field(src, ("controlled_exo_variables", "Mean", e)) for e in exo]
            z = forecast_decomposition(res.smoothed, res.shocks, res.G, res.H, ft, i_var, means,
                                       np.asarray(res.SteadyState, float).ravel(),
                                       init_state=int(self.opt("shock_decomp.init_state", 0) or 0), controlled_exo=cexo)
        except ForecastDecompositionError as exc:
            raise _matlab_error(str(exc)) from None
        self._sd_forecast_length = len(means[i_var[0]])
        if ps == "calibration":
            self._sd_check_start(res, means, endo, ft)
        cur = self.oo_.get("forecast_shock_decomposition")
        self.set_oo("forecast_shock_decomposition", R.struct_set(cur if isinstance(cur, Struct) else Struct(), ft, R.mat(z)))
        self.unrefuse("oo_", ["forecast_shock_decomposition"])
        self._decomp_info(f"forecast.{ft}.parameter_set", ps)

    def _sd_check_start(self, res, means, endo, kind):
        """Warn when the forecast that is decomposed does not continue the sample: the paths of oo_.forecast against the
        forecast from the last smoothed state; a conditional forecast holds its starting values, the first of each path."""
        from .forecast_decomp import continued, warn_other_start
        eh = self.M_.get("endo_histval")
        histval = eh is not None and np.size(farr(eh)) > 0
        ys = np.asarray(res.SteadyState, float).ravel()
        if res.loglinear:                                    # the forecast is in logs
            from .perturbation import log_mask
            ys = np.where(log_mask(self.model), np.log(np.where(ys > 0, ys, 1.0)), ys)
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
            warn_other_start(gap, [endo[i] for i in idx], when, histval, self._sd_forecast_length, kind,
                             trends=bool(np.any(res.TrendCoeffs)))
