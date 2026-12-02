# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# Behaviour and fields follow Dynare 7.2 (matlab/+conditional_forecasts/{run, plot}.m and the driver lines that
# preprocessor/src/ComputingTasks.cc writes for conditional_forecast, conditional_forecast_paths and
# plot_conditional_forecast; Copyright (C) Dynare Team, GPL-3.0-or-later).
"""``conditional_forecast`` and ``plot_conditional_forecast`` on the live workspace of :mod:`pydyn.results`.

The numerics are :func:`pydyn.forecast.conditional_forecast`; this module is the statement-level glue: the paths of
the latest ``conditional_forecast_paths`` block before the statement, ``options_cond_fcst_`` (which Dynare's driver
never resets: an option given to an earlier ``conditional_forecast`` stays for the later ones), the parameter set
(calibration, or a vector of the last ``estimation``), the shared random stream (two sets of ``replic`` draws of
``randn(n_exo, periods)``, in Dynare's order), and ``oo_.conditional_forecast``.  Nothing is drawn."""
from __future__ import annotations

import warnings

import numpy as np

from .matlab import Cell, Struct, Unsupported, farr, _F


def _R():
    from . import results
    return results


def _num(x):
    return float(np.asarray(farr(x), float).ravel()[0])


def _option_value(v):
    """A value of the preprocessor's option JSON as the driver assigns it to ``options_cond_fcst_``."""
    R = _R()
    if isinstance(v, dict) and "symbol_list" in v:
        return R.cellstr(v["symbol_list"])
    if isinstance(v, bool):
        return np.bool_(v)
    if isinstance(v, (int, float)):
        return _F(float(v))
    if isinstance(v, str):
        return v
    raise Unsupported(f"conditional_forecast: the option value {v!r} is not supported", "function")


class ConditionalForecastMixin:
    # ------------------------------------------------------------------ options_cond_fcst_
    def _cf_update_options(self, st):
        """``options_list.writeOutput(output, "options_cond_fcst_")``: assignments that accumulate over the statements."""
        R = _R()
        cur = self.vars.get("options_cond_fcst_")
        if not isinstance(cur, Struct):
            cur = R.rstruct("options_cond_fcst_")
        for key, v in (st.get("options") or {}).items():
            cur = R.struct_set(cur, key, _option_value(v))
        self.vars["options_cond_fcst_"] = cur
        return cur

    def _cf_paths(self):
        """The latest ``conditional_forecast_paths`` block before the current statement: ``{variable: values}`` with NaN
        where a period is not constrained (``constrained_paths_ = NaN(n, L)``, then the assignments in order)."""
        R = _R()
        m = self.model
        k0 = self.last_k if self.last_k is not None else len(m.statements)
        for k in range(k0 - 1, -1, -1):
            st = m.statements[k]
            if st["statementName"] == "conditional_forecast_paths":
                break
        else:
            raise R.ResultsError("conditional_forecast: no conditional_forecast_paths block before the statement "
                                 "(Dynare: constrained_paths_ is undefined)")
        vals = m._stmt_values.get(id(st), {})
        paths = st["paths"]
        L = max(int(v["period2"]) for p in paths for v in p["values"])
        out = {}
        for i, p in enumerate(paths):
            row = np.full(L, np.nan)
            for j, v in enumerate(p["values"]):
                row[int(v["period1"]) - 1:int(v["period2"])] = np.asarray(vals[(i, j)], float)
            out[p["var"]] = row
        return out

    # ------------------------------------------------------------------ the statement
    def st_conditional_forecast(self, st):
        from .forecast import conditional_forecast
        R = _R()
        opts = self._cf_update_options(st)
        self.pull()
        m = self.model

        def get(path, default=None):
            cur = opts
            for part in path.split("."):
                if not isinstance(cur, Struct) or part not in cur:
                    return default
                cur = cur[part]
            return default if (isinstance(cur, np.ndarray) and cur.size == 0) else cur

        pset = get("parameter_set")
        if pset is None:
            for name, key in (("posterior_mode", "posterior_mode"), ("mle_mode", "mle_mode")):
                if name in self.oo_:
                    pset = key
                    break
            else:
                raise R.ResultsError("conditional_forecast: No valid parameter set found")
        if not isinstance(pset, str):
            raise Unsupported("conditional_forecast: a numerical parameter_set", "function")
        controlled = get("controlled_varexo")
        controlled = [str(x) for x in controlled.items] if isinstance(controlled, Cell) else \
            ([controlled] if isinstance(controlled, str) else [])
        periods = int(_num(get("periods", 40)))
        replic = int(_num(get("replic", 5000)))
        conf_sig = _num(get("conditional_forecast.conf_sig", 0.8))
        paths = self._cf_paths()
        kw = {}
        if pset != "calibration":
            ctx = getattr(self, "_est_ctx", None)
            if ctx is None:
                raise R.ResultsError(f"conditional_forecast: parameter_set={pset} needs an estimation before the statement")
            if self.opt_flag("prefilter"):
                raise R.ResultsError("MATLAB error in the .mod file: conditional_forecast: Conditional forecasting does "
                                     "not support the prefiltering option")
            kw.update(estimation=ctx["est"], mode=ctx["mode"], mcmc=ctx["mc"])
        else:
            eh = self.M_.get("endo_histval")
            eh = None if eh is None else np.asarray(farr(eh), float)
            if eh is not None and eh.size:
                kw["y0"] = eh.reshape(-1, order="F")[:m.n_endo]        # y0 = M_.endo_histval (indexed by order_var)
            self._cf_calibration_ready()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cf = conditional_forecast(m, paths, controlled, parameter_set=pset, periods=periods, replic=replic,
                                          conf_sig=conf_sig, rng=self.rng, **kw)
        except (NotImplementedError, ValueError, KeyError) as exc:
            raise R.ResultsError(f"conditional_forecast: {exc}") from None
        except Exception as exc:                               # SmootherError and the like
            if type(exc).__name__ in ("SmootherError", "EstimationError"):
                raise R.ResultsError(f"conditional_forecast: {exc}") from None
            raise
        self._store_cf(cf)

    def _cf_calibration_ready(self):
        R = _R()
        dr = self.oo_.get("dr")
        if not isinstance(dr, Struct) or "ghx" not in dr:
            raise R.ResultsError("MATLAB error in the .mod file: You need to call stoch_simul before conditional_forecast")

    def _store_cf(self, cf):
        R = _R()
        out = R.rstruct("oo_.conditional_forecast")
        # constrained_vars = oo_.dr.inv_order_var(constrained_vars): indexing a row vector gives a row
        out["controlled_variables"] = R.row(np.asarray(cf.controlled_variables_index, float) + 1)
        out["instruments"] = R.cellstr(cf.instruments)
        cond = R.rstruct("oo_.conditional_forecast.cond")
        cond["Mean"] = self._cf_fields("oo_.conditional_forecast.cond.Mean", cf.cond["Mean"], R.col)
        cond["ci"] = self._cf_fields("oo_.conditional_forecast.cond.ci", cf.cond["ci"], R.mat)
        out["cond"] = cond
        ex = R.rstruct("oo_.conditional_forecast.controlled_exo_variables")
        ex["Mean"] = self._cf_fields("oo_.conditional_forecast.controlled_exo_variables.Mean",
                                     cf.controlled_exo_variables["Mean"], R.col)
        ex["ci"] = self._cf_fields("oo_.conditional_forecast.controlled_exo_variables.ci",
                                   cf.controlled_exo_variables["ci"], R.mat)
        out["controlled_exo_variables"] = ex
        unc = R.rstruct("oo_.conditional_forecast.uncond")
        unc["Mean"] = self._cf_fields("oo_.conditional_forecast.uncond.Mean", cf.uncond["Mean"], R.col)
        unc["ci"] = self._cf_fields("oo_.conditional_forecast.uncond.ci", cf.uncond["ci"], R.mat)
        out["uncond"] = unc
        g = R.rstruct("oo_.conditional_forecast.graph")
        g["title"] = cf.graph["title"]
        g["fname"] = self.M_["fname"]
        out["graph"] = g
        self.set_oo("conditional_forecast", out)

    @staticmethod
    def _cf_fields(tag, d, conv):
        R = _R()
        s = R.rstruct(tag)
        for name, x in d.items():
            s[name] = conv(x)
        return s

    # ------------------------------------------------------------------ plot_conditional_forecast
    def st_plot_conditional_forecast(self, st):
        """``conditional_forecasts.plot(var_list_, periods, options_, oo_)``: the checks of the function, then one figure per
        variable (``build_figure``) unless graphs are off."""
        R = _R()
        self.pull()
        cf = self.oo_.get("conditional_forecast")
        if not isinstance(cf, Struct):
            raise R.ResultsError("MATLAB error in the .mod file: Can't find conditional forecasts")
        names = [str(x) for x in (st.get("symbol_list") or [])]
        self.vars["var_list_"] = R.cellstr(names)
        if not names:
            raise R.ResultsError("MATLAB error in the .mod file: index (_,1): out of bound; value 1 out of bound 0")
        for v in names:
            for part in ("Mean", "ci"):
                for grp in ("cond", "uncond"):
                    if v not in cf[grp][part]:
                        raise R.ResultsError(f"MATLAB error in the .mod file: invalid use of undefined value: {v}")
        per = st.get("periods")
        if per is None:
            per = (st.get("options") or {}).get("periods")
        self.fig_conditional_forecast(cf, names, None if per is None else int(_num(per)))

    # ------------------------------------------------------------------ simult_
    def _simult_higher(self, M, o, y0, dr, ex, iorder):
        """simult_.m at order 2 (with or without pruning) and order 3 with pruning: the recursions of that file, on the rule's
        matrices as the dr struct holds them (rows in decision-rule order)."""
        if bool(_num(o.get("loglinear", 0))) and not bool(_num(o.get("logged_steady_state", 0))):
            raise Unsupported("simult_ at order 2 or 3 with loglinear", "function")
        pruning = bool(_num(o.get("pruning", 0)))
        ex = np.atleast_2d(np.asarray(farr(ex), float))
        y0 = np.asarray(farr(y0), float).reshape(-1, 1)
        ys = np.asarray(farr(dr["ys"]), float).reshape(-1)
        ov = np.asarray(farr(dr["order_var"]), float).ravel().astype(int) - 1
        nst, nsp, ml = int(_num(M["nstatic"])), int(_num(M["nspred"])), int(_num(M["maximum_lag"]))
        nexo = int(_num(M["exo_nbr"]))

        def mat(name):
            return np.asarray(farr(dr[name]), float).reshape(len(ov), -1, order="F") if name in dr else None
        ghx, ghu = mat("ghx"), mat("ghu")
        ghxx, ghxu, ghuu = mat("ghxx"), mat("ghxu"), mat("ghuu")
        ghs2 = np.asarray(farr(dr["ghs2"]), float).reshape(-1)
        k2 = ov[nst:nst + nsp]
        iters = ex.shape[0]
        y = np.zeros((y0.shape[0], iters + ml))
        y[:, 0] = y0[:, 0]

        def kr(A, *Bs):
            v = Bs[0].reshape(-1, 1)
            for B in Bs[1:]:
                v = np.kron(v, B.reshape(-1, 1))
            return A @ v
        if iorder == 2:
            const = (ys[ov] + .5 * ghs2).reshape(-1, 1)
            y1 = y0[:, 0].copy()
            for i in range(1, iters + ml):
                u = ex[i - 1].reshape(-1, 1)
                if pruning:
                    yh1 = (y1[k2] - ys[k2]).reshape(-1, 1)
                    yh2 = (y[k2, i - 1] - ys[k2]).reshape(-1, 1)
                else:
                    yh1 = yh2 = (y[k2, i - 1] - ys[k2]).reshape(-1, 1)
                y[ov, i] = (const + ghx @ yh2 + ghu @ u + kr(.5 * ghxx, yh1, yh1) + kr(.5 * ghuu, u, u)
                            + kr(ghxu, yh1, u)).ravel()
                if pruning:
                    y1[ov] = (ys[ov].reshape(-1, 1) + ghx @ yh1 + ghu @ u).ravel()
            return y
        ghxxx, ghxxu, ghxuu, ghuuu = mat("ghxxx"), mat("ghxxu"), mat("ghxuu"), mat("ghuuu")
        ghxss, ghuss = mat("ghxss"), mat("ghuss")
        if not pruning:                   # the k_order_simul mex-file: the full third-order polynomial of the previous state
            ghs2c = ghs2.reshape(-1, 1)
            for i in range(1, iters + ml):
                u = ex[i - 1].reshape(-1, 1)
                yh = (y[k2, i - 1] - ys[k2]).reshape(-1, 1)
                y[ov, i] = (ys[ov].reshape(-1, 1) + ghx @ yh + ghu @ u + .5 * (kr(ghxx, yh, yh) + kr(ghuu, u, u)
                            + 2 * kr(ghxu, yh, u) + ghs2c)
                            + (kr(ghxxx, yh, yh, yh) + kr(ghuuu, u, u, u)
                               + 3 * (kr(ghxxu, yh, yh, u) + kr(ghxuu, yh, u, u) + ghxss @ yh + ghuss @ u)) / 6).ravel()
            return y
        yh1 = (y0[k2, 0] - ys[k2]).reshape(-1, 1)
        yh2 = np.zeros((nsp, 1))
        yh3 = np.zeros((nsp, 1))
        ghs2c = ghs2.reshape(-1, 1)
        for i in range(1, iters + ml):
            u = ex[i - 1].reshape(-1, 1)
            gyy, guu, gyu = kr(ghxx, yh1, yh1), kr(ghuu, u, u), kr(ghxu, yh1, u)
            gyy12, gy2u = kr(ghxx, yh1, yh2), kr(ghxu, yh2, u)
            gyyy, guuu = kr(ghxxx, yh1, yh1, yh1), kr(ghuuu, u, u, u)
            gyyu, gyuu = kr(ghxxu, yh1, yh1, u), kr(ghxuu, yh1, u, u)
            yh3 = ghx @ yh3 + gyy12 + gy2u + (gyyy + guuu + 3 * (gyyu + gyuu + ghxss @ yh1 + ghuss @ u)) / 6
            yh2 = ghx @ yh2 + .5 * (gyy + guu + 2 * gyu + ghs2c)
            yh1 = ghx @ yh1 + ghu @ u
            y[ov, i] = (ys[ov].reshape(-1, 1) + yh1 + yh2 + yh3).ravel()
            yh1, yh2, yh3 = yh1[nst:nst + nsp], yh2[nst:nst + nsp], yh3[nst:nst + nsp]
        return y

    def fn_k_order_simul(self, args, nargout):
        """``y = k_order_simul(order, nstatic, npred, nboth, nfwrd, exo_nbr, y_start, shocks, ys, dr, pruning)`` (the mex-file of
        Dynare's k-order code): rows in decision-rule order, ``y_start`` and ``ys`` in that order, ``shocks`` is exo_nbr by T; the
        result has the initial column and one column per shock. Orders 2 and 3."""
        R = _R()
        if len(args) != 11 or not isinstance(args[9], Struct):
            raise Unsupported("k_order_simul(order, nstatic, npred, nboth, nfwrd, exo_nbr, y_start, shocks, ys, dr, pruning)",
                              "function")
        order = int(_num(args[0]))
        if order not in (2, 3):
            raise Unsupported(f"k_order_simul at order {order}: only orders 2 and 3 are available", "function")
        nst, npd, nbo = (int(_num(args[i])) for i in (1, 2, 3))
        dr = args[9]
        ov = np.asarray(farr(dr["order_var"]), float).ravel().astype(int) - 1
        y0 = np.empty(len(ov))
        y0[ov] = np.asarray(farr(args[6]), float).ravel()
        if not np.allclose(np.asarray(farr(args[8]), float).ravel(), np.asarray(farr(dr["ys"]), float).ravel()[ov]):
            raise Unsupported("k_order_simul with a steady state argument other than dr.ys(dr.order_var)", "function")
        M = Struct({"nstatic": float(nst), "nspred": float(npd + nbo), "maximum_lag": 1.0, "exo_nbr": float(_num(args[5]))})
        o = Struct({"pruning": float(bool(_num(args[10]))), "loglinear": 0.0})
        shocks = np.atleast_2d(np.asarray(farr(args[7]), float))
        y = self._simult_higher(M, o, y0, dr, shocks.T, order)
        return [R.mat(y[ov, :])]

    def fn_simult_(self, args, nargout):
        """``y_ = simult_(M_, options_, y0, dr, ex_, iorder)`` (matlab/stochastic_solver/simult_.m): first order only."""
        R = _R()
        if len(args) != 6 or not all(isinstance(a, Struct) for a in args[:2]) or not isinstance(args[3], Struct):
            raise Unsupported("simult_(M_, options_, y0, dr, ex_, iorder) needs the structs M_, options_ and dr", "function")
        M, o, dr = args[0], args[1], args[3]
        iorder = int(_num(args[5]))
        if iorder in (2, 3):
            return [R.mat(self._simult_higher(M, o, args[2], args[3], args[4], iorder))]
        if iorder != 1:
            raise Unsupported("simult_ at an order above 3 (it goes through the k_order_simul mex-file, which pydyn runs for "
                              "orders 2 and 3 only)", "function")
        loglin = bool(_num(o.get("loglinear", 0))) and not bool(_num(o.get("logged_steady_state", 0)))
        ex = np.atleast_2d(np.asarray(farr(args[4]), float))
        y0 = np.asarray(farr(args[2]), float)
        y0 = y0.reshape(-1, 1) if y0.ndim < 2 else y0
        ys = np.asarray(farr(dr["ys"]), float).reshape(-1, 1)
        if loglin:                       # dr.ys(k) = log(dr.ys(k)) for the variables but the lagged/leaded exogenous ones
            from .perturbation import log_mask
            k = log_mask(self.model)
            ys = ys.copy()
            ys[k] = np.log(ys[k])
        ov = np.asarray(farr(dr["order_var"]), float).ravel().astype(int) - 1
        ghx, ghu = np.asarray(farr(dr["ghx"]), float), np.asarray(farr(dr["ghu"]), float)
        nst, nsp, ml = int(_num(M["nstatic"])), int(_num(M["nspred"])), int(_num(M["maximum_lag"]))
        iters = ex.shape[0] if ex.size else 0
        y = np.zeros((y0.shape[0], iters + ml))
        y[:, 0] = y0[:, 0] - ys[:, 0]
        k2 = ov[nst:nst + nsp]
        eps = ghu @ ex.T if ghu.size else None
        for i in range(1, iters + ml):
            if ghu.size == 0:
                y[ov, i] = ghx @ y[k2, i - 1]
            elif ghx.size == 0:
                y[ov, i] = eps[:, i - 1]
            else:
                y[ov, i] = ghx @ y[k2, i - 1] + eps[:, i - 1]
        if ghx.size == 0 and ghu.size:
            y[ov, :] = eps
        return [R.mat(y + ys)]
