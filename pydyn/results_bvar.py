# This file is part of pydyn.
#
# It follows matlab/+bvar/{density,forecast,irf,graph_init,toolbox}.m and matlab/read_variables.m of Dynare 7.2 (Copyright (C) 2003-2007
# Christopher Sims, Copyright (C) 2005-2026 Dynare Team, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The commands ``bvar_density``, ``bvar_forecast`` and ``bvar_irf`` of :func:`pydyn.dynare`, and the functions ``bvar.density``,
``bvar.forecast``, ``bvar.irf`` and ``bvar.toolbox`` in MATLAB lines.  The numbers are in :mod:`pydyn.bvar`; this module reads
``options_``, prints, draws the figures, writes ``<dname>/bvar_forecast/simulations.mat`` and ``<dname>/bvar_irf/simulations.mat`` and
fills ``oo_.bvar``.  See docs/BVAR.md."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import bvar as _b
from .matlab import Cell, MatlabError, Unsupported, scalar, _F
from .results_gsa import _Store as _FileStore

#: Places where Dynare 7.2 looks wrong and no ruling has been given yet: pydyn does as Dynare in both modes.  A key taken out of
#: this set gives the default mode the corrected behaviour; with ``replicate_dynare_bugs`` Dynare's behaviour stays.  See docs/BVAR.md.
AS_DYNARE = {
    "impact_factor_not_transposed",     # irf: the rows of the first response are the rows of the lower Cholesky factor, not its columns
    "irf_fields_swapped",               # irf: oo_.bvar.irf.<stat>.<variable>.<shock> holds the response of <shock> to the shock <variable>
    "one_draw_too_many",                # forecast: bvar_replic + 1 draws, of which the ordered ones are picked as if there were bvar_replic
    "explosive_share_called_percent",   # forecast: the message gives a share and calls it percent
    "one_period_not_averaged",          # forecast = 1: Mean, Median and Var hold one number per draw
    "first_obs_needed",                 # without first_obs the toolbox stops: the default of options_.first_obs is NaN
    "one_dummy_block_stops",            # one variable, one lag and bvar_prior_omega = 0: size() of a single dummy block has no third element
    "prefilter_not_in_realized_values",  # RMSE with prefilter: forecasts of demeaned series against series in levels
}


def _R():
    from . import results
    return results


class _Store(_FileStore):
    who = "bvar"


class BvarMixin:
    """The statements and functions of the toolbox."""

    # ------------------------------------------------------------------ statements, functions, Python calls
    def st_bvar_density(self, st):
        self.write_options(st.get("options"))
        self._bvar_density(_lags(st))

    def st_bvar_forecast(self, st):
        self.write_options(st.get("options"))
        self._bvar_forecast(_lags(st))

    def st_bvar_irf(self, st):
        self._bvar_irf(_lags(st), st["identification"])

    def bvar_density(self, maxnlags, **options):
        """``bvar_density(<options>) maxnlags;``"""
        return self._command("bvar_density", options, nlags=maxnlags)

    def bvar_forecast(self, nlags, **options):
        """``bvar_forecast(<options>) nlags;``"""
        return self._command("bvar_forecast", options, nlags=nlags)

    def bvar_irf(self, nlags, identification="Cholesky"):
        """``bvar_irf(nlags, identification);``"""
        return self._command("bvar_irf", {}, nlags=nlags, identification=identification)

    def _functions_bvar(self):
        def call(run, most):
            def f(args, nargout):
                if nargout or not 1 <= len(args) <= most:
                    raise MatlabError("Invalid call to " + run.__name__[6:])
                self.pull()
                run(_integer(args[0]), *[str(a) for a in args[1:]])
                return []
            return f
        return {"bvar.density": call(self._bvar_density, 1), "bvar.forecast": call(self._bvar_forecast, 1),
                "bvar.irf": call(self._bvar_irf, 2), "bvar.toolbox": self.fn_bvar_toolbox}

    def fn_bvar_toolbox(self, args, nargout):
        """``[ny, nx, posterior, prior, forecast_data] = bvar.toolbox(nlags)``."""
        if len(args) != 1 or nargout > 5:
            raise MatlabError("Invalid call to toolbox")
        self.pull()
        R = _R()
        ny, nx, post, pri, future = self._bvar_toolbox(_integer(args[0]))
        out = [_F(float(ny)), _F(float(nx)), self._bvar_struct(post), self._bvar_struct(pri)]
        if nargout == 5:
            d = R.rstruct("bvar.forecast_data", xdata=_matrix(np.ones((int(self.opt("forecast", 0) or 0), nx))), initval=_matrix(future["initval"]))
            real = future["realized"]
            d["realized_val"] = R.empty() if real is None else _matrix(real)
            if real is not None:
                d["realized_xdata"] = _matrix(np.ones((len(real), nx)))
            out.append(d)
        return out[:max(nargout, 1)]

    def _bvar_as_dynare(self, key):
        """Whether the doubtful behaviour ``key`` of Dynare is reproduced (:data:`AS_DYNARE`)."""
        return key in AS_DYNARE or bool(getattr(self.model, "_replicate_dynare_bugs", False))

    # ------------------------------------------------------------------ read_variables.m, toolbox.m
    def _bvar_data(self):
        """``read_variables(options_.datafile, options_.varobs, [], options_.xls_sheet, options_.xls_range)``."""
        from .estimation import EstimationError, load_data
        name = self.opt("datafile")
        if not isinstance(name, str):
            raise MatlabError("bvar: the datafile option is missing (fileparts: FILENAME must be a single string)")
        names = self._bvar_names()
        path = Path(name) if Path(name).is_absolute() else self.model.json_dir.parents[2] / name
        if not path.suffix:
            found = next((path.with_name(path.name + e) for e in (".m", ".mat", ".xls", ".xlsx", ".csv") if path.with_name(path.name + e).is_file()), None)
            if found is None:
                raise MatlabError(f"Can't find datafile: {path.name}.{{m,mat,xls,xlsx,csv}}")
            path = found
        if not path.is_file():
            raise MatlabError(f"Can't find datafile: {path.name}")
        if path.suffix not in (".m", ".mat", ".xls", ".xlsx", ".csv"):
            raise MatlabError(f"Unsupported extension for datafile: {path.suffix}")
        try:
            data = load_data(str(path), names, None, xls_sheet=self.opt("xls_sheet"), xls_range=self.opt("xls_range"))
        except EstimationError as exc:
            raise MatlabError(str(exc)) from None
        print(f"Loading {len(data)} observations from {path.name}")
        return data

    def _bvar_names(self):
        names = self.opt("varobs")
        names = [names] if isinstance(names, str) else list(names or [])
        if not names:
            raise MatlabError("bvar: the observed variables are missing (varobs)")
        return names

    def _bvar_number(self, name, default=0.0):
        """A scalar option."""
        v = self.opt(name, default)
        v = np.ravel(np.asarray(v, float))
        if v.size != 1:
            raise Unsupported(f"bvar: options_.{name} must be a scalar", "function")
        return float(v[0])

    def _bvar_toolbox(self, nlags):
        """``toolbox.m``: ``(ny, nx, posterior, prior, {initval, realized})``."""
        if nlags < 1:
            raise MatlabError("bvar: the number of lags must be positive")
        data = self._bvar_data()
        first = self._bvar_number("first_obs", 1)
        if first != first:
            if self._bvar_as_dynare("first_obs_needed"):
                print("pydyn: Dynare 7.2 needs the first_obs option for a BVAR (its default is NaN)")
                raise MatlabError("dataset(nan,_): subscripts must be either integers 1 to (2^63)-1 or logicals")
            first = 1
        first = int(first)
        nobs = self.opt("nobs")
        if nobs is None or (np.size(nobs) == 1 and np.isnan(float(np.ravel(nobs)[0]))):
            nobs = float(len(data) - first + 1)
            self.leave_options("nobs", _F(nobs))
        nobs = int(self._bvar_number("nobs", nobs))
        if first + nobs - 1 > len(data):
            print("Incorrect or missing specification of the number of observations. nobs can be at most %4d" % (len(data) - first + 1))
            raise MatlabError("Inconsistent number of observations.")
        n = self._bvar_number
        if self.opt_flag("loglinear") and not self.opt_flag("logdata"):
            if np.any(data < 0):
                raise MatlabError("bvar: options_.loglinear takes the logarithm of the data, and some are negative (Octave goes on with "
                                  "complex numbers; pydyn stops)")
            with np.errstate(divide="ignore"):
                data = _b._log(data)
        prior = _b.Prior(n("bvar_prior_tau", 3), n("bvar_prior_decay", 0.5), n("bvar_prior_lambda", 5), n("bvar_prior_mu", 2),
                         int(n("bvar_prior_omega", 1)), n("bvar_prior_flat", 0), int(n("bvar_prior_train", 0)))
        if data.shape[1] == nlags == 1 and prior.omega <= 0 and self._bvar_as_dynare("one_dummy_block_stops"):
            raise MatlabError("dimy(3): out of bound 2 (dimensions are 1x2)")
        prefilter = self.opt_flag("prefilter")
        constant = not self.opt_flag("noconstant")
        post, pri, initval, after = _b.posterior(data, first, nobs, nlags, prior, int(n("presample", 0)), constant, prefilter)
        realized = after[first + nobs - 1:] if first + nobs <= len(data) else None
        if realized is not None and prefilter and not self._bvar_as_dynare("prefilter_not_in_realized_values"):
            start = first + int(n("presample", 0)) - prior.train - nlags - 1
            realized = realized - data[start:first + nobs - 1].mean(axis=0)
        return data.shape[1], int(constant and not prefilter), post, pri, {"initval": initval, "realized": realized}

    @staticmethod
    def _bvar_struct(p):
        return _R().rstruct("oo_.bvar.posterior", df=_F(p.df), S=_matrix(p.S), XXi=_matrix(p.XXi), PhiHat=_matrix(p.PhiHat))

    # ------------------------------------------------------------------ density.m
    def _bvar_density(self, maxnlags):
        R = _R()
        dens = np.full(maxnlags, np.nan)
        self.set_oo("bvar.log_marginal_data_density", R.col(dens))
        for nlags in range(1, maxnlags + 1):
            _, _, post, pri = self._bvar_toolbox(nlags)[:4]
            for field, p in (("posterior", post), ("prior", pri)):
                old = R.struct_get(self.oo_, "bvar." + field)
                items = list(old.items) if isinstance(old, Cell) else []
                items += [R.empty()] * (nlags - len(items))
                items[nlags - 1] = self._bvar_struct(p)
                self.set_oo("bvar." + field, Cell(items, (1, len(items))))
            dens[nlags - 1] = _b.log_density(post, pri)
            self.set_oo("bvar.log_marginal_data_density", R.col(dens))
            print(f"\nThe marginal log density of the BVAR({nlags}) model is equal to {dens[nlags - 1]:10.4f}\n")

    # ------------------------------------------------------------------ forecast.m
    def _bvar_forecast(self, nlags):
        R = _R()
        h = int(self._bvar_number("forecast", 0))
        if h == 0:
            raise MatlabError('bvar.forecast: you must specify "forecast" option')
        ny, nx, post, _, future = self._bvar_toolbox(nlags)
        replic, conf = int(self._bvar_number("bvar_replic", 2000)), self._bvar_number("bvar.conf_sig", 0.6)
        n = replic + int(self._bvar_as_dynare("one_draw_too_many"))
        plain, shocked, explosive = _b.forecast_draws(post, future["initval"], h, n, self.rng, bool(nx))
        if explosive:
            share = explosive / replic
            if not self._bvar_as_dynare("explosive_share_called_percent"):
                share *= 100
            print("\nSome of the VAR models sampled from the posterior distribution")
            print(f"were found to be explosive ({_num2str(share)} percent).\n")
        a = _b.moments_of_draws(plain, conf, replic, name="sims_no_shock_sort(_,_,%d)")
        b = _b.moments_of_draws(shocked, conf, replic, name="sims_with_shocks_sort(_,_,%d)")
        names = self._bvar_names()
        self._bvar_forecast_figure(nlags, names, a, b)
        errors = None
        if future["realized"] is not None:
            errors = _b.rmse(post.PhiHat, future["initval"], future["realized"], bool(nx))
            print(f"RMSE of BVAR({nlags}):")
            for v, e in zip(names, errors):
                print(f"{v}: {e:10.4f}")
        store = _Store(self)
        store.save(store.root / "bvar_forecast" / "simulations.mat", {"sims_no_shock": np.moveaxis(plain, 0, 2), "sims_with_shocks": np.moveaxis(shocked, 0, 2)})
        flat = h == 1 and self._bvar_as_dynare("one_period_not_averaged")
        for i, v in enumerate(names):
            for kind, m, sims in (("with_shocks", b, shocked), ("no_shock", a, plain)):
                # squeeze(sims(:,i,:)) is a column for one period, so mean, median and var along the second dimension leave the draws
                draws, zero = sims[:, 0, i], np.where(np.isfinite(sims[:, 0, i]), 0.0, np.nan)
                shocks = kind == "with_shocks"
                stats = {"Mean": draws if flat and shocks else m["mean"][:, i],
                         "Median": draws if flat and shocks else m["median"][:, i] if shocks else m["middle"][:, i],
                         "Var": zero if flat else m["variance"][:, i], "HPDsup": m["up"][:, i], "HPDinf": m["down"][:, i]}
                for k, x in stats.items():
                    self.set_oo(f"bvar.forecast.{kind}.{k}.{v}", R.col(x))
            if errors is not None:
                self.set_oo(f"bvar.forecast.rmse.{v}", _F(errors[i]))

    def _bvar_forecast_figure(self, nlags, names, a, b):
        """The figure of ``forecast.m`` (``graph_init.m``, ``plot_graph``): median, band without shocks (green) and with shocks (red)."""
        if not self.fig_on():
            return
        gfx, ny = self.gfx, len(names)
        if ny <= 8:
            nc, nr = ((1, 1), (1, 2), (1, 3), (2, 2), (3, 2), (3, 2), (4, 2), (4, 2))[ny - 1]
        else:
            nc = min(ny, int(self._bvar_number("graphics.ncols", 3)))
            nr = min(math.ceil(ny / nc), int(self._bvar_number("graphics.nrows", 3)))
        title = f"BVAR forecasts (nlags = {nlags})"
        first = gfx.figure(title)
        x = np.arange(1.0, len(a["mean"]) + 1)
        for i, v in enumerate(names):
            if i and i % (nr * nc) == 0:
                gfx.figure(title)                                # forecast.m saves the first figure only
            gfx.subplot(nr, nc, i % (nr * nc) + 1)
            for y, line in ((a["middle"], "b-"), (a["up"], "g-"), (a["down"], "g-"), (b["up"], "r-"), (b["down"], "r-")):
                gfx.plot(x, y[:, i], line)
            gfx.title(v)
        gfx._cur = first
        gfx.saveas(f"{self.dname_dir().name}/graphs/{self.name}_BVAR_forecast_{nlags}")

    # ------------------------------------------------------------------ irf.m
    def _bvar_irf(self, nlags, identification="Cholesky"):
        R = _R()
        ny, _, post, _, _ = self._bvar_toolbox(nlags)
        replic, conf, h = int(self._bvar_number("bvar_replic", 2000)), self._bvar_number("bvar.conf_sig", 0.6), int(self._bvar_number("irf", 40))
        if h < 1:
            raise MatlabError("bvar.irf: options_.irf must be positive")
        sims, explosive = _b.irf_draws(post, ny, nlags, h, replic, self.rng, identification,
                                       by_shock=not self._bvar_as_dynare("impact_factor_not_transposed"))
        if explosive:
            print("\nSome of the VAR models sampled from the posterior distribution")
            print(f"were found to be explosive ({explosive} samples).\n")
        m = _b.moments_of_draws(sims, conf, replic, ddof=0, name="sorted_irfs(_,_,_,%d)")
        if self.fig_on():
            gfx, x = self.gfx, np.arange(1.0, h + 1)
            nc = int(math.sqrt(ny))
            nr = math.ceil(ny / nc)
            for shock in range(ny):                              # irf.m draws these figures and does not save them
                gfx.figure(f"Posterior BVAR Impulse Responses (shock in equation {shock + 1}).")
                for var in range(ny):
                    up, down = m["up"][shock, var], m["down"][shock, var]
                    base = min(up.min(), down.min())
                    gfx.subplot(nr, nc, var + 1)
                    gfx.area(x, up, FaceColor=[.9, .9, .9], BaseValue=base)
                    gfx.area(x, down, FaceColor=[1, 1, 1], BaseValue=base)
                    gfx.plot(x, m["middle"][shock, var], "-k", linewidth=2)
        store = _Store(self)
        store.save(store.root / "bvar_irf" / "simulations.mat", {"sampled_irfs": np.moveaxis(sims, 0, 3)})
        names = self._bvar_names()
        swapped = self._bvar_as_dynare("irf_fields_swapped")
        for i, shock in enumerate(names):
            for j, var in enumerate(names):
                at = (j, i) if swapped else (i, j)
                for k, q in (("Mean", "mean"), ("Median", "middle"), ("Var", "variance"), ("Upper_bound", "up"), ("Lower_bound", "down")):
                    v = m[q][at].reshape(1, 1, -1)
                    self.set_oo(f"bvar.irf.{k}.{var}.{shock}", v.copy() if h > 1 else _F(float(v.ravel()[0])))


def _lags(st):
    n = st.get("nlags")
    if n is None:
        raise _R().ResultsError(f"{st['statementName']}: the number of lags could not be read from the .mod file (the preprocessor's JSON does not "
                                "have it)")
    return int(n)


def _integer(v):
    v = float(scalar(v))
    if v != int(v):
        raise MatlabError("bvar: the number of lags must be an integer")
    return int(v)


def _matrix(a):
    from .matlab import ret
    a = np.asarray(a, float)
    return ret(a.copy()) if a.size else np.zeros(a.shape)


def _num2str(x):
    from .results_prior import _num2str as f
    return f(x)
