# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# Behaviour follows Dynare 7.2 (matlab/estimation/{generate_trace_plots, trace_plot, mh_autocorrelation_function,
# GetAllPosteriorDraws}.m, matlab/name2index.m, sample_autocovariance.m; Copyright (C) Dynare Team, GPL-3.0-or-later).
"""``generate_trace_plots``, ``trace_plot`` and ``mh_autocorrelation_function``: figures of the draws of the last estimation
(``<dname>/graphs/TracePlot_<parameter>_blck_<chains>``, ``MH_Autocorrelation_<parameter>``) and, with ``options_.TeX``, the loaders
``<fname>_TracePlot_<parameter>_blck_<chains>.tex``."""
from __future__ import annotations

import numpy as np

from .matlab import MatlabError, Unsupported, farr

_KINDS = {"StructuralShock": ("the standard deviation of structural shock ", "the correlation between structural shocks ",
                              "the skewness coefficient of structural shock "),
          "MeasurementError": ("the standard deviation of measurement error ", "the correlation between measurement errors "),
          "DeepParameter": ("parameter ",), "InitialState": ("the initial state variable ",)}


class TracePlotsMixin:
    def _functions_traces(self):
        return {"generate_trace_plots": self.fn_generate_trace_plots, "trace_plot": self.fn_trace_plot,
                "mh_autocorrelation_function": self.fn_mh_autocorrelation_function}

    def _posterior_draws(self, who):
        """``(estimation, chains)`` of the last estimation."""
        ctx = getattr(self, "_est_ctx", None)
        mc = ctx.get("mc") if ctx else None
        if mc is None or hasattr(mc, "log_marginal_density"):
            raise Unsupported(f"{who}: needs the draws of a Metropolis-Hastings-type sampler of the last estimation "
                              "(pydyn does not read them from files, nor does it handle the SMC samplers here)", "function")
        return ctx["est"], mc

    def _parameter_of(self, est, kind, names):
        """``name2index.m``: the position of a parameter in ``est.names``, or None after Dynare's message."""
        exo = self.model.exo_names
        kinds = {k.lower(): k for k in _KINDS}
        kind = kinds.get(kind.lower())
        if kind is None:
            raise MatlabError("name2index: unknown type of parameter")
        if len(names) == 3:
            if kind != "StructuralShock":
                raise MatlabError("name2index: called with too many inputs")
            if len(set(names)) > 1:
                raise MatlabError("name2index: We currently do not support estimating co-skewness parameters where the variable names differ. "
                                  "Only diagonal/skewness parameters are supported.")
            want = [f"skew {names[0]}"]
            what = f"The co-skewness between {names[0]}, {names[1]}, and {names[2]}"
        elif len(names) == 2:
            want = [f"corr {names[0]}, {names[1]}", f"corr {names[1]}, {names[0]}"]
            what = f"The correlation between {'the measurement errors on ' if kind == 'MeasurementError' else ''}{names[0]} and {names[1]}"
        elif kind in ("StructuralShock", "MeasurementError"):
            want = [f"stderr {names[0]}"]
            what = f"The standard deviation of {'the measurement error on ' if kind == 'MeasurementError' else ''}{names[0]}"
        else:
            want = [names[0] if kind == "DeepParameter" else f"init {names[0]}"]
            what = names[0]
        if kind == "StructuralShock" and names[0] not in exo or kind == "MeasurementError" and names[0] in exo:
            want = []
        hit = next((i for i, n in enumerate(est.names) if n in want), None)
        if hit is None:
            print(f"{what} is not an estimated parameter!")
        return hit

    # ------------------------------------------------------------------ the figures
    def _trace_plot(self, est, mc, kind, chains, names, column):
        """``trace_plot.m``; ``column``: position of the parameter, None for the posterior density."""
        from .results_post import _dynare_parameter_name
        nb, T = mc.draws.shape[:2]
        m = self.model
        X = (mc.log_posterior if column is None else mc.draws[:, :, column])[[c - 1 for c in chains]]
        what = "the posterior density" if column is None else _KINDS[kind][len(names) - 1]

        def title(tex):
            if column is None:
                return "Trace plot for " + what
            shown = names[:1] if len(names) == 3 else names
            if tex:
                cells, base = {"DeepParameter": ("param_names_tex", m.param_names), "StructuralShock": ("exo_names_tex", m.exo_names)}.get(
                    kind, ("endo_names_tex", m.endo_names))
                cells = self._tex_cells(cells)
                shown = [f"${cells[list(base).index(v)]}$" for v in shown]
            return "Trace plot for " + what + " and ".join(shown)
        block = f" (block number {chains[0]})." if len(chains) == 1 and nb > 1 else ""
        stem = "Posterior" if column is None else _dynare_parameter_name(est, est.names[column])
        stem += "_blck_" + "_".join(map(str, chains))
        if self.fig_on():
            gfx, x = self.gfx, np.arange(1.0, T + 1)
            gfx.figure(title(False) + block)
            if len(chains) == 1:
                gfx.plot(x, X[0], color=[.7, .7, .7])
                w = int(self.opt("trace_plot_ma", 200))
                mean = np.full(T, np.nan)
                if T > 2 * w:
                    s = np.concatenate([[0.0], np.cumsum(X[0])])
                    mean[w:T - w] = (s[2 * w + 1:] - s[:T - 2 * w]) / (2 * w + 1)
                gfx.plot(x, mean, "-k", linewidth=2)
                gfx.legend(["MCMC draw", f"{w} period moving average"])
            else:
                for r in X:
                    gfx.plot(x, r)
                gfx.legend([f"Chain {c}" for c in chains])
            self._fig_save(f"{self.name}/graphs/TracePlot_{stem}")
        if self.opt_flag("TeX"):
            caption = title(True) + (block if len(chains) == 1 else f" (blocks {', '.join(map(str, chains))}).")
            f = self.tex_open(f"{self.name}/graphs/{self.name}_TracePlot_{stem}.tex")
            f.write("\\begin{figure}[H]\n\\centering\n")
            f.write(f"  \\includegraphics[width=0.8\\textwidth]{{{self.name}/graphs/TracePlot_{stem}}}\\\\\n")
            f.write(f"    \\caption{{{caption}}}\n\\end{{figure}}\n")
            f.close()

    # ------------------------------------------------------------------ the functions
    def fn_generate_trace_plots(self, args, nargout):
        """``generate_trace_plots(chain_number)``: the posterior density and every estimated parameter."""
        if len(args) != 1 or nargout:
            raise MatlabError("generate_trace_plots: invalid call")
        chains = [int(v) for v in np.ravel(farr(args[0]))]
        est, mc = self._posterior_draws("generate_trace_plots")
        if max(chains) > mc.draws.shape[0]:
            raise MatlabError("generate_trace_plots:: chain number is bigger than existing number of chains")
        self._trace_plot(est, mc, None, chains, [], None)
        exo = self.model.exo_names
        rows = []                                                    # generate_trace_plots.m's order
        for i, n in enumerate(est.names):
            word, _, rest = n.partition(" ")
            v = [x.strip() for x in rest.split(",")]
            if word == "stderr":
                rows.append((1, "StructuralShock", v, i) if v[0] in exo else (2, "MeasurementError", v, i))
            elif word == "corr":
                rows.append((4, "StructuralShock", v, i) if v[0] in exo else (3, "MeasurementError", v, i))
            elif word == "skew":
                rows.append((5, "StructuralShock", v * 3, i))
            elif word == "init":
                rows.append((6, "InitialState", v, i))
            else:
                rows.append((0, "DeepParameter", [n], i))
        for _, kind, v, i in sorted(rows, key=lambda r: r[0]):
            self._trace_plot(est, mc, kind, chains, v, i)
        return []

    def _plot_arguments(self, args, nargout, who):
        if not 5 <= len(args) <= 8 or nargout or not all(isinstance(a, str) for a in [args[3], *args[5:]]):
            raise MatlabError(f"Invalid call to {who}")
        chains = [int(v) for v in np.ravel(farr(args[4]))]
        est, mc = self._posterior_draws(who)
        if not chains or not 1 <= min(chains) or max(chains) > mc.draws.shape[0]:
            raise MatlabError(f"{who}: chain number is bigger than existing number of chains")
        kind, names = args[3], list(args[5:])
        if kind.lower() == "posteriordensity":
            return est, mc, chains, None, [], None
        if not names:
            raise MatlabError("'name1' undefined")
        column = self._parameter_of(est, kind, names)
        kind = {k.lower(): k for k in _KINDS}[kind.lower()]
        return est, mc, chains, kind, names, -1 if column is None else column

    def fn_trace_plot(self, args, nargout):
        """``trace_plot(options_, M_, estim_params_, type, blck, name1[, name2[, name3]])``."""
        est, mc, chains, kind, names, column = self._plot_arguments(args, nargout, "trace_plot")
        if column != -1:
            self._trace_plot(est, mc, kind, chains, names, column)
        return []

    def fn_mh_autocorrelation_function(self, args, nargout):
        """``mh_autocorrelation_function(options_, M_, estim_params_, type, blck, name1[, name2[, name3]])``: the autocorrelation of the
        draws of the chains ``blck`` after the burn-in (``mh_drop``), as bars."""
        from .results_post import _dynare_parameter_name
        est, mc, chains, kind, names, column = self._plot_arguments(args, nargout, "mh_autocorrelation_function")
        if column == -1 or not self.fig_on():
            return []
        T = mc.draws.shape[1]
        first = int(np.floor(float(self.opt("mh_drop", 0.5)) * T))
        x = (mc.log_posterior if column is None else mc.draws[:, :, column])[[c - 1 for c in chains], first:].ravel()
        q = int(self.opt("mh_autocorrelation_function_size", 30))
        rho = sample_autocorrelation(x, q)
        what = "" if column is None else _KINDS[kind][len(names) - 1] + " and ".join(names[:1] if len(names) == 3 else names)
        block = f" (block number{', '.join(map(str, chains))})." if mc.draws.shape[0] > 1 else ""
        self.gfx.figure("Autocorrelogram for " + what + block)
        self.gfx.bar(np.arange(q + 1.0), rho, color="k")
        self._fig_save(f"{self.name}/graphs/MH_Autocorrelation_" + ("" if column is None else _dynare_parameter_name(est, est.names[column])))
        return []


def sample_autocorrelation(x, q):
    """``sample_autocovariance.m``: autocovariances of orders 0 to ``q`` over the observations after the ``q``-th, as shares of the first."""
    d = x - np.cumsum(x)[-1] / x.size
    n = x.size - q
    if n < 1:
        raise MatlabError("mh_autocorrelation_function: fewer draws than mh_autocorrelation_function_size")
    acov = np.array([np.cumsum(d[q:] * d[q - k:x.size - k])[-1] for k in range(q + 1)]) / n
    return acov / acov[0]
