# This file is part of pydyn.
#
# The figure code below transliterates the plotting parts of matlab/stochastic_solver/stoch_simul.m, matlab/pltorg.m,
# and the other routines named at each function, of Dynare 7.2 (Copyright (C) 2003-2026 Dynare Team,
# https://www.dynare.org; GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Dynare's figures for :func:`pydyn.dynare` (``nograph=False``): the figures, panels, series, titles and file names of
Dynare 7.2's commands, drawn through :class:`pydyn.gfx.Gfx` (which records every call; matplotlib is imported only when a
figure file is written).  Each function names the Dynare routine it transliterates; the calls it makes are compared
with the calls Dynare makes under Octave (``reference/fig``, ``tests/test_figures.py``)."""
from __future__ import annotations

from .latex import datestr_now

import functools
import math
import warnings
from pathlib import Path

import numpy as np

from .dynare_bugs import dynare_bug


def _R_():
    from . import results
    return results


def pltorg(number):
    """``pltorg.m``: (nbplt, nr, nc, lr, lc, nstar), the number of figures and the grid of the full and of the last one."""
    nrstar, ncstar = 3, 3
    nstar = nrstar * ncstar
    nbplt = nr = nc = lr = lc = 0
    small = {1: (1, 1), 2: (2, 1), 3: (3, 1), 4: (2, 2), 5: (3, 2), 6: (3, 2), 7: (3, 3), 8: (3, 3), 9: (3, 3)}
    if number in small:
        nbplt = 1
        nr, nc = small[number]
    elif number > 9:
        nr, nc = nrstar, ncstar
        if number / nstar == round(number / nstar):
            nbplt = number // nstar
            lr, lc = nr, nc
        else:
            nbplt = int(np.ceil(number / nstar))
            reste = number - (nbplt - 1) * nstar
            lr, lc = small[reste]
    return nbplt, nr, nc, lr, lc, nstar


def _together(draw):
    """The figure files of the method are drawn in the worker processes of ``dynare(..., parallel_workers=N)``, if any."""
    @functools.wraps(draw)
    def method(self, *args, **kw):
        with self.figures_together():
            return draw(self, *args, **kw)
    return method


def _detail_ticks(first, x):
    """The ticks of graph_decomp_detail.m: about three of the years in ``x`` (the period before ``first`` and the sample).  Dynare
    stops when only one January or first quarter is among them; that one is then the tick, or the first period if there is none."""
    freq, gend = first.freq, len(x) - 1
    years = [first.year + (first.subperiod - 1 + i - 1) // freq for i in range(len(x)) if (first.subperiod - 1 + i - 1) % freq == 0] \
        if freq != 1 else [first.time + i - 1 for i in range(len(x))]
    n = len(years)
    step = n // 3 or 1
    last = years[-1] + (n - (step * 3 + 1) if n // 3 else n - 2) if n else 0
    if not n or last < years[0]:
        return np.array(years or [x[1]], float)
    ticks = np.arange(years[0], last + 1, step, dtype=float)
    for sign in (-1, 1):
        off = abs(math.floor(x[0]) - ticks[0]) - abs(math.ceil(x[-1]) - ticks[-1])
        if -sign * off > 1:
            ticks = ticks + sign
    return x[1:] if len(ticks) == gend else ticks


class FiguresMixin:
    """Methods of :class:`pydyn.results.Results` that draw Dynare's figures (every one returns at once under ``nograph``)."""

    # ------------------------------------------------------------------ figures of the .mod file's own MATLAB code
    def figures(self):
        """The figures that MATLAB graphics calls in the .mod file (``figure``, ``plot``, ``subplot``, ``bar`` ...) created, as
        ``{figure handle: matplotlib.figure.Figure}`` (handles are Octave's: 1, 2, ...).  The figures are built on request from the
        record of the calls (nothing is drawn while the file runs); matplotlib must be installed (``pip install pydyn[plot]``).  A
        figure that contains a call pydyn cannot render faithfully raises ``Unsupported`` naming it.  These are not Dynare's own
        figures (IRFs, priors ...), which ``nograph=False`` writes under ``<name>/graphs/``."""
        from . import mlgfx
        return mlgfx.render_all(self.I)

    # ------------------------------------------------------------------ colours (pydyn.palettes, docs/PALETTES.md)
    def _palette_of_run(self):
        """``(palette, pins, own lists)`` of ``options_``."""
        def table(name):
            v = self.opt(name, None)
            return {k: v[k] for k in v} if hasattr(v, "keys") else {}
        palette = self.opt_raw("palette")
        if palette is not None and not isinstance(palette, str) and getattr(palette, "size", 1) == 0:
            palette = None
        return palette or None if isinstance(palette, str) else palette, table("palette_pins"), table("palettes")

    def _palette_scheme(self, colormap=None):
        """The colour choice of a figure drawn now; ``colormap``: the option of its statement (a list name, the name of a
        variable of the workspace, or an n x 3 matrix)."""
        from . import palettes
        palette, pins, own = self._palette_of_run()
        if colormap is not None and not (getattr(colormap, "size", 1) == 0 or (isinstance(colormap, str) and not colormap)):
            if isinstance(colormap, str):
                value = self.I.base.vars.get(colormap)
                colormap = value if isinstance(value, np.ndarray) or hasattr(value, "items") else colormap
            palette = colormap
        return palettes.Scheme(palette, pins, own, self.model)

    def _palette_sync(self):
        """Keeps the run's choice with the model, for the figures drawn from Python afterwards (pydyn.plotting)."""
        palette, pins, own = self._palette_of_run()
        for st in getattr(self.model, "statements", None) or []:
            name = (st.get("options") or {}).get("colormap") if hasattr(st, "get") else None
            value = self.I.base.vars.get(name) if isinstance(name, str) else None
            if isinstance(value, np.ndarray):
                own[name] = value
        self.model._palette_settings = {"palette": palette, "pins": pins, "own": own}

    # ------------------------------------------------------------------ plumbing
    def figures_together(self):
        """A context in which the figures saved are drawn by several processes when ``parallel_workers`` asks for them."""
        return self.gfx.together(getattr(self.model, "_parallel_workers", None))

    def fig_on(self):
        return not self.opt_flag("nograph")

    def _graph_stem(self, suffix):
        """``[M_.dname '/graphs/' M_.fname suffix]``"""
        return f"{self.name}/graphs/{self.name}{suffix}"

    def _fig_save(self, stem, fmt=None):
        fmt = self.opt("graph_format", "eps") if fmt is None else fmt
        dname = self.M_.get("dname") if hasattr(self, "M_") else None
        if isinstance(dname, str) and dname and dname != self.name and stem.startswith(self.name + "/graphs/"):
            stem = dname + stem[len(self.name):]               # M_.dname of a run of a recursive estimation: <fname>_<nobs>
        self.gfx.saveas(stem, [fmt] if isinstance(fmt, str) else [str(f) for f in fmt])

    # ------------------------------------------------------------------ stoch_simul: impulse responses
    @_together
    def fig_irf(self, shock, rows):
        """The figures of one shock's IRFs (``stoch_simul.m``): ``rows`` is the list of (variable name, response) of the
        variables whose largest absolute response is at least options_.impulse_responses.plot_threshold, in the order of
        ``var_list``."""
        if not self.fig_on() or not rows:
            return
        g = self.gfx
        irf = int(self.opt("irf", 40))
        relative = self.opt_flag("relative_irf")
        n = len(rows)
        nbplt, nr, nc, lr, lc, nstar = pltorg(n)
        if nbplt == 0:
            return
        x = np.arange(1, irf + 1)

        def panel(k, row):
            g.subplot(*k)
            g.plot(x, row[1], "-k", linewidth=1)
            g.hold()
            g.plot([1, irf], [0, 0], "-r", linewidth=0.5)
            g.xlim([1, irf])
            g.title(row[0])
        if nbplt == 1:
            g.figure(("Relative response to orthogonalized shock to " if relative else "Orthogonalized shock to ") + shock)
            for j in range(n):
                panel((nr, nc, j + 1), rows[j])
            self._fig_save(self._graph_stem(f"_IRF_{shock}"))
            return
        for fig in range(1, nbplt):
            g.figure((f"Relative response to orthogonalized shock to {shock} figure {fig}" if relative
                      else f"Orthogonalized shock to {shock} figure {fig}"))
            for plt_ in range(1, nstar + 1):
                panel((nr, nc, plt_), rows[(fig - 1) * nstar + plt_ - 1])
            self._fig_save(self._graph_stem(f"_IRF_{shock}{fig}"))
        g.figure(f"Orthogonalized shock to {shock} figure {nbplt}.")
        for m in range(1, n - (nbplt - 1) * nstar + 1):
            panel((lr, lc, m), rows[(nbplt - 1) * nstar + m - 1])
        self._fig_save(self._graph_stem(f"_IRF_{shock}{nbplt}"))

    # ------------------------------------------------------------------ forecasts
    @_together
    def fig_forecast(self, fc):
        """``+forecasts/graph.m``: 3 x 4 panels of the mean forecast and its HPD band per figure, then the same including
        measurement error for the observed variables."""
        if not self.fig_on() or not fc.Mean:
            return
        g = self.gfx
        nc, nr = 4, 3

        tex = self._tex_on() and self._tex_graph_eps()

        def block(names, mean, lo, hi, title, stem):
            m, n_fig = 1, 1
            me = stem.endswith("_ME")
            if tex:                                           # the eps loader: write_LaTeX_header of graph.m
                f = self.tex_open(f"{self.name}/graphs/{self.name}_{stem}.tex")
                f.fprintf(r"%% TeX eps-loader file generated by Dynare's forecast_graphs.m.\n")
                f.fprintf("%% " + datestr_now() + r"\n")
                f.fprintf(r" \n")

            def entry():
                if not tex:
                    return
                f.fprintf(r"\\begin{figure}[H]\n")
                f.fprintf(r"\\centering \n")
                if me:
                    width = float(self.opt("figures.textwidth", 0.8)) * min((m - 1) / nc, 1)
                    f.fprintf(r"\\includegraphics[width=%2.2f\\textwidth]{%s/graphs/forcst_ME%d}\n", width, self.name, n_fig)
                else:
                    f.fprintf(r"\\includegraphics[width=0.8\\textwidth]{%s/graphs/forcst%d}\n", self.name, n_fig)
                f.fprintf(r"\\label{Fig:%s:%d}\n", stem, n_fig)
                f.fprintf(r"\\caption{Mean forecasts and %2.0f\\%% confidence intervals" + (" accounting for measurement error" if me else "")
                          + r"}\n", float(self.opt("forecasts.conf_sig", 0.9)) * 100)
                f.fprintf(r"\\end{figure}\n")
                f.fprintf(r" \n")
            g.figure(f"{title} (I)")
            for vn in names:
                if m > nc * nr:
                    self._fig_save(f"{self.name}/graphs/{stem}{n_fig}")
                    entry()
                    n_fig += 1
                    g.figure(f"{title} ({n_fig})")
                    m = 1
                g.subplot(nr, nc, m)
                g.plot(np.asarray(mean[vn], float).ravel(), None, "b-")
                g.hold()
                g.plot(np.asarray(lo[vn], float).ravel(), None, "b-")
                g.hold()
                g.plot(np.asarray(hi[vn], float).ravel(), None, "b-")
                g.title(vn)
                g.xlim([1, len(np.asarray(hi[vn]).ravel())])
                m += 1
            if m > 1:
                self._fig_save(f"{self.name}/graphs/{stem}{n_fig}")
                entry()
            if tex:
                f.fprintf(r" \n")
                f.fprintf(r"%% End of TeX file.\n")
                f.close()

        block(list(fc.Mean), fc.Mean, fc.HPDinf, fc.HPDsup, "Forecasts", "forcst")
        if fc.HPDinf_ME:
            block(list(fc.HPDinf_ME), fc.Mean, fc.HPDinf_ME, fc.HPDsup_ME, "Forecasts including ME", "forcst_ME")

    # ------------------------------------------------------------------ conditional forecasts
    @_together
    def fig_conditional_forecast(self, cf, names, periods):
        """``conditional_forecasts.plot``: per variable the conditional mean and band (shaded), the unconditional mean and
        band (dashed)."""
        if not self.fig_on() or not names:
            return
        g = self.gfx
        fper = len(np.asarray(cf["cond"]["Mean"][names[0]], float).ravel())
        if periods is None:
            periods = fper
        else:
            periods += 1
        if periods > fper:
            periods = fper
        title = str(cf["graph"]["title"])
        fname = str(cf["graph"]["fname"])
        for v in names:
            ci1 = np.atleast_2d(np.asarray(cf["cond"]["ci"][v], float))[:, :periods]
            m1 = np.asarray(cf["cond"]["Mean"][v], float).ravel()[:periods]
            ci2 = np.atleast_2d(np.asarray(cf["uncond"]["ci"][v], float))[:, :periods]
            m2 = np.asarray(cf["uncond"]["Mean"][v], float).ravel()[:periods]
            g.figure(f"Conditional forecast ({title}): {v}.")
            H = len(m1)
            x = np.arange(1, H + 1)
            base = min(np.min(ci1[0, :]), np.min(ci2[0, :]))
            g.area(x, ci1[1, :H], BaseValue=base, FaceColor=[.9, .9, .9])
            g.hold()
            g.area(x, ci1[0, :H], BaseValue=base, FaceColor=[1, 1, 1])
            g.plot(x, m1, "-k", linewidth=3)
            g.plot(x, m2, "--k", linewidth=3)
            g.plot(x, ci2[0, :], "--k", linewidth=1)
            g.plot(x, ci2[1, :], "--k", linewidth=1)
            self._fig_save(f"{fname}/graphs/Conditional_forecast_{title.rstrip().replace(' ', '_')}_{v}")

    # ------------------------------------------------------------------ shock decompositions
    def _sd_added(self, field):
        """The periods that ``options_.shock_decomp.forecast_periods`` has added to ``oo_.<field>`` when it was computed."""
        return self.__dict__.get("_sd_added_periods", {}).get(field, 0)

    def _decomp_initial_date(self, res):
        """options_.initial_date as the smoother of ``evaluate_smoother`` returns it: the first date of the sample (dates
        '1Y' when the data carry none).  ``_sd_sample_date`` keeps it for the plot commands that follow, None without dates."""
        from .dates import Date, data_start_date, _initial_period_of_dataset, _dseries_default_start
        d0 = None
        opts = getattr(res, "options", None) or {}
        src, first = opts.get("datafile"), int(getattr(res, "first_obs", 1)) - 1
        if isinstance(src, str):
            base = self.model.json_dir.parents[2]
            d0 = data_start_date(src, base, (opts.get("xls_sheet"), opts.get("xls_range")))
            d0 = _initial_period_of_dataset(self.model, d0, _dseries_default_start(src, base))
        self._sd_sample_date = None if d0 is None else d0 + first
        return (Date(1, 1) if d0 is None else d0) + first

    # ------------------------------------------------------------------ online (Liu and West)
    def fig_online(self, res):
        """The trajectories figure of online_auxiliary_filter.m.  Dynare draws it whatever nograph says, on a grid of
        ceil(sqrt(n)) x floor(sqrt(n)) panels, too small for some n, where it stops (online_subplot_grid)."""
        n, T = res.mean_trajectory.shape
        nr, nc = math.ceil(math.sqrt(n)), math.floor(math.sqrt(n))
        if nr * nc < n:
            if dynare_bug("online-subplot-grid", getattr(self.model, "_replicate_dynare_bugs", False), self.model):
                raise _R_().ResultsError(f"estimation: subplot: INDEX value out of range. Dynare 7.2's figure of the online "
                                         f"sampler has a {nr}x{nc} grid for {n} parameters and stops (after the whole filter)")
            nc = math.ceil(n / nr)
        if not self.fig_on():
            return
        g = self.gfx
        g.figure("Parameters Trajectories")
        x = np.arange(1, T + 1)
        for k in range(n):
            row, col = divmod(k, nc)
            w, h = 0.8 / nc, 0.8 / nr
            g.axes([0.1 + col * w, 0.9 - (row + 1) * h, 0.8 * w, 0.75 * h])
            g.hold()
            for y, c in ((res.upper_trajectory[k], (0.6, 0.6, 0.6)), (res.lower_trajectory[k], (0.6, 0.6, 0.6)),
                         (res.mean_trajectory[k], (0, 0, 0))):
                g.plot(x, y, color=c)
            g.title(res.names[k])
        stem = f"{self.name}/online/{self.name}_param_traj1"
        self._fig_save(stem)
        if self.opt_flag("TeX"):
            Path(f"{self.name}/online").mkdir(parents=True, exist_ok=True)
            self.gfx.write_text(f"{self.name}/online/{self.name}_param_traj.tex",
                                "%% TeX eps-loader file generated by online_auxiliary_filter.m (Dynare).\n \n"
                                "\\begin{figure}[H]\n\\centering \n"
                                f"\\includegraphics[scale=0.5]{{{self.name}/online/{self.name}_ParamTraj1}}\n"
                                "\\caption{Parameters trajectories.}\\label{Fig:ParametersPlots:1}\n\\end{figure}\n \n")

    # ------------------------------------------------------------------ DIME
    def fig_dime_trace(self, res):
        """trace_plot_dime.m: the log posterior kernels of the ensemble over the iterations."""
        if not self.fig_on():
            return
        lp, tune = res.lprobs, res.tune
        niter, nchain = lp.shape
        top, low = float(np.max(lp[-1])), float(np.min(lp[-1]))
        ulim = top * 1.2 if top > 0 else top / 1.2
        llim = low / 5 if low > 0 else low * 5
        g = self.gfx
        g.figure("DIME Convergence Diagnostics")
        g.axes([0.13, 0.11, 0.775, 0.815])
        g.hold()
        cut = max(niter - tune, 0)
        for i in range(nchain):
            if cut:
                g.plot(np.arange(1, cut + 1), lp[:cut, i], color=(0.851, 0.3255, 0.098))
            g.plot(np.arange(max(cut, 1), niter + 1), lp[max(cut, 1) - 1:, i], color=(0, 0.4471, 0.7412))
        g.ylim([llim, ulim])
        stem = f"{self.name}/graphs/{self.name}_trace_lprob"
        self._fig_save(stem)
        if self.opt_flag("TeX") and "eps" in [str(f) for f in np.atleast_1d(self.opt("graph_format", "eps"))]:
            Path(stem + ".tex").write_text(
                "\\begin{figure}[H]\n\\centering \n" + f"\\includegraphics[width=0.8\\textwidth]{{{stem}}}\n"
                + "\\caption{Ensemble traces of posterior densities for DIME.}\n\\label{Fig:DIME_trace}\n\\end{figure}\n\n")

    @_together
    def fig_shock_decomposition(self, i_var, init_cond=False, forecast_type=None, first_date=None):
        """The figures of ``plot_shock_decomposition.m``: ``graph_decomp.m`` (one figure of stacked bars per variable) or, with
        ``detail_plot``, ``graph_decomp_detail.m``; its Excel file (``write_xls``).  With ``use_shock_groups`` the components are the
        groups of ``M_.shock_groups`` (``make_the_groups``)."""
        from .matlab import farr, arrn
        xls = self.opt_flag("plot_shock_decomp.write_xls")            # written whatever nograph says
        # (Dynare's decompositions do not look at options_.nograph, which stoch_simul(nograph) or forecast(nograph) leave behind)
        draw = (self.fig_on() or not getattr(self, "_no_figures", True)) and not self.opt_flag("no_graph.plot_shock_decomposition")
        from .q2a import plot_data, q2a_of, sum_groups
        # the annual squeeze is computed even when nothing is drawn: Dynare stops on a bad q2a under nograph too
        squeeze = self.opt("plot_shock_decomp.type", None) == "aoa" and q2a_of(self) is not None
        # plot_shock_decomposition.m keeps expand and init_cond_decomp where a MATLAB line has set them, and stops on
        # either before it gets to the figures (so under nograph too)
        R = _R_()
        if self.opt_flag("plot_shock_decomp.expand"):
            raise R.ResultsError("plot_shock_decomposition: options_.plot_shock_decomp.expand is private to the menu of "
                                 "Dynare's interactive figure; set by hand, Dynare stops with 'z' undefined")
        # init_cond_decomp (initial_condition_decomposition.m's own flag, init_cond here): graph_decomp.m takes the title,
        # caption and file names of the initial-condition decomposition, whatever is plotted
        relabel = not init_cond and self.opt_flag("plot_shock_decomp.init_cond_decomp")
        of_initval = (init_cond or relabel) and not forecast_type and not int(self.opt("plot_shock_decomp.realtime", 0) or 0)
        if of_initval and "initval_decomposition" not in self.oo_["shock_decomposition_info"]:
            raise R.ResultsError("plot_shock_decomposition: options_.plot_shock_decomp.init_cond_decomp needs the "
                                 "parameter set of initial_condition_decomposition, which has not been run")
        if not (draw or xls or squeeze):
            return
        refuse = {"plot_shock_decomp.forecast_length": "forecast_length",
                  "plot_shock_decomp.init2shocks": "init2shocks"}
        for key, nm in refuse.items():
            v = self.opt(key, None)
            if v is not None and not (isinstance(v, np.ndarray) and v.size == 0) and v is not False and v != "" \
                    and not (isinstance(v, (int, float, np.number, np.bool_)) and float(v) == 0):
                raise R.ResultsError(f"plot_shock_decomposition: the option {nm} is not supported by pydyn.dynare() "
                                     "(its figures and Excel file are not written)")
        if draw and self.opt_flag("plot_shock_decomp.interactive") and not self.__dict__.get("_said_interactive"):
            self._said_interactive = True
            print("plot_shock_decomposition: interactive adds menus to the open figure window (MATLAB only; Dynare under Octave ignores "
                  "it too): the figures are drawn without them. expand= of pydyn.plotting.plot_shock_decomposition shows the shocks of a group.")
        groups = None if init_cond else self._shock_groups_of_plot()
        ft = forecast_type
        if ft is None:
            v = self.opt("shock_decomp.forecast_type", None)
            if isinstance(v, str) and v:
                raise R.ResultsError("plot_shock_decomposition: forecast_type is not supported by pydyn.dynare()")
        flip = self.opt_flag("plot_shock_decomp.flip")
        diff = self.opt_flag("plot_shock_decomp.diff")
        steadystate = self.opt_flag("plot_shock_decomp.steadystate")
        fig_name = str(self.opt("plot_shock_decomp.fig_name", "") or "")
        fig_name = (" " + fig_name) if fig_name else ""
        # type, realtime and the plot dates: pydyn/q2a.py prepares the numbers (the plain case below is unchanged)
        timed = bool(self.opt("plot_shock_decomp.type", "")) or bool(int(self.opt("plot_shock_decomp.realtime", 0) or 0))
        for key in ("plot_init_date", "plot_end_date"):
            v = self.options_["plot_shock_decomp"].get(key) if "plot_shock_decomp" in self.options_ else None
            timed = timed or not (v is None or getattr(v, "size", None) == 0 or getattr(v, "ndat", None) == 0
                                  or (isinstance(v, str) and not v))
        if ft:
            fig_name += f" {ft} forecast"
        realtime = int(self.opt("plot_shock_decomp.realtime", 0) or 0)
        stored = ("forecast_shock_decomposition" if ft else "initval_decomposition" if init_cond else
                  "realtime_shock_decomposition" if realtime else "shock_decomposition")
        z = np.array(arrn(self.oo_[stored][ft] if ft else self.oo_[stored]["pool"] if realtime else self.oo_[stored]), float)
        if z.ndim == 2:
            z = z[:, :, None]
        info = self.oo_["shock_decomposition_info"]
        if realtime:
            name = {1: "realtime_shock_decomposition", 2: "realtime_conditional_shock_decomposition",
                    3: "realtime_forecast_shock_decomposition"}.get(realtime, "realtime_shock_decomposition")
            parameter_set = str(info.get(name, info["realtime_shock_decomposition"])["parameter_set"])
        else:
            parameter_set = str(info["forecast"][ft]["parameter_set"] if ft else
                                info["initval_decomposition"]["parameter_set"] if of_initval else info["parameter_set"])
        dr = self.oo_.get("dr")
        ss = dr["ys"] if hasattr(dr, "keys") and "ys" in dr else self.oo_["steady_state"]
        ss = np.asarray(farr(ss), float).ravel()
        endo_names = [str(s) for s in self.M_["endo_names"].items]
        orig_endo_names = list(endo_names)
        kept = self.squeezed_names()
        if kept is not None:                                       # after squeeze_shock_decomposition
            iv = np.asarray(farr(info["i_var"]), int).ravel()
            if iv.max() > int(self.M_["orig_endo_nbr"]) and "epilogue_steady_state" in info:
                ss = np.asarray(farr(info["epilogue_steady_state"]), float).ravel()
            else:
                ss = ss[iv - 1]
            endo_names = kept
        elif max(np.asarray(i_var, int).ravel(), default=0) > len(endo_names):        # epilogue variables
            endo_names += [str(s) for s in self.M_["epilogue_names"].items]
            ss = np.asarray(farr(self.oo_["shock_decomposition_info"]["epilogue_steady_state"]), float).ravel()
        data = None
        rep = getattr(self.model, "_replicate_dynare_bugs", False)
        added = 0 if realtime else self._sd_added(stored)              # the periods that forecast_periods has added
        if ft:                                                         # a conditional forecast holds its initial period too
            length = getattr(self, "_sd_forecast_length", 0)
            added = length - (ft == "conditional")
        if timed or squeeze:
            data = plot_data(self, [int(j) for j in np.asarray(i_var, int).ravel()], endo_names, ss, init_cond, ft, added=added,
                             groups=groups, shown=draw or xls)
            if data is None:                # the plot dates leave nothing
                return
            z, ss, endo_names = data["z"], data["ss"], data["names"]
            i_var = np.arange(1, len(endo_names) + 1)
            fig_name += data["suffix"]
            group_labels = data["labels"]
        else:
            if groups:
                z, group_labels = sum_groups(z, groups)
            if diff:
                z[:, :, 1:] = z[:, :, 1:] - z[:, :, :-1]
                z[:, :, 0] = np.nan
                ss = ss * 0
            if flip:
                z = -z
                ss = -ss
        fig_name += (f" group {groups.name}" if groups else "") + (" flip" if flip else "") + (" diff" if diff else "")
        shock_names = orig_endo_names if init_cond else [str(s) for s in self.M_["exo_names"].items]
        if groups:                                    # the last component is named here when no shock is left out of the groups
            shock_names = group_labels
        comp_nbr = z.shape[1] - 1
        # graph_decomp.m's screen_shocks (forced by initial_condition_decomposition.m): with more than 18 components, the 16
        # largest of each variable, the sum of the rest ("Others") and the last one
        screen = comp_nbr > 18 and not groups and (init_cond or self.opt_flag("plot_shock_decomp.screen_shocks"))
        fig_name_long = fig_name + (" SCREEN" if screen else "")
        stem_name = fig_name_long
        for a, b in (("(given ", ""), ("(vintage ", ""), (" ", "_"), (".", ""), ("-", ""), (")", ""), ("(", "")):
            stem_name = stem_name.replace(a, b)
        stem_name = stem_name + "_" + parameter_set
        pset_string = {"calibration": "Calibration", "prior_mode": "Prior Mode", "prior_mean": "Prior Mean",
                       "posterior_mode": "Posterior Mode", "posterior_mean": "Posterior Mean",
                       "posterior_median": "Posterior Median", "mle_mode": "MLE Mode"}.get(parameter_set, parameter_set)
        type_ = str(self.opt("plot_shock_decomp.type", "") or "")
        preamble_txt = "Initial condition decomposition" if init_cond or relabel else "Shock decomposition" \
            if realtime > 1 and int(self.opt("plot_shock_decomp.vintage", 0) or 0) else "Historical shock decomposition"
        preamble_fig = "_initval_decomposition_" if init_cond or relabel else "_shock_decomposition_"
        gend = z.shape[2]
        from .dates import Date
        d0 = data["first"] if data is not None else first_date
        if d0 is not None and data is None and d0.freq not in (1, 2, 4, 12) \
                and not dynare_bug("plot-decomposition-forgets-dates", getattr(self.model, "_replicate_dynare_bugs", False), self.model):
            d0 = Date(1, 1)                                        # a weekly or daily sample has no axis of dates: Dynare stops
        if d0 is None:
            from .q2a import first_period
            d0 = first_period(self, "", z.shape[2])[0]
        if d0.freq not in (1, 2, 4, 12):
            raise R.ResultsError("plot_shock_decomposition: the date axis of a weekly or daily sample is not supported")
        freq = d0.freq
        initial_period = d0.year + (d0.subperiod - 1) / freq if freq != 1 else float(d0.time)
        x = initial_period - 1 / freq + np.arange(gend + 1) / freq
        start = None                                  # where the periods of forecast_periods start: between two bars
        if added:
            start = (x[gend - added] if data is None else x[0] + (data["sample_end"].time - d0.time + 1) / freq) + 1 / freq / 2
            if not x[0] + 1 / freq < start < x[-1]:                 # none of them, or nothing else, is drawn
                start = None if start > x[-1] else x[0]
        line = None if start is None or start == x[0] else start       # the red line
        if ft and draw:
            # graph_decomp.m counts in periods from the first (options_.plot_shock_decomp.forecast_length), whatever the axis shows
            theirs = gend - length + 1.5
            seen = [v is not None and x[0] < v < x[-1] + 1 / freq for v in (theirs, line)]
            if (any(seen) and (not all(seen) or abs(theirs - line) > 1e-9)) and dynare_bug("forecast-decomposition-line", rep, self.model):
                line = theirs
        last = "Initial values"
        # in the initial-condition decomposition the last band is what the initial values leave: the shocks
        if init_cond and (xls or draw) and not dynare_bug("initval-decomposition-label", rep, self.model):
            last = "All shocks"
        labels = shock_names + [last]
        skip = np.zeros(z.shape[0], int) if data is None else data["skip"]        # first periods that a variable leaves out
        if xls:
            kind = "_shock_decomposition"
            if type_ and not dynare_bug("decomposition-spreadsheet-names", rep, self.model):
                file_name = f"_{type_}{fig_name}"                # as in the names of the figure files
            else:
                file_name = fig_name
            if (init_cond or relabel) and not dynare_bug("initval-decomposition-file-names", rep, self.model):
                kind = "_initval_decomposition"                  # the name of the figure files
            self._write_shock_xls(z, ss, x[1:], np.asarray(i_var, int).ravel(), endo_names, labels[:comp_nbr - 1], file_name,
                                  init_cond, labels[comp_nbr - 1], kind, start=None if ft else start, groups=groups, skip=skip)
        if not draw:
            return
        g = self.gfx
        detail = self.opt_flag("plot_shock_decomp.detail_plot")
        if detail:
            if str(self.opt("plot_shock_decomp.fig_name", "") or "").endswith("initval") and labels[-1] == "Initial values":   # as Dynare
                labels[-1] = "All shocks"
            nrow, nfigs = self._detail_layout(comp_nbr, screen)
        else:
            colours = self._decomposition_fills(labels[:comp_nbr], init_cond or groups, screen)
        axis, forecast_line = x, line
        for j in np.asarray(i_var, int).ravel():
            z1 = z[j - 1, :, skip[j - 1]:]
            x, gend = axis[skip[j - 1]:], z1.shape[1]
            if not gend:
                continue
            line = None if skip[j - 1] and forecast_line is not None and forecast_line < x[0] + 1 / freq else forecast_line
            names = labels[:comp_nbr]
            if screen:
                with np.errstate(invalid="ignore"):
                    size = np.mean(np.abs(z1[:-2]), axis=1)
                isort = np.argsort(-np.where(np.isnan(size), np.inf, size), kind="stable")
                top = list(isort[:16])
                z1 = np.vstack([z1[top], z1[isort[16:]].sum(axis=0), z1[comp_nbr - 1:]])
                names = [labels[i] for i in top] + ["Others", names[-1]]
            n_comp = len(names)
            xmin, xmax = x[0], x[-1] + 1 / freq
            sums = [np.sum(z1[:n_comp, :] * side, axis=0) for side in (z1[:n_comp, :] > 0, z1[:n_comp, :] < 0)]
            sums = [v[~np.isnan(v)] for v in sums]                        # (nothing but NaN: the figure is drawn, as in Dynare)
            ymax, ymin = (float(np.max(v)) * 1.1 if v.size else np.nan for v in (sums[0], -sums[1]))
            ymin = -ymin
            if ymax - ymin < 1e-6:
                continue
            stem = self._graph_stem(f"{preamble_fig}{endo_names[j - 1]}{'_' + type_ if type_ else ''}{stem_name}")
            shown = fig_name_long + (" " + type_ if type_ else "")
            if detail:
                title = f"{preamble_txt}{shown} ({pset_string}): {endo_names[j - 1]} (detail)."
                ticks = _detail_ticks(d0 + int(skip[j - 1]), x)
                self._fig_decomp_detail(z1, names, x, freq, ticks, nrow, nfigs, title, stem, None if ft is None else line,
                                        None if ft else line)
                continue
            fills = [colours[i] for i in top] + [self._others_fill(), colours[-1]] if screen else colours
            g.figure(f"{preamble_txt}{shown}: {endo_names[j - 1]} ({pset_string}).")
            g.axes([0.1, 0.1, 0.6, 0.8])
            g.hold()
            gap = 0.15 if type_ == "aoa" else 0.0
            for i in range(gend):
                yp = ym = 0.0
                for k in range(n_comp):
                    zz = z1[k, i]
                    xs = np.array([x[i] + gap, x[i] + gap, x[i + 1] - gap, x[i + 1] - gap]) + 1 / freq / 2
                    colour, kw = fills[k]
                    if zz > 0:
                        g.fill(xs, [yp, yp + zz, yp + zz, yp], colour, **kw)
                        yp += zz
                    else:
                        g.fill(xs, [ym, ym + zz, ym + zz, ym], colour, **kw)
                        ym += zz
            g.plot(x[1:], z1[-1, :], "k-", linewidth=2)
            if steadystate:
                g.plot([xmin, xmax], [0, 0], "--", linewidth=1, color=[0.7, 0.7, 0.7])
                if ymin + ss[j - 1] < 0 and ymax + ss[j - 1] > 0:
                    g.plot([xmin, xmax], ss[j - 1] * np.array([-1.0, -1.0]), "k--", linewidth=1)
                g.level_labels(ss[j - 1])
            if line is not None:                          # the red line where the forecast starts
                g.plot([line, line], [ymin, ymax], "-r", linewidth=.5)       # ylim of the axes: the stacked bars' extent
            g.set_xlim([xmin, xmax])
            g.axes([0.75, 0.1, 0.2, 0.8])
            g.axis_off()
            y1, height = 0.0, 1 / n_comp
            for i in range(n_comp, 0, -1):
                colour, kw = fills[i - 1]
                g.fill([0, 0, 0.2, 0.2], [y1, y1 + 0.7 * height, y1 + 0.7 * height, y1], colour, **kw)
                g.text(0.3, y1 + 0.3 * height, names[i - 1])
                y1 += height
            self._fig_save(stem, self.opt("plot_shock_decomp.graph_format", "eps"))

    def _shock_groups_of_plot(self):
        """The :class:`pydyn.q2a.Groups` of ``M_.shock_groups.(options_.plot_shock_decomp.use_shock_groups)``, or None."""
        name = self.opt("plot_shock_decomp.use_shock_groups", None)
        if name is None or np.size(name) == 0 or name is False or name == "":
            return None
        from .q2a import Groups
        R = _R_()
        blocks = self.M_.get("shock_groups")
        block = blocks.get(str(name)) if hasattr(blocks, "keys") else None
        if not hasattr(block, "keys"):
            have = ", ".join(blocks.keys()) if hasattr(blocks, "keys") else ""
            raise R.ResultsError(f"plot_shock_decomposition: use_shock_groups={name}: the .mod file has no shock_groups block of this name"
                                 + (f" (there are: {have})" if have else ""))
        exo = [str(s) for s in self.M_["exo_names"].items]
        labels, members = [], []
        for key in block.keys():
            shocks = block[key].get("shocks")
            shocks = [shocks] if isinstance(shocks, str) else [str(s) for s in getattr(shocks, "items", None) or []]
            unknown = [s for s in shocks if s not in exo]
            if unknown:
                raise R.ResultsError(f"plot_shock_decomposition: use_shock_groups={name}: {unknown[0]} is not a shock of the model")
            labels.append(str(block[key]["label"]))
            members.append(shocks)
        return Groups(str(name), labels, members, exo)

    def _detail_layout(self, comp_nbr, screen):
        """``(rows, figures)`` of graph_decomp_detail.m: three panels per row, at most ``max_nrows`` rows."""
        most = int(float(self.opt("plot_shock_decomp.max_nrows", 6)))
        total = -(-comp_nbr // 3)
        nrow = min(total, most)
        if nrow < 1:
            raise _R_().ResultsError("plot_shock_decomposition: max_nrows must be at least 1")
        if not screen:
            return nrow, -(-total // nrow)
        if nrow < 6:
            warnings.warn(f"plot_shock_decomposition: with more than 18 components, detail_plot and max_nrows={nrow}, Dynare draws one figure "
                          f"with the first {3 * nrow} of the 18 panels it keeps; max_nrows=6 shows them all", stacklevel=3)
        return nrow, 1

    def _fig_decomp_detail(self, z1, names, x, freq, ticks, nrow, nfigs, title, stem, line, line_all):
        """``graph_decomp_detail.m`` for one variable: a panel per component, its bars and those of the rest of the total.
        ``line``: where the forecast starts (drawn in the last panel of a figure, as Dynare does); ``line_all``: where the periods of
        forecast_periods start (pydyn's own, drawn in every panel)."""
        g = self.gfx
        n, total, at = len(names), z1[-1, :], x[1:]
        xlim = [min(x[0], ticks[0]), max(x[-1] + 1 / freq, ticks[-1])]
        greys = [(0.15, 0.15, 0.15), (0.85, 0.85, 0.85)]
        look = dict(colours=greys, hatches=["", ""], width=0.8 / freq)
        per = 3 * nrow
        low, high = np.inf, -np.inf                                    # a0: common to the panels of a figure
        for jf in range(nfigs):
            low, high = np.inf, -np.inf
            pairs = [np.vstack([z1[k], total - z1[k]]) for k in range(per * jf, min(per * (jf + 1), n))]
            for pair in pairs:
                up, down = np.where(pair > 0, pair, 0).sum(axis=0), np.where(pair < 0, pair, 0).sum(axis=0)
                low, high = min(low, float(down.min())), max(high, float(up.max()))
            g.figure(title, size=(6.5, 8.5), strip=0.04)
            for i, pair in enumerate(pairs):
                g.subplot(nrow, 3, i + 1)
                g.bar(at, (pair * (pair > 0)).T, **look)
                g.hold()
                g.bar(at, (pair * (pair < 0)).T, **look)
                g.title(names[per * jf + i].rstrip())
                g.set_xticks(ticks)
                g.set_xlim(xlim)
                g.plot(at, total, "k-", linewidth=2)
                if line_all is not None:
                    g.plot([line_all, line_all], [low, high], "-r", linewidth=.5)
                g.set_ylim([low, high])
            if line is not None:
                g.plot([line, line], [low, high], "-r", linewidth=.5)
            g.axes([0.1, 0.01, 0.8, 0.02])
            g.axis_off()
            for i, text in enumerate(("Individual contrib.", "Residual contrib.")):
                g.fill([0.5 * i, 0.5 * i, 0.5 * i + 0.3 * 0.5, 0.5 * i + 0.3 * 0.5], [0, 1, 1, 0], greys[i])
                g.text(0.5 * i + 0.4 * 0.5, 0.3, text)
            self._fig_save(stem + ("_detail" if nfigs == 1 else f"_detail_{jf + 1}"),
                           self.opt("plot_shock_decomp.graph_format", "eps"))

    def _decomposition_fills(self, labels, init_cond, screen=False):
        """``[(colour, keywords)]`` of the components of graph_decomp.m's figures (the last one: the initial values, or "All
        shocks" in their decomposition).  By default the colour is the index k of ``fill(x, y, k)`` as in Dynare (twenty
        colours), with colours of their own beyond; with a chosen list, more than twenty components or screening, the last one is grey."""
        from . import palettes
        from .plotting import DECOMP_NEUTRAL
        keys = [str(k) for k in labels]
        scheme = self._palette_scheme(self.opt_raw("plot_shock_decomp.colormap"))
        if not init_cond:
            palettes.shock_group_hint(self.model, len(keys) - 1)
        if not scheme.changed and not screen and len(keys) <= 20:
            return [(k + 1, {}) for k in range(len(keys))]

        def tab20(n):
            import matplotlib
            first = [palettes.to_rgb(c) for c in matplotlib.colormaps["tab20"].colors]
            if neutral:              # tab20's two greys would pass for the initial values or "Others"
                spare = iter(palettes.calm_colours(2, first))
                first = [next(spare) if palettes._greyish(c) else c for c in first]
            return palettes.series_colours(n, first)
        neutral = screen or scheme.palette is not None or len(keys) > 20     # (screened, or beyond Dynare's colours)
        got = scheme.assign(keys[:-1] if neutral else keys, base=tab20, hatch_from=20, neutral=neutral)
        out = []
        for k, key in enumerate(keys):
            if neutral and k == len(keys) - 1:
                out.append((scheme.pins.get(key, palettes.to_rgb(DECOMP_NEUTRAL["initial"])), {}))
            elif not scheme.changed and k < 20 and not (neutral and k in (14, 15)):     # (tab20's greys)
                out.append((k + 1, {}))
            else:
                colour, hatch = got[key]
                out.append((colour, {"hatch": hatch} if hatch else {}))
        return out

    def _others_fill(self):
        """The fill of the screened figures' "Others": the light neutral grey, or the colour pinned to it."""
        from . import palettes
        from .plotting import DECOMP_NEUTRAL
        pins = self._palette_scheme().pins
        return pins.get("Others", palettes.to_rgb(DECOMP_NEUTRAL["others"])), {}

    def _write_shock_xls(self, z, ss, x, i_var, endo_names, shock_names, fig_name, init_cond, last, kind, start=None,
                         groups=None, skip=None):
        """``WriteShockDecomp2Excel.m``: one sheet per variable of <dname>/Output/<fname>_shock_decomposition<fig_name>.  With
        periods added by forecast_periods, from ``start`` on the axis, a last column "Forecast" holds 1 in their rows; with shock
        groups, the shocks of each are listed below the numbers."""
        from .xlswrite import write_sheets, XlsWriteError
        R = _R_()
        steadystate = self.opt_flag("plot_shock_decomp.steadystate")
        comp_nbr = z.shape[1] - 1
        screen = comp_nbr > 18 and not groups and (init_cond or self.opt_flag("plot_shock_decomp.screen_shocks"))
        stem = fig_name + ("_screen" if screen else "")
        stem = stem.replace(" ", "_").replace(".", "")
        path = self.dname_dir() / "Output" / f"{self.name}{kind}{stem}.xlsx"
        def table(j):
            k = 0 if skip is None else int(skip[j - 1])
            z1, at = z[j - 1][:, k:], x[k:]
            labels = shock_names + [last]
            if screen:
                with np.errstate(invalid="ignore"):
                    size = np.mean(np.abs(z1[:-2]), axis=1)
                isort = np.argsort(-np.where(np.isnan(size), np.inf, size), kind="stable")
                labels = [shock_names[i] for i in isort[:16]] + ["Others", last]
                z1 = np.vstack([z1[isort[:16]], z1[isort[16:]].sum(axis=0), z1[comp_nbr - 1:]])
            rows = [["Decomposition"] + [s.rstrip() for s in labels] + ["Smoot Var", "Steady State"]]
            for t in range(z1.shape[1]):
                first = (float(ss[j - 1]) if steadystate else 0.0) if t == 0 else None
                rows.append([float(at[t])] + [float(v) for v in z1[:, t]] + [first])
                if start is not None:
                    rows[-1].append(1.0 if at[t] > start else 0.0)
            if start is not None:
                rows[0].append("Forecast")
            if groups:
                rows += [[], ["Legend.", "Shocks include:"]]
                rows += [[s.rstrip()] + m for s, m in zip(labels, groups.members + [groups.left])]
            return rows
        try:
            write_sheets(path, ((endo_names[j - 1], table(j)) for j in i_var))
        except XlsWriteError as exc:
            raise R.ResultsError(f"plot_shock_decomposition: write_xls: {exc}") from None

    # ------------------------------------------------------------------ estimation
    @_together
    def fig_priors(self, est, title="Priors", always=False):
        """``plot_priors.m``: the prior densities of the estimated parameters, 3 x 3 per figure."""
        from .posterior import prior_density
        from .results_post import _dynare_parameter_name
        npar = len(est.names)
        nbplt, nr, nc, lr, lc, nstar = pltorg(npar)
        if (self.fig_on() or always) and self._tex_on() and self._tex_graph_eps():
            # (``always``: the `prior plot` command calls plot_priors even under nograph) the eps-loader <name>/latex/<name>_Priors.tex is written whether or not the figures are drawn
            f = self.tex_open(f"{self.name}/latex/{self.name}_Priors.tex")
            f.fprintf(r'%% TeX eps-loader file generated by plot_priors.m (Dynare).\n')
            f.fprintf('%% ' + datestr_now() + r'\n')
            f.fprintf(r' \n')
            tw = float(self.opt("figures.textwidth", 0.8))
            for plt in range(1, nbplt + 1):
                index = min(nstar, npar - (plt - 1) * nstar)
                f.fprintf(r'\\begin{figure}[H]\n')
                f.fprintf(r'\\centering\n')
                f.fprintf(r'\\includegraphics[width=%2.2f\\textwidth]{%s_Priors%s}\n', tw * min(index / nc, 1),
                          f"{self.name}/graphs/{self.name}", str(plt))
                f.fprintf(r'\\caption{Priors.}')
                f.fprintf(r'\\label{Fig:Priors:%s}\n', str(plt))
                f.fprintf(r'\\end{figure}\n')
            f.fprintf(r' \n')
            f.fprintf(r'%% End of TeX file.\n')
            f.close()
        if not self.fig_on():
            return
        g = self.gfx
        for plt in range(1, nbplt + 1):
            g.figure(title)
            nstar0 = min(nstar, npar - (plt - 1) * nstar)
            for index in range(1, nstar0 + 1):
                i = (plt - 1) * nstar + index
                x, f = prior_density(est, i - 1)
                g.subplot(nr, nc, index)
                g.plot(x, f, "-k", linewidth=2)
                g.title(_dynare_parameter_name(est, est.names[i - 1]))
            self._fig_save(f"{self.name}/graphs/{self.name}_Priors{plt}")

    @_together
    def fig_classical_smoother(self, res, nvn):
        """``plot_classical_smoother_results.m``: smoothed shocks, smoothed measurement errors, and historical against
        smoothed observed variables."""
        if not self.fig_on():
            return
        g = self.gfx
        m = self.model
        gend = res.nobs
        varobs = list(res.varobs)
        n_varobs = len(varobs)
        exo = list(m.exo_names)
        oo = self.oo_
        mk = ("-ro", "-ko") if gend == 1 else ("-r", "-k")

        def zero_line_panels(names, series, stem, figname, count):
            nbplt, nr, nc, lr, lc, nstar = pltorg(count)
            for plt in range(1, nbplt + 1):
                g.figure(figname)
                nstar0 = min(nstar, count - (plt - 1) * nstar)
                for i in range(1, nstar0 + 1):
                    k = (plt - 1) * nstar + i
                    g.subplot(nr, nc, i)
                    g.plot([1, gend], [0, 0], mk[0], linewidth=0.5)
                    g.hold()
                    g.plot(np.arange(1, gend + 1), series[k - 1], mk[1], linewidth=1)
                    g.hold()
                    if gend > 1:
                        g.xlim([1, gend])
                    g.title(names[k - 1])
                self._fig_save(f"{self.name}/graphs/{self.name}_{stem}{plt}")
        from .matlab import farr
        zero_line_panels(exo, [np.asarray(farr(oo["SmoothedShocks"][v]), float).ravel() for v in exo],
                         "SmoothedShocks", "Smoothed shocks", len(exo))
        if nvn:
            tol = float(self.opt("ME_plot_tol", 1e-6))
            sme = oo["SmoothedMeasurementErrors"]
            idx = [v for v in varobs if np.max(np.abs(np.asarray(farr(sme[v]), float))) > tol]
            # the reference is made after the draws of the data; the panels use the same order as options_.varobs
            zero_line_panels(idx, [np.asarray(farr(sme[v]), float).ravel() for v in idx],
                             "SmoothedObservationErrors", "Smoothed observation errors", len(idx))
        nbplt, nr, nc, lr, lc, nstar = pltorg(n_varobs)
        raw = np.asarray(res.raw, float)[res.first_obs - 1:res.first_obs - 1 + gend, :]
        if res.loglinear and not res.options.get("logdata"):
            with np.errstate(invalid="ignore", divide="ignore"):
                raw = np.log(raw)
        mk2 = ("-ro", "--ko") if gend == 1 else ("-r", "--k")
        for plt in range(1, nbplt + 1):
            g.figure("Historical and smoothed variables")
            nstar0 = min(nstar, n_varobs - (plt - 1) * nstar)
            for i in range(1, nstar0 + 1):
                k = (plt - 1) * nstar + i
                name = varobs[k - 1]
                g.subplot(nr, nc, i)
                g.plot(np.arange(1, gend + 1), np.asarray(farr(oo["SmoothedVariables"][name]), float).ravel(), mk2[0],
                       linewidth=1)
                g.hold()
                g.plot(np.arange(1, gend + 1), raw[:, k - 1], mk2[1], linewidth=1)
                g.hold()
                if gend > 1:
                    g.xlim([1, gend])
                g.title(name)
            self._fig_save(f"{self.name}/graphs/{self.name}_HistoricalAndSmoothedVariables{plt}")

    @_together
    def fig_recursive_forecasts(self, names, nobs, horizon, rf, mh_replic, data):
        """``dynare_estimation.m`` (the end, vector ``nobs`` with ``forecast``): figures ``<dname>/graphs/<fname>_RecursiveForecasts_<k>``
        of the forecasts of every sample end ``nobs(j)`` (blue mean, green HPD band, red total HPD band with a posterior sample)
        against the last periods of the observed data (black, for observed variables).  ``names``: the selected variables;
        ``rf``: the ``oo_.RecursiveForecast`` rows (arrays of ``len(nobs)`` x ``horizon`` per variable); ``data``: the last
        run's ``dataset_info.rawdata`` (columns in the order of ``varobs``) and its variable names as ``(array, varobs)``.
        Dynare saves under the *last* run's ``M_.dname``."""
        if not self.fig_on() or not names:
            return
        g = self.gfx
        raw, varobs = data
        nobs = [int(v) for v in nobs]
        nnobs = len(nobs)
        nvar = len(names)
        id_obs = {names.index(v): j for j, v in enumerate(varobs) if v in names}     # IdObs: 1 + position of varobs j in var_list
        gend = raw.shape[0]
        time_offset = min(3, gend - 1)
        k = time_offset + min(nobs[-1] - nobs[0] + horizon, gend - nobs[0])
        data2 = raw[raw.shape[0] - k:, :]
        nbplt, nr, nc, lr, lc, nstar = pltorg(nvar)
        dname = str(self.M_["dname"])
        m = 1
        plot_index = 0
        for i in range(1, nvar + 1):
            if i % nstar == 1 or nstar == 1:
                plot_index += 1
                g.figure(f"Out of sample forecasts ({plot_index})")
                m = 1
            g.subplot(nr, nc, m)
            g.hold()
            if (i - 1) in id_obs:
                k2 = id_obs[i - 1]
                offsetx = 3
                g.plot(np.arange(nobs[0] - offsetx + 1, nobs[0] - offsetx + k + 1, dtype=float), data2[data2.shape[0] - k:, k2],
                       "-k", linewidth=2)
            else:
                offsetx = 0
            vname = names[i - 1]
            for j in range(nnobs):
                x = nobs[j] + np.arange(1, horizon + 1, dtype=float)
                g.plot(x, rf["Mean"][vname][j, :], "-b", linewidth=2)
                g.plot(x, rf["HPDinf"][vname][j, :], "--g", linewidth=1.5)
                g.plot(x, rf["HPDsup"][vname][j, :], "--g", linewidth=1.5)
                if mh_replic:
                    g.plot(x, rf["HPDTotalinf"][vname][j, :], "--r", linewidth=1.5)
                    g.plot(x, rf["HPDTotalsup"][vname][j, :], "--r", linewidth=1.5)
            g.title(vname)
            g.xlim([nobs[0] - offsetx, nobs[-1] + horizon])
            m += 1
            if (i + 1) % nstar == 1 or i == nvar:
                self._fig_save(f"{self.name}/graphs/{self.name}_RecursiveForecasts_{plot_index}")

    @_together
    def fig_mode_check(self, items, nolik, mode, minimum=False):
        """The plots of ``mode_check.m``: ``items`` is a list of (name, z, y (points x 1 or 2), binding lower, binding upper,
        bound value).  ``minimum``: method_of_moments' check of a minimum (``isMinimum`` of mode_check.m)."""
        if not self.fig_on():
            return
        g = self.gfx
        n = len(items)
        nbplt, nr, nc, lr, lc, nstar = pltorg(n)
        for plt in range(1, nbplt + 1):
            g.figure("Minimum check plots" if minimum else "Mode check plots")
            for k in range(1, min(nstar, n - (plt - 1) * nstar) + 1):
                name, z, y, bl, bu, bound = items[(plt - 1) * nstar + k - 1]
                g.subplot(nr, nc, k)
                g.plot(z, y if y.shape[1] > 1 else y[:, 0])
                g.hold()
                fin = y[np.isfinite(y)]
                yl = [float(fin.min()), float(fin.max())] if fin.size else [0.0, 1.0]
                if yl[0] == yl[1]:
                    yl = [yl[0] - 0.5, yl[1] + 0.5]
                g.plot([mode[name]] * 2, yl, "c", linewidth=1)
                nan_idx = np.flatnonzero(np.isnan(y[:, 0]))
                g.plot(z[nan_idx], yl[0] * np.ones(nan_idx.size), "o", MarkerEdgeColor="r", MarkerFaceColor="r", MarkerSize=6)
                g.title(name)
                if bl or bu:
                    xl = [float(np.min(z)), float(np.max(z))]
                    g.plot([bound, bound], yl, "r--", linewidth=1)
                    g.xlim([xl[0] - 0.5 * bl * (xl[1] - xl[0]), xl[1] + 0.5 * bu * (xl[1] - xl[0])])
            if not nolik:
                g.axes([0.3, 0.93, 0.42, 0.07])
                g.plot([0.48, 0.68], [0.5, 0.5], color="r")
                g.hold()
                g.plot([0.04, 0.24], [0.5, 0.5], color="b")
                g.set_xlim([0, 1])
                g.text(0.25, 0.5, "log-post")
                g.text(0.69, 0.5, "log-dist kernel" if minimum else "log-lik kernel")
            self._fig_save(f"{self.name}/graphs/{self.name}_CheckPlots{plt}")
        self.tex_check_plots(n, minimum)

    @_together
    def fig_prior_posterior(self, est):
        """``PlotPosteriorDistributions.m``: prior and posterior densities (and the posterior mode), 3 x 3 per figure; fills
        oo_.prior_density as the routine does."""
        from .posterior import prior_density
        from .results_post import _dynare_parameter_name
        from .matlab import farr
        if not self.fig_on():
            return
        R = _R_()
        g = self.gfx
        npar = len(est.names)
        prior = self._param_tree(est, [0.0] * npar, "oo_.prior_density")
        # ~issmc(options_) && ~options_.mh_posterior_mode_estimation: only then is there a mode line
        smc = (str(self.opt("posterior_sampler_options.posterior_sampling_method", "")) in ("hssmc", "online", "dsmh", "dime_mcmc")
               or self.opt_flag("mh_posterior_mode_estimation"))
        fig_no = sub = 0
        for i, name in enumerate(est.names):
            sub += 1
            if sub == 1:
                fig_no += 1
                g.figure("Priors and posteriors")
            x2, f2 = prior_density(est, i)
            nam = _dynare_parameter_name(est, name)
            self._put_param(prior, name, R.mat(np.column_stack([x2, f2])))
            top2 = np.nanmax(f2)
            tree = lambda fld: self._get_param(self.oo_[fld], name)      # noqa: E731
            dens = np.asarray(farr(tree("posterior_density")), float)
            x1, f1 = dens[:, 0], dens[:, 1]
            pmod = None if smc else float(tree("posterior_mode"))
            top0 = max(np.nanmax(f1), top2)
            borneinf = min(x1[0], x2[0])
            bornesup = max(x1[-1], x2[-1])
            g.subplot(3, 3, sub)
            g.plot(x2, f2, "-k", linewidth=2, color=[0.7, 0.7, 0.7])
            g.hold()
            g.plot(x1, f1, "-k", linewidth=2)
            if pmod is not None:
                g.plot([pmod, pmod], [0.0, 1.1 * top0], "--g", linewidth=2)
            g.axis([borneinf, bornesup, 0, 1.1 * top0])
            g.title(nam)
            if sub == 9 or i == npar - 1:
                self._fig_save(f"{self.name}/graphs/{self.name}_PriorsAndPosteriors{fig_no}")
                sub = 0
        self.set_oo("prior_density", prior)
        self.tex_priors_posteriors(npar)

    @_together
    def fig_posterior_irf(self, mom, shocks, variables, periods):
        """``PosteriorIRF_core2.m``: the posterior IRFs with their HPD bands, 3 x 3 per figure, in ``<dname>/Output``.
        ``mom`` is posterior.moments_along_draws' dict over (periods, variables, shocks selected)."""
        if not self.fig_on() or self.opt_flag("no_graph.posterior"):
            return
        g = self.gfx
        m = self.model
        relative = self.opt_flag("relative_irf")
        thr = float(self.opt("impulse_responses.plot_threshold", 1e-10))
        sel = {int(i): a for a, i in enumerate(shocks)}
        nvar = len(variables)
        x = np.arange(1, periods + 1)
        subplotnum = 0
        shown = [(m.exo_names[i], [np.max(np.abs(mom["mean"][:, j, a])) >= thr for j in range(nvar)]) for i, a in sorted(sel.items())]
        endo, endo_tex = self._tex_names("endo")
        titles = [f"${endo_tex[endo.index(v)]}$" for v in variables] if self._tex_on() else list(variables)
        self.tex_bayesian_irf(shown)
        for i in range(len(m.exo_names)):
            figunumber = 0
            for j in range(nvar):
                mean = mom["mean"][:, j, sel[i]] if i in sel else np.zeros(periods)
                if np.max(np.abs(mean)) >= thr:
                    subplotnum += 1
                    if subplotnum == 1:
                        g.figure(("Relative response to orthogonalized shock to " if relative
                                  else "Orthogonalized shock to ") + m.exo_names[i])
                    g.subplot(3, 3, subplotnum)
                    lo, hi = mom["hpd_inf"][:, j, sel[i]], mom["hpd_sup"][:, j, sel[i]]
                    if not np.isnan(np.min(lo)):
                        base = float(np.min(lo))
                        g.area(x, hi, FaceColor=[.9, .9, .9], BaseValue=base)
                        g.hold()
                        g.area(x, lo, FaceColor=[1, 1, 1], BaseValue=base)
                    g.plot(x, mean, "-k", linewidth=3)
                    g.xlim([1, periods])
                    g.hold()
                    g.title(titles[j])
                if subplotnum == 9 or (j == nvar - 1 and subplotnum > 0):
                    figunumber += 1
                    self._fig_save(f"{self.name}/Output/{self.name}_Bayesian_IRF_{m.exo_names[i]}_{figunumber}")
                    subplotnum = 0

    #: pm3's figure titles (tit1) by the name of the oo_ field (name3); the others (trend coefficients, initial state) draw nothing
    _PM3_TITLES = {"SmoothedVariables": "Smoothed variables", "SmoothedShocks": "Smoothed shocks",
                   "Constant": "Smoothed constant", "Trend": "Smoothed trend", "UpdatedVariables": "Updated Variables",
                   "SmoothedMeasurementErrors": "Smoothed measurement errors",
                   "FilteredVariables": "One step ahead forecast (filtered variables)",
                   "MeanForecast": "Forecasted variables (mean)", "PointForecast": "Forecasted variables (point)",
                   "PointForecastME": "Forecasted variables (point) with ME",
                   "Occbin_Regime": "OccBin regime", "Occbin_Realtime_Regime": "OccBin realtime regime"}

    @_together
    def fig_pm3(self, name, s, names):
        """``pm3_core.m``: the posterior mean and deciles of a smoothed or forecast object, 3 x 3 per figure."""
        from .matlab import farr
        if not self.fig_on() or self.opt_flag("no_graph.posterior") or name not in self._PM3_TITLES:
            return
        g = self.gfx
        tit1 = self._PM3_TITLES[name]
        nvar = len(names)
        means = [np.asarray(farr(s["Mean"][v]), float).ravel() for v in names]
        if all(np.all(np.isnan(mu)) for mu in means):
            return
        n2 = means[0].size
        # OccBin regimes (duration, start of each constraint): 2 per figure on a 2 x 2 grid, and every figure has the same
        # file name, <name>_Occbin_Regime_ (prior_posterior_statistics.m passes empty names), so the last one stays: as Dynare
        regime = name.startswith("Occbin_")
        per, nn = (2, 2) if regime else (9, 3)
        self.tex_pm3(name, tit1, list(names), [not np.all(np.isnan(mu)) for mu in means], per_figure=per, across=nn,
                     suffixes=[""] * nvar if regime else None)
        figunumber = subplotnum = 0
        g.figure(f"{tit1} {figunumber + 1}")
        for i, v in enumerate(names):
            if not np.all(np.isnan(means[i])):
                subplotnum += 1
                g.subplot(nn, nn, subplotnum)
                g.hold()
                dec = np.asarray(farr(s["deciles"][v]), float).reshape(9, -1)
                for k in range(9):
                    g.plot(np.arange(1, n2 + 1), dec[k, :], "-g", linewidth=0.5)
                g.plot(np.arange(1, n2 + 1), means[i], "-k", linewidth=1)
                g.xlim([1, n2])
                g.title(v)
            if subplotnum == per or i == nvar - 1:
                self._fig_save(f"{self.name}/graphs/{self.name}_{name}_{'' if regime else v}")
                subplotnum = 0
                figunumber += 1
                if i != nvar - 1:
                    g.figure(f"{name} {figunumber + 1}")

    @_together
    def fig_brooks_gelman(self, est, mc, names):
        """The convergence figures of ``mcmc_diagnostics.m`` (Brooks and Gelman, 1998; only for more than one chain):
        ``<fname>_udiag<k>`` (``brooksgelman.plotrows`` parameters per figure) and ``<fname>_mdiag``."""
        from . import posterior as _post
        if not self.fig_on():
            return
        g = self.gfx
        bg = _post.brooks_gelman(mc, drop=float(self.opt("mh_drop", 0.5)))
        if bg["univariate"] is None:
            return
        xx = np.asarray(bg["x"], float)
        uni = bg["univariate"]
        npar = uni.shape[2]
        npardisp = int(self.opt("convergence.brooksgelman.plotrows", 3))
        crits = ("Interval", "m2", "m3")

        def panels(k_list, nr, nc):
            boxplot = 1
            for k in k_list:
                for c, crit in enumerate(crits):
                    g.subplot(nr, nc, boxplot)
                    g.plot(xx, uni[:, 2 * c, k], "-b")
                    g.hold()
                    g.plot(xx, uni[:, 2 * c + 1, k], "-r")
                    g.xlim([xx[0], xx[-1]])
                    g.title(f"{names[k]} ({crit})")
                    boxplot += 1
        pages = npar // npardisp
        k = 0
        for i in range(1, pages + 1):
            g.figure("MCMC univariate convergence diagnostic (Brooks and Gelman,1998)")
            panels(range(k, k + npardisp), npardisp, 3)
            k += npardisp
            self._fig_save(f"{self.name}/graphs/{self.name}_udiag{i}")
        reste = npar - k
        if reste:
            nr, nc = (3, 1) if reste == 1 else (npardisp, 3)
            g.figure("MCMC univariate convergence diagnostic (Brooks and Gelman, 1998)")
            panels(range(k, npar), nr, nc)
            self._fig_save(f"{self.name}/graphs/{self.name}_udiag{pages + 1}")
        multi = bg["multivariate"]
        if multi is not None:
            g.figure("Multivariate convergence diagnostic")
            for c, crit in enumerate(crits):
                g.subplot(3, 1, c + 1)
                g.plot(xx, multi[:, 2 * c], "-b")
                g.hold()
                g.plot(xx, multi[:, 2 * c + 1], "-r")
                g.xlim([xx[0], xx[-1]])
                g.title(crit)
            self._fig_save(f"{self.name}/graphs/{self.name}_mdiag")
        self.tex_brooks_gelman(npar, npardisp, multi is not None)

    # ------------------------------------------------------------------ OccBin
    @_together
    def fig_occbin(self, var_list, steady_state):
        """``+occbin/graph.m``: the piecewise-linear and linear paths of the variables (and shocks) listed, in deviation from
        the steady state unless ``steady_state``."""
        from .matlab import farr
        if not self.fig_on():
            return
        R = _R_()
        m = self.model
        occ = self.oo_.get("occbin")
        if not hasattr(occ, "keys") or "simul" not in occ:
            raise R.ResultsError("occbin_graph: oo_.occbin.simul is empty: run occbin_solver first")
        sim = occ["simul"]
        orig = int(self.M_["orig_endo_nbr"])
        names = list(var_list) or list(m.endo_names[:orig])
        endo = [v for v in dict.fromkeys(names) if v in m._ie]
        exo = [v for v in dict.fromkeys(names) if v in m.exo_names]
        i_var = [m._ie[v] for v in endo]
        pw = np.asarray(farr(sim["piecewise"]), float)
        nper = pw.shape[0]
        data = [pw[:, i_var]]
        legend_list = ["Piecewise Linear"]
        has_lin = "linear" in sim
        if has_lin:
            data.append(np.asarray(farr(sim["linear"]), float)[:, i_var])
            legend_list.append("Linear")
        ys = np.asarray(farr(sim["ys"]), float).ravel(order="F")
        if not steady_state:
            data = [d - ys[i_var][None, :] for d in data]
        titles = list(endo)
        if exo:
            exo_pos = np.atleast_1d(np.asarray(farr(sim["exo_pos"]), float)).ravel(order="F").astype(int)
            seq = np.asarray(farr(sim["shocks_sequence"]), float)
            if seq.ndim == 1:
                seq = seq.reshape(-1, 1)
            cols = []
            for v in exo:
                hit = np.flatnonzero(exo_pos == m.exo_names.index(v) + 1)
                if hit.size == 0:
                    raise R.ResultsError(f"occbin_graph: {v} was not part of the shocks for OccBin.")
                cols.append(int(hit[0]))
            ex = np.vstack([seq[:, cols], np.zeros((nper - seq.shape[0], len(cols)))])
            data[0] = np.column_stack([data[0], ex])
            if has_lin:
                data[1] = np.column_stack([data[1], np.full((nper, len(cols)), np.nan)])
            titles += exo
        n_endo, n_exo = len(endo), len(exo)
        ndim = len(data)
        g = self.gfx
        nbplt, nr, nc, lr, lc, nstar = pltorg(n_endo + n_exo)
        tex = self._tex_on() and self._tex_graph_eps()
        if tex:                                               # write_latex_header of graph.m
            f = self.tex_open(f"{self.name}/graphs/{self.name}_occbin.tex")
            f.fprintf(r"%% TeX eps-loader file generated by occbin.make_chart.m (Dynare).\n")
            f.fprintf("%% " + datestr_now() + r"\n")
            f.fprintf(r" \n")
        for fig in range(1, nbplt + 1):
            g.figure(f"OccBin simulated paths, figure {fig}")
            for plt in range(1, nstar + 1):
                k = (fig - 1) * nstar + plt
                if fig == nbplt and lr != 0:
                    g.subplot(lr, lc, plt)
                else:
                    g.subplot(nr, nc, plt)
                g.plot([1, nper], [0, 0], "--k", linewidth=0.5)
                g.hold()
                x = np.arange(1, nper + 1)
                g.plot(x, data[0][:, k - 1], "b-", linewidth=2)
                if ndim == 2 and k <= n_endo:
                    g.plot(x, data[1][:, k - 1], "r--", linewidth=2)
                vals = np.concatenate([d[:, k - 1] for d in data])
                max_y = np.nanmax(vals) if np.any(~np.isnan(vals)) else np.nan
                min_y = np.nanmin(vals) if np.any(~np.isnan(vals)) else np.nan
                y_bottom = min_y - .01 * abs(min_y)
                y_top = max_y + 0.01 * abs(max_y)
                if y_bottom == y_top:
                    y_top = y_bottom + 1
                g.axis([1, nper, y_bottom, y_top])
                if plt == 1:
                    g.legend(legend_list, box="off")
                g.title(titles[k - 1])
                if n_endo + n_exo == k:
                    break
            self._fig_save(f"{self.name}/graphs/{self.name}_occbin_{fig}")
            if tex:
                # graph.m divides by nc for the last figure and by lc (of the last figure) for the others
                div = nc if fig == nbplt else lc
                width = float(self.opt("figures.textwidth", 0.8)) * (min(plt / div, 1) if div else 1.0)
                f.fprintf(r"\\begin{figure}[H]\n")
                f.fprintf(r"\\centering \n")
                f.fprintf(r"\\includegraphics[width=%2.2f\\textwidth]{%s_occbin_%s}\n", width, f"{self.name}/graphs/{self.name}", str(fig))
                f.fprintf(r"\\caption{Simulated time paths over time. Blue solid line: taking occasionally binding constraint into "
                          r"account. Red dashed line: ignoring constraint.}\n")
                f.fprintf(r"\\label{Fig:occbin:%s}\n", str(fig))
                f.fprintf(r"\\end{figure}\n")
                f.fprintf(r" \n")
        if tex:
            f.fprintf(r" \n")
            f.fprintf(r"%% End Of TeX file. \n")
            f.close()

    @_together
    def fig_occbin_irfs(self, irfs, options, var_list):
        """``+occbin/plot_irfs.m``: linear (solid) and piecewise-linear (dashed) OccBin impulse responses, one set of figures
        per shock and sign of options_.occbin.plot_irf.shocksigns.  Dynare draws them under ``nograph`` too."""
        R = _R_()
        m = self.model
        po = R.struct_get(options, "occbin.plot_irf")
        names = [str(x) for x in options["irf_shocks"].items] if "irf_shocks" in options else list(m.exo_names)
        for v in names:
            if v not in m.exo_names:
                raise R.ResultsError(f"Shock {v} is not defined!")
        var_list = list(var_list) or list(m.endo_names[:int(self.M_["orig_endo_nbr"])])
        var_list = [v for v in dict.fromkeys(var_list) if v in m._ie]
        nrows, ncols = int(float(np.ravel(po["nrows"])[0])), int(float(np.ravel(po["ncols"])[0]))
        npan = nrows * ncols
        simul_name = str(po["simulname"]) if np.size(po["simulname"]) else ""
        save_name = simul_name + "_" if simul_name else ""
        scaling = po["endo_scaling_factor"]
        scaling = list(scaling.items) if hasattr(scaling, "items") and not hasattr(scaling, "keys") else None
        length = int(float(np.ravel(options["irf"])[0]))
        threshold = float(self.opt("impulse_responses.plot_threshold", 1e-10))
        signs = po["shocksigns"]
        signs = [str(x) for x in (signs.items if hasattr(signs, "items") and not hasattr(signs, "keys") else [signs])]
        tex = self._tex_on() and self._tex_graph_eps()
        if tex:
            f = self.tex_open(f"{self.name}/latex/{self.name}_occbin_irfs.tex")
            f.fprintf(r"%% TeX eps-loader file generated by occbin.plot_irfs.m (Dynare).\n")
            f.fprintf("%% " + datestr_now() + r"\n")
            f.fprintf(r" \n")
        ys = np.ravel(np.asarray(self.oo_["steady_state"], float))
        g = self.gfx
        for sign in signs:
            if sign not in ("pos", "neg"):
                raise R.ResultsError(f"Unknown shock sign {sign}")
            title_sign = "positive" if sign == "pos" else "negative"
            for shock in names:
                ifig = isub = 0
                for j, var in enumerate(var_list, 1):
                    if (j - 1) % npan == 0:
                        g.figure(f"OccBin IRFs to {title_sign} {shock} shock {simul_name}")
                        ifig, isub = ifig + 1, 0
                    isub += 1
                    factor = 1.0 if scaling is None else float(np.ravel(scaling[j - 1])[0])
                    g.subplot(nrows, ncols, isub)
                    field = f"{var}_{shock}_{sign}"
                    n_max = 0
                    last = None
                    for kind, fmt, label in (("linear", "-", "linear"), ("piecewise", "r--", "piecewise linear")):
                        paths = irfs[kind]
                        if field not in paths:
                            self.warnings.append(f"occbin.plot_irfs: no {label} IRF for {var} to {shock} detected")
                            continue
                        v = np.ravel(np.asarray(paths[field], float)).copy()
                        v[np.abs(v) < threshold] = 0.0
                        if float(np.ravel(po["add_steadystate"])[0]):
                            v = v + ys[m._ie[var]]
                        k = min(length, v.size)
                        g.plot(v[:k] * factor, None, fmt, linewidth=2)
                        n_max, last = max(n_max, k), v
                    if last is not None:
                        g.plot(np.zeros(min(n_max, last.size)), None, "k-", linewidth=1.5)
                        if n_max > 1:
                            g.xlim([1, n_max])
                    g.title(var)
                    if isub == 1:
                        g.legend(["Linear", "Piecewise"], box="off")
                    if j % npan == 0 or j == len(var_list):
                        stem = f"_irf_occbin_{save_name}{shock}_{sign}_{ifig}"
                        self._fig_save(f"{self.name}/graphs/{self.name}{stem}")
                        if tex:
                            width = float(self.opt("figures.textwidth", 0.8)) * min((j - 1) / ncols, 1)
                            f.fprintf(r"\\begin{figure}[H]\n")
                            f.fprintf(r"\\centering \n")
                            f.fprintf(r"\\includegraphics[width=%2.2f\\textwidth]{%s_irf_occbin_%s}\n", width,
                                      f"{self.name}/graphs/{self.name}", f"{save_name}{shock}_{sign}_{ifig}")
                            f.fprintf(r"\\caption{OccBin IRFs to  %s shock to %s}\n", title_sign, shock)
                            f.fprintf(r"\\label{Fig:occbin_irfs:%s}\n", f"{save_name}{shock}_{sign}_{ifig}")
                            f.fprintf(r"\\end{figure}\n")
                            f.fprintf(r"\n")
        if tex:
            f.fprintf(r"%% End Of TeX file.")
            f.close()

    def fig_occbin_regimes(self, regimes):
        """``+occbin/plot_regimes.m``: for every period the start of each expected regime (red: binding, blue: slack)."""
        R = _R_()
        elems = regimes.elems if hasattr(regimes, "elems") else [regimes]
        shape = regimes.shape if hasattr(regimes, "elems") else (1, 1)
        nper, nrow = shape[1], shape[0]
        nconstr = len(elems[0].keys()) // 2
        suffix = [""] if nconstr == 1 else ["1", "2"]
        g = self.gfx
        g.figure(f"{self.name}: OccBin regimes")
        tex = self._tex_on() and self._tex_graph_eps()
        scheme, shades = self._palette_scheme(), {True: "r", False: "b"}
        if scheme.changed:
            got = scheme.assign(["slack", "binding"], hatch_from=0)
            shades = {True: got["binding"][0], False: got["slack"][0]}
        for k, s in enumerate(suffix):
            g.subplot(nconstr, 1, k + 1)
            for t in range(1, nper + 1):
                e = elems[(t - 1) * nrow]                    # regimes(t): the t-th element in column-major order
                if "regime" + s not in e:
                    raise R.ResultsError("occbin.plot_regimes: the argument is not a regime history")
                flags = np.ravel(np.asarray(e["regime" + s], float))
                starts = np.ravel(np.asarray(e["regimestart" + s], float))
                starts = np.append(starts, starts.max())
                for r, binding in enumerate(flags):
                    colour = shades[bool(binding)]
                    mark = "*" if binding else "o"
                    if isinstance(colour, str):
                        g.plot([t], [starts[r]], mark + colour)
                        g.hold()
                        g.plot([t, t], starts[r:r + 2], "-" + colour)
                    else:
                        g.plot([t], [starts[r]], mark, color=colour)
                        g.hold()
                        g.plot([t, t], starts[r:r + 2], "-", color=colour)
            if nper > 1:
                g.xlim([1, nper])
            g.title(f"Regime {k + 1}")
            g.xlabel("Historic period (blue: slack, red: binding)" if not scheme.changed
                     else "Historic period (o: slack, *: binding)")
            g.ylabel("Regime: expected start")
        self._fig_save(f"{self.name}/graphs/{self.name}_occbin_regimes")
        if tex:
            f = self.tex_open(f"{self.name}/latex/{self.name}_occbin_regimes.tex")
            f.fprintf(r"%% TeX eps-loader file generated by occbin.plot_regimes.m (Dynare).\n")
            f.fprintf("%% " + datestr_now() + r"\n")
            f.fprintf(r" \n")
            f.fprintf(r"\\begin{figure}[H]\n")
            f.fprintf(r"\\centering \n")
            f.fprintf(r"\\includegraphics[width=%2.2f\\textwidth]{%s_occbin_regimes}\n", float(self.opt("figures.textwidth", 0.8)),
                      f"{self.name}/graphs/{self.name}")
            f.fprintf(r"\\caption{OccBin: regime evolution over time.}\n")
            f.fprintf(r"\\label{Fig:occbin_regimes}\n")
            f.fprintf(r"\\end{figure}\n")
            f.fprintf(r"\n")
            f.close()

    # ------------------------------------------------------------------ rplot
    def fig_rplot(self, s1):
        """``rplot.m``: the simulated trajectories of oo_.endo_simul / oo_.exo_simul (``options_.rplottype``: 0 all in one
        plot, 1 one figure each, 2 subplots)."""
        from .matlab import farr
        R = _R_()
        es = self.oo_.get("endo_simul")
        if es is None or np.asarray(farr(es)).size == 0:
            raise R.ResultsError("MATLAB error in the .mod file: rplot: oo_.endo_simul is empty.")
        if not self.fig_on():
            return
        smpl = self.opt("smpl", 0)
        if not (np.ndim(smpl) == 0 and float(smpl) == 0):
            raise R.ResultsError("rplot: options_.smpl (dsample) is not supported by pydyn.dynare()")
        m = self.model
        endo_simul = np.asarray(farr(es), float)
        ml = int(self.M_["maximum_lag"])
        ix = np.arange(1 - ml, endo_simul.shape[1] - ml + 1)
        rows = []
        for v in s1:
            if v in m._ie:
                rows.append(endo_simul[m._ie[v], :])
            elif v in m.exo_names:
                rows.append(np.asarray(farr(self.oo_["exo_simul"]), float)[:, m.exo_names.index(v)])
            else:
                raise R.ResultsError("MATLAB error in the .mod file: rplot: One of the variables specified does not exist")
        y = np.vstack(rows)
        i = np.arange(max(1, ml), endo_simul.shape[1] + 1)            # 1-based columns
        x = ix[i - 1]
        g = self.gfx
        rt = int(self.opt("rplottype", 0) or 0)
        stem = lambda v: f"{self.name}/graphs/SimulatedTrajectory_{v}"      # noqa: E731
        if rt == 0:
            g.figure("Simulated Trajectory")
            g.plot(x, y[:, i - 1])
            g.title("Plot of " + " ".join(s1))
            g.xlabel("Periods")
            g.xlim([x.min(), x.max()])
            if len(s1) > 1:
                g.legend(s1)
            self._fig_save(stem(s1[0]))
        elif rt == 1:
            for j, v in enumerate(s1):
                g.figure("Simulated Trajectory")
                g.plot(x, y[j, i - 1])
                g.xlim([x.min(), x.max()])
                g.title("Plot of " + v)
                g.xlabel("Periods")
                self._fig_save(stem(v))
        elif rt == 2:
            g.figure("Simulated Trajectory")
            nl = max(1, int(np.fix(y.shape[0] / 4)))
            nc = int(np.ceil(y.shape[0] / nl))
            for j, v in enumerate(s1):
                g.subplot(nl, nc, j + 1)
                g.plot(x, y[j, i - 1])
                g.hold()
                if v in m._ie:
                    ss = np.asarray(farr(self.oo_["steady_state"]), float).ravel()[m._ie[v]]
                else:
                    ss = np.asarray(farr(self.oo_["exo_steady_state"]), float).ravel()[m.exo_names.index(v)]
                g.plot(x, ss * np.ones(i.size), "r:")
                g.xlabel("Periods")
                g.ylabel(v)
                g.title("Plot of " + v)
            self._fig_save(stem(s1[0]))
