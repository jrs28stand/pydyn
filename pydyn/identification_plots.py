# This file is part of pydyn.
#
# It follows matlab/+identification/plot.m of Dynare 7.2 (Copyright (C) 2008-2026 Dynare Team, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``identification.plot``: the figures of the ``identification`` command and their LaTeX loaders, in ``<name>/identification``.

============================================  =====================================================================
file ``<name>_...``                           figure
============================================  =====================================================================
``ident_strength_<title>``                    identification strength and sensitivity component of every parameter
``sensitivity_<title>``                       sensitivity of the moments, the solution and the model (``advanced``)
``ident_collinearity_<title>_<j>``            collinearity patterns with groups of ``j`` parameters (``advanced``)
``ident_pattern_<title>_1``, ``_2``           the singular vectors of the information matrix (``advanced``)
``MC_sensitivity``                            mean sensitivity over the Monte Carlo sample
``ident_COND``                                condition numbers over the sample (``advanced``)
``MC_HighestCondNumber{LRE,Model,Moments}``   Monte Carlo filtering of the draws with the highest condition numbers (``advanced``)
``MC_ident_pattern_1``, ``_2``                singular vectors over the sample (``advanced``)
============================================  ====================================================================="""
from __future__ import annotations

import math

import numpy as np

from . import gsa as _g
from . import reflapack as _rl
from .latex import datestr_now

_TITLES = {"ML_Starting_value": "ML starting value", "calibration": "Calibration", "posterior_mode": "Posterior mode",
           "posterior_mean": "Posterior mean", "posterior_median": "Posterior median", "prior_mode": "Prior mode",
           "prior_mean": "Prior mean", "Current_params": "Current parameter values", "Random_prior_params": "Random prior parameter draw"}


def _v(x):
    return np.asarray(x, float).ravel()


def _log(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return _rl.log(np.asarray(x, float)) if _rl.exact() else np.log(np.asarray(x, float))


def _share(x):
    """``x ./ max(x)`` (Octave's ``max`` leaves NaN out)."""
    x = _v(x)
    top = np.fmax.reduce(x) if x.size else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        return x / top


def _order(x):
    return np.argsort(_v(x), kind="stable")


def hist10(y):
    """``[freq, x] = hist(y)``: ten bins between the smallest and the largest finite value (Octave's hist.m)."""
    y = _v(y)
    fin = y[np.isfinite(y)]
    n, lo, hi = 10, fin.min(), fin.max()
    x = ((hi - lo) * np.arange(1.0, 2 * n, 2) + 2 * n * lo) / (2 * n) if lo != hi else np.arange(-4.0, 6.0) + lo
    cut = (x[:-1] + x[1:]) / 2
    count = np.concatenate([[0], [np.sum(y <= c) for c in cut], [np.sum(~np.isnan(y))]])
    return np.diff(count).astype(float), x


class IdentificationPlotsMixin:
    def plot_identification(self, ident, out):
        """The calls of ``identification.plot`` in ``identification.run`` for the result ``out`` of :meth:`Identification.run`."""
        if not self.fig_on():
            return
        point, extra, o = out["point"], out["extra"], ident.opts
        from .results_post import _dynare_parameter_name
        names = [_dynare_parameter_name(ident.est, n) for n in ident.names] if ident.prior_exist else list(ident.names)
        p = _Plots(self, names, ident.tex_names() if self._tex_on() else None)

        def ready(tag):
            d = point if tag == "point" else extra
            mom, hess = d.get(f"ide_moments_{tag}"), d.get(f"ide_hess_{tag}")
            return (mom, hess, d[f"ide_reducedform_{tag}"], d[f"ide_dynamic_{tag}"]) if mom and hess and "ide_strength_dMOMENTS" in hess else None
        found = ready("point")
        if not o["no_identification_strength"] and found:
            p.point(*found, bool(o["advanced"]), out["label"], _TITLES.get(out["label"], out["label"]))
        if "IDE_MOMENTS" in extra and "ide_strength_dMOMENTS" in (point.get("ide_hess_point") or {}):
            p.sample(extra["pdraws"], extra["IDE_MOMENTS"], point["ide_hess_point"], extra["IDE_REDUCEDFORM"], extra["IDE_DYNAMIC"],
                     bool(o["advanced"]), "MC sample ")
        for tag, title in (("max", "Draw with HIGHEST condition number"), ("min", "Draw with SMALLEST condition number")):
            found = ready(tag)
            if found:
                p.point(*found, True, title, title)


class _Plots:
    def __init__(self, res, names, tex_names):
        self.res, self.gfx = res, res.gfx
        self.names, self.labels, self.tex_names = names, tex_names or names, tex_names
        self.base = f"{res.name}/identification/{res.name}"

    # ------------------------------------------------------------------ helpers
    def bars(self, *series):
        """``bar(1:n, [a b ...])``: one series beside the other."""
        x = np.arange(1.0, len(series[0]) + 1)
        for k, y in enumerate(series):
            self.gfx.bar(x, y, group=(k, len(series)))

    def under(self, order, y=None):
        """The parameters' names under the axis, ``y`` the lower limit (default: the automatic one of what is drawn)."""
        for i, k in enumerate(order):
            self.gfx.text(i + 1, y, self.labels[k], rotation=90, ha="center", va="top")

    def frame(self, order, drawn):
        n = len(order)
        self.gfx.set_xlim([0, n + 1])
        self.gfx.no_ticks("x")
        self.under(order, _g.axis_limits(np.concatenate([[0.0]] + [_v(d) for d in drawn]))[0])

    def dots(self, x, y, color="k"):
        self.gfx.plot(x, y, "o", markersize=7, color=color)

    def save(self, stem, caption, label):
        """``dyn_saveas`` and the loader."""
        res = self.res
        self.res._fig_save(f"{self.base}_{stem}")
        if self.tex_names is None or not res._tex_graph_eps():
            return
        f = res.tex_open(f"{self.base}_{stem}.tex")
        f.fprintf(r'%% TeX eps-loader file generated by identification.plot.m (Dynare).\n')
        f.fprintf("%% " + datestr_now() + r'\n\n')
        f.fprintf(r'\\begin{figure}[H]\n')
        f.fprintf(r'\\centering \n')
        f.fprintf(r'\\includegraphics[width=0.8\\textwidth]{%s}\n', f"{self.base}_{stem}")
        f.fprintf(r'\\caption{%s}', caption)
        f.fprintf(r'\\label{Fig:%s}\n', label)
        f.fprintf(r'\\end{figure}\n\n')
        f.fprintf(r'%% End Of TeX file. \n')
        f.close()

    # ------------------------------------------------------------------ SampleSize == 1
    def point(self, mom, hess, rf, dyn, advanced, title, tex_title):
        gfx = self.gfx
        file_title = title.replace(" ", "_").replace(".", "")
        strength, prior = _v(hess["ide_strength_dMOMENTS"]), _v(hess["ide_strength_dMOMENTS_prior"])
        order, n = _order(strength), len(strength)
        gfx.figure(f"{title} - Identification using info from observables")
        x = np.arange(1.0, n + 1)
        known = _v(hess["identified_parameter_indices"]).astype(int) - 1
        zero = set((_v(hess["sensitivity_zero_pos"]).astype(int) - 1).tolist())
        info = "asymptotic" if np.ravel(hess["flag_score"])[0] else "moments"

        def panel(k, a, b, marks, head):
            gfx.subplot(2, 1, k)
            la, lb = _log(a[order]), _log(b[order])
            both = not np.all(np.isnan(b))
            self.bars(*((la, lb) if both else (la,)))
            self.dots(x - 0.15, la)
            self.dots(x + 0.15, lb)
            for shift, which, color in marks:
                at = np.flatnonzero(np.isin(order, which)) + 1.0
                if at.size:                                      # Octave's plot of empty vectors makes no line
                    self.dots(at + shift, np.zeros(len(at)), color)
            self.frame(order, (la, lb))
            gfx.legend(["relative to param value"] + ["relative to prior std"] * both)
            gfx.title(f"{head} with {info} Information matrix (log-scale)")
        marks = []
        for shift, v in ((-0.15, strength), (0.15, prior)):
            lv = _log(v[known])
            if np.isinf(lv).any():
                marks += [(shift, known[np.isinf(lv) & (lv < 0)], "r"), (shift, known[np.isinf(lv) & (lv > 0)], "w")]
        panel(1, strength, prior, marks, "Identification strength")
        d, dp = _v(hess["deltaM"]), _v(hess["deltaM_prior"])
        marks = []
        for shift, v in ((-0.15, d), (0.15, dp)):
            at = np.flatnonzero(np.isinf(_log(v)))
            if at.size:
                marks.append((shift, [i for i in at if i not in zero], "w"))
        panel(2, d, dp, marks, "Sensitivity component")
        self.save(f"ident_strength_{file_title}", f"{tex_title}  - Identification using info from observables.", f"ident:{title.rstrip()}")
        if not advanced:
            return
        sm, sr, sd = (_v(a) for a in (mom["si_dMOMENTSnorm"], rf["si_dREDUCEDFORMnorm"], dyn["si_dDYNAMICnorm"]))
        if np.all(np.isnan(np.concatenate([sm, sr, sd]))):
            print("\nIDENTIFICATION: Skipping sensitivity plot, because standard deviation of parameters is NaN, possibly due to the use of ML.")
        else:
            gfx.figure(f"{title} - Sensitivity plot")
            gfx.subplot(2, 1, 1)
            cols = [_share(sm), _share(sr), np.concatenate([np.full(len(sr) - len(sd), np.nan), _share(sd)])]
            cols = [_log(c[order] * 100) for c in cols]
            self.bars(*cols)
            self.frame(order, cols)
            gfx.legend(["Moments", "Model", "LRE model"])
            gfx.title("Sensitivity bars using derivatives (log-scale)")
            self.save(f"sensitivity_{file_title}", f"{tex_title}  - Sensitivity plot.", f"sensitivity:{title.rstrip()}")
        self.collinearity(mom, n, title, file_title, tex_title)
        self.singular_vectors(hess, n, title, file_title)

    def collinearity(self, mom, n, title, file_title, tex_title):
        gfx, cosn = self.gfx, np.asarray(mom["cosndMOMENTS"], float)
        cosn = cosn.reshape(n, -1)
        pars = np.asarray(mom["pars"], dtype=object).reshape(cosn.shape)
        for j in range(cosn.shape[1]):
            pax = np.full((n, n), np.nan)
            for i in range(n):
                for k in _v(pars[i, j]):
                    if not np.isnan(k):
                        pax[i, int(k) - 1] = cosn[i, j]
            head = f"{title} - Collinearity patterns with {j + 1} parameter(s)"
            gfx.figure(head)
            gfx.image(pax, (0, 1))
            gfx.no_ticks("xy")
            for k in range(n):
                gfx.text(k + 1, 0.5, self.labels[k], rotation=90, ha="center", va="bottom")
                gfx.text(0.5, k + 1, self.labels[k], rotation=0, ha="right", va="center")
            gfx.xlabel(head)
            self.save(f"ident_collinearity_{file_title}_{j + 1}", f"{tex_title}  - Collinearity patterns with {j + 1} parameter(s).",
                      f"collinearity:{title.rstrip()}:{j + 1}_pars")

    def singular_vectors(self, hess, n, title, file_title):
        gfx = self.gfx
        A = np.asarray(hess["AHess"], float)
        _, s, Vt = _rl.svd_econ(A) if _rl.exact() else np.linalg.svd(A)
        what = "Information matrix" if np.ravel(hess["flag_score"])[0] else "moments Information matrix"
        heads = [f"{title} - Identification patterns ({what})" + ("" if n < 5 else ": SMALLEST SV")]
        figs = [gfx.figure(heads[0])]
        if n >= 5:
            heads.append(f"{title} - Identification patterns ({what}): HIGHEST SV")
            figs.append(gfx.figure(heads[1]))
        for j in range(1, min(n, 8) + 1):
            gfx._cur = figs[0 if j < 5 else 1]
            gfx.subplot(4, 1, j if j < 5 else j - 4)
            k = n - j if j < 5 else j - 5
            self.bars(np.abs(Vt[k]))
            gfx.no_ticks("x")
            if j in (4, n, 8):
                self.under(range(n), -0.02)
            gfx.title(f"Singular value {_num2str(s[k])}")
        for k, (fig, head) in enumerate(zip(figs, heads), 1):
            gfx._cur = fig
            self.save(f"ident_pattern_{file_title}_{k}", f"{head}.", f"ident_pattern:{file_title}:{k}")

    # ------------------------------------------------------------------ the Monte Carlo sample
    def sample(self, params, mom, hess, rf, dyn, advanced, title):
        gfx = self.gfx
        params = np.asarray(params, float)
        N, n = params.shape
        order = _order(hess["ide_strength_dMOMENTS"])
        mean = lambda a: _sum(np.asarray(a, float).reshape(N, -1)) / N                       # noqa: E731
        cols = [_share(mean(mom["si_dMOMENTSnorm"]))]
        if advanced:
            lre = _share(mean(dyn["si_dDYNAMICnorm"]))
            cols += [_share(mean(rf["si_dREDUCEDFORMnorm"])), np.concatenate([np.full(n - len(lre), np.nan), lre])]
        cols = [c[order] for c in cols]
        gfx.figure("MC sensitivities")
        gfx.subplot(2, 1, 1)
        self.bars(*cols)
        self.frame(order, cols)
        if advanced:
            gfx.legend(["Moments", "Model", "LRE model"])
        gfx.title("MC mean of sensitivity measures")
        self.save("MC_sensitivity", "MC mean of sensitivity measures", "_MC_sensitivity")
        if not advanced:
            return
        gfx.figure("MC Condition Number")
        sets = (("model", rf, "Model Solution", "Model"), ("moments", mom, "Model Moments", "Moments"), ("LRE model", dyn, "LRE Model", "LRE"))
        for k, (word, ide, _, _) in enumerate(sets, 1):
            gfx.subplot(2, 2, k)
            with np.errstate(divide="ignore", invalid="ignore"):
                freq, x = hist10(_log10(_v(ide["cond"])))
            gfx.bar(x, freq, width=1.0)
            gfx.title(f"log10 of Condition number in the {word}")
        self.res._fig_save(f"{self.base}_ident_COND")
        self.filtering(params, [sets[2], sets[0], sets[1]], N)
        self.sample_vectors(mom, n, title)

    def filtering(self, params, sets, N):
        """``gsa.monte_carlo_filtering_analysis`` for the tenth of the draws with the highest condition numbers."""
        from .results_gsa import GsaRun
        run = GsaRun(self.res, {})
        run.tex, run.tex_names, run.plain = self.tex_names is not None, self.tex_names, self.names
        run.graph_eps = self.res._tex_graph_eps()
        folder = run.store.root / "identification"
        cut = N * 9 // 10 if N % 10 == 0 else int(math.floor(N / 10 * 9))
        for _, ide, what, stem in sets:
            order = _order(ide["cond"])
            title = f"MC Highest Condition Number {what}"
            run.mcf_analysis(params, order[:cut], order[cut:], dict(
                name=f"MC_HighestCondNumber{stem}", figtitle=title, title=title, beha="LOW condition nbr", nobeha="HIGH condition nbr", pvalue_ks=0.1,
                pvalue_corr=0.001, alpha2=0, names=self.names, tex=self.tex_names, folder=folder))

    def sample_vectors(self, mom, n, title):
        from .posterior import posterior_moments
        gfx = self.gfx
        V, S = np.asarray(mom["V"], float), np.asarray(mom["S"], float)
        count = min(n, 8)
        lead = f"{title} - MC Identification patterns (moments): "
        heads = [lead + "HIGHEST SV"] if n < 5 else [lead + "SMALLEST SV", lead + "HIGHEST SV"]
        figs = [gfx.figure(h) for h in heads]
        half = math.ceil(count / 2)
        rows = half if count > 4 else count
        for j in range(1, count + 1):
            low = n < 5 or j <= half
            gfx._cur = figs[0 if low else 1]
            k = V.shape[2] - j if low else j - half - 1
            gfx.subplot(rows, 1, j if low else j - half)
            draws = np.abs(V[:, :, k])
            m = [posterior_moments(draws[:, i], 0.9) for i in range(n)]
            self.bars(np.array([a["median"] for a in m]))
            for side in (0, 1):
                gfx.plot(np.arange(1.0, n + 1), np.array([a["hpd"][side] for a in m]), "--*r")
            gfx.no_ticks("x")
            if j in (4, n, 8):
                self.under(range(n), -0.02)
            gfx.title(f"MEAN Singular value {_num2str(float(_sum(S[:, k:k + 1])[0] / len(S)))}")
        for k, (fig, head) in enumerate(zip(figs, heads), 1):
            gfx._cur = fig
            self.save(f"MC_ident_pattern_{k}", f"{head}.", f"MC_ident_pattern:{k}")


def _sum(a):
    return np.cumsum(a, axis=0)[-1] if _rl.exact() and len(a) else a.sum(axis=0)


def _log10(x):
    if _rl.exact():
        return np.array([math.log10(v) if v > 0 else (-math.inf if v == 0 else math.nan) for v in x])
    return np.log10(x)


def _num2str(x):
    from .results_prior import _num2str as f
    return f(float(x))
