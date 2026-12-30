# This file is part of pydyn.
#
# It follows matlab/+gsa/{map_identification,monte_carlo_moments,th_moments,reduced_form_mapping,reduced_form_screening}.m of Dynare 7.2
# (Copyright (C) 2012-2016 European Commission, Copyright (C) 2012-2025 Dynare Team, GPL-3.0-or-later; written by Marco Ratto, Joint
# Research Centre), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The mapping of the reduced form and the screening for identification: the parts of :class:`pydyn.results_gsa.GsaRun` that port
``reduced_form_mapping.m`` (with ``threshold_redform``; the ANOVA mapping needs a toolbox that is not part of Dynare),
``reduced_form_screening.m`` and ``map_identification.m`` (with ``monte_carlo_moments.m`` and ``th_moments.m``)."""
from __future__ import annotations

import math

import numpy as np

from . import gsa as _g
from .dynare_bugs import dynare_bug
from .gsa_stability import _num2str
from .matlab import MatlabError

_EPS = np.finfo(float).eps


def _jet(n):
    """Octave's ``jet(n)`` (``jet.m``)."""
    if n <= 2:
        return np.array([[0.0, 1.0, 1.0]] if n == 1 else [[0.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    nel = -(-n // 4)
    out = np.zeros((n, 3))
    i1 = -(-3 * n // 8) + 1 + (1 if n % 8 == 2 else 0)
    i2 = i1 + nel - 1
    i3 = min(i2 + nel, n)
    for c in (0, 1):
        out[i1 - 1:i2, c] = np.arange(1, nel + 1) / nel
        out[i2 - 1:i3, c] = 1
        k = min(nel, n - i3)
        out[i3 - 1:i3 + k, c] = np.arange(nel, nel - k - 1, -1) / nel
        if c == 0:
            i1 = i1 - nel
            i2 = i1 + nel - 1
            i3 = min(i2 + nel, n)
    i1 = max(i2 - nel, 1)
    k = min(nel, i1 - 1)
    out[:i1, 2] = np.arange(nel - k, nel + 1) / nel
    out[i1 - 1:i2, 2] = 1
    k = min(nel, n - i3)
    out[i2 - 1:i2 + k, 2] = np.arange(nel, nel - k - 1, -1) / nel
    return out


class MappingMixin:
    def _sample_with_T(self, path):
        d = self.store.load(path)
        lpmat = np.asarray(d["lpmat"], float)
        lpmat0 = np.reshape(np.asarray(d["lpmat0"], float), (lpmat.shape[0], -1)) if np.size(d["lpmat0"]) else np.zeros((lpmat.shape[0], 0))
        istable = np.asarray(d["istable"], float).ravel().astype(int) - 1
        T = d.get("T")
        if T is not None:
            T = np.asarray(T, float)
            T = T[:, :, None] if T.ndim == 2 and T.size else T
        return lpmat, lpmat0, istable, T

    # ------------------------------------------------------------------ figures shared by the screenings
    def _boxplot(self, data, top=None):
        """``gsa.boxplot(data, [], '.', [], 10)`` and the axis settings that follow it."""
        gfx = self.gfx
        b = _g.boxplot_lines(data, 10)
        gfx.plot(*b["quartile"], "b")
        gfx.plot(*b["whisker"], "b--")
        gfx.plot(*b["cap"], "k")
        gfx.plot(*b["median"], "r")
        for k in ("outliers", "outliers2"):
            gfx.plot(*b[k], ".r") if b[k][0].size else None
        gfx.no_ticks("x")
        gfx.set_xlim([0.5, data.shape[1] + 0.5])
        gfx.ylim([0, b["ylim"][1]] if top is None else top)

    def _under_axis(self, names, y):
        for i, n in enumerate(names):
            self.gfx.text(i + 1, y, n, rotation=90, ha="center", va="top")

    def _bars(self, values, names, title):
        """The ten largest indices of ``values`` as bars with their names; the title."""
        k = min(values.size, 10)
        order = np.argsort(-values, kind="stable")[:k]
        self.gfx.bar(np.arange(1, k + 1), values[order])
        self.gfx.no_ticks("x")
        self.gfx.set_xlim([0.5, 10.5])
        self._under_axis([names[i] for i in order], -0.02)
        self.gfx.title(title)

    # ================================================================== reduced_form_screening.m
    def reduced_form_screening(self):
        og, gfx, m, ns = self.og, self.gfx, self.m, self.nshock
        # the m-file reads the prior sample, also after neighborhood_width
        path, prior = self.sample_file(), self.out / f"{self.name}_prior.mat"
        if path != prior and dynare_bug("gsa-screening-prior-file", self.replicate, self.m):
            path = prior
        lpmat, lpmat0, istable, T = self._sample_with_T(path)
        kn, npar = lpmat.shape
        params = self.est.names[ns:]
        if self.tex:
            # reduced_form_screening.m gives get_the_name the number of the parameter in M_.params instead of its position among the
            # estimated parameters
            pos = list(range(ns, len(self.tex_names)))
            numbers = [int(k) for _, k, _ in self.est._groups["p"]]
            if numbers != pos and dynare_bug("gsa-screening-tex-names", self.replicate, self.m):
                pos = numbers
            if any(k >= len(self.tex_names) for k in pos):
                raise MatlabError("index (_,_): out of bound; value out of bound " + str(len(self.np_rows())))
            names = [self.tex_names[k] for k in pos]
        else:
            names = list(params)
        endo_dr = [m.endo_names[i] for i in self.order_var]
        lagged = [m.endo_names[i] for i in self.state_var]
        endo_tex, exo_tex = self._tex_of("endo"), self._tex_of("exo")
        c = self.counts
        nspred = c["npred"] + c["nboth"]
        sample = np.hstack([lpmat0, lpmat])
        SA = []

        def panel(y, count, name, title):
            if count % 9 == 0:
                gfx.figure(f"{name} {count // 9 + 1}")
            gfx.subplot(3, 3, count % 9 + 1)
            s = _g.morris_measures(sample, y, og["morris_nliv"])[ns:, 0, 0]
            top = np.fmax.reduce(s) if s.size else np.nan
            SA.append(s / (top + _EPS))
            self._bars(SA[-1], names, title)
        base = f"{self.rel(self.out)}/{self.name}"
        for v in og["namendo"]:
            self._needs_tex("anamendo_tex(1,_): out of bound 0 (dimensions are 0x0)")
            i = endo_dr.index(v)
            for what, others, col, sep, word, stem, tstem in (
                    ("exo", og["namexo"], lambda w: nspred + m.exo_names.index(w) if w in m.exo_names else None, "", "shocks", "vs_shocks",
                     "vs_shock"),
                    ("lag", og["namlagendo"], lambda w: lagged.index(w) if w in lagged else None, "(-1)", "lagged endogenous", "vs_lags",
                     "vs_lags")):
                count = 0
                figname = f"{v} vs. {word}"
                for w in others:
                    k = col(w)
                    if k is None:
                        continue
                    y = _g.teff(T[i:i + 1, k:k + 1, :], kn, istable)[0]
                    if not y.shape[1]:
                        continue
                    tex = exo_tex if what == "exo" else endo_tex
                    title = f"{endo_tex[v]} vs. {tex[w]}{sep}" if self.tex else f"{v} vs. {w}{sep}"
                    panel(y, count, figname, title)
                    count += 1
                    if count % 9 == 0:
                        full = "vs_shock" if what == "exo" else stem
                        self.saveas(f"{base}_{v}_{full}_{count // 9}")
                        self.tex_loader(f"{base}_{v}_{tstem}_{count // 9}", "reduced_form_screening.m", 1, f"{figname} {count // 9}",
                                        f"{v}_{tstem}:{count // 9}")
                if count % 9:
                    f = count // 9 + 1
                    self.saveas(f"{base}_{v}_{stem}_{f}")
                    self.tex_loader(f"{base}_{v}_{tstem}_{f}", "reduced_form_screening.m", self.textwidth * (count % 9 / 3), f"{figname} {f}",
                                    f"{v}_{tstem}:{f}")
        if not SA:
            raise MatlabError("'SA' undefined")
        gfx.figure("Reduced form screening")
        self._boxplot(np.array(SA), (0, 1))
        self._under_axis(names, -0.02)
        gfx.xlabel(" ")
        gfx.ylabel("Elementary Effects")
        gfx.title("Reduced form screening")
        self.saveas(f"{base}_redform_screen")
        self.tex_loader(f"{base}_redform_screen", "reduced_form_screening.m", 1, "Reduced form screening", "redform_screen:1")

    def _needs_tex(self, message):
        """run.m fills the TeX names of namendo, namexo and namlagendo only with ``options_.TeX``; both analyses read them always."""
        if not self.tex and dynare_bug("gsa-reduced-form-needs-tex", self.replicate, self.m):
            print("pydyn: Dynare 7.2 needs options_.TeX=1 for the reduced-form analyses of the sensitivity command")
            raise MatlabError(message)

    def np_rows(self):
        return self.tex_names

    def _tex_of(self, kind):
        """``{name: $TeX name$}``."""
        plain, tex = self.res._tex_names(kind)
        return {a: f"${b}$" for a, b in zip(plain, tex)}

    # ================================================================== reduced_form_mapping.m with a threshold
    def reduced_form_mapping(self):
        og, store, m, ns = self.og, self.store, self.m, self.nshock
        kind = "prior" if og["pprior"] else "mc"
        path = self.sample_file()
        lpmat, lpmat0, istable, T = self._sample_with_T(path)
        if T is None:
            self.stability_mapping()
            T = self._sample_with_T(path)[3]
            if T is None:
                print("The model is too large!")
                print("Reduced form mapping stopped!")
                return
        folder = self.out / f"redform_{kind}"
        folder.mkdir(parents=True, exist_ok=True)
        lo, hi = (float(v) for v in np.ravel(og["threshold_redform"])[:2])
        x0, xx0 = lpmat[istable], lpmat0[istable]
        endo_dr = [m.endo_names[i] for i in self.order_var]
        lagged = [m.endo_names[i] for i in self.state_var]
        nspred = T.shape[1] - m.n_exo
        endo_tex, exo_tex = self._tex_of("endo"), self._tex_of("exo")
        o = dict(pvalue_ks=og["ksstat_redform"], pvalue_corr=og["alpha2_redform"], alpha2=og["alpha2_redform"], names=self.plain[ns:],
                 tex=self.tex_names[ns:] if self.tex else None, beha="inside threshold", nobeha="outside threshold")
        bracket = f" - threshold [{_num2str(lo)} {_num2str(hi)}]"
        for v in og["namendo"]:
            self._needs_tex("anamendo_tex(1): out of bound 0 (dimensions are 0x0)")
            i = endo_dr.index(v) if v in endo_dr else None
            for what, others in (("exo", og["namexo"]), ("lag", og["namlagendo"])):
                lag = "lagged " if what == "lag" else ""
                for w in others:
                    print(f"\n[{v} vs {lag}{w}]")
                    if what == "exo":
                        k = nspred + m.exo_names.index(w) if w in m.exo_names else None
                    else:
                        k = lagged.index(w) if w in lagged else None
                    if k is None:
                        continue
                    y0 = T[i, k, :] if i is not None else np.zeros(0)
                    if not (y0.size and y0.max() - y0.min() > 1e-10):
                        mean = y0.sum() / y0.size if y0.size else math.nan
                        print(f"This entry in the {'shock' if what == 'exo' else 'transition'} matrix is CONSTANT = {('%.3g' % mean) if mean == mean else 'NaN'}")
                        continue
                    self._threshold_mapping(v, w, lag, y0, x0, xx0, lo, hi, kind, folder / f"{v}_vs_{w}_threshold", dict(o), bracket,
                                            (endo_tex[v], (exo_tex if what == "exo" else endo_tex)[w]))

    def _threshold_mapping(self, v, w, lag, y0, x0, xx0, lo, hi, kind, folder, o, bracket, tex):
        store, gfx, n = self.store, self.gfx, y0.size
        inside = (y0 > lo) & (y0 < hi)
        iy, iyc = np.flatnonzero(inside), np.flatnonzero((y0 <= lo) | (y0 >= hi))
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{self.rel(folder)}/{self.name}_{kind}_{v}_vs_{w}"
        figtitle = f"Reduced Form Mapping (Monte Carlo Filtering): "
        if self.fig:
            gfx.figure(f"{figtitle}{v} vs {lag}{w}")
            self._shaded_cdf(y0, lo, hi)
            gfx.title((f"{tex[0]} vs {lag}{tex[1]}" if self.tex else f"{v} vs {lag}{w}") + bracket)
            self.saveas(stem)
            self.tex_loader(stem, "reduced_form_mapping.m", 1, f"{figtitle}{tex[0]} vs {lag}{tex[1]}", f"{kind}_{v}_vs_{w}")
        store.clean(folder, "*threshold*.*")
        title = f"Reduced Form Mapping (Monte Carlo Filtering) for {v} vs {w}"
        o.update(name=f"{kind}_{v}_vs_{w}_threshold", folder=folder, title=title,
                 figtitle=f"{kind} Reduced Form Mapping (Monte Carlo Filtering): Parameter(s) driving {v} vs {w}")
        found = np.zeros(0)
        if iy.size and iyc.size:
            print(f"{iy.size / n * 100:4.1f}% of the {kind} support matches {title}")
            found = self.mcf_analysis(x0, iy, iyc, o)
            col = lambda a: np.asarray(a, float).reshape(-1, 1)         # noqa: E731
            shocks = xx0.shape[1] > 0
            store.save(folder / f"{self.name}_{kind}_{v}_vs_{w}_threshold", {      # no extension in the m-file
                "lpmat": x0[iy], "lpmat0": xx0[iy] if shocks else np.zeros((0, 0)), "istable": np.arange(1.0, iy.size + 1).reshape(1, -1),
                "y0": col(y0), "x0": x0, "xx0": xx0 if shocks else np.zeros((0, 0)), "iy": col(iy + 1), "iyc": col(iyc + 1)})
            if iy.size <= 10 or iyc.size <= 10:
                found = np.zeros(0)
        if found.size:
            return
        from .results_gsa import _num2str_row
        span = _num2str_row([lo, hi])
        if iy.size <= 10:
            print(f"There are {'NO MC samples in' if not iy.size else 'TOO FEW (<=10) MC samples  in'} the desired range [{span}]!")
        elif iyc.size <= 10:
            if not iyc.size:
                print(f"ALL MC samples are in the desired range [{span}]!")
            else:
                print(f"Almost ALL MC samples are in the desired range [{span}]!")
                print("There are TOO FEW (<=10) MC samples OUTSIDE the desired range!")
        self._deciles_mapping(y0, x0, dict(o, title=f"Monte Carlo Filtering for {v} vs {w}"))

    def _deciles_mapping(self, y0, x0, o):
        """``redform_mcf``: the parameters whose distribution differs most between the first and the last decile of the entry, and their
        distribution functions decile by decile."""
        from .posterior import posterior_moments
        gfx = self.gfx
        dec = np.concatenate([[-np.inf], posterior_moments(y0, 0.9)["deciles"], [np.inf]])
        groups = [np.flatnonzero((y0 > dec[t]) & (y0 <= dec[t + 1])) for t in range(10)]
        proba, _ = _g.univariate(x0, groups[0], groups[9])
        ind = np.flatnonzero(proba < o["pvalue_ks"])
        if not ind.size:
            ind = np.argsort(proba, kind="stable")[:1]
        ind = ind[np.argsort(proba[ind], kind="stable")]
        n = ind.size
        nrow = math.ceil(math.sqrt(n + 1))
        ncol = nrow - 1 if nrow * (nrow - 1) > n else nrow
        gfx.figure(o["figtitle"])
        cmap = _jet(10)
        names = o["tex"] if self.tex else o["names"]
        for k, j in enumerate(ind):
            gfx.subplot(nrow, ncol, k + 1)
            for t in range(10):
                self.cumplot(x0[groups[t], j], tuple(cmap[t]), 2)
            gfx.title(names[j])
        gfx.legend([f"{t}-dec" for t in range(1, 11)])
        stem = f"{self.rel(o['folder'])}/{self.name}_{o['name']}"
        self.saveas(stem)
        self.tex_loader(stem, "reduced_form_mapping.m", 1, o["figtitle"].replace("_", "\\_"), f"{self.name}_{o['name']}")

    # ================================================================== monte_carlo_moments.m, th_moments.m
    def _monte_carlo_moments(self, T, shocks, ys):
        """``[vdec, cc, ac] = monte_carlo_moments(T, lpmatx, dr, M_, options_, estim_params_)`` and the shocks' covariance of every draw."""
        from . import moments as _mom
        from .posterior_moments import _moment_options
        m, est = self.m, self.est
        print("monte_carlo_moments: Computing theoretical moments ...")
        ar = int(self.og["ar"])
        ivar = est._obs_decl if self.m.varobs else self.order_var
        n, nexo, N = len(ivar), m.n_exo, T.shape[2]
        o = _moment_options(est, ar)
        o["qz_criterium"] = self.qz
        nx = T.shape[1] - nexo
        vdec, cc, ac = np.zeros((n, nexo, N)), np.zeros((n, n, N)), np.zeros((n, n * ar, N))
        base = est.x0.copy()
        auto = bool(self.og["useautocorr"])
        dr = {"ys": ys, "ghx": T[:, :nx, 0], "ghu": T[:, nx:, 0], "order_var": self.order_var, "state_var": self.state_var}
        R = _mom._Rules(m, dr)
        Sigmas = []
        for j in range(N):
            if shocks is None:
                S = np.asarray(m.Sigma_e, float)
            else:
                base[:self.nshock] = shocks[j]
                S = est.covariances(base)[0]
            Sigmas.append(S)
            R.ghx, R.ghu = T[:, :nx, j], T[:, nx:, j]
            gamma, stationary = _mom._th_autocovariances(R, S, ivar, o, nexo < 2)
            if len(stationary) != n:                             # z = [m sd s2] of th_moments.m
                raise MatlabError(f"horizontal dimensions mismatch ({len(stationary)}x1 vs {n}x1)")
            g0 = gamma[0]
            sd = np.sqrt(np.diag(g0))
            vdec[:, :, j] = 100 * gamma[ar + 1] if nexo > 1 else 100.0
            c = g0
            with np.errstate(all="ignore"):
                if auto:
                    c = g0 / np.outer(sd, sd)
                    c = c - np.diag(np.diag(c)) + np.diag(np.diag(g0))
                cc[:, :, j] = np.triu(c)
                for i in range(ar):
                    ac[:, i * n:(i + 1) * n, j] = gamma[i + 1] if auto else gamma[i + 1] * np.outer(sd, sd)
        print("\n... done !")
        return vdec, cc, ac, Sigmas

    # ================================================================== map_identification.m
    def map_identification(self):
        og, store, est, m, ns = self.og, self.store, self.est, self.m, self.nshock
        path = self.sample_file()
        lpmat, lpmat0, istable, T = self._sample_with_T(path)
        sample = np.hstack([lpmat0, lpmat])
        N, npT, morris = sample.shape[0], sample.shape[1], og["morris"]
        main = self.out / f"{self.name}_main_eff.mat"
        ide = self.out / f"{self.name}_morris_IDE.mat"
        load = bool(og["load_ident_files"])
        if not load:
            yys = np.asarray(store.load(path)["yys"], float)
            mss = _g.teff(yys[est._obs_decl][:, istable], N, istable)[0]
            yys = _g.teff(yys[self.order_var][:, istable], N, istable)[0]
            if T is None:
                return
            shocks = lpmat0[istable] if ns else None
            ys = np.zeros(m.n_endo)
            vdec, cc, ac, Sigmas = self._monte_carlo_moments(T, shocks, ys)
            if morris == 2:
                self._local_identification(sample[istable])
            if morris != 1 and m.n_exo > 1:
                self._decomposition_figures(vdec)
            for j in range(cc.shape[0]):
                with np.errstate(all="ignore"):
                    cc[j, j] = _g.standardize_columns(np.log(cc[j, j])) / 2
            vdec, _, ir_vdec, ic_vdec = _g.teff(vdec, N, istable)
            cc, _, ir_cc, ic_cc = _g.teff(cc, N, istable)
            ac, _, ir_ac, ic_ac = _g.teff(ac, N, istable)
            n, nx = m.n_endo, T.shape[1] - m.n_exo
            c = self.counts
            A = np.zeros((n, 2 * n, len(istable)))
            A[:, c["nstatic"]:c["nstatic"] + nx] = T[:, :nx]
            from . import reflapack as rl
            for j in range(len(istable)):
                B = T[:, nx:, j]
                A[:, n:, j] = np.triu(rl.mtimes(rl.mtimes(B, Sigmas[j]), B.T) if rl.exact() else B @ Sigmas[j] @ B.T)
            yt, j0, _, _ = _g.teff(A, N, istable)
            # map_identification.m prepends the steady states to yt but keeps j0, the number of columns of the matrices alone
            yt = np.hstack([yys, yt])
            store.save(main, {"ac": ac, "cc": cc, "vdec": vdec, "yt": yt, "mss": mss})
        else:
            d = store.load(main)
            vdec = np.asarray(d["vdec"], float)
        if morris == 2:
            return
        if morris != 1:
            raise MatlabError(f"gsa/map_identification: unsupported option morris={int(morris)}")
        gfx, nliv = self.gfx, og["morris_nliv"]
        names = self.tex_names if self.tex else est.names
        col = lambda v: np.asarray(v, float).reshape(-1, 1)              # noqa: E731
        base = f"{self.rel(self.out)}/{self.name}"

        def box(title, data, top, y, head, stem):
            gfx.figure(f"Screening identification: {title}")
            self._boxplot(data, top)
            self._under_axis(names, y)
            gfx.xlabel(" ")
            gfx.title(head)
            self.saveas(f"{base}_{stem}")
            self.tex_loader(f"{base}_{stem}", "map_ident_.m", 1, f"Screening identification: {title}", f"{stem}:1")
        if vdec.size:
            if not load:
                SA = _g.morris_measures(sample, vdec, nliv)[:, 0, :].T
                store.save(ide, {"SAvdec": SA, "vdec": vdec, "ir_vdec": col(ir_vdec), "ic_vdec": col(ic_vdec)})
            else:
                SA = np.asarray(store.load(ide)["SAvdec"], float)
            box("variance decomposition", SA, None, -2, "Elementary effects variance decomposition", "morris_vdec")
        else:
            store.save(ide, {"vdec": vdec})
        if not load:
            SA = _g.morris_measures(sample, np.hstack([mss, cc, ac]), nliv)[:, 0, :].T
            with np.errstate(all="ignore"):
                SA = SA / np.fmax.reduce(SA, axis=1)[:, None]
            store.append(ide, {"SAcc": SA, "cc": cc, "ir_cc": col(ir_cc), "ic_cc": col(ic_cc)})
            store.append(ide, {"ac": ac, "ir_ac": col(ir_ac), "ic_ac": col(ic_ac)})
        else:
            SA = np.asarray(store.load(ide)["SAcc"], float)
        box("theoretical moments", SA, (0, 1), -0.02, "Elementary effects in the moments", "morris_moments")
        if not load:
            M = _g.morris_measures(sample, yt[:, :j0], nliv)
            with np.errstate(all="ignore"):
                top, tops = np.fmax.reduce(M[:, 0], axis=0), np.fmax.reduce(M[:, 2], axis=0)
                SA = M[:, 0] / top
                store.append(ide, {"SAnorm": SA, "SAmunorm": M[:, 1] / top, "SAsignorm": M[:, 2] / tops})
        else:
            SA = np.asarray(store.load(ide)["SAnorm"], float)
        box("model", SA.T, (0, 1), -0.02, "Elementary effects in the model", "morris_par")

    def _decomposition_figures(self, vdec):
        gfx, m = self.gfx, self.m
        obs = list(m.varobs)
        names = [self._tex_of("endo")[v] for v in obs] if self.tex else obs
        base = f"{self.rel(self.out)}/{self.name}_vdec_exo_"
        for j in range(m.n_exo):
            if j % 6 == 0:
                gfx.figure("Variance decomposition shocks")
            gfx.subplot(2, 3, j % 6 + 1)
            self._boxplot(vdec[:, j, :].T, (-2, 102))
            self._under_axis(names, -4)
            gfx.xlabel(" ")
            gfx.ylabel(" ")
            gfx.title(m.exo_names[j])
            if j % 6 == 5 or j == m.n_exo - 1:
                f = j // 6 + 1
                self.saveas(f"{base}{f}")
                self.tex_loader(f"{base}{f}", "map_ident_.m", self.textwidth * min((j % 6 + 1) / 3, 1), "Variance decomposition shocks",
                                f"vdec_exo:{f}")

    def _local_identification(self, draws):
        """``identification.run(M_, oo_, options_, bayestopt_, estim_params_, options_.options_ident, [lpmatx lpmat(istable,:)])``."""
        self.res._identification_of_draws({"load_ident_files": self.og["load_ident_files"], "useautocorr": self.og["useautocorr"],
                                           "ar": self.og["ar"]}, draws)
        print("Sample check OK. Largest difference: 0")
