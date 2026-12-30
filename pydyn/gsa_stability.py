# This file is part of pydyn.
#
# It follows matlab/+gsa/{stability_mapping,monte_carlo_filtering_analysis,stability_mapping_bivariate,scatter_mcf,scatter_plots,
# map_calibration}.m of Dynare 7.2 (Copyright (C) 2012-2016 European Commission, Copyright (C) 2012-2025 Dynare Team, GPL-3.0-or-later;
# written by Marco Ratto, Joint Research Centre), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Sampling, stability mapping and the mapping of the IRF and moment restrictions: the parts of :class:`pydyn.results_gsa.GsaRun` that
port ``stability_mapping.m``, ``monte_carlo_filtering_analysis.m`` (with ``stability_mapping_bivariate.m`` and ``scatter_mcf.m``),
``scatter_plots.m`` and ``map_calibration.m``."""
from __future__ import annotations

import math

import numpy as np

from . import gsa as _g
from .dynare_bugs import dynare_bug
from .matlab import MatlabError

_BLUE, _RED, _GREEN, _SHADE = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 0.75, 0.0), (0.7, 0.8, 1.0)

#: messages of stability_mapping.m by info code
_INFO_TEXT = ((1, "The model doesn't determine the current variables uniquely."), (2, "MJDGGES returned an error code."),
              (6, "The Jacobian evaluated at the deterministic steady state is complex."),
              (19, "The steadystate routine has thrown an exception (inconsistent deep parameters)."), (20, "Cannot find the steady state."),
              (21, "The steady state is complex."), (22, "The steady has NaNs."),
              (23, "M_.params has been updated in the steadystate routine and has complex valued scalars."),
              (24, "M_.params has been updated in the steadystate routine and has some NaNs."), (30, "Ergodic variance can't be computed."))


def _index(mask):
    return np.flatnonzero(mask)


class StabilityMixin:
    # ================================================================== the sample
    def _sample(self, bounds):
        """``[lpmat0 lpmat]`` of a new run and ``xparam1`` (None when sampling from the priors)."""
        og, rng, est = self.og, self.rng, self.est
        lb, ub = bounds
        N, npar, ns = int(og["Nsam"]), self.np, self.nshock
        if og["morris"] == 1:
            nliv = float(og["morris_nliv"])
            u = _g.sampling_function(nliv, npar + ns, og["morris_ntra"], rng)
            u = u * (nliv - 1) / nliv + 1 / nliv / 2
            N = u.shape[0]
            x0, x = u[:, :ns].copy(), u[:, ns:].copy()
        else:
            x0 = np.zeros((N, ns))
            if npar < 1112 and og["ilptau"] > 0:
                from .sobol import qmc_sequence
                x = qmc_sequence(npar, 1, 0, N)[0].T.copy() if npar else np.zeros((N, 0))
                if npar > 30 or og["ilptau"] == 2:               # scrambled lptau
                    for j in range(npar):
                        x[:, j] = x[np.asarray(rng.randperm(N), int).ravel(), j]      # (counted from 0)
            else:                                                # latin hypercube
                x = np.full((N, npar), np.nan)
                for j in range(npar):
                    x[:, j] = (np.asarray(rng.randperm(N), float).ravel() + 1) / (N + 1)

        def hypercube(j):
            if og["morris"] != 1:
                x0[:, j] = (np.asarray(rng.randperm(N), float).ravel() + 1) / (N + 1)
        if og["pprior"]:
            for j in range(ns):
                hypercube(j)
                if og["prior_range"]:
                    x0[:, j] = x0[:, j] * (ub[j] - lb[j]) + lb[j]
            if og["prior_range"]:
                huge = float(self.opt("huge_number", 1e7))
                for j in range(npar):
                    lo, hi = max(-huge, lb[j + ns]), min(huge, ub[j + ns])
                    x[:, j] = x[:, j] * (hi - lo) + lo
                return np.hstack([x0, x]), None
            return _g.PriorInverse(est.prior, lb, ub)(np.hstack([x0, x])), None
        width = float(og["neighborhood_width"])
        mode_file = self.opt("mode_file")
        if width > 0 and not mode_file:
            xparam1, hh = self._current_parameters(), None
        else:
            xparam1, hh = self._load_mode(mode_file)
        if width > 0:
            for j in range(ns):
                hypercube(j)
                hi, lo = np.fmin(ub[j], xparam1[j] * (1 + width)), np.fmax(lb[j], xparam1[j] * (1 - width))
                x0[:, j] = x0[:, j] * (hi - lo) + lo
            for j in range(npar):
                v = xparam1[j + ns]
                hi, lo = v * (1 + np.sign(v) * width), v * (1 - np.sign(v) * width)
                if ub[j + ns] >= v and lb[j + ns] <= v:
                    hi, lo = np.fmin(ub[j + ns], hi), np.fmax(lb[j + ns], lo)
                else:
                    print(f"\nstab_map_:: the calibrated value of param {est.names[j + ns]} for neighborhood_width sampling is outside prior "
                          "bounds.\nWe allow violation of bounds for this parameter, but if this was not done on purpose, please change "
                          "calibration before running neighborhood_width sampling")
                x[:, j] = x[:, j] * (hi - lo) + lo
            return np.hstack([x0, x]), xparam1
        if hh is None:
            raise MatlabError("load: the mode file has no variable hh")
        d = self._chol_inverse(hh)
        k = npar + ns
        z = np.reshape(rng.randn((2 * N, k)), (2 * N, k), order="F")
        from . import reflapack as rl
        lp = (rl.mtimes(z, d) if rl.exact() else z @ d) + xparam1
        lp = lp[~np.any((lp <= lb) | (lp >= ub), axis=1)]
        return lp[:min(N, len(lp))].copy(), xparam1

    @staticmethod
    def _chol_inverse(hh):
        """``chol(inv(hh))`` (the upper factor)."""
        from . import reflapack as rl
        hh = np.asarray(hh, float)
        try:
            if rl.exact():
                R, p = rl.chol(rl.inv(hh))
                if p:
                    raise np.linalg.LinAlgError
                return R
            return np.linalg.cholesky(np.linalg.inv(hh)).T
        except np.linalg.LinAlgError:
            raise MatlabError("chol: input matrix must be positive definite") from None

    def _current_parameters(self):
        """``get_all_parameters(estim_params_, M_)``: the calibrated values of the estimated parameters."""
        m, g = self.m, self.est._groups
        Q = np.asarray(m.Sigma_e, float)
        H, C, CH = np.asarray(m.me_H(self.est.varobs), float), self.est._corr0, np.asarray(m.me_corr_matrix(self.est.varobs), float)
        return np.array([math.sqrt(Q[k, k]) for _, k, _ in g["vx"]] + [math.sqrt(H[k, k]) for _, k, _ in g["vn"]]
                        + [C[k] for _, k, _ in g["cx"]] + [CH[k] for _, k, _ in g["cn"]]
                        + [next(iter(m.Skew_e[self.est._skewness_row(m.Skew_e, k), 3]), np.nan) for _, k, _ in g["sx"]] + [m.params[k] for _, k, _ in g["p"]], float)

    def _load_mode(self, mode_file, hessian=True):
        """``load([options_.mode_file '.mat'], 'hh', 'xparam1')``."""
        if not mode_file:
            raise MatlabError("load: unable to find file .mat")
        from scipy.io import loadmat
        base = self.store.base
        name = str(mode_file)
        path = next((p for p in (base / (name + ".mat"), base / name) if p.is_file()), None)
        if path is None:
            raise MatlabError(f"load: unable to find file {name}.mat")
        d = loadmat(str(path))
        if "xparam1" not in d:
            raise MatlabError(f"load: {name}.mat has no variable xparam1")
        x = np.asarray(d["xparam1"], float).ravel()
        if x.size != self.est.n:
            raise MatlabError(f"the mode file {name}.mat holds {x.size} parameters, the model has {self.est.n} estimated parameters")
        return x, (np.asarray(d["hh"], float) if "hh" in d and hessian else None)

    # ================================================================== stability_mapping.m
    def _solve_sample(self, x):
        """The loop over the draws: a dict with Dynare's variables (index vectors 1-based, with zeros for the draws left out)."""
        N = x.shape[0]
        first = self.first
        prep = bool(self.og["redform"]) or bool(self.og["identification"])
        nd = None if first is None else first.eig.size
        sols, infox = [], np.zeros(N)
        stable, wrong, indeterm, restriction = (np.zeros(N, bool) for _ in range(4))
        egg_cols, solved = [None] * N, None
        nspred = self.counts["npred"] + self.counts["nboth"]
        jumpers = self.counts["nboth"] or self.counts["nfwrd"]
        n = self.m.n_endo
        yys = np.zeros((n, max(N, int(self.og["Nsam"]))))        # sized with the option Nsam before the sample's own size is known
        last_ys = np.zeros(n) if first is None else first.ys
        T = []
        for j in range(N):
            info, s = self.solve(x[j])
            infox[j] = info
            if s.ys is not None and np.size(s.ys) == n:
                last_ys = np.real(s.ys)
            yys[:, j] = last_ys
            if info == 0:
                stable[j] = True
                solved = j if solved is None else solved
                egg_cols[j] = self._sorted_roots(s.eig)
                nd = egg_cols[j].size
                if prep:
                    T.append(np.hstack([s.G[self.order_var][:, self.state_var], s.H[self.order_var]]))
                r = self.restrictions(s, restrict=not self.has_moments)
                infox[j] = r[0]
                restriction[j] = not r[0]
                continue
            eig = s.eig if 3 <= info <= 5 else None
            if eig is None:
                wrong[j] = True
                continue
            egg_cols[j] = e = self._sorted_roots(eig)
            nd = e.size
            if np.any(np.isnan(e[:nspred])):
                wrong[j] = True
            elif jumpers and e.size > nspred and abs(e[nspred]) <= self.qz:
                indeterm[j] = True
        nd = nd or 0
        # egg is allocated with the option Nsam, and again (zeros for the draws before it) at the first draw that has a solution
        width = N if solved is not None else max(N, int(self.og["Nsam"])) if first is not None else N
        cplx = any(e is not None and np.iscomplexobj(e) and np.any(e.imag != 0) for e in egg_cols[solved or 0:])
        egg = np.zeros((nd, width), complex if cplx else float)
        for j, e in enumerate(egg_cols):
            if j < (solved or 0):
                continue
            egg[:, j] = np.nan if e is None else (e if cplx else np.real(e))
        return {"stable": stable, "wrong": wrong, "indeterm": indeterm, "restriction": restriction, "infox": infox, "egg": egg, "yys": yys,
                "T": np.stack(T, axis=2) if T else None, "prep": prep}

    def _sorted_roots(self, eig):
        """The column of ``egg`` for one draw: the roots by modulus, the infinite ones last.  Dynare's ``sort`` orders a vector
        of real roots by value, so that a negative explosive root comes first and the draw is taken for indeterminacy."""
        by_value = _g.octave_sort(eig)[0]
        with np.errstate(invalid="ignore"):
            out = by_value[np.lexsort((np.angle(by_value), np.abs(by_value)))]
        if not np.array_equal(out, by_value, equal_nan=True) and dynare_bug(
                "gsa-negative-unstable-roots", getattr(self.m, "_replicate_dynare_bugs", False), self.m):
            return by_value
        return out

    def stability_mapping(self):
        """``x0 = stability_mapping(...)``: returns the parameter vector, None where Dynare returns []."""
        og, est, store = self.og, self.est, self.store
        ns = self.nshock
        trunc = float(self.opt("prior_trunc", 0) or 0)
        self.res._write_prior_definition(est)
        if est.prior.is_bayesian:
            if trunc == 0:
                print("\nstability_mapping: GSA with priors requires bounded support. Setting options_.prior_trunc=1e-10.")
                trunc = 1e-10
        elif not og["prior_range"]:
            self.res.warnings.append("GSA:: When using ML, sampling from the prior is not possible. Setting prior_range=1")
            og = self.og = dict(og, prior_range=1)
        lb, ub = self.bounds(trunc)
        path = self.sample_file()
        xparam1 = None
        prep = bool(og["redform"]) or bool(og["identification"])
        if not og["load_stab"]:
            x, xparam1 = self._sample((lb, ub))
            N = x.shape[0]
            r = self._solve_sample(x)
            number = np.arange(1.0, N + 1)
            istable, irestr = number[r["stable"]], number[r["restriction"]]
            iunst, iind, iwrong = number[~r["restriction"]], number[r["indeterm"]], number[r["wrong"]]
            infox = r["infox"]
            violated = r["stable"] & ~r["restriction"]
            ixun = number[~r["restriction"] & ~r["indeterm"] & ~r["wrong"] & ~violated]
            p = est.prior
            row = lambda v: np.asarray(v, float).reshape(1, -1)          # noqa: E731
            col = lambda v: np.asarray(v, float).reshape(-1, 1)          # noqa: E731
            d = {"bkpprior": {"pshape": col(p.shape), "p1": col(p.p1), "p2": col(p.p2), "p3": col(p.p3), "p4": col(p.p4)}} if og["pprior"] else {}
            d.update(lpmat=x[:, ns:], lpmat0=x[:, :ns], irestriction=row(irestr), iunstable=row(iunst), istable=row(istable), iindeterm=row(iind),
                     iwrong=row(iwrong), ixun=row(ixun), egg=r["egg"], yys=r["yys"])
            if r["prep"]:
                T = r["T"]
                d["T"] = np.zeros((0, 0)) if T is None else T if T.shape[2] > 1 else T[:, :, 0]
            c = self.counts
            d.update(nspred=float(c["npred"] + c["nboth"]), nboth=float(c["nboth"]), nfwrd=float(c["nfwrd"]), infox=col(infox))
            store.save(path, d)
        else:
            d = store.load(path)
            flat = lambda k: np.asarray(d[k], float).ravel()             # noqa: E731
            x = np.hstack([np.reshape(np.asarray(d["lpmat0"], float), (np.shape(d["lpmat"])[0], -1)), np.asarray(d["lpmat"], float)])
            istable = flat("istable")
            irestr, iunst, iind, iwrong, ixun, infox = (flat(k) if k in d else np.zeros(0) for k in
                                                         ("irestriction", "iunstable", "iindeterm", "iwrong", "ixun", "infox"))
            N = x.shape[0]
            if not og["pprior"] and self.opt("mode_file"):
                xparam1 = self._load_mode(self.opt("mode_file"), hessian=False)[0]
            if prep and "T" not in d:
                store.append(path, {"T": self._matrices_of(x, istable)})

        kind = "prior" if og["pprior"] else "mc"
        lead = "Prior" if og["pprior"] else "MC (around posterior mode)"
        for s in ("stable", "calib", "indeterm", "unstable", "wrong"):
            store.clean(self.out, f"{self.name}_{kind}_{s}.*")
        print("\nSensitivity Analysis: Stability mapping:")
        number = np.arange(1.0, N + 1)
        x0 = None
        if iunst.size or iwrong.size:
            pct = lambda k: f"{k / N * 100:4.1f}%"                       # noqa: E731
            print(f"{pct(istable.size)} of the prior support gives unique saddle-path solution.")
            print(f"{pct(ixun.size)} of the prior support gives explosive dynamics.")
            if iind.size:
                print(f"{pct(iind.size)} of the prior support gives indeterminacy.")
            violated = istable[~np.isin(istable, irestr)]
            if iwrong.size or violated.size:
                print()
                if np.any(infox == 49):
                    print(f"{pct(violated.size)} of the prior support violates prior restrictions.")
                if iwrong.size:
                    print(f"\nFor {pct(iwrong.size)} of the prior support Dynare could not find a solution.\n")
                for code, text in _INFO_TEXT:
                    if np.any(infox == code):
                        print(f"    For {pct(np.sum(infox == code))} {text}")
            print()
            if iunst.size < N or istable.size > 1:
                x0 = self._map_regions(x, N, number, istable, irestr, iind, iwrong, ixun, violated, xparam1, kind, lead, (lb, ub))
            else:
                print("All parameter values in the specified ranges are not acceptable!")
        else:
            print("All parameter values in the specified ranges give unique saddle-path solution,")
            print("and match prior IRF/moment restriction(s) if any!")
            x0 = np.concatenate([0.5 * (ub[:ns] - lb[:ns]) + lb[:ns], x[int(istable[0]) - 1, ns:]])
        print()
        store.save(self.out / "prior_ok.mat", {"xparam1": np.zeros((0, 0)) if x0 is None else x0.reshape(-1, 1)})
        return x0

    def _map_regions(self, x, N, number, istable, irestr, iind, iwrong, ixun, violated, xparam1, kind, lead, bounds):
        ns = self.nshock
        lb, ub = bounds
        width = self.og["neighborhood_width"]
        o = dict(pvalue_ks=self.og["pvalue_ks"], pvalue_corr=self.og["pvalue_corr"], alpha2=self.og["alpha2_stab"], names=self.plain[ns:],
                 tex=self.tex_names[ns:] if self.tex else None, folder=self.out, xparam1=xparam1[ns:] if width else None, noprint=True)
        ix = lambda v: np.asarray(v, int) - 1                            # noqa: E731
        solved = number[~np.isin(number, iwrong)]
        par = x[:, ns:]
        self.mcf_analysis(par, ix(istable), ix(number[~np.isin(number, istable)]), dict(
            o, name=f"{kind}_stable", figtitle=f"{lead} StabMap: Parameter driving non-existence of unique stable solution (Unacceptable)",
            beha="unique Stable Saddle-Path", nobeha="NO unique Stable Saddle-Path", title="unique solution"))
        if iind.size:
            self.mcf_analysis(par, ix(solved[~np.isin(solved, iind)]), ix(iind), dict(
                o, name=f"{kind}_indeterm", figtitle=f"{lead} StabMap: Indeterminacy", beha="NO indeterminacy", nobeha="indeterminacy",
                title="indeterminacy"))
        if ixun.size:
            self.mcf_analysis(par, ix(solved[~np.isin(solved, ixun)]), ix(ixun), dict(
                o, name=f"{kind}_unstable", figtitle=f"{lead} StabMap: explosiveness of solution", beha="NO explosive solution",
                nobeha="explosive solution", title="instability"))
        iwrong = iwrong[~np.isin(iwrong, violated)]
        if iwrong.size:
            self.mcf_analysis(par, ix(number[~np.isin(number, iwrong)]), ix(iwrong), dict(
                o, name=f"{kind}_wrong", figtitle=f"{lead} StabMap: inability to find solution", beha="NO inability to find a solution",
                nobeha="inability to find a solution", title="inability to find a solution"))
        if irestr.size:
            self.mcf_analysis(x, ix(irestr), ix(violated), dict(
                o, names=self.plain, tex=self.tex_names, xparam1=xparam1 if width else None, name=f"{kind}_calib",
                figtitle=f"{lead} StabMap: IRF/moment restrictions", beha="prior IRF/moment calibration", nobeha="NO prior IRF/moment calibration",
                title="prior restrictions"))
            return x[int(irestr[0]) - 1].copy()
        return np.concatenate([0.5 * (ub[:ns] - lb[:ns]) + lb[:ns], x[int(istable[0]) - 1, ns:]])

    def _matrices_of(self, x, istable):
        """The reduced form of the stable draws of a saved sample that has none (``load_stab=1`` with ``redform=1``): only the parameters
        are set (``M_.params``), as Dynare does; the shocks' covariances do not enter."""
        T = []
        for j in np.asarray(istable, int) - 1:
            info, s = self.solve(x[j])
            if info:
                raise MatlabError("invalid use of a N_-D array in indexed assignment")
            T.append(np.hstack([s.G[self.order_var][:, self.state_var], s.H[self.order_var]]))
        return np.stack(T, axis=2) if len(T) > 1 else T[0] if T else np.zeros((0, 0))

    # ================================================================== monte_carlo_filtering_analysis.m
    def mcf_analysis(self, x, ibeha, inobeha, o):
        """The Smirnov tests and the correlations of the two sub-samples ``x[ibeha]`` and ``x[inobeha]``; the table of the significant
        parameters and their scatter figure.  Returns ``indmcf`` (0-based)."""
        from .moments import _dyntable
        names = o["names"]
        tex = o["tex"] if self.tex else [_escape(n) for n in names]
        proba, dproba = _g.univariate(x, ibeha, inobeha)
        ind = _index(proba < o["pvalue_ks"])
        ind = ind[np.argsort(proba[ind], kind="stable")]
        if ind.size:
            print()
            head = ["Parameter", "d-stat", "p-value"]
            values = np.column_stack([dproba[ind], proba[ind]])
            print(_dyntable("Smirnov statistics in driving " + o["title"], head, [names[i] for i in ind], values, 3, 16, 3))
            if self.tex:
                self.res.dyn_latex_table("Smirnov statistics in driving " + o["title"].replace("_", "\\\\_"), o["name"], head,
                                         [tex[i] for i in ind], values, 3, 16, 6, caller="monte_carlo_filtering_analysis", headers_row=True,
                                         folder=self.rel(o["folder"]), noprint=False)
        if len(ibeha) > 10 and len(inobeha) > 10:
            c1 = self.bivariate(x[ibeha], o, o["beha"], o.get("beha_tex", o["beha"]))
            c2 = self.bivariate(x[inobeha], o, o["nobeha"], o.get("nobeha_tex", o["nobeha"]))
            both = np.unique(np.concatenate([c1, c2]))
            ind = np.concatenate([ind, both[~np.isin(both, ind)]]).astype(int)
        if ind.size and self.fig:
            print()
            xp = o.get("xparam1")
            self.scatter_mcf(x[np.ix_(ibeha, ind)], x[np.ix_(inobeha, ind)], [tex[i] for i in ind], f"{self.name}_{o['name']}", o["folder"],
                             o["figtitle"], None if xp is None else np.asarray(xp)[ind])
        return ind

    # ================================================================== stability_mapping_bivariate.m
    def bivariate(self, x, o, case, case_tex):
        """The pairs of parameters whose correlation is above ``alpha2`` with a p-value below ``pvalue_corr``: the table; returns their
        indices (0-based, the first of each pair, then the second)."""
        from .moments import _dyntable
        shift = 0 if x.shape[1] > self.np else self.nshock
        alpha2, crit = float(o["alpha2"]), float(o["pvalue_corr"])
        r, p = _g.correlations(x)
        with np.errstate(invalid="ignore"):
            j, i = np.nonzero(np.tril((np.abs(r) > alpha2) & (p < crit), -1).T)
        if not j.size:
            print(f"\nNo correlation term with pvalue <{_num2str(crit)} and |corr. coef.| >{_num2str(alpha2)} found for {case}")
            return np.zeros(0, int)
        noprint = o.get("noprint") or self.res.opt_flag("noprint")
        values = r[i, j].reshape(-1, 1)
        if not noprint:
            names = [f"[{self.plain[a + shift]},{self.plain[b + shift]}]" for a, b in zip(j, i)]
            print()
            print(_dyntable(f"Correlation analysis for {case}", ["Parameters", "corrcoef"], names, values, 0, 7, 3))
            if self.tex:
                names = [f"[{self.tex_names[a + shift]},{self.tex_names[b + shift]}]".replace("$", "") for a, b in zip(j, i)]
                self.res.dyn_latex_table(f"Correlation analysis for {case_tex}", f"{case}_corr".replace(" ", "_"), ["Parameters", "corrcoef"],
                                         names, values, 0, 7, 3, caller="stability_mapping_bivariate")
        return np.concatenate([j, i])

    # ================================================================== figures
    def tex_loader(self, stem, program, width, caption, label):
        """The eps-loader ``<stem>.tex`` of a figure (``create_TeX_loader`` and its copies); ``stem``: a path relative to the .mod folder."""
        if not (self.tex and self.graph_eps and self.gfx.enabled):
            return
        from .latex import datestr_now
        f = self.res.tex_open(stem + ".tex")
        f.fprintf(r"%% TeX eps-loader file generated by " + program + r" (Dynare).\n")
        f.fprintf("%% " + datestr_now() + r"\n\n")
        f.fprintf(r"\\begin{figure}[H]\n")
        f.fprintf(r"\\centering \n")
        f.fprintf(r"\\includegraphics[width=%s\\textwidth]{%s}\n", width if isinstance(width, str) else "%2.2f" % width, stem.replace("\\", "/"))
        f.fprintf(r"\\caption{%s.}", caption)
        f.fprintf(r"\\label{Fig:%s}\n", label)
        f.fprintf(r"\\end{figure}\n\n")
        f.fprintf(r"%% End Of TeX file. \n")
        f.close()

    def saveas(self, stem):
        if self.fig:
            self.res._fig_save(stem)

    @property
    def textwidth(self):
        return float(self.opt("figures.textwidth", 0.8))

    def cumplot(self, x, color, linewidth=None):
        a, b = _g.cumplot_xy(x)
        self.gfx.stairs(a, b, color=color, **({} if linewidth is None else {"linewidth": linewidth}))

    @staticmethod
    def _grid(p):
        """The panel positions of scatter_mcf.m and scatter_plots.m."""
        bf = 0.1
        ffl = (1 - 2 * bf - 0.05) / p
        if p == 1:
            return [bf], ffl
        ffs = 0.05 / (p - 1)
        return list(np.linspace(bf, 1 - bf + ffs, p + 1)), ffl

    def _panel_labels(self, i, j, names):
        if i == 0:
            self.gfx.ylabel(names[j], rotation=45, ha="right", va="center")
        if j == 0:
            self.gfx.title(names[i], rotation=45, ha="left", va="bottom")

    def scatter_mcf(self, X, Y, names, fnam, folder, title, xparam1):
        """``scatter_mcf.m``: the distribution functions (diagonal) and the bivariate projections of the two sub-samples."""
        gfx, p = self.gfx, X.shape[1]
        gfx.figure(title)
        fL, w = self._grid(p)
        for i in range(p):
            for j in range(p):
                gfx.axes([fL[i], fL[p - 1 - j], w, w])
                if i == j:
                    self.cumplot(X[:, j], _BLUE, 1.5)
                    self.cumplot(Y[:, j], _RED, 1.5)
                    if xparam1 is not None:
                        gfx.plot([xparam1[j]] * 2, [0, 1], "k--")
                    gfx.no_ticks("xy" if j < p - 1 else "y")
                else:
                    pair = [(X, ".b"), (Y, ".r")]
                    for Z, fmt in pair if j > i else pair[::-1]:
                        gfx.plot(Z[:, i], Z[:, j], fmt)
                    if xparam1 is not None:
                        gfx.plot([xparam1[i]], [xparam1[j]], "s", color=_GREEN)
                    gfx.no_ticks(("y" if i < p - 1 else "") + ("x" if j < p - 1 else ""))
                self._panel_labels(i, j, names)
        stem = f"{self.rel(folder)}/{fnam}"
        self.saveas(stem)
        self.tex_loader(stem, "scatter_mcf.m", "0.8", _escape(title), fnam)

    def scatter_plots(self, X, names, fnam, folder, title):
        """``scatter_plots.m`` (called by scatter_analysis.m without xparam1)."""
        gfx, p = self.gfx, X.shape[1]
        gfx.figure(title)
        fL, w = self._grid(p)
        for i in range(p):
            for j in range(p):
                gfx.axes([fL[i], fL[p - 1 - j], w, w])
                if i == j:
                    self.cumplot(X[:, j], _BLUE, 1.5)
                    gfx.no_ticks("xy" if j < p - 1 else "y")
                else:
                    gfx.plot(X[:, i], X[:, j], ".b")
                    gfx.no_ticks(("y" if i < p - 1 else "") + ("x" if j < p - 1 else ""))
                self._panel_labels(i, j, names)
        stem = f"{self.rel(folder)}/{fnam}"
        self.saveas(stem)
        self.tex_loader(stem, "scatter_plots.m", "0.8", _escape(title), fnam)

    def _shaded_cdf(self, x, lo, hi):
        """The distribution function of ``x`` with the interval (lo, hi) shaded within the axis limits. Octave's ``stairs`` creates
        its line with the default data [0 1], which stay part of the automatic limits."""
        a = _g.axis_limits(np.concatenate([np.ravel(x), [0.0, 1.0]]))
        x1, x2 = max(lo, a[0]), min(hi, a[1])
        self.gfx.patch([x1, x2, x2, x1], [0, 0, 1, 1], _SHADE)
        self.cumplot(x, "k", 2)

    # ================================================================== map_calibration.m
    def map_calibration(self):
        og, est, store, ns = self.og, self.est, self.store, self.nshock
        print("\nSensitivity analysis for calibration criteria")
        if og["ppost"]:
            x, kind = self.posterior_draws(), "post"
        else:
            kind = "prior" if og["pprior"] else "mc"
            d = store.load(self.sample_file())
            x = np.hstack([np.reshape(np.asarray(d["lpmat0"], float), (np.shape(d["lpmat"])[0], -1)), np.asarray(d["lpmat"], float)])
        N = x.shape[0]
        er = est.endogenous_restrictions
        if er is None:
            raise MatlabError("sensitivity: moment_calibration and irf_calibration given in options_gsa need the blocks of the same name")
        path = self.out / f"{self.name}_{kind}_restrictions"     # the m-file gives no extension
        if not og["load_stab"]:
            mats = {"irf": [np.full((N, r[2].size), np.nan) for r in er.irf], "moment": [np.full((N, r[2].size), np.nan) for r in er.moment]}
            codes = {k: np.zeros((N, len(mats[k]))) for k in mats}
            keep, last = np.zeros(N, bool), 0
            for j in range(N):
                info, s = self.solve(x[j])
                if info:
                    continue
                keep[j], last = True, j + 1
                _, ii, im, di, dm = self.restrictions(s, data=True, restrict=not self.has_moments)
                for key, code, data in (("irf", ii, di), ("moment", im, dm)):
                    if code is not None:
                        codes[key][j] = code[:, 0]
                        for k, v in enumerate(data):
                            mats[key][k][j] = v[:, 1]
            irestr = np.flatnonzero(keep) + 1.0
            xmat = x[keep]
            print()
            codes = {k: v[:last] if v.shape[1] else np.zeros((0, 0)) for k, v in codes.items()}
            cells = {}
            for k in mats:
                cells[k] = np.empty((len(mats[k]), 1), dtype=object)
                for i, v in enumerate(mats[k]):
                    cells[k][i, 0] = v
            store.save(path, {"xmat": xmat, "mat_irf": cells["irf"], "mat_moment": cells["moment"], "irestrictions": irestr.reshape(1, -1),
                              "indx_irf": codes["irf"], "indx_moment": codes["moment"],
                              "endo_prior_restrictions": {"irf": _restrictions_mat(er.irf), "moment": _restrictions_mat(er.moment)}})
            rows = {"irf": er.irf, "moment": er.moment}
        else:
            d = store.load(path)
            xmat, irestr = np.asarray(d["xmat"], float), np.asarray(d["irestrictions"], float).ravel()
            mats = {k: [np.asarray(v, float) for v in np.asarray(d[f"mat_{k}"], object).ravel()] for k in ("irf", "moment")}
            codes = {k: np.asarray(d[f"indx_{k}"], float) for k in ("irf", "moment")}
            saved = d["endo_prior_restrictions"]
            rows = {k: _restrictions_rows(saved[k]) for k in ("irf", "moment")}
        ok = irestr.astype(int) - 1
        if codes["irf"].size:
            print("\nDeleting old IRF calibration plots ...")
            self._clean_calibration(kind, "irf")
            o = dict(names=self.plain[ns:], tex=self.tex_names[ns:] if self.tex else None)
            self._map_restrictions("irf", kind, rows["irf"], [v[ok] for v in mats["irf"]], codes["irf"][ok], xmat[:, ns:], o)
        if codes["moment"].size:
            print("\nDeleting old MOMENT calibration plots ...")
            self._clean_calibration(kind, "moment")
            rows_m = [(a, b, np.sort(p), q) for a, b, p, q in rows["moment"]]
            o = dict(names=est.names, tex=self.tex_names)
            self._map_restrictions("moment", kind, rows_m, [v[ok] for v in mats["moment"]], codes["moment"][ok], xmat, o)

    def _clean_calibration(self, kind, what):
        for ext in ("eps", "fig", "pdf"):
            self.store.clean(self.out, f"{self.name}_{kind}_{what}_calib*.{ext}")
            self.store.clean(self.out, f"{self.name}_{kind}_{what}_restrictions.{ext}")
        print("done !\n")

    def _map_restrictions(self, what, kind, rows, mats, codes, x, names):
        """The part of map_calibration.m for one block: a panel per pair of variables, the share of the sample that matches each
        restriction and the Monte Carlo filtering of each (and of the pairs' restrictions together)."""
        from .posterior import posterior_moments
        gfx, irf = self.gfx, what == "irf"
        N = x.shape[0]
        width = max(len(r[0]) for r in rows)
        pair = [(r[0].ljust(width) + r[1]).rstrip() for r in rows]
        couples = sorted(set(pair))
        where = [couples.index(c) for c in pair]
        times = [np.concatenate([rows[i][2] for i in range(len(rows)) if where[i] == k]) for k in range(len(couples))]
        single = [mats[i].shape[1] == 1 for i in range(len(rows))]
        values = [np.hstack([mats[i] for i in range(len(rows)) if where[i] == k]) for k in range(len(couples))]
        code = np.column_stack([sum(codes[:, i] for i in range(len(rows)) if where[i] == k) for k in range(len(couples))])
        fig = self.fig
        n = len(couples)
        nrow = math.ceil(math.sqrt(n))
        ncol = nrow - 1 if nrow * (nrow - 1) > n else nrow
        panels = {}                                              # Dynare returns to the figure's panels: recorded in one go below
        o = dict(names, pvalue_ks=self.og["pvalue_ks"], pvalue_corr=self.og["pvalue_corr"], alpha2=self.og["alpha2_stab"], folder=self.out,
                 beha="IRF restriction" if irf else "moment restriction", nobeha="NO IRF restriction" if irf else "NO moment restriction")
        if fig:
            home = gfx.figure(f"{kind} evaluation of {what} restrictions")
        label = "IRF" if irf else "MOMENT"

        def analysis(match, a, b, leg, aleg):
            i1, i2 = _index(match), _index(~match)
            if i1.size and i2.size:
                self.mcf_analysis(x, i1, i2, dict(
                    o, name=f"{kind}_{what}_calib_{a}_vs_{b}_{aleg}", figtitle=f"{kind} {label} Calib: Parameter(s) driving {a} vs {b}({leg})",
                    title=f"{a} vs {b}({leg})"))
        for i, (a, b, t, (lo, hi)) in enumerate(rows):
            leg = aleg = _num2str(t[0])
            if not single[i]:
                leg, aleg = f"{leg}:{_num2str(t[-1])}", aleg + ("-" if irf else "_") + _num2str(t[-1])
            if fig and times[where[i]].size == 1:
                panels[where[i]] = ("cdf", mats[i][:, -1], lo, hi, f"{a} vs {b}({leg})")
            match = codes[:, i] == 0
            print(f"{match.sum() / N * 100:4.1f}% of the {kind} support matches {label} {a} vs {b}({leg}) inside [{_f41(lo)}, {_f41(hi)}]")
            analysis(match, a, b, leg, aleg)
        for k in range(n):
            if times[k].size <= 1:
                continue
            mine = [i for i in range(len(rows)) if where[i] == k]
            t = times[k] if irf else np.sort(times[k])
            a, b = rows[mine[0]][:2]
            if fig:
                band = np.zeros((t.size, 2))
                for i in mine:
                    for v in rows[i][2]:
                        band[t == v] = rows[i][3]
                pm = [posterior_moments(values[k][:, c], float(self.opt("mh_conf_sig", 0.9))) for c in range(values[k].shape[1])]
                panels[k] = ("path", t, values[k], band, np.array([m["median"] for m in pm]), np.array([m["deciles"] for m in pm]), f"{a} vs {b}")
            if any(single[i] for i in mine):
                leg = f"{_num2str(t[0])}...{_num2str(t[-1])}"
                match = code[:, k] == 0
                print(f"{match.sum() / N * 100:4.1f}% of the {kind} support matches {label} restrictions {a} vs {b}({leg})")
                analysis(match, a, b, leg, "ALL")
        if fig:
            gfx._cur = home
            for k in sorted(panels):
                gfx.subplot(nrow, ncol, k + 1)
                self._restriction_panel(panels[k], irf)
            stem = f"{self.rel(self.out)}/{self.name}_{kind}_{what}_restrictions"
            self.saveas(stem)
            self.tex_loader(stem, "map_calibration.m", self.textwidth * min(n / ncol, 1), f"{kind} evaluation of {what} restrictions",
                            f"{what}_restrictions:{kind}")
        print()

    def _restriction_panel(self, p, irf):
        gfx = self.gfx
        if p[0] == "cdf":
            _, v, lo, hi, title = p
            self._shaded_cdf(v, lo, hi)
            gfx.title(title)
            return
        _, t, values, band, median, deciles, title = p
        env = np.column_stack([values.max(axis=0), values.min(axis=0)])
        a = _g.axis_limits(t) + _g.axis_limits(env)
        band = np.where(np.isinf(band), np.array([a[2], a[3]]), band)
        gfx.patch(np.concatenate([t, t[::-1]]), np.concatenate([band[:, 0], band[::-1, 1]]), _SHADE)
        gfx.plot(t, env, "k--", linewidth=2)
        gfx.plot(t, median, "k", linewidth=2)
        gfx.plot(t, deciles, "k-")
        gfx.plot(a[:2], [0, 0], "r")
        gfx.axis([max(1, a[0]) if irf else a[0], *a[1:]])
        gfx.title(title)


def _f41(v):
    return f"{v:4.1f}" if math.isfinite(v) else ("NaN" if v != v else "Inf" if v > 0 else "-Inf").rjust(4)


def _escape(s):
    return s.replace("_", "\\_")


def _num2str(x):
    from .results_prior import _num2str as f
    return f(x)


def _restrictions_mat(rows):
    """The cell of a block as Dynare saves it."""
    out = np.empty((len(rows), 4), dtype=object)
    for i, (a, b, p, q) in enumerate(rows):
        out[i, 0], out[i, 1] = a, b
        out[i, 2], out[i, 3] = np.asarray(p, float).reshape(1, -1), np.array([[float(q[0]), float(q[1])]])
    return out if rows else np.zeros((0, 0), dtype=object)


def _restrictions_rows(c):
    c = np.asarray(c, dtype=object)
    text = lambda v: str(np.ravel(v)[0]) if np.size(v) else ""           # noqa: E731
    return [(text(c[i, 0]), text(c[i, 1]), np.asarray(c[i, 2], float).ravel(), tuple(np.asarray(c[i, 3], float).ravel()))
            for i in range(c.shape[0])] if c.size else []
