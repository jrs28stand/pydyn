# This file is part of pydyn.
#
# It follows matlab/+gsa/monte_carlo_filtering.m, the last block of matlab/+gsa/run.m and the 'gsa' branch of
# matlab/estimation/prior_posterior_statistics{,_core}.m of Dynare 7.2 (Copyright (C) 2012-2016 European Commission, Copyright (C)
# 2005-2026 Dynare Team, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The RMSE analysis of the ``sensitivity`` command (``rmse=1``): the parts of :class:`pydyn.results_gsa.GsaRun` that port
``monte_carlo_filtering.m`` and the smoother runs it reads (``prior_posterior_statistics('gsa', ...)``), and the GLUE file.

The filters at the draws of a prior or Monte Carlo sample are run here and written to ``<dname>/gsa/prior`` or ``gsa/mc`` with Dynare's
file names.  Those of a posterior sample (``ppost=1``) are the files ``_param``, ``_filter_step_ahead`` and ``_update`` that
:func:`store_posterior_files` writes to ``<dname>/metropolis`` during the estimation of a .mod file that has a ``sensitivity``
command."""
from __future__ import annotations

import math
import warnings

import numpy as np

from . import gsa as _g
from .dynare_bugs import dynare_bug
from .gsa_mapping import _jet
from .gsa_stability import _num2str
from .matlab import MatlabError

_LAST = (0.85, 0.85, 0.85)


def wants_posterior_files(res):
    """Whether the .mod file has a sensitivity command (or calls gsa.run): only then the estimation keeps the smoother's draws."""
    kept = res.__dict__.get("_gsa_wanted")
    if kept is None:
        kept = res._gsa_wanted = any(st["statementName"] == "sensitivity" or "gsa." in str(st.get("string", "")) for st in res.model.statements)
    return kept


def stocks(res, est, smoothers):
    """The arrays prior_posterior_statistics_core.m stores: a dict of stem -> array with the draws in the last dimension (all the
    variables in declaration order, with the constant, the trend and the correction of the prefilter)."""
    m = res.model
    endo, obs = list(m.endo_names), list(est.varobs)
    B, gend, n = len(smoothers), smoothers[0].nobs, len(endo)
    io = [endo.index(v) for v in obs]
    steps = smoothers[0].aK.shape
    out = {"smooth": np.empty((n, gend, B)), "update": np.empty((n, gend, B)), "filter_step_ahead": np.empty(steps + (B,)),
           "smoothed_constant": np.empty((n, gend, B)), "smoothed_trend": np.full((n, gend, B), np.nan), "init_state": np.empty((n, B)),
           "trend_coeff": np.zeros((n, B)),
           "inno": np.stack([np.vstack([np.asarray(r.SmoothedShocks[v], float) for v in m.exo_names]) for r in smoothers], axis=2)}
    if est._groups["vn"]:
        out["error"] = np.stack([np.vstack([np.asarray(r.SmoothedMeasurementErrors[v], float) for v in obs]) for r in smoothers], axis=2)
    for b, r in enumerate(smoothers):
        with np.errstate(all="ignore"):
            const = np.log(r.SteadyState) if r.loglinear else np.asarray(r.SteadyState, float)
        c = const[:, None]
        trend = np.vstack([np.asarray(r.Trend[v], float) for v in obs])
        ahead = steps[2] - gend
        shifted = np.hstack([trend, trend[:, -1:] + np.asarray(r.TrendCoeffs, float)[io][:, None] * np.arange(1.0, ahead + 1)])
        out["smoothed_trend"][io, :, b], out["trend_coeff"][:, b] = trend, r.TrendCoeffs
        mean = (-c[io] + np.asarray(r.obs_constant, float)[:, None]) if r.options["prefilter"] else None      # mean_correction
        S, U, F, K, i0 = np.asarray(r.smoothed).T + c, np.asarray(r.updated).T + c, r.aK + c[None], np.repeat(c, gend, axis=1), r.init_state + const
        i0[io] = i0[io] + trend[:, 0]
        S[io], U[io] = S[io] + trend, U[io] + trend
        if mean is None:
            F[:, io] = F[:, io] + shifted
        else:
            i0[io] = i0[io] + mean[:, 0]
            S[io], U[io], K[io] = S[io] + mean, U[io] + mean, K[io] + mean
            F[:, io] = F[:, io] + mean + shifted
        out["smooth"][..., b], out["update"][..., b], out["filter_step_ahead"][..., b] = S, U, F
        out["smoothed_constant"][..., b], out["init_state"][:, b] = K, i0
    return out


def _chunks(B, per_file):
    return [(a, min(a + per_file, B)) for a in range(0, B, per_file)]


def write_stocks(res, store, folder, est, params, logpo, ys, arrays, only=None):
    """The files ``<fname>_<stem><k>.mat`` with ``stock`` (and ``_param<k>`` with ``stock_logpo`` and ``stock_ys``), split as Dynare does by
    ``options_.MaxNumberOfBytes``."""
    top = float(res.opt("MaxNumberOfBytes", 1e8))
    B = params.shape[0]
    size = lambda k: max(1, min(B, math.ceil(top / k / 8)))              # noqa: E731
    for stem, a in arrays.items():
        if only and stem not in only:
            continue
        numel = int(np.prod(a.shape[:-1]))
        for k, (lo, hi) in enumerate(_chunks(B, size(numel)), 1):
            s = a[..., lo:hi]
            store.save(folder / f"{res.name}_{stem}{k}.mat", {"stock": s if hi - lo > 1 or s.ndim < 3 else s[..., 0]})
    for k, (lo, hi) in enumerate(_chunks(B, size(params.shape[1] + 2)), 1):
        store.save(folder / f"{res.name}_param{k}.mat", {"stock": params[lo:hi], "stock_logpo": np.asarray(logpo, float)[lo:hi].reshape(-1, 1),
                                                         "stock_ys": ys[lo:hi]})


def store_posterior_files(res, est, params, logpo, smoothers):
    """What a later ``sensitivity(ppost=1, rmse=1)`` reads of an estimation's posterior sample (``<dname>/metropolis``)."""
    from .mh_files import MHStore
    if not wants_posterior_files(res) or not smoothers or logpo is None:
        return
    store = MHStore(res)
    ys = np.stack([np.asarray(r.SteadyState, float) for r in smoothers])
    only = ("update", "filter_step_ahead")
    a = stocks(res, est, smoothers)
    for stem in only + ("param",):
        for p in store.glob(f"_{stem}*.mat"):
            if stem != "param" or p.name[len(res.name) + 6:-4].isdigit():
                store.delete(p)
    write_stocks(res, store, store.dir, est, params, logpo, ys, a, only)


def store_posterior_mean(res, est, mean, covariance):
    """``<dname>/Output/<fname>_mean.mat`` (marginal_density.m)."""
    R = _R()
    from . import reflapack as rl
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            hh = rl.inv(covariance) if rl.exact() else np.linalg.inv(covariance)
        except np.linalg.LinAlgError:
            hh = np.full_like(covariance, np.inf)
    res._write_output_mat(f"{res.model.json_dir.parents[1].name}_mean.mat", {
        "xparam1": np.asarray(mean, float).reshape(-1, 1), "hh": hh, "parameter_names": R._to_mat_file(R.cellstr(list(est.names)), "parameter_names"),
        "SIGMA": np.asarray(covariance, float)})


def _R():
    from . import results
    return results


def _sum(a):
    """``sum`` of the columns (from the first row to the last in Octave)."""
    from . import reflapack as rl
    return np.cumsum(a, axis=0)[-1] if rl.exact() and a.shape[0] else a.sum(axis=0)


def _mean(a):
    """``mean`` of the columns."""
    return _sum(a) / a.shape[0]


class RmseMixin:
    # ================================================================== prior_posterior_statistics('gsa', ...)
    def _draw_folder(self):
        return self.store.root / "gsa" / ("prior" if self.og["pprior"] else "mc")

    def posterior_statistics_gsa(self):
        """The kernel and (unless ``lik_only``) the filters at every stable draw, stored in ``gsa/prior`` or ``gsa/mc``."""
        from .smoother import smooth, SmootherError
        from .perturbation import BlanchardKahnError
        from .steady import SteadyStateError
        og, res, est, store = self.og, self.res, self.est, self.store
        folder = self._draw_folder()
        for stem in ("filter_step_ahead", "inno", "smooth", "update"):
            store.clean(folder, f"{self.name}_{stem}*.mat")
        if folder.is_dir():
            for p in sorted(folder.iterdir()):
                if p.name.startswith(f"{self.name}_param") and p.suffix == ".mat" and not p.name.startswith(f"{self.name}_param_irf"):
                    store.clean(folder, p.name)
        d = store.load(self.sample_file())
        x = np.hstack([np.reshape(np.asarray(d["lpmat0"], float), (np.shape(d["lpmat"])[0], -1)), np.asarray(d["lpmat"], float)])
        x = x[np.asarray(d["istable"], float).ravel().astype(int) - 1]
        B, m = x.shape[0], self.m
        lb, ub = est.prior.bounds(float(self.opt("prior_trunc", 0) or 0)) if est.prior.is_bayesian else (est.user_lb, est.user_ub)
        logpo, ys = np.empty(B), np.empty((B, m.n_endo))
        smoothers, loaded, qz = [], {}, [float(est.options["qz_criterium"])]
        kernel = self._kernel_estimation()
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            for b in range(B):
                prior = float(est.log_prior(x[b]))
                logpo[b] = prior + (kernel.log_posterior(x[b], (lb, ub)) - prior)
                if og["lik_only"]:
                    info, s = self.solve(x[b])
                    if info == 0:
                        ys[b] = s.sol.steady_state
                    continue
                try:
                    r = res._posterior_draw_smoother(smooth, est, x[b], qz, loaded)
                except (BlanchardKahnError, SteadyStateError) as exc:
                    raise res._smoother_info_error("sensitivity", exc) from None
                except (SmootherError, NotImplementedError, ValueError) as exc:
                    raise _R().ResultsError(f"sensitivity: the smoother at draw {b + 1}: {exc}") from None
                smoothers.append(r)
                ys[b] = r.SteadyState
        arrays = stocks(res, est, smoothers) if smoothers else {}
        horizon = int(self.opt("forecast", 0) or 0)
        if smoothers and horizon:
            from .forecast import posterior_forecast
            pf = posterior_forecast(est, params=x, rng=res.rng, horizon=horizon, var_list=list(m.endo_names),
                                    mh_conf_sig=float(self.opt("mh_conf_sig", 0.9)), smoothers=smoothers, keep_draws=True)
            for stem, v in (("forc_mean", pf.mean_draws), ("forc_point", pf.point_draws)):
                arrays[stem] = np.transpose(np.asarray(v, float), (2, 1, 0))
        write_stocks(res, store, folder, est, x, logpo, ys, arrays)
        store.save(folder / f"{self.name}_data.mat", {"stock_gend": float(est.nobs), "stock_data": np.asarray(est.data, float).T})
        if self.opt("bayesian_irf") and res.opt_flag("bayesian_irf"):
            self._prior_irfs(x, folder)

    def _kernel_estimation(self):
        """evaluate_likelihood.m keeps the first data set it has read (``persistent dataset_``) for the rest of the run, whatever data a
        later command names."""
        res = self.res
        now = {k: getattr(self.est, k) for k in _DATA_FIELDS if hasattr(self.est, k)}
        first = res.__dict__.setdefault("_evaluate_likelihood_data", now)
        if _same_data(first, now) or not dynare_bug("gsa-first-likelihood-data", self.replicate, self.m):
            return self.est
        import copy
        other = copy.copy(self.est)
        for k, v in first.items():
            setattr(other, k, v)
        if self.est._endo_prior is not None:
            other._endo_prior = other._make_endogenous_prior(other.data)
        return other

    def _prior_irfs(self, x, folder):
        """``PosteriorIRF('gsa', ...)`` keeps the responses in files that no code of Dynare 7.2 reads afterwards; the parameters of the
        draws are written (``_param_irf1.mat``)."""
        self.store.clean(folder, f"{self.name}_param_irf*.mat")
        self.store.save(folder / f"{self.name}_param_irf1.mat", {"stock": x})
        self.res.warnings.append("sensitivity: the impulse responses at the draws (options_.bayesian_irf left by an estimation) are not computed: Dynare "
                                 "writes them to gsa/ files that no command reads")

    # ================================================================== monte_carlo_filtering.m
    def monte_carlo_filtering(self):
        og, est, store, res, m = self.og, self.est, self.store, self.res, self.m
        obs = list(og["var_rmse"])
        kind = "post" if og["ppost"] else "prior" if og["pprior"] else "mc"
        pfilt, alpha, pvalue = float(og["pfilt_rmse"]), float(og["alpha_rmse"]), float(og["alpha2_rmse"])
        istart = int(max(2, og["istart_rmse"]))
        lik_only = bool(og["lik_only"])
        print("\nStarting sensitivity analysis\nfor the fit of EACH observed series ...\n")
        if self.fig:
            print("Deleting old SA figures...")
            stems = [f"_rmse_{kind}"]
            if not og["ppost"] and lik_only:
                stems = [stems[0] + "_lik_SA", stems[0] + "_post_SA"]
            for s in stems:
                store.clean(self.out, f"{self.name}{s}*")
            print("done !")
        xparam1 = xmean = None
        mode_file = self.opt("mode_file")
        if mode_file:
            xparam1 = self._load_mode(mode_file, hessian=False)[0]
        mean_file = store.root / "Output" / f"{self.name}_mean.mat"
        if og["ppost"] or (mode_file and mean_file.is_file()):
            if not mean_file.is_file():
                raise _R().ResultsError(f"sensitivity: ppost=1 needs an estimation with a posterior sample in this .mod file ({self.rel(mean_file)} "
                                        "does not exist)", matlab_message=f"load: unable to find file {self.rel(mean_file)}")
            xparam1 = xmean = np.asarray(store.load(mean_file)["xparam1"], float).ravel()
        path = self.out / f"{self.name}_{kind}.mat"
        load = bool(og["load_rmse"])
        if load:
            d = store.load(path) if path.is_file() else {}
            if "vvarvecm" not in d:
                print("WARNING: cannot load results since the list of variables used is not present in the mat file")
                load = False
            elif _strings(d["vvarvecm"]) != obs:
                print("WARNING: cannot load results since the list of variables in the mat file differs from the one requested.")
                load = False
        rmse = {}
        if not load:
            x, logpo2, sto_ys, filt, upd = self._read_draws(kind, want=og["ppost"] or not lik_only)
            nruns = x.shape[0]
            if og["ppost"] or not lik_only:
                print("\nComputing RMSE's...")
                rmse = self._rmse(obs, sto_ys, filt, upd, istart, xparam1, xmean)
            lnprior = np.array([float(est.log_prior(v)) for v in x])
            with np.errstate(invalid="ignore"):
                likelihood = logpo2 - lnprior
            print("... done!")
            from .results_gsa import _names_cell
            col = lambda v: np.asarray(v, float).reshape(-1, 1)          # noqa: E731
            out = {"x": x, "logpo2": col(logpo2), "likelihood": col(likelihood)}
            if og["ppost"] or not lik_only:
                out.update(rmse_MC=rmse["MC"][0], r2_MC=rmse["MC"][1], vvarvecm=_names_cell(obs))
                for k in ("pmean", "mode"):
                    if k in rmse:
                        out[f"rmse_{k}"], out[f"r2_{k}"] = rmse[k][0].reshape(1, -1), rmse[k][1].reshape(1, -1)
            (store.save if og["ppost"] else store.append)(path, out)
        else:
            d = store.load(path)
            x, logpo2, likelihood = np.asarray(d["x"], float), np.ravel(d["logpo2"]), np.ravel(d["likelihood"])
            for k in ("MC", "mode", "pmean"):
                if f"rmse_{k}" in d and f"r2_{k}" in d:
                    rmse[k] = np.asarray(d[f"rmse_{k}"], float), np.asarray(d[f"r2_{k}"], float)
            with np.errstate(invalid="ignore"):
                lnprior = logpo2 - likelihood
            nruns = x.shape[0]
        nfilt = int(math.floor(pfilt * nruns))
        lead = {"post": "Posterior", "prior": "Prior", "mc": "MC"}[kind]
        obs_tex = [self._tex_of("endo")[v] for v in obs] if self.tex else None
        if "MC" not in rmse:
            # gsa.scatter_analysis(r2_MC, ...) is called whatever lik_only is, and r2_MC exists only without it
            if dynare_bug("gsa-likelihood-only-stops", self.replicate, self.m):
                print("pydyn: Dynare 7.2 stops with rmse and lik_only=1 (it plots an R2 that it has not computed)")
                raise MatlabError("'r2_MC' undefined")
            return self._likelihood_mapping(x, logpo2, likelihood, nfilt, kind, lead, alpha, pvalue)
        if self.fig:
            print()
            self.scatter_plots(rmse["MC"][1], obs_tex or obs, f"{self.name}_r2_{kind}", self.out, f"R2 Scatter plot: {lead}")
        self._rmse_mapping(obs, obs_tex, x, logpo2, likelihood, lnprior, rmse, nfilt, kind, lead, pfilt, alpha, pvalue, xparam1)

    def _likelihood_mapping(self, x, logpo2, likelihood, nfilt, kind, lead, alpha, pvalue):
        """The branch ``lik_only`` (prior or neighborhood sample): the draws with the best posterior kernel, then with the best likelihood,
        against the others."""
        title = "RMSE prior: " if kind == "prior" else "RMSE MC: "
        for v, stem, what, good in ((logpo2, "post", "Log Posterior Kernel", "posterior kernel"), (likelihood, "lik", "Log Likelihood Kernel", "likelihood")):
            order = np.argsort(-v, kind="stable")
            self.mcf_analysis(x, order[:nfilt], order[nfilt:], dict(
                name=f"rmse_{kind}_{stem}", figtitle=title + what, title=title + what, beha=f"better {good}", nobeha=f"worse {good}",
                pvalue_ks=alpha, pvalue_corr=pvalue, alpha2=0, names=self.plain, tex=self.tex_names if self.tex else None, folder=self.out))

    def _read_draws(self, kind, want):
        """The files of prior_posterior_statistics: ``x``, ``logpo2``, the steady states, and for the observed variables of the analysis the
        one-step-ahead forecasts and the updated variables."""
        folder = self.store.dir if kind == "post" else self._draw_folder()
        d = self.store

        def numbered(stem):
            files = [p for p in folder.glob(f"{self.name}_{stem}*.mat") if p.name[len(f"{self.name}_{stem}"):-4].isdigit()] if folder.is_dir() else []
            return sorted(files, key=lambda p: int(p.name[len(f"{self.name}_{stem}"):-4]))
        files = numbered("param")
        if not files:
            raise _R().ResultsError(f"sensitivity: no {self.rel(folder)}/{self.name}_param*.mat: the RMSE analysis of a posterior sample needs an "
                                    "estimation with mh_replic (or load_mh_file), filtered_vars and smoother in this .mod file",
                                    matlab_message="out of bound; value 1 out of bound 0")
        get = lambda p, k: np.atleast_2d(np.asarray(d.load(p, [k])[k], float))                                     # noqa: E731
        x = np.vstack([get(p, "stock") for p in files])
        logpo = np.concatenate([get(p, "stock_logpo").ravel() for p in files])
        ys = np.vstack([get(p, "stock_ys") for p in files])
        filt = upd = None
        if want:
            fs, us = numbered("filter_step_ahead"), numbered("update")
            if not fs or not us:
                raise _R().ResultsError(f"sensitivity: no {self.rel(folder)}/{self.name}_filter_step_ahead*.mat: the RMSE analysis needs an estimation "
                                        "with filtered_vars and smoother in this .mod file")
            four = lambda a: a if a.ndim == 4 else a[..., None]          # noqa: E731
            three = lambda a: a if a.ndim == 3 else a[..., None]         # noqa: E731
            filt = np.concatenate([four(np.asarray(d.load(p)["stock"], float))[0] for p in fs], axis=2)
            upd = np.concatenate([three(np.asarray(d.load(p)["stock"], float)) for p in us], axis=2)
        return x, logpo, ys, filt, upd

    def _rmse(self, obs, sto_ys, filt, upd, istart, xparam1, xmean):
        """``{'MC': (rmse_MC, r2_MC), 'mode': ..., 'pmean': ...}``."""
        js = [self.m.endo_names.index(v) for v in obs]
        gend = upd.shape[1]
        if self.est.options["loglinear"] and not dynare_bug("gsa-loglinear-r2-levels", self.replicate, self.m):
            sto_ys = np.log(sto_ys)
        ys = sto_ys[:, js].T[:, None, :]
        y0 = -ys + filt[js][:, :gend]
        yo = -ys + upd[js]
        e, y = (yo - y0)[:, istart - 1:], yo[:, istart - 1:]
        with np.errstate(all="ignore"):
            mse, my = _mean(np.moveaxis(e * e, 1, 0)), _mean(np.moveaxis(y * y, 1, 0))
            out = {"MC": (np.sqrt(mse).T, (1 - mse / my).T)}
        for key, theta in (("mode", xparam1), ("pmean", xmean)):
            if theta is not None:
                out[key] = self._rmse_at(theta, js, gend, istart, key == "mode")
        return out

    def _rmse_at(self, theta, js, gend, istart, ratio_of_sums):
        """The fit at one parameter vector (updated variables against one-step-ahead forecasts, as at the draws)."""
        from .smoother import smooth, SmootherError
        est, res = self.est, self.res
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                r = smooth(self.m, estimation=est, theta=np.asarray(theta, float), smoother_redux=bool(res.opt_flag("smoother_redux")))
            except SmootherError as exc:
                raise _R().ResultsError(f"sensitivity: smoother: {exc}") from None
        y0, y = r.aK[0][js, :gend].T, np.asarray(r.updated, float)[:, js]
        if y0.shape[1] > 1 and dynare_bug("gsa-fit-at-mode-mixes-series", self.replicate, self.m):
            # reshape(squeeze(aK(1,jxj,1:gend)), [gend length(jxj)]): the matrix (series, time) is not transposed, so with two or
            # more series the forecasts are attributed to the wrong series and dates
            y0 = np.reshape(np.ravel(y0), y0.shape, order="F")
        e, y = (y - y0)[istart - 1:], y[istart - 1:]
        with np.errstate(all="ignore"):
            mse, my = _mean(e * e), _mean(y * y)
            return np.sqrt(mse), 1 - (_sum(e * e) / _sum(y * y) if ratio_of_sums else mse / my)

    def _rmse_mapping(self, obs, obs_tex, x, logpo2, likelihood, lnprior, rmse, nfilt, kind, lead, pfilt, alpha, pvalue, xparam1):
        gfx, og, npar = self.gfx, self.og, x.shape[1]
        rmse_MC, r2_MC = rmse["MC"]
        nv = len(obs)
        nan = np.full(nv, np.nan)
        best = rmse.get("pmean") if kind == "post" or (kind == "mc" and "pmean" in rmse) else rmse.get("mode")
        rmse_txt, r2_txt = (np.ravel(best[0]), np.ravel(best[1])) if best is not None else (nan, nan)
        ixx = np.argsort(rmse_MC, axis=0, kind="stable")
        good, bad = [ixx[:nfilt, i] for i in range(nv)], [ixx[nfilt:, i] for i in range(nv)]
        PP, PPV = np.ones((npar, nv)), np.ones((nv, nv, npar))
        for j in range(npar):
            for i in range(nv):
                PP[j, i] = _g.smirnov_test(x[bad[i], j], x[good[i], j], alpha)[1]
            for i in range(nv):
                for k in range(nv):
                    if k == i:
                        PPV[i, k, j] = PP[j, i]
                    elif PP[j, i] < alpha and PP[j, k] < alpha:
                        PPV[i, k, j] = _g.smirnov_test(x[good[i], j], x[good[k], j], alpha)[1]
        label = obs_tex or obs
        base = f"{self.rel(self.out)}/{self.name}_rmse_{kind}"
        if self.fig:
            for v, title, stem in ((lnprior, "Log Prior", "lnprior"), (likelihood, "Log Likelihood", "lnlik"), (logpo2, "Log Posterior", "lnpost")):
                name = f"RMSE {lead}: {title}"
                for i in range(nv):
                    f = i // 9 + 1
                    if i % 9 == 0:
                        gfx.figure(f"{name} {f}")
                    gfx.subplot(3, 3, i % 9 + 1)
                    self.cumplot(v[good[i]], "blue", 2)
                    self.cumplot(v, "k", 1)
                    self.cumplot(v[bad[i]], "red", 2)
                    gfx.title(label[i])
                    if stem != "lnprior" and kind != "post":
                        gfx.xlim([v[good[i]].min(), v[good[i]].max()])
                    if i % 9 == 8 or i == nv - 1:
                        self.saveas(f"{base}_{stem}{f}")
                        # monte_carlo_filtering.m writes the loader of the posterior's likelihood figure over that of the prior figure
                        tex = "lnprior" if stem == "lnlik" and kind == "post" else stem
                        self.tex_loader(f"{base}_{tex}{f}", "filt_mc_.m", self.textwidth * min((i % 9 + 1) / 3, 1), f"{name} {f}",
                                        f"rmse_{kind}_{tex}:{f}")
        with np.errstate(all="ignore"):
            keep = np.std(rmse_MC, axis=0, ddof=1) / np.mean(rmse_MC, axis=0) > 0.0001 if rmse_MC.shape[0] > 1 else np.zeros(nv, bool)
            constant = np.std(rmse_MC, axis=0, ddof=1) / np.mean(rmse_MC, axis=0) <= 0.0001 if rmse_MC.shape[0] > 1 else np.ones(nv, bool)
        self._rmse_tables("RMSE", obs, obs_tex, rmse_MC, rmse_txt, ixx, nfilt, keep, constant, kind, pfilt)
        self._rmse_tables("R2", obs, obs_tex, r2_MC, r2_txt, ixx, nfilt, keep, None, kind, pfilt)
        obs = [v for v, k in zip(obs, keep) if k]
        label = [v for v, k in zip(label, keep) if k]
        obs_tex = label if obs_tex else None
        if len(obs) < nv:
            # PP, PPV, ixx keep the columns of all the variables while vvarvecm is shortened: Dynare then pairs them by position
            nv = len(obs)
        SP = PP[:, :nv] < alpha
        nsp = SP.sum(axis=1)
        several = np.flatnonzero(nsp > 1)
        for text, k in (("These parameters do not affect significantly the fit of ANY observed series:", nsp == 0),
                        ("These parameters affect ONE single observed series:", nsp == 1),
                        ("These parameters affect MORE THAN ONE observed series: trade off exists!", nsp > 1)):
            print(f"\n{text}")
            print("\n".join(self.plain[i] for i in np.flatnonzero(k)))
        if not self.fig:
            return
        colors = _jet(nv)
        names = self.tex_names if self.tex else self.plain
        o = dict(pvalue_ks=alpha, pvalue_corr=pvalue, alpha2=0, names=self.plain, tex=self.tex_names, folder=self.out)
        for i, v in enumerate(obs):
            self.mcf_analysis(x, good[i], bad[i], dict(
                o, name=f"rmse_{kind}_{v}_map", figtitle=f"RMSE {lead} Map: {v}", beha=f"better fit of {v}", nobeha=f"worse fit of {v}",
                beha_tex=f"better fit of {label[i]}", nobeha_tex=f"worse fit of {label[i]}", title=f"the fit of {v}"))
        tradeoff = f"RMSE {lead} Tradeoffs:"

        def panels(which, shown, title, stem, tex_title, tex_label):
            for f in range(1, math.ceil(len(which) / 5) + 1):
                gfx.figure(title(f))
                for n, j in enumerate(which[5 * (f - 1):5 * f]):
                    gfx.subplot(2, 3, n + 1)
                    self.cumplot(x[:, j], (0.0, 0.0, 0.0))
                    for i in range(nv):
                        y = x[good[i], j]
                        self.cumplot(y if shown(i, j) else y * np.nan, tuple(colors[i]), 2)
                    if xparam1 is not None:
                        gfx.plot([xparam1[j]] * 2, [0, 1], color=_LAST, linewidth=2)
                    gfx.xlabel("")
                    gfx.title(names[j])
                gfx.legend(["base"] + obs)
                self.saveas(f"{base}_{stem}_{f}")
                self.tex_loader(f"{base}_{stem}_{f}", "filt_mc_.m", 1, tex_title(f), f"{tex_label}:{f}")
        for iy, v in enumerate(obs):
            with np.errstate(invalid="ignore"):
                ipar = np.flatnonzero((PPV[iy] < alpha).any(axis=0))
            if len(PPV) == 1:
                # squeeze(PPV(iy,:,:)) is a column here, so Dynare's any() gives one value and find() gives 1
                first = np.arange(1 if ipar.size else 0)
                if not np.array_equal(first, ipar) and dynare_bug("gsa-single-series-first-parameter", self.replicate, self.m):
                    ipar = first
            panels(ipar, lambda i, j: PPV[iy, i, j] < alpha or i == iy, lambda f: f"{tradeoff} observed variable {v}", v,
                   lambda f: f"{tradeoff} observed variable {label[iy]}", f"rmse_{kind}_{v}")
        panels(several, lambda i, j: bool(SP[j, i]), lambda f: f"{tradeoff} estimated params and shocks {f}", "params",
               lambda f: f"{tradeoff} estimated params and shocks {f}", f"rmse_{kind}_params")

    def _rmse_tables(self, what, obs, obs_tex, values, at, ixx, nfilt, keep, constant, kind, pfilt):
        """The tables ``<what> over the MC sample`` and ``<what> ranges after filtering``."""
        from .moments import _dyntable
        res = self.res
        noprint = res.opt_flag("noprint")
        ends = lambda a: (np.fmin.reduce(a, axis=0) if len(a) else np.full(a.shape[1:], np.nan),                       # noqa: E731
                          np.fmax.reduce(a, axis=0) if len(a) else np.full(a.shape[1:], np.nan))
        span = np.column_stack(ends(values))
        print()
        heads = ["Variable", f"min yr {what}", f"max yr {what}"]
        if not noprint:
            print(_dyntable(f"{what} over the MC sample:", heads, obs, span, 0, 15, 5))
            if obs_tex:
                res.dyn_latex_table(f"{what} over the MC sample:", f"{what}_MC", [f"\\text{{{h}}}" for h in heads], obs_tex, span, 0, 15, 5,
                                    caller="monte_carlo_filtering")
        if constant is not None and constant.any():
            print("\nRMSE is not varying significantly over the MC sample for the following variables:")
            print("\n".join(v for v, k in zip(obs, constant) if k))
            print("These variables are excluded from SA")
            print("[Unless you treat these series as exogenous, there is something wrong in your estimation !]")
        used = np.flatnonzero(keep)
        pct = _num2str(pfilt * 100)
        print(f"\nSample filtered the {pct}% best {what}'s for each observed series ...\n")
        if what == "R2":
            print("R2 ranges after filtering:")
        prior = kind == "prior"
        heads = ["Variable", "min", "max", "min", "max", "posterior mode" if prior else "posterior mean"]
        v = values[:, used]
        rows = np.full((used.size, 5), np.nan)
        for j in range(used.size):
            a, b = ends(v[ixx[:nfilt, j], j]), ends(v[ixx[nfilt:, j], j])
            rows[j] = [a[0], a[1], b[0], b[1], at[j]]
        if noprint or not used.size:
            return
        names = [obs[i] for i in used]
        fin = rows[np.isfinite(rows)]
        with np.errstate(divide="ignore"):
            length = 4 if not fin.size else max(math.ceil(np.log10(np.abs(fin)).max()), 1) + 6
        length += int(bool(np.any(np.all(rows < 0, axis=0)) and np.all(np.any(rows < 0, axis=0))))      # if any(data_mat < 0): a row vector
        width = max(max(len(h) for h in heads[1:]), length, 13) + 2
        lw = max(len(s) for s in [heads[0]] + names) + 2
        cells = ["", f"best {pct}% filtered", "", "remaining 90%"] if prior else ["", "best  filtered", "", "remaining"]
        text = _dyntable(f"{what} ranges after filtering:", heads, names, rows, 0, width, 5).split("\n")
        print("\n".join(text[:3] + [" " * lw + "".join(c.rjust(width) for c in cells)] + text[3:]))
        if obs_tex:
            extra = (rf" & \multicolumn{{2}}{{c}}{{best {pct} filtered}} & \multicolumn{{2}}{{c}}{{remaining 90\%}}\\" if prior else
                     r" & \multicolumn{2}{c}{best filtered} & \multicolumn{2}{c}{remaining}\\")
            res.dyn_latex_table(f"{what} ranges after filtering:", f"{what}_ranges_after_filtering", [f"\\text{{{h}}}" for h in heads],
                                obs_tex, rows, 0, width, 5, [extra], caller="monte_carlo_filtering")

    # ================================================================== the GLUE file
    def glue(self):
        """The last block of run.m (``options_gsa.glue``, only from MATLAB lines): ``<fname>_glue_<kind>.mat``."""
        og, store, res, m = self.og, self.store, self.res, self.m
        kind = "post" if og["ppost"] else "prior" if og["pprior"] else "mc"
        d = store.load(self.out / f"{self.name}_{kind}.mat")
        if "x" not in d:
            print("No RMSE analysis is available for current options")
            print("No GLUE file prepared")
            return
        if "rmse_MC" not in d:
            raise MatlabError("'rmse_MC' undefined")
        x, rmse = np.asarray(d["x"], float), np.asarray(d["rmse_MC"], float)
        obs = list(m.varobs)
        data = np.asarray(self.est.data, float)
        folder = store.dir if og["ppost"] else self.out
        where = f"{store.base}/{self.rel(folder)}"
        dr = [m.endo_names[i] for i in self.order_var]
        entry = lambda v, k: {"data": float(k), "time": where, "name": v, "ini": "yes"}                                      # noqa: E731
        Out = [entry(v, dr.index(v) + 1) for v in obs] + [entry(v, k + 1) for k, v in enumerate(dr) if v not in obs]
        Lik = [{"name": f"rmse_{v}", "ini": "yes", "isam": 1.0, "data": rmse[:, j].reshape(1, -1)} for j, v in enumerate(obs)]
        if not og["ppost"]:
            Lik.append({"name": "logpo", "ini": "yes", "isam": 1.0, "data": -np.asarray(d["logpo2"], float).reshape(-1, 1)})
        from .results_gsa import _names_cell
        store.save(self.out / f"{self.name}_glue_{kind}.mat", {
            "Out": Out, "Sam": {"name": _names_cell(self.est.names), "dim": np.array([[*map(float, x.shape), 0.0]]), "data": x}, "Lik": Lik,
            "Obs": {"data": data.T, "time": np.arange(1.0, len(data) + 1).reshape(1, -1), "num": float(len(data)), "name": _names_cell(obs).T},
            "Rem": {"id": "Original", "ind": np.arange(1.0, x.shape[0] + 1).reshape(1, -1)},
            "Info": {"dynare": self.name, "order_var": np.asarray(self.order_var, float).reshape(-1, 1) + 1, "TypeofSample": kind},
            "Exo": [{"name": v} for v in m.exo_names]})


#: the fields of an Estimation that hold its sample
_DATA_FIELDS = ("data", "rawdata", "nobs", "_data_index", "_no_more_missing", "options_first_obs", "first_date")


def _same_data(a, b):
    """Whether two sets of :data:`_DATA_FIELDS` hold the same data."""
    def same(x, y):
        if isinstance(x, list) and isinstance(y, list):          # _data_index: one array per period
            return len(x) == len(y) and all(map(same, x, y))
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            x, y = np.asarray(x), np.asarray(y)
            return x.shape == y.shape and bool(np.array_equal(x, y, equal_nan=x.dtype.kind in "fc"))
        return x is y or bool(x == y)
    return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)


def _strings(c):
    return ["".join(np.ravel(v)) if not isinstance(v, str) else v for v in np.ravel(np.asarray(c, dtype=object))]
