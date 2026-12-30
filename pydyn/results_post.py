# This file is part of pydyn.
#
# It follows matlab/estimation/{PosteriorIRF, PosteriorIRF_core1, posterior_analysis, get_posterior_subsample,
# set_number_of_subdraws}.m, matlab/moments/compute_moments_varendo.m and matlab/convergence_diagnostics/mcmc_diagnostics.m
# of Dynare 7.2 (Copyright (C) 2003-2026 Dynare Team, https://www.dynare.org; GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Posterior analyses of ``estimation`` in :func:`pydyn.dynare`: ``bayesian_irf`` (``oo_.PosteriorIRF.dsge``),
``moments_varendo`` (``oo_.PosteriorTheoreticalMoments.dsge``) and the MCMC convergence diagnostics
(``oo_.convergence``), with Dynare's order of random draws.

Dynare draws its sub-samples from the global uniform stream: ``PosteriorIRF`` takes one with ``get_posterior_subsample``
(always at random, even when the sub-sample is as large as the chains), ``posterior_analysis`` (``moments_varendo``) takes
one at its first call and re-uses it for the rest, and ``prior_posterior_statistics`` (smoother, forecasts) one more,
in this order.  pydyn replays them from the shared stream of the results (``Results.rng``)."""
from __future__ import annotations

import warnings

import math
import numpy as np
from . import matlab as _ml

from .dynare_bugs import dynare_bug
from .matlab import Cell, Struct, Tainted, _F, farr


def _R():
    from . import results
    return results


class PosteriorAnalysisMixin:
    # ------------------------------------------------------------------ sub-draws
    def _number_of_subdraws(self, mc):
        """set_number_of_subdraws.m: options_.sub_draws (set in options_), ``B`` and the error flag."""
        nb, total = mc.draws.shape[0], mc.draws.shape[1]
        drop = self._mc_drop(mc)
        per_chain = total - int(np.floor(drop * total))
        sub = self.opt("sub_draws", None)
        B = int(min(float(self.opt("posterior_max_subsample_draws", 1200)), np.ceil(per_chain * nb))) if sub is None else int(sub)
        self.set_options("sub_draws", np.float64(B))
        return B, B > per_chain * nb * nb

    def _post_sampler_ok(self, mc, what):
        R = _R()
        if getattr(mc, "final_rng", None) is None:
            raise R.ResultsError(f"estimation: {what} draws random numbers from the state the posterior sampler leaves; "
                                 "pydyn reproduces it only for the Metropolis-Hastings-type samplers")

    # ------------------------------------------------------------------ bayesian_irf
    def _girf_at(self, est, theta, periods, relative, shocks, variables):
        """PosteriorIRF_core1.m at order > 1 for one draw: ``irf.m`` (generalised IRFs: the average over ``replic`` shock paths
        of the difference of two simulations, with the paths drawn from the run's random stream, ``randn(long+drop, nxs)`` per
        replication) for every shock of ``shocks`` with a standard deviation above 5e-7, as ``(periods, variables, shocks)``."""
        from .moments import get_lower_cholesky_covariance
        from .simulate import irf as _irf
        m = self.model
        dr, Q = est.full_order2_rules(theta)
        SS = get_lower_cholesky_covariance(Q, float(self.opt("add_tiny_number_to_cholesky", 1e-14)))
        idx = [m.endo_names.index(v) for v in variables]
        drop = int(self.opt("drop", 100))
        replic = int(self.opt("replic", 50))
        pruning = self.opt_flag("pruning")
        active = np.nonzero(np.diag(Q) != 0)[0]
        out = np.zeros((int(periods), len(idx), len(m.exo_names)))
        for i in shocks:
            if SS[i, i] > 5e-7:
                impulse = SS[:, i] / SS[i, i] / 100 if relative else SS[:, i]
                draws = np.stack([self.rng.randn((periods + drop, len(active))) for _ in range(replic)], axis=2)
                y = _irf(dr, impulse, Sigma_e=Q, periods=periods, order=getattr(est, "order", 2), pruning=pruning, drop=drop,
                         replic=replic, draws=draws)[:, idx]
                keep = (y.max(axis=0) - y.min(axis=0)) > 1e-12
                out[:, keep, i] = y[:, keep]
        return out

    def _bayesian_irf(self, est, mc, st_vars_given, B):
        """PosteriorIRF('posterior', ...): oo_.PosteriorIRF.dsge.{Mean, Median, Var, deciles, HPDinf, HPDsup}.<variable>_<shock>."""
        from .posterior import irf_at, moments_along_draws, irf_shocks as _irf_shocks, _iround
        R = _R()
        dvar = self.opt_flag("dsge_var")
        order = int(self.opt("order", 1) or 1)
        gir = order != 1 and not self.model.linear
        if gir and not hasattr(est, "full_order2_rules"):
            raise R.ResultsError(f"estimation: bayesian_irf at order > 1 is supported by pydyn.dynare() only for the nonlinear "
                                 f"(particle) estimation (order={self.opt('order')!r})")
        if gir and self.opt_flag("dsge_var"):
            raise R.ResultsError("estimation: bayesian_irf with dsge_var at order > 1 is not supported by pydyn.dynare()")
        self._post_sampler_ok(mc, "bayesian_irf")
        m = self.model
        periods = int(self.opt("irf", 0) or 0) or 40
        relative = self.opt_flag("relative_irf")
        mcs = float(self.opt("mh_conf_sig", 0.9))
        # PosteriorIRF.m: varlist = options_.varlist, the result of check_list_of_variables.m in dynare_estimation.m: the list
        # after the estimation command, or the consider_all_endogenous... selection, or (neither, with bayesian_irf asking
        # for the variables) all original endogenous variables; with dsge_var and bayesian_irf always the observed variables
        variables = list(m.varobs) if dvar else self._estimation_var_list({"symbol_list": list(st_vars_given or [])})
        unknown = [v for v in variables if v not in m._ie]
        if unknown:
            raise R.ResultsError(f"estimation: PosteriorIRF :: {unknown[0]} is not a declared endogenous variable!")
        names = self.opt("irf_shocks", None)
        if isinstance(names, str):
            names = [names]
        try:
            shocks = _irf_shocks(est, list(names) if names else [])
        except ValueError as exc:
            raise R.ResultsError(f"estimation: {exc}") from None
        params = self._dynare_subsample(mc, B, mc.draws.shape[2], exact_random=True)
        from .gsa_rmse import wants_posterior_files
        if wants_posterior_files(self) and not gir and not dvar:          # PosteriorIRF_core1.m: read by sensitivity(ppost=1)
            from .mh_files import MHStore
            store = MHStore(self)
            for p in store.glob("_param_irf*.mat"):
                store.delete(p)
            store.save(store.dir / f"{store.model}_param_irf1.mat", {"stock": params})
        stock = np.zeros((params.shape[0], periods, len(variables), len(m.exo_names)))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for k, theta in enumerate(params):
                    if gir:
                        stock[k] = self._girf_at(est, theta, periods, relative, shocks, variables)
                    else:
                        stock[k] = irf_at(est, theta, periods, relative, shocks, variables)
        except Exception as exc:
            # PosteriorIRF_core1.m: error(['PosteriorIRF :: Dynare is unable to solve the model (' errordef ') with sample ' type])
            from .dynare_errors import info_from_exception, posterior_irf_errordef
            info = info_from_exception(exc)
            errordef = posterior_irf_errordef(info, self._error_options(), list(m.param_names)) if info and info[0] else str(exc)
            msg = f"PosteriorIRF :: Dynare is unable to solve the model ({errordef}) with sample posterior"
            raise R.ResultsError(f"estimation: {msg}", matlab_message=msg) from None
        if dvar:
            stock_v = self._dsge_var_irf_draws(est, params, periods, len(variables))
        mom = moments_along_draws(stock[:, :, :, shocks], mcs)
        stats = {k: R.rstruct(f"oo_.PosteriorIRF.dsge.{k}") for k in ("Mean", "Median", "Var", "deciles", "HPDinf", "HPDsup")}
        for a, i in enumerate(shocks):
            for j, v in enumerate(variables):
                name = f"{v}_{m.exo_names[i]}"
                stats["Mean"][name] = R.col(mom["mean"][:, j, a])
                stats["Median"][name] = R.col(mom["median"][:, j, a])
                stats["Var"][name] = R.col(mom["variance"][:, j, a])
                stats["deciles"][name] = R.mat(mom["deciles"][:, :, j, a].T)
                stats["HPDinf"][name] = R.col(mom["hpd_inf"][:, j, a])
                stats["HPDsup"][name] = R.col(mom["hpd_sup"][:, j, a])
        dsge = R.rstruct("oo_.PosteriorIRF.dsge")
        dsge.update(stats)
        top = R.rstruct("oo_.PosteriorIRF")
        top["dsge"] = dsge
        if dvar:                                  # PosteriorIRF.m: oo_.PosteriorIRF.bvardsge, named by the first nvar observables
            momv = moments_along_draws(stock_v[:, :, :len(variables), :][:, :, :, shocks], mcs)
            vstats = {k: R.rstruct(f"oo_.PosteriorIRF.bvardsge.{k}") for k in ("Mean", "Median", "Var", "deciles", "HPDinf", "HPDsup")}
            for a, i in enumerate(shocks):
                for j, v in enumerate(variables):
                    name = f"{v}_{m.exo_names[i]}"
                    vstats["Mean"][name] = R.col(momv["mean"][:, j, a])
                    vstats["Median"][name] = R.col(momv["median"][:, j, a])
                    vstats["Var"][name] = R.col(momv["variance"][:, j, a])
                    vstats["deciles"][name] = R.mat(momv["deciles"][:, :, j, a].T)
                    vstats["HPDinf"][name] = R.col(momv["hpd_inf"][:, j, a])
                    vstats["HPDsup"][name] = R.col(momv["hpd_sup"][:, j, a])
            bv = R.rstruct("oo_.PosteriorIRF.bvardsge")
            bv.update(vstats)
            top["bvardsge"] = bv
        self.set_oo("PosteriorIRF", top)
        self.fig_posterior_irf(mom, shocks, variables, periods)

    def _dsge_var_irf_draws(self, est, params, periods, nvar):
        """The DSGE-VAR half of PosteriorIRF_core1.m: per posterior draw an inverse-Wishart draw of the VAR's covariance matrix
        and a matrix-normal draw of its coefficients (until the companion matrix is stationary), rotated by the DSGE's impact
        matrix; returns (draws, periods, observables, shocks) from the shared random stream, in Dynare's order."""
        R = _R()
        m = self.model
        nl = int(self.opt("dsge_varlag", 4))
        nvobs, nexo = len(m.varobs), len(m.exo_names)
        nlv = nl * nvobs
        npe = nlv + 1                                         # the VAR always has a constant
        comp0 = np.diag(np.ones(nvobs * (nl - 1)), -nvobs)
        out = np.zeros((len(params), periods, nvobs, nexo))
        obs_decl = np.array([m._ie[v] for v in m.varobs], int)
        rng = self.rng
        for k, theta in enumerate(params):
            try:
                est._dsge_var_minus_loglik(np.asarray(theta, float))
            except Exception as exc:
                raise R.ResultsError(f"estimation: PosteriorIRF :: the DSGE-VAR likelihood is not defined at a posterior draw "
                                     f"({exc})") from None
            d = est.last_dsge_var
            PHI, SIGu, iXX, w = d["PHI_tilde"], d["SIGMA_u_tilde"], d["iXX"], d["weight"]
            if not np.isfinite(w):
                raise R.ResultsError("estimation: bayesian_irf with an infinite dsge_prior_weight is not supported by pydyn.dynare()")
            nobs = d["nobs"]
            dpw = int(np.floor(nobs * (1 + w)))
            sinv = np.linalg.cholesky(np.linalg.inv(SIGu * nobs * (w + 1)))   # lower factor; Dynare's chol() is the upper one
            comp = comp0.copy()
            explosive = True
            while explosive:
                # rand_inverse_wishart(nvobs, dpw - npe, chol(inv(SIGMAu*nobs*(w+1))))
                X = rng.randn((dpw - npe, nvobs)) @ sinv.T
                _, S, Vt = np.linalg.svd(X, full_matrices=False)
                V = Vt.T
                G = (V * (1.0 / S ** 2)[None, :]) @ V.T
                # rand_matrix_normal(npe, nvobs, PHI, chol(SIGMAu_draw)', chol(iXX)')
                Lg, Lx = np.linalg.cholesky(G), np.linalg.cholesky(iXX)
                B2 = np.kron(Lg, Lx) @ rng.randn(npe * nvobs)
                PHI_d = B2.reshape((npe, nvobs), order="F") + PHI
                comp[:nvobs, :] = PHI_d[:nlv, :].T
                explosive = bool(np.any(np.abs(np.linalg.eigvals(comp)) > 1.000000001))
            if np.any(d["Q"] < 0):
                raise R.ResultsError("estimation: bayesian_irf with dsge_var and negative shock covariances is not supported "
                                     "by pydyn.dynare() (Dynare takes the elementwise square root of Sigma_e)")
            Atheta = d["Hs"] @ np.sqrt(d["Q"])                    # ghu*sqrt(M_.Sigma_e), sqrt elementwise
            A0 = Atheta[obs_decl, :]
            Qm, Rm = np.linalg.qr(A0.T, mode="complete")
            neg = np.flatnonzero(np.diag(Rm) < 0)
            Qm[:, neg] = -Qm[:, neg]                              # qr2.m
            SIGtrOM = np.linalg.cholesky(G) @ Qm.T
            P = np.eye(nlv)
            irfs = np.zeros((periods, nvobs * nexo))
            irfs[0] = (P[:nvobs, :nvobs] @ SIGtrOM).ravel(order="F")
            for t in range(1, periods):
                P = comp @ P
                irfs[t] = (P[:nvobs, :nvobs] @ SIGtrOM).ravel(order="F")
            tmp = np.zeros((periods, nvobs))
            last = nvobs
            for j in range(nvobs * nexo):
                if irfs[:, j].max() - irfs[:, j].min() > 1e-10:
                    if j >= tmp.shape[1]:
                        tmp = np.hstack([tmp, np.zeros((periods, j + 1 - tmp.shape[1]))])
                    tmp[:, j] = irfs[:, j]
            if tmp.shape[1] != nvobs * nexo:
                raise R.ResultsError("estimation: PosteriorIRF :: the DSGE-VAR responses of the last shock are constant (Dynare "
                                     "stops with a reshape error here)")
            out[k] = tmp.reshape((periods, nvobs, nexo), order="F")
        return out

    # ------------------------------------------------------------------ moments_varendo
    def _moments_varendo(self, est, mc, var_list, B):
        """compute_moments_varendo('posterior', ...): oo_.PosteriorTheoreticalMoments.dsge (draws taken once, at the first
        posterior_analysis call, and shared by all the moments)."""
        from .posterior_moments import posterior_theoretical_moments
        R = _R()
        order = int(self.opt("order", 1) or 1)
        if order != 1:
            if not self.opt_flag("pruning"):
                print("Estimation::compute_moments_varendo: theoretical moments at order>1 require pruning. Skipping computations.")
                return
            if not hasattr(est, "full_order2_rules"):
                raise R.ResultsError("estimation: moments_varendo at order > 1 is supported by pydyn.dynare() only for the "
                                     "nonlinear (particle) estimation")
        self._post_sampler_ok(mc, "moments_varendo")
        if self.opt_flag("one_sided_hp_filter"):
            return                                     # compute_moments_varendo skips the computations
        steps = self.opt("conditional_variance_decomposition", None)
        steps = [] if steps is None else [int(s) for s in np.atleast_1d(steps)]
        params = self._reloaded_draws(est, mc, B)
        if params is None:
            params = self._dynare_subsample(mc, B, mc.draws.shape[2], exact_random=True)
            self._write_posterior_draws(est, params)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                stored_ = est.__dict__.pop("_draw_rules", None)
                res = posterior_theoretical_moments(
                    est, params=params, stored_rules=stored_ if stored_ is not None and len(stored_) == len(params) else None, var_list=list(var_list) if getattr(self, "_est_syms", None) else [], ar=int(self.opt("ar", 5)), steps=steps if order == 1 else [],
                    nodecomposition=self.opt_flag("nodecomposition") or order != 1,
                    contemporaneous_correlation=self.opt_flag("contemporaneous_correlation"),
                    mh_conf_sig=float(self.opt("mh_conf_sig", 0.9)),
                    density=self.opt_flag("estimation.moments_posterior_density.indicator"))     # the *_mc_analysis files use the default kernel
        except (NotImplementedError, ValueError, RuntimeError) as exc:
            raise R.ResultsError(f"estimation: moments_varendo: {exc}") from None
        self.set_oo("PosteriorTheoreticalMoments", R.struct_set(R.rstruct("oo_.PosteriorTheoreticalMoments"), "dsge",
                                                                 self._moments_struct(res)))
        self.display_moment_tables(R.struct_get(self.oo_, "PosteriorTheoreticalMoments.dsge"), res.var_names)

    def _reloaded_draws(self, est, mc, B):
        """The sub-draws an earlier run stored, when the chain was reloaded and not continued (check_posterior_analysis_data.m), else
        None.  Dynare looks at the dates of the files only; pydyn uses them if they are the sub-draws this run would take from the
        same kept draws."""
        if not self.opt_flag("load_mh_file") or int(np.max(np.atleast_1d(self.opt("mh_replic", 0) or 0))) > 0:
            return None
        from .mh_files import stored_posterior_draws
        old = stored_posterior_draws(self, est)
        if old is None:
            return None
        total = mc.draws.shape[1]
        if getattr(mc, "kept_from", None) == int(np.floor(float(self.opt("mh_drop", 0.5)) * total)) and len(old) == B:
            return old
        return old if dynare_bug("reloaded-moments-old-drop", getattr(self.model, "_replicate_dynare_bugs", False), self.model) else None

    def _posterior_draw_rules(self, est, params):
        """The decision rules ``compute_decision_rules`` gives at every draw (column 2 of ``pdraws``): Dynare's ``oo_.dr`` fields
        at the parameters of the draw, as pydyn builds ``oo_.dr`` (the live model, ``oo_`` and ``M_`` are left as they are)."""
        from .perturbation import first_order
        from .steady import steady_state
        m = self.model
        dr0 = self.oo_.get("dr")
        qz = self._qz()
        out = []
        stored = est.__dict__["_draw_rules"] = []           # in draw order (an MH subsample repeats parameter vectors)
        for theta in params:
            cal = est.calibration(np.asarray(theta, float))
            ys, p = steady_state(m, cal["params"])
            sol = first_order(m, ys=ys, params=p, qz_criterium=qz, loglinear=self.opt_flag("loglinear"))
            # dsge_simulated_theoretical_covariance.m & co. read these stored rules (no new solution): the moments use them
            from .posterior_moments import _StoredRules
            stored.append(_StoredRules(sol.as_dr()))
            out.append(self._draw_dr(sol, ys, qz, dr0))
        return out

    def _draw_dr(self, sol, ys, qz, dr0):
        """The struct of :meth:`_posterior_draw_rules` for one solution (``ys``: the steady state in levels; ``dr0``: ``oo_.dr``)."""
        dr = self._make_dr(sol, sol.as_dr(), 1, qz, ys=np.asarray(ys, float))
        if isinstance(dr0, Struct):                   # compute_decision_rules updates the fields of the dr it is given in place
            dr0 = dr0.clone()
            for k in dr:
                dr0[k] = dr[k]
            dr = dr0
        # dynare_estimation_init's set_state_space creates inv_order_var, order_var, restrict_var_list and restrict_columns
        # before the solution fills ys, ghx ...: the order of the fields of a dr that no earlier command created
        head = [k for k in ("inv_order_var", "order_var", "restrict_var_list", "restrict_columns") if k in dr]
        return {**{k: dr[k] for k in head}, **{k: v for k, v in dr.items() if k not in head}}

    def _write_posterior_draws(self, est, params):
        """posterior_analysis.m / select_posterior_draws: ``<fname>/metropolis/<fname>_posterior_draws<k>.mat`` (``pdraws``: one row
        per draw, the parameters and, when the decision rules of all the draws fit in ``MaximumNumberOfMegaBytes``, their decision
        rules; ``estim_params_``), which later commands (get_posterior_covariance, the .mod files' own loops) read."""
        from . import mh_files
        mh_files.write_posterior_draws(self, est, params, self._posterior_draw_rules)

    def _moments_struct(self, res):
        R = _R()
        dsge = R.rstruct("oo_.PosteriorTheoreticalMoments.dsge")
        for fam, tree in res.oo().items():
            tag = f"oo_.PosteriorTheoreticalMoments.dsge.{fam}"
            s = R.rstruct(tag)
            for stat, byvar in tree.items():
                if stat == "Steps":
                    s["Steps"] = R.mat(np.asarray(byvar, float)) if np.size(byvar) != 1 else _F(float(np.ravel(byvar)[0]))
                    continue
                t1 = R.rstruct(f"{tag}.{stat}")
                for a, d2 in byvar.items():
                    t2 = R.rstruct(f"{tag}.{stat}.{a}")
                    for b, val in d2.items():
                        t2[b] = self._moment_value(stat, val, fam.startswith("Conditional"))
                    t1[a] = t2
                s[stat] = t1
            dsge[fam] = s
        return dsge

    @staticmethod
    def _moment_value(stat, val, conditional=False):
        R = _R()
        if isinstance(val, list):                      # correlation: one entry per lag
            return Cell([_PostValue.one(stat, np.asarray(x), False) for x in val], (len(val), 1))
        return _PostValue.one(stat, np.asarray(val), conditional)


class _PostValue:
    @staticmethod
    def one(stat, a, row=False):
        R = _R()
        if a.ndim == 0:
            return _F(float(a))
        if stat == "deciles" and a.ndim == 2:          # (steps, 9) -> Dynare's (9, steps)
            return R.mat(a.T)
        if stat == "density" and a.ndim == 3:          # (steps, grid, 2) -> (grid, 2, steps)
            return R.mat(np.moveaxis(a, 0, 2))
        if a.ndim == 1 and row:                        # conditional decompositions: one value per horizon, as a row
            return R.row(a)
        return R.mat(a) if a.ndim >= 2 else R.col(a)


def StructArray(items, why=None):
    """A 1 x n struct array of the structs ``items`` (a scalar struct for one element, as in Octave)."""
    from .matlab import struct_array
    items = list(items)
    return struct_array((1, len(items)), items, list(items[0].keys()) if items else [])

    def as_mat_array(self, convert):
        """The 1 x n struct array scipy.io.savemat writes (oo_.convergence.geweke(chain) ...); ``convert`` maps a field value."""
        names = list(self.items[0].keys()) if self.items else []
        out = np.empty((1, len(self.items)), dtype=[(n, object) for n in names])
        for k, e in enumerate(self.items):
            for n in names:
                out[0, k][n] = convert(e[n])
        return out


def _dynare_parameter_name(est, name):
    """get_the_name.m: the name a parameter has in the convergence diagnostics."""
    m = est.model
    if name.startswith("stderr "):
        v = name[7:]
        return f"SE_{v}" if v in m.exo_names else f"SE_EOBS_{v}"
    if name.startswith("corr "):
        a, b = [x.strip() for x in name[5:].split(",")]
        return f"CC_{a}_{b}" if a in m.exo_names else f"CC_EOBS_{a}_{b}"
    if name.startswith("skew "):
        return "SKEW_" + name[5:]
    if name.startswith("init "):
        return "INIT_" + name[5:]
    return name


class ConvergenceMixin:
    @staticmethod
    def _rl_names_only(names):
        e = _R().rstruct("oo_.convergence.raftery_lewis")
        e["parameter_names"] = _R().cellstr(names)
        return e

    def _mcmc_diagnostics(self, est, mc):
        """mcmc_diagnostics.m: oo_.convergence.geweke(chain).<parameter> and, with raftery_lewis_diagnostics,
        oo_.convergence.raftery_lewis(chain) (stored only for chains of more than 2000 draws, as in Dynare)."""
        from . import posterior as _post
        R = _R()
        method = self.opt("posterior_sampler_options.posterior_sampling_method", "random_walk_metropolis_hastings")
        if self.opt_flag("nodiagnostic") or method in ("hssmc", "dsmh", "online", "dime_mcmc", "dime"):
            return
        nb, T, npar = mc.draws.shape
        if hasattr(mc, "method") and not hasattr(mc, "particles"):
            # record.InefficiencyFactorsPerBlock of the last <fname>_mh_history_<n>.mat (before the 2000-draws test)
            from . import mh_files
            ifac = _post.inefficiency_factors(mc, float(self.opt("mh_drop", 0.5)))
            mh_files.store_inefficiency_factors(self, est, ifac)
            self.tex_inefficiency_factors(est, ifac)
            self.print_inefficiency_factors([_dynare_parameter_name(est, n) for n in est.names], ifac)
        if method != "slice" and T <= 2000:
            warnings.warn("MCMC convergence diagnostics are not computed because the total number of iterations is not bigger "
                          "than 2000!")
            return
        names = [_dynare_parameter_name(est, n) for n in est.names]
        gi = self.opt("convergence.geweke.geweke_interval", [0.2, 0.5])
        gi = np.atleast_1d(np.asarray(gi, float))
        ts = [int(t) for t in np.atleast_1d(self.opt("convergence.geweke.taper_steps", [4, 8, 15]))]
        drop = float(self.opt("mh_drop", 0.5))
        gw = _post.geweke(mc, tuple(gi), tuple(ts), drop)
        items = []
        first = max(1, int(math.ceil(drop * T)))
        round_ = lambda v: int(math.floor(v + 0.5))                                                     # noqa: E731
        span = (first, first + round_(gi[0] * T * (1 - drop)), first + round_(gi[1] * T * (1 - drop)), T)
        printed_rl = []
        for b in range(nb):
            st = R.rstruct("oo_.convergence.geweke")
            for j, nm in enumerate(names):
                e = R.rstruct(f"oo_.convergence.geweke.{nm}")
                for k, arr in gw["moments"].items():
                    e[k] = _F(float(arr[b, j]))
                e["pooled_mean"] = R.row(gw["pooled_mean"][b, j])
                e["pooled_nse"] = R.row(gw["pooled_nse"][b, j])
                e["prob_chi2_test"] = R.row(gw["prob_chi2_test"][b, j])
                st[nm] = e
            items.append(st)
            table = np.column_stack([gw["moments"]["posteriormean"][b], gw["moments"]["posteriorstd"][b], gw["prob_chi2_test"][b]])
            self.tex_geweke(est, table, T, gi, ts, drop, b + 1)
            printed_rl.append(table)
        conv = R.rstruct("oo_.convergence")
        conv["geweke"] = StructArray(items, "oo_.convergence.geweke is a struct array")
        if self.opt_flag("convergence.rafterylewis.indicator"):
            qrs = self.opt("convergence.rafterylewis.qrs", [0.025, 0.005, 0.95])
            per_file = int(np.ceil(float(self.opt("MaxNumberOfBytes", 1e8)) / (npar + 2) / 8))
            last = None
            if T > per_file and dynare_bug("raftery-lewis-last-file", getattr(self.model, "_replicate_dynare_bugs", False), self.model):
                last = (T - 1) % per_file + 1                  # mcmc_diagnostics.m: x2 of the last file it loaded
            rl = _post.raftery_lewis_diagnostics(mc, qrs, last=last)
            ritems = []
            for b in range(nb):
                r = rl[b]
                e = R.rstruct("oo_.convergence.raftery_lewis")
                for k in ("M_burn", "N_prec", "k_thin", "k_ind", "I_stat", "N_total"):
                    e[k] = R.col(r[k])
                e["N_min"] = _F(float(r["N_min"]))
                e["parameter_names"] = R.cellstr(names)
                ritems.append(e)
                self.tex_raftery_lewis(est, r, qrs, b + 1)
                self.print_geweke(names, printed_rl[b], b + 1, ts, *span)
                self.print_raftery_lewis(names, r, qrs, b + 1)
            conv["raftery_lewis"] = StructArray(ritems, "oo_.convergence.raftery_lewis is a struct array")
        if "raftery_lewis" not in conv:
            for b in range(nb):
                self.print_geweke(names, printed_rl[b], b + 1, ts, *span)
            # mcmc_diagnostics.m sets oo_.convergence.raftery_lewis(block).parameter_names whatever the indicator says
            conv["raftery_lewis"] = StructArray([self._rl_names_only(names) for _ in range(nb)],
                                                "oo_.convergence.raftery_lewis is a struct array")
        self.set_oo("convergence", conv)
        if nb > 1:
            if not self.quiet:
                _ml._emit("Univariate convergence diagnostic, Brooks and Gelman (1998):\n\n")
            self.fig_brooks_gelman(est, mc, names)


class DiscretionaryMixin:
    def st_discretionary_policy(self, st):
        """discretionary_policy.m: M_.instr_id, stoch_simul at order 1 with the rules of discretionary_policy_1
        (oo_.dr has order_var, inv_order_var, ys, ghu, ghx), oo_.steady_state = oo_.dr.ys and
        oo_.planner_objective_value (evaluate_planner_objective)."""
        R = _R()
        m = self.model
        m._exec_statement(st)
        self._refresh_options(st)
        self.set_options("discretionary_policy", np.bool_(True))        # written by the preprocessor, never reset
        self.pull()
        if self.opt_flag("loglinear"):
            raise R.ResultsError("discretionary_policy is not compatible with `loglinear` option set to 1")
        from .optimal_policy import _instrument_names
        try:
            names = _instrument_names(m)
        except Exception as exc:
            raise R.ResultsError(f"discretionary_policy: {exc}") from None
        instr_nbr = m.n_endo - m.jac_dims[0]
        if instr_nbr == 0:
            raise R.ResultsError("discretionary_policy:: There are no available instruments, because the model has as many "
                                 "equations as variables.")
        if len(names) != instr_nbr:
            raise R.ResultsError("discretionary_policy:: There are " + ("fewer" if len(names) < instr_nbr else "more")
                                 + " declared instruments than omitted equations.")
        if any(v not in m._ie for v in names):
            raise R.ResultsError("discretionary_policy:: instrument " + next(v for v in names if v not in m._ie) + " not found")
        self.set_M("instr_id", R.col([m._ie[v] + 1 for v in names]))
        order0 = self.opt_raw("order")
        self.set_options("order", np.float64(1))
        try:
            self.stoch_simul_run(list(st.get("symbol_list") or []))
            if "ys" in self.oo_["dr"]:
                self.set_oo("steady_state", R.col(farr(self.oo_["dr"]["ys"])))
            self.st_evaluate_planner_objective({**st, "options": {}})
        finally:
            if order0 is not None:
                self.set_options("order", order0)

    def _discretionary_solution(self, qz):
        """discretionary_policy_1.m at the live calibration: (sol, dr) for stoch_simul_run."""
        from .optimal_policy import discretionary_policy, OptimalPolicyError
        R = _R()
        try:
            res = discretionary_policy(self.model, qz_criterium=qz, tol=self.opt("discretionary_tol", None),
                                       maxit=self.opt("dp.maxit", None), welfare=False)
        except OptimalPolicyError:
            raise
        except (NotImplementedError, ValueError) as exc:
            raise R.ResultsError(f"stoch_simul: {exc}") from None
        return res

    def _discretionary_dr(self, res):
        """oo_.dr as discretionary_policy_1 leaves it."""
        R = _R()
        dr = res.dr
        n = self.model.n_endo
        order_var = np.asarray(dr["order_var"], int)
        inv = np.empty(n, int)
        inv[order_var] = np.arange(n)
        D = R.rstruct("oo_.dr")
        D["order_var"] = R.col(order_var + 1)
        D["inv_order_var"] = R.row(inv + 1)
        D["ys"] = R.col(np.asarray(dr["ys"], float))
        D["ghu"] = R.mat(np.asarray(dr["ghu"], float))
        D["ghx"] = R.mat(np.asarray(dr["ghx"], float))
        return D


class ModeCheckMixin:
    def _mode_check(self, est, theta):
        """``mode_check.m`` (called by dynare_estimation_1.m when ``mode_check`` is set): writes
        ``<dname>/graphs/<fname>_check_plot_data.mat`` (``mcheck.cross.<name> = [z, log posterior, log-lik kernel]``,
        ``mcheck.emode.<name>`` = the mode, whatever ``nograph``) and draws the check plots."""
        from . import posterior as _post
        o = est.options
        theta = np.asarray(theta, float)
        nolik = self.opt_flag("mode_check.nolik")
        ll = float(o["mode_check_neighbourhood_size"])
        sym = bool(o["mode_check_symmetric_plots"]) and not np.isinf(ll)
        npts = o["mode_check_number_of_points"]
        data = _post.mode_check(est, theta, ll, sym, npts, as_dynare=True)
        cross, emode, items = {}, {}, []
        for k, name in enumerate(est.names):
            nam = _dynare_parameter_name(est, name)
            y = data[name]
            cross[nam] = y[:, :2] if nolik else y
            emode[nam] = float(theta[k])
            _, bl, bu = _post.mode_check_grid(theta[k], est.lb[k], est.ub[k], est.prior.p2[k], ll, sym, npts,
                                              o["huge_number"], True)
            bound = est.lb[k] if bl else (est.ub[k] if bu else None)
            items.append((nam, y[:, 0], y[:, 1:2] if nolik else y[:, 1:3], bl, bu, bound))
        self.gfx.write_mat(f"{self.name}/graphs/{self.name}_check_plot_data.mat",
                           {"mcheck": {"cross": cross, "emode": emode}})
        self.fig_mode_check(items, nolik, emode)


def _g16(x):
    """fprintf's ``%.16g`` as Octave prints it (NaN, Inf, -Inf for the non-finite values)."""
    x = float(x)
    if x != x:
        return "NaN"
    if x in (float("inf"), float("-inf")):
        return "Inf" if x > 0 else "-Inf"
    return f"{x:.16g}"


class ModelComparisonMixin:
    """``model_comparison`` (matlab/estimation/model_comparison.m): posterior probabilities of estimated models from their log
    marginal data densities (``oo_`` of this run, and ``<model>/Output/<model>_results.mat`` of the others)."""

    def st_model_comparison(self, st):
        from scipy.io import loadmat
        from .moments import _dyntable
        R = _R()
        self._refresh_options(st)
        self.pull()
        entries = st.get("filename_list") or []
        if isinstance(entries, dict):
            entries = [entries]
        if not entries:
            raise R.ResultsError("model_comparison: no model is listed")
        kind = (st.get("options") or {}).get("mc_marginal_density")
        if kind is not None:
            self.set_options("mc_marginal_density", str(kind))          # stays in options_ for a later model_comparison
        kind = str(self.options_.get("mc_marginal_density", "laplace"))
        if kind.lower() == "laplace":
            kind, title = "LaplaceApproximation", "Model Comparison (based on Laplace approximation)"
        elif kind.lower() == "modifiedharmonicmean":
            kind, title = "ModifiedHarmonicMean", "Model Comparison (based on Modified Harmonic Mean Estimator)"
        else:
            raise R.ResultsError(f"model_comparison: marginal_density={kind} is neither laplace nor modifiedharmonicmean")

        def short(name):
            name = name[:-4] if name.endswith((".mod", ".dyn")) else name
            return name.replace("\\", "/").rsplit("/", 1)[-1]

        names = [str(e["name"]) for e in entries]
        prior = np.array([float(e["prior"]) for e in entries])
        if abs(prior.sum() - 1) > 1e-6:
            if not np.all(prior == 1):
                self.warnings.append("model_comparison:: The user supplied prior distribution over models is improper; it is rescaled")
            prior = prior / prior.sum()
        base = self.model.json_dir.parents[2]
        value = np.zeros(len(names))
        for i, name in enumerate(names):
            if short(name) == self.name:
                oo = self.oo_
            else:
                if name.endswith((".mod", ".dyn")):     # Dynare builds '<m>/Output<m>_results.mat' here, without a separator
                    path = base / name[:-4] / f"Output{name[:-4]}_results.mat"
                else:
                    path = base / name / "Output" / f"{name}_results.mat"
                if not path.is_file():
                    msg = f"Unable to find file '{path.relative_to(base).as_posix()}'"
                    raise R.ResultsError(f"model_comparison: {msg}: run the estimation of {name} first", matlab_message=msg)
                oo = R.mat_value(loadmat(str(path), squeeze_me=False, chars_as_strings=True, struct_as_record=True)["oo_"])
            md = oo.get("MarginalDensity")
            if not isinstance(md, Struct) or kind not in md:
                # Dynare prints why and returns: no oo_.Model_Comparison, the run goes on
                what = "the Laplace approximation" if kind == "LaplaceApproximation" else "the modified harmonic mean estimate"
                self.warnings.append("MODEL_COMPARISON: Model comparison is a Bayesian approach and does not support models "
                                     "estimated with ML" if "mle_mode" in oo else
                                     f"MODEL_COMPARISON: I can't find {what} associated to model {name}")
                return
            value[i] = float(np.asarray(farr(md[kind]), float).ravel()[0])
        with np.errstate(all="ignore"):
            lmpd = np.log(prior) + value
            elmpd = np.exp(lmpd - np.max(lmpd))
            rows = [prior, value, np.exp(lmpd - lmpd[0]), elmpd / np.sum(elmpd)]
        fields = ["Prior", "Log_Marginal_Density", "Bayes_Ratio", "Posterior_Model_Probability"]
        labels = ["Priors", "Log Marginal Density", "Bayes Ratio", "Posterior Model Probability"]
        shorts = [short(n) for n in names]
        for i, nm in enumerate(shorts):
            for j, field in enumerate(fields):
                self.set_oo(f"Model_Comparison.{nm}.{field}", _F(float(rows[j][i])))
        if not self.opt_flag("noprint"):
            print(_dyntable(title, ["Model"] + shorts, labels, np.array(rows), 0, 15, 6))
        if self.opt_flag("TeX"):
            self.dyn_latex_table(title, f"model_comparison{kind}", ["Model"] + [n.replace("_", "\\_") for n in shorts],
                                 [lab.replace(" ", "\\ ") for lab in labels], np.array(rows), 0, 16, 6,
                                 caller="model_comparison")


class FileOutputMixin:
    def fn_save_params_and_steady_state(self, args, nargout):
        """``save_params_and_steady_state(filename)``: the file of ``name value`` lines (parameters, endogenous variables,
        exogenous variables and deterministic exogenous variables, ``%.16g``), written in the .mod file's folder."""
        import re
        from .matlab import MatlabError, Unsupported, farr
        if nargout > 0:
            raise MatlabError("Invalid call to save_params_and_steady_state")
        if len(args) != 1 or not isinstance(args[0], str):
            raise Unsupported("save_params_and_steady_state with a computed (non-char) file name", "file")
        self._save_pss(args[0])
        return []

    def st_save_params_and_steady_state(self, st):
        name = st.get("filename")
        if not isinstance(name, str):
            raise _R().ResultsError("save_params_and_steady_state: the statement carries no file name")
        self._save_pss(name)

    def _save_pss(self, name):
        import re
        from .matlab import Unsupported, farr
        R = _R()
        if not re.fullmatch(r"[A-Za-z0-9_][\w.-]*", name) or ".." in name:
            raise Unsupported(f"save_params_and_steady_state: {name!r} is not a plain file name in the .mod file's folder", "file")
        self.pull()
        M, oo = self.M_, self.oo_
        lines = []

        def block(names, values, what):
            names = [str(s) for s in names.items] if hasattr(names, "items") else []
            vals = np.atleast_1d(np.asarray(farr(values), float)).ravel(order="F") if values is not None else np.zeros(0)
            if len(vals) < len(names):
                raise R.ResultsError(f"save_params_and_steady_state: oo_.{what} has {len(vals)} values for {len(names)} names")
            lines.extend(f"{n} {_g16(v)}" for n, v in zip(names, vals))
        block(M["param_names"], M["params"], "params")
        block(M["endo_names"], oo.get("steady_state"), "steady_state")
        block(M["exo_names"], oo.get("exo_steady_state"), "exo_steady_state")
        det = M.get("exo_det_names")
        if det is not None and hasattr(det, "items") and len(det.items):
            block(det, oo.get("exo_det_steady_state"), "exo_det_steady_state")
        # Dynare overwrites the file the statement names, and so does pydyn, a file it did not write included (a second run of a
        # package that ships its results); not through a link, and never a program or model source
        path, ledger = self.gfx.root / name, self.gfx.ledger
        if ledger is not None and not ledger.may_write(path):
            if path.is_symlink() or not path.is_file() or path.suffix.lower() in (".mod", ".dyn", ".inc", ".m", ".py", ".jl"):
                raise Unsupported(f"save_params_and_steady_state: {name} is a program, a model source, a link or a folder; "
                                  "it is not replaced", "file")
            warnings.warn(f"save_params_and_steady_state: replaces {path}, which pydyn.dynare() did not write (as Dynare does)",
                          stacklevel=2)
        path.write_text("\n".join(lines) + "\n")
        if ledger is not None:
            ledger.record(path)


class EstimationChecksMixin:
    def _particle_initial_checks(self, est, fail):
        """The checks of ``initial_estimation_checks.m`` on the measurement errors at order > 1.  Dynare's filters all weigh particles or
        sigma points with the density of the measurement errors; of pydyn's corrected ones ``nlkf`` does not and can do without them."""
        filt = est.particle.filter_algorithm
        if filt == "enkf":                                       # not in Dynare
            return
        Q, H = est.covariances(np.asarray(est.x0, float))
        n = int(np.count_nonzero(np.diag(H) > 0))
        if n < len(est.varobs) and (filt != "nlkf" or getattr(self.model, "_replicate_dynare_bugs", False)):
            msg = "initial_estimation_checks:: particle filtering requires " + (
                "as many measurement errors as observed variables" if np.any(H != 0) else "measurement error on the observables")
            raise _R().ResultsError(f"estimation: {msg}. Without them the likelihood is not defined for filter_algorithm={filt}; in pydyn's "
                                    "default mode filter_algorithm=nlkf and the ensemble filter (options_.particle.enkf = true) do without",
                                    matlab_message=msg)
        from .estimation import _Rejected
        try:
            est._check_covariances(Q, H)
        except _Rejected as exc:
            if exc.code in (44, 72):
                fail("initial_estimation_checks:: the measurement error matrix must be positive definite")

    def _initial_estimation_checks(self, est):
        """The errors of ``initial_estimation_checks.m`` that depend on the data, the shocks and the options: the numbers of
        observed variables against shocks (and measurement errors), the stochastic-singularity checks on the first period,
        ``mh_drop``, ``mh_nblocks`` and a prior that is -Inf at the initial values.  Dynare's messages are the errors'
        MATLAB messages."""
        R = _R()

        def fail(msg):
            raise R.ResultsError(f"estimation: {msg}", matlab_message=msg)
        o = est.options
        x0 = np.asarray(est.x0, float)
        if np.any(np.asarray(est.prior.shape) > 0):      # check_prior_bounds.m (dynare_estimation_init.m)
            out = [i for i in range(len(x0)) if x0[i] < est.lb[i] or x0[i] > est.ub[i]]
            if out:
                nms = [_dynare_parameter_name(est, est.names[i]) for i in out]
                msg = f"Initial value(s) of {', '.join(nms)} are outside parameter bounds.\nPotentially, you should set"
                cc, sk = any("CC_" in n for n in nms), any("SKEW_" in n for n in nms)
                if cc:
                    msg += "\n- correlations to be within theoretical bound of [-1;1]"
                if sk:
                    msg += ("\n- skewness coefficients to be within theoretical bound of [-0.9953;0.9953] of the skew normal "
                            "distribution")
                msg += "\n- prior_trunc = 0\n" if (cc or sk) else " prior_trunc = 0. "
                fail(msg + "If you used the mode_file-option, check whether your mode-file is consistent with the priors.")
            zero_ig = [i for i in range(len(x0)) if est.prior.shape[i] == 4 and x0[i] == 0]
            if zero_ig:
                nms = ", ".join(_dynare_parameter_name(est, est.names[i]) for i in zero_ig)
                fail(f"Initial value(s) of {nms} is zero. This is not allowed when using an inverse gamma prior.\n")
        self._estimation_init_steady_state(est)
        if int(o.get("order", 1) or 1) > 1:
            return self._particle_initial_checks(est, fail)
        data = np.asarray(est.data, float)
        valid = ~np.isnan(data)
        per_period = valid.sum(axis=1)
        max_non_missing = int(per_period[1:].max()) if per_period.size > 1 else 0
        init_non_missing = int(per_period[0]) if per_period.size else 0
        cal = est.calibration(est.x0)
        Sigma = np.atleast_2d(np.asarray(cal["Sigma_e"], float))
        H = cal.get("H")
        H = np.zeros((0, 0)) if H is None else np.atleast_2d(np.asarray(H, float))
        nvarobs = len(self.model.varobs)
        rows = set(np.flatnonzero(np.any(H != 0, axis=1)).tolist()) if H.size else set()
        for n in est.names:
            if n.startswith("stderr ") and n[7:] not in self.model.exo_names and n[7:] in self.model.varobs:
                rows.add(self.model.varobs.index(n[7:]))
        non_zero_me = len(rows)
        n_exo = len(self.model.exo_names)
        n_shocks = int(np.count_nonzero(np.diag(Sigma)))
        first_ok = bool(self.opt_flag("no_init_estimation_check_first_obs"))
        if max_non_missing > n_exo + non_zero_me:
            fail("initial_estimation_checks:: Estimation can't take place because there are less declared shocks than "
                 "observed variables!")
        if init_non_missing > n_exo + non_zero_me and not first_ok:
            fail("initial_estimation_checks:: Estimation can't take place because there are less declared shocks than "
                 "observed variables in first period!")
        if not self.opt_flag("heteroskedastic_filter"):
            if max_non_missing > n_shocks + non_zero_me:
                fail("initial_estimation_checks:: Estimation can't take place because too many shocks have been calibrated "
                     "with a zero variance!")
        if init_non_missing > n_shocks + non_zero_me and not first_ok:
            fail("initial_estimation_checks:: Estimation can't take place because too many shocks have been calibrated "
                 "with a zero variance in first period!")
        bayesian = bool(np.any(np.asarray(est.prior.shape) > 0))
        if bayesian and float(self.opt("mh_replic", 0) or 0) > 0 and int(self.opt("mh_nblck", 2) or 0) < 1:
            fail("initial_estimation_checks:: Bayesian estimation cannot be conducted with mh_nblocks=0.")
        drop = float(self.opt("mh_drop", 0.5))
        if drop < 0 or drop >= 1:
            fail("initial_estimation_checks:: mh_drop must be in [0,1).")
        if bayesian and not np.isfinite(est.log_prior(np.asarray(est.x0, float))):
            fail("The initial value of the prior is -Inf")
        self._initial_likelihood_check(est, fail)

    def _initial_likelihood_check(self, est, fail):
        """initial_estimation_checks.m, "Evaluate the likelihood" (lines 222-273): at the initial values (the mode file's, when
        given), with ``use_univariate_filters_if_singularity_is_detected`` switched off.  A singular forecast-error covariance
        (info 50) and the particle filter's 201/202 stop the run with Dynare's messages, a NaN value too; any other failure
        (info > 0) is ``print_info(info, options_.noprint)`` at order 1: Dynare's message (pydyn.dynare_errors) stops the run
        unless ``noprint``.  The value is kept for ``debug``."""
        from .dynare_errors import get_error_message
        from .estimation import EstimationError
        self._init_check_fval = None
        est._dynare_start_check = None
        o = est.options
        order = int(getattr(est, "order", o.get("order", 1)) or 1)
        if str(o.get("mode_compute")) == "11" and order != 1:
            return                                # Dynare: info = 0, fval = 0 (no evaluation)
        mode_file = o.get("mode_file")
        key = "use_univariate_filters_if_singularity_is_detected"
        old = o[key]
        o[key] = False
        try:
            theta0 = est.mode_file_start(mode_file) if mode_file else est.x0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fval, code, _pen = est.objective(np.asarray(theta0, float))
            vec = tuple(getattr(est, "last_info_vector", (code,)) or (code,))
            info = vec if vec and int(vec[0]) == int(code) else (code,)
        except np.linalg.LinAlgError:
            return
        except (EstimationError, ValueError, NotImplementedError) as exc:
            # a setting that the likelihood refuses, not a failed point: with no optimiser and no chain nothing else would say it
            if str(o.get("mode_compute")) == "0" and not np.any(np.atleast_1d(self.opt("mh_replic", 0) or 0)):
                fail(str(exc))
            return
        except Exception:                         # noqa: BLE001 - not a Dynare info code: the optimiser reports it
            return
        finally:
            o[key] = old
        if code == 50:
            print("\ninitial_estimation_checks:: The forecast error variance in the multivariate Kalman filter became singular.\n"
                  "initial_estimation_checks:: This is often a sign of stochastic singularity, but can also sometimes happen by chance\n"
                  "initial_estimation_checks:: for a particular combination of parameters and data realizations.\n"
                  "initial_estimation_checks:: If you think the latter is the case, you should try with different initial values for "
                  "the estimated parameters.")
            fail("initial_estimation_checks:: The forecast error variance in the multivariate Kalman filter became singular.")
        if code in (201, 202):
            fail(f"initial_estimation_checks:: {get_error_message(info, self._error_options())}.")
        if isinstance(fval, float) and np.isnan(fval):
            fail("The initial value of the likelihood is NaN")
        if code > 0 and order > 1:
            # initial_estimation_checks.m (lines 263-267): the first-order eigenvalues of check() at M_ as it stands; a unit root
            # stops the run (the nonlinear filter's initialisation cannot use it); any other failure is not reported
            if self._unit_root_at_check(est):
                fail("Your model has at least one unit root and you are using a nonlinear filter. Please set "
                     "nonlinear_filter_initialization=3.")
        elif code > 0:
            print("Error in computing likelihood for initial parameter values")
            if not self.opt_flag("noprint"):
                fail(get_error_message(info, self._error_options(), list(est.model.param_names)))
        self._init_check_fval = float(fval)
        # Dynare evaluates the objective at the start only here: Estimation.mode then makes no evaluation of its own before the
        # optimiser (an extra call moves the persistent state of lyapunov=fixed_point and the like)
        est._dynare_start_check = {"x": np.array(theta0, float), "code": int(code)}

    def _unit_root_at_check(self, est):
        """``eigenvalues_ = check(M_, options_, oo_)`` and ``any(abs(1-abs(eigenvalues_)) < abs(options_.qz_criterium-1))``."""
        eig, _, _ = self.compute_check()
        q = est.options.get("qz_criterium")
        q = self._qz() if q is None else float(q)
        e = np.asarray(eig)
        e = e[np.isfinite(e)]
        return bool(np.any(np.abs(1.0 - np.abs(e)) < abs(q - 1.0)))

    def _error_options(self):
        """What get_error_message reads of options_ (``linear``, ``qz_zero_threshold``)."""
        q = self.opt("qz_zero_threshold", None)
        return {"linear": float(self.opt_flag("linear")), "qz_zero_threshold": 1e-6 if q is None else q}
