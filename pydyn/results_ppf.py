# This file is part of pydyn.
#
# It follows matlab/estimation/execute_prior_posterior_function.m, matlab/set_all_parameters.m and matlab/@dprior/draws.m
# of Dynare 7.2 (Copyright (C) 2013-2025 Dynare Team, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``prior_function(function=...)`` and ``posterior_function(function=..., sampling_draws=...)`` of :func:`pydyn.dynare`.

Dynare calls the user's m-file ``function output_cell = f(xparam1, M_, options_, oo_, estim_params_, bayestopt_, dataset_,
dataset_info)`` on draws of the prior (``@dprior/draws.m``: one ``draw.m`` per draw) or of the posterior
(``get_posterior_subsample.m``: random draws from the Metropolis-Hastings chains, from the shared uniform stream), after a
``set_all_parameters`` of the draw on a local copy of ``M_``, and stores the rows of the returned cells in
``oo_.prior_function_results`` / ``oo_.posterior_function_results`` (draws x columns).  ``M_``, ``options_`` and the
other globals are not changed.  The m-file is run by pydyn's MATLAB interpreter: ``set_all_parameters(xparam1, estim_params_,
M_)`` and ``evaluate_steady_state`` with that local ``M_`` are provided.

Prior draws of the gamma, beta, inverse gamma and Weibull priors come from a numpy generator: Octave's ``gamrnd`` and
``betarnd`` use ``randg``, which Dynare does not seed (the same limit as everywhere else in pydyn, see
:mod:`pydyn.samplers`); uniform and normal priors replay Octave's streams."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .matlab import Cell, Struct, Unsupported, farr, _F
from .model import with_skewness


def _R():
    from . import results
    return results


class PriorPosteriorFunctionMixin:
    # ------------------------------------------------------------------------------------------ the statements
    def st_prior_posterior_function(self, st):
        R = _R()
        kind = st.get("type")
        opts = dict(st.get("options") or {})
        allowed = {"function", "sampling_draws"}
        extra = sorted(set(opts) - allowed)
        if extra:
            raise R.ResultsError(f"{kind}_function: pydyn does not act on the option(s) {', '.join(extra)}")
        fname = opts.get("function")
        if not isinstance(fname, str):
            raise R.ResultsError(f"{kind}_function: the function option is missing")
        self.write_options(opts)                       # the driver's options_.function and options_.sampling_draws
        if kind not in ("prior", "posterior"):
            raise R.ResultsError(f"EXECUTE_POSTERIOR_FUNCTION: Unknown type! ({kind})")
        self._execute_prior_posterior_function(fname, kind)

    def _execute_prior_posterior_function(self, posterior_function_name, kind):
        """oo_ = execute_prior_posterior_function(name, M_, options_, oo_, estim_params_, bayestopt_, dataset_, dataset_info, type)"""
        import os
        R = _R()
        base, ext = os.path.splitext(posterior_function_name)
        ext = ext or ".m"
        if ext != ".m":
            raise R.ResultsError("The Posterior Function is not an m-file.")
        if base not in self.I.dir_files():
            raise R.ResultsError(f"The Posterior Function {base}{ext} was not found. Check the spelling.")
        n_draws = int(float(self.opt("sampling_draws", 500)))
        M_, options_, oo_ = self.M_, self.options_, self.oo_
        g = self.I.globals
        if kind == "posterior":
            mc, est = self._ppf_chains()
            from . import mh_files
            # CutSample.m reads Metropolis-Hastings files: after hssmc and dsmh Dynare stops (hssmc-posterior-function-stops)
            if est.options["posterior_sampling_method"] != "dime_mcmc" and not hasattr(mc, "log_marginal_density"):
                mh_files.cut_sample(self, est, float(self.opt("mh_drop", 0.5)))
            B, too_many = self._ppf_subdraws(mc, n_draws)
            if too_many:
                raise R.ResultsError("EXECUTE_POSTERIOR_FUNCTION: The draws could not be initialized")
            n_draws = B
            parameter_mat = self._dynare_subsample(mc, n_draws, mc.draws.shape[2], exact_random=True).T
            options_ = R.struct_set(options_, "sub_draws", np.float64(n_draws))      # local to the function in Dynare
        else:
            est = self._ppf_estimation()
            if est is None:
                raise R.ResultsError("EXECUTE_POSTERIOR_FUNCTION: The prior distributions are not properly set up.")
            if (self.model.json_dir.parents[1].parent / f"{self.model.json_dir.parents[1].name}_prior_restrictions.m").is_file():
                self.warnings.append("prior_function currently does not support endogenous prior restrictions. They will be "
                                     "ignored. Consider using a posterior_function with nobs=1.")
            parameter_mat = self._ppf_prior_draws(est, n_draws)
        if parameter_mat.shape[0] != len(est.names):
            raise R.ResultsError("EXECUTE_POSTERIOR_FUNCTION: the draws do not have one row per estimated parameter")
        args = [None, M_, options_, oo_, g["estim_params_"], g["bayestopt_"], self._dynare_object("dataset_"),
                self._dynare_object("dataset_info")]
        sc = self.I.base
        fn = lambda x, Mx: self.I.call(base, [R.col(x), Mx] + args[2:], 1, sc)       # noqa: E731
        try:
            first = fn(parameter_mat[:, 0], M_) if n_draws else None
        except Exception:
            self.warnings.append("EXECUTE_POSTERIOR_FUNCTION: Execution of prior/posterior function led to an error. "
                                 "Execution cancelled.")
            raise
        if first is None:
            ncol, rows = 0, []
        else:
            junk = first[0]
            if not isinstance(junk, Cell):
                raise R.ResultsError("EXECUTE_POSTERIOR_FUNCTION: the function must return a cell array")
            ncol = junk.shape[1]
            rows = []
        M_loc = M_
        for i in range(n_draws):
            M_loc = self._set_all_parameters(parameter_mat[:, i], est, M_loc)
            out = fn(parameter_mat[:, i], M_loc)[0]
            if not isinstance(out, Cell) or out.shape[0] != 1 or out.shape[1] > ncol:
                raise R.ResultsError("EXECUTE_POSTERIOR_FUNCTION: the function returned a cell array of another shape")
            rows.append(list(out.items) + [np.zeros((0, 0))] * (ncol - out.shape[1]))
        # a cell of n_draws x ncol, column-major
        items = [rows[i][j] for j in range(ncol) for i in range(n_draws)]
        self.set_oo(f"{kind}_function_results", Cell(items, (n_draws, ncol)))
        self.pull()                                     # the live model again (the function may have run the steady state)

    def _dynare_object(self, name):
        from .results_mi import DynareObject
        return DynareObject(name, "pydyn does not build Dynare's " + name + " for user functions of the prior/posterior "
                                  "function; it can only be passed on")

    def _ppf_chains(self):
        R = _R()
        ctx = getattr(self, "_est_ctx", None)
        if ctx is None:
            raise R.ResultsError("posterior_function: no estimation has been run")
        mc = ctx.get("mc")
        if mc is None:                              # get_posterior_subsample.m reads the files of <M_.dname>/metropolis
            from . import mh_files
            try:
                mc = mh_files.load_chains_from_files(self, ctx["est"])
            except mh_files.MHError as exc:
                raise R.ResultsError(f"posterior_function: no Metropolis-Hastings chains: {exc}") from None
            mc.final_rng = self.rng
        if getattr(mc, "online", None) is not None:
            # execute_prior_posterior_function.m runs CutSample for every sampler but dime_mcmc: there are no mh files
            raise R.ResultsError("posterior_function: Dynare 7.2 stops here: CutSample.m reads the Metropolis-Hastings files, "
                                 "which the online sampler does not write",
                                 matlab_message="Estimation::load_mh_file: I cannot find any mh-history file in "
                                                f"{self.name}/metropolis!")
        if getattr(mc, "final_rng", None) is None:
            raise R.ResultsError("posterior_function draws random numbers from the state the posterior sampler leaves; "
                                 "pydyn reproduces it only for the Metropolis-Hastings-type samplers")
        return mc, ctx["est"]

    def _ppf_subdraws(self, mc, n_draws):
        """set_number_of_subdraws.m with options_.sub_draws = n_draws: ``(sub_draws, error_flag)``."""
        nb, total = mc.draws.shape[0], mc.draws.shape[1]
        if hasattr(mc, "log_marginal_density"):     # SMC: all the particles, drawn with replacement
            return n_draws, False
        per_chain = total - int(np.floor(float(self.opt("mh_drop", 0.5)) * total))
        return n_draws, n_draws > per_chain * nb * nb

    def _ppf_estimation(self):
        """The estimated parameters' priors (``set_prior`` when bayestopt_ is empty): the last estimation's, else built from
        the estimated_params block."""
        ctx = getattr(self, "_est_ctx", None)
        if ctx and ctx.get("est") is not None:
            return ctx["est"]
        from .estimation import Estimation
        import warnings
        if not self.model.estimated_entries():
            return None
        self.pull()
        self._estimation_order({}, "estimation")          # dynare_estimation_init: estimation works at order 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # only the priors and the estimated parameters' layout are used: a placeholder sample stands in for the data
            # that the (later) estimation statement reads
            dummy = {v: np.ones(10) for v in self.model.varobs}
            try:
                return Estimation(self.model, data=dummy)
            except Exception as exc:               # noqa: BLE001 - the model cannot be set up for estimation
                raise _R().ResultsError(f"prior_function: the estimated parameters cannot be set up ({exc})") from None

    def _ppf_prior_draws(self, est, n):
        """``dprior(bayestopt_, options_.prior_trunc).draws(n)`` (Octave: one ``draw`` per draw), n columns."""
        from .samplers import prior_draw
        pr = est.prior
        lb, ub = pr.bounds(float(self.opt("prior_trunc", 0) or 0))
        gen = np.random.default_rng(0)
        cols = [prior_draw(pr, lb, ub, self.rng, gen) for _ in range(n)]
        return np.column_stack(cols) if cols else np.zeros((len(pr), 0))

    # ------------------------------------------------------------------------------------------ set_all_parameters
    def _set_all_parameters(self, xparam1, est, M_):
        """``M_ = set_all_parameters(xparam1, estim_params_, M_)`` on a copy of the struct (``set_all_parameters.m``)."""
        R = _R()
        g = est._groups
        x = np.asarray(xparam1, float).ravel()
        if x.size != len(est.names):
            raise Unsupported("set_all_parameters: xparam1 does not have one element per estimated parameter", "function")
        nvx, nvn, ncx, ncn = len(g["vx"]), len(g["vn"]), len(g["cx"]), len(g["cn"])
        out = M_.clone()
        if nvx or ncx:
            Sigma_e = np.array(farr(M_["Sigma_e"]), float)
            Corr = np.array(farr(M_["Correlation_matrix"]), float)
        H = np.array(farr(M_["H"]), float)
        CME = np.array(farr(M_["Correlation_matrix_ME"]), float)
        if (nvn or ncn) and (H.ndim < 2 or H.shape[0] != len(est.varobs)):
            nobs = len(est.varobs)       # M_.H is the scalar 0 without measurement errors: H(k,k) = ... grows it
            H = np.zeros((nobs, nobs)) if H.size == 1 and float(H.ravel()[0]) == 0 else H
            if CME.size == 1:
                CME = np.eye(nobs) * float(CME.ravel()[0]) if float(CME.ravel()[0]) == 1 else CME
        for i, (_, k, _) in enumerate(g["vx"]):
            Sigma_e[k, k] = x[i] ** 2
        o = nvx
        for i, (_, k, _) in enumerate(g["vn"]):
            H[k, k] = x[o + i] ** 2
        o += nvn
        for i, (_, (k1, k2), _) in enumerate(g["cx"]):
            Corr[k1, k2] = Corr[k2, k1] = x[o + i]
        o += ncx
        for i, (_, (k1, k2), _) in enumerate(g["cn"]):
            CME[k1, k2] = CME[k2, k1] = x[o + i]
        o += ncn
        if g["sx"]:
            table = np.array(farr(M_["Skew_e"]), float).reshape(-1, 4)
            for i, (_, k, _) in enumerate(g["sx"]):
                table = with_skewness(table, (k + 1, k + 1, k + 1), float(x[o + i]))
            out["Skew_e"] = table
            o += len(g["sx"])
        if g["p"]:
            p = np.array(farr(M_["params"]), float).ravel(order="F")
            for i, (_, k, _) in enumerate(g["p"]):
                p[k] = x[o + i]
            out["params"] = R.col(p)
        if nvx or ncx:
            sd = np.sqrt(np.diag(Sigma_e))
            Q = np.diag(sd) @ Corr @ np.diag(sd)
            for k1, k2 in est._calibrated_cov:
                Q[k1, k2] = Q[k2, k1] = est._Sigma_e0[k1, k2]
            out["Sigma_e"] = R.mat(Q)
            out["Correlation_matrix"] = R.mat(Corr)
        if nvn or ncn:
            sd = np.sqrt(np.diag(H))
            Hm = np.diag(sd) @ CME @ np.diag(sd)
            for k1, k2 in est._calibrated_cov_ME:
                Hm[k1, k2] = Hm[k2, k1] = est._H0[k1, k2]
            out["H"] = R.mat(Hm)
            out["Correlation_matrix_ME"] = R.mat(CME)
        return self._with_csn(out)

    def _install_dataset_objects(self):
        """``dataset_`` and ``dataset_info``, the globals dynare_estimation_init leaves in the workspace: opaque objects that can
        be passed to the Dynare routines pydyn provides (``prior_posterior_statistics``)."""
        for n in ("dataset_", "dataset_info"):
            self.I.globals[n] = self._dynare_object(n)
        self.I.base.global_names |= {"dataset_", "dataset_info"}

    def fn_prior_posterior_statistics(self, args, nargout):
        """``oo_ = prior_posterior_statistics('prior', dataset_, dataset_info, M_, oo_, options_, estim_params_, bayestopt_)``
        (matlab/estimation/prior_posterior_statistics.m and _core.m): ``options_.prior_draws`` draws of the priors (``Prior.draw()``
        redrawn until the posterior kernel is finite), the smoother (and forecasts) at each, and the distributions of the results
        (pm3.m) in oo_.SmoothedVariables, ...  The draws use ``randg``/``rande`` through :mod:`pydyn.replay`.  Only the type
        'prior' is provided (``posterior`` is what ``estimation`` runs, ``gsa`` belongs to the sensitivity analysis)."""
        from .results_mi import DynareObject, EstimParams
        R = _R()
        if len(args) not in (8, 9) or args[0] != "prior":
            raise Unsupported("prior_posterior_statistics: only prior_posterior_statistics('prior', dataset_, dataset_info, M_, "
                              "oo_, options_, estim_params_, bayestopt_) is provided", "function")
        if not (isinstance(args[1], DynareObject) and isinstance(args[2], DynareObject) and args[3] is self.M_
                and args[4] is self.oo_ and args[5] is self.options_ and isinstance(args[6], EstimParams)):
            raise Unsupported("prior_posterior_statistics: the arguments must be the live dataset_, dataset_info, M_, oo_, options_, "
                              "estim_params_ and bayestopt_ of an estimation", "function")
        ctx = getattr(self, "_est_ctx", None)
        if not ctx:
            raise R.ResultsError("prior_posterior_statistics: no estimation has been run (dataset_ is not defined)")
        est = ctx["est"]
        B = int(float(self.opt("prior_draws", 500)))
        pr = est.prior
        lb, ub = pr.bounds(float(self.opt("prior_trunc", 0) or 0))
        from .samplers import prior_draw
        gen = np.random.default_rng(0)
        draws = []
        for _ in range(B):
            for it in range(1, 1000):                      # iter<1000 in prior_posterior_statistics_core.m
                deep = prior_draw(pr, lb, ub, self.rng, gen)
                if np.isfinite(est.log_posterior(deep)):
                    break
            else:
                print("\nprior_posterior_statistics: unable to get a valid draw in 1000 tries. Giving up.")
            draws.append(deep)
        m = self.model
        saved = (m.params.copy(), np.array(m.Sigma_e, float).copy())
        try:
            self._posterior_statistics(est, None, ctx_var_list(self, est), float(self.opt("forecast", 0) or 0),
                                       prior_params=np.array(draws).reshape(B, len(pr)))
        finally:
            m.params[:], m.Sigma_e = saved[0], saved[1]
            self.push()
        return [self.oo_]

    def fn_set_all_parameters(self, args, nargout):
        """``M_ = set_all_parameters(xparam1, estim_params_, M_)`` for the estimated parameters of the model."""
        from .results_mi import EstimParams
        if len(args) != 3 or not isinstance(args[2], Struct) or not isinstance(args[1], EstimParams):
            raise Unsupported("set_all_parameters(xparam1, estim_params_, M_) needs the model's estim_params_ and an M_", "function")
        est = self._ppf_estimation()
        if est is None:
            raise Unsupported("set_all_parameters: no estimated parameters", "function")
        return [self._set_all_parameters(farr(args[0]), est, args[2])]

    # ------------------------------------------------------------------------------------------ kernel density helpers
    def _functions_ppf(self):
        return {"mh_optimal_bandwidth": self.fn_mh_optimal_bandwidth, "kernel_density_estimate": self.fn_kernel_density_estimate}

    @staticmethod
    def _kernel_name(v, who):
        from .matlab import MatlabError
        if not isinstance(v, str):
            raise MatlabError(f"{who}: the kernel function must be a string")
        return v

    def fn_mh_optimal_bandwidth(self, args, nargout):
        """``optimal_bandwidth = mh_optimal_bandwidth(data, number_of_draws, bandwidth, kernel_function)`` (a scalar bandwidth).

        Called from a .mod file it keeps Dynare's correction for repeated draws (values within 2*eps count as repeats; see the
        docs/DYNARE_BUGS.md, #dynare-bug-kernel-density-repeated-draws-tolerance): it receives the values only, not the draws behind them."""
        from . import posterior as P
        from .matlab import MatlabError
        if len(args) != 4:
            raise MatlabError("Invalid call to mh_optimal_bandwidth")
        data = np.asarray(farr(args[0]), float)
        n = int(round(float(farr(args[1]).ravel()[0])))
        bw = float(farr(args[2]).ravel()[0])
        kern = self._kernel_name(args[3], "mh_optimal_bandwidth")
        if n != data.size:
            raise Unsupported("mh_optimal_bandwidth with a number of draws other than the number of data", "function")
        if kern.lower() not in P._KERNELS:
            raise MatlabError("This kernel function is not yet implemented in Dynare!")
        if bw not in (0.0, -1.0):
            raise Unsupported("mh_optimal_bandwidth with bandwidth other than 0 and -1 (-2 fails in Dynare 7.2 itself)", "function")
        corr = P.repeated_draws_correction_unsorted(data.ravel(order="F"))
        try:
            return [_F(P.optimal_bandwidth(data.ravel(order="F"), int(bw), kern, correction=corr))]
        except ValueError as exc:
            raise MatlabError(f"mh_optimal_bandwidth: {exc}") from None

    def fn_kernel_density_estimate(self, args, nargout):
        """``[abscissa, f] = kernel_density_estimate(data, number_of_grid_points, number_of_draws, bandwidth, kernel_function)``"""
        from . import posterior as P
        from .matlab import MatlabError
        R = _R()
        if len(args) != 5:
            raise MatlabError("Invalid call to kernel_density_estimate")
        data = np.asarray(farr(args[0]), float)
        if min(data.shape) > 1:
            raise MatlabError("kernel_density_estimate:: data must be a one dimensional array.")
        ng = float(farr(args[1]).ravel()[0])
        n = int(round(float(farr(args[2]).ravel()[0])))
        h = float(farr(args[3]).ravel()[0])
        kern = self._kernel_name(args[4], "kernel_density_estimate")
        if abs(np.log2(ng) - round(np.log2(ng))) > 1e-12:
            raise MatlabError("kernel_density_estimate:: The number of grid points must be a power of 2.")
        if n != data.size:
            raise Unsupported("kernel_density_estimate with a number of draws other than the number of data", "function")
        if kern.lower() not in P._KERNELS:
            raise MatlabError("kernel_density_estimate: undefined kernel function")
        x, f = P.kernel_density_estimate(data.ravel(order="F"), h, int(ng), kern,
                                         bool(getattr(self.model, "_replicate_dynare_bugs", False)), self.model)
        return [R.col(x), R.col(f)][:max(nargout, 1)]

    # ------------------------------------------------------------------------------------------ <fname>_prior_restrictions.m
    def _attach_prior_restrictions(self, est):
        """dynare_estimation_init.m: when ``<fname>_prior_restrictions.m`` exists, ``options_.prior_restrictions.status = 1`` and
        ``dsge_likelihood`` (and ``dsge_conditional_likelihood_1``) subtract ``feval(routine, M_, dr, endo_steady_state,
        exo_steady_state, exo_det_steady_state, options_, dataset_, dataset_info)`` from the objective.  The routine is an
        interpreted m-file of the .mod folder.  ``non_linear_dsge_likelihood`` and ``dsge_var_likelihood`` do not call it
        (Dynare ignores the file there), so the objective of those estimations is left as it is."""
        R = _R()
        name = f"{self.name}_prior_restrictions"
        if name not in self.I.dir_files() or type(est).__name__ != "Estimation" or self.opt_flag("dsge_var"):
            return
        I = self.I
        sc = I.base
        dataset = self._dynare_object("dataset_")
        info = self._dynare_object("dataset_info")
        from .perturbation import first_order
        wants_dr = _reads_argument(I.dir_files()[name], name, 1)

        def routine(theta):
            ss = est.state_space(theta)
            M_ = self._set_all_parameters(theta, est, self.M_)
            M_ = R.struct_set(M_, "params", R.col(np.asarray(ss["params"], float)))        # M_.params of dynare_resolve
            oo = self.oo_
            if not wants_dr:                                  # the routine never mentions it: the model is not solved again for it
                out = I.call(name, [M_, R.rstruct("oo_.dr"), oo["steady_state"], oo["exo_steady_state"],
                                    oo.get("exo_det_steady_state", np.zeros((0, 0))), self.options_, dataset, info], 1, sc)
                return value(out)
            sol = first_order(self.model, params=np.asarray(ss["params"], float), ys=np.asarray(ss["ys"], float),
                              qz_criterium=est.options["qz_criterium"], loglinear=bool(est.options["loglinear"]))
            dr = self._make_dr(sol, sol.as_dr(), 1, est.options["qz_criterium"], ys=np.asarray(ss["ys"], float))    # dynare_resolve's dr
            out = I.call(name, [M_, dr, oo["steady_state"], oo["exo_steady_state"],
                                oo.get("exo_det_steady_state", np.zeros((0, 0))), self.options_, dataset, info], 1, sc)
            return value(out)

        def value(out):
            if not out:
                raise R.ResultsError(f"{name}: the routine returned no value")
            return float(np.ravel(farr(out[0]))[0])
        est.prior_restrictions = routine
        self.set_options("prior_restrictions.status", _F(1.0))


def _reads_argument(path, name, k):
    """May the function in the m-file ``path`` read its ``k``-th argument (from 0)?  False only when it is certain that it does not: a file with
    one function, the argument has a plain name (or ``~``) and this name occurs nowhere else in the file (texts, which ``eval`` could run,
    and comments included), nor anything that reaches variables without naming them."""
    try:
        text = Path(path).read_text(errors="replace")
    except OSError:
        return True
    text = re.sub(r"\.\.\.[^\n]*\n", " ", text)
    code = "\n".join(re.sub(r"^\s*%.*", "", ln) for ln in text.splitlines())                 # whole comment lines only
    heads = re.findall(r"(?m)^\s*function\b[^\n(]*\(([^)\n]*)\)", code)
    if len(heads) != 1 or len(re.findall(r"(?m)^\s*function\b", code)) != 1:
        return True
    args = [a.strip() for a in heads[0].split(",")]
    if len(args) <= k or "varargin" in args or not re.fullmatch(r"~|[A-Za-z]\w*", args[k]):
        return True
    if re.search(r"\b(who|whos|save|evalin|assignin|dbstack|keyboard|inputname|clear|clearvars|run|source)\b", code):
        return True
    return args[k] != "~" and len(re.findall(rf"\b{re.escape(args[k])}\b", code)) != 1


def ctx_var_list(sess, est):
    """``options_.varlist``, or the sorted original endogenous variables (prior_posterior_statistics.m)."""
    vl = sess.opt("varlist", None)
    if isinstance(vl, (list, tuple)) and len(vl):
        return [str(v) for v in vl]
    if hasattr(vl, "items") and len(getattr(vl, "items", [])):
        return [str(v) for v in vl.items]
    m = sess.model
    return sorted(m.endo_names[:getattr(m, "orig_endo_nbr", len(m.endo_names))])
