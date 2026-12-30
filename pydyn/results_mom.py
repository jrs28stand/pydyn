# This file is part of pydyn.
#
# It follows matlab/+mom/*.m of Dynare 7.2 (Copyright (C) 2020-2026 Dynare Team, GPL-3.0-or-later; Willi Mutschler,
# Johannes Pfeifer), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``method_of_moments`` for :func:`pydyn.dynare`: the statement, its blocks, its options, results and files.

=============================================  ==============================================================
here                                           m-file
=============================================  ==============================================================
:meth:`MethodOfMomentsMixin._mom_run`          ``mom.run``
:func:`default_option_mom_values`              ``mom.default_option_mom_values``
:meth:`MethodOfMomentsMixin._mom_info`         ``mom.print_info_on_estimation_settings``
:meth:`MethodOfMomentsMixin._mom_mode_irf`     ``mom.mode_compute_irf_matching``
:meth:`MethodOfMomentsMixin._mom_mode_gmm_smm` ``mom.mode_compute_gmm_smm``
:meth:`MethodOfMomentsMixin._mom_comparison`   ``mom.display_comparison_moments_irfs``
:meth:`MethodOfMomentsMixin._mom_graph_irfs`   ``mom.graph_comparison_irfs``
=============================================  ==============================================================

The numbers are in :mod:`pydyn.mom`.  ``options_mom_`` stands in for ``options_`` while the command runs and ``oo_.mom`` for
``oo_``, so the optimisers, samplers, posterior statistics and figures are those of ``estimation``.  What Dynare prints is kept as
text: ``Results.mom_report``."""
from __future__ import annotations

import contextlib
import math
import warnings
from pathlib import Path

import numpy as np

from .dynare_bugs import dynare_bug
from .matlab import Cell, MatlabError, Struct, Unsupported, farr, _F
from . import matlab as _ml
from .dynare_bugs import dynare_bug

_E = "method_of_moments: "


def _R():
    from . import results
    return results


def _empty(v):
    return (isinstance(v, np.ndarray) and v.size == 0) or (isinstance(v, str) and not v) or (isinstance(v, Cell) and not len(v.items)) \
        or (isinstance(v, Struct) and not hasattr(v, "get_field") and not len(v))


def _set_default(s, field, value):
    """``options = set_default_option(options, field, default)`` in place: absent, empty or NaN."""
    v = s.get(field)
    if v is None or _empty(v) or (isinstance(v, (float, np.floating)) and v != v) or \
            (isinstance(v, np.ndarray) and v.dtype.kind == "f" and np.isnan(v).all()):
        s[field] = value


def _true(v):
    return v is not None and not _empty(v) and bool(np.all(farr(v) != 0))


_FALSE, _TRUE = np.bool_(False), np.bool_(True)


def _nan_field(R):
    return R.empty()


def default_option_mom_values(o, options_, dname, fname, bayesian, has_optim=True, log=print, warn=warnings.warn, results_file=None,
                              replicate=False, trends=False):
    """``options_mom_ = mom.default_option_mom_values(options_mom_, options_, dname, fname, do_bayesian_estimation)``: ``o``
    (``options_mom_``, a struct) is completed in place."""
    R = _R()
    F = _F
    mm = o["mom"]
    method = str(mm["mom_method"])
    irfm, smm, gmm = method == "IRF_MATCHING", method == "SMM", method == "GMM"
    err = R.ResultsError

    def stop(msg):
        raise err(_E + msg, matlab_message=_E + msg)
    if _true(options_.get("logged_steady_state")) or _true(options_.get("loglinear")):
        stop("The loglinear option is not supported. Please append the required logged variables as auxiliary equations.")
    o["logged_steady_state"] = F(0.0)
    o["loglinear"] = _FALSE
    if isinstance(o.get("hessian"), Struct) and _true(o["hessian"].get("use_penalized_objective")):
        warn(_E + "The 'use_penalized_objective_for_hessian' option is not supported yet and will be skipped.")
    o["hessian"] = Struct(use_penalized_objective=_FALSE)
    if "trend_coeffs" in options_ or trends:                        # (options_.trend_coeffs: pydyn keeps observation_trends elsewhere)
        stop(f"{method} does not allow for trend in data")
    ep = options_.get("endogenous_prior_restrictions")
    given = [isinstance(ep, Struct) and not _empty(ep.get(k, R.empty())) for k in ("irf", "moment")]
    # default_option_mom_values.m asks for both kinds (&&)
    if all(given) or any(given) and not dynare_bug("mom-prior-restriction-warning", replicate):
        warn(_E + "Endogenous prior restrictions are not supported yet and will be skipped.")
    o["endogenous_prior_restrictions"] = Struct(irf=Cell([], (0, 0)), moment=Cell([], (0, 0)))
    if _true(o.get("bayesian_irf")):
        warn(_E + "The 'bayesian_irf' option is not supported yet and will be skipped.")
    o["bayesian_irf"] = _FALSE
    if irfm:
        if _true(mm.get("penalized_estimator")):
            warn(_E + "The 'penalized_estimator' option is not supported yet for IRF_MATCHING and will be ignored.")
        mm["penalized_estimator"] = _FALSE
    bp = o.get("bandpass")
    hp, os_, bpf = _true(o.get("hp_filter")), _true(o.get("one_sided_hp_filter")), isinstance(bp, Struct) and _true(bp.get("indicator"))
    if hp + os_ + bpf > 1:
        # (the preprocessor refuses two filters in the statement; default_option_mom_values.m sets no default then)
        stop("can only use one of HP, one-sided HP, and bandpass filters")
    if (hp or os_ or bpf) and not smm:
        stop(("HP" if hp else "One-sided HP" if os_ else "Bandpass") + " filtering of data is only supported for SMM.")
    if not hp:
        o["hp_filter"] = F(0.0)
    if not os_:
        o["one_sided_hp_filter"] = F(0.0)
    if bpf:
        bp["K"] = F(12.0)
    else:
        o["bandpass"] = bp = bp if isinstance(bp, Struct) else Struct()
        bp["indicator"] = _FALSE
    d = lambda k, v: _set_default(o, k, v)                                      # noqa: E731
    dm = lambda k, v: _set_default(mm, k, v)                                    # noqa: E731
    d("dirname", dname)
    d("graph_format", "eps")
    for k in ("nodisplay", "nograph", "noprint", "TeX"):
        d(k, _FALSE)
    dm("verbose", _FALSE)
    if bayesian:
        d("plot_priors", _TRUE)
        d("prior_trunc", F(1e-10))
    if gmm or smm:
        dm("bartlett_kernel_lag", F(20.0))
        dm("penalized_estimator", _FALSE)
        dm("se_tolx", F(1e-5))
        dm("weighting_matrix_scaling_factor", F(1.0))
        dm("weighting_matrix", Cell(["DIAGONAL", "OPTIMAL"], (2, 1)))
    if smm:
        dm("burnin", F(500.0))
        dm("bounded_shock_support", _FALSE)
        dm("seed", F(24051986.0))
        dm("simulation_multiple", F(7.0))
    if gmm:
        dm("analytic_standard_errors", _FALSE)
    if irfm:
        if not isinstance(mm.get("irf_matching_file"), Struct):
            mm["irf_matching_file"] = Struct()
        _set_default(mm["irf_matching_file"], "name", "")
        dm("simulation_method", "STOCH_SIMUL")
        d("add_tiny_number_to_cholesky", F(1e-14))
        d("drop", F(100.0))
        d("relative_irf", _FALSE)
    if gmm or smm:
        d("first_obs", F(1.0))
        d("logdata", _FALSE)
        d("nobs", F(np.nan))
        d("prefilter", _FALSE)
        d("xls_sheet", F(1.0))
        d("xls_range", "")
        d("mode_compute", F(13.0 if has_optim else 5.0))
    else:
        d("mode_compute", F(5.0))
    d("additional_optimizer_steps", R.empty())
    d("optim_opt", R.empty())
    d("silent_optimizer", _FALSE)
    d("huge_number", F(1e7))
    dm("analytic_jacobian", _FALSE)
    mc = o["mode_compute"]
    more = [] if _empty(o["additional_optimizer_steps"]) else [F(v) for v in farr(o["additional_optimizer_steps"]).ravel(order="F")]
    vec = [mc] + more
    o["optimizer_vec"] = Cell(vec, (len(vec), 1))
    mm["analytic_jacobian_optimizers"] = R.row([1, 3, 4, 13, 101])
    o["analytic_derivation"] = _FALSE
    d("mode_file", "")
    d("cova_compute", _TRUE)
    d("order", F(1.0))
    if irfm:
        d("replic", F(1.0 if float(o["order"]) == 1 else 50.0))
    for k, v in (("pruning", _FALSE), ("aim_solver", _FALSE), ("k_order_solver", _FALSE), ("dr_cycle_reduction", _FALSE),
                 ("dr_cycle_reduction_maxiter", F(100.0)), ("dr_cycle_reduction_tol", F(1e-7)), ("dr_logarithmic_reduction", _FALSE),
                 ("dr_logarithmic_reduction_maxiter", F(100.0)), ("dr_logarithmic_reduction_tol", F(1e-12)), ("qz_criterium", F(1 - 1e-6)),
                 ("qz_zero_threshold", F(1e-6)), ("schur_vec_tol", F(1e-11)), ("lyapunov_db", _FALSE), ("lyapunov_fp", _FALSE),
                 ("lyapunov_srs", _FALSE), ("lyapunov_complex_threshold", F(1e-15)), ("lyapunov_fixed_point_tol", F(1e-10)),
                 ("lyapunov_doubling_tol", F(1e-16))):
        d(k, v)
    if bayesian:
        d("mh_replic", F(0.0))
        for k in ("mh_posterior_mode_estimation", "load_mh_file", "load_results_after_load_mh"):
            d(k, _FALSE)
        if float(o["mh_replic"]) > 0 or _true(o["load_mh_file"]):
            d("sub_draws", R.empty())
            d("posterior_max_subsample_draws", F(1200.0))
            d("mh_nblck", F(2.0))
            d("mh_drop", F(0.5))
            d("mh_conf_sig", F(0.9))
            d("mh_recover", _FALSE)
            d("MCMC_jumping_covariance", "hessian")
            if not isinstance(o.get("mh_initialize_from_previous_mcmc"), Struct):
                o["mh_initialize_from_previous_mcmc"] = Struct(status=_FALSE)
            for k in ("directory", "record", "prior"):
                _set_default(o["mh_initialize_from_previous_mcmc"], k, "")
            if not isinstance(o.get("posterior_sampler_options"), Struct):
                o["posterior_sampler_options"] = Struct()
            ps = o["posterior_sampler_options"]
            _set_default(ps, "posterior_sampling_method", "random_walk_metropolis_hastings")
            _set_default(ps, "sampling_opt", R.empty())
            sampler = str(ps["posterior_sampling_method"])
            if any(isinstance(ps.get(k), Struct) and len(ps[k]) for k in ("rwmh", "tarb", "slice", "imh")):
                stop("the samplers' fields of options_mom_.posterior_sampler_options are not read by pydyn: use posterior_sampler_options=(...) "
                     "(options_mom_.posterior_sampler_options.sampling_opt)")
            prop = "rand_multivariate_normal"
            fields = {"random_walk_metropolis_hastings": ("rwmh", (("proposal_distribution", prop), ("student_degrees_of_freedom", F(3.0)),
                                                                   ("use_mh_covariance_matrix", _FALSE), ("save_tmp_file", _FALSE))),
                      "tailored_random_block_metropolis_hastings": ("tarb", (
                          ("proposal_distribution", prop), ("student_degrees_of_freedom", F(3.0)), ("mode_compute", F(4.0)),
                          ("new_block_probability", F(0.25)), ("optim_opt", ""), ("save_tmp_file", _TRUE))),
                      "slice": ("slice", (("proposal_distribution", ""), ("rotated", F(0.0)), ("slice_initialize_with_mode", _FALSE),
                                          ("use_mh_covariance_matrix", _FALSE), ("WR", R.empty()), ("mode_files", R.empty()), ("mode", R.empty()),
                                          ("maximize", _FALSE), ("maximize_using_mh_bounds", _FALSE), ("mode_compute", F(5.0)),
                                          ("initial_step_size", F(0.8)), ("save_tmp_file", _TRUE), ("save_iter_info_file", _TRUE))),
                      "independent_metropolis_hastings": ("imh", (("proposal_distribution", prop), ("use_mh_covariance_matrix", _FALSE),
                                                                  ("save_tmp_file", _FALSE)))}
            if sampler in fields:
                name, defaults = fields[sampler]
                if not isinstance(ps.get(name), Struct):
                    ps[name] = Struct()
                for k, v in defaults:
                    _set_default(ps[name], k, v)
            else:
                # the samplers of estimation that mom.run cannot start (default_option_mom_values.m fills nothing for them and
                # check_posterior_sampler_options.m then fails on the missing fields)
                stop(f"posterior_sampling_method={sampler} is not available for method_of_moments (Dynare 7.2 has "
                     "random_walk_metropolis_hastings, tailored_random_block_metropolis_hastings, independent_metropolis_hastings and slice)")
            if sampler != "slice":
                d("mh_init_scale_factor", F(2.0))
                d("mh_jscale", R.empty())
            if sampler == "random_walk_metropolis_hastings":
                if not isinstance(o.get("mh_tune_jscale"), Struct):
                    o["mh_tune_jscale"] = Struct()
                tj = o["mh_tune_jscale"]
                _set_default(tj, "status", _FALSE)
                _set_default(tj, "target", F(0.33))
                _set_default(tj, "guess", R.empty())
                for k in ("maxiter", "rho", "stepsize", "c1", "c2", "c3"):
                    tj[k] = options_["mh_tune_jscale"][k]
            d("nodiagnostic", _FALSE)
            cv = o["convergence"] = o["convergence"] if isinstance(o.get("convergence"), Struct) else Struct()
            for k in ("geweke", "rafterylewis", "brooksgelman"):
                if not isinstance(cv.get(k), Struct):
                    cv[k] = Struct()
            _set_default(cv["geweke"], "taper_steps", R.row([4, 8, 15]))
            _set_default(cv["geweke"], "geweke_interval", R.row([0.2, 0.5]))
            _set_default(cv["rafterylewis"], "indicator", _FALSE)
            _set_default(cv["rafterylewis"], "qrs", R.row([0.025, 0.005, 0.95]))
            _set_default(cv["brooksgelman"], "plotrows", F(3.0))
    mch = o["mode_check"] = o["mode_check"] if isinstance(o.get("mode_check"), Struct) else Struct()
    mch["nolik"] = _FALSE
    for k, v in (("status", _FALSE), ("neighbourhood_size", F(0.5)), ("symmetric_plots", _TRUE), ("number_of_points", F(20.0))):
        _set_default(mch, k, v)

    def carry(*names):
        for k in names:
            if k in options_:
                o[k] = options_[k]
    carry("varobs", "varobs_id")
    o["obs_nbr"] = F(float(len(options_["varobs"].items)))
    carry("discretionary_policy", "discretionary_tol", "dp", "console_mode")
    if _true(o.get("console_mode")):
        o["nodisplay"] = _TRUE
    carry("parallel", "parallel_info", "debug", "use_calibration_initialization", "linear", "use_dll", "block", "bytecode",
          "homotopy_force_continue", "homotopy_mode", "homotopy_steps", "markowitz", "solve_algo", "solve_tolf", "solve_tolx",
          "solve_randomize_initial_guess", "steady", "steadystate", "steadystate_flag", "threads")
    rs = options_["DynareRandomStreams"]
    o["DynareRandomStreams"] = Struct(seed=rs["seed"], algo=rs["algo"])
    carry("dataset", "initial_period")
    nums = [int(v) for v in vec if not isinstance(v, str)]
    for n, name in ((2, "saopt"), (4, "csminwel"), (5, "newrat"), (6, "gmhmaxlik"), (8, "simplex"), (9, "cmaes"), (10, "simpsa"),
                    (12, "particleswarm"), (101, "solveopt")):
        if n in nums:
            carry(name)
    if 6 in nums:
        carry("mh_jscale")
    if 4 in nums or 5 in nums:
        carry("gradient_method", "gradient_epsilon")
    carry("gstep", "trust_region_initial_step_bound_factor", "MaxNumberOfBytes", "marginal_data_density")
    o["occbin"] = Struct(likelihood=Struct(status=_FALSE), smoother=Struct(status=_FALSE))
    if "mom_standard_errors_method" in options_:                                   # pydyn's own (_mom_se_method)
        carry("mom_standard_errors_method")
    mm["compute_derivs"] = _FALSE
    mm["vector_output"] = _FALSE
    o["analytic_derivation_mode"] = F(0.0)
    o["initialize_estimated_parameters_with_the_prior_mode"] = F(0.0)
    carry("figures")
    o["ramsey_policy"] = _FALSE
    o["risky_steadystate"] = _FALSE
    o["jacobian_flag"] = _TRUE
    o["use_mh_covariance_matrix"] = _FALSE
    order = float(o["order"])
    if gmm or smm:
        for k in ("nobs", "first_obs"):
            if np.size(farr(o[k])) > 1:
                stop(f"Recursive estimation is not supported. Please set an integer as '{k}'!")
    if order < 1:
        stop("The order of the Taylor approximation cannot be 0!")
    if order > 2:
        log("Dynare will use 'k_order_solver' as the order>2")
        o["k_order_solver"] = _TRUE
    if smm and float(mm["simulation_multiple"]) < 1:
        log("The simulation horizon is shorter than the data. Dynare resets the simulation_multiple to 7.")
        mm["simulation_multiple"] = F(7.0)
    if gmm:
        if order > 1 and not _true(o["pruning"]):
            log("GMM at higher order only works with pruning, so we set pruning option to 1.")
            o["pruning"] = _TRUE
        if order > 3:
            stop("Perturbation orders higher than 3 are not implemented for GMM estimation, try using SMM!")
    if irfm and bayesian:
        tj = o.get("mh_tune_jscale")
        if isinstance(tj, Struct) and _true(tj.get("status")) and float(tj["maxiter"]) < float(tj["stepsize"]):
            warn(_E + "You specified mh_tune_jscale, but the maximum number of iterations is smaller than the step size. No update will take place.")
        if _true(o["load_results_after_load_mh"]) and results_file is not None and not results_file(str(o["dirname"])).is_file():
            log(f"\nYou specified the 'load_results_after_load_mh' option, but no '{fname}_mom_results.mat' file\n"
                f"was found in the folder {o['dirname']}/method_of_moments.\n"
                "Results will be recomputed and option 'load_results_after_load_mh' is reset to false.")
            o["load_results_after_load_mh"] = _FALSE
        if float(o["mh_replic"]) > 0 and float(o["mh_nblck"]) < 1:
            stop("Bayesian MCMC estimation cannot be conducted with 'mh_nblocks'=0!")
    if _true(mm["analytic_jacobian"]) and not gmm:
        mm["analytic_jacobian"] = _FALSE
        log("\n'analytic_jacobian' option will be dismissed as it only works with GMM.")
    if irfm and 13 in nums:
        stop("lsqnonlin (mode_compute=13) is not yet supported for IRF matching!")
    return o


#: ``print_info_on_estimation_settings.m``: the optimisers' names
_OPTIMISERS = {0: "no minimization", 1: "fmincon", 2: "continuous simulated annealing", 3: "fminunc", 4: "csminwel", 5: "newrat",
               6: "gmhmaxlik", 7: "fminsearch", 8: "Dynare Nelder-Mead simplex", 9: "CMA-ES", 10: "simpsa", 12: "particleswarm",
               13: "lsqnonlin", 101: "SolveOpt", 102: "simulannealbnd"}


#: numeric options (a value with a Fortran exponent, ``1D-6``, comes as a string)
_NUMBERS = {"mom.se_tolx", "mom.weighting_matrix_scaling_factor", "add_tiny_number_to_cholesky", "huge_number", "prior_trunc", "qz_criterium",
            "qz_zero_threshold", "schur_vec_tol", "lyapunov_complex_threshold", "lyapunov_doubling_tol", "lyapunov_fixed_point_tol",
            "dr_cycle_reduction_tol", "dr_logarithmic_reduction_tol", "mh_jscale", "mh_drop", "mh_conf_sig", "mh_init_scale_factor",
            "mh_tune_jscale.target", "mh_tune_jscale.guess", "hp_filter", "one_sided_hp_filter", "mode_check.neighbourhood_size"}


class MethodOfMomentsMixin:
    #: the options of the method_of_moments statement that is running (mom.run called from MATLAB code: none)
    _mom_given = ()
    _mom_statement = None
    #: what ``mom.run`` printed in this run (the last ``method_of_moments`` last)
    _mom_text = ()

    @property
    def mom_report(self):
        """The text Dynare prints for the ``method_of_moments`` commands of this run: settings, parameter tables, J test and the
        comparison of the data's and the model's moments or impulse responses."""
        return "\n".join(self._mom_text)

    def _mom_log(self, text=""):
        self._mom_text = [*self._mom_text, str(text)]
        if not self.quiet:                     # Dynare's own noprint tests are at the callers, as in mom.run
            _ml._emit(str(text) + "\n")

    # ------------------------------------------------------------------------------------------ the blocks
    def _mom_eval(self, text):
        """The value of an expression of a block, as the driver evaluates it at this place of the file."""
        res = self
        try:
            body, funcs = _ml.parse(str(text))
        except _ml.ParseError as exc:
            raise _R().ResultsError(f"cannot evaluate {str(text)[:80]!r}: {exc}") from None
        if funcs or len(body) != 1 or type(body[0]) is not _ml.ExprStmt:
            raise _R().ResultsError(f"cannot evaluate {str(text)[:80]!r}: not an expression")
        sc = _ml.Scope(dict(res.vars), funcs=res.I.base.funcs)
        sc.global_names = set(_ml._HOST_GLOBALS)
        m = self.model
        for name in {n.name for n in _ml.walk(body[0].e) if type(n) is _ml.Id}:
            if name in m._ip:                       # the preprocessor writes a parameter as M_.params(i)
                sc.vars[name] = _F(m.params[m._ip[name]])
        res.I.scope_stack.append(sc)
        try:
            return res.I.ev(body[0].e, sc)
        finally:
            res.I.scope_stack.pop()

    def st_matched_moments(self, st):
        """``M_.matched_moments = {[vars], [lags], [powers]; ...}`` (MatchedMomentsStatement::writeOutput)."""
        R = _R()
        rows = [(R.row(q["endos"]), R.row(q["lags"]), R.row(q["powers"])) for q in st["moments"]]
        self.set_M("matched_moments", _cell_rows(rows, 3))

    def st_matched_irfs(self, st):
        """``M_.matched_irfs = [M_.matched_irfs; {'var', 'varexo', {periods, values, weights; ...}}]``."""
        old = [] if st.get("overwrite") else _cell_to_rows(self.M_.get("matched_irfs"))
        new = []
        for c in st["contents"]:
            inner = [(_int_range(q["period1"], q["period2"]), self._mom_eval(q["value"]), self._mom_eval(q["weight"]))
                     for q in c["periods_values_weights"]]
            new.append((c["var"], c["varexo"], _cell_rows(inner, 3)))
        self.set_M("matched_irfs", _cell_rows(old + new, 3))

    def st_matched_irfs_weights(self, st):
        """``M_.matched_irfs_weights = [M_.matched_irfs_weights; {var1, periods1, shock1, var2, periods2, shock2, weights}]``."""
        old = [] if st.get("overwrite") else _cell_to_rows(self.M_.get("matched_irfs_weights"))
        new = [(c["endo1"], self._mom_eval(c["periods1"]), c["exo1"], c["endo2"], self._mom_eval(c["periods2"]), c["exo2"],
                self._mom_eval(c["weight"])) for c in st["contents"]]
        self.set_M("matched_irfs_weights", _cell_rows(old + new, 7))

    # ------------------------------------------------------------------------------------------ the statement and mom.*
    def st_method_of_moments(self, st):
        """``options_mom_ = struct(); options_mom_.x = ...; [oo_, options_mom_, M_] = mom.run(...)``."""
        R = _R()
        o = Struct()
        for key, val in (st.get("options") or {}).items():
            if isinstance(val, str) and key in _NUMBERS:                          # 1D-6: a number the JSON quotes
                with contextlib.suppress(ValueError):
                    val = float(val.lower().replace("d", "e"))
            o = R.struct_set(o, key, R.option_value(val, key))
        self.pull()
        self._mom_given = tuple(st.get("options") or ())
        self._mom_statement = st
        try:
            self.vars["options_mom_"] = self._mom_run(o)
        finally:
            self._mom_given, self._mom_statement = (), None

    def method_of_moments(self, mom_method, **opts):
        """``method_of_moments(mom_method = ..., ...)`` from Python, with the option names of the .mod file's command."""
        from .option_policy import mom_option_names
        st = {"statementName": "method_of_moments", "options": mom_option_names(mom_method, opts)}
        return self._guard(lambda: self.run_command(st) or self)

    def _functions_mom(self):
        return {"mom.run": self.fn_mom_run, "mom.matched_irfs_blocks": self.fn_mom_matched_irfs_blocks,
                "mom.matched_moments_block": self.fn_mom_matched_moments_block, "importdata": self.fn_importdata}

    def fn_importdata(self, args, nargout):
        """``importdata(file)`` for the data files of the blocks: a MAT-file, or a text file of numbers with a delimiter and header rows
        (Octave's ``importdata.m``: a struct with ``data``, ``textdata`` and ``colheaders``, or the matrix alone without header).  The
        file is one of the .mod file's folder."""
        R = _R()
        if len(args) != 1 or not isinstance(args[0], str) or nargout > 1:
            raise Unsupported("importdata with more than a file name", "file")
        name = args[0]
        if name.startswith("/") or ".." in Path(name).parts:
            raise Unsupported(f"importdata: {name} is not in the .mod file's folder", "file")
        path = self.model.json_dir.parents[2] / name
        if not path.is_file():
            raise MatlabError(f"importdata: unable to find file {name}")
        if path.suffix.lower() == ".mat":
            return [self.fn_load([name], 1)[0]]
        if path.suffix.lower() in (".xls", ".xlsx", ".ods"):
            raise Unsupported("importdata of a spreadsheet file", "file")
        return [_importdata_ascii(path, R)]

    def fn_mom_run(self, args, nargout):
        """``[oo_, options_mom_, M_] = mom.run(bayestopt_, options_, oo_, estim_params_, M_, options_mom_)``."""
        if len(args) != 6 or not all(isinstance(args[k], Struct) for k in (1, 2, 4, 5)):
            raise Unsupported("mom.run(bayestopt_, options_, oo_, estim_params_, M_, options_mom_) needs its six arguments", "function")
        from .results_mi import BayesTopt, EstimParams
        if not isinstance(args[3], EstimParams) or not (isinstance(args[0], BayesTopt) or np.size(farr(args[0])) == 0):
            raise Unsupported("mom.run: bayestopt_ and estim_params_ must be the .mod file's own", "function")
        R = _R()
        with self._with_structs(M_=args[4], options_=args[1], oo_=args[2]):
            try:
                o = self._mom_run(_deep(args[5]))
            except R.ResultsError as exc:
                if exc.matlab_message is None:
                    raise
                raise MatlabError(exc.matlab_message) from None
            out = [self.oo_, o, self.M_]
        return out[:max(nargout, 1)]

    def fn_mom_matched_irfs_blocks(self, args, nargout):
        """``[data_irfs, weight_mat, irf_index, max_irf_horizon] = mom.matched_irfs_blocks(...)``."""
        from .mom import MomError, matched_irfs_blocks
        R = _R()
        if len(args) != 7:
            raise MatlabError("Invalid call to matched_irfs_blocks")
        ids = farr(args[2]).ravel(order="F").astype(int) - 1
        try:
            d, W, ix, T = matched_irfs_blocks(_irf_rows(args[0]), _irf_weight_rows(args[1]), ids, int(farr(args[4]).ravel()[0]),
                                              args[5].items, args[6].items)
        except MomError as exc:
            raise MatlabError(str(exc)) from None
        return [R.col(d), R.mat(W), R.col(ix + 1.0), _F(float(T))][:max(nargout, 1)]

    def fn_mom_matched_moments_block(self, args, nargout):
        """``matched_moments = mom.matched_moments_block(matched_moments, mom_method)``."""
        from .mom import MomError, matched_moments_block
        if len(args) != 2:
            raise MatlabError("Invalid call to matched_moments_block")
        try:
            out = matched_moments_block(_moment_rows(args[0]), str(args[1]), log=self._mom_log)
        except MomError as exc:
            raise MatlabError(str(exc)) from None
        return [_moments_cell(out)]

    # ------------------------------------------------------------------------------------------ mom.run
    @contextlib.contextmanager
    def _mom_oo(self):
        """``oo_.mom = f(..., oo_.mom, ...)``: inside, ``oo_`` is ``oo_.mom`` (with the steady state beside it, which pydyn's own code reads)."""
        G = self.I.globals
        oo = G["oo_"]
        mom = oo.get("mom")
        tmp = _R().rstruct("oo_")
        aside = {k: v for k, v in oo.items() if k != "mom" and (not isinstance(mom, Struct) or k not in mom)}
        tmp.update(aside)
        if isinstance(mom, Struct):
            tmp.update(mom)
        G["oo_"] = tmp
        try:
            yield
        finally:
            new = _R().rstruct("oo_.mom")
            new.update({k: v for k, v in G["oo_"].items() if not (k in aside and v is aside[k])})
            G["oo_"] = oo
            self.set_oo("mom", new)

    def _mom_run(self, o):
        """``[oo_, options_mom_, M_] = mom.run(bayestopt_, options_, oo_, estim_params_, M_, options_mom_)`` on the live structs."""
        from .estimation import EstimationError
        from .steady import SteadyStateError
        R = _R()
        forced = getattr(self.model, "_jacobian_flag_forced", False)
        self.model._jacobian_flag_forced = True               # default_option_mom_values.m: options_mom_.jacobian_flag = true
        try:
            with np.errstate(all="ignore"):
                return self._mom_run_1(o)
        except EstimationError as exc:
            text = str(exc)
            raise R.ResultsError(text if text.startswith(_E) else _E + text, matlab_message=text) from None
        except SteadyStateError as exc:
            raise self._info_error("method_of_moments", exc) from None
        finally:
            self.model._jacobian_flag_forced = forced

    def _mom_stop(self, msg):
        raise _R().ResultsError(_E + msg, matlab_message=_E + msg)

    def _mom_warn(self, text):
        from .dynare_bugs import warn_outer
        warn_outer(text, UserWarning)

    def _mom_run_1(self, o):
        R = _R()
        m = self.model
        stop, log = self._mom_stop, self._mom_log
        mm = o.get("mom")
        if not isinstance(mm, Struct) or "mom_method" not in mm:
            stop("the option mom_method (GMM, SMM or IRF_MATCHING) is needed")
        method = str(mm["mom_method"])
        if method not in ("GMM", "SMM", "IRF_MATCHING"):
            stop(f"unknown mom_method {method}")
        log(f"\n==== Method of Moments Estimation ({method}) ====\n\n")
        irfm = method == "IRF_MATCHING"
        if not m.declared.has_estimated:
            stop("You need to provide an 'estimated_params' block!")
        entries = m.estimated_entries()
        if not entries:
            stop("The 'estimated_params' block must not be empty!")
        block = "matched_irfs" if irfm else "matched_moments"
        if _empty(self.M_.get(block, R.empty())):
            stop(f"You need to provide a '{block}' block for 'mom_method={method}'!")
        if method == "GMM" and any("var" in e and e["var"] not in m._ix or "var1" in e and e["var1"] not in m._ix for e in entries):
            stop("GMM estimation does not support measurement error(s) yet. Please specify them as a structural shock!")
        shapes = np.array([float(e["prior_distribution"]) for e in entries])
        if np.any(shapes == 0) and np.any(shapes != 0):
            stop("Estimation must be either fully Frequentist or fully Bayesian. Maybe you forgot to specify a prior distribution!")
        bayesian = bool(np.all(shapes != 0))
        if not m.varobs:
            stop("VAROBS statement is missing!")
        fname = self.name
        default_option_mom_values(o, self.options_, str(self.M_["dname"]), fname, bayesian, log=log, warn=self._mom_warn,
                                  results_file=lambda d: self._mom_folder(d) / "method_of_moments" / f"{fname}_mom_results.mat",
                                  replicate=self._mom_rep, trends=m.declared.trends is not None)
        self._mom_refuse(o, method)
        dirname = str(o["dirname"])
        if Path(dirname).is_absolute() or ".." in Path(dirname).parts:
            stop(f"dirname={dirname} is not a folder below the .mod file's folder")
        self.set_M("dname", dirname)
        mcmc = bayesian and (float(o["mh_replic"]) > 0 or _true(o["load_mh_file"]))
        self._mom_unused(o, method, bayesian, mcmc)
        mom = R.rstruct("oo_.mom")
        if isinstance(self.oo_.get("mom"), Struct):                   # fields of an earlier command stay
            mom.update(self.oo_["mom"])
        self.set_oo("mom", mom)
        if bayesian:
            self.set_oo("mom.posterior.optimization", Struct(mode=R.empty(), Variance=R.empty(), log_density=R.empty()))
        self.set_state_space_dr()
        # (_with_structs puts the three structs back: what the command changes is carried over by hand)
        with self._with_structs(options_=o):
            self._mom_estimate(method, bayesian, mcmc)
            left = {k: self.I.globals[k] for k in ("M_", "options_", "oo_")}
            theta = self._mom_theta
        self.I.globals["M_"], self.I.globals["oo_"] = left["M_"], left["oo_"]
        self.pull()
        self._mom_theta = theta
        out = left["options_"]
        return Struct(out)

    @property
    def _mom_rep(self):
        """The flag for :func:`pydyn.dynare_bugs.dynare_bug`."""
        return bool(getattr(self.model, "_replicate_dynare_bugs", False))

    def _mom_folder(self, dname=None):
        d = str(self.M_["dname"]) if dname is None else dname
        return self.model.json_dir.parents[2] / d

    def _mom_refuse(self, o, method):
        """Option combinations that pydyn does not run (none of them is ignored)."""
        R = _R()
        mm = o["mom"]
        if method == "IRF_MATCHING" and str(mm["simulation_method"]) != "STOCH_SIMUL":
            self._mom_stop(f"simulation_method={mm['simulation_method']} is not available (Dynare 7.2 only has STOCH_SIMUL)")
        for v in o["optimizer_vec"].items:
            if isinstance(v, str):
                continue
            n = int(v)
            if n == 11:
                self._mom_stop("online_auxiliary_filter (mode_compute=11) is only supported with likelihood-based estimation techniques!")
            if n not in _OPTIMISERS:
                self._mom_stop("Unknown optimizer!")
            if n in (12, 102):
                raise R.ResultsError(f"{_E}mode_compute={n} ({_OPTIMISERS[n]}) needs MATLAB's Global Optimization Toolbox; it is not "
                                     "available under Octave, which pydyn reproduces, and pydyn has no version of it")
        if int(float(o["order"])) >= 2 and self.model.n_exo_det:
            raise R.ResultsError(_E + "varexo_det with order > 1 is not supported")

    def _mom_unused(self, o, method, bayesian, mcmc):
        """Say which options and blocks of the file this command does not read."""
        from .option_policy import MOM_UNUSED_BLOCKS, mom_no_effect, mom_unread_lines
        from .options import written_matlab_options
        optimizers = [int(v) for v in o["optimizer_vec"].items if not isinstance(v, str)]
        for text in mom_no_effect(self._mom_given, method, float(o["order"]), bayesian, mcmc, _true(o["cova_compute"]), not self._mom_rep,
                                  optimizers):
            self._mom_warn(text)
        if self._mom_statement is not None:                                   # (mom.run from MATLAB code has its own struct)
            text = mom_unread_lines(written_matlab_options(self.model, before=self._mom_statement), optimizers)
            if text:
                self._mom_warn(text)
        blocks = [k for k in MOM_UNUSED_BLOCKS if self.model.declared.of_kind(k)]
        R = _R()
        if not _empty(self.M_.get("endo_histval", R.empty())):
            blocks.append("histval")
        det = self.M_.get("det_shocks")
        if isinstance(det, Struct) or getattr(det, "elems", ()):              # one entry, or a struct array of several
            blocks.append("shocks with periods")
        if blocks:
            self._mom_warn(f"method_of_moments does not use these blocks, in Dynare 7.2 or in pydyn: {', '.join(blocks)}")

    # -- estimated parameters, start values, bounds
    def _mom_setup(self, method, bayesian):
        """The estimation object: priors, bounds, start values (run.m, "estimated parameters: checks and transformations")."""
        from .mom import MomentsEstimation, matched_irfs_blocks, matched_moments_block, transform_prior_to_laplace_prior
        R = _R()
        m, o, log, stop = self.model, self.options_, self._mom_log, self._mom_stop
        mm = o["mom"]
        order = int(float(o["order"]))
        spec = dict(order=order, pruning=_true(o["pruning"]), k_order_solver=_true(o["k_order_solver"]), qz_criterium=float(o["qz_criterium"]))
        inv = np.asarray(farr(self.oo_["dr"]["inv_order_var"]), float).ravel().astype(int) - 1
        varobs_id = farr(o["varobs_id"]).ravel().astype(int) - 1
        self.set_options("mom.obs_var", R.col(inv[varobs_id] + 1.0))
        weighting = R.rstruct("oo_.mom.weighting_info")
        if method == "IRF_MATCHING":
            data, W, index, T = matched_irfs_blocks(_irf_rows(self.M_["matched_irfs"]), _irf_weight_rows(self.M_.get("matched_irfs_weights")),
                                                    varobs_id, m.n_exo, m.endo_names, m.exo_names,
                                                    replicate_dynare_bugs=self._mom_rep)
            diag = np.diag(W) if not np.any(W - np.diag(np.diag(W))) else None
            Winv = _inverse_weights(W, diag)
            if not np.isfinite(Winv).all():
                stop("There are NaN or Inf values in inv(W), check your weighting matrix!")
            logdet = _logdet_chol(Winv, diag is not None)
            if logdet is None:
                stop("Something wrong while computing log(det(inv(W))), check your weighting matrix!")
            if not np.isfinite(logdet):
                stop("There are NaN or Inf values in log(det(inv(W))), check your weighting matrix!")
            weighting.update(W=R.mat(W), Winv=R.mat(Winv), Winv_logdet=_F(logdet))
            self.set_oo("mom.data_moments", R.col(data))
            self.set_oo("mom.weighting_info", weighting)
            self.set_options("mom.irfIndex", R.col(index + 1.0))
            self.set_options("irf", _F(float(T)))
            nobs = len(varobs_id)
            spec.update(data_moments=data, W=W, W_diagonal=diag, Winv_logdet=logdet, irf_index=index, irf=T, varobs_id=varobs_id,
                        seed=float(mm.get("seed", 24051986.0)),         # for the common draws above order 1
                        matched_shocks=sorted({int(k) // (T * nobs) for k in index}), relative_irf=_true(o["relative_irf"]),
                        drop=float(o["drop"]), replic=float(o["replic"]), rng=self.rng,
                        add_tiny_number_to_cholesky=float(o["add_tiny_number_to_cholesky"]), transform=self._mom_transform())
            nmom = len(index)
        else:
            moments = matched_moments_block(_moment_rows(self.M_["matched_moments"]), method, log=log)
            self.set_M("matched_moments", _moments_cell(moments))
            nmom = len(moments)
            lags = np.concatenate([x[1] for x in moments])
            self.set_options("ar", _F(float(lags.max() - lags.min())))
            for v in sorted({int(inv[int(k) - 1]) for x in moments for k in x[0]}):
                if v not in set(inv[varobs_id]):
                    name = m.endo_names[int(np.flatnonzero(inv == v)[0])]
                    stop(f"You specified moments involving {name}, but it is not a varobs!")
            bp = o["bandpass"]
            spec.update(matched_moments=moments, ar=int(lags.max() - lags.min()), prefilter=_true(o["prefilter"]),
                        **{k: float(mm[k]) for k in ("weighting_matrix_scaling_factor", "se_tolx", "bartlett_kernel_lag")},
                        **{k: float(o[k]) for k in ("lyapunov_complex_threshold", "lyapunov_doubling_tol", "schur_vec_tol")},
                        standard_errors_method=self._mom_se_method(),
                        analytic_standard_errors=method == "GMM" and _true(mm["analytic_standard_errors"]),
                        analytic_jacobian=method == "GMM" and _true(mm["analytic_jacobian"]), analytic_derivation_mode=0,
                        filter=dict(hp_filter=float(o["hp_filter"]), one_sided_hp_filter=float(o["one_sided_hp_filter"]),
                                    bandpass=_true(bp["indicator"]), bandpass_K=int(bp.get("K", 12.0)),
                                    passband=tuple(farr(bp["passband"]).ravel()) if "passband" in bp else (6.0, 32.0)))
        spec["mom_nbr"] = nmom
        self.set_options("mom.mom_nbr", _F(float(nmom)))
        self.pull()
        self._mom_prior_checks(method, bayesian)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est = MomentsEstimation(m, method, spec)
        if nmom < est.n:
            stop(f"There must be at least as many moments as parameters for a {method} estimation!")
        mh_mode = bayesian and _true(o["mh_posterior_mode_estimation"])
        mode_file = str(o["mode_file"]) if isinstance(o["mode_file"], str) else ""
        hessian0 = None
        if mode_file and not mh_mode:
            # check_mode_file.m, whose tests of options_.mode_compute are those of options_mom_
            mc0 = not isinstance(o["mode_compute"], str) and float(o["mode_compute"]) == 0
            est.options["mode_compute"] = 0 if mc0 else 5
            est.x0, hessian0 = est.load_mode(mode_file, partial=not mc0)
        est.original_prior = est.prior
        self._write_prior_definition(est)                                    # set_prior.m
        penalised = False
        if method != "IRF_MATCHING":
            if bayesian:
                if not _true(mm["penalized_estimator"]):
                    log("\nPriors were specified, but the penalized_estimator-option was not set."
                        f"\nDynare sets penalized_estimator to 1. Conducting {method} with penalty.")
                    self.set_options("mom.penalized_estimator", _F(1.0))
                est.prior = transform_prior_to_laplace_prior(est.prior, log=log)
                penalised = True
            elif _true(mm["penalized_estimator"]):
                log("Penalized estimation turned off as you did not declare priors")
                self.set_options("mom.penalized_estimator", _F(0.0))
        spec["penalized"] = penalised
        if bayesian:
            plb, pub = est.prior.bounds(float(o["prior_trunc"]))
            est.lb, est.ub = np.fmax(plb, est.user_lb), np.fmin(pub, est.user_ub)
        nsx = len(est._groups["sx"])
        if nsx and len(est.names) - nsx != 1:
            # set_correct_bounds_for_stderr_corr.m counts the parameters without the skewness coefficients (with one other parameter Octave
            # expands the comparison, and the coefficient has no effect on the moments)
            text = f"mx_el_and: nonconformant arguments (op1 is {len(est.names)}x1, op2 is {len(est.names) - nsx}x1)"
            raise _R().ResultsError(_E + "an estimated skewness of a shock is not supported (Dynare 7.2 stops with '" + text + "', and its "
                                    "simulated and theoretical moments are those of normal shocks)", matlab_message=text)
        nstd = len(est._groups["vx"]) + len(est._groups["vn"])
        est.lb = np.array(est.lb, float)                       # set_correct_bounds_for_stderr_corr.m
        k = est.lb[:nstd] < 0
        est.lb[:nstd][k] = 0.0
        if np.isnan(est.x0).any():
            stop(f"Frequentist {method} requires all estimated parameters to be initialized, either in an estimated_params or estimated_params_init-block!")
        self._mom_check_bounds(est)
        if bayesian and not penalised:          # (Laplace-type priors: finite wherever the standard deviation is, flat where it is not)
            with np.errstate(all="ignore"):
                each = est.prior.logpdf_each(est.x0)
            bad = [n for n, v in zip(est.names, each) if not np.isfinite(v)]
            if bad:
                raise R.ResultsError("method_of_moments: The initial value of the prior is -Inf! (the prior density at the initial values is "
                                     f"zero or infinite for {', '.join(bad)})", matlab_message="The initial value of the prior is -Inf!")
        return est, hessian0

    def _mom_prior_checks(self, method, bayesian):
        """Messages of set_prior.m / do_parameter_initialization in the toolbox's words."""
        if not bayesian and self.opt_flag("use_calibration_initialization"):
            return                                              # Estimation._apply_calibration stops where Dynare does

    def _mom_check_bounds(self, est):
        """``check_prior_bounds.m``."""
        names = est.dynare_names()
        out = (est.x0 < est.lb) | (est.x0 > est.ub)
        if out.any():
            bad = [n for n, k in zip(names, out) if k]
            text = f"Initial value(s) of {', '.join(bad)} are outside parameter bounds.\nPotentially, you should set"
            cc, sk = any("CC_" in n for n in bad), any("SKEW_" in n for n in bad)
            text += "\n- correlations to be within theoretical bound of [-1;1]" if cc else ""
            text += "\n- skewness coefficients to be within theoretical bound of [-0.9953;0.9953] of the skew normal distribution" if sk else ""
            text += "\n- prior_trunc = 0\n" if cc or sk else " prior_trunc = 0. "
            text += "If you used the mode_file-option, check whether your mode-file is consistent with the priors."
            raise _R().ResultsError(_E + text, matlab_message=text)
        ig = (np.asarray(est.prior.shape) == 4) & (est.x0 == 0)
        if ig.any():
            text = f"Initial value(s) of {', '.join(n for n, k in zip(names, ig) if k)} is zero. This is not allowed when using an inverse gamma prior.\n"
            raise _R().ResultsError(_E + text, matlab_message=text)

    # -- the irf_matching_file
    def _mom_transform(self):
        """``mom.check_irf_matching_file`` and the call of the user's function: a Python callable given as
        ``pydyn.dynare(..., functions={name: f})`` or the .m file (interpreted)."""
        R = _R()
        mm = self.options_["mom"]
        text = mm["irf_matching_file"]["name"]
        text = text if isinstance(text, str) else ""
        if not text:
            self.set_options("mom.irf_matching_file", Struct(name="", path=""))
            return None
        path, _, base = text.rpartition("/")
        stem, dot, ext = base.partition(".")
        fun = self.model.functions.get(stem) if hasattr(self.model, "functions") else None
        self.set_options("mom.irf_matching_file", Struct(name=stem, path=path or "."))
        I = self.I
        if callable(fun) and stem not in getattr(self.model, "matlab_functions", {}):
            def python(irfs, params, Sigma_e, ys, theta):
                out = fun(irfs, _ModelView(self.model, params, Sigma_e, ys))
                irfs, check = out if isinstance(out, tuple) else (out, 0)
                return np.asarray(irfs, float), bool(check)
            return python
        if dot and ext != "m":
            self._mom_stop("'irf_matching_file' needs to point towards a MATLAB function with extension '.m'!")
        folder = self.model.json_dir.parents[2]
        if not (folder / (path or ".") / f"{stem}.m").is_file():
            self._mom_stop(f"Could not find a 'irf_matching_file' called '{path or '.'}/{stem}.m'!")
        if path and path != ".":
            self._mom_log(f"\nAdding {path} to MATLAB's path.")
            I.add_path([path])
        M0 = self.M_
        est_ref = self._mom_est_ref = []

        def interpreted(irfs, params, Sigma_e, ys, theta):
            M = self._set_all_parameters(theta, est_ref[0], M0)
            M["params"] = R.col(params)
            M["Sigma_e"] = R.mat(Sigma_e)
            r = I.call(stem, [_ml.ret(irfs.copy(order="F")), M, self.options_, R.col(ys)], 2, I.base)
            if len(r) < 2:
                raise R.ResultsError(f"{stem}: the irf_matching_file must return the impulse responses and an error indicator")
            return np.asarray(_ml.farrn(r[0]), float).reshape(irfs.shape, order="F"), bool(np.any(farr(r[1]) != 0))
        return interpreted

    # -- everything after the options
    def _mom_estimate(self, method, bayesian, mcmc):
        R = _R()
        m, log = self.model, self._mom_log
        irfm = method == "IRF_MATCHING"
        est, hessian0 = self._mom_setup(method, bayesian)
        if irfm and self.__dict__.get("_mom_est_ref") is not None:
            self._mom_est_ref.append(est)
        o = self.options_
        mm = o["mom"]
        est.global_rng = self.rng
        self._set_reduction_default("method_of_moments")        # dr = cycle_reduction | logarithmic_reduction
        if self._mom_prior_restrictions_file():
            self._mom_warn(f"{self.name}_prior_restrictions.m is not used by method_of_moments (Dynare 7.2 registers the file, its objective "
                           "function never calls it).")
        self._H_matrix = getattr(self, "_H_matrix", False) or bool(est._groups["vn"] or est._groups["cn"])
        if bayesian:
            if self.fig_on() and self.opt_flag("plot_priors"):
                self.fig_priors(est, "Priors" if irfm else "Laplace approximated priors")
        elif float(o.get("mh_replic", 0.0)) > 0:
            log("Setting 'mh_replic=0' as you did not declare priors.")
            self.set_options("mh_replic", _F(0.0))
        if bayesian or _true(mm.get("penalized_estimator")):
            with self._mom_oo():
                self._set_prior(est, definition=False)
        self._mom_set_parameters(est, est.x0)
        slice_prior = False
        if mcmc:
            slice_prior = self._mom_sampler_options(est)
            est.jscale_individual = np.asarray(est.jscale_individual, float)
        o = self.options_
        mh_mode = bayesian and _true(o["mh_posterior_mode_estimation"])
        if not irfm:
            self._mom_data(est, method)
        self._mom_steady(est)
        if (est.moment_order > 2 or est.mom.get("k_order_solver")) and dynare_bug("mom-order-3-stops", self._mom_rep, m):
            # k_order_perturbation reads options_.verbosity, which default_option_mom_values.m does not hand over to options_mom_
            self._mom_stop("structure has no member 'verbosity' (Dynare 7.2 stops here: method_of_moments with order=3 or k_order_solver does not "
                           "run; pydyn runs it with replicate_dynare_bugs=False)")
        # the warning says that order 1 is used; objective_function.m goes by options_mom_.order although the rules are of order 1
        if est.linear and dynare_bug("mom-linear-higher-order-stops", self._mom_rep, m) and not irfm:
            field = "ghxx" if method == "GMM" else "ghs2"
            self._mom_stop(f"structure has no member '{field}' (Dynare 7.2 stops here: GMM and SMM above order 1 do not run for a linear "
                           "model; pydyn runs them at order 1 with replicate_dynare_bugs=False)")
        fval = self._mom_initial_value(est, irfm)
        est._dynare_start_check = {"x": np.array(est.x0, float), "code": 0}
        self._mom_info(est, method, bayesian)
        mode = None
        if not irfm:
            theta, mode = self._mom_mode_gmm_smm(est, method)
        elif not mh_mode:
            theta, mode = self._mom_mode_irf(est, hessian0, bayesian)
        else:
            theta = est.x0
        invhess, hessian = None, None
        cova = _true(self.options_["cova_compute"])
        if not irfm:
            invhess = self._mom_covariance(est, theta, mode, cova)
            hessian = mode.hessian
        elif not mh_mode:
            if bayesian:
                self.set_oo("mom.posterior.optimization.mode", R.col(theta))
                self.set_oo("mom.posterior.optimization.log_density", _F(float(mode.log_posterior)))
            if cova:
                hessian = mode.hessian
                invhess = _scaled_inverse(hessian)
                if bayesian:
                    self.set_oo("mom.posterior.optimization.Variance", _mat(invhess))
        else:
            p2 = np.asarray(est.prior.p2, float) ** 2
            p2[np.isinf(p2)] = 1.0
            invhess = np.diag(p2)
            from .samplers import prior_mode
            theta = np.array(prior_mode(est.prior), float)
            p1 = np.asarray(est.prior.p1, float)
            k = np.isnan(theta)
            theta[k] = p1[k]
            k = (theta < est.lb) | (theta > est.ub)
            theta[k] = p1[k]
        stdh = _stderr(invhess) if invhess is not None and (cova or not irfm) and not mh_mode else np.full(est.n, np.nan)
        if not irfm:
            stdh = mode.stderr
        penalised = _true(self.options_["mom"].get("penalized_estimator"))
        # display estimation results at the mode
        if bayesian and not penalised and not mh_mode:
            self._mom_table(est, theta, stdh, "Posterior", "posterior")
            if cova:
                lap = est.laplace(theta, invhess.real) if not np.iscomplexobj(invhess) or not invhess.imag.any() else np.nan
                self.set_oo("mom.MarginalDensity.LaplaceApproximation", _F(float(lap)))
                log(f"\nLog data density [Laplace approximation] is {lap:f}.")
        elif not bayesian or penalised:
            self._mom_table(est, theta, stdh, method, method.lower())
        if cova and not mh_mode and hessian is not None:
            self._mom_check_hessian(est, theta, hessian)
        if self.opt_flag("mode_check.status") and not mh_mode:
            self._mom_mode_check(est, theta)
        if mcmc:
            theta = self._mom_mcmc(est, theta, invhess, mode, mh_mode, slice_prior)
            if theta is None:                                 # the return of run.m after mh_posterior_mode_estimation
                self._mom_set_parameters(est, self._mom_theta)
                return
        self._mom_set_parameters(est, theta)
        est.want_all_irfs = True
        est.vector_output = False
        fval, code, _pen = est.objective(theta)
        last = est.last if not code else {}
        self._mom_store_final(est, last, irfm)
        if not irfm:
            self._mom_jtest(est, theta, last)
        elif self.fig_on() or self._tex_on():
            if self.fig_on():
                self._mom_graph_irfs(est, last)
        self._mom_comparison(est, last, method)
        if self._mom_prior_restrictions_file() and dynare_bug("mom-prior-restrictions-file", self._mom_rep, m):
            # run.m clears the function handle after the save(), so that Octave stops here
            self._mom_stop("save: error while writing '' to MAT file (Dynare 7.2 in Octave with a prior restrictions file; the estimation "
                           "itself does not use the file)")
        self._mom_save_results(est)
        log(f"\n==== Method of Moments Estimation ({method}) Completed ====\n\n")
        self._mom_est = est
        path = self.options_["mom"].get("irf_matching_file")
        if irfm and path is not None and str(path.get("path") or ".") != "." and dynare_bug("mom-irf-file-other-folder", self._mom_rep, m):
            # rmpath(options_mom_.irf_matching_file.path) looks for the field in the wrong place
            self._mom_stop("structure has no member 'irf_matching_file' (Dynare 7.2 stops after the estimation when the irf_matching_file is in "
                           "another folder; all results are there)")

    def _mom_prior_restrictions_file(self):
        """``isfile([M_.fname '_prior_restrictions.m'])``"""
        return (self.model.json_dir.parents[2] / f"{self.name}_prior_restrictions.m").is_file()

    # -- pieces of run.m
    def _mom_set_parameters(self, est, theta):
        """``M_ = set_all_parameters(xparam, estim_params_, M_)``."""
        self._mom_theta = np.array(theta, float)
        self.I.globals["M_"] = self._set_all_parameters(theta, est, self.M_)

    def _mom_sampler_options(self, est):
        """The first call of ``check_posterior_sampler_options``: ``mh_jscale``, and the slice sampler's consequences for the mode stage."""
        from .samplers import read_key_value_string
        R = _R()
        ps = self.options_["posterior_sampler_options"]
        method = str(ps["posterior_sampling_method"])
        kv = dict(read_key_value_string(ps["sampling_opt"] if isinstance(ps["sampling_opt"], str) else ""))
        if method != "slice":
            if _empty(self.options_["mh_jscale"]):
                self.set_options("mh_jscale", _F(2.38 / math.sqrt(est.n)))
            est.options["mh_jscale"] = float(self.options_["mh_jscale"])
            self._mom_current_options(est, kv)
            return False
        start_at_mode = float(kv.get("slice_initialize_with_mode", farr(ps["slice"]["slice_initialize_with_mode"]).ravel()[0]))
        rotated = float(kv.get("rotated", farr(ps["slice"]["rotated"]).ravel()[0]))
        use_cov = float(kv.get("use_mh_covariance_matrix", farr(ps["slice"]["use_mh_covariance_matrix"]).ravel()[0]))
        o = self.options_
        if start_at_mode:
            if not isinstance(o["mode_compute"], str) and float(o["mode_compute"]) == 0 and not o["mode_file"]:
                text = 'check_posterior_sampler_options:: The option "slice_initialize_with_mode" is inconsistent with mode_compute=0 or empty mode_file.'
                raise R.ResultsError(_E + text, matlab_message=text)
            self.set_options("mh_posterior_mode_estimation", _FALSE)
        else:
            self.set_options("mh_posterior_mode_estimation", _TRUE)
            self.set_options("mode_compute", _F(0.0))
            self.set_options("cova_compute", _F(0.0))
        if np.isinf(est.lb).any() or np.isinf(est.ub).any():
            text = 'The option "slice" is inconsistent with prior_trunc=0.'
            raise R.ResultsError(_E + text, matlab_message=text)
        if use_cov and not rotated:
            self._mom_stop("Using the slice sampler with the 'use_mh_covariance_matrix' option requires also setting the 'rotated' option!")
        self._mom_current_options(est, kv)
        return not start_at_mode

    _BARS = {"random_walk_metropolis_hastings": ("rwmh", 50, 20, "RWMH", "RW Metropolis-Hastings"),
             "tailored_random_block_metropolis_hastings": ("tarb", 50, 20, "TaRB-MH", "TaRB Metropolis-Hastings"),
             "independent_metropolis_hastings": ("imh", 50, 10, "IMH", "Ind. Metropolis-Hastings"), "slice": ("slice", 1, 1, "SLICE", "SLICE")}

    def _mom_current_options(self, est, kv):
        """``options_mom_.posterior_sampler_options.current_options`` (check_posterior_sampler_options.m, first call)."""
        R = _R()
        ps = self.options_["posterior_sampler_options"]
        method = str(ps["posterior_sampling_method"])
        name, a, b, t1, t2 = self._BARS[method]
        cur = Struct(posterior_sampling_method=method, bounds=Struct(lb=R.col(est.lb), ub=R.col(est.ub)), parallel_bar_refresh_rate=_F(float(a)),
                     serial_bar_refresh_rate=_F(float(b)), parallel_bar_title=t1, serial_bar_title=t2)
        cur.update(ps[name])
        for k, v in kv.items():
            if k != "scale_file":
                cur["optim_opt" if k == "optim" else k] = v if isinstance(v, str) else R.mat(v) if np.ndim(v) else _F(float(v))
        if method == "slice":
            cur["W1"] = R.col(float(cur["initial_step_size"]) * (est.ub - est.lb))
        cur["invhess"] = R.empty()
        self.set_options("posterior_sampler_options.current_options", cur)
        if "use_mh_covariance_matrix" in kv:
            self.set_options("use_mh_covariance_matrix", _F(float(kv["use_mh_covariance_matrix"])))

    def _mom_steady(self, est):
        """``check_steady_state_changes_parameters``: ``oo_.steady_state`` at the initial parameters."""
        from .steady import SteadyStateError, steady_state
        R = _R()
        m = self.model
        xs = np.array([m._oo.get(v, 0.0) for v in m.exo_names], float)
        p0 = np.asarray(est.model_params(est.x0), float)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ys, p1 = steady_state(m, params=p0.copy(), exo=xs)
        except SteadyStateError as exc:
            self._mom_log("\nThe steady state at the initial parameters cannot be computed.")
            raise self._info_error("method_of_moments", exc) from None
        for name, v in zip(m.endo_names, ys):
            m._oo[name] = float(v)
            m.initval[name] = float(v)
        self.push_steady()
        k = [i for _, i, _ in est._groups["p"]]
        changed = []
        if k:
            p2 = p0.copy()
            p2[k] = p2[k] * 1.01
            q2 = None
            with contextlib.suppress(SteadyStateError), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                q2 = np.asarray(steady_state(m, params=p2.copy(), exo=xs)[1], float)
            changed = [i for i in k if p1[i] != p0[i] or q2 is not None and q2[i] != p2[i]]
        est.steady_state_changes_parameters = bool(changed)
        if changed:
            names = ", ".join(m.param_names[i] for i in changed)
            self._mom_log(f"\nThe steady state file internally changed the values of the following estimated parameters:\n{names}\n"
                          "This will override the parameter values and may lead to wrong results.\nCheck whether this is really intended.")
            self._mom_warn("The steady state file internally changes the values of the estimated parameters.")
        # parameters that are not estimated and that the steady state computes from the estimated ones: run.m does not look at them
        # (dynare_estimation_init.m and identification do)
        if k and not changed and est.method == "GMM" and self._mom_uses_analytic(est):
            moved = self._mom_dependent_parameters(p0, np.asarray(p1, float), k, xs)
            if moved and not dynare_bug("mom-analytic-se-steady-state-parameters", self._mom_rep, m):
                self._mom_log("\nThe steady state computes the following parameters from the estimated ones:\n" + ", ".join(m.param_names[i] for i in moved)
                              + "\nThe parameter-Jacobians of the dynamic model and of the steady-state will be computed numerically. Option "
                              "'analytic_derivation_mode' reset to -2.")
                self.set_options("analytic_derivation_mode", _F(-2.0))
                est.mom["analytic_derivation_mode"] = -2
        # run.m switches to numerical derivatives for analytic_standard_errors only; analytic_jacobian needs them as well
        switch = changed and est.method == "GMM" and (est.mom["analytic_standard_errors"] or est.mom["analytic_jacobian"]
                                                      and not dynare_bug("mom-jacobian-numerical-switch", self._mom_rep, m))
        if switch:
            self._mom_log("For analytical standard errors, the parameter-Jacobians of the dynamic model and of the steady-state will be computed "
                          "numerically,\nbecause the steady-state changes estimated parameters. Option 'analytic_derivation_mode' reset to -2.")
            self.set_options("analytic_derivation_mode", _F(-2.0))
            if est.mom["analytic_standard_errors"] and dynare_bug("mom-analytic-standard-errors-stop", self._mom_rep, m):
                # fjaco reads options_.dynatol, which default_option_mom_values.m does not hand over to options_mom_
                self._mom_stop("structure has no member 'dynatol' (Dynare 7.2 stops here: analytic_standard_errors does not run when the "
                               "steady state changes estimated parameters; pydyn runs it with replicate_dynare_bugs=False)")
            est.mom["analytic_derivation_mode"] = -2
        # test_for_deep_parameters_calibration.m, after the steady state set its parameters (Dynare warns before as well)
        nan = [n for n, v in zip(m.param_names, p1) if v != v]
        if nan:
            self._mom_warn(f"Some of the parameters have no value ({', '.join(nan)}) when using method_of_moments. If these parameters are not "
                           "initialized in a steadystate file or a steady_state_model-block, Dynare may not be able to solve the model.")

    def _mom_uses_analytic(self, est):
        """Whether the run uses the analytic derivatives: for the standard errors, or for an optimiser that takes a gradient."""
        if est.mom["analytic_standard_errors"]:
            return True
        o = self.options_
        with_gradient = set(farr(o["mom"]["analytic_jacobian_optimizers"]).ravel())
        return est.mom["analytic_jacobian"] and any(not isinstance(v, str) and float(v) in with_gradient for v in o["optimizer_vec"].items)

    def _mom_dependent_parameters(self, p0, p1, estimated, xs):
        """The parameters outside ``estimated`` whose value, as the steady state sets it, moves with the estimated ones.  These get small changes of
        different relative size, so that a ratio of two of them moves too."""
        from .steady import SteadyStateError, steady_state
        m, others = self.model, np.setdiff1d(np.arange(len(p0)), estimated)
        for size in (1e-4, -1e-4, 1e-6, -1e-6):
            p2 = p0.copy()
            for j, i in enumerate(estimated):
                p2[i] += size * (1 + 0.6180339887498949 * j) / (1 + 0.6180339887498949 * len(estimated)) * (p2[i] or 1.0)
            with contextlib.suppress(SteadyStateError), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                q2 = np.asarray(steady_state(m, params=p2, exo=xs)[1], float)
                if np.isfinite(q2[others]).sum() >= np.isfinite(p1[others]).sum():
                    return [int(i) for i in others if q2[i] != p1[i] and not (q2[i] != q2[i] and p1[i] != p1[i])]
        return [int(i) for i in others if p1[i] != p0[i] and p1[i] == p1[i]]           # not solved nearby: every parameter it sets

    def _mom_initial_value(self, est, irfm):
        """"checks for objective function at initial parameters": the value with the identity weighting matrix (GMM, SMM)."""
        from .dynare_errors import get_error_message
        log = self._mom_log
        R = _R()
        if not irfm:
            est.Sw = np.eye(est.mom["mom_nbr"])
            self.set_oo("mom.weighting_info", Struct(Sw=R.mat(est.Sw)))
        fval, code, _ = est.objective(np.asarray(est.x0, float))
        if code:
            vec = tuple(est.last_info_vector or (code,))
            info = vec if int(vec[0]) == int(code) else (code,)
            log("method_of_moments: Error in computing the objective function for initial parameter values")
            if not self.opt_flag("noprint"):
                msg = get_error_message(info, self._error_options(), list(self.model.param_names))
                raise R.ResultsError(f"{_E}the objective function cannot be computed at the initial parameter values: {msg}", matlab_message=msg)
        if np.isnan(fval):
            self._mom_stop("The initial value of the objective function " + ("" if irfm else "with identity weighting matrix ") + "is NaN!")
        text = "Initial value of the moment objective function"
        if not irfm:
            text += f" with {float(self.options_['mom']['weighting_matrix_scaling_factor']):4.1f} times identity weighting matrix"
        log(f"{text}: {fval:6.4f} \n")
        return fval

    def _mom_info(self, est, method, bayesian):
        """``mom.print_info_on_estimation_settings``."""
        o, mm = self.options_, self.options_["mom"]
        t = "\n---------------------------------------------------\n"
        if method == "IRF_MATCHING":
            t += ("Bayesian" if bayesian else "Frequentist") + " Impulse Response Function Matching with"
            f = mm["irf_matching_file"]
            if f["name"]:
                t += f"\n  - irf_matching_file: {f['path']}/{f['name']}.m"
        else:
            t += ("Simulated" if method == "SMM" else "General") + " method of moments with"
            t += "\n  - centered moments (prefilter=1)" if _true(o["prefilter"]) else "\n  - uncentered moments (prefilter=0)"
            if _true(o["hp_filter"]):
                t += f"\n  - HP filter with lambda={float(o['hp_filter']):4.1f}"
            elif _true(o["one_sided_hp_filter"]):
                t += f"\n  - One-sided HP filter with lambda={float(o['one_sided_hp_filter']):4.1f}"
            elif _true(o["bandpass"]["indicator"]):
                a, b = farr(o["bandpass"]["passband"]).ravel()
                t += f"\n  - Bandpass filter with passband [{a:4.1f},{b:4.1f}]"
            if _true(mm["penalized_estimator"]):
                t += "\n  - penalized estimation using deviation from prior mean and weighted with prior precision"
        for i, v in enumerate(o["optimizer_vec"].items):
            what = "- optimizer (mode_compute" if i == 0 else "            (additional_optimizer_steps"
            t += f"\n  {what}={v}): user-defined" if isinstance(v, str) else f"\n  {what}={int(v)}): {_OPTIMISERS[int(v)]}"
            if _true(o["silent_optimizer"]):
                t += " (silent)"
            if method == "GMM" and _true(mm["analytic_jacobian"]) and not isinstance(v, str) and int(v) in (1, 3, 4, 13, 101):
                t += " (using analytical Jacobian)"
        order = int(float(o["order"]))
        t += f"\n  - stochastic simulations with perturbation order: {order}" + (" (with pruning)" if order > 1 and _true(o["pruning"]) else "")
        if method != "IRF_MATCHING":
            t += "\n  - standard errors: " + ("analytic" if method == "GMM" and _true(mm["analytic_standard_errors"]) else "numerical") + " derivatives"
            t += f"\n  - number of matched moments: {est.mom['mom_nbr']}"
        else:
            t += f"\n  - number of matched IRFs: {est.mom['mom_nbr']}"
        self._mom_log(t + f"\n  - number of parameters: {est.n}\n\n")

    def _mom_minimise(self, est, step, x, hessian0):
        """``dynare_minimize_objective`` for one optimiser of the list: the end point, the value there, the optimiser's Hessian (or None)
        and what goes to ``optimization_info``."""
        from .estimation import _persistent_state_kept
        o = self.options_
        fun = self._user_minimizer(est, step) if isinstance(step, str) else int(step)
        est.optimizer_options = o
        est._dynare_start_check = {"x": np.array(x, float), "code": 0}
        est.options["additional_optimizer_steps"], est.options["mode_file"] = (), None
        # analytic_gradient_wrapper: the optimisers of options_mom_.mom.analytic_jacobian_optimizers
        est.analytic_derivation = bool(est.mom.get("analytic_jacobian")) and fun in (1, 3, 4, 101)
        try:
            mode = est.mode(mode_compute=fun, x0=np.array(x, float), hessian0=hessian0, compute_hessian=False, rng=self.rng)
        finally:
            est.analytic_derivation = False
        fval = -mode.log_posterior
        hess = mode.hessian
        if not isinstance(step, str) and int(step) == 5:
            hess = np.asarray(est.last_newrat["hh"], float).reshape(est.n, est.n)
        if mode.scale is not None:
            self.set_options("mh_jscale", self.options_["mh_jscale"])
        info = Struct(funcCount=_F(float(mode.nfev)), message=mode.message)
        return np.asarray(mode.x, float), fval, hess, info

    def _mom_mode_irf(self, est, hessian0, bayesian):
        """``mom.mode_compute_irf_matching``: the optimisers one after the other, the Hessian at the end and the mode file."""
        from .estimation import ModeResult
        R = _R()
        log = self._mom_log
        x, hh = np.asarray(est.x0, float), hessian0
        verbose = self.opt_flag("mom.verbose")
        cova = _true(self.options_["cova_compute"])
        tree = R.empty()
        hh_iter = None
        for it, step in enumerate(self.options_["optimizer_vec"].items, 1):
            info = R.empty()
            zero = not isinstance(step, str) and int(step) == 0
            if zero:
                fval = est.objective(x)[0]
            else:
                x, fval, hh, info = self._mom_minimise(est, step, x, hh)
            log(f"\nMode Compute Iteration {it}: Value of minimized moment distance objective function: {fval:12.10f}.")
            if verbose:
                sd = np.full(est.n, np.nan)
                if cova:
                    hh_iter = hh if zero else est.hessian(x)
                    sd = _stderr(_scaled_inverse(hh_iter)) if hh_iter is not None and np.size(hh_iter) else sd
                name = f"posterior_iter_{it}" if bayesian else f"iter_{it}"
                title = f"{'BAYESIAN' if bayesian else 'FREQUENTIST'} IRF MATCHING (OPTIM ITERATION {it}) VERBOSE"
                tree = tree if isinstance(tree, Struct) else R.rstruct("oo_.mom.verbose")
                tree[name] = self._mom_table_struct(est, x, sd, title, name, "oo_.mom.verbose." + name)
                tree[name]["optimization_info"] = info
        if cova:
            hh = hh_iter if verbose else est.hessian(x)
        self.set_oo("mom.verbose", tree)
        mode = ModeResult(x=x, names=list(est.names), log_posterior=-float(fval), success=True, message="", nfev=0)
        mode.hessian = None if hh is None or not np.size(hh) else np.asarray(hh, float)
        data = {"xparam1": R._to_mat_file(R.col(x), "xparam1"), "parameter_names": R._to_mat_file(R.cellstr(list(est.names)), "parameter_names"),
                "fval": float(fval)}
        mc = self.options_["mode_compute"]
        if cova or not isinstance(mc, str) and int(mc) in (5, 6):
            data["hh"] = np.zeros((0, 0)) if mode.hessian is None else mode.hessian
        self._mom_write_mat(f"{self.name}_mode.mat", data)
        return x, mode

    def _mom_write_mat(self, name, data):
        """A MAT-file in ``<dirname>/method_of_moments/`` (an existing file that pydyn did not write is left alone, with a warning)."""
        self.gfx.write_mat(str(self._mom_folder() / "method_of_moments" / name), data)

    # -- GMM and SMM
    def _mom_data(self, est, method):
        """"datafile: checks and transformations" and "SMM: Get shock series" of run.m."""
        R = _R()
        o, mm, stop, log = self.options_, self.options_["mom"], self._mom_stop, self._mom_log
        if Path(str(o.get("datafile", ""))).stem == self.name:
            stop("'datafile' and mod file are not allowed to have the same name; change the name of the 'datafile'!")
        self.set_options("nobs", _F(float(est.nobs)))
        if est.mom["ar"] > est.nobs + 1:
            stop("Dataset is too short to compute higher than first moments!")
        flt = est.mom["filter"]
        if est.missing and (flt["hp_filter"] or flt["one_sided_hp_filter"] or flt["bandpass"]):
            stop("missing data is incompatible with filtering data!")
        log("Computing data moments. Note that NaN values in the moments (due to leads and lags or missing data) are replaced by the mean of the "
            "corresponding moment.")
        d, md = est.set_data_moments()
        self.set_oo("mom.data_moments", R.col(d))
        self.set_oo("mom.m_data", R.mat(md))
        if method != "SMM":
            return
        from .octave_rng import OctaveRandom
        tau = float(mm["simulation_multiple"])
        n = int(np.floor(tau * est.nobs + 0.5))
        burnin = int(float(mm["burnin"]))
        factor = 1 + 1 / tau
        rng = OctaveRandom(float(mm["seed"]))                 # set_dynare_random_generator_state(seed, seed)
        shocks = rng.randn((n + burnin, self.model.n_exo))
        n_me = len(self.model.varobs) if est._groups["vn"] or est._groups["cn"] else max(np.shape(np.atleast_2d(farr(self.M_["H"]))))
        me = rng.randn((n, n_me))
        if _true(mm["bounded_shock_support"]):
            shocks = np.where(shocks > 2, 2.0, np.where(shocks < -2, -2.0, shocks))
            me = np.where(me < -2, -2.0, me)
            # run.m writes the lower cut twice: values above 2 stay.  The draws matter where there are measurement errors
            used = bool(est._groups["vn"] or est._groups["cn"]) or np.any(farr(self.M_["H"]))
            if np.any(me > 2) and not (used and dynare_bug("mom-bounded-support-measurement-errors", self._mom_rep, self.model)):
                me = np.where(me > 2, 2.0, me)
        self.set_options("mom.long", _F(float(n)))
        self.set_options("mom.variance_correction_factor", _F(factor))
        self.set_options("mom.shock_series", R.mat(shocks))
        self.set_options("mom.ME_shock_series", R.mat(me))
        if _true(o["k_order_solver"]) and not _true(o["pruning"]):
            self.set_options("DynareRandomStreams.seed", mm["seed"])
        est.mom.update(long=n, shock_series=shocks, ME_shock_series=me, variance_correction_factor=factor)

    def _mom_weighting(self, est, name, stage, moments, log):
        """The weighting matrix of one stage; returns ``(matrix, Woptflag)``."""
        from .mom import optimal_weighting_matrix
        n, q = est.mom["mom_nbr"], int(est.mom["bartlett_kernel_lag"])
        kind = name.lower()
        if kind == "identity_matrix":
            log("  - identity weighting matrix")
            return np.eye(n), False
        if kind in ("diagonal", "optimal"):
            log(f"  - {'diagonal of ' if kind == 'diagonal' else ''}optimal weighting matrix (Bartlett kernel with {q} lags)")
            log(f"    and using {'data-moments as initial' if stage == 1 else 'previous stage'} estimate of model-moments")
            W = optimal_weighting_matrix(est.m_data, est.data_moments if stage == 1 else moments, q)
            return (np.diag(np.diag(W)), False) if kind == "diagonal" else (W, stage > 1)
        log("  - user-specified weighting matrix")
        try:
            W = np.atleast_2d(farr(self.fn_load([name, "weighting_matrix"], 1)["weighting_matrix"]))
        except (MatlabError, KeyError):
            self._mom_stop(f"No matrix named 'weighting_matrix' could be found in {name}.mat !")
        if W.shape != (n, n):
            self._mom_stop(f"'weighting_matrix' must be square and have {n} rows and columns!")
        return W, False

    def _mom_mode_gmm_smm(self, est, method):
        """``mom.mode_compute_gmm_smm``: the stages (weighting matrices) and the optimisers of each."""
        from .estimation import ModeResult
        from .mom import chol_upper
        R = _R()
        log = self._mom_log
        x = np.asarray(est.x0, float)
        names = [str(v) for v in (self.options_["mom"]["weighting_matrix"].items if isinstance(self.options_["mom"]["weighting_matrix"], Cell)
                                  else [self.options_["mom"]["weighting_matrix"]])]
        if len(names) > 1 and not {"diagonal", "optimal"} & {v.lower() for v in names}:
            log("\nYou did not specify the use of an optimal or diagonal weighting matrix. There is no point in running an iterated method of moments.")
        verbose = self.opt_flag("mom.verbose")
        tree, moments = R.empty(), None
        for stage, name in enumerate(names, 1):
            log(f"Estimation stage {stage}")
            W, est.Woptflag = self._mom_weighting(est, name, stage, moments, log)
            est.Sw = chol_upper(W)
            if est.Sw is None:
                self._mom_stop("Specified 'weighting_matrix' is not positive definite. Check whether your model implies stochastic singularity!")
            for it, step in enumerate(self.options_["optimizer_vec"].items, 1):
                info = R.empty()
                if not isinstance(step, str) and int(step) == 0:
                    fval = est.objective(x)[0]
                elif not isinstance(step, str) and int(step) == 13:
                    x, fval, info = self._mom_lsqnonlin(est, x)
                else:
                    x, fval, _hh, info = self._mom_minimise(est, step, x, None)
                log(f"\nStage {stage} Iteration {it}: Value of minimized moment distance objective function: {fval:12.10f}.")
                if verbose:
                    field = f"{method.lower()}_stage_{stage}_iter_{it}"
                    tree = tree if isinstance(tree, Struct) else R.rstruct("oo_.mom.verbose")
                    tree[field] = self._mom_table_struct(est, x, np.full(est.n, np.nan), f"FREQUENTIST {method} (STAGE {stage} ITERATION {it}) VERBOSE",
                                                         field, "oo_.mom.verbose." + field)
                    tree[field]["optimization_info"] = info
            est.last = {}
            est.objective(x)
            moments = est.last.get("model_moments")
            if moments is None:
                self._mom_stop("the model has no solution at the end point of the optimiser")
        self.set_oo("mom.weighting_info", Struct(Woptflag=np.bool_(est.Woptflag), Sw=R.mat(est.Sw)))
        self.set_oo("mom.verbose", tree)
        return x, ModeResult(x=x, names=list(est.names), log_posterior=np.nan, success=True, message="", nfev=0)

    def _mom_lsqnonlin(self, est, x):
        """``case 13`` of dynare_minimize_objective.m (Octave: the optim package's lsqnonlin)."""
        from .estimation import EstimationError, _parse_optim, _use_parallel_flag
        from .lsqnonlin import LsqnonlinError, dynare_lsqnonlin_options, lsqnonlin
        opt = _parse_optim(est.options["optim"])
        for k in [k for k in opt if str(k).lower() == "useparallel"]:
            if _use_parallel_flag(opt.pop(k)):
                self._mom_warn("optim=('UseParallel', true) with mode_compute=13: Octave's lsqnonlin does not know the option (optimset: unrecognized "
                               "option) and the run is serial; the numbers are the same")
        analytic = bool(est.mom["analytic_jacobian"])
        try:
            p, resid, flag, out = lsqnonlin(est.residuals, x, est.lb, est.ub, dynare_lsqnonlin_options(opt, self.opt_flag("silent_optimizer"), analytic),
                                            jacobian=est.residuals_jacobian if analytic else None)
        except LsqnonlinError as exc:
            raise EstimationError(str(exc)) from None
        fval = float(np.dot(resid, resid))
        return p, fval, Struct(exitflag=_F(float(flag)), funcCount=_F(float(out.nobjf)))

    def _mom_covariance(self, est, theta, mode, cova):
        """"compute standard errors at mode" of run.m (GMM, SMM): sets ``mode.stderr`` and ``mode.hessian``, returns the covariance matrix."""
        from .mom import standard_errors
        self._mom_set_parameters(est, theta)
        est.last = {}
        est.compute_derivs = bool(est.mom["analytic_standard_errors"])
        est.objective(theta)
        est.compute_derivs = False
        self._mom_store_final(est, est.last, False)
        last = dict(est.last)
        se, cov = standard_errors(est, theta, last["model_moments"], last.get("model_moments_params_derivs"), log=self._mom_log, warn=self._mom_warn)
        mode.stderr = se
        if cova:
            with np.errstate(all="ignore"):
                try:
                    from . import reflapack as _rl
                    mode.hessian = np.asarray(_rl.inv(cov) if _rl.exact() else np.linalg.inv(cov), float)
                except np.linalg.LinAlgError:
                    mode.hessian = np.full(cov.shape, np.inf)
        return cov

    def _mom_se_method(self):
        """``options_.mom_standard_errors_method`` (pydyn's own, for GMM and SMM in the default mode): ``'check'`` (the default: Dynare's numbers, and a
        warning where ``se_tolx`` makes them unreliable), ``'off'`` (no check) or ``'adaptive'`` (:func:`pydyn.mom.adaptive_standard_errors`)."""
        v = self.options_.get("mom_standard_errors_method")
        v = "check" if v is None or np.size(v) == 0 else v
        if v not in ("off", "check", "adaptive"):
            self._mom_stop("options_.mom_standard_errors_method must be 'check', 'off' or 'adaptive'")
        return v

    def _mom_jtest(self, est, theta, last):
        from .mom import j_test
        R = _R()
        res = j_test(est, theta, last["Q"], last["model_moments"]) if last else None
        if res is None:
            self.set_oo("mom.J_test", R.empty())
            return
        self.set_oo("mom.J_test", Struct({k: _F(v) for k, v in res.items()}))
        self._mom_log(f"\nValue of J-test statistic: {res['j_stat']:f}\np-value of J-test statistic: {res['p_val']:f}")

    # -- tables (display_estimation_results_table.m)
    def _mom_table_struct(self, est, x, stdh, title, field, tag, tex=False):
        R = _R()
        out = R.rstruct(tag)
        for name, v in ((f"{field}_mode", x), (f"{field}_std_at_mode", stdh)):
            tree = self._param_tree(est, np.zeros(est.n), f"{tag}.{name}")
            for nm, val in zip(est.names, v):
                self._put_param(tree, nm, _F(float(val.real)) if np.imag(val) == 0 else np.complex128(val))
            out[name] = tree
        self._mom_log(self.mode_table_text(est, np.asarray(x, float), np.real(stdh), title, field))
        self.tex_estimation_table(est, x, np.real(stdh), title)
        return out

    def _mom_table(self, est, x, stdh, title, field):
        tree = self._mom_table_struct(est, x, stdh, title, field, "oo_.mom")
        with self._mom_oo():
            for k, v in tree.items():
                self._add_oo(k, v)
        nstd = len(est._groups["vx"]) + len(est._groups["vn"])
        if np.any(np.asarray(x)[:nstd] < 0):
            self._mom_warn("Some estimated standard deviations are negative.\n         Dynare internally works with variances so that the sign "
                           "does not matter.\n         Nevertheless, it is recommended to impose either prior restrictions (Bayesian Estimation)\n"
                           "         or a lower bound (ML) to assure positive values.")

    def _mom_check_hessian(self, est, theta, hessian):
        """``check_hessian_at_the_mode.m``."""
        from .mom import chol_upper
        if np.iscomplexobj(hessian) or chol_upper(hessian) is None:
            at = [n for n, x, a, b in zip(est.names, theta, est.lb, est.ub) if abs(x - a) < 1e-10 or abs(x - b) < 1e-10]
            self._mom_log("\nOPTIMIZATION PROBLEM!\n (minus) the Hessian matrix at the \"mode\" is not positive definite!\n"
                          "=> variance of the estimated parameters are not positive.\nYou should try to change the initial values of the parameters using\n"
                          "the estimated_params_init block, or use another optimization routine."
                          + (f"\nThe following parameters are at the bound: {', '.join(at)}" if at else ""))
            self._mom_warn("method_of_moments: the Hessian at the mode is not positive definite"
                           + (f" (parameters at a bound: {', '.join(at)})" if at else "") + ". The results below are most likely wrong!")

    def _mom_mode_check(self, est, theta):
        """``mode_check(objective_function, xparam1, diag(stdh), ..., true, ...)``: the minimum check plots (``mcheck.emin``)."""
        from . import posterior as _post
        from .results_post import _dynare_parameter_name
        o = est.options
        theta = np.asarray(theta, float)
        ll = float(o["mode_check_neighbourhood_size"])
        sym = bool(o["mode_check_symmetric_plots"]) and not np.isinf(ll)
        npts = o["mode_check_number_of_points"]
        est.vector_output = False
        data = _post.mode_check(est, theta, ll, sym, npts, as_dynare=True)
        cross, emin, items = {}, {}, []
        with np.errstate(all="ignore"):
            dy = est.penalty_or_prior(theta)
            for k, name in enumerate(est.names):
                nam = _dynare_parameter_name(est, name)
                y = np.array(data[name], float)
                y[:, 1] = -y[:, 1]                                # fval, minus the log posterior kernel
                for i, z in enumerate(y[:, 0]):
                    xx = theta.copy()
                    xx[k] = z
                    y[i, 2] = y[i, 1] + est.penalty_or_prior(xx) - dy
                cross[nam], emin[nam] = y, float(theta[k])
                _, bl, bu = _post.mode_check_grid(theta[k], est.lb[k], est.ub[k], est.prior.p2[k], ll, sym, npts, o["huge_number"], True)
                items.append((nam, y[:, 0], y[:, 1:3], bl, bu, est.lb[k] if bl else (est.ub[k] if bu else None)))
        self.gfx.write_mat(str(self._mom_folder() / "graphs" / f"{self.name}_check_plot_data.mat"), {"mcheck": {"cross": cross, "emin": emin}})
        self.fig_mode_check(items, False, emin, minimum=True)

    # -- MCMC
    def _mom_mcmc(self, est, theta, invhess, mode, mh_mode, slice_prior):
        """"Bayesian MCMC estimation" of run.m; returns the posterior mean, or None after ``mh_posterior_mode_estimation``."""
        from .estimation import EstimationError, ModeResult
        from . import samplers
        R = _R()
        o = self.options_
        method = str(o["posterior_sampler_options"]["posterior_sampling_method"])
        cova = _true(o["cova_compute"])
        kind = str(o["MCMC_jumping_covariance"])
        spec = samplers.sampler_options(method, est.options["posterior_sampler_options"], est, warn=False)
        reuse = _true(o["load_mh_file"]) and bool(spec.get("use_mh_covariance_matrix"))
        if method != "slice" and not cova and not reuse and kind == "hessian":
            text = "check_posterior_sampler_options:: MCMC cannot start"
            raise R.ResultsError(f"{_E}the MCMC cannot start because the Hessian of the posterior kernel at the mode was not computed "
                                 "(cova_compute=0) and there is no previous MCMC to load; use mcmc_jumping_covariance", matlab_message=text)
        if mode is None:
            mode = ModeResult(x=np.asarray(theta, float), names=list(est.names), log_posterior=np.nan, success=True, message="", nfev=0)
        mode.inv_hessian = None if invhess is None else np.asarray(invhess)
        plb, pub = est.prior.bounds(float(o["prior_trunc"]))
        if np.any(theta < plb) or np.any(theta > pub):
            bad = ", ".join(n for n, x, a, b in zip(est.names, theta, plb, pub) if x < a or x > b)
            extra = " Potentially, you should set prior_trunc=0!" if float(o["prior_trunc"]) > 0 else ""
            self._mom_stop(f"Mode value(s) of {bad} are outside parameter bounds.{extra}")
        est.options["mode_compute"] = 0
        final_mode = mh_mode and not slice_prior
        # check_posterior_sampler_options.m, second call: the slice sampler's flag only served to skip the mode stage
        self.set_options("mh_posterior_mode_estimation", _F(1.0) if final_mode else _FALSE)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                mc = self._run_chains(est, None if slice_prior else mode)
            except (ValueError, NotImplementedError) as exc:
                raise EstimationError(str(exc)) from None
        if mc.proposal_chol is not None and np.size(mc.proposal_chol):          # vv, whose Cholesky factor the sampler uses
            d = np.asarray(mc.proposal_chol, float)
            self.set_options("posterior_sampler_options.current_options.invhess", R.mat(d.T @ d))
        if final_mode:
            # compute_mh_covariance_matrix.m, fill_mh_mode.m
            with self._mom_oo():
                self._set_mh_mode(est, mc)
            self._mom_theta = np.asarray(theta, float)
            return None
        with self._mom_oo(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if not self.opt_flag("nodiagnostic"):
                self._mcmc_diagnostics(est, mc)
            mean = self._set_posterior(est, mc, mode)
            if "posterior_mode" not in self.oo_ or method == "slice":
                self._set_mh_mode(est, mc)
            self._set_metropolis(est, mc)
            self.tex_posterior_mean(est)
            self.fig_prior_posterior(est)
            if self.opt_flag("load_mh_file") and self.opt_flag("load_results_after_load_mh"):
                self._load_results_after_load_mh(folder="method_of_moments", suffix="_mom_results", inside="mom")
                mean = np.array([float(self._get_param(self.oo_["posterior_mean"], n)) for n in est.names])
        self._mom_mode_files_of_chain(est, mc)
        self._number_of_subdraws(mc)
        self._mom_mc = mc
        return np.asarray(mean, float)

    def _mom_mode_files_of_chain(self, est, mc):
        """``<fname>_mh_mode.mat`` (compute_posterior_covariance_matrix.m) and ``<fname>_mean.mat`` (marginal_density.m)."""
        from . import posterior as _post
        R = _R()
        d, lp = np.asarray(mc.draws, float), np.asarray(mc.log_posterior, float)
        kept = d[:, _post.first_kept(d.shape[1], float(self.opt("mh_drop", 0.5))):, :].reshape(-1, est.n)
        mean, cov = _post._recursive_moments(kept)
        k = int(np.argmax(lp))
        with np.errstate(all="ignore"):
            try:
                hh = np.linalg.inv(cov)
            except np.linalg.LinAlgError:
                hh = np.full(cov.shape, np.inf)
        names = R._to_mat_file(R.cellstr(list(est.names)), "parameter_names")
        self._mom_write_mat(f"{self.name}_mh_mode.mat", {"xparam1": d.reshape(-1, est.n)[k][:, None], "hh": hh, "fval": float(lp.ravel()[k]),
                                                         "parameter_names": names})
        self._mom_write_mat(f"{self.name}_mean.mat", {"xparam1": np.asarray(mean, float).reshape(-1, 1), "hh": hh, "parameter_names": names,
                                                      "SIGMA": np.asarray(cov, float)})

    # -- the end of run.m
    def _mom_store_final(self, est, last, irfm):
        R = _R()
        e = R.empty()
        self.set_oo("mom.Q", _F(float(last["Q"])) if last else e)
        self.set_oo("mom.model_moments", R.col(last["model_moments"]) if last else e)
        d = last.get("model_moments_params_derivs")
        self.set_oo("mom.model_moments_params_derivs", e if d is None else R.mat(d))
        if irfm:
            self.set_oo("mom.irf_model_varobs", _ml.ret(np.array(last["irf_model_varobs"], float)) if last else e)

    def _mom_comparison(self, est, last, method):
        """``mom.display_comparison_moments_irfs``."""
        from .moments import _dyntable
        m, o = self.model, self.options_
        endo, endo_tex = self._tex_names("endo")
        exo, exo_tex = self._tex_names("exo")
        labels, tex = [], []
        if method == "IRF_MATCHING":
            title, headers = "COMPARISON OF MATCHED DATA IRFS AND MODEL IRFS", ["IRF", "Data", "Model"]
            for v, s, rows in _irf_rows(self.M_["matched_irfs"]):
                for p in np.concatenate([np.ravel(farr(r[0]), order="F") for r in rows]):
                    labels.append(f"{v} {s} ({int(p)})")
                    tex.append(f"{endo_tex[endo.index(v)]} {exo_tex[exo.index(s)]} ({int(p)})")
        else:
            title, headers = f"Comparison of matched data moments and model moments ({method})", ["Moment", "Data", "Model"]
            for v, lag, p in est.mom["matched_moments"]:
                a, b = "E[", "E \\left[ "
                for j, (i, l_, q) in enumerate(zip(v.astype(int) - 1, lag.astype(int), p.astype(int))):
                    a += m.endo_names[i] + (f"({l_})" if l_ else "") + (f"^{q}" if q > 1 else "")
                    b += "{" + endo_tex[i] + "}" + (f"_{{t{l_}}}" if l_ else "_{t}") + (f"^{{{q}}}" if q > 1 else "")
                    end = j == len(v) - 1
                    a += "]" if end else "*"
                    b += " \\right]" if end else " \\times "
                labels.append(a), tex.append(b)
        if not last:
            return
        right = self._mom_irf_labels(est) if method == "IRF_MATCHING" else labels
        if labels != right and not dynare_bug("mom-irf-table-row-names", self._mom_rep, m):
            labels, tex = right, [tex[labels.index(x)] for x in right]
        if labels != right:
            self._mom_warn("the row names of the table that compares the matched IRFs are Dynare 7.2's and are in another order than the numbers "
                           "(names: matched_irfs, sorted; numbers: by shock, observed variable and period). The figures and oo_.mom are right; "
                           "Results.matched_irfs_table() gives the table with the right names.")
        data = farr(self.oo_["mom"]["data_moments"]).ravel(order="F")
        values = np.column_stack([data, last["model_moments"]])
        w = max(map(len, labels)) + 2
        if not self.opt_flag("noprint"):
            self._mom_log(_dyntable(title, headers, labels, values, w, 10, 7))
        if self._tex_on():
            if len(labels) != len(set(labels)) or method == "IRF_MATCHING":
                pass
            self.dyn_latex_table(title, "comparison_moments_" + method, headers, tex, values, w, 10, 7,
                                 caller="display_comparison_moments_irfs", headers_row=True)

    def _mom_irf_labels(self, est):
        """The names of the elements of ``oo_.mom.data_moments`` in their order."""
        T, ids, m = int(est.mom["irf"]), est.mom["varobs_id"], self.model
        out = []
        for k in est.mom["irf_index"]:
            t, rest = int(k) % T, int(k) // T
            out.append(f"{m.endo_names[int(ids[rest % len(ids)])]} {m.exo_names[rest // len(ids)]} ({t + 1})")
        return out

    def matched_irfs_table(self):
        """The matched impulse responses after ``method_of_moments(mom_method=irf_matching)``: a list of dicts with ``endogenous``, ``shock``,
        ``period``, ``data`` and ``model``, one per matched number, in the order of ``oo_.mom.data_moments``.  (The table that Dynare prints has
        its row names in another order than the numbers as soon as there are two shocks or the names are not in alphabetical order.)"""
        est = self.__dict__.get("_mom_est")
        if est is None or est.method != "IRF_MATCHING":
            raise _R().ResultsError("matched_irfs_table: no method_of_moments(mom_method=irf_matching) has run")
        mom = self.oo_["mom"]
        data, model = (farr(mom[k]).ravel(order="F") for k in ("data_moments", "model_moments"))
        out = []
        for name, d, v in zip(self._mom_irf_labels(est), data, model):
            endo, exo, t = name.split(" ")
            out.append(dict(endogenous=endo, shock=exo, period=int(t[1:-1]), data=float(d), model=float(v)))
        return out

    def _mom_graph_irfs(self, est, last):
        """``mom.graph_comparison_irfs``: data points and model responses, one figure (or more) per shock."""
        from .figures import pltorg
        from .latex import datestr_now
        if not last:
            return
        rows = _irf_rows(self.M_["matched_irfs"])
        T = int(est.mom["irf"])
        irfs = np.asarray(last["irf_model_varobs"], float)
        m = self.model
        endo, endo_tex = self._tex_names("endo")
        ids = [int(v) for v in est.mom["varobs_id"]]
        tex = self._tex_on()
        f = None
        if tex and self._tex_graph_eps():
            f = self.tex_open(f"{self.name}/latex/{self.name}_irf_matching_plot.tex")
            f.fprintf(r'%% TeX eps-loader file generated by mom.run.m (Dynare).\n')
            f.fprintf('%% ' + datestr_now() + r'\n')
            f.fprintf(r' \n')
        g = self.gfx
        grey = [0.3, 0.3, 0.3]
        width = float(self.opt("figures.textwidth", 0.8))
        relative = self.opt_flag("relative_irf")
        for shock in sorted({s for _, s, _ in rows}):
            names = sorted({v for v, s, _ in rows if s == shock})
            nbplt, nr, nc, lr, lc, nstar = pltorg(len(names))
            fig = 0
            for jvar, var in enumerate(names, 1):
                per, val = [], []
                for p, v, _ in next(r for a, s, r in rows if a == var and s == shock):
                    p, v = np.ravel(farr(p), order="F"), np.ravel(farr(v), order="F")
                    per.append(p), val.append(np.repeat(v, len(p)) if len(v) == 1 else v)
                if jvar == 1 or not (fig - 1) * nstar < jvar <= fig * nstar:
                    fig += 1
                    g.figure(f"IRF matching shock to {shock} figure {fig}")
                plt = jvar - (fig - 1) * nstar
                g.subplot(*((lr, lc) if nbplt > 1 and fig == nbplt else (nr, nc)), plt)
                g.plot(np.concatenate(per), np.concatenate(val), "h", MarkerEdgeColor=grey, MarkerFaceColor=grey, MarkerSize=8)
                g.hold()
                g.plot(np.arange(1, T + 1), irfs[:, ids.index(endo.index(var)), m.exo_names.index(shock)], "-k", linewidth=2)
                g.plot([1, T], [0, 0], "-r", linewidth=1)
                g.xlim([1, T])
                g.title(f"${endo_tex[endo.index(var)]}$" if tex else var)
                if plt == nstar or jvar == len(names):
                    g.axes([0, 0, 1, 1])
                    g.legend(["Data", "Model"], location="southeast")
                    self._fig_save(self._graph_stem(f"_matched_irf_{shock}{fig}"))
                    if f is not None:
                        f.fprintf(r'\\begin{figure}[H]\n')
                        f.fprintf(r'\\centering \n')
                        f.fprintf(r'\\includegraphics[width=%2.2f\\textwidth]{%s_matched_irf_%s%s}\n', width * min(plt / nc, 1),
                                  self._graph_stem(""), shock, str(fig))
                        what = r'Relative impulse' if relative else r'Impulse'
                        f.fprintf(r'\\caption{' + what + r' response functions (orthogonalized shock to $%s$).}', shock)
                        f.fprintf(r'\\label{Fig:MatchedIRF:%s:%s}\n', shock, str(fig))
                        f.fprintf(r'\\end{figure}\n')
                        f.fprintf(r' \n')
        if f is not None:
            f.close()

    def _mom_save_results(self, est):
        """``save([M_.dname '/method_of_moments/' M_.fname '_mom_results.mat'], 'oo_', 'options_mom_', 'M_', 'estim_params_', 'bayestopt_')``."""
        omitted, data = [], {}
        for name, v in (("oo_", self.oo_), ("options_mom_", self.options_), ("M_", self.M_)):
            d = self._mat_host_struct(name, v, omitted)
            if d is not None:
                data[name] = d
        from .mh_files import _estim_params_struct
        data["estim_params_"] = _estim_params_struct(self)
        js = est.jscale()[0] if self._mom_uses_scale(est) else est.jscale_individual
        data["bayestopt_"] = {**self._bayestopt_dict(est), "jscale": np.asarray(js, float).reshape(-1, 1)}
        if omitted:
            data["pydyn_omitted"] = np.array(omitted, dtype=object).reshape(-1, 1)
        self._mom_write_mat(f"{self.name}_mom_results.mat", data)

    def _mom_uses_scale(self, est):
        return bool(est.prior.is_bayesian and (float(self.options_.get("mh_replic", 0.0)) > 0 or _true(self.options_.get("load_mh_file"))))


class _ModelView:
    """What a Python ``irf_matching_file`` receives beside the impulse responses: ``endo_names``, ``exo_names``, ``param_names``,
    ``params`` (a vector; ``param(name)`` one of them), ``Sigma_e`` and the steady state ``ys``."""

    def __init__(self, model, params, Sigma_e, ys):
        self.endo_names, self.exo_names, self.param_names = model.endo_names, model.exo_names, model.param_names
        self.params, self.Sigma_e, self.ys = params, Sigma_e, ys

    def param(self, name):
        return float(self.params[self.param_names.index(name)])

    def endo(self, name):
        return self.endo_names.index(name)

    def exo(self, name):
        return self.exo_names.index(name)


# ============================================================================================== cells <-> python
def _int_range(a, b):
    """The value of ``a:b``."""
    return _R().row(np.arange(int(a), int(b) + 1, dtype=float)) if int(b) >= int(a) else np.zeros((1, 0))


def _cell_rows(rows, ncol):
    """A cell array (rows x ncol) from tuples; ``{}`` when there are none."""
    if not rows:
        return Cell([], (0, 0))
    return Cell([r[j] for j in range(ncol) for r in rows], (len(rows), ncol))


def _cell_to_rows(c):
    if not isinstance(c, Cell) or not len(c.items):
        return []
    n, k = c.shape
    return [tuple(c.items[i + n * j] for j in range(k)) for i in range(n)]


def _irf_rows(c):
    """``M_.matched_irfs`` -> list of (variable, shock, [(periods, values, weights), ...])."""
    out = []
    for v, s, inner in _cell_to_rows(c):
        rows = _cell_to_rows(inner)
        if rows and all(isinstance(x, Cell) for r in rows for x in r):                # {[ {[1] [2] [3]}; ... ]}
            rows = [r2 for r in rows for x in r for r2 in _cell_to_rows(x)]
        out.append((str(v), str(s), [tuple(farr(x) for x in r) for r in rows]))
    return out


def _irf_weight_rows(c):
    return [(str(a), farr(b), str(s1), str(d), farr(e), str(s2), farr(w)) for a, b, s1, d, e, s2, w in _cell_to_rows(c)]


def _moment_rows(c):
    return [tuple(np.ravel(farr(x), order="F") for x in r) for r in _cell_to_rows(c)]


def _moments_cell(rows):
    R = _R()
    return _cell_rows([tuple(R.row(x) for x in r) for r in rows], 3)


def _deep(s):
    return Struct({k: _deep(v) if type(v) is not Struct and isinstance(v, Struct) or type(v) is Struct else v for k, v in s.items()})


def _importdata_ascii(path, R):
    import re
    number = r"[-+]?\d*[.]?\d+(?:[ed][-+]?\d+)?[ij]?"

    def num(t):
        t = t.strip()
        if re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([ed][-+]?\d+)?", t, re.I):
            return float(t.lower().replace("d", "e"))
        m = re.fullmatch(r"([-+]?)(inf|nan|na)", t, re.I)
        if m:
            return float(m.group(1) + m.group(2).lower()) if m.group(2).lower() == "inf" else np.nan
        return None
    lines = path.read_text(errors="replace").replace("\r\n", "\n").split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    delim, text, k = None, [], 0
    split = lambda t: re.split(" +", t.strip()) if delim == " " else t.split(delim) if delim else [t]          # noqa: E731
    for k, line in enumerate(lines):
        if delim is None:
            m = re.search(number + r"([^-+\d.deij])\1*" + number, line, re.I)
            delim = m.group(1) if m else None
        first = [num(t) for t in split(line)]
        if any(v is not None and v == v for v in first):
            break
        if k >= 25:
            raise Unsupported(f"importdata: no numbers in the first lines of {path.name}", "file")
        text.append(line)
    else:
        raise Unsupported(f"importdata: no numbers in {path.name}", "file")
    rows = []
    for line in lines[k:]:
        vals = [np.nan if not t.strip() else num(t) for t in split(line)]
        if any(v is None for v in vals) or len(vals) != len(first):
            raise Unsupported(f"importdata: {path.name} holds text or rows of different lengths below the header", "file")
        rows.append(vals)
    data = _ml.ret(np.array(rows, float))
    if not text:
        return data
    out = Struct(data=data, textdata=R.cellstr(text))
    heads = split(text[-1])
    if len(heads) == len(first):
        out["colheaders"] = R.cellstr(heads, column=False)
    return out


# ============================================================================================== small numerics
def _mat(a):
    return np.asarray(a, complex) if np.iscomplexobj(a) and np.any(a.imag) else _R().mat(np.real(a))


def _inverse_weights(W, diag):
    if diag is not None:
        with np.errstate(divide="ignore"):
            return np.diag(1.0 / diag)
    from . import reflapack as _rl
    try:
        return np.asarray(_rl.inv(W), float) if _rl.exact() else np.linalg.inv(W)
    except np.linalg.LinAlgError:
        return np.full(W.shape, np.inf)


def _logdet_chol(A, diagonal):
    """``2*sum(log(diag(chol(A))))``; None where ``chol`` fails."""
    from . import reflapack as _rl
    from .mom import chol_upper
    if diagonal:
        d = np.diag(A)
        if not np.all(d > 0):
            return None
        d = np.sqrt(d)
    else:
        U = chol_upper(A)
        if U is None:
            return None
        d = np.diag(U)
    if _rl.exact():
        s = 0.0
        for v in _rl.log(np.asarray(d, float)):
            s += float(v)
        return 2 * s
    return 2 * float(np.sum(np.log(d)))


def _scaled_inverse(hh):
    """``inv(hh./(hsd*hsd'))./(hsd*hsd')`` with ``hsd = sqrt(diag(hh))`` (complex where a diagonal element is negative)."""
    from .estimation import Estimation
    hh = np.asarray(hh, float)
    if np.all(np.diag(hh) >= 0):
        try:
            return Estimation.inverse_hessian(hh)
        except np.linalg.LinAlgError:
            return np.full(hh.shape, np.inf)
    hsd = np.sqrt(np.diag(hh).astype(complex))
    s = hsd[:, None] * np.conj(hsd)[None, :]
    try:
        return np.linalg.inv(hh / s) / s
    except np.linalg.LinAlgError:
        return np.full(hh.shape, np.inf)


def _stderr(V):
    from .mom import sqrt_diag
    return sqrt_diag(V)
