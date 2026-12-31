# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Helpers for options written in the .mod file: defaults taken from it, and warnings for options
that a pydyn function does not act on (so that nothing that would change results is dropped silently)."""
from __future__ import annotations

import contextlib
import functools
import json
import re
import warnings
from operator import is_ as _is
from pathlib import Path

import numpy as np

#: options that only affect what Dynare prints, plots or stores
COSMETIC = {
    "nograph", "nodisplay", "graph_format", "noprint", "nocorr", "nomoments", "nofunctions", "tex",
    "nodecomposition", "contemporaneous_correlation", "TeX", "no_graph.posterior", "no_graph.shock_decomposition",
    "nodiagnostic", "console_mode", "silent_optimizer", "debug", "plot_priors",
    "no_graph.plot_shock_decomposition",
    "graph_save_formats", "irf_plot_threshold", "dirname", "verbosity", "simul.debug",
}


class UnsupportedOptionWarning(UserWarning):
    pass


#: statements whose options accumulate in Dynare's options_ in file order: a later statement
#: (of any of these kinds) only overrides the options it sets
ACCUMULATED_OPTIONS = ("steady", "check", "stoch_simul", "estimation", "calib_smoother")

STOCH_KINDS = ("check", "stoch_simul", "estimation", "calib_smoother")
STEADY_KINDS = ("steady", "check")

_FIXED = (str, int, float, bool, np.float64, np.bool_, np.int64)

_MISSING = object()


def _kept(model, kinds):
    """What :func:`accumulated` gives for ``kinds``, kept on the model: ``(marks, options, derived)``.  ``marks`` lists every object the
    result comes from (the statements' dicts with their keys and values, ``model.options[kind]``, the options as parsed, the writes of
    MATLAB lines to options_, which :func:`derived` values may read): it is compared
    object by object at each call, so any option set, replaced or removed by hand is noticed.  ``derived`` holds what callers
    work out of these options alone (:func:`derived`)."""
    seq, options, parsed = getattr(model, "options_sequence", None), model.options, getattr(model, "_options_parsed", None) or {}
    marks = [seq, options, *getattr(model, "matlab_options_log", ())]
    if seq:
        marks += seq
        for kind, opts in seq:
            if kind in kinds:
                marks += opts
                marks += opts.values()
    for kind in kinds:
        for o in (options.get(kind), parsed.get(kind)):
            marks.append(o)
            if o:
                marks += o
                marks += o.values()
    memo = model.__dict__.get("_options_memo")
    if memo is None:
        memo = model.__dict__["_options_memo"] = {}
    kept = memo.get(kinds)
    if kept is None or len(kept[0]) != len(marks) or not all(map(_is, kept[0], marks)):
        kept = memo[kinds] = (marks, _accumulate(model, kinds), {})
    return kept


def derived(model, kinds, name, compute):
    """``compute()``, kept until an option of ``kinds`` or a MATLAB option changes (for values that depend on these only).  Not kept when
    an option is an object that can change in place (a list, an array)."""
    _, opts, d = _kept(model, kinds)
    if name not in d and not all(v is None or type(v) in _FIXED for v in (*opts.values(), *(w[2] for w in getattr(model, "matlab_options_log", ())))):
        return compute()
    if name not in d:
        d[name] = compute()
    return d[name]


def accumulated(model, kinds) -> dict:
    """Dynare's options_ as the statements of ``kinds`` leave it (:func:`_accumulate`), a new dict; worked out again only when an option
    has changed (:func:`_kept`)."""
    if type(kinds) is not tuple:
        return _accumulate(model, kinds)
    return dict(_kept(model, kinds)[1])


def _accumulate(model, kinds) -> dict:
    """Dynare's options_ as the statements of ``kinds`` leave it: their options merged in file
    order (model.options_sequence). Options changed in ``model.options[kind]`` after the model was
    loaded take precedence; a kind whose options were emptied (``model.options[kind] = {}``) does
    not contribute."""
    seq = getattr(model, "options_sequence", None)
    if seq is None:                                       # a model built without the statement list
        out = {}
        for kind in kinds:
            out.update(model.options.get(kind, {}))
        return out
    parsed = getattr(model, "_options_parsed", {})
    out = {}
    for kind, opts in seq:
        if kind in kinds and model.options.get(kind):
            out.update(opts)
    for kind in kinds:
        cur, base = model.options.get(kind) or {}, parsed.get(kind, {})
        out.update({k: v for k, v in cur.items() if base.get(k, _MISSING) is not v})
    return out


def stoch_options(model) -> dict:
    """Options of the model's solution commands as Dynare's options_ holds them after the .mod file:
    those of check, stoch_simul, estimation and calib_smoother accumulated in file order."""
    return accumulated(model, STOCH_KINDS)


def steady_options(model) -> dict:
    """Options of the steady-state computation: those of steady and check (which takes the steady
    options) accumulated in file order, as in Dynare's options_."""
    return accumulated(model, STEADY_KINDS)


def qz_criterium(model, value=None, default=1.0 + 1e-6, opts=None) -> float:
    """options_.qz_criterium (``opts``: the options of :func:`stoch_options` when the caller has them)."""
    if value is not None:
        return float(value)
    v = (_kept(model, STOCH_KINDS)[1] if opts is None else opts).get("qz_criterium")
    if v is None:                                         # options_.qz_criterium = ... written by MATLAB lines of the .mod file
        v = matlab_option(model, "qz_criterium", default=default)
    return float(v)


def qz_zero_threshold(model, default=None, opts=None):
    """options_.qz_zero_threshold as the .mod file's statements (or MATLAB lines) left it; None: Dynare's default 1e-6."""
    v = (_kept(model, STOCH_KINDS)[1] if opts is None else opts).get("qz_zero_threshold")
    if v is None:
        v = matlab_option(model, "qz_zero_threshold", default=default)
    return None if v is None else float(v)


def check_names(given, known, what: str, error=TypeError, hint: str = "") -> None:
    """``error`` for the names of ``given`` that are not in ``known``, with the known names that look like them.  For the
    options a Python caller passes: a misspelt name must not pass silently."""
    known = list(known)
    have = set(known)
    wrong = [k for k in given if k not in have]
    if not wrong:
        return
    import difflib
    said = []
    for k in wrong:
        near = difflib.get_close_matches(str(k), [str(x) for x in known], n=3, cutoff=0.6)
        said.append(f"'{k}'" + (" (did you mean " + " or ".join(f"'{x}'" for x in near) + "?)" if near else ""))
    raise error(f"{what}: unknown option{'s' if len(said) > 1 else ''} {', '.join(said)}" + (f". {hint}" if hint else ""))


def warn_once(model, message: str, stacklevel: int = 3) -> None:
    seen = model.__dict__.setdefault("_warned", set())
    if message not in seen:
        seen.add(message)
        warnings.warn(message, UnsupportedOptionWarning, stacklevel=stacklevel)


def warn_unused(model, statement: str, honoured, what: str, extra=()) -> list:
    """Warn (once per model) about options of ``statement`` that ``what`` does not act on."""
    opts = dict(model.options.get(statement, {}))
    unused = sorted(k for k in opts if k not in set(honoured) | COSMETIC | set(extra))
    from .dynare_bugs import in_dynare_run
    if unused and not in_dynare_run():                 # pydyn.dynare() refuses or names each option itself
        warn_once(model, f"{what} does not act on these {statement} options from the .mod file: "
                         f"{', '.join(unused)}", stacklevel=4)
    return unused


@contextlib.contextmanager
def linear_rules(model):
    """Inside, the linear functions accept an OccBin model and use the rules of its reference regime: pydyn.dynare() for the commands
    that do so in Dynare (it says so)."""
    d = model.__dict__
    old = d.get("_linear_rules_ok", False)
    d["_linear_rules_ok"] = True
    try:
        yield
    finally:
        d["_linear_rules_ok"] = old


def refuse_occbin(model, what: str) -> None:
    if getattr(model, "occbin_constraints", None) and not getattr(model, "_linear_rules_ok", False):
        raise NotImplementedError(
            f"{what} is linear and would ignore the model's occbin_constraints (it would use the reference "
            "regime only). Use pydyn.occbin_estimation.OccbinEstimation for estimation and "
            "pydyn.occbin_filter.occbin_smoother for smoothing. To run the linear version deliberately, "
            "set model.occbin_constraints = [] first.")


# ------------------------------------------------------------------ options_ written by MATLAB code in the .mod file
#: ``options_.<path> = value;`` lines of the .mod file are stored in ``model.matlab_options`` (with the position of each
#: write in ``model.matlab_options_log``). These dotted paths are the ones pydyn acts on, with the function that does;
#: any other non-cosmetic field written by MATLAB code gets an UnsupportedOptionWarning when the file is loaded.
from .obc_options import ALL_FIELDS as _OBC_FIELDS      # noqa: E402  (numpy only)

#: flags and numbers of the perfect foresight commands that MATLAB lines may set (see perfect_foresight._resolve_options)
PF_MATLAB_FLAGS = ("linear_approximation", "endogenous_terminal_period", "no_homotopy", "lmmcp.status", "simul.endval_steady",
                   "simul.endval_steady_nocheck", "simul.robust_lin_solve", "simul.allow_nonfinite_values",
                   "simul.check_jacobian_singularity", "simul.homotopy_initial_step_size", "simul.homotopy_min_step_size",
                   "simul.homotopy_max_completion_share", "simul.homotopy_step_size_increase_success_count",
                   "simul.homotopy_linearization_fallback", "simul.homotopy_marginal_linearization_fallback", "simul.steady_tolf",
                   "simul.steady_tolx", "simul.steady_maxit", "simul.steady_solve_algo", "pfwee.constant_simulation_length", "periods")
HONOURED_MATLAB_OPTIONS = {
    "initial_date": "q2a",                            # the dates of plot_shock_decomposition with type or realtime
    "plot_shock_decomp.q2a": "q2a",                  # the annual squeeze of the figures (pydyn/q2a.py)
    "shock_decomp.forecast_periods": "smoother",     # pydyn's own: periods added after the sample (pydyn/forecast_decomp.py)
    "smc_posterior_mode_estimation": "results_est",
    "DynareRandomStreams.seed": "results",          # the seed of the chains and samplers (results.py)
    **{f: "perfect_foresight" for f in PF_MATLAB_FLAGS if f != "periods"},
    # OBC methods behind the OccBin commands (pydyn/occbin.py, occbin_estimation.py read these native lines)
    **{f"occbin.{f}": ("occbin_estimation" if f == "obc_horizon_max" else "occbin")
       for f in _OBC_FIELDS},
    "occbin.filter.periodic_solution_state": "occbin_estimation",       # pydyn's (bug pkf-cycle-two-states)
    **{f"occbin.{f}.max_rule_size": "occbin" for f in ("likelihood", "smoother", "simul")},      # pydyn's (occbin.Occbin.rule_limit)
    # the ensemble Kalman filter of a smooth second-order model (pydyn/nonlinear_estimation.py)
    **{f"particle.{f}": "nonlinear_estimation" for f in ("enkf", "enkf_members", "enkf_update", "enkf_draws", "enkf_moment_matching",
                                                        "enkf_orthogonal", "enkf_seed", "enkf_unbiased", "enkf_rotation", "enkf_max_failures",
                                                        "enkf_density", "enkf_clip", "enkf_guided_start", "enkf_start_periods")},
    # observation_trends, heteroskedastic_filter and endogenous_prior at order > 1 (pydyn/nonlinear_options.py)
    "particle.heteroskedastic_expectations": "nonlinear_estimation", "particle.endogenous_prior_variances": "nonlinear_estimation",
    "endogenous_prior_observations": "estimation", "endogenous_prior_finite_sample": "estimation",       # pydyn/endogenous_prior.py
    "endogenous_prior_lags": "estimation",
    "stack_solve_algo": "perfect_foresight", "solve_algo": "perfect_foresight", "dynatol.f": "perfect_foresight",
    "dynatol.x": "perfect_foresight", "simul.maxit": "perfect_foresight", "lmmcp.TolFun": "perfect_foresight",
    "load_results_after_load_mh": "estimation", "solve_tolf": "steady_state", "solve_tolx": "steady_state",
    "qz_criterium": "first_order, moments", "qz_zero_threshold": "first_order", "forecast_replic": "forecast", "instruments": "steady-state files, ramsey",
    "jacobian_flag": "dynare_solve",
    "solve_randomize_initial_guess": "dynare_solve", "analytic_Hessian": "estimation", "conditional_likelihood.order": "estimation",
    "initialize_estimated_parameters_with_the_prior_mode": "estimation", "marginal_data_density.harmonic_mean.tolerance": "estimation",
    "mc_marginal_density": "model_comparison", "simul.incomplete_lu": "perfect_foresight",
    "partial_information_measurement_error": "stoch_simul(partial_information)",       # pydyn's own
    "irf_shock_alone": "heterogeneity_simulate",                                        # pydyn's own
    "palette": "palettes", "palettes": "palettes", "palette_pins": "palettes",          # pydyn's own: the colours of figures
}
#: fields that only select what is printed, plotted or saved, or that the .mod file's own MATLAB code reads back
MATLAB_COSMETIC = COSMETIC | {"nograph", "nodisplay", "console_mode", "TeX", "tex", "dirname"}


class UnhonouredOption(Exception):
    """A field of options_ that pydyn would have to ignore."""


#: (class, reason, fields of options_): the fields Dynare 7.2 knows (pydyn/data/dynare_option_fields.json) that pydyn does not
#: act on.  Every other field of that file is one pydyn reads.  ``display``: only what is shown, drawn or how fast;
#: ``noeffect``: Dynare has no use for it either; ``refused``: it can change results or saved files.
UNREAD_OPTIONS = (
    ('display', 'figures and graph files only',
     "SpectralDensity.plot XTick XTickLabel figures graph_format graph_save_formats graph_save_formats.eps "
     "graph_save_formats.fig graph_save_formats.pdf graphics.line_types graphics.line_width "
     "initial_condition_decomp.colormap initial_condition_decomp.detail_plot initial_condition_decomp.graph_format "
     "initial_condition_decomp.max_nrows initial_condition_decomp.nodisplay initial_condition_decomp.type "
     "irf_opt.irf_shock_graphtitles plot_shock_decomp.colormap "
     "plot_shock_decomp.max_nrows plot_shock_decomp.nodisplay plot_shock_decomp.screen_shocks shock_decomp.colormap"),
    ('display', 'printing only',
     "cmaes.DispFinal cmaes.DispModulo console_mode occbin.simul.debug dr_display_tol ep.debug ep.verbosity "
     "gmhmaxlik.console_mode gmhmaxlik.silent nofunctions nointeractive "
     "particleswarm.Display particleswarm.DisplayInterval simpsa.DISPLAY timing warning_for_steadystate"),
    ('display', 'speed and memory only',
     "ep.parallel ep.use_bytecode kalman_filter_mex parallel parallel_info parallel_info.RemoteTmpFolder "
     "parallel_info.isHybridMatlabOctave parallel_info.leaveSlaveOpen parallel_info.parallel_recover "
     "parallel_info.use_pct.estimation.dime parallel_info.use_pct.estimation.sampler "
     "parallel_info.use_pct.estimation.smc_initialization parallel_info.use_psexec particleswarm.UseParallel "
     "particleswarm.UseVectorized threads.k_order_perturbation threads.kronecker.sparse_hessian_times_B_kronecker_C "
     "threads.local_state_space_iteration_2 threads.local_state_space_iteration_3 "
     "threads.local_state_space_iteration_k threads.pardiso threads.perfect_foresight_block_problem "
     "threads.perfect_foresight_problem use_dll"),
    ('noeffect', 'Dynare 7.2 lists it in its defaults or writes it, and reads it nowhere',
     "heterogeneity.rouwenhorst.grid_size heterogeneity.rouwenhorst.max_iter ParamSubSet SpectralDensity.cutoff SpectralDensity.sdl bayesian_th_moments "
     "conditional_variance_decomposition_dates current_optimizer "
     "identification_check_endogenous_params_with_no_prior irf_opt.diagonal_only irf_opt.irf_shocks "
     "irf_opt.stderr_multiples lcppath.A lcppath.b lcppath.mu0 lcppath.t minimal_solving_period nonlinear_filter "
     "number_of_grid_points_for_kde one_step one_step.gradient one_step.hessian one_step.outer_product "
     "risky_steadystate rwgmh.init_scale rwgmh.scale_chain rwgmh.scale_shock timeless vector_output"),
    ('noeffect', 'under Octave Dynare leaves it empty and nothing reads it', "DynareRandomStreams.global_stream"),
    ('refused', 'Dynare acts on it and pydyn does not read it',
     "DynareRandomStreams.algo ep.accuracy "
     "ep.accuracy.stochastic.order likelihood_base_value mcppath mcppath.A mcppath.b mcppath.lb mcppath.mu0 "
     "mcppath.t mcppath.ub occbin.write_regimes.filename "
     "prior_restrictions prior_restrictions.routine prior_restrictions.status "
     "simul.first_simulation_period.freq simul.first_simulation_period.time simul.last_simulation_period.freq "
     "simul.last_simulation_period.time steadystate_flag"),
    ('noeffect', 'Dynare 7.2 never uses what a MATLAB line writes there: it reads it nowhere or sets it itself first',
     "ep.replic_nbr ep.stochastic.method global_init_file irf_matching_file.path lmmcp.lb lmmcp.ub "
     "marginal_data_density number_of_observed_variables obs_nbr occbin.shock_decomp.i_var occbin.simul.irfshock "
     "plot_shock_decomp.endo_names plot_shock_decomp.endo_names_tex "
     "plot_shock_decomp.filepath plot_shock_decomp.initval "
     "plot_shock_decomp.orig_varlist plot_shock_decomp.steady_state plot_shock_decomp.zfull trunc opt_gsa "
     "opt_gsa.alpha2_stab opt_gsa.lik_only opt_gsa.load_stab opt_gsa.morris opt_gsa.ppost opt_gsa.pprior "
     "opt_gsa.pvalue_corr opt_gsa.pvalue_ks opt_gsa.useautocorr options_ident options_ident.ar "
     "options_ident.load_ident_files options_ident.useautocorr "
     ""),
    ('noeffect', "Dynare's MS-SBVAR toolbox sets it itself before it reads it, or reads it nowhere (docs/MS_SBVAR.md)",
     "ms.VAR_parameters_file ms.banact ms.eq_cms ms.eq_ms ms.free_param_file ms.indxgdls ms.log_var ms.mh_file ms.ncms "
     "ms.noptions_.ms.nlags ms.percent_var ms.tlindx ms.tlnumber ms.varlist ms.vlist"),
    ('refused', "an optimiser setting that pydyn's port does not read",
     "cmaes.Resume "
     "saopt.maximizer_indicator "
     "solveopt.minimizer_indicator"),
    ('refused', "pydyn takes it from the model block's options only",
     "block bytecode"),
    ('refused', "identification reads it if a MATLAB line sets it before the command",
     "opt_gsa.identification"),
    ('noeffect', "Dynare 7.2 sets a default for it and reads it nowhere",
     "occbin.filter.particle.empirical_data_density.kernel_density occbin.filter.particle.initial_state_ergodic_simul "
     "occbin.filter.particle.number_of_shocks_per_particle occbin.filter.particle.state_draws "
     "occbin.posterior_importance_sampling.status"),
    ('noeffect', "Dynare 7.2 sets a default for it, and none of its commands reads it (the figures of OccBin's own toolbox are not part of it)",
     "occbin.plot_shock_decomp.T0 occbin.plot_shock_decomp.TINIT occbin.plot_shock_decomp.add_steadystate "
     "occbin.plot_shock_decomp.add_zero_line occbin.plot_shock_decomp.decomp_type occbin.plot_shock_decomp.figure_size "
     "occbin.plot_shock_decomp.graph_line occbin.plot_shock_decomp.graph_regime occbin.plot_shock_decomp.graph_simul "
     "occbin.plot_shock_decomp.graph_simul_zoom occbin.plot_shock_decomp.graph_zoom occbin.plot_shock_decomp.grid "
     "occbin.plot_shock_decomp.init_names_ occbin.plot_shock_decomp.lw occbin.plot_shock_decomp.mystyles "
     "occbin.plot_shock_decomp.ncol occbin.plot_shock_decomp.no_legend occbin.plot_shock_decomp.no_others "
     "occbin.plot_simul.add_steadystate occbin.plot_simul.add_vertical_line occbin.plot_simul.cutoff "
     "occbin.plot_simul.figure_size occbin.plot_simul.labels occbin.plot_simul.legend occbin.plot_simul.length_simul "
     "occbin.plot_simul.linewidth occbin.plot_simul.log_normalize_graph occbin.plot_simul.marg_h occbin.plot_simul.my_dir "
     "occbin.plot_simul.mycolors occbin.plot_simul.mystst_simul_pos occbin.plot_simul.mystyles occbin.plot_simul.ncols "
     "occbin.plot_simul.normalization_point occbin.plot_simul.nrows occbin.plot_simul.print_emf occbin.plot_simul.scale_y "
     "occbin.plot_simul.scale_y1 occbin.plot_simul.scale_y2 occbin.plot_simul.simulname occbin.plot_simul.subplot_gap "
     "occbin.plot_simul.threshold occbin.plot_simul.timeaxis occbin.plot_simul.use_grid occbin.shock_decomp.additive "
     "occbin.shock_decomp.check_ahead_periods occbin.shock_decomp.conditional_only occbin.shock_decomp.curb_retrench "
     "occbin.shock_decomp.init2shocks occbin.shock_decomp.init_in_others occbin.shock_decomp.init_total "
     "occbin.shock_decomp.main_effect occbin.shock_decomp.main_effect_init occbin.shock_decomp.maxit occbin.shock_decomp.periods "
     "occbin.shock_decomp.shocks_only occbin.shock_decomp.total_effect occbin.simul.restrict_state_space "
     "occbin.forecast.debug_flag"),
    ('refused', 'the particle swarm optimiser is not ported',
     "particleswarm.FunValCheck particleswarm.FunctionTolerance particleswarm.HybridFcn particleswarm.InertiaRange "
     "particleswarm.MaxIterations particleswarm.MaxStallIterations particleswarm.MaxStallTime particleswarm.MaxTime "
     "particleswarm.MinNeighborsFraction particleswarm.ObjectiveLimit"),
)


@functools.lru_cache(maxsize=None)
def _option_tables():
    """``(fields Dynare knows, {field pydyn does not act on: (class, reason)})``."""
    known = frozenset(json.loads((Path(__file__).parent / "data" / "dynare_option_fields.json").read_text()))
    return known, {f: (cls, reason) for cls, reason, fields in UNREAD_OPTIONS for f in fields.split()}


def classify_matlab_option(path):
    """What becomes of ``options_.<path> = value;`` written by a MATLAB line: None when pydyn acts on the field, else
    ``(class, reason)`` with the classes of :data:`UNREAD_OPTIONS` or ``unknown`` (neither Dynare nor pydyn knows it)."""
    if path in HONOURED_MATLAB_OPTIONS or path.startswith("particle.") \
            or any(path.startswith(h + ".") for h in HONOURED_MATLAB_OPTIONS):
        return None
    known, unread = _option_tables()
    if path in unread:
        return unread[path]
    if path in known or any(f.startswith(path + ".") for f in known):
        return None
    return "unknown", "neither Dynare 7.2 nor pydyn knows this field"


#: fields read through :func:`matlab_option` by code that has only the model: what a command line of pydyn.dynare() writes to the live
#: options_ is copied to model.matlab_options_log for these
MIRRORED = ("solve_randomize_initial_guess", "analytic_Hessian", "conditional_likelihood.order",
            "initialize_estimated_parameters_with_the_prior_mode", "marginal_data_density.harmonic_mean.tolerance")


def _mirror(model, path, value):
    log = getattr(model, "matlab_options_log", None)
    if log is None:
        return
    head, *rest = path.split(".")
    for r in reversed(rest):
        value = {r: value}
    log.append((-1, head, value))


def check_matlab_option_writes(model, changed) -> None:
    """pydyn.dynare(): ``changed`` holds ``(path, was_there, new value)`` for the fields of options_ that a MATLAB line has just
    given another value.  A field that could change results is refused; the others that pydyn does not act on are said once."""
    for path, was_there, value in changed:
        if path in MIRRORED:
            _mirror(model, path, value)
        found = classify_matlab_option(path)
        if found is None:
            continue
        cls, reason = found
        if cls == "refused":
            if not was_there and (value is False or getattr(value, "size", 1) == 0):
                continue                                    # an absent field is off, or empty, to begin with
            raise UnhonouredOption(f"options_.{path} is set by a MATLAB line, and pydyn does not act on it: {reason}. It "
                                   "could change results or saved files, so pydyn stops instead of ignoring it (remove the line)")
        if cls == "unknown":
            text = f"options_.{path}: {reason}; the value is kept for MATLAB code that reads it back"
        elif cls == "noeffect":
            text = f"options_.{path} is ignored: {reason}"
        else:
            text = f"options_.{path} is ignored by pydyn: it affects {reason}"
        warn_once(model, f"MATLAB code in the .mod file: {text}", stacklevel=5)


def _leaves(prefix, value):
    """Dotted paths of the leaves of a (nested) struct value."""
    if isinstance(value, dict) and value:
        for k, v in value.items():
            yield from _leaves(f"{prefix}.{k}", v)
    else:
        yield prefix


def matlab_option(model, path, before=None, default=None):
    """Value of ``options_.<path>`` as the MATLAB lines of the .mod file left it, taking the writes made before the
    Dynare statement with index ``before`` in ``model.statements`` (None: all writes; the position of a write is the
    index of the last Dynare statement run before it, so a write between ``perfect_foresight_setup`` and
    ``perfect_foresight_solver`` counts for the solver and one after the solver does not)."""
    head, *rest = path.split(".")
    value, found = None, False
    for k, name, v in getattr(model, "matlab_options_log", ()):
        if name == head and (before is None or k < before):
            value, found = v, True
    if not found:
        return default
    for r in rest:
        if isinstance(value, dict) and r in value:
            value = value[r]
        else:
            return default
    return default if value is None else value


def written_matlab_options(model, before=None) -> list:
    """The dotted names ``x`` of the ``options_.x = ...`` lines that the user's file itself holds, in the order written
    (``matlab_options`` also holds the defaults of the structs a session fills, such as ``particle``).  ``before``: a statement of
    ``model.statements``; only the lines above it."""
    found = {}
    for st in getattr(model, "statements", ()):
        if st is before:
            break
        if st.get("statementName") == "native":
            for hit in re.finditer(r"(?:^|[;,])\s*options_\.([A-Za-z]\w*(?:\.\w+)*)\s*=(?!=)", str(st.get("string", "")), re.M):
                found[hit.group(1)] = None
    return list(found)


def last_statement_index(model, *names):
    """Index in ``model.statements`` of the last statement called one of ``names`` (None if there is none)."""
    idx = None
    for i, st in enumerate(model.statements):
        if st.get("statementName") in names:
            idx = i
    return idx


def warn_unhonoured_matlab_options(model) -> list:
    """Warn (once per model) about fields of options_ written by MATLAB code of the .mod file that no pydyn function acts
    on: Dynare's commands would have used them, pydyn's would not. Returns the sorted list of dotted paths."""
    final = {}
    for _, name, v in getattr(model, "matlab_options_log", ()):
        final[name] = v
    bad = set()
    read = ()
    if getattr(model, "occbin_constraints", None):                 # OccbinEstimation and its smoother read these (occbin_filter.matlab_lines)
        from .occbin_filter import DEFAULTS
        read = {"occbin." + k for k in DEFAULTS if not k.startswith("simul.")}
    for name, v in final.items():
        if name in MATLAB_COSMETIC:
            continue
        for leaf in _leaves(name, v):
            if leaf in HONOURED_MATLAB_OPTIONS or leaf in MATLAB_COSMETIC or leaf in read:
                continue
            if any(leaf.startswith(h + ".") for h in HONOURED_MATLAB_OPTIONS):
                continue
            bad.add(leaf)
    bad = sorted(bad)
    unknown = [b for b in bad if (classify_matlab_option(b) or ("",))[0] == "unknown"]
    if unknown:
        warn_once(model, "MATLAB code in the .mod file sets " + ", ".join("options_." + b for b in unknown) + ": neither Dynare "
                  "nor pydyn knows these fields (the values are kept for MATLAB code that reads them back)", stacklevel=6)
    if set(bad) - set(unknown):
        warn_once(model, "MATLAB code in the .mod file sets " + ", ".join("options_." + b for b in bad if b not in unknown)
                  + ": pydyn does "
                  "not act on these fields (it keeps the values for MATLAB code that reads them back), so Dynare commands "
                  "that would use them run with their defaults or their own options", stacklevel=6)
    return bad
