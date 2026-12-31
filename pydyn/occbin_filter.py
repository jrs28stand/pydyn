# This file is part of pydyn. It is a Python port, modified in 2026, of these files of Dynare 7.2:
#   matlab/+occbin/IVF_core.m, matlab/+occbin/match_function.m (public domain: Pablo Cuba-Borda, Luca
#     Guerrieri, Matteo Iacoviello and Molin Zhong, adapted for Dynare by the Dynare Team);
#   matlab/+occbin/map_regime.m (public domain: Luca Guerrieri and Matteo Iacoviello, adapted by the
#     Dynare Team);
#   matlab/+occbin/{IVF_posterior, kalman_update_engine, kalman_update_algo_1, kalman_update_algo_3,
#     DSGE_smoother, check_regimes, backward_map_regime, shock_decomposition,
#     squeeze_shock_decomposition, write_regimes_to_xls, set_default_options, setup, set_option}.m,
#   matlab/kalman/likelihood/missing_observations_kalman_filter.m (OccBin branch),
#   matlab/kalman/missing_DiffuseKalmanSmootherH3_Z.m and matlab/kalman/DsgeSmoother.m (OccBin
#     branches), the OccBin parts of matlab/estimation/dsge_likelihood.m
#     (Copyright (C) Dynare Team, GPL-3.0-or-later);
#   matlab/optimization/csolve.m (Copyright (C) 1993-2007 Christopher Sims, 2007-2023 Dynare Team,
#     GPL-3.0-or-later).
# Released under the GNU General Public License, version 3 or later; see LICENSE. No warranty.
"""Likelihood of models with occasionally binding constraints (OccBin), after Dynare 7.2.

Two filters, both built on the piecewise-linear solution of :class:`pydyn.occbin.Occbin`:

* the **inversion filter** (Cuba-Borda, Guerrieri, Iacoviello and Zhong 2019; Dynare's
  ``IVF_core``/``IVF_posterior``): as many shocks as observed variables and no measurement error;
  in each period the shocks that reproduce the observations are found through the piecewise-linear
  solution (Newton iterations of ``csolve``), and the likelihood is the shock density times the
  Jacobian of the shock-to-observable map;
* the **piecewise Kalman filter** (Giovannini, Pfeiffer and Ratto 2021; Dynare's
  ``missing_observations_kalman_filter`` with ``kalman_update_engine``/``kalman_update_algo_1``):
  the Kalman update of each period is iterated with the regime-dependent transition implied by the
  smoothed shocks until the regime is consistent.

Also: the OccBin smoother (:func:`occbin_smoother`, Dynare's ``occbin.DSGE_smoother``), the OccBin
shock decomposition (:func:`occbin_shock_decomposition`), the regime table of
``occbin_write_regimes`` (:func:`regime_table`) and plotting data (:func:`plot_data`).
:class:`pydyn.occbin_estimation.OccbinEstimation` wraps them for estimation.

Regimes are written as Dynare's ``regime_history`` entries: one ``(regime, regimestart)`` pair of
tuples per constraint, e.g. ``(((0, 1, 0), (1, 3, 5)),)`` for one constraint binding in periods 3 and 4.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import options as _opt
from .dynare_bugs import dynare_bug
from .kalman import _rcond
from .occbin import Occbin, OccbinError, OccbinExplosionError, check_rule_size

LOG2PI = np.log(2 * np.pi)

class PeriodicSolutionWarning(UserWarning):
    """The piecewise Kalman filter or smoother accepted a period in which the search for the regime cycled (``filter.periodic_solution``)."""


#: ``filter.periodic_solution_state`` (pydyn's own option), the filtered state of a period whose regime search cycled: 'dynare' as Dynare
#: 7.2 (kalman_update_algo_1.m / _3.m leave that of the solver run made before the last update), 'last_update' that of the last update
#: (docs/DYNARE_BUGS.md, pkf-cycle-two-states)
PERIODIC_SOLUTION_STATES = ("dynare", "last_update")


def periodic_solution_state(options, model) -> str:
    """The checked value of ``filter.periodic_solution_state``."""
    v = options.get("filter.periodic_solution_state", "dynare")
    if not isinstance(v, str) or v not in PERIODIC_SOLUTION_STATES:
        raise ValueError(f"filter.periodic_solution_state must be 'dynare' or 'last_update', not {v!r}")
    if v != "dynare" and getattr(model, "_replicate_dynare_bugs", False):
        raise ValueError("filter.periodic_solution_state = 'last_update' is not Dynare's: it cannot be combined with replicate_dynare_bugs=True")
    return v


def period_names(periods, first_date=None, most=10) -> str:
    """'2009Q1, 2009Q3' (or the periods' numbers), at most ``most`` of them and then "and n more"."""
    shown = [str(int(t)) if first_date is None else str(first_date + (int(t) - 1)) for t in periods[:most]]
    return ", ".join(shown) + (f" and {len(periods) - most} more" if len(periods) > most else "")


def data_date(first_date):
    """``first_date``, or None where the data have no dates (dseries then counts from 1Y)."""
    return None if first_date is None or (first_date.freq == 1 and first_date.time < 1000) else first_date


def periodic_solution_warning(model, periods, first_date, options, ppf=False, final=False):
    """Say, once per model, that the filter or smoother accepted periods whose regime search cycled.  Nothing under
    ``replicate_dynare_bugs``.  ``ppf``: Dynare's OccBin particle filter.  ``final``: the parameter vector is the given one, so this is
    the result (else it may be one of the many an estimation tries)."""
    key = f"_{'ppf' if ppf else 'pkf'}_cycle_said{'_final' if final else ''}"
    if not len(periods) or getattr(model, "_replicate_dynare_bugs", False) or model.__dict__.get(key):
        return
    model.__dict__[key] = True
    from .dynare_bugs import warn_outer
    first_date = data_date(first_date)
    last = periodic_solution_state(options, model) == "last_update"
    state = ("You chose filter.periodic_solution_state = 'last_update': the filtered state there is pydyn's, not Dynare's; this is not "
             "supported by theory and can still be far off." if last else
             "Dynare's result, which is what you have, can be off by many log points in and after these periods, above all with little data.")
    who = ("Dynare's OccBin particle filter (ppf): the search for the regime cycled (a periodic solution), in its piecewise Kalman filter "
           "pass or in the updates of particles," if ppf else
           "piecewise Kalman filter: the search for the regime cycled (a periodic solution)")
    which = ("This is the result at the given parameter vector: it has such periods. " if final else
             "(This is the first case: in an estimation it need not be the result, since many parameter vectors are tried"
             + ("" if ppf else "; pydyn counts them and reports at the end of the mode search and of the chains") + ".) ")
    warn_outer(
        f"{who} in period(s) {period_names(periods, first_date)}{'' if first_date is not None else ' (counted from the first observation)'}. "
        f"No regime there agrees with the data. {state} {which}Best avoid it: look at the parameters, the data in those periods "
        "and the sample. filter.periodic_solution = false rejects such parameter vectors, as in the paper behind the filter (Giovannini, "
        "Pfeiffer and Ratto 2021); compare with obc_filter='particle'"
        f"{'' if last else chr(59) + ' or try filter.periodic_solution_state = ' + chr(39) + 'last_update' + chr(39)}. "
        "See docs/DYNARE_BUGS.md, #dynare-bug-pkf-cycle-two-states.", PeriodicSolutionWarning)


# ====================================================================== options
#: set_default_options.m, flags 'likelihood', 'filter', 'smoother', 'simul' (the fields used here)
DEFAULTS = {
    # likelihood
    "likelihood.brute_force_regime_guess": True,
    "likelihood.brute_force_extra_regime_guess": True,
    "likelihood.curb_retrench": False,
    "likelihood.first_period_binding_regime_allowed": 1,
    "likelihood.first_period_occbin_update": 1,
    "likelihood.IF_likelihood": False,
    "likelihood.init_binding_indicator": None,
    "likelihood.init_regime_history": None,
    "likelihood.inversion_filter": False,
    "likelihood.IVF_shock_observable_mapping": None,
    "likelihood.loss_function_regime_guess": False,
    "likelihood.maxit": 30,
    "likelihood.max_number_of_iterations": 10,
    "likelihood.max_check_ahead_periods": np.inf,
    "likelihood.max_rule_size": 1e10,                # pydyn's own (Occbin.rule_limit)
    "likelihood.number_of_initial_periods_with_extra_regime_guess": 0,
    "likelihood.periods": 3,
    "likelihood.check_ahead_periods": 200,
    "likelihood.periodic_solution": False,
    "likelihood.restrict_state_space": True,
    "likelihood.use_updated_regime": True,
    # filter
    "filter.guess_regime": False,
    "filter.periodic_solution": True,
    "filter.periodic_solution_state": "dynare",
    "filter.use_relaxation": False,
    "filter.use_relaxation_tol_period": 1,
    # Dynare's particle filter (occbin_ppf.py)
    "filter.init_periods_using_particles": False,
    "filter.particle.status": False,
    "filter.particle.number_of_particles": 127,
    "filter.particle.draw_states_from_empirical_density": True,
    "filter.particle.use_pkf_updated_state_threshold": 1,
    "filter.particle.state_importance_sampling.pkf_init": True,
    "filter.particle.state_importance_sampling.logpost_crit_threshold": 5,
    "filter.particle.state_importance_sampling.slice_override_iteration": 100,
    "filter.particle.state_importance_sampling.slice_burnin": 10,
    "filter.particle.diagnostics.status": False,
    "filter.particle.diagnostics.graph_periods": None,
    "filter.particle.diagnostics.nograph": True,
    "filter.particle.empirical_data_density.status": False,
    "filter.particle.ensemble_kalman_filter": False,
    "filter.particle.tobit": False,
    "filter.state_covariance": False,
    # smoother
    "smoother.curb_retrench": False,
    "smoother.debug": False,
    "smoother.fast": False,
    "smoother.first_period_occbin_update": 1,
    "smoother.init_binding_indicator": None,
    "smoother.init_regime_history": None,
    "smoother.store_results": True,
    "smoother.inversion_filter": False,
    "smoother.linear_smoother": True,
    "smoother.maxit": 30,
    "smoother.max_check_ahead_periods": np.inf,
    "smoother.max_rule_size": 1e10,
    "smoother.max_number_of_iterations": 10,
    "smoother.periods": 3,
    "smoother.check_ahead_periods": 200,
    "smoother.periodic_solution": False,
    "smoother.plot": True,
    # simul (fields the filters inherit from options_.occbin.simul)
    "simul.periodic_solution_threshold": 1,
    "simul.periodic_solution_strict": True,
    "simul.reset_check_ahead_periods_in_new_period": False,
    "simul.reset_regime_in_new_period": False,
    # occbin.solver (dynare_solve for the inversion filter)
    "solver.maxit": 10,
    "solver.solve_tolf": 1e-5,
    "solver.solve_tolx": 1e-10,
}

#: the occbin_setup options that occbin.setup.m copies into options_.occbin (Dynare 7.2): all
#: other occbin_setup options are parsed by the preprocessor and then dropped by Dynare
SETUP_COPIED = {
    "simul.periods", "simul.curb_retrench", "simul.maxit", "simul.check_ahead_periods", "simul.debug",
    "simul.periodic_solution",
    "smoother.periods", "smoother.curb_retrench", "smoother.maxit", "smoother.check_ahead_periods",
    "smoother.debug", "smoother.periodic_solution", "smoother.inversion_filter",
    "likelihood.periods", "likelihood.curb_retrench", "likelihood.maxit", "likelihood.check_ahead_periods",
    "likelihood.periodic_solution", "likelihood.max_number_of_iterations", "filter.use_relaxation",
    "likelihood.inversion_filter",
}



#: the options of the particle filter and of the posterior importance sampling, which Dynare's occbin.setup does not copy
def _particle_keys() -> set:
    from .occbin_ppf import DEFAULTS as _P
    return {"filter.particle." + k for k in _P} | {"filter.init_periods_using_particles"} | {
        "posterior_importance_sampling." + k for k in ("status", "filter", "orig_dname", "orig_fname", "orig_filter", "sub_draws")}


def setup_copied(model, given=()):
    """The options that ``occbin.setup`` copies: ``SETUP_COPIED``, and the particle filter's options unless Dynare's bug
    ``ppf-setup-not-copied`` is reproduced.  ``given`` (dotted name: value): the options of a statement that is being run; with a
    particle filter option that differs from its default among them the run is told about the bug."""
    keys = _particle_keys()
    replicate = bool(getattr(model, "_replicate_dynare_bugs", False))
    if any(k in keys and (k not in DEFAULTS or not np.array_equal(np.ravel(v), np.ravel(DEFAULTS[k]))) for k, v in dict(given).items()):
        replicate = dynare_bug("ppf-setup-not-copied", replicate, model)
    return SETUP_COPIED if replicate else SETUP_COPIED | keys


#: names of the manual (occbin_setup) -> keys used here
MANUAL_NAMES = {
    "likelihood_inversion_filter": "likelihood.inversion_filter",
    "likelihood_piecewise_kalman_filter": None,          # = likelihood_inversion_filter false
    "likelihood_max_kalman_iterations": "likelihood.max_number_of_iterations",
    "smoother_inversion_filter": "smoother.inversion_filter",
    "smoother_piecewise_kalman_filter": None,            # = smoother_inversion_filter false
    "filter_use_relaxation": "filter.use_relaxation",
}
for _k in ("periods", "maxit", "check_ahead_periods", "max_check_ahead_periods", "max_rule_size", "curb_retrench",
           "periodic_solution"):
    MANUAL_NAMES[f"likelihood_{_k}"] = f"likelihood.{_k}"
    MANUAL_NAMES[f"smoother_{_k}"] = f"smoother.{_k}"
for _k in ("first_period_occbin_update", "max_number_of_iterations", "plot", "debug"):
    MANUAL_NAMES[f"smoother_{_k}"] = f"smoother.{_k}"


def _key(name: str) -> str:
    if "." in name:
        return name
    if name in MANUAL_NAMES and MANUAL_NAMES[name]:
        return MANUAL_NAMES[name]
    for pre in ("likelihood_", "smoother_", "filter_", "simul_", "solver_"):
        if name.startswith(pre):
            return pre[:-1] + "." + name[len(pre):]
    raise KeyError(f"unknown OccBin option {name!r}")


def _known_keys(model) -> set:
    """The keys an ``occbin=`` dictionary may hold."""
    return set(DEFAULTS) | SETUP_COPIED | _particle_keys()


def _override_key(model, name, what) -> str:
    from .options import check_names
    known = _known_keys(model)
    try:
        key = _key(name)
    except KeyError:
        key = None
    if key not in known:
        pool = known | {k for k, v in MANUAL_NAMES.items() if v} if "." not in str(name) else known
        check_names([name], pool - {name}, f"{what}: occbin=", KeyError, "The keys are those of pydyn.occbin_filter.DEFAULTS")
    return key


def matlab_lines(model) -> list:
    """``[(index of the last Dynare statement before the line, {key of DEFAULTS: value})]`` for the ``options_.occbin.* = ...``
    lines of the .mod file, in their order."""
    out, last = [], {}
    for k, name, tree in getattr(model, "matlab_options_log", ()):
        if name != "occbin" or not hasattr(tree, "get"):
            continue
        now = {}
        for key in DEFAULTS:
            if key.startswith("simul."):                                          # (options of the simulation: a warning when the file is loaded)
                continue
            v = tree
            for part in key.split("."):
                v = v.get(part) if hasattr(v, "get") else None
                if v is None:
                    break
            else:
                if key not in ("likelihood.IVF_shock_observable_mapping", "filter.periodic_solution_state") \
                        and not key.endswith(("init_regime_history", "init_binding_indicator")) and not isinstance(v, str):
                    a = np.asarray(v, dtype=object).ravel()
                    v = a[0] if a.size == 1 else None if a.size == 0 else v
                now[key] = v
        new = {key: v for key, v in now.items() if key not in last or not np.array_equal(last[key], v)}
        if new:
            out.append((k, new))
        last = now
    return out


def occbin_options(model, overrides=None, what="OccBin filtering", statements=None) -> dict:
    """OccBin filter/smoother/likelihood options as Dynare 7.2 has them after the .mod file's
    ``occbin_setup`` statements: ``set_default_options.m`` defaults, then, for each ``occbin_setup``
    in order, the options that ``occbin.setup`` copies (cumulatively; a later statement does not
    reset earlier ones). The other ``occbin_setup`` options have no effect in Dynare 7.2 and are
    reported once with :func:`pydyn.options.warn_once`. ``overrides`` (dict, keys either dotted,
    ``'likelihood.maxit'``, or the manual's names, ``'likelihood_maxit'``) are applied last and
    are always honoured.  Lines ``options_.occbin.<key> = value;`` that ran while the file was loaded count in their place among the
    statements (:func:`matlab_lines`; pydyn.dynare() has its own live options_ and gives ``overrides``)."""
    o = dict(DEFAULTS)
    dropped = set()
    lines = matlab_lines(model) if statements is None else []
    stmts = getattr(model, "statements", []) if statements is None else statements   # ``statements``: those run so far
    for i, st in enumerate(stmts):
        if st.get("statementName") != "occbin_setup":
            continue
        copied = setup_copied(model, st.get("options", {}))
        while lines and lines[0][0] < i:                      # written before this statement
            o.update(lines.pop(0)[1])
        for k, v in st.get("options", {}).items():
            if k in copied:
                o[k] = v
            elif not k.startswith("simul."):
                dropped.add(k)
    for _, given in lines:
        o.update(given)
    # occbin_solver writes options_.occbin.simul.* directly
    for st in stmts:
        if st.get("statementName") == "occbin_solver":
            for k, v in st.get("options", {}).items():
                if k.startswith("simul."):
                    o[k] = v
    if dropped:
        _opt.warn_once(model, f"{what}: these occbin_setup options have no effect (Dynare 7.2's occbin.setup "
                              f"does not copy them into options_.occbin, so they are ignored here too; pass them "
                              f"as overrides, or write options_.occbin.<name> = value; in the .mod file, to use them): {', '.join(sorted(dropped))}")
    for k, v in (overrides or {}).items():
        if k in ("likelihood_piecewise_kalman_filter", "smoother_piecewise_kalman_filter"):
            o[k.split("_")[0] + ".inversion_filter"] = not v
            continue
        o[_override_key(model, k, what)] = v
    for k in ("likelihood.max_check_ahead_periods", "smoother.max_check_ahead_periods"):
        if o[k] is None:
            o[k] = np.inf
    for k in ("likelihood.max_rule_size", "smoother.max_rule_size"):
        o[k] = check_rule_size(o[k], "options_.occbin." + k)
    periodic_solution_state(o, model)
    return o


def ivf_mapping(model, mapping):
    """``options_.occbin.likelihood.IVF_shock_observable_mapping``, names or Dynare's numbers of exogenous variables (from 1), as
    0-based positions."""
    out = np.array([model._ix[x] if isinstance(x, str) else int(x) - 1 for x in np.atleast_1d(np.asarray(mapping, dtype=object)).ravel()], int)
    if out.size and (out.min() < 0 or out.max() >= model.n_exo):
        raise ValueError(f"IVF_shock_observable_mapping: the numbers must be between 1 and {model.n_exo} (the exogenous variables)")
    return out


def ivf_shocks(model, variance, mapping, observed):
    """The inversion filter's shocks (0-based): ``mapping`` if given, else every shock with a variance.  ``variance``: which shocks have
    one; ``observed``: the observed variables' names.  The method needs exactly one shock with a variance for each observed variable
    (Dynare 7.2 only prints a message and stops with an unclear error later): anything else is an :class:`OccbinError`."""
    names = list(model.exo_names)
    have = [int(i) for i in np.flatnonzero(variance)]
    mapped = None if mapping is None else [int(i) for i in np.ravel(mapping)]
    nobs = len(observed)

    def count(k, what):
        return f"{k} {what}{'' if k == 1 else 's'}"

    def listed(ii):
        return ", ".join(names[i] for i in ii) or "none"
    head = (f"IVF-filter: the inversion filter needs exactly as many shocks with a non-zero variance as there are observed variables. Here: "
            f"{count(len(have), 'shock')} with a variance ({listed(have)}) and {count(nobs, 'observed variable')} ({', '.join(observed)})")
    if len(have) > nobs:
        extra = [] if mapped is None else [i for i in have if i not in mapped]
        which = (f"; IVF_shock_observable_mapping leaves out {listed(extra)}" if extra
                 else f"; {len(have) - nobs} of these shocks {'is' if len(have) - nobs == 1 else 'are'} in excess")
        raise OccbinError(f"{head}{which}. Observe another variable, or set the variance of the extra shock to zero.")
    if len(have) < nobs:
        raise OccbinError(f"{head}. Observe fewer variables, or give another shock a variance.")
    if mapped is None:
        return np.array(have, int)
    zero = [i for i in mapped if i not in have]
    if zero:
        raise OccbinError(f"IVF-filter: an observable is mapped to a zero variance shock ({listed(zero)}).")
    if sorted(mapped) != have:
        raise OccbinError(f"{head}; IVF_shock_observable_mapping must name each of these shocks once, one for each observed variable.")
    return np.array(mapped, int)


def period0_state(model, ys, params, given=None):
    """The state of period 0 of a ``filter_initial_state`` block for the inversion filter (deviations, declaration order), or None: the steady
    state.  IVF_core.m always starts there and ignores the block (Dynare bug initial-state-block-ignored)."""
    if model.declared.initial_state is None:
        return None
    if given is None:
        from .perturbation import dr_ordering
        from .smoother import _initial_state
        given = _initial_state(model, list(model.endo_names), dr_ordering(model.lead_lag_incidence)[1], ys, params, False)
    if np.any(given) and dynare_bug("initial-state-block-ignored", getattr(model, "_replicate_dynare_bugs", False), model):
        return None
    return given


def smoothed_shock_columns(model, mapping):
    """The columns of the exogenous variables that receive the inversion filter's shocks.  IVF_posterior.m writes them with
    ``innov(diag(M_.Sigma_e)~=0,:)``, i.e. in declaration order, whatever the order of the mapping; pydyn gives each to its own shock."""
    if np.any(np.diff(mapping) < 0) and dynare_bug("ivf-shock-mapping-names", getattr(model, "_replicate_dynare_bugs", False), model):
        return np.sort(mapping)
    return mapping


def _sim_kwargs(o: dict, prefix: str) -> dict:
    """occbin.solver options for the likelihood or the smoother (``set_occbin_options`` of
    dsge_likelihood.m, DSGE_smoother.m): simul options with the ``prefix`` ones on top."""
    return dict(periods=int(o[f"{prefix}.periods"]), maxit=int(o[f"{prefix}.maxit"]),
                check_ahead_periods=int(o[f"{prefix}.check_ahead_periods"]),
                max_check_ahead_periods=o[f"{prefix}.max_check_ahead_periods"], max_rule_size=o.get(f"{prefix}.max_rule_size", 1e10),
                curb_retrench=bool(o[f"{prefix}.curb_retrench"]),
                periodic_solution=bool(o[f"{prefix}.periodic_solution"]),
                periodic_solution_threshold=int(o["simul.periodic_solution_threshold"]),
                periodic_solution_strict=bool(o["simul.periodic_solution_strict"]),
                reset_check_ahead_periods_in_new_period=bool(o["simul.reset_check_ahead_periods_in_new_period"]),
                reset_regime_in_new_period=bool(o["simul.reset_regime_in_new_period"]))


# ====================================================================== regimes
def base_regime(k: int):
    return tuple(((0,), (1,)) for _ in range(k))


def as_regime(entry):
    """``OccbinResult.regime_history`` entry ([(regimes, starts), ...]) -> hashable regime."""
    return tuple((tuple(int(x) for x in r), tuple(int(x) for x in s)) for r, s in entry)


def map_regime(ind):
    """map_regime.m: 0/1 vector -> (regime, regimestart)."""
    ind = np.atleast_1d(np.asarray(ind, bool))
    if ind.size == 0:
        return (0,), (1,)
    reg, start = [int(ind[0])], [1]
    for i in range(1, ind.size):
        if int(ind[i]) != reg[-1]:
            reg.append(int(ind[i]))
            start.append(i + 1)
    return tuple(reg), tuple(start)


def backward_map_regime(regime, start):
    """backward_map_regime.m: binding indicator of length ``start[-1]`` (the last regime's own
    period is left at 0, as in Dynare)."""
    n = int(start[-1])
    ind = np.zeros(n, bool)
    for i in range(len(regime) - 1):
        ind[int(start[i]) - 1:int(start[i + 1]) - 1] = bool(regime[i])
    return ind


def _regime_entries(history, k):
    """``options_.occbin.*.init_regime_history``: a struct array (fields regime, regimestart; with two constraints regime1, ...), a
    list of such dicts, or a list of pydyn's regimes ``((regime, start), ...)``."""
    if history is None:
        return []
    items = getattr(history, "elems", None)                    # a MATLAB struct array
    if items is None:
        if hasattr(history, "get"):
            items = [history]
        else:
            items = list(history.ravel()) if isinstance(history, np.ndarray) else list(history)
    out = []
    names = [("regime", "regimestart")] if k == 1 else [(f"regime{j}", f"regimestart{j}") for j in (1, 2)]
    for e in items:
        if hasattr(e, "get"):
            if any(a not in e or b not in e for a, b in names):
                raise ValueError("options_.occbin.*.init_regime_history: each period needs the fields "
                                 + ", ".join(x for pair in names for x in pair))
            e = [(np.ravel(np.asarray(e[a], float)), np.ravel(np.asarray(e[b], float))) for a, b in names]
        out.append(as_regime(e))
    return out


def initial_regimes(ctx, prefix, smpl):
    """The regimes the piecewise Kalman filter starts from: ``options_.occbin.<prefix>.init_regime_history`` and
    ``.init_binding_indicator`` through check_regimes.m, as missing_observations_kalman_filter.m (likelihood) and
    missing_DiffuseKalmanSmootherH3_Z.m (smoother) build them.  None when neither is given."""
    o, k = ctx.o, ctx.k
    hist = _regime_entries(o.get(f"{prefix}.init_regime_history"), k)
    bi = o.get(f"{prefix}.init_binding_indicator")
    bi = np.zeros((0, k)) if bi is None else np.asarray(bi, float)
    if prefix == "smoother":
        if hist:
            hist = [hist[0]] + hist
        elif bi.size:
            # missing_DiffuseKalmanSmootherH3_Z.m replaces the binding indicator by zeros when there is no regime history.  Zeros and no
            # indicator are the same start, so only an indicator with a binding period after row 1 (which is not read) can differ
            if not (np.any(bi.reshape(len(bi), -1)[1:smpl + 3]) and
                    not dynare_bug("occbin-smoother-binding-indicator", getattr(ctx.ob.model, "_replicate_dynare_bugs", False), ctx.ob.model)):
                bi = np.zeros((0, k))
    if not hist and not bi.size:
        return None
    if bi.size:
        bi = bi.reshape(-1, 1) if bi.ndim == 1 and k == 1 else np.atleast_2d(bi)
        if bi.shape[1] != k:
            raise ValueError(f"options_.occbin.{prefix}.init_binding_indicator needs one column per constraint ({k})")
        gend = bi.shape[0]
        if not hist:
            hist = [base_regime(k)] * max(gend - 1, 1)
        if len(hist) < gend - 1:
            raise ValueError(f"options_.occbin.{prefix}: init_binding_indicator has {gend} rows but init_regime_history only "
                             f"{len(hist)} periods")
        for j in range(gend - 1):
            new = []
            for c, (reg, start) in enumerate(hist[j]):
                flag = int(bool(bi[j + 1, c]))
                if reg[0] != flag:
                    reg, start = (flag,) + tuple(reg), (1,) + tuple(s + 1 for s in start)
                new.append((tuple(reg), tuple(start)))
            hist[j] = tuple(new)
    need = int(o[f"{prefix}.first_period_occbin_update"]) + 1
    if len(hist) < min(need, smpl + 1):
        raise ValueError(f"options_.occbin.{prefix}: the initial regimes cover {len(hist)} periods; the filter reads {need}")
    return hist[:smpl + 3]


def _shift_regime(reg):
    """Regime one period later (kalman_update_algo_1.m: regimes0(2:3) from regimes0(1))."""
    out = []
    for r, s in reg:
        ind = backward_map_regime(r, s)[1:]
        out.append(map_regime(ind))
    return tuple(out)


def _max_start(regimes) -> int:
    return max(max(s) for reg in regimes for _, s in reg)


def regime_indicator(regime_history, periods=None):
    """Binding indicator per period (first period of each regime entry), shape (len, k): whether each
    constraint binds in the period the entry refers to."""
    out = np.array([[r[0] for r, _ in reg] for reg in regime_history], int)
    return out if periods is None else out[:periods]


# ====================================================================== solver
class _Solver:
    """Dynare's occbin.solver for the filters: an :class:`Occbin` at one parameter vector."""

    def __init__(self, ob: Occbin):
        self.ob = ob
        self.k = ob.k
        self.base = base_regime(ob.k)

    def solve(self, shocks, init, sim: dict, init_regime=None, exo_pos=None, **kw):
        """Returns (error_flag, result); result.regime_history as hashable regimes."""
        args = dict(sim)
        args.update(kw)
        args.pop("max_rule_size", None)          # set on the Occbin object where the filter begins
        if init_regime and "_whole_guess" not in args and _max_start(init_regime) > args.get("check_ahead_periods", 200):
            args["_whole_guess"] = False         # the filter lengthens the window itself (kalman_update_algo_*.m), and tries without the guess
        try:
            res = self.ob.simulate(shocks, init=init, init_regime=None if init_regime is None else
                                   [list(r) for r in init_regime], exo_pos=exo_pos, **args)
        except OccbinError as exc:
            return int(exc.error_flag), None
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            return 311, None
        got = res.__dict__.get("_regimes")
        res.regimes = [as_regime(e) for e in res.regime_history] if got is None else list(got)
        return 0, res

    def regime_rule(self, reg, sim: dict):
        """(T, R, C) of the first period of regime ``reg`` (check_regimes.m: occbin.solver with
        ``init_regime`` and ``maxit = 1``); the linear rule for the base regime."""
        if reg == self.base:
            ob = self.ob
            return ob.P, ob.Q, np.zeros(ob.n)
        nper = _max_start([reg])
        kw = dict(sim)
        kw.update(maxit=1, periods=nper)
        flag, res = self.solve(np.zeros((1, self.ob.n_exo)), None, kw, init_regime=[reg])
        if flag:
            # Dynare keeps the matrices computed before the error (312: binding at the horizon)
            ind = np.zeros((nper + 1, self.k), bool)
            for j, (r, s) in enumerate(reg):
                b = backward_map_regime(r, s)
                ind[:len(b), j] = b
            rules = self.ob.rules(ind, self.ob.tmax(ind))
            return rules[0] if rules else (self.ob.P, self.ob.Q, np.zeros(self.ob.n))
        return res.ss[0]


# ====================================================================== csolve
def csolve(fun, x, gradfun, crit, itmax, rng=None):
    """csolve.m (Sims): Newton steps with backtracking on sum(|f|). ``gradfun(x)`` returns (f, grad).
    Returns (x, rc), rc = 0 on success. The random search of csolve (when no progress is made) uses
    numpy's generator unless ``rng`` (an object with ``standard_normal(k)``) is given."""
    delta, alpha = 1e-6, 1e-3
    x = np.asarray(x, float).copy()
    nv = x.size
    tvec = delta * np.eye(nv)
    f0 = fun(x)
    af0 = np.sum(np.abs(f0))
    af00 = af0
    itct = 0
    rc = 0
    rng = rng or np.random.default_rng(0)
    while True:
        if itct > 3 and af00 - af0 < crit * max(1.0, af0) and itct % 2 == 1:
            randomize = True
        else:
            f0, grad = gradfun(x)
            grad = np.asarray(grad, float)
            randomize = False
            with np.errstate(all="ignore"):
                try:
                    rc_ = 1.0 / np.linalg.cond(grad, 1) if np.all(np.isfinite(grad)) else 0.0
                except np.linalg.LinAlgError:
                    rc_ = 0.0
            if not np.isfinite(rc_) or rc_ < 1e-12:
                grad = grad + tvec
            try:
                dx0 = -np.linalg.solve(grad, f0) if np.all(np.isfinite(grad)) else np.full(nv, np.nan)
            except np.linalg.LinAlgError:
                dx0 = -np.linalg.lstsq(grad, f0, rcond=None)[0]
        if randomize:
            dx0 = np.linalg.norm(x) / rng.standard_normal(nv)
        lam, lammin = 1.0, 1.0
        fmin, xmin, afmin = f0, x, af0
        dxsize = np.linalg.norm(dx0)
        factor, shrink, subdone = 0.6, True, False
        while not subdone:
            dx = lam * dx0
            f = fun(x + dx)
            af = np.sum(np.abs(f))
            if af < afmin:
                afmin, fmin, lammin, xmin = af, f, lam, x + dx
            if (lam > 0 and af0 - af < alpha * lam * af0) or (lam < 0 and af0 - af < 0):
                if not shrink:
                    factor = factor ** 0.6
                    shrink = True
                if abs(lam * (1 - factor)) * dxsize > 0.1 * delta:
                    lam = factor * lam
                elif lam > 0 and factor == 0.6:
                    lam = -0.3
                else:
                    subdone = True
                    rc = (2 if factor == 0.6 else 1) if lam > 0 else 3
            elif lam > 0 and af - af0 > (1 - alpha) * lam * af0:
                if shrink:
                    factor = factor ** 0.6
                    shrink = False
                lam = lam / factor
            else:
                subdone, rc = True, 0
            if not np.isfinite(lam) or not np.isfinite(dxsize):
                subdone, rc = True, 3
        itct += 1
        x, f0 = xmin, fmin
        af00, af0 = af0, afmin
        if itct >= itmax:
            return x, 4
        if af0 < crit:
            return x, 0


# ====================================================================== inversion filter
@dataclass
class InversionFilterResult:
    filtered_errs: np.ndarray        # (T, n_obs) shocks, columns as err_index
    resids: np.ndarray               # (T, n_obs) observation residuals at the solution
    Emat: np.ndarray                 # (T, n_endo, n_obs) response of the variables to the shocks
    stateval: np.ndarray             # (T, n_endo) deviations from steady state, declaration order
    regime_history: list             # per period: regime
    error_code: int = 0
    error_period: int = 0
    failure_info: dict | None = None     # news solver: why the failing period failed (obc_filter.NewsFilterSolver.failure_info)
    route: str = ""                      # which code ran, as PKFResult.route
    initial_state: np.ndarray = None     # the state of period 0, deviations in declaration order


def _compiled_ivf(why, solver, *args):
    """The compiled periods of the inversion filter (:class:`pydyn.occbin_kernel.Ivf`), or None and the reason in the list ``why``."""
    from . import occbin_kernel as _ok
    try:
        return _ok.Ivf(*args, news=None if type(solver) is _Solver else solver)
    except _ok.GiveUp as exc:
        why.append(str(exc) or "the model or the news solver")
        return None


def inversion_filter(ob: Occbin, data, obs_idx, err_index, options=None, solver=None, replicate_dynare_bugs=False, stream=None,
                     run=None, check=True, initial_state=None) -> InversionFilterResult:
    """IVF_core.m: shocks that reproduce ``data`` (T x n_obs, levels, NaN = missing) period by
    period through the piecewise-linear solution. ``obs_idx``: declaration indices of the observed
    variables; ``err_index``: exogenous indices of the shocks mapped to them (Dynare's
    ``IVF_shock_observable_mapping``, default the shocks with non-zero variance). There must be exactly one shock with a variance in
    ``ob.model.Sigma_e`` for each column of ``data`` (:func:`ivf_shocks`; ``check=False``: the caller has checked). The solution in
    each period is found with ``csolve`` (``solver.maxit`` iterations, tolerance ``solver.solve_tolf``
    on sum(|residual|)) from zero shocks, as Dynare's ``dynare_solve`` with ``solve_algo = 3``.

    The random search of ``csolve`` (when Newton makes no progress) draws from a fresh generator in each period, so the likelihood
    is a function of the parameters. Dynare draws from its global stream, so that the same parameters can give a likelihood on
    one call and code 304 on the next (``occbin-inversion-filter-rng`` in docs/DYNARE_BUGS.md):
    ``replicate_dynare_bugs=True`` draws from ``stream`` (an :class:`pydyn.octave_rng.OctaveRandom`, the run's; a new one seeded 0
    if none is given), with a ``DynareBugWarning`` when the search is reached."""
    o = dict(DEFAULTS) if options is None else options
    data = np.atleast_2d(np.asarray(data, float))
    T, nobs = data.shape
    obs_idx = np.asarray(obs_idx, int)
    err_index = np.asarray(err_index, int)
    if check and getattr(ob, "model", None) is not None:
        variance = np.diag(np.asarray(ob.model.Sigma_e, float)) != 0
        ivf_shocks(ob.model, variance, err_index, [ob.model.endo_names[i] for i in obs_idx])
    n = ob.n
    sim = _sim_kwargs(o, "likelihood")
    if hasattr(ob, "set_max_rule_size"):
        ob.set_max_rule_size(sim["max_rule_size"])
    solver = _Solver(ob) if solver is None else solver      # e.g. pydyn.obc_filter.NewsFilterSolver(ob)
    tolf, maxit_solve = float(o["solver.solve_tolf"]), int(o["solver.maxit"])
    resids = np.zeros((T, nobs))
    stateval = np.zeros((T, n))
    Emat = np.zeros((T, n, nobs))
    errs = np.zeros((T, nobs))
    regimes = []
    # the state of period 0 (filter_initial_state), deviations in declaration order; IVF_core.m: the steady state
    init = np.zeros(n) if initial_state is None else np.array(initial_state, float)
    start0 = init.copy()
    glob = [stream]

    class _Draws:
        """The normal draws of csolve's random search: a fresh generator per period, or Dynare's global stream."""
        def __init__(self):
            self.own = np.random.default_rng(0)

        def standard_normal(self, k):
            if dynare_bug("occbin-inversion-filter-rng", replicate_dynare_bugs, run):
                if glob[0] is None:
                    from .octave_rng import OctaveRandom
                    glob[0] = OctaveRandom(0)
                return glob[0].randn(k)
            return self.own.standard_normal(k)

    def make_match(cur_obs, oi, ep, y0):
        cache = {}

        def match(err):
            key = tuple(np.asarray(err, float).ravel())
            if key in cache:
                return cache[key]
            flag, res = solver.solve(np.asarray(err, float).reshape(1, -1), y0, sim, exo_pos=ep)
            if flag:
                out = (np.full(len(oi), 100.0), np.full((len(oi), len(ep)), np.nan), None, None, None)
            else:
                Tr, Rr, Cr = res.ss[0]
                out = (res.piecewise[0, oi] - cur_obs, Rr[np.ix_(oi, ep)], res.piecewise[0] - ob.ys, Rr[:, ep], res)
            cache[key] = out
            return out
        return match

    why, by_hand = [], [0]

    def done(*a):
        route = "Python: " + why[0] if why else "compiled" + (f" ({by_hand[0]} of {T} periods in Python)" if by_hand[0] else "")
        return InversionFilterResult(*a, **dict(route=route, initial_state=start0))

    compiled = _compiled_ivf(why, solver, ob, data, obs_idx, err_index, sim, tolf, maxit_solve, (errs, resids, Emat, stateval))
    todo = skip = 0
    for t in range(T):
        if compiled is not None and t >= todo:
            nxt, code, at = compiled.run(t, init, regimes)
            if code:
                return done(errs, resids, Emat, stateval, regimes, code, at + 1)
            if nxt >= T:
                break
            if nxt > t:
                init = stateval[nxt - 1]
            todo = nxt + 1                                     # the kernel goes on after the period done here
            if compiled.stopped:
                compiled = None
                why.append(f"from period {nxt + 1} on, numbers that the compiled code does not take")
            skip = nxt
        if t < skip:
            continue
        by_hand[0] += 1
        inan = ~np.isnan(data[t])
        cur = data[t, inan]
        oi, ep = obs_idx[inan], err_index[inan]
        if hasattr(solver, "begin_period"):
            solver.begin_period(t + 1)
        match = make_match(cur, oi, ep, init.copy())
        x0 = np.zeros(int(inan.sum()))
        f0, g0 = match(x0)[:2]
        if np.all(np.isfinite(f0)) and np.max(np.abs(f0), initial=0.0) < tolf:
            x, rc = x0, 0                                  # dynare_solve: initial guess solves the problem
        else:
            x, rc = csolve(lambda e: match(e)[0], x0, lambda e: match(e)[:2], tolf, maxit_solve, _Draws())
        if rc != 0:
            return done(errs, resids, Emat, stateval, regimes, 304, t + 1, getattr(solver, "failure_info", lambda: None)())
        errs[t, inan] = x
        r_, _, state, E, res = match(x)
        if res is None:
            return done(errs, resids, Emat, stateval, regimes, 304, t + 1, getattr(solver, "failure_info", lambda: None)())
        resids[t, inan] = r_
        stateval[t] = state
        Emat[t][:, inan] = E
        init = state
        regimes.append(res.regimes[0])
        if np.max(np.abs(x), initial=0.0) > 1e8:
            return done(errs, resids, Emat, stateval, regimes, 306, t + 1)
        if np.max(np.abs(resids[t]), initial=0.0) > 1e-3:
            return done(errs, resids, Emat, stateval, regimes, 303, t + 1)
    return done(errs, resids, Emat, stateval, regimes)


def inversion_filter_loglik(ivf: InversionFilterResult, data, obs_idx, Sigma_e, err_index, presample=0, Qvec=None):
    """IVF_posterior.m: (minus log likelihood, per-period contributions 0.5*likei) of an inversion
    filter run, or raises ValueError with Dynare's code (301 inf, 302 NaN, 303 residuals).  ``Qvec`` (n_exo, n_exo, >= T): the shocks'
    covariance matrix of every period (heteroskedastic_filter; the shocks themselves do not depend on it)."""
    data = np.atleast_2d(np.asarray(data, float))
    err_index = np.asarray(err_index, int)
    obs_idx = np.asarray(obs_idx, int)
    COV = np.asarray(Sigma_e, float)[np.ix_(err_index, err_index)]
    e = ivf.filtered_errs
    T = e.shape[0]
    likei = np.full(T, np.nan)
    with np.errstate(all="ignore"):
        if Qvec is None and not np.isnan(data).any():
            ldc = np.log(np.linalg.det(COV))
            iC = np.linalg.inv(COV)
            q = ((e[:, None, :] @ iC) @ e[:, :, None])[:, 0, 0]          # e[t] @ iC @ e[t]
            likei = ldc + 2 * np.log(np.abs(np.linalg.det(ivf.Emat[:, obs_idx, :]))) + q
            likei += len(obs_idx) * LOG2PI
        else:
            for t in range(T):
                inan = ~np.isnan(data[t])
                if Qvec is not None:
                    COV = Qvec[:, :, t][np.ix_(err_index, err_index)]
                C = COV[np.ix_(inan, inan)]
                G = ivf.Emat[t][np.ix_(obs_idx[inan], np.flatnonzero(inan))]
                likei[t] = (np.log(np.linalg.det(C)) + 2 * np.log(abs(np.linalg.det(G)))
                            + e[t, inan] @ np.linalg.solve(C, e[t, inan]) + inan.sum() * LOG2PI)
    like = 0.5 * np.sum(likei[presample:])
    if np.isinf(like):
        raise ValueError(301)
    if np.isnan(like):
        raise ValueError(302)
    if np.max(np.abs(ivf.resids), initial=0.0) > 1e-3:
        raise ValueError(303)
    return float(like), 0.5 * likei


# ====================================================================== piecewise Kalman filter
#: Where a period's data do not tell two regime sequences apart (only the rate is observed, and it is at its floor: the length of the spell does
#: not matter), their likelihoods differ in the last digits only, and without a tolerance rounding would choose the state that the next periods start from
TIE = 1e-9


def _lower(a, b, tie):
    """``a < b``, by more than ``tie`` relative to ``b`` (at least 1)."""
    return bool(a < b and (tie == 0.0 or not np.isfinite(b) or b - a > tie * max(1.0, abs(b))))


def _first_lowest(values, tie):
    """The position of the first value that is not more than ``tie`` above the lowest one."""
    v = np.asarray(values, float)
    i = int(np.argmin(v))
    return i if tie == 0.0 or not np.isfinite(v[i]) else next(j for j in range(i + 1) if not _lower(v[i], v[j], tie))


class _PKFContext:
    """What the piecewise Kalman filter needs besides the filter quantities: the solver, the state
    space (``r``: declaration indices of the filter states, in Dynare's decision-rule order), the
    selection matrix ``Z``, the covariance matrices and the options. ``prefix`` selects the
    ``likelihood.*`` or ``smoother.*`` occbin.solver options."""

    def __init__(self, ob: Occbin, r, Z, H, Q, options, prefix="likelihood"):
        self.ob, self.solver = ob, _Solver(ob)
        self.r = np.asarray(r, int)
        self.Z, self.H, self.Q = Z, H, Q
        self.o = options
        self.k = ob.k
        self.base = base_regime(ob.k)
        self.sim = _sim_kwargs(options, prefix)
        if hasattr(ob, "set_max_rule_size"):
            ob.set_max_rule_size(self.sim["max_rule_size"])
        self.T0 = ob.P[np.ix_(self.r, self.r)]
        self.R0 = ob.Q[self.r, :]
        self.mm = len(self.r)
        self.nexo = ob.n_exo
        self.n = ob.n
        self.one_state = periodic_solution_state(options, ob.model) == "last_update"
        self.kalman_tol = float(options.get("kalman_tol", 1e-10))
        #: likelihoods of two regime sequences that agree to this (relative) count as equal, and the first one stays; 0: Dynare's ``<``
        from . import reflapack as _rl
        self.tie = 0.0 if _rl.exact() or getattr(ob.model, "_replicate_dynare_bugs", False) else TIE
        #: (n_exo, n_exo, T + 1) with heteroskedastic_filter: period t (0-based) is predicted with Qv[:, :, t]
        self.Qv = None
        #: smoother: the forecast steps of each update (options_.nk) and whether their covariances are kept
        self.nk = 1

    def Qt(self, t):
        """The covariance matrix of the shocks of period ``t`` (0-based)."""
        return self.Q if self.Qv is None else self.Qv[:, :, t]

    def rule(self, trc):
        T, R, C = trc
        r = self.r
        return T[np.ix_(r, r)], R[r, :], C[r]


def _rank(a, tol):
    """``rank(a, tol)``."""
    return int(np.sum(np.linalg.svd(a, compute_uv=False) > tol)) if a.size else 0


def _inv(A):
    """``inv(A)``: Inf for a singular matrix, as Octave (the conditional smoother starts from a known state, where two
    observed variables can be driven by one shock)."""
    try:
        return np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return np.full(A.shape, np.inf)


def _rank_deficient(F):
    if F.size == 0:
        return False
    return np.linalg.matrix_rank(F) < F.shape[0]


class _Step:
    """The two-period problem of one PKF update (period t-1 already filtered, period t new):
    kalman_update_algo_1 (multivariate) or kalman_update_algo_3 (univariate)."""

    def __init__(self, ctx, a_prev, a1_1, P_prev, P1_1, di1, di2, y2, TT2, RR2, CC2, v1,
                 Fi1=None, Ki1=None, univariate=False, t=1):
        self.ctx = ctx
        self.a_prev, self.a1_1, self.P_prev, self.P1_1 = a_prev, a1_1, P_prev, P1_1
        self.di1, self.di2, self.y2, self.v1 = np.asarray(di1, int), np.asarray(di2, int), y2, v1
        self.TT2, self.RR2, self.CC2 = TT2, RR2, CC2
        self.Fi1, self.Ki1 = Fi1, Ki1
        self.univariate = univariate
        #: the shock covariances of the periods t (this one) and t + 1 (kalman_update_engine.m: Qt = Qvec(:,:,t-1:t+1))
        self.Q2, self.Q3 = ctx.Qt(t - 1), ctx.Qt(t)
        self.pre_error = 0
        if not univariate:
            Z, H, mm = ctx.Z, ctx.H, ctx.mm
            ZZ1 = Z[self.di1]
            F = ZZ1 @ P1_1 @ ZZ1.T + H[np.ix_(self.di1, self.di1)]
            if np.isnan(F).any():
                self.pre_error = 325
            elif _rank_deficient(F):
                self.pre_error = 326
            elif len(self.di1):
                sig = np.sqrt(np.diag(F))
                ss = np.outer(sig, sig)
                with np.errstate(all="ignore"):
                    self.iF1 = np.linalg.inv(F / ss) / ss
                self.L1 = np.eye(mm) - P1_1 @ ZZ1.T @ self.iF1 @ ZZ1
            else:
                self.iF1, self.L1 = np.zeros((0, 0)), np.eye(mm)

    def update(self, T2, R2, C2):
        return self._update_uni(T2, R2, C2) if self.univariate else self._update_multi(T2, R2, C2)

    def _update_multi(self, T2, R2, C2):
        """occbin_kalman_update0 of kalman_update_algo_1.m."""
        ctx = self.ctx
        Z, H, Q, mm = ctx.Z, ctx.H, self.Q2, ctx.mm
        o = ctx.o
        rescale = bool(o.get("rescale_prediction_error_covariance", False))
        IFl = bool(o["likelihood.IF_likelihood"])
        di2 = self.di2
        out = dict(error_flag=0, lik=np.inf)
        QQ = R2 @ Q @ R2.T
        a1_2 = T2 @ self.a_prev + C2
        a_2 = a1_2.copy()
        P1_2 = T2 @ self.P_prev @ T2.T + QQ
        P_2 = P1_2.copy()
        v2 = np.zeros(Z.shape[0])
        if len(di2) == 0:
            lik, iF2 = 0.0, None
        else:
            ZZ = Z[di2]
            v2[di2] = self.y2[di2] - ZZ @ a_2
            F = ZZ @ P_2 @ ZZ.T + H[np.ix_(di2, di2)]
            if np.isnan(F).any():
                out["error_flag"] = 325
                return out
            if _rank_deficient(F):
                out["error_flag"] = 326
                return out
            with np.errstate(all="ignore"):
                if rescale:
                    sig = np.sqrt(np.diag(F))
                    ss = np.outer(sig, sig)
                    log_dF = np.log(np.linalg.det(F / ss)) + 2 * np.sum(np.log(sig))
                    iF2 = np.linalg.inv(F / ss) / ss
                else:
                    log_dF = np.log(np.linalg.det(F))
                    iF2 = np.linalg.inv(F)
            lik = np.inf
            if not IFl:
                lik = log_dF + v2[di2] @ iF2 @ v2[di2] + len(di2) * LOG2PI
            PZI = P_2 @ ZZ.T @ iF2
            a_2 = a_2 + PZI @ v2[di2]
            P_2 = P_2 - PZI @ ZZ @ P_2
        r2 = Z[di2].T @ iF2 @ v2[di2] if len(di2) else np.zeros(mm)
        alpha2 = a1_2 + P1_2 @ r2
        eta2 = Q @ R2.T @ r2
        if IFl and len(di2):
            ZZ = Z[di2]
            ish = np.any(ZZ @ R2 != 0, axis=0) & (eta2 != 0)
            G = ZZ @ R2[:, ish]
            if G.shape[0] == G.shape[1]:
                Qs = Q[np.ix_(ish, ish)]
                lik = (np.log(np.linalg.det(Qs)) + 2 * np.log(abs(np.linalg.det(G)))
                       + eta2[ish] @ np.linalg.solve(Qs, eta2[ish]) + len(di2) * LOG2PI)
            else:
                lik = np.inf
        r1 = self.L1.T @ (T2.T @ r2)
        if len(self.di1):
            r1 = r1 + Z[self.di1].T @ self.iF1 @ self.v1[self.di1]
        alpha1 = self.a1_1 + self.P1_1 @ r1
        out.update(a=np.column_stack([self.a_prev, a_2]), a1=np.column_stack([self.a1_1, a1_2]), P_upd=P_2,
                   P1_2=P1_2, v2=v2, alphahat=np.column_stack([alpha1, alpha2]), etahat2=eta2, lik=float(lik))
        return out

    def _update_uni(self, T2, R2, C2):
        """occbin_kalman_update of kalman_update_algo_3.m (observations processed one by one)."""
        ctx = self.ctx
        Z, H, Q, mm = ctx.Z, ctx.H, self.Q2, ctx.mm
        tol = ctx.kalman_tol
        Hd = np.diag(H)
        di2 = self.di2
        pp = Z.shape[0]
        QQ = R2 @ Q @ R2.T
        a1_2 = T2 @ self.a_prev + C2
        a_2 = a1_2.copy()
        P1_2 = T2 @ self.P_prev @ T2.T + QQ
        P_2 = P1_2.copy()
        v2, Fi2, Ki2 = np.zeros(pp), np.zeros(pp), np.zeros((mm, pp))
        lik = 0.0
        if len(di2):
            vv = self.y2[di2] - Z[di2] @ a_2
            F = Z[di2] @ P_2 @ Z[di2].T + np.diag(Hd[di2])
            sig = np.sqrt(np.diag(F))
        for i in di2:
            Zi = Z[i]
            v2[i] = self.y2[i] - Zi @ a_2
            Fi2[i] = Zi @ P_2 @ Zi + Hd[i]
            Ki2[:, i] = P_2 @ Zi
            if Fi2[i] > tol:
                a_2 = a_2 + Ki2[:, i] * v2[i] / Fi2[i]
                P_2 = P_2 - np.outer(Ki2[:, i], Ki2[:, i]) / Fi2[i]
        if len(di2):
            with np.errstate(all="ignore"):
                ss = np.outer(sig, sig)
                log_dF = np.log(np.linalg.det(F / ss)) + 2 * np.sum(np.log(sig))
                iF = _inv(F / ss) / ss
                lik = log_dF + vv @ iF @ vv + len(di2) * LOG2PI
        ri = np.zeros(mm)
        for i in di2[::-1]:
            if Fi2[i] > tol:
                ri = Z[i] * v2[i] / Fi2[i] + ri - Z[i] * (Ki2[:, i] @ ri) / Fi2[i]
        alpha2 = a1_2 + P1_2 @ ri
        eta2 = Q @ R2.T @ ri
        ri = T2.T @ ri
        for i in self.di1[::-1]:
            if self.Fi1[i] > tol:
                ri = Z[i] * self.v1[i] / self.Fi1[i] + ri - Z[i] * (self.Ki1[:, i] @ ri) / self.Fi1[i]
        alpha1 = self.a1_1 + self.P1_1 @ ri
        return dict(error_flag=0, a=np.column_stack([self.a_prev, a_2]), a1=np.column_stack([self.a1_1, a1_2]),
                    P_upd=P_2, P1_2=P1_2, v2=v2, Fi2=Fi2, Ki2=Ki2, alphahat=np.column_stack([alpha1, alpha2]),
                    etahat2=eta2, lik=float(lik))


@dataclass
class _Update:
    """Output of kalman_update_algo_1/3 and kalman_update_engine for one period."""
    error_flag: int
    lik: float
    regimes: tuple = ()             # regimes of periods t, t+1, t+2
    a: np.ndarray = None            # (mm, 2): updated state at t, predicted state at t+1 (piecewise)
    a1: np.ndarray = None           # (mm, 2): a1[:, 1] = prediction for t under the final regime
    P: tuple = None                 # (P_t|t, P_t+1|t)
    P1_2: np.ndarray = None
    v2: np.ndarray = None
    Fi2: np.ndarray = None
    Ki2: np.ndarray = None
    T: tuple = None                 # (T_t, T_t+1), filter state space
    R: tuple = None
    C: tuple = None
    etahat: np.ndarray = None
    alphahat: np.ndarray = None
    cycled: bool = False            # the regime search cycled (and filter.periodic_solution went on)
    P_own: tuple = None             # as P, each step with its own period's R; None where that is the same as P


def _algo(ctx: _PKFContext, step: _Step, regimes0=None, guess_regime=False) -> _Update:
    """kalman_update_algo_1.m (multivariate step) or kalman_update_algo_3.m (univariate step).
    ``regimes0``: None (start from the linear model) or a list of regimes (period t first)."""
    o = ctx.o
    base = ctx.base
    uni = step.univariate
    fail = _Update(error_flag=0, lik=np.inf, regimes=(base, base, base))
    if step.pre_error:
        fail.error_flag = step.pre_error
        return fail
    if regimes0 is not None:
        regimes0 = list(regimes0)
        if guess_regime:
            try:
                T2, R2, C2 = ctx.rule(ctx.solver.regime_rule(regimes0[0], ctx.sim))
            except OccbinExplosionError:
                fail.error_flag = 314
                return fail
            r1 = _shift_regime(regimes0[0])
            regimes0 = [regimes0[0], r1, _shift_regime(r1)]
        else:
            T2, R2, C2 = step.TT2, step.RR2, step.CC2
    else:
        T2, R2, C2 = ctx.T0, ctx.R0, np.zeros(ctx.mm)
        regimes0 = [base, base, base]
    up = step.update(T2, R2, C2)
    if up["error_flag"]:
        fail.error_flag = up["error_flag"]
        return fail
    r = ctx.r
    sim = dict(ctx.sim)
    nk = ctx.nk if uni else 1          # kalman_update_algo_3.m simulates max(3, 1 + nk) periods; algo_1 has no nk
    shocks = np.zeros((max(3, 1 + nk), ctx.nexo))
    shocks[0] = up["etahat2"]

    def init_of(alpha1):
        y0 = np.zeros(ctx.n)
        y0[r] = alpha1
        return y0

    init = init_of(up["alphahat"][:, 0])
    if guess_regime:
        flag, out = ctx.solver.solve(shocks, init, sim, init_regime=regimes0)
        if flag:
            flag, out = ctx.solver.solve(shocks, init, sim)
    else:
        flag, out = ctx.solver.solve(shocks, init, sim)
        if flag:
            flag, out = ctx.solver.solve(shocks, init, sim, init_regime=regimes0)
    if flag:
        fail.error_flag = flag
        return fail
    regs = out.regimes
    regime_hist = [regimes0[0]]
    lik_hist = [up["lik"]]
    niter = 1
    is_periodic = False
    maxiter = int(o["likelihood.max_number_of_iterations"])
    any_binding = any(any(x for x in rg) for reg in regs for rg, _ in reg)
    if any_binding or regs[0] != regimes0[0]:
        while regs[0] != regimes0[0] and not is_periodic and niter <= maxiter:
            niter += 1
            T2, R2, C2 = ctx.rule(out.ss[0])
            regime_hist.append(regs[0])
            up = step.update(T2, R2, C2)
            if up["error_flag"]:
                return _Update(error_flag=up["error_flag"], lik=up["lik"], regimes=tuple(regs))
            lik_hist.append(up["lik"])
            shocks[0] = up["etahat2"]
            init = init_of(up["alphahat"][:, 0])
            sim["periods"] = max(sim["periods"], _max_start(regs))
            flag, out2 = ctx.solver.solve(shocks, init, sim, init_regime=[regs[0]])
            if flag and not uni:          # algo_3 does not retry
                flag, out2 = ctx.solver.solve(shocks, init, sim)
            if flag:
                return _Update(error_flag=flag, lik=np.inf, regimes=tuple(regs))
            out = out2
            regimes0 = regs
            regs = out.regimes
            hits = [kk for kk in range(niter - 1) if regime_hist[kk] == regs[0]]
            if hits:
                is_periodic = True
                if o["filter.periodic_solution"]:
                    i0 = hits[0]
                    im = _first_lowest(lik_hist[i0:], ctx.tie)
                    sim["periods"] = max(sim["periods"], _max_start(regimes0))
                    sim["maxit"] = 1
                    flag, out2 = ctx.solver.solve(shocks, init, sim, init_regime=[regime_hist[i0 + im]])
                    if flag:
                        return _Update(error_flag=flag, lik=np.inf, regimes=tuple(regs))
                    out = out2
                    regs = out.regimes
                    T2, R2, C2 = ctx.rule(out.ss[0])
                    up = step.update(T2, R2, C2)
                    if up["error_flag"]:
                        return _Update(error_flag=up["error_flag"], lik=up["lik"], regimes=tuple(regs))
                else:
                    return _Update(error_flag=330, lik=np.inf, regimes=tuple(regs))
    error_flag = 0
    if niter > maxiter and regs[0] != regimes0[0]:
        error_flag = 331
    lik = np.inf if error_flag else up["lik"]
    a = (out.piecewise[0:nk + 1, r] - ctx.ob.ys[r]).T
    T1, R1, C1 = ctx.rule(out.ss[0])
    T2n, R2n, C2n = ctx.rule(out.ss[1])
    if is_periodic and ctx.one_state:             # filter.periodic_solution_state = 'last_update': the filtered state of the last update, and its path under the accepted regimes
        a[:, 0] = T1 @ up["alphahat"][:, 0] + R1 @ up["etahat2"] + C1
        a[:, 1] = T2n @ a[:, 0] + C2n
    P_t = up["P_upd"]
    QQ = R2n @ step.Q3 @ R2n.T
    P_next = T2n @ P_t @ T2n.T + QQ
    Pk = [P_t, P_next]
    own, P_own = [P_t, P_next], False
    for j in range(2, nk + 1):       # k steps ahead: T of period t + j; Dynare keeps the R of period t + 1 (the shock covariance too)
        Tj, Rj, _ = ctx.rule(out.ss[j])
        Pk.append(Tj @ Pk[-1] @ Tj.T + QQ)
        QQj = Rj @ step.Q3 @ Rj.T
        P_own = P_own or bool(np.abs(QQj - QQ).max(initial=0.0) > 1e-12 * np.abs(QQ).max(initial=0.0))
        own.append(Tj @ own[-1] @ Tj.T + QQj)
    return _Update(error_flag=error_flag, lik=float(lik), regimes=tuple(regs[:3]), a=a, a1=up["a1"],
                   P=tuple(Pk), P1_2=up["P1_2"], v2=up["v2"], Fi2=up.get("Fi2"), Ki2=up.get("Ki2"),
                   T=(T1, T2n), R=(R1, R2n), C=(C1, C2n), etahat=up["etahat2"], alphahat=up["alphahat"], cycled=is_periodic,
                   P_own=tuple(own) if P_own else None)


def _as_tuple(guess):
    return tuple((tuple(int(x) for x in r), tuple(int(x) for x in s)) for r, s in guess)


def _engine(ctx: _PKFContext, t, step: _Step, regimes_pair) -> _Update:
    """kalman_update_engine.m: ``regimes_pair`` are the regimes predicted for t and t+1 by the
    previous period."""
    o = ctx.o
    base = ctx.base
    brute = bool(o["likelihood.brute_force_regime_guess"])
    brute_extra = bool(o["likelihood.brute_force_extra_regime_guess"])
    loss_fn = bool(o["likelihood.loss_function_regime_guess"])
    guess = bool(o["filter.guess_regime"])          # options_.occbin.filter.guess_regime, for the first tries
    best = _algo(ctx, step, guess_regime=guess)
    likvec, regvec = [], []
    if best.error_flag == 0:
        likvec, regvec = [best.lik], [best.regimes[0]]
    else:
        best.lik = np.inf
    info0 = best.error_flag
    is_base_pair = tuple(regimes_pair[:2]) == (base, base)
    if best.error_flag:
        if not is_base_pair:
            best = _algo(ctx, step, regimes0=list(regimes_pair[:2]), guess_regime=guess)
        if best.error_flag == 0:
            likvec, regvec = [best.lik], [best.regimes[0]]
        else:
            best.lik = np.inf
        info1 = best.error_flag
    else:
        if not is_base_pair:
            alt = _algo(ctx, step, regimes0=list(regimes_pair[:2]), guess_regime=guess)
            info1 = alt.error_flag
            if alt.error_flag == 0 and alt.regimes != best.regimes:
                likvec.append(alt.lik)
                regvec.append(alt.regimes[0])
            if alt.error_flag == 0 and _lower(alt.lik, best.lik, ctx.tie):
                best = alt
        else:
            if t > int(o["likelihood.number_of_initial_periods_with_extra_regime_guess"]):
                info1 = 0
            else:
                info1 = 1
                brute, loss_fn = True, True
    if t < int(o["likelihood.first_period_binding_regime_allowed"]):
        return best
    diffstart, which = 0, 0
    if best.error_flag == 0 and len(regvec) == 1:
        diffs = [best.regimes[0][j][1][-1] - regimes_pair[0][j][1][-1] for j in range(ctx.k)]
        which = int(np.argmax(diffs))
        diffstart = diffs[which]
    if o["filter.use_relaxation"] and diffstart > o["filter.use_relaxation_tol_period"]:
        guess = [[list(rg), list(st)] for rg, st in best.regimes[0]]
        regR = best.regimes
        while _as_tuple(guess) == regR[0]:
            if regR[0][which][1][-1] <= 1:
                break
            st = guess[which][1]
            st[-1] = regR[0][which][1][-1] - 1
            if st[-1] == 1:
                guess[which][1] = [st[-1]]
                guess[which][0] = [0]
            elif len(st) > 1 and st[-2] == st[-1]:
                st[-2] -= 1
            resR = _algo(ctx, step, regimes0=[_as_tuple(guess), base], guess_regime=True)
            regR = resR.regimes
            if regR[0] not in regvec:
                likvec.append(resR.lik)
                regvec.append(regR[0])
            if resR.error_flag == 0 and _lower(resR.lik, best.lik, ctx.tie):
                best = resR
        brute = loss_fn = False
    if (brute and (info0 and info1)) or (brute_extra and (info0 or info1)):
        use, info2 = None, 1
        if ctx.k == 1:
            for kk in range(1, 6):
                c1 = _algo(ctx, step, regimes0=[(((0, 1, 0), (1, 5, 5 + 4 * kk)),), base], guess_regime=True)
                info2 = c1.error_flag
                if info2 == 0:
                    use = c1
                    if not (best.error_flag == 0 and c1.regimes == best.regimes):
                        break
                c2 = _algo(ctx, step, regimes0=[(((1, 0), (1, 1 + 4 * kk)),), base], guess_regime=True)
                info2 = c2.error_flag
                if info2 == 0:
                    use = c2
                if use is not None:
                    info2 = 0
                    break
        else:
            use, info2 = _brute_force_two(ctx, step, best)
        if info2 == 0 and use is not None:
            info0 = info1 = 0
            if use.regimes[0] not in regvec:
                regvec.append(use.regimes[0])
                likvec.append(use.lik)
            if _lower(use.lik, best.lik, ctx.tie):
                best = use
    if loss_fn and (info0 or info1):
        res_f = _findmin(ctx, step)
        if res_f is not None:
            c = _algo(ctx, step, regimes0=[res_f.regimes[0], base], guess_regime=True)
            if c.error_flag == 0 and c.regimes[0] not in regvec:
                regvec.append(c.regimes[0])
                likvec.append(c.lik)
            if c.error_flag == 0 and _lower(c.lik, best.lik, ctx.tie):
                best = c
    if len(likvec) > 1:
        lv = np.asarray(likvec, float)
        mn = lv.min()
        with np.errstate(all="ignore"):
            best.lik = float(-2 * np.log(np.sum(np.exp(-(lv - mn) / 2))) + mn)
    if best.error_flag == 0:
        if np.isnan(best.lik):
            best.error_flag = 323
        elif np.isnan(best.a).any():
            best.error_flag = 324
    return best


def fminsearch_octave(fcn, x0, tol_x=1e-4, tol_f=1e-4, max_fun_evals=None, max_iter=None):
    """Octave 8's ``fminsearch`` (port in :mod:`pydyn.fminsearch`); returns the minimiser only."""
    from .fminsearch import fminsearch
    return fminsearch(fcn, x0, tol_x=tol_x, tol_f=tol_f, max_fun_evals=max_fun_evals, max_iter=max_iter)[0]

def _findmin(ctx, step):
    """``occbin.findmin`` + ``occbin.cost_function``: the regime guess from the shocks that minimise the
    distance between the model's first-period OccBin solution and the observables (scaled by the
    forecast variance of the observables), found with ``fminsearch``. Returns the OccBin solution
    at the minimum, or None if it fails."""
    di = step.di2
    Z = ctx.Z
    err_index = np.flatnonzero(np.diag(step.Q2) != 0)         # findmin.m: Qt(:,:,2), the shocks of this period
    obs = np.argmax(Z[di] != 0, axis=1)
    obs_decl = ctx.r[obs]
    current_obs = step.y2[di] + ctx.ob.ys[obs_decl]
    ZZ = Z[di]
    weights = np.diag(ZZ @ step.P1_t @ ZZ.T)
    init = np.zeros(ctx.n)
    init[ctx.r] = step.a_prev
    sim = dict(ctx.sim)

    def run(x):
        return ctx.solver.solve(np.asarray(x, float).reshape(1, -1), init, sim, exo_pos=err_index)

    def cost(x):
        flag, out = run(x)
        if flag:
            return 1.0e10
        return float(np.mean((out.piecewise[0, obs_decl] - current_obs) ** 2 / weights))

    y = fminsearch_octave(cost, np.zeros(len(err_index)))
    flag, out = run(y)
    return None if flag else out


def _brute_force_two(ctx, step, best):
    """The two-constraint brute-force regime guesses of kalman_update_engine.m."""
    base1 = ((0,), (1,))
    use, info2, c = None, 1, None

    def new_solution(c):
        return info2 == 0 and not (best.error_flag == 0 and c.regimes == best.regimes)

    for jk in (0, 1):
        for kk in range(1, 6):
            for jr in (0, 1):
                for kind in (1, 2):
                    cur = ((0, 1, 0), (1, 5, 5 + 4 * kk)) if kind == 1 else ((1, 0), (1, 1 + 4 * kk))
                    for kj in range(1, 2 + (1 if jk > 0 else 0)):
                        if jk == 0:
                            other = base1
                        elif kj == 1:
                            other = ((1, 0), (1, 1 + 4 * jk))
                        else:
                            other = ((0, 1, 0), (1, 5, 5 + 4 * jk))
                        g = (cur, other) if jr == 0 else (other, cur)
                        c = _algo(ctx, step, regimes0=[g, ctx.base], guess_regime=True)
                        info2 = c.error_flag
                        if info2 == 0:
                            use = c
                            if new_solution(c):
                                break
                    if new_solution(c):
                        break
                if new_solution(c):
                    break
            if use is not None:
                return use, 0
        if use is not None:
            return use, 0
    return use, info2


@dataclass
class PKFResult:
    LIK: float                       # minus the log likelihood (after the presample)
    lik: np.ndarray                  # per-period contributions (0.5 * Dynare's lik)
    a0: np.ndarray                   # (mm, T) updated (filtered) states a_t|t
    a1: np.ndarray                   # (mm, T + 1) one-step-ahead predictions a_t|t-1 (a1[:, T]: a_T+1|T)
    P0: np.ndarray                   # (T, mm, mm) P_t|t
    P1: np.ndarray                   # (T, mm, mm) P_t|t-1
    regimes: list                    # regime of each period t (regimes_(t) after the update)
    error_code: int = 0
    error_period: int = 0
    TT: np.ndarray = None            # (T + 2, mm, mm) transitions: TT[t] into period t + 1 (0-based)
    RR: np.ndarray = None
    CC: np.ndarray = None
    v: np.ndarray = None             # (pp, T) innovations (sequential ones for the univariate filter)
    Fi: np.ndarray = None
    Ki: np.ndarray = None
    rejected_at: int = 0             # likelihood_base_value: the period after which the upper bound fell below it (0: not stopped)
    #: the periods (from 1) whose accepted regime search cycled (filter.periodic_solution); not in Dynare's oo_
    periodic_periods: np.ndarray = field(default_factory=lambda: np.zeros(0, int))

    #: which code ran: "compiled", "compiled (3 of 120 periods in Python)" or "Python: <why>"
    route: str = ""

    def quarters_at_bound(self) -> np.ndarray:
        """``(periods, constraints)``: in how many periods, from each period on, the constraint is expected to bind (the
        regime the filter settled on for that period; 0: not expected to bind)."""
        out = np.zeros((len(self.regimes), len(self.regimes[0]) if self.regimes else 0), int)
        for t, reg in enumerate(self.regimes):
            for c, (flags, starts) in enumerate(reg):
                out[t, c] = sum(starts[i + 1] - starts[i] for i in range(len(starts) - 1) if flags[i])
        return out

    def period_table(self, names=None, dates=None) -> "PeriodTable":
        """One row per period: ``period`` (from 1, or ``dates``), ``log_likelihood`` (the period's contribution, the
        presample included) and for every constraint ``binding`` (it binds in this period), ``quarters`` (see
        :meth:`quarters_at_bound`) and ``starts_in`` (periods until the first of them; -1: none).  ``names``: the
        constraints' names.  A dict of columns (``pandas.DataFrame(table)`` takes it); printing gives the table."""
        T = len(self.regimes)
        q = self.quarters_at_bound()
        names = list(names) if names is not None else [str(c + 1) for c in range(q.shape[1])]
        if len(names) != q.shape[1]:
            raise ValueError(f"period_table: {q.shape[1]} constraints, {len(names)} names")
        out = PeriodTable(period=list(dates) if dates is not None else list(range(1, T + 1)),
                          log_likelihood=[-float(x) for x in np.asarray(self.lik)[:T]])
        if len(out["period"]) != T:
            raise ValueError(f"period_table: {T} periods, {len(out['period'])} dates")
        for c, n in enumerate(names):
            first = [next((s[i] - 1 for i in range(len(f)) if f[i]), -1) for f, s in (reg[c] for reg in self.regimes)]
            out[f"binding_{n}"] = [s == 0 for s in first]
            out[f"quarters_{n}"] = [int(v) for v in q[:, c]]
            out[f"starts_in_{n}"] = first
        return out


class PeriodTable(dict):
    """A dict of equally long columns that prints as a table (:meth:`PKFResult.period_table`)."""

    def __str__(self):
        def text(v):
            return ("yes" if v else "no") if isinstance(v, bool) else f"{v:.4f}" if isinstance(v, float) else str(v)
        cols = [[k] + [text(v) for v in col] for k, col in self.items()]
        widths = [max(map(len, c)) for c in cols]
        return "\n".join("  ".join(c[i].rjust(w) for c, w in zip(cols, widths)) for i in range(len(cols[0])))

    __repr__ = __str__


def _seqsum_half(x, presample):
    """``sum(0.5*x(presample+1:end))`` in Octave's order (left to right)."""
    acc = 0.0
    for v in np.asarray(x, float)[presample:].tolist():
        acc += 0.5 * v
    return acc


def _first_prediction(ctx, P):
    """``P`` with the shock variances of period 1 (heteroskedastic_filter; Dynare bug heteroskedastic-first-period)."""
    if ctx.Qv is None:
        return P
    from .heteroskedastic import first_period_change, first_prediction
    return first_prediction(P, first_period_change(ctx.R0, ctx.Q, ctx.Qt(0)),
                            getattr(ctx.ob.model, "_replicate_dynare_bugs", False), ctx.ob.model,
                            rest=(ctx.T0 != 0).any(axis=0) | (ctx.Z != 0).any(axis=0))


def riccati_start(ctx, P):
    """The covariance matrix of the state of period 0 for ``lik_init = 4``, from the Riccati equation's solution ``P``.  ``P`` is that of
    the prediction for a period given the data before it.  The piecewise Kalman filter predicts period 1 itself, so that it needs the matrix after the
    update with the data of period 0; its prediction in the base regime is ``P`` again.  Dynare hands over ``P`` (bug
    occbin-lik-init-4-predicted-twice)."""
    from .kalman import updated_covariance
    P0 = updated_covariance(P, np.argmax(ctx.Z, axis=1), ctx.H)
    if np.max(np.abs(ctx.T0 @ (P - P0) @ ctx.T0.T), initial=0.0) <= 1e-13 * np.max(np.abs(P), initial=0.0):
        return P0                                         # nothing is carried over from period 0
    if dynare_bug("occbin-lik-init-4-predicted-twice", getattr(ctx.ob.model, "_replicate_dynare_bugs", False), ctx.ob.model):
        return P
    ctx.start_updated = True
    return P0


def _max_data_density(ctx, P0, data_index, fpou, lik_init, harvey, riccati_tol, no_more_missing):
    """``max_data_density`` (subfunction of missing_observations_kalman_filter.m): for each period, the log determinant term of the
    likelihood with the base-regime filter covariances (the density at its maximum), from the initial covariance ``P0``
    (``data_index`` the observed rows of each period).  With lik_init = 2, Harvey_scale_factor = 0 and first_period_occbin_update = 1,
    the first covariance is T P T' + R Q R'.  In Octave mode Octave's products, ``det`` and ``inv`` (the log determinants of a nearly
    singular F carry the rounding)."""
    from . import octave_la as _ola
    from . import reflapack as _rl
    from .kalman import _clog, _seqsum
    T, R, Q, Z, H = ctx.T0, ctx.R0, ctx.Q, ctx.Z, ctx.H
    exact = _rl.exact()
    rescale = bool(ctx.o.get("rescale_prediction_error_covariance", False))

    def mt(A, B, tb=False):
        return _rl.mtimes(A, B, tb=tb) if exact else (A @ B.T if tb else A @ B)
    last = len(data_index)
    lik = np.zeros(last)
    P = np.tril(P0) + np.tril(P0, -1).T                  # missing_observations_kalman_filter.m: P = tril(P) + tril(P,-1)'
    QQ = mt(mt(R, ctx.Qt(0)), R, tb=True)                # heteroskedastic_filter: the first period's, as Dynare
    if lik_init == 2 and harvey == 0 and fpou == 1:
        P = mt(mt(T, P), T, tb=True) + QQ
    elif fpou == 1 and getattr(ctx, "start_updated", False):       # riccati_start: P is the covariance of period 0
        P = _first_prediction(ctx, mt(mt(T, P), T, tb=True) + QQ)
    elif fpou == 1:                                      # (else _pkf_forward has corrected it)
        P = _first_prediction(ctx, P)
    oldK = None
    notsteady = True
    log_dF = 0.0
    for t in range(1, last + 1):
        di = np.asarray(data_index[t - 1], int)
        if ctx.Qv is not None:                           # Qvec(:,:,t+1); no steady-state shortcut
            QQ = mt(mt(R, ctx.Qv[:, :, t]), R, tb=True)
        if not notsteady:
            lik[t - 1] = log_dF + len(di) * LOG2PI
        elif di.size == 0:
            P = mt(mt(T, P), T, tb=True) + QQ
        else:
            z = Z[di, :]
            F = mt(mt(z, P), z, tb=True) + H[np.ix_(di, di)]
            iF = None
            if exact and F.shape[0] <= _ola.KMAX and np.isfinite(F).all():
                if rescale:
                    sig = np.sqrt(np.diag(F))
                    ss = np.outer(sig, sig)
                    _, dFs, _ = _ola.inv_det_rcond(F / ss, False, False)
                    _, _, iFs = _ola.inv_det_rcond(F / ss, True, False)
                    log_dF = float(_clog(dFs)) + 2 * _seqsum(_rl.log(sig))
                    iF = (np.full(F.shape, np.inf) if iFs is None else iFs) / ss
                else:
                    _, dF, iF0 = _ola.inv_det_rcond(F, True, True)          # rcond(F), det(F), inv(F) of one variable
                    log_dF = float(_clog(dF))
                    iF = np.full(F.shape, np.inf) if iF0 is None else iF0
            else:
                with np.errstate(all="ignore"):
                    if rescale:
                        sig = np.sqrt(np.diag(F))
                        ss = np.outer(sig, sig)
                        log_dF = float(np.log(np.linalg.det(F / ss)) + 2 * np.sum(np.log(sig)))
                        iF = np.linalg.inv(F / ss) / ss
                    else:
                        log_dF = float(np.log(np.linalg.det(F)))
                        iF = np.linalg.inv(F)
            lik[t - 1] = log_dF + len(di) * LOG2PI
            K = mt(mt(P, z.T), iF)
            P = mt(mt(T, P - mt(mt(K, z), P)), T, tb=True) + QQ
            if t >= no_more_missing and ctx.Qv is None:
                kv = K.ravel(order="F")
                notsteady = oldK is None or float(np.max(np.abs(kv - oldK))) > riccati_tol
                oldK = kv
    return lik


def _pkf_forward(ctx: _PKFContext, Y, a, P, data_index=None, presample=0, univariate=False, regimes_init=None,
                 first_period_occbin_update=None, check_inf=True, base_value=None, lik_init=1, harvey=10.0, riccati_tol=1e-6,
                 no_more_missing=1, trace=None, want_PK=False, diffuse=None) -> PKFResult:
    """Forward pass of the piecewise Kalman filter: missing_observations_kalman_filter.m with
    ``occbin_.status`` (multivariate, likelihood) or the forward loop of
    missing_DiffuseKalmanSmootherH3_Z.m with OccBin (univariate, smoother).  ``trace`` (a list of ``last`` entries): entry i
    becomes the regimes of the periods t, t+1, t+2 after the update of period t = i + 1 and the rule (T, R, C) of period t+1
    (all variables), for the particle filter (occbin_ppf.py)."""
    o = ctx.o
    Z, H = ctx.Z, ctx.H
    pp, last = Y.shape
    mm = ctx.mm
    tol = ctx.kalman_tol
    if data_index is None:
        data_index = [np.flatnonzero(~np.isnan(Y[:, t])) for t in range(last)]
    fpou = int(o["likelihood.first_period_occbin_update"]) if first_period_occbin_update is None \
        else first_period_occbin_update
    use_updated = bool(o["likelihood.use_updated_regime"]) if not univariate else True
    TT = np.repeat(ctx.T0[None], last + 2, axis=0)
    RR = np.repeat(ctx.R0[None], last + 2, axis=0)
    CC = np.zeros((last + 2, mm))
    base = ctx.base
    regimes_ = [base] * (last + 3)
    if regimes_init is not None:
        regimes_[:len(regimes_init)] = list(regimes_init)
    a0 = np.zeros((mm, last))
    a1 = np.zeros((mm, last + 1))
    aK = np.zeros((mm, last + 1))            # Dynare's aK(1,:,:): piecewise one-step-ahead predictions
    P0 = np.zeros((last, mm, mm))
    P1 = np.zeros((last, mm, mm))
    vv = np.zeros((pp, last))
    Fi = np.zeros((pp, last))
    Ki = np.zeros((last, mm, pp))
    lik = np.zeros(last)
    cyc = np.zeros(last, np.int32)            # periodic_periods
    P = np.tril(P) + np.tril(P, -1).T
    nk = ctx.nk
    aKk = np.zeros((nk, mm, last + nk)) if univariate else None      # Dynare's aK and PK of the smoother's forward pass
    PKk = np.zeros((nk, mm, mm, last + nk)) if univariate and want_PK else None
    a = np.asarray(a, float).copy()

    def fail(code, t):
        out = PKFResult(np.inf, lik, a0, a1, P0, P1, regimes_[:last], code, t, TT, RR, CC, vv, Fi, Ki)
        out.ainit, out.Pinit, out.route = ainit, Pinit, route()
        if aKk is not None:                     # what the smoother keeps of a pass that stopped
            out.aKk = aK[None].copy() if nk == 1 else aKk
        return out

    def route():
        if why:
            return "Python: " + why
        return "compiled" + (f" ({by_hand} of {last} periods in Python)" if by_hand else "")

    ainit = Pinit = None
    d = 0
    if diffuse is not None:      # smoother, diffuse filter: the first d periods are done; the Kalman update is not used before d + 2
        d = diffuse["d"]
        fpou = max(d + 2, fpou)
        a1[:, :d] = np.array(diffuse["a1"]).T
        a0[:, :d] = np.array(diffuse["a"]).T
        aK[:, 1:d + 1] = np.array(diffuse["a1"][1:] + [diffuse["next_a"]]).T
        ainit, Pinit = diffuse["ainit"], diffuse["Pstar_init"]
        a, P = diffuse["next_a"].copy(), diffuse["next_P"].copy()
        if aKk is not None:
            for t in range(d):
                aKk[0, :, t + 1] = aK[:, t + 1]
                for j in range(1, nk):
                    aKk[j, :, t + 1 + j] = ctx.T0 @ aKk[j - 1, :, t + j]
    todo = 1                                  # the period this code does next (compiled: the kernel did those before it)
    # options_.likelihood_base_value (rejection_objective_function.m): an upper bound of the likelihood, updated with each period's
    # term, stops the filter once it falls below the base value
    if not univariate and fpou > 1 and d == 0:            # P: the covariance of the first prediction (with fpou = 1 of the state before it)
        P = _first_prediction(ctx, P)
    likUB = None if base_value is None else _max_data_density(ctx, P, data_index, fpou, lik_init, harvey, riccati_tol, no_more_missing)

    def rejected(upto):
        lik_ub = likUB
        out = PKFResult(_seqsum_half(lik_ub, presample), 0.5 * lik_ub, a0, a1, P0, P1, regimes_[:last + 1], 0, 0, TT, RR, CC, vv, Fi, Ki)
        out.ainit, out.Pinit, out.aK, out.rejected_at, out.route = ainit, Pinit, aK, upto, route()
        return out
    compiled = None
    #: why the Python code runs, and the number of periods it did where the compiled code runs
    why = ("the forecast steps beyond one period (filter_step_ahead)" if nk != 1 or want_PK else "" if ctx.Qv is None else "heteroskedastic_filter")
    if fpou != 1:
        why = f"first_period_occbin_update = {fpou}"
    elif likUB is not None:
        why = "the check that rejects a point early (fast_likelihood_evaluation_for_rejection)"
    by_hand = 0
    if not why:
        from . import occbin_kernel as _ok
        try:
            compiled = _ok.Pkf(ctx, Y, data_index, a, P, regimes_, dict(lik=lik, a0=a0, a1=a1, aK=aK, P0=P0, P1=P1, vv=vv, TT=TT, RR=RR, CC=CC,
                                                                       Fi=Fi, Ki=Ki, cyc=cyc), univariate, check_inf, trace)
        except _ok.GiveUp as exc:
            why = str(exc) or "the model"
    for t in range(d + 1, last + 1):          # 1-based as in Dynare
        i = t - 1
        if compiled is not None and t >= compiled.next:
            if t == 1:
                ainit, Pinit = a.copy(), P.copy()
            try:
                nxt = compiled.run(t)
            except _ok.GiveUp as exc:
                nxt, compiled = compiled.stop(), None
                why = str(exc) or f"from period {nxt} on, numbers that the compiled code does not take"
            else:
                compiled.next = nxt + 1
            if nxt > last:
                a = a1[:, last].copy()
                break
            if nxt > t:                       # the prediction for the period the kernel leaves to this code
                a = a1[:, nxt - 1].copy()
                P = TT[nxt - 1] @ P0[nxt - 2] @ TT[nxt - 1].T + RR[nxt - 1] @ ctx.Q @ RR[nxt - 1].T
            if compiled is not None and compiled.code:
                a1[:, nxt - 1], P1[nxt - 1] = a, P
                return fail(compiled.code, nxt)
            todo = nxt
        if t < todo:
            continue
        by_hand += 1
        if likUB is not None and t > 1:
            likUB[t - 2] = lik[t - 2]
            if -_seqsum_half(likUB, presample) < base_value:
                return rejected(t - 1)
        a1[:, i] = a
        P1[i] = P
        C, R, T = CC[t], RR[t], TT[t]
        QQ = R @ ctx.Qt(i) @ R.T          # univariate filter at t = 1 (missing_DiffuseKalmanSmootherH3_Z.m)
        if t == 1:
            Pinit, ainit = P1[0].copy(), a1[:, 0].copy()
        di = data_index[i]
        if univariate and t < fpou:
            # missing_DiffuseKalmanSmootherH3_Z.m before first_period_occbin_update: the linear
            # univariate filter with the base-regime matrices
            if t == 1:
                a = T @ a + C
                P = T @ P @ T.T + QQ
                a1[:, 0], P1[0] = a, P
            at, Pt = a.copy(), P.copy()
            Hd = np.diag(H)
            for ii in di:
                Zi = Z[ii]
                vv[ii, i] = Y[ii, i] - Zi @ at
                Fi[ii, i] = Zi @ Pt @ Zi + Hd[ii]
                Ki[i][:, ii] = Pt @ Zi
                if Fi[ii, i] > tol:
                    at = at + Ki[i][:, ii] * vv[ii, i] / Fi[ii, i]
                    Pt = Pt - np.outer(Ki[i][:, ii], Ki[i][:, ii]) / Fi[ii, i]
                    Pt = (Pt + Pt.T) / 2
            a0[:, i], P0[i] = at, Pt
            Tn, Cn = TT[t], CC[t]
            a = Tn @ at + Cn
            QQn = RR[t] @ ctx.Qt(t) @ RR[t].T
            P = Tn @ Pt @ Tn.T + QQn
            P = (P + P.T) / 2
            aK[:, i + 1] = a
            aKk[0, :, t] = a                          # k steps ahead before first_period_occbin_update: the linear recursion
            for j in range(1, nk):
                aKk[j, :, t + j] = Tn @ aKk[j - 1, :, t + j - 1]
            if PKk is not None:
                Pf = P
                for j in range(nk):
                    if j:
                        Pf = Tn @ Pf @ Tn.T + QQn
                    PKk[j, :, :, t + j] = Pf
            continue
        if t < fpou or not use_updated:
            # the linear branch (Dynare uses it before first_period_occbin_update): the prediction of period t + 1 has that
            # period's shock covariance (heteroskedastic_filter: Qvec(:,:,t+1))
            QQ = R @ ctx.Qt(t) @ R.T
            if len(di) == 0:
                a = T @ a + C
                P = T @ P @ T.T + QQ
            else:
                z = Z[di]
                v = Y[di, i] - z @ a
                F = z @ P @ z.T + H[np.ix_(di, di)]
                if t < fpou and _rcond(F) < tol:
                    sig = np.sqrt(np.diag(F))
                    if np.any(np.diag(F) < tol) or _rcond(F / np.outer(sig, sig)) < tol:
                        return fail(320, t)
                with np.errstate(all="ignore"):
                    iF = np.linalg.inv(F)
                    lik[i] = np.log(np.linalg.det(F)) + v @ iF @ v + len(di) * LOG2PI
                if t < fpou:
                    K = P @ z.T @ iF
                    P0[i] = P - K @ z @ P
                    a0[:, i] = a + K @ v
                    vv[di, i] = v
                    P = T @ (P - K @ z @ P) @ T.T + QQ
                    a = T @ (a + K @ v) + C
                    aK[:, i + 1] = a
        if t >= fpou:
            if t == 1:
                step = _Step(ctx, ainit, ainit, Pinit, Pinit, np.zeros(0, int), data_index[0], Y[:, 0],
                             TT[0], RR[0], CC[0], np.zeros(pp), np.zeros(pp), np.zeros((mm, pp)), univariate, t=t)
            else:
                step = _Step(ctx, a0[:, i - 1], a1[:, i - 1], P0[i - 1], P1[i - 1], data_index[i - 1], di,
                             Y[:, i], TT[i], RR[i], CC[i], vv[:, i - 1], Fi[:, i - 1], Ki[i - 1], univariate, t=t)
            step.P1_t = P
            res = _engine(ctx, t, step, (regimes_[i], regimes_[i + 1]))
            likx = res.lik
            if not univariate and t < int(o["likelihood.first_period_binding_regime_allowed"]) \
                    and res.regimes[0] != base:
                likx = np.inf
            if res.error_flag:
                return fail(res.error_flag, t)
            if check_inf and np.isinf(likx):
                return fail(320, t)
            if use_updated:
                lik[i] = likx
            cyc[i] = res.cycled
            regimes_[i:i + 3] = list(res.regimes)
            if trace is not None:
                trace[i] = (tuple(res.regimes), res.T[1], res.R[1], res.C[1])
            a0[:, i] = res.a[:, 0]
            a1[:, i] = res.a1[:, 1]
            a = res.a[:, 1].copy()
            aK[:, i + 1] = a
            if aKk is not None:
                for j in range(nk):
                    aKk[j, :, t + j] = res.a[:, 1 + j]
                if PKk is not None:
                    Pk = res.P
                    if res.P_own is not None and not dynare_bug("occbin-k-step-variance-regimes",
                                                                getattr(ctx.ob.model, "_replicate_dynare_bugs", False), ctx.ob.model):
                        Pk = res.P_own
                    for j in range(nk):
                        PKk[j, :, :, t + j] = Pk[1 + j]
            vv[di, i] = res.v2[di]
            if univariate:
                Fi[di, i] = res.Fi2[di]
                Ki[i][:, di] = res.Ki2[:, di]
            TT[i], TT[i + 1] = res.T
            RR[i], RR[i + 1] = res.R
            CC[i], CC[i + 1] = res.C
            P0[i] = res.P[0]
            P1[i] = res.P1_2
            P = res.P[1]
            if compiled is not None:
                try:
                    compiled.done(t)
                except _ok.GiveUp:            # a regime that is not a node of the trie
                    compiled, why = None, f"from period {t + 1} on, a regime whose last spell binds"
                    todo = t + 1
    if likUB is not None:
        likUB[last - 1] = lik[last - 1]
        if -_seqsum_half(likUB, presample) < base_value:
            return rejected(last)
    a1[:, last] = a
    lik = 0.5 * lik
    LIK = float(np.sum(lik[presample:]))
    out = PKFResult(LIK, lik, a0, a1, P0, P1, regimes_[:last + 1], 0, 0, TT, RR, CC, vv, Fi, Ki)
    out.ainit, out.Pinit, out.aK, out.route = ainit, Pinit, aK, route()
    if aKk is not None and nk == 1:          # the one-step forecasts (also the compiled periods)
        aKk = aK[None].copy()
    out.aKk, out.PKk, out.Pnext = aKk, PKk, P
    out.periodic_periods = np.flatnonzero(cyc) + 1
    return out


def piecewise_kalman_filter(ctx: _PKFContext, Y, a, P, data_index=None, presample=0, kalman_tol=None, first_date=None,
                            final=False, **kw) -> PKFResult:
    """missing_observations_kalman_filter.m with ``occbin_.status`` (the likelihood of
    dsge_likelihood.m): ``Y`` (pp x T) observations minus their steady state (and trends), ``a``/``P``
    the initial prediction and covariance (period 1). ``LIK`` is minus the log likelihood."""
    if kalman_tol is not None:
        ctx.kalman_tol = float(kalman_tol)
    kw.setdefault("regimes_init", initial_regimes(ctx, "likelihood", Y.shape[1]))
    res = _pkf_forward(ctx, Y, a, P, data_index, presample, **kw)
    if not res.error_code:
        res.regimes = res.regimes[:Y.shape[1]]
        if not res.rejected_at and np.isfinite(res.LIK):
            periodic_solution_warning(ctx.ob.model, res.periodic_periods, first_date, ctx.o, final=final)
    return res


# ====================================================================== OccBin smoother
def _diffuse_forward(ctx, Y, a_init, Pstar, Pinf, data_index, TT, RR, CC, aK=None):
    """The exact diffuse periods of missing_DiffuseKalmanSmootherH3_Z.m (univariate).  ``Pstar``, ``Pinf``: compute_Pinf_Pstar's.
    ``aK`` (nk, mm, T + nk) receives their k-step forecasts.  None if the observed variables carry no diffuse variance."""
    Z, tol, dtol = ctx.Z, ctx.kalman_tol, ctx.diffuse_kalman_tol
    Hd = np.diag(ctx.H)
    pp, T = Y.shape
    mm = ctx.mm
    rank = lambda P: _rank(Z @ P @ Z.T, dtol)
    newRank = rank(Pinf)
    if not newRank:
        return None
    a1 = TT[0] @ np.asarray(a_init, float) + CC[0]
    d_ = dict(ainit=np.asarray(a_init, float).copy(), Pstar_init=np.array(Pstar, float), Pinf_init=np.array(Pinf, float),
              a=[], a1=[], Ps=[], Pi=[], v=[], Fstar=[], Finf=[], Kstar=[], Kinf=[])
    Ps = TT[0] @ Pstar @ TT[0].T + RR[0] @ ctx.Qt(0) @ RR[0].T
    Pi = np.array(Pinf, float)
    t = 0
    while newRank and t < T:
        a = a1.copy()
        d_["a1"].append(a1.copy())
        d_["Ps"].append(Ps.copy())
        d_["Pi"].append(Pi.copy())
        v, Fs, Fi = np.zeros(pp), np.zeros(pp), np.zeros(pp)
        Ks, Ki = np.zeros((mm, pp)), np.zeros((mm, pp))
        for i in np.asarray(data_index[t], int):
            Zi = Z[i]
            v[i] = Y[i, t] - Zi @ a
            Fs[i] = Zi @ Ps @ Zi + Hd[i]
            Fi[i] = Zi @ Pi @ Zi
            Ks[:, i] = Ps @ Zi
            if Fi[i] > dtol and newRank:
                Ki[:, i] = Pi @ Zi
                KF = Ki[:, i] / Fi[i]
                a = a + KF * v[i]
                Ps = Ps + np.outer(Ki[:, i], KF) * (Fs[i] / Fi[i]) - np.outer(Ks[:, i], KF) - np.outer(KF, Ks[:, i])
                Pi = Pi - np.outer(Ki[:, i], Ki[:, i]) / Fi[i]
            elif Fs[i] > tol:
                a = a + Ks[:, i] * v[i] / Fs[i]
                Ps = Ps - np.outer(Ks[:, i], Ks[:, i]) / Fs[i]
        for k, x in zip(("a", "v", "Fstar", "Finf", "Kstar", "Kinf"), (a, v, Fs, Fi, Ks, Ki)):
            d_[k].append(x)
        Tn = TT[t + 1]
        a1 = Tn @ a + CC[t + 1]
        if aK is not None:
            aK[0, :, t + 1] = a1
            for j in range(1, aK.shape[0]):
                aK[j, :, t + 1 + j] = Tn @ aK[j - 1, :, t + j]
        Ps = Tn @ Ps @ Tn.T + RR[t + 1] @ ctx.Qt(t + 1) @ RR[t + 1].T
        Pi = Tn @ Pi @ Tn.T
        newRank = rank(Pi)
        t += 1
    d_.update(d=t, next_a=a1, next_P=Ps)
    return d_


def _diffuse_backward(ctx, df, r0, TT, RR, data_index, alphahat, etahat, want_V, N0, V):
    """The backward recursions of the diffuse periods (Koopman and Durbin, 2000): fills ``alphahat``, ``etahat`` (and ``V``)
    for periods 1..d; returns ``alphahat0`` (and ``V0``).  ``r0``, ``N0``: from the non-diffuse periods."""
    Z, tol, dtol = ctx.Z, ctx.kalman_tol, ctx.diffuse_kalman_tol
    mm, d = ctx.mm, df["d"]
    eye = np.eye(mm)
    r1 = np.zeros(mm)
    if want_V:
        N1, N2 = np.zeros((mm, mm)), np.zeros((mm, mm))
    for t in range(d - 1, -1, -1):
        v, Fs, Fi, Ks, Ki = (df[k][t] for k in ("v", "Fstar", "Finf", "Kstar", "Kinf"))
        for i in np.asarray(data_index[t], int)[::-1]:
            Zi = Z[i]
            if Fi[i] > dtol:
                Linf = eye - np.outer(Ki[:, i], Zi) / Fi[i]
                L0 = np.outer(Ki[:, i] * (Fs[i] / Fi[i]) - Ks[:, i], Zi) / Fi[i]
                r1 = Zi * v[i] / Fi[i] + L0.T @ r0 + Linf.T @ r1
                r0 = Linf.T @ r0
                if want_V:
                    N2 = (-np.outer(Zi, Zi) / Fi[i] ** 2 * Fs[i] + Linf.T @ N2 @ Linf + Linf.T @ N1 @ L0 + L0.T @ N1.T @ Linf
                          + L0.T @ N0 @ L0)
                    N1 = np.outer(Zi, Zi) / Fi[i] + Linf.T @ N1 @ Linf + L0.T @ N0 @ Linf
                    N0 = Linf.T @ N0 @ Linf
            elif Fs[i] > tol:
                Li = eye - np.outer(Ks[:, i], Zi) / Fs[i]
                r0 = Zi * v[i] / Fs[i] + Li.T @ r0
                if want_V:
                    N0 = np.outer(Zi, Zi) / Fs[i] + Li.T @ N0 @ Li
        Ps, Pi = df["Ps"][t], df["Pi"][t]
        alphahat[:, t] = df["a1"][t] + Ps @ r0 + Pi @ r1
        etahat[:, t] = ctx.Qt(t) @ RR[t].T @ r0
        T = TT[t]
        if want_V:
            X = Pi @ N1 @ Ps
            V[t] = Ps - Ps @ N0 @ Ps - X.T - X - Pi @ N2 @ Pi
            N0, N1, N2 = T.T @ N0 @ T, T.T @ N1 @ T, T.T @ N2 @ T
        r0, r1 = T.T @ r0, T.T @ r1
    Ps, Pi = df["Pstar_init"], df["Pinf_init"]
    a0 = df["ainit"] + Ps @ r0 + Pi @ r1
    if not want_V:
        return a0, None
    X = Pi @ N1 @ Ps
    return a0, Ps - Ps @ N0 @ Ps - X.T - X - Pi @ N2 @ Pi


def _univariate_backward(ctx, a1, P1, v, Fi, Ki, TT, RR, data_index, ainit, Pinit, want_V=False, diffuse=None):
    """Backward pass of missing_DiffuseKalmanSmootherH3_Z.m (non-diffuse part) with time-varying
    ``TT``/``RR`` (0-based: ``TT[t]`` is the transition into period t + 1).  With ``want_V`` it also returns the smoothed state
    uncertainty ``V[t] = P1[t] - P1[t] N[t] P1[t]`` (T, mm, mm) and that of period 0 (``state_uncertainty_flag``)."""
    Z, tol = ctx.Z, ctx.kalman_tol
    mm, T = a1.shape[0], len(data_index)
    alphahat = np.zeros((mm, T))
    etahat = np.zeros((ctx.nexo, T))
    ri = np.zeros(mm)
    d = 0 if diffuse is None else diffuse["d"]
    if not want_V and ctx.Qv is None and not d:
        from . import occbin_kernel as _ok
        out = _ok.univariate_backward(ctx, a1, P1, v, Fi, Ki, TT, RR, data_index)
        if out is not None:
            return out[0], out[1], ainit + Pinit @ out[2]
    if want_V:
        Ni = np.zeros((mm, mm))
        V = np.zeros((T, mm, mm))
        eye = np.eye(mm)
    for t in range(T - 1, d - 1, -1):
        for i in np.asarray(data_index[t], int)[::-1]:
            if Fi[i, t] > tol:
                if want_V:
                    Li = eye - np.outer(Ki[t][:, i], Z[i]) / Fi[i, t]
                    Ni = np.outer(Z[i], Z[i]) / Fi[i, t] + Li.T @ Ni @ Li
                ri = Z[i] * v[i, t] / Fi[i, t] + ri - Z[i] * (Ki[t][:, i] @ ri) / Fi[i, t]
        alphahat[:, t] = a1[:, t] + P1[t] @ ri
        etahat[:, t] = ctx.Qt(t) @ RR[t].T @ ri
        ri = TT[t].T @ ri
        if want_V:
            V[t] = P1[t] - P1[t] @ Ni @ P1[t]
            Ni = TT[t].T @ Ni @ TT[t]
    if d:
        alphahat0, V0 = _diffuse_backward(ctx, diffuse, ri, TT, RR, data_index, alphahat, etahat, want_V,
                                          Ni if want_V else None, V if want_V else None)
        return (alphahat, etahat, alphahat0, V, V0) if want_V else (alphahat, etahat, alphahat0)
    alphahat0 = ainit + Pinit @ ri
    if want_V:
        return alphahat, etahat, alphahat0, V, Pinit - Pinit @ Ni @ Pinit
    return alphahat, etahat, alphahat0


def _tv_forward(ctx, Y, a_init, P_init, data_index, TT, RR, CC, prediction=False, diffuse=None):
    """Forward univariate filter of missing_DiffuseKalmanSmootherH3_Z.m with given time-varying
    matrices (DSGE_smoother iterations, ``first_period_occbin_update = inf``).  ``prediction``: ``P_init`` is the covariance of the
    prediction for period 1, not of the state of period 0 (DsgeSmoother.m without OccBin)."""
    Z, tol = ctx.Z, ctx.kalman_tol
    Hd = np.diag(ctx.H)
    pp, T = Y.shape
    mm = ctx.mm
    a = np.zeros((mm, T))
    a1 = np.zeros((mm, T + 1))
    P1 = np.zeros((T, mm, mm))
    v, Fi, Ki = np.zeros((pp, T)), np.zeros((pp, T)), np.zeros((T, mm, pp))
    Pn = np.array(P_init, float)
    an = np.asarray(a_init, float).copy()
    d = 0
    if diffuse is not None:               # the exact diffuse periods first; a, P1 and Fi of those are not used (P1 is zero there)
        d = diffuse["d"]
        a1[:, :d] = np.array(diffuse["a1"]).T
        a[:, :d] = np.array(diffuse["a"]).T
        an, Pn = diffuse["next_a"], diffuse["next_P"]
    for t in range(d, T):
        if t == 0:
            an = TT[0] @ an + CC[0]
            if not prediction:
                Pn = TT[0] @ Pn @ TT[0].T + RR[0] @ ctx.Qt(0) @ RR[0].T
            else:
                Pn = _first_prediction(ctx, Pn)
            from . import occbin_kernel as _ok
            out = None if ctx.Qv is not None else _ok.univariate_forward(ctx, Y, an, Pn, data_index, TT, RR, CC)
            if out is not None:
                return out
        a1[:, t] = an
        P1[t] = Pn
        at, Pt = an.copy(), Pn.copy()
        for i in np.asarray(data_index[t], int):
            Zi = Z[i]
            v[i, t] = Y[i, t] - Zi @ at
            Fi[i, t] = Zi @ Pt @ Zi + Hd[i]
            Ki[t][:, i] = Pt @ Zi
            if Fi[i, t] > tol:
                at = at + Ki[t][:, i] * v[i, t] / Fi[i, t]
                Pt = Pt - np.outer(Ki[t][:, i], Ki[t][:, i]) / Fi[i, t]
                Pt = (Pt + Pt.T) / 2
        a[:, t] = at
        Tn, Cn = TT[t + 1], CC[t + 1]
        an = Tn @ at + Cn
        Pn = Tn @ Pt @ Tn.T + RR[t + 1] @ ctx.Qt(t + 1) @ RR[t + 1].T
        Pn = (Pn + Pn.T) / 2
    a1[:, T] = an
    return a, a1, P1, v, Fi, Ki


@dataclass
class OccbinSmootherResult:
    """Output of :func:`occbin_smoother`. States are in deviations from the steady state, in
    declaration order, shape (T, n_endo); shocks (T, n_exo)."""
    smoothed: np.ndarray             # oo_.SmoothedVariables - steady state
    shocks: np.ndarray               # oo_.SmoothedShocks
    updated: np.ndarray              # oo_.UpdatedVariables - steady state (real-time PKF, a_t|t)
    filtered: np.ndarray             # oo_.FilteredVariables - steady state (real-time PKF, a_t+1|t)
    smoothed0: np.ndarray            # smoothed state in period 0
    regime_history: list             # oo_.occbin.smoother.regime_history (T + 1 entries)
    realtime_regime_history: list    # oo_.occbin.smoother.realtime_regime_history
    linear_smoothed: np.ndarray = None   # oo_.occbin.linear_smoother (deviations, declaration order)
    linear_shocks: np.ndarray = None
    linear_updated: np.ndarray = None    # oo_.occbin.linear_smoother.UpdatedVariables - steady state
    error_flag: int = 0              # oo_.occbin.smoother.error_flag
    warning_flag: int = 0            # oo_.occbin.smoother.warning_flag
    iterations: int = 1
    regime_history_iter: list = field(default_factory=list)
    piecewise: np.ndarray = None     # simulation with the smoothed shocks (levels), oo_.occbin.smoother.simul.piecewise
    linear: np.ndarray = None        # the same ignoring the constraints (levels)
    ys: np.ndarray = None
    TT: np.ndarray = None            # (T + 1, n, n) regime-dependent transitions in declaration order (TT[t] into t + 1)
    RR: np.ndarray = None
    CC: np.ndarray = None
    converged: bool = True
    dr: dict = field(default_factory=dict)   # the arrays of Dynare's oo_.occbin.{linear_,}smoother in decision-rule order (alphahat, etahat,
                                             # ahat, aK, alphahat0, T0, R0, TT, RR, CC; "lin_*" for the linear smoother)
    #: the periods (from 1) whose regime search cycled in the real-time or conditional pass; not in Dynare's oo_
    periodic_periods: np.ndarray = field(default_factory=lambda: np.zeros(0, int))


def _redux_static(ctx, iv, alpha, alpha0, eta, TT, RR, CC, lagged=None, d=0):
    """DsgeSmoother.m's reconstruction with ``smoother_redux`` and OccBin of the variables outside the restricted state space (decision-rule
    order; ``iv``: the restricted positions, observed and predetermined) from the restricted rows of ``alpha`` (n x T), the shocks ``eta`` and
    the matrices of each period: ``y = AS a(t) + BS e(t) + CS``, or ``Tstar a(t-1) + Rstar e(t) + Cstar`` where the present states do not
    determine ``y``.  Smoothed values: ``alpha0`` is the state of period 0.  Updated values: ``lagged`` (n x T, column t: the state of
    period t given the data up to t + 1) and ``d`` diffuse periods; up to period ``d + 1`` DsgeSmoother.m leaves the second kind at zero, so
    that they lose the shock and the constant of their regime: corrected in period 1 without a diffuse phase (Dynare bug
    redux-occbin-updated-first-period; ``alpha0``: the state of period 0 given the data of period 1).  After a diffuse phase zero stays,
    as in the smoother without OccBin.

    It equals the full smoother's result as long as ``a(t) = T a(t-1) + R e(t) + C`` holds, which a regime search that cycles breaks
    (``pkf-cycle-two-states``: the state is of one regime sequence, the shock of another)."""
    from .smoother import _octave_pinv
    static = np.setdiff1d(np.arange(ctx.mm), iv)
    out = np.array(alpha, float)
    if not static.size:
        return out
    done = {}
    for t in range(out.shape[1]):
        key = (TT[t].tobytes(), RR[t].tobytes(), CC[t].tobytes())
        if key not in done:
            T, Tstar = TT[t][np.ix_(iv, iv)], TT[t][np.ix_(static, iv)]
            AS = Tstar @ _octave_pinv(T)
            done[key] = (AS, RR[t][static] - AS @ RR[t][iv], CC[t][static] - AS @ CC[t][iv], Tstar, RR[t][static], CC[t][static],
                         np.any(np.abs(AS @ T - Tstar) > 1e-12, axis=1))
        AS, BS, CS, Tstar, Rstar, Cstar, lag = done[key]
        now = ~lag
        out[static[now], t] = AS[now] @ alpha[iv, t] + BS[now] @ eta[:, t] + CS[now]
        if not lag.any():
            continue
        if lagged is None:
            before = alpha0 if t == 0 else alpha[:, t - 1]
        elif t > d:
            before = lagged[:, t - 1]
        elif d == 0:
            right = Tstar[lag] @ alpha0[iv] + Rstar[lag] @ eta[:, 0] + Cstar[lag]
            bug = np.abs(right).max() > 1e-12 * max(1.0, np.abs(alpha[iv, 0]).max()) and dynare_bug(
                "redux-occbin-updated-first-period", getattr(ctx.ob.model, "_replicate_dynare_bugs", False), ctx.ob.model)
            out[static[lag], 0] = 0.0 if bug else right
            continue
        else:
            out[static[lag], t] = 0.0
            continue
        out[static[lag], t] = Tstar[lag] @ before[iv] + Rstar[lag] @ eta[:, t] + Cstar[lag]
    return out


def _updated_shocks(ctx, rt, data_index, d):
    """missing_DiffuseKalmanSmootherH3_Z.m with ``smoother_redux``: the shocks of period t given the data up to t (``eetahat``; zero in the
    ``d`` diffuse periods) and, in column t - 1, the state of period t - 1 given the same data (``aalphahat``); then that of period 0."""
    n, T = rt.a0.shape
    eta, lagged, state0 = np.zeros((ctx.nexo, T)), np.zeros((n, T)), np.zeros(n)
    Z = ctx.Z
    for t in range(d, T):
        ri = np.zeros(n)
        for s in range(t, max(d, t - 1) - 1, -1):
            for i in np.asarray(data_index[s], int)[::-1]:
                if rt.Fi[i, s] > ctx.kalman_tol:
                    ri = Z[i] * rt.v[i, s] / rt.Fi[i, s] + ri - Z[i] * (rt.Ki[s][:, i] @ ri) / rt.Fi[i, s]
            if s == t:
                eta[:, t] = ctx.Qt(t) @ rt.RR[t].T @ ri
            else:
                lagged[:, s] = rt.a1[:, s] + rt.P1[s] @ ri
            ri = rt.TT[s].T @ ri
        if t == 0:
            state0 = rt.ainit + rt.Pinit @ ri
    return eta, lagged, state0


def occbin_smoother(ob: Occbin, Y, Q, H, obs_idx, options=None, data_index=None, lik_init=1, qz_criterium=1 - 1e-6,
                    Harvey_scale_factor=10.0, kalman_tol=1e-10, want_V=False, initial_state=None, Qvec=None, nk=1,
                    want_PK=False, redux=False, diffuse_kalman_tol=1e-6, first_date=None, final=False, want_decomp=False) -> OccbinSmootherResult:
    """OccBin smoother: Dynare's ``occbin.DSGE_smoother`` (with the default ``smoother_redux = false``:
    all endogenous variables are filter states). ``Y`` (pp x T) observations minus their steady
    state, ``Q`` covariance of the shocks, ``H`` of the measurement errors, ``obs_idx`` declaration
    indices of the observed variables.

    1. linear smoother (``oo_.occbin.linear_smoother``);
    2. real-time smoother: univariate piecewise Kalman filter (kalman_update_algo_3), then the
       backward pass with the regime-dependent matrices;
    3. simulation with the smoothed shocks from the smoothed initial state, and, while the regimes of
       the simulation differ from those used by the smoother, a smoother with the matrices of the
       new regimes (at most ``smoother.max_number_of_iterations`` passes), including Dynare's
       "conditional smoother" attempt.

    ``lik_init = 3`` (diffuse filter): the exact diffuse periods are linear and the piecewise Kalman filter is used from
    period d + 2 on, as DsgeSmoother.m.  ``lik_init = 4`` (Riccati equation): see :func:`riccati_start`; ``lik_init = 5``: the variance
    ``Harvey_scale_factor`` for the unit-root states only.

    ``redux`` (``smoother_redux``): the filter is the same (all variables are states); the k-step forecasts, and the smoothed and updated
    values of the variables that are neither observed nor predetermined, are those of DsgeSmoother.m's reconstruction.

    ``nk`` (``options_.nk``, the largest ``filter_step_ahead``) and ``want_PK`` (``filter_covariance``): as Dynare, the k-step
    forecasts ``dr['aK']`` (nk, mm, T + nk) and their covariances ``dr['PK']`` are those of the real-time pass, and ``dr['P']``
    (mm, mm, T + 1: the one-step-ahead covariances) is that of the last pass.  ``Qvec`` (n_exo, n_exo, T + 1):
    heteroskedastic_filter.
    """
    from .perturbation import dr_ordering
    o = dict(DEFAULTS) if options is None else dict(options)
    o["kalman_tol"] = kalman_tol
    m = ob.model
    order_var, state_var, counts = dr_ordering(m.lead_lag_incidence)
    inv = np.empty(m.n_endo, int)
    inv[order_var] = np.arange(m.n_endo)
    obs_idx = np.asarray(obs_idx, int)
    pp, T = Y.shape
    n = ob.n
    Z = np.zeros((pp, n))
    Z[np.arange(pp), inv[obs_idx]] = 1.0
    ctx = _PKFContext(ob, order_var, Z, np.asarray(H, float), np.asarray(Q, float), o, prefix="smoother")
    ctx.nk = nk = max(int(nk), 1)
    ctx.Qv = None if Qvec is None else np.asarray(Qvec, float)
    if data_index is None:
        data_index = [np.flatnonzero(~np.isnan(Y[:, t])) for t in range(T)]
    state_dr = np.arange(counts["nstatic"], counts["nstatic"] + counts["npred"] + counts["nboth"])
    fpou_s = int(o["smoother.first_period_occbin_update"])
    if fpou_s < 1:
        raise ValueError("smoother_first_period_occbin_update must be a positive integer")
    T0, R0 = ctx.T0, ctx.R0
    if lik_init == 1:
        from .kalman import lyapunov_symm
        P_init = lyapunov_symm(T0, R0 @ ctx.Q @ R0.T, qz_criterium)
    elif lik_init == 2:
        P_init = Harvey_scale_factor * np.eye(n)
    elif lik_init == 3:
        from .kalman import compute_Pinf_Pstar
        P_init, Pinf = compute_Pinf_Pstar(inv[obs_idx], T0, R0, ctx.Q, qz_criterium)
        ctx.diffuse_kalman_tol = float(diffuse_kalman_tol)
    elif lik_init == 4:                      # DsgeSmoother.m: it stops where the Riccati equation has no solution
        from .kalman import kalman_steady_state
        P_init = kalman_steady_state(T0, R0 @ ctx.Q @ R0.T, inv[obs_idx], ctx.H)
    elif lik_init == 5:
        from .kalman import lyapunov_symm, unit_root_initial_covariance
        P_init = unit_root_initial_covariance(T0, R0, ctx.Q, Harvey_scale_factor,
                                              lambda Tt, Rt, Qt: lyapunov_symm(Tt, Rt @ Qt @ Rt.T, qz_criterium), smoother=True)
    else:
        raise NotImplementedError("the OccBin smoother is available for lik_init = 1 to 5")
    P_linear = P_init                        # the linear smoother starts from the prediction for period 1
    P_linear0 = P_init                       # that of the state of period 0 in the linear smoother
    if lik_init == 4:
        from .kalman import smoothed_start
        P_init = riccati_start(ctx, P_init)
        P0 = smoothed_start(P_linear, T0, inv[obs_idx], ctx.H, getattr(ob.model, "_replicate_dynare_bugs", False), ob.model)
        P_linear0 = P_linear if P0 is None else P0
    # initial_state (estimate_initial_states_endogenous_prior, lik_init = 2 with Harvey_scale_factor = 0): the period-0 state, deviations
    # from the steady state in declaration order (set_Kalman_starting_values.m with M_.endo_initial_state.status)
    a_init = np.zeros(n) if initial_state is None else np.asarray(initial_state, float)[order_var].copy()
    ys = ob.ys
    base = ctx.base

    def to_decl(x):              # (n, ...) in DR order -> declaration order
        return x[inv]

    iv = np.union1d(inv[obs_idx], state_dr)          # smoother_redux: the restricted state space (dr.restrict_var_list)

    def static(alpha, alpha0, eta, TT_, RR_, CC_):
        return alpha if not redux else _redux_static(ctx, iv, alpha, alpha0, eta, TT_, RR_, CC_)

    # --- 1. linear smoother
    TTl = np.repeat(T0[None], T + 2, axis=0)
    RRl = np.repeat(R0[None], T + 2, axis=0)
    CCl = np.zeros((T + 2, n))
    # DsgeSmoother.m without OccBin: the filter starts from the prediction for period 1, whose covariance is Pstar itself, and the
    # state of period 0 is recovered from that prediction and Pstar; with Harvey_scale_factor = 0 from the known initial state
    known0 = lik_init == 2 and Harvey_scale_factor == 0
    def diffuse(TT_, RR_, CC_):
        """The diffuse periods with the given matrices (every call of DsgeSmoother.m runs them again)."""
        return None if lik_init != 3 else _diffuse_forward(ctx, Y, a_init, P_init, Pinf, data_index, TT_, RR_, CC_)

    # the smoothed state of period 0 is centred on the given one; DsgeSmoother.m on the prediction for period 1 (filter-initial-state)
    centre0 = a_init
    if not known0 and not np.array_equal(T0 @ a_init, a_init) and dynare_bug("filter-initial-state", getattr(ob.model, "_replicate_dynare_bugs", False), ob.model):
        centre0 = T0 @ a_init
    ldf = diffuse(TTl, RRl, CCl)
    la, la1, lP1, lv, lFi, lKi = _tv_forward(ctx, Y, a_init, P_linear, data_index, TTl, RRl, CCl, prediction=not known0, diffuse=ldf)
    lin_alpha, lin_eta, lin_alpha0, *lin_V = _univariate_backward(ctx, la1, lP1, lv, lFi, lKi, TTl, RRl, data_index,
                                                                  centre0, P_linear0, want_V, ldf)
    V = V0 = None
    if want_V:
        lin_V, lin_V0 = lin_V
    linK = np.zeros((nk, n, T + nk))
    linK[0, :, 1:T + 1] = la1[:, 1:T + 1]
    for t in range(T):
        for j in range(1, nk):
            linK[j, :, t + j + 1] = T0 @ linK[j - 1, :, t + j]

    def variance(pa, TT_, RR_):
        """Dynare's P of a smoother with given matrices: its P1, the one-step-ahead covariances for the periods 1..T + 1."""
        out = np.zeros((n, n, T + 1))
        out[:, :, :T] = np.moveaxis(pa[2], 0, -1)
        Pt = pa[2][T - 1].copy()
        for i in np.asarray(data_index[T - 1], int):
            if pa[4][i, T - 1] > ctx.kalman_tol:
                Pt = Pt - np.outer(pa[5][T - 1][:, i], pa[5][T - 1][:, i]) / pa[4][i, T - 1]
                Pt = (Pt + Pt.T) / 2
        Pn = TT_[T] @ Pt @ TT_[T].T + RR_[T] @ ctx.Qt(T) @ RR_[T].T
        out[:, :, T] = (Pn + Pn.T) / 2
        return out

    def forecasts_solve(a, TT_):
        """missing_DiffuseKalmanSmootherH3_Z.m with nk > 1 also simulates from every updated state of a smoother with given
        matrices (the results are not kept) and stops if the solver does not converge."""
        if nk == 1:
            return
        for t in range(T):
            flag, _ = ctx.solver.solve(np.zeros((nk, ctx.nexo)), to_decl(a[:, t]), sim)
            if flag:
                raise OccbinError(f"missing_DiffuseKalmanSmootherH3_Z:: OccBin solver did not solve the model in period {t + 1}.")
    ran = {}                                    # filter_decomposition: the filter whose forecasts are split (as P_out, below)

    def decomposition(pa, TT_, RR_, d):
        """missing_DiffuseKalmanSmootherH3_Z.m, decomp: the shocks' part in the forecasts 1..nk periods ahead, from the filter
        ``pa`` = (P1, v, Fi, Ki) with the matrices of each period."""
        P1, v, Fi, Ki = pa
        ZRQinv = np.linalg.pinv(Z @ (R0 @ ctx.Q @ R0.T) @ Z.T) if np.linalg.matrix_rank(Z @ (R0 @ ctx.Q @ R0.T) @ Z.T) < pp else \
            np.linalg.inv(Z @ (R0 @ ctx.Q @ R0.T) @ Z.T)
        out = np.zeros((nk, n, ctx.nexo, T + nk))
        for t in range(max(d, 1) - 1, T):
            r = np.zeros(n)
            for i in np.asarray(data_index[t], int)[::-1]:
                if Fi[i, t] > ctx.kalman_tol:
                    r = Z[i] / Fi[i, t] * v[i, t] + r - (Ki[t][:, i] @ r) / Fi[i, t] * Z[i]
            x = (P1[t] @ Z.T @ ZRQinv @ Z @ RR_[t]) * (ctx.Qt(t) @ RR_[t].T @ r)[None, :]
            for h in range(nk):
                out[h, :, :, t + 1 + h] = x
                x = TT_[t] @ x
        return out
    # --- 2. real-time smoother
    rdf = ldf                                   # the diffuse periods ignore the constraints
    rt = _pkf_forward(ctx, Y, a_init, P_init, data_index, univariate=True, check_inf=False,
                      regimes_init=initial_regimes(ctx, "smoother", T),
                      first_period_occbin_update=fpou_s, want_PK=want_PK, diffuse=rdf)
    rt_ok = rt.error_code == 0
    periodic = rt.periodic_periods if rt_ok else np.zeros(0, int)
    if rt_ok:
        alphahat, etahat, alphahat0, *vv = _univariate_backward(ctx, rt.a1, rt.P1, rt.v, rt.Fi, rt.Ki, rt.TT, rt.RR,
                                                                data_index, rt.ainit, rt.Pinit, want_V, rdf)
        if want_V:
            V, V0 = vv
        regime_history = list(rt.regimes[:T + 1])
        ahat, aK = rt.a0, rt.aKk
        PK = rt.PKk
        if want_PK:
            P_out = np.concatenate([np.moveaxis(rt.P1, 0, -1), rt.Pnext[:, :, None]], axis=2)   # Dynare returns P1
        ran["now"] = ((rt.P1, rt.v, rt.Fi, rt.Ki), rt.TT, rt.RR, 0 if rdf is None else rdf["d"])
        if redux:
            alphahat = static(alphahat, alphahat0, etahat, rt.TT, rt.RR, rt.CC)
            d_ = 0 if rdf is None else rdf["d"]
            eta_, lagged_, state0_ = _updated_shocks(ctx, rt, data_index, d_)
            ahat = _redux_static(ctx, iv, ahat, state0_, eta_, rt.TT, rt.RR, rt.CC, lagged=lagged_, d=d_)
            # DsgeSmoother.m, smoother_redux: aK is simulated anew from each updated state, with the regimes of its period moved one
            # period ahead and one iteration of the solver
            aK = np.zeros((nk, n, T + nk))
            for t in range(T):
                reg = tuple(_shift_regime(rt.regimes[t]))
                flag, o_ = ctx.solver.solve(np.zeros((nk, ctx.nexo)), to_decl(rt.a0[:, t]), dict(_sim_kwargs(o, "smoother"), maxit=1), init_regime=[reg])
                if flag:
                    raise OccbinError(f"DsgeSmoother (smoother_redux): the simulation from the updated state of period {t + 1} failed.")
                for j in range(nk):
                    aK[j, :, t + j + 1] = o_.piecewise[j, order_var] - ys[order_var]
    else:
        alphahat, etahat, alphahat0 = lin_alpha, lin_eta, lin_alpha0
        if want_V:
            V, V0 = lin_V, lin_V0
        regime_history = [base] * (T + 1)
        # the updated states and forecasts are those of the real-time pass up to the period in which it stopped, zeros after it
        stopped = max(int(rt.error_period), 1)
        ahat = np.zeros((n, T))
        ahat[:, :stopped - 1] = rt.a0[:, :stopped - 1]
        ahat[:, stopped - 1] = rt.aKk[0, :, stopped - 1] if stopped > 1 else a_init      # the prediction, not yet updated
        aK = np.zeros((nk, n, T + nk))
        aK[:, :, :rt.aKk.shape[2]] = rt.aKk
        aK[:, :, stopped + nk - 1:] = 0.0
        ran["stopped"] = stopped
        from .dynare_bugs import warn_outer
        warn_outer(f"OccBin smoother: the pass through the data in real time stopped in period {stopped} (no regime sequence found), and the smoother "
                   "started from the linear smoother instead. The updated and filtered variables of the periods from there on are not "
                   "computed: they hold the steady state, as in Dynare 7.2. The smoothed variables are not affected", UserWarning)
        PK = None
        if want_PK:
            P_out = variance((la, la1, lP1, lv, lFi, lKi), TTl, RRl)
        ran["now"] = ((lP1, lv, lFi, lKi), TTl, RRl, 0 if ldf is None else ldf["d"])
    ran["realtime"] = ran["now"]
    realtime_regimes = list(regime_history)
    P_rt = P_out if want_PK else None
    regime_history0 = [list(regime_history)]
    sim = _sim_kwargs(o, "smoother")
    init_regime = list(regime_history)

    def simulate(eta, alpha0, **more):
        shocks = np.vstack([eta.T, np.zeros((1, ctx.nexo))])
        kw = dict(sim, **more)
        kw["periods"] = shocks.shape[0]
        # A variable that is observed exactly at its bound leaves the smoothed path at equality there: both regimes agree with it, and
        # rounding would choose, differently in every pass.  By default a period keeps the regime it was smoothed with.
        if type(ctx.solver) is _Solver:
            kw.update(_keep_at_tie=ctx.tie > 0, _whole_guess=None)
        return ctx.solver.solve(shocks, to_decl(alpha0), kw, init_regime=init_regime)

    def matrices(res):
        TT = np.array([t_[0][np.ix_(order_var, order_var)] for t_ in res.ss])
        RR = np.array([t_[1][order_var, :] for t_ in res.ss])
        CC = np.array([t_[2][order_var] for t_ in res.ss])
        return TT, RR, CC

    error_flag, warning_flag = 0, 0
    flag, out = simulate(etahat, alphahat0)
    last_sim_ok = True
    fbr = int(o["likelihood.first_period_binding_regime_allowed"])
    if flag:
        last_sim_ok, error_flag = False, 321
        new_regimes = regime_history
        TT = RR = CC = None
    else:
        new_regimes = list(out.regimes)
        if new_regimes[:fbr - 1] != regime_history[:fbr - 1]:
            error_flag, new_regimes = 322, regime_history
        TT, RR, CC = matrices(out)
    regime_history = new_regimes
    is_changed = regime_history0[0] != regime_history
    rt_converged = not (is_changed or error_flag)
    sto = dict(alphahat=alphahat, etahat=etahat, alphahat0=alphahat0, regime_history=list(regime_history), V=V, V0=V0)
    sto_TT = (TT, RR, CC)
    cond_converged = False
    if not rt_converged and not (lik_init == 2 and Harvey_scale_factor == 0) and TT is not None:
        # conditional smoother: initial state known (the smoothed one), Harvey_scale_factor = 0
        a_c = np.zeros(n)
        a_c[state_dr] = alphahat0[state_dr]
        rc = _pkf_forward(ctx, Y, a_c, np.zeros((n, n)), data_index, univariate=True, check_inf=False,
                          first_period_occbin_update=1, regimes_init=[regime_history[0]] + list(regime_history))
        if rc.error_code:
            error_flag = 322
        else:
            c_alpha, c_eta, c_alpha0 = _univariate_backward(ctx, rc.a1, rc.P1, rc.v, rc.Fi, rc.Ki, rc.TT, rc.RR,
                                                            data_index, rc.ainit, rc.Pinit)
            c_alpha = static(c_alpha, c_alpha0, c_eta, rc.TT, rc.RR, rc.CC)
            periodic = np.union1d(periodic, rc.periodic_periods)
            c_regimes = list(rc.regimes[:T + 1])
            regime_history = c_regimes
            flag, outc = simulate(c_eta, alphahat0)
            error_flag = 0
            if flag:
                error_flag = 321
                c_new = regime_history
            else:
                out = outc
                c_new = list(outc.regimes)
                if c_new[:fbr - 1] != regime_history[:fbr - 1]:
                    error_flag, c_new = 322, regime_history
            is_changed = c_regimes != c_new
            if not (is_changed or error_flag):
                cond_converged = True
                TT, RR, CC = matrices(outc)
                alphahat, etahat, alphahat0 = c_alpha, c_eta, c_alpha0
                if want_V or want_PK or nk > 1 or want_decomp:   # DsgeSmoother again with the conditional smoother's regime matrices
                    pdf = diffuse(TT, RR, CC)
                    pa = _tv_forward(ctx, Y, a_init, P_init, data_index, TT, RR, CC, diffuse=pdf)
                    forecasts_solve(pa[0], TT)
                    if want_PK:
                        P_out = variance(pa, TT, RR)
                    ran["now"] = (pa[2:], TT, RR, 0 if pdf is None else pdf["d"])
                    if want_V:
                        V, V0 = _univariate_backward(ctx, pa[1], pa[2], pa[3], pa[4], pa[5], TT, RR, data_index, a_init, P_init, True, pdf)[3:]
                regime_history = c_regimes
    maxiter = int(o["smoother.max_number_of_iterations"])
    it, is_periodic = 1, False
    fast = bool(o["smoother.fast"])
    is_changed_start = False
    cur_TT = sto_TT
    while is_changed and maxiter > it and not is_periodic and last_sim_ok:
        if it == 1:
            if rt_ok:
                regime_history = list(sto["regime_history"])
            error_flag = 0
            TT, RR, CC = cur_TT
        it += 1
        idf = diffuse(TT, RR, CC)
        a_, a1_, P1_, v_, Fi_, Ki_ = _tv_forward(ctx, Y, a_init, P_init, data_index, TT, RR, CC, diffuse=idf)
        forecasts_solve(a_, TT)
        if want_PK:
            P_out = variance((a_, a1_, P1_, v_, Fi_, Ki_), TT, RR)
        ran["now"] = ((P1_, v_, Fi_, Ki_), TT, RR, 0 if idf is None else idf["d"])
        alphahat, etahat, alphahat0, *vv = _univariate_backward(ctx, a1_, P1_, v_, Fi_, Ki_, TT, RR, data_index,
                                                                a_init, P_init, want_V, idf)
        alphahat = static(alphahat, alphahat0, etahat, TT, RR, CC)
        if want_V:
            V, V0 = vv
        regime_history0.append(list(regime_history))
        sto_TT = (TT, RR, CC)
        flag, out2 = simulate(etahat, alphahat0)
        if flag:
            error_flag = 321
            break
        new = list(out2.regimes)
        if new[:fbr - 1] != regime_history[:fbr - 1]:
            error_flag = 322
            break
        out = out2
        regime_history = new
        TT, RR, CC = matrices(out2)
        prev = regime_history0[-1]
        is_changed = prev != regime_history
        d_reg = any(prev[k][j][0] != regime_history[k][j][0] for k in range(len(prev)) for j in range(ctx.k))
        is_changed_start = any(prev[k][j][1] != regime_history[k][j][1] for k in range(len(prev)) for j in range(ctx.k))
        if fast:
            is_changed = d_reg
        is_tmp = any(regime_history0[kk] == regime_history for kk in range(it - 1))
        is_periodic = is_changed and is_tmp
    regime_history0.append(list(regime_history))
    final_regimes = regime_history0[-1]
    converged = False
    if (((maxiter == it) or not last_sim_ok) and is_changed) or is_periodic or error_flag:
        if is_periodic:
            converged, error_flag, warning_flag = True, 0, 321
        elif not rt_ok:
            error_flag = 322
    else:
        converged, error_flag = True, 0
        if not cond_converged and not rt_converged:
            warning_flag = 320
        elif fast and is_changed_start:
            warning_flag = 323
    if rt_ok and not cond_converged and not rt_converged and not converged:
        warning_flag, error_flag = 322, 0
        alphahat, etahat, alphahat0 = sto["alphahat"], sto["etahat"], sto["alphahat0"]
        V, V0 = sto["V"], sto["V0"]
        P_out = P_rt if want_PK else None
        ran["now"] = ran["realtime"]
        final_regimes = realtime_regimes
        out = simulate(etahat, alphahat0, maxit=1)[1]       # None if it fails: oo_.occbin.smoother.simul is not written then
        is_changed = False
    if is_changed and is_periodic:
        TT, RR, CC = sto_TT
        final_regimes = regime_history0[-2]
    res = OccbinSmootherResult(
        smoothed=to_decl(alphahat).T, shocks=etahat.T, updated=to_decl(ahat).T, filtered=to_decl(aK[0][:, 1:T + 1]).T,
        smoothed0=to_decl(alphahat0), regime_history=final_regimes, realtime_regime_history=realtime_regimes,
        linear_smoothed=to_decl(lin_alpha).T, linear_shocks=lin_eta.T, linear_updated=to_decl(la).T, error_flag=error_flag,
        warning_flag=warning_flag, iterations=it, regime_history_iter=regime_history0, ys=ys, converged=converged)
    res.periodic_periods = periodic.astype(int)
    periodic_solution_warning(m, res.periodic_periods, first_date, o, final=final)
    res.dr = dict(alphahat=alphahat, etahat=etahat, alphahat0=alphahat0, ahat=ahat, aK=aK, PK=PK, P=P_out if want_PK else None, T0=T0, R0=R0,
                  lin_alphahat=lin_alpha, lin_etahat=lin_eta, lin_alphahat0=lin_alpha0, lin_ahat=la, lin_aK=linK,
                  V=V, V0=V0, lin_V=lin_V if want_V else None, lin_V0=lin_V0 if want_V else None,
                  TT=None if TT is None else np.asarray(TT), RR=None if RR is None else np.asarray(RR),
                  CC=None if CC is None else np.asarray(CC), order_var=order_var)
    if "stopped" in ran:
        res.dr["aK_periods"] = ran["stopped"]
    if want_decomp:
        res.dr["decomp"] = decomposition(*ran["now"])
    if out is not None:
        res.piecewise = out.piecewise[:-1]
        res.linear = out.linear[:-1]
    if TT is not None:
        res.TT = np.array([np.zeros((n, n)) for _ in range(len(TT))])
        res.RR = np.zeros((len(TT), n, ctx.nexo))
        res.CC = np.zeros((len(TT), n))
        for k in range(len(TT)):
            res.TT[k][np.ix_(order_var, order_var)] = TT[k]
            res.RR[k][order_var] = RR[k]
            res.CC[k][order_var] = CC[k]
    return res


def inversion_filter_smoother(ivf: InversionFilterResult, ys, err_index, n_exo) -> OccbinSmootherResult:
    """Smoother output of the inversion filter (``smoother_inversion_filter``; Dynare's
    IVF_posterior ``atT``/``innov``): the filtered states and shocks are the smoothed ones, the
    system starts at the steady state, or at the state of a ``filter_initial_state`` block. ``updated``/``filtered`` are NaN (Dynare
    does not provide them with the inversion filter)."""
    T, n = ivf.stateval.shape
    shocks = np.zeros((T, n_exo))
    shocks[:, np.asarray(err_index, int)] = ivf.filtered_errs
    nan = np.full((T, n), np.nan)
    return OccbinSmootherResult(smoothed=ivf.stateval.copy(), shocks=shocks, updated=nan, filtered=nan.copy(),
                                smoothed0=np.zeros(n) if ivf.initial_state is None else ivf.initial_state.copy(), regime_history=list(ivf.regime_history),
                                realtime_regime_history=list(ivf.regime_history), error_flag=ivf.error_code,
                                ys=np.asarray(ys, float))


# ====================================================================== shock decomposition
def occbin_shock_decomposition(sm: OccbinSmootherResult, T0, R0, endo_names, exo_names, tinit=1, regime_shock=None,
                               forecast_periods=None):
    """occbin/shock_decomposition.m. ``sm`` is an OccBin smoother result (with ``TT``/``RR``/``CC``),
    ``T0``/``R0`` the linear rules (declaration order). Returns a dict of
    :class:`pydyn.smoother.ShockDecomposition` (layout ``(n_endo, n_exo + 2, T)``: shocks, initial
    conditions, smoothed variable; deviations from the steady state):

    * ``"decomp"`` (``oo_.occbin.smoother.decomp``): piecewise decomposition; the effect of the
      regime constants is in the initial-condition column, unless the model has a shock named
      ``EPS_REGIME`` (``regime_shock``) that receives it;
    * ``"wdecomp"`` (``oo_.occbin.smoother.wdecomp``): the regime effect spread over the columns
      in proportion to their absolute contributions;
    * ``"init_decomp"`` (``oo_.occbin.smoother.init_decomp``): initial conditions by variable, then
      the shocks and the smoothed variable (Dynare's field keeps only the n variable columns: its
      reordering by ``inv_order_var`` drops the last two);
    * ``"linear"``/``"linear_init"`` (``oo_.occbin.linear_smoother.decomp``/``init_decomp``).

    ``tinit`` (1-based) is the first period decomposed (Dynare's ``TINIT``).  ``forecast_periods`` (periods added after the sample, as in
    :func:`pydyn.smoother.shock_decomposition`) is refused: append rows of NaN to the data and run the smoother on them."""
    from .smoother import ShockDecomposition
    if forecast_periods:
        raise NotImplementedError("occbin_shock_decomposition: forecast_periods is not supported, because the regimes after the sample must "
                                  "be worked out too. Append rows of NaN to the data and run the OccBin smoother on them: it "
                                  "gives the regimes of these periods, and the decomposition then covers them.")
    if sm.TT is None or sm.linear_smoothed is None:
        raise ValueError("the smoother result has no regime matrices / linear smoother (inversion filter?)")
    alpha = sm.smoothed.T                          # (n, T) declaration order
    eta = sm.shocks.T
    la, le = sm.linear_smoothed.T, sm.linear_shocks.T
    n, gend = alpha.shape
    nexo = eta.shape[0]
    t0 = int(tinit) - 1
    L = gend - t0
    # linear
    as_lin, att, deco = np.zeros((n, L)), np.zeros((n, L)), np.zeros((n, nexo + 2, L))
    deco_init = np.zeros((n, n + 2, L))
    deco_init[:, -1, :] = la[:, t0:]
    deco_init[np.arange(n), np.arange(n), 0] = la[:, t0]
    att[:, 0] = as_lin[:, 0] = la[:, t0]
    for j in range(1, L):
        e = le[:, j + t0]
        as_lin[:, j] = T0 @ as_lin[:, j - 1] + R0 @ e
        att[:, j] = T0 @ att[:, j - 1]
        deco[:, :nexo, j] = R0 * e[None, :] + T0 @ deco[:, :nexo, j - 1]
        deco_init[:, :n, j] = T0 @ deco_init[:, :n, j - 1]
        deco_init[:, n, j] = deco_init[:, n + 1, j] - deco_init[:, :n, j].sum(axis=1)
    deco[:, nexo] = att
    deco[:, nexo + 1] = as_lin
    # piecewise
    as_p, att_p, reg_p = np.zeros((n, L)), np.zeros((n, L)), np.zeros((n, L))
    deco_p = np.zeros((n, nexo + 2, L))
    deco_p_init = np.zeros((n, n + 2, L))
    deco_p_init[:, -1, :] = alpha[:, t0:]
    deco_p_init[np.arange(n), np.arange(n), 0] = alpha[:, t0]
    att_p[:, 0] = as_p[:, 0] = alpha[:, t0]
    for j in range(1, L):
        TM, RM, CONST = sm.TT[j + t0], sm.RR[j + t0], sm.CC[j + t0]
        e = eta[:, j + t0]
        as_p[:, j] = TM @ as_p[:, j - 1] + RM @ e + CONST
        att_p[:, j] = TM @ att_p[:, j - 1]
        reg_p[:, j] = TM @ reg_p[:, j - 1] + CONST
        deco_p[:, :nexo, j] = RM * e[None, :] + TM @ deco_p[:, :nexo, j - 1]
        deco_p_init[:, :n, j] = TM @ deco_p_init[:, :n, j - 1]
        deco_p_init[:, n, j] = deco_p_init[:, n + 1, j] - deco_p_init[:, :n, j].sum(axis=1)
    i_reg = list(exo_names).index(regime_shock) if regime_shock in list(exo_names) else (
        list(exo_names).index("EPS_REGIME") if "EPS_REGIME" in list(exo_names) else None)
    if i_reg is not None:
        deco_p[:, i_reg, :] = reg_p
    else:
        att_p = att_p + reg_p
    deco_p[:, nexo] = att_p
    deco_p[:, nexo + 1] = as_p
    decomp = deco_p.copy()
    if i_reg is None:
        deco_p[:, nexo] = att_p - reg_p
    rr = np.abs(deco_p[:, :-1, :])
    if i_reg is not None:
        rr[:, i_reg, :] = 0
    tot = rr.sum(axis=1, keepdims=True)
    tot[tot < 1e-10] = 1
    ww = rr / tot
    wdeco = deco_p.copy()
    if i_reg is not None:
        wdeco[:, i_reg, :] = 0
    for k in range(L):
        if np.any(reg_p[:, k]):
            wdeco[:, :-1, k] = wdeco[:, :-1, k] + reg_p[:, k][:, None] * ww[:, :, k]
    cols = list(exo_names) + ["initial_conditions", "smoothed"]
    icols = list(endo_names) + ["shocks", "smoothed"]
    mk = lambda z, c, kind: ShockDecomposition(z=z, endo_names=list(endo_names), columns=c, kind=kind,  # noqa: E731
                                               steady_state=sm.ys, first_period=int(tinit))
    return {"decomp": mk(decomp, cols, "shocks"), "wdecomp": mk(wdeco, cols, "shocks"),
            "init_decomp": mk(deco_p_init, icols, "initial_conditions"),
            "linear": mk(deco, cols, "shocks"), "linear_init": mk(deco_init, icols, "initial_conditions")}


def squeeze_occbin_shock_decomposition(decomps: dict, var_list) -> dict:
    """occbin/squeeze_shock_decomposition.m: keep the listed variables in every decomposition."""
    from .smoother import squeeze_shock_decomposition
    return {k: squeeze_shock_decomposition(v, var_list) for k, v in decomps.items()}


# ====================================================================== regime output
def regime_table(regime_history, periods=None, dynare_indexing=None, replicate_dynare_bugs=False, run=None):
    """The table written by occbin_write_regimes (write_regimes_to_xls.m) as a list of dicts:
    ``time``, ``regime_sequence`` and ``starting_period_of_regime`` (with suffixes ``_1``, ``_2`` for
    two constraints), the sequences written as MATLAB's ``int2str`` does ("0  1  0").

    ``periods`` (1-based, default all) selects the rows. Dynare 7.2 labels the rows with ``periods``
    but fills them with the first ``len(periods)`` regimes (it indexes ``regime_history(tp)`` with
    the row number; ``occbin-write-regimes-rows`` in docs/DYNARE_BUGS.md):
    ``replicate_dynare_bugs=True`` reproduces that, with a ``DynareBugWarning`` when it changes a row; by default
    row ``t`` holds the regime of period ``t``. ``dynare_indexing=True/False`` is an explicit override that never warns."""
    rh = list(regime_history)
    T = list(range(1, len(rh) + 1)) if periods is None else [int(p) for p in np.atleast_1d(periods)]
    k = len(rh[0]) if rh else 1
    rows = []
    for tp, t in enumerate(T):
        reg = rh[t - 1]
        if tp != t - 1 and rh[tp] != reg:                  # the two indexings give different rows
            if dynare_indexing is None:
                if dynare_bug("occbin-write-regimes-rows", replicate_dynare_bugs, run):
                    reg = rh[tp]
            elif dynare_indexing:
                reg = rh[tp]
        row = {"time": t}
        for j, (r, s) in enumerate(reg):
            suf = "" if k == 1 else f"_{j + 1}"
            row[f"regime_sequence{suf}"] = "  ".join(str(int(x)) for x in r)
            row[f"starting_period_of_regime{suf}"] = "  ".join(str(int(x)) for x in s)
        rows.append(row)
    return rows


def write_regime_table(path, regime_history, periods=None, dynare_indexing=None, replicate_dynare_bugs=False, run=None):
    """Write :func:`regime_table` as a CSV file (instead of Dynare's .xls)."""
    import csv
    rows = regime_table(regime_history, periods, dynare_indexing, replicate_dynare_bugs, run)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["time"])
        w.writeheader()
        w.writerows(rows)
    return rows


def plot_data(sm: OccbinSmootherResult, endo_names, var_list=None, levels=True):
    """Plotting-friendly paths: {variable: {"smoothed", "linear_smoothed", "updated", "filtered",
    "binding"}} with arrays of length T (levels if ``levels``, else deviations), and ``binding`` the
    (T, n_constraints) 0/1 indicator of the binding constraints in each period."""
    names = list(endo_names)
    idx = [names.index(v) for v in (names if var_list is None else var_list)]
    add = sm.ys if levels and sm.ys is not None else np.zeros(sm.smoothed.shape[1])
    T = sm.smoothed.shape[0]
    bind = regime_indicator(sm.regime_history, T)
    out = {}
    for i in idx:
        d = {"smoothed": sm.smoothed[:, i] + add[i], "updated": sm.updated[:, i] + add[i],
             "filtered": sm.filtered[:, i] + add[i], "binding": bind}
        if sm.linear_smoothed is not None:
            d["linear_smoothed"] = sm.linear_smoothed[:, i] + add[i]
        out[names[i]] = d
    return out
