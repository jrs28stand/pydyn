"""The ``obc_*`` options of the news-shock OBC method: parsing and validation shared by the keyword route
(``Occbin.simulate(..., obc_order=2)``), the native mod-file route (``options_.occbin.obc_order = 2;``, read by
``Occbin.mod_options`` and ``OccbinEstimation``) and ``HONOURED_MATLAB_OPTIONS``.

Values written by MATLAB code arrive as numpy scalars, strings, booleans or 1-element arrays; every parser accepts those and
raises ``ValueError`` with the option's name.  An unset option is not in the result: the
defaults live in ``Occbin.simulate`` (and in ``OccbinEstimation``), as for the keywords.
"""
import numpy as np

#: native ``options_.occbin.obc_*`` fields honoured by ``Occbin.simulate`` / ``Occbin.run`` (the simulation options)
SIMULATION_FIELDS = (
    "obc_method", "obc_horizon", "obc_selection", "obc_formulation", "obc_order", "obc_cubature", "obc_periods_of_uncertainty",
    "obc_qmc_level", "obc_cubature_regions", "obc_cubature_milp_time_limit", "obc_cubature_failure_tolerance",
    "obc_cubature_undecided_tolerance", "obc_cubature_undecided_period_tolerance", "obc_cubature_undecided_min_points",
    "obc_cubature_undecided_run_start", "obc_m_diagnostic", "obc_check_ahead", "obc_milp_time_limit",
    "obc_linearisation", "obc_pruning")
#: native fields of the simulated moments (also read by ``Occbin.run``)
MOMENT_FIELDS = ("obc_moments", "obc_moments_drop", "obc_moments_periods")
#: native fields of DynareOBC's IRFs (``Occbin.irf_occbin``, ``occbin_solver``)
IRF_FIELDS = ("obc_irf", "obc_irf_replications", "obc_irf_drop", "obc_irf_shock_scale", "obc_irf_around_zero", "obc_irf_seed",
              "obc_irf_periods")
#: native fields honoured by ``OccbinEstimation`` (the inversion filter): obc_horizon_max is an estimation option only
ESTIMATION_FIELDS = ("obc_method", "obc_horizon", "obc_selection", "obc_formulation", "obc_horizon_max")
#: native fields of the choice of likelihood filter, of the ensemble Kalman filter (pydyn.enkf) and of the particle filter
#: (pydyn.obc_pf), read by ``OccbinEstimation``
ENKF_FIELDS = ("obc_filter", "obc_enkf_members", "obc_enkf_update", "obc_enkf_draws", "obc_enkf_moment_matching", "obc_enkf_orthogonal",
               "obc_enkf_seed",
               "obc_enkf_unbiased", "obc_enkf_rotation", "obc_enkf_burnin", "obc_enkf_max_failures", "obc_enkf_density",
               "obc_enkf_clip", "obc_enkf_initial_scale", "obc_enkf_guided_start", "obc_enkf_start_periods",
               "obc_pf_particles", "obc_pf_filters", "obc_pf_seed", "obc_pf_defensive", "obc_pf_blind", "obc_pf_dof", "obc_pf_scale",
               "obc_pf_iterations", "obc_pf_burnin", "obc_pf_max_failures",
               "obc_pf_guided_start", "obc_pf_initial_scale", "obc_pf_look_ahead")
#: values of ``obc_filter``: 'default' follows ``occbin_setup`` (piecewise Kalman filter unless likelihood_inversion_filter)
FILTER_CHOICES = ("default", "piecewise_kalman", "inversion", "enkf", "particle")
#: every honoured field (``pydyn.options.HONOURED_MATLAB_OPTIONS``)
ALL_FIELDS = tuple(dict.fromkeys(SIMULATION_FIELDS + MOMENT_FIELDS + IRF_FIELDS + ESTIMATION_FIELDS + ENKF_FIELDS))

_NOTHING = ("none", "nothing", "default", "")


def scalar(x, name):
    """The one value of a scalar option (a 1-element array is unwrapped)."""
    if isinstance(x, (list, tuple, np.ndarray)):
        a = np.asarray(x, dtype=object).ravel()
        if a.size != 1:
            raise ValueError(f"{name} must be a scalar (got {x!r})")
        x = a[0]
    return x


def _number(x, name, what):
    v = scalar(x, name)
    if isinstance(v, str):
        try:
            v = float(v)
        except ValueError:
            raise ValueError(f"{name} must be {what} (got {x!r})") from None
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) or not np.isfinite(v):
        raise ValueError(f"{name} must be {what} (got {x!r})")
    return float(v)


def parse_int(x, name, minimum=1):
    v = _number(x, name, f"an integer >= {minimum}")
    if v != round(v) or v < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum} (got {x!r})")
    return int(v)


def parse_float(x, name, lo=0.0, hi=np.inf, open_hi=False):
    v = _number(x, name, f"a number in [{lo}, {hi}{')' if open_hi else ']'}")
    if v < lo or (v >= hi if open_hi else v > hi):
        raise ValueError(f"{name} must be a number in [{lo}, {hi}{')' if open_hi else ']'} (got {x!r})")
    return v


def parse_nothing_or(f, x, name):
    """``None`` (also ``[]`` and the strings none / nothing / default) or ``f(value)``: options whose default is "not set"."""
    if isinstance(x, (list, tuple, np.ndarray)) and np.asarray(x, dtype=object).size == 0:
        return None
    v = scalar(x, name)
    if v is None or (isinstance(v, str) and v.strip().lower() in _NOTHING):
        return None
    return f(v)


def parse_time_limit(x, name="obc_milp_time_limit"):
    """Seconds >= 0 (0: no integer programme; ``inf``: no limit), or ``None`` for the default."""
    def value(v):
        if isinstance(v, str) and v.strip().lower() == "inf":
            return np.inf
        if isinstance(v, (float, np.floating)) and v == np.inf:
            return np.inf
        return parse_float(v, name)
    return parse_nothing_or(value, x, name)


def parse_order(x, name="obc_order"):
    v = _number(x, name, "1, 2 or 3")
    if v not in (1.0, 2.0, 3.0):
        raise ValueError(f"obc_order must be 1, 2 or 3 (got {x!r})")
    return int(v)


def parse_linearisation(x, name="obc_linearisation"):
    """``'steady_state'`` (default), ``'rss'`` (first order around the risky steady state) or ``'mean'`` (around the ergodic mean)."""
    return parse_string(x, name, ("steady_state", "rss", "mean"))


def parse_pruning(x, name="obc_pruning"):
    """``'dynare'`` (default: the pruned simulation of ``stoch_simul``) or ``'lan_meyer_gohde'`` (DynareOBC's start of the pruned components)."""
    return parse_string(x, name, ("dynare", "lan_meyer_gohde"))


def parse_flag(x, name):
    v = scalar(x, name)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"{name} must be true or false (got {x!r})")
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)) and v in (0, 1):
        return bool(v)
    raise ValueError(f"{name} must be true or false (got {x!r})")


def parse_regions(x, name="obc_cubature_regions"):
    """``'all'`` (also 0) or a positive integer ``k`` (1: DynareOBC's single mean point)."""
    v = scalar(x, name)
    if isinstance(v, str) and v.strip().lower() == "all":
        return "all"
    try:
        n = parse_int(v, name, minimum=0)
    except ValueError:
        raise ValueError(f"{name} must be 1, k or 'all' (got {x!r})") from None
    return "all" if n == 0 else n


def parse_mdiag(x, name="obc_m_diagnostic"):
    """``'s'`` (S-matrix test, also true), ``'full'`` (also the P-matrix tests) or ``False``."""
    v = scalar(x, name)
    if isinstance(v, (bool, np.bool_)):
        return "s" if v else False
    if isinstance(v, (int, float, np.integer, np.floating)):
        if v == 0:
            return False
        if v == 1:
            return "s"
        raise ValueError(f"{name} must be 's', 'full' or false (got {x!r})")
    s = str(v).strip().lower()
    if s in ("s", "true"):
        return "s"
    if s == "full":
        return "full"
    if s in ("false", "off", "none", "no"):
        return False
    raise ValueError(f"{name} must be 's', 'full' or false (got {x!r})")


def parse_horizon_max(x, name="obc_horizon_max"):
    """A positive integer, or ``None`` (off: also 0, false and an empty value)."""
    if isinstance(x, (list, tuple, np.ndarray)) and np.asarray(x, dtype=object).size == 0:
        return None
    v = scalar(x, name)
    if v is None or (isinstance(v, (bool, np.bool_)) and not v):
        return None
    n = parse_int(v, name, minimum=0)
    return None if n == 0 else n


def parse_string(x, name, allowed):
    v = scalar(x, name)
    s = str(v).strip().lower() if isinstance(v, str) else None
    if s not in allowed:
        raise ValueError(f"unknown {name} {v!r}: use {', '.join(map(repr, allowed))}")
    return s


def native_options(model, fields=SIMULATION_FIELDS) -> dict:
    """The ``options_.occbin.obc_*`` lines of the .mod file among ``fields``, as validated ``simulate`` keywords (``obc_cubature=True``,
    ...).  Invalid values are errors.  ``obc_*`` lines the file does not set are absent."""
    mo = getattr(model, "matlab_options", None) or {}
    occ = mo.get("occbin", {}) if hasattr(mo, "get") else {}
    out = {}
    if not hasattr(occ, "get"):
        return out
    for k in fields:
        v = occ.get(k)
        if v is None:
            continue
        if k in ("obc_method", "obc_selection", "obc_formulation"):
            out[k] = str(scalar(v, k))                        # validated where used (Occbin.simulate / OccbinEstimation)
        elif k == "obc_filter":
            out[k] = parse_string(v, k, FILTER_CHOICES)
        elif k.startswith("obc_enkf_"):
            out[k] = scalar(v, k)                             # validated by pydyn.enkf.settings
        elif k.startswith("obc_pf_"):
            out[k] = scalar(v, k)                             # validated by pydyn.obc_pf.settings
        elif k == "obc_horizon":
            out[k] = parse_int(v, k)
        elif k == "obc_check_ahead":
            out[k] = parse_int(v, k, minimum=0)
        elif k == "obc_order":
            out[k] = parse_order(v)
        elif k == "obc_linearisation":
            out[k] = parse_linearisation(v)
        elif k == "obc_pruning":
            out[k] = parse_pruning(v)
        elif k == "obc_cubature":
            out[k] = parse_flag(v, k)
        elif k == "obc_periods_of_uncertainty":
            out[k] = parse_int(v, k)
        elif k == "obc_qmc_level":
            out[k] = parse_int(v, k, minimum=0)
        elif k == "obc_cubature_regions":
            out[k] = parse_regions(v)
        elif k == "obc_m_diagnostic":
            out[k] = parse_mdiag(v)
        elif k == "obc_cubature_milp_time_limit":
            out[k] = parse_nothing_or(lambda a: parse_float(a, k), v, k)
        elif k in ("obc_cubature_failure_tolerance", "obc_cubature_undecided_tolerance"):
            out[k] = parse_float(v, k, 0.0, 1.0, open_hi=True)
        elif k == "obc_cubature_undecided_period_tolerance":
            out[k] = parse_nothing_or(lambda a: parse_float(a, k, 0.0, 1.0, open_hi=True), v, k)
        elif k in ("obc_cubature_undecided_min_points", "obc_cubature_undecided_run_start"):
            out[k] = parse_int(v, k, minimum=0)
        elif k == "obc_milp_time_limit":
            out[k] = parse_time_limit(v, k)
        elif k == "obc_horizon_max":
            out[k] = parse_horizon_max(v)
        elif k in ("obc_moments", "obc_irf_around_zero"):
            out[k] = parse_flag(v, k)
        elif k in ("obc_moments_drop", "obc_moments_periods", "obc_irf_drop", "obc_irf_seed"):
            out[k] = parse_int(v, k, minimum=0)
        elif k in ("obc_irf_replications", "obc_irf_periods"):
            out[k] = parse_int(v, k)
        elif k == "obc_irf":
            out[k] = parse_string(v, k, ("occbin", "fast", "mean", "median"))
        elif k == "obc_irf_shock_scale":
            out[k] = parse_float(v, k, -np.inf, np.inf)
    return out
