# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Kalman filter, Kalman smoother and historical shock decompositions: the counterpart of Dynare's
``calib_smoother``, the smoother run by ``estimation`` / ``evaluate_smoother`` at a parameter set
(calibration, posterior mode / mean / median, ML mode, prior mean / mode, or any parameter vector),
``shock_decomposition``, ``initial_condition_decomposition``, ``realtime_shock_decomposition``,
``squeeze_shock_decomposition``, ``shock_groups`` / ``init2shocks`` and the numbers drawn by
``plot_shock_decomposition`` (the figures are in ``pydyn.plotting``).

This module is derived from Dynare 7.2 (GPL-3.0-or-later, Copyright Dynare Team):
``matlab/kalman/DsgeSmoother.m``, ``evaluate_smoother.m``, ``missing_DiffuseKalmanSmootherH1_Z.m``,
``missing_DiffuseKalmanSmootherH3_Z.m``, ``store_smoother_results.m``,
``matlab/estimation/compute_Pinf_Pstar.m``, ``matlab/compute_trend_coefficients.m``, ``set_prior.m`` (prior
modes), ``matlab/distributions/compute_prior_mode.m``, and in ``matlab/shock_decomposition/``:
``shock_decomposition.m``, ``initial_condition_decomposition.m``, ``realtime_shock_decomposition.m``,
``squeeze_shock_decomposition.m``, ``plot_shock_decomposition.m`` (with ``make_the_groups``),
``expand_group.m``, ``graph_decomp.m`` and ``graph_decomp_detail.m`` (screening and stacking rules).

The filter and smoother recursions are self-contained (they do not use ``pydyn.kalman``); a
``pydyn.estimation.Estimation`` object is only used, through its public interface, to map a vector
of estimated parameters into the model.

Conventions (all Dynare's, see ``SmootherResult``):

* the state vector holds every endogenous variable (Dynare's default, ``smoother_redux`` off);
  arrays are in declaration order;
* variables are returned as Dynare stores them: deviation plus steady state, or plus the log of
  the steady state with ``loglinear``; observed variables under ``prefilter=1`` get the sample
  mean of the data instead, and the linear trend of an ``observation_trends`` block is added;
* ``FilteredVariables[name][t]`` is the forecast of period ``t+1`` made in period ``t``
  (Dynare's ``aK(1,:,2:end)``), so its last entry is an out-of-sample forecast.
"""
from __future__ import annotations

import csv
import math
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import linalg

from .model import ModelError
from .dynare_bugs import dynare_bug, scoped as _scoped
from . import _ckernel
from .heteroskedastic import FirstPeriod, first_period_change, first_prediction, valid_first_prediction
from .reflapack import regroup as _regroup

__all__ = ["smooth", "shock_decomposition", "initial_condition_decomposition", "group_shocks",
           "check", "load_data", "SmootherResult", "ShockDecomposition", "SmootherError",
           "parameter_vector", "prior_mode", "shock_groups", "init2shocks", "apply_init2shocks",
           "squeeze_shock_decomposition", "realtime_shock_decomposition", "RealtimeDecomposition",
           "decomposition_plot_data", "DecompositionPlotData", "stack_bars", "PARAMETER_SETS"]


class SmootherError(Exception):
    pass


# --------------------------------------------------------------------------------- options
_DEFAULTS = dict(
    datafile=None, first_obs=1, nobs=None, prefilter=0, loglinear=False, logdata=False,
    presample=0, diffuse_filter=False, lik_init=1, kalman_algo=0, kalman_tol=1e-10,
    diffuse_kalman_tol=1e-6, qz_criterium=None, filtered_vars=False, filter_step_ahead=None,
    filter_covariance=False, smoothed_state_uncertainty=False, parameter_set="calibration", filter_decomposition=False,
    varobs=None, replicate_dynare_bugs=False, Harvey_scale_factor=10.0, heteroskedastic_filter=False,
    use_univariate_smoother_if_singularity_is_detected=False, noprint=False, smoother_redux=False,
    lyapunov_fp=False, lyapunov_fixed_point_tol=1e-10, lyapunov_complex_threshold=1e-15,
    lyapunov_db=False, lyapunov_doubling_tol=1e-16, lyapunov_srs=False, skewed_kalman=None,
)
#: options the smoother takes from the live options_ in a pydyn.dynare run (results.pull), which Dynare's code reads from options_
#: as they stand when the smoother runs (first_obs and nobs: NaN is dynare_estimation_init.m's "from the start" / "all"; loglinear
#: persists from an earlier stoch_simul(loglinear), as in Dynare)
LIVE_OPTIONS = ("datafile", "qz_criterium", "prefilter", "presample", "first_obs", "nobs", "loglinear", "logdata", "kalman_algo", "kalman_tol", "diffuse_kalman_tol", "lik_init", "diffuse_filter", "Harvey_scale_factor",
                "heteroskedastic_filter", "filtered_vars", "filter_step_ahead", "filter_covariance", "smoothed_state_uncertainty",
                "filter_decomposition", "lyapunov_fp", "lyapunov_fixed_point_tol", "lyapunov_complex_threshold", "lyapunov_db",
                "lyapunov_doubling_tol", "lyapunov_srs", "use_univariate_smoother_if_singularity_is_detected", "noprint")
PARAMETER_SETS = ("calibration", "posterior_mode", "posterior_mean", "posterior_median", "mle_mode",
                  "prior_mode", "prior_mean")
_STATEMENTS = ("estimation", "calib_smoother")
_NATIVE_OPTION = re.compile(r"^\s*options_\.(\w+)\s*=\s*(true|false|[-+]?[\d.]+(?:[eE][-+]?\d+)?)\s*;")


def _statement_options(model, kinds):
    """Options of the given statements, merged in file order (as Dynare accumulates options_)."""
    out = {}
    for st in getattr(model, "statements", []):
        if st.get("statementName") in kinds:
            for k, v in (st.get("options") or {}).items():
                out[k.split(".")[-1] if k.startswith("shock_decomp.") else k] = v
        elif st.get("statementName") in ("native", "verbatim"):
            # plain MATLAB such as "options_.logdata = 1;" (calib_smoother has no logdata option)
            mt = _NATIVE_OPTION.match(st.get("string", ""))
            if mt and mt.group(1) in _DEFAULTS:
                val = mt.group(2)
                out[mt.group(1)] = {"true": True, "false": False}.get(val, None)
                if out[mt.group(1)] is None:
                    out[mt.group(1)] = float(val) if re.search(r"[.eE]", val) else int(val)
    return out


def _scalar(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        if len(v) != 1:
            raise NotImplementedError(f"vector-valued option {v!r} (recursive estimation) is not supported")
        return v[0]
    return v


#: options of the estimation command that concern the optimiser, the sampler or its output, not the smoother
_ESTIMATION_ONLY = {
    "mode_compute", "mode_file", "mode_check", "mh_replic", "mh_nblocks", "mh_jscale", "mh_drop", "mh_init_scale",
    "mh_tune_jscale", "optim", "cova_compute", "posterior_sampling_method", "bayesian_irf", "moments_varendo",
    "irf", "forecast", "conf_sig", "mh_conf_sig", "load_mh_file", "prior_trunc", "smoother", "order",
    "posterior_sampler_options", "additional_optimizer_steps", "nobs_vec", "lyapunov", "sub_draws",
    "mh_nblck", "mh_recover", "mcmc_jumping_covariance", "mode_check.status",
    "posterior_sampler_options.posterior_sampling_method", "estimate_initial_states_endogenous_prior",
    # posterior moments of the endogenous variables (pydyn.posterior_moments)
    "ar", "nodecomposition", "conditional_variance_decomposition", "contemporaneous_correlation",
    "endo_vars_for_moment_computations_in_estimation",
}


def _resolve_options(model, user, extra_statements=()):
    opts = dict(_DEFAULTS)
    live = getattr(model, "_smoother_live", None)
    from_file = {} if live is not None else _statement_options(model, _STATEMENTS + tuple(extra_statements))
    opts.update({k: v for k, v in from_file.items() if k in _DEFAULTS})
    # pydyn.dynare(..., replicate_dynare_bugs=True) sets the default for every smoother call of the run
    opts["replicate_dynare_bugs"] = bool(getattr(model, "_replicate_dynare_bugs", False))
    # options_.noprint is set by the noprint/print options of any statement (stoch_simul, ...), and
    # decides whether a stochastic singularity stops the smoother (print_info)
    for st in getattr(model, "statements", []) if live is None else ():
        if "noprint" in (st.get("options") or {}):
            opts["noprint"] = bool(st["options"]["noprint"])
    # in a pydyn.dynare run, the options of LIVE_OPTIONS as options_ holds them now: a later statement or options_ line of the file
    # must not change them, and an earlier one keeps its effect (options_ persists)
    opts.update(live or {})
    from . import options as _opt
    dropped = sorted(set(from_file) - set(_DEFAULTS) - _opt.COSMETIC - _ESTIMATION_ONLY)
    if dropped:
        _opt.warn_once(model, "the smoother does not act on these options from the .mod file: " + ", ".join(dropped))
    unknown = set(user) - set(_DEFAULTS)
    if unknown:
        raise TypeError(f"unknown smoother option(s): {sorted(unknown)}")
    opts.update({k: v for k, v in user.items() if v is not None or k in ("nobs", "filter_step_ahead")})
    # smoother_redux is only taken from the caller (pydyn.dynare passes the live options_.smoother_redux: the option stays on
    # once a statement has set it, so it cannot be read from the statements of the whole file)
    opts["smoother_redux"] = bool(user.get("smoother_redux", False))
    opts["first_obs"] = int(_scalar(opts["first_obs"]))
    if opts["nobs"] is not None:
        opts["nobs"] = int(_scalar(opts["nobs"]))
    if opts["parameter_set"] is None:
        opts["parameter_set"] = "calibration"
    if opts["parameter_set"] not in PARAMETER_SETS:
        raise ValueError(f"unknown parameter_set {opts['parameter_set']!r}; use one of {PARAMETER_SETS}")
    if int(opts["prefilter"]) not in (0, 1):
        raise ValueError("prefilter must be 0 or 1")
    fsa = opts["filter_step_ahead"]
    if fsa is not None:
        fsa = [int(k) for k in np.atleast_1d(fsa)]       # in the user's order: the rows of oo_.FilteredVariablesKStepAhead
        if fsa and min(fsa) < 1:
            raise ValueError("filter_step_ahead must hold positive integers")
    if not fsa:
        fsa = [1] if opts["filtered_vars"] else []
    opts["filter_step_ahead"] = fsa
    return opts


# --------------------------------------------------------------------------------- data
_M_BLOCK = re.compile(r"([A-Za-z_]\w*)\s*=\s*\[(.*?)\]\s*('?)\s*;?", re.S)


def _parse_m_file(path):
    """Read a Dynare-style data ``.m`` file made of ``name = [ numbers ];`` assignments.

    The file is first evaluated like ``Estimation`` does (``estimation.read_m_data``), so that statements after the
    matrices, such as ``gy_obs = log(gy_obs);``, change the series as MATLAB would run the script; the plain-number
    reader below is the fallback for files that evaluator cannot read."""
    try:
        from .estimation import read_m_data
        got = read_m_data(path)
        if got:
            return got
    except Exception:                               # noqa: BLE001 - the plain reader decides
        pass
    text = "\n".join(line.split("%")[0] for line in Path(path).read_text().splitlines())
    out = {}
    for name, body, _ in _M_BLOCK.findall(text):
        toks = body.replace(";", " ").replace(",", " ").replace("...", " ").split()
        try:
            out[name] = np.array([float(t) for t in toks])     # float() understands NaN, Inf
        except ValueError as exc:
            raise SmootherError(f"{path}: cannot parse the values of {name!r}; only plain numeric "
                                "assignments are understood") from exc
    if not out:
        raise SmootherError(f"{path}: no 'name = [ ... ];' assignment found")
    return out


def _parse_csv(path):
    with open(path, newline="") as fh:
        rows = [r for r in csv.reader(fh) if r]
    names = [c.strip() for c in rows[0]]

    def num(s):
        s = s.strip()
        try:
            return float(s) if s else np.nan
        except ValueError:
            return np.nan
    cols = list(zip(*[[num(c) for c in r] + [np.nan] * (len(names) - len(r)) for r in rows[1:]]))
    return {n: np.array(c) for n, c in zip(names, cols) if n}


def load_data(source, varobs, base_dir=None, xls_sheet=None, xls_range=None) -> np.ndarray:
    """Return the observations as a ``(T, len(varobs))`` array, columns ordered like ``varobs``.

    ``source`` is an array (columns already in ``varobs`` order), a dict of series, or the path
    of a ``.m`` (plain ``name = [...]`` assignments), ``.csv`` (header row with names) or
    ``.mat`` file. A path without extension is completed as Dynare does. Missing values are NaN.
    """
    if isinstance(source, np.ndarray) or (isinstance(source, (list, tuple)) and not isinstance(source, str)):
        y = np.array(source, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        if y.shape[1] != len(varobs):
            raise SmootherError(f"data has {y.shape[1]} columns for {len(varobs)} observed variables")
        return y
    if isinstance(source, dict):
        series = source
    else:
        p = Path(source)
        cands = [p] if p.is_absolute() else [Path(base_dir) / p if base_dir else p, p]
        found = None
        for c in cands:
            for suffix in ("", ".m", ".mat", ".csv", ".xlsx"):
                q = Path(str(c) + suffix)
                if q.is_file():
                    found = q
                    break
            if found:
                break
        if found is None:
            raise FileNotFoundError(f"data file {source!r} not found (looked in {[str(c) for c in cands]})")
        ext = found.suffix.lower()
        if ext == ".m":
            series = _parse_m_file(found)
        elif ext == ".csv":
            series = _parse_csv(found)
        elif ext == ".xlsx":
            from .xlsread import read_xlsx, XlsError
            try:
                names, mat, _ = read_xlsx(found, xls_sheet, xls_range, warn=True)
            except XlsError as exc:
                raise SmootherError(f"data file {found.name}: {exc}") from None
            series = {n: mat[:, i] for i, n in enumerate(names)}
        elif ext == ".mat":
            from .mat73 import loadmat_any as loadmat
            series = {k: np.asarray(v, float).ravel() for k, v in loadmat(found).items()
                      if not k.startswith("__") and np.asarray(v).dtype.kind in "fiub"}      # INIT__ (a string) is not a series
        else:
            raise SmootherError(f"unsupported data file type {found.suffix!r} (use .m, .csv or .mat)")
    missing = [v for v in varobs if v not in series]
    if missing:
        raise SmootherError(f"observed variable(s) {missing} not in the data")
    cols = [np.asarray(series[v], float).ravel() for v in varobs]
    if len({len(c) for c in cols}) != 1:
        raise SmootherError("observed series have different lengths")
    return np.column_stack(cols)


# --------------------------------------------------------------------------------- results
@dataclass
class SmootherResult:
    """Smoother output, named after the fields of Dynare's ``oo_``.

    Dicts are keyed by variable / shock name and hold arrays of length ``T``. Higher-dimensional
    arrays keep Dynare's layout: ``FilteredVariablesKStepAhead`` is
    ``(len(filter_step_ahead), n_endo, T + max step)``, ``FilteredVariablesKStepAheadVariances``
    is ``(steps, n_endo, n_endo, T + max step)``, ``Variance`` is ``(n_endo, n_endo, T + 1)``
    and ``State_uncertainty`` is ``(n_endo, n_endo, T)``, all in declaration order.
    """
    endo_names: list
    exo_names: list
    varobs: list
    SmoothedVariables: dict
    UpdatedVariables: dict
    FilteredVariables: dict
    SmoothedShocks: dict
    SmoothedMeasurementErrors: dict
    Constant: dict
    Init_State: dict
    Init_State_Vector: np.ndarray
    SteadyState: np.ndarray
    loglinear: bool
    FilteredVariablesKStepAhead: np.ndarray | None = None
    FilteredVariablesKStepAheadVariances: np.ndarray | None = None
    FilteredVariablesShockDecomposition: np.ndarray | None = None      # (steps, n_endo, n_exo [+ n_obs], T + max step)
    filter_step_ahead: list = field(default_factory=list)
    Variance: np.ndarray | None = None
    State_uncertainty: np.ndarray | None = None
    Init_State_uncertainty: np.ndarray | None = None
    # --- working arrays (deviations from the constant, declaration order)
    smoothed: np.ndarray = None        # (T, n_endo) smoothed deviations
    updated: np.ndarray = None         # (T, n_endo)
    aK: np.ndarray = None              # (filter_step_ahead's steps, n_endo, T + max step) the k-step-ahead forecasts, deviations (aK of DsgeSmoother.m)
    init_state: np.ndarray = None      # (n_endo,) smoothed deviation in period 0
    shocks: np.ndarray = None          # (T, n_exo)
    measurement_errors: np.ndarray = None   # (T, n_obs); NaN where the observation is missing
    data: np.ndarray = None            # (T, n_obs) data after log / prefilter, constant removed
    obs_constant: np.ndarray = None    # (n_obs,) constant removed from the data
    me_variance: np.ndarray = None     # (n_obs,) measurement-error variances
    G: np.ndarray = None               # transition used: dev_t = G dev_{t-1} + H u_t
    H: np.ndarray = None
    obs_index: np.ndarray = None       # declaration indices of the observed variables
    kalman_algo: int = 0               # filter actually used (1, 2, 3 or 4, Dynare's numbering)
    diffuse_periods: int = 0
    options: dict = field(default_factory=dict)
    # --- observation trends (Dynare's oo_.Smoother.Trend / TrendCoeffs); zero without the block
    Trend: dict = field(default_factory=dict)          # {name: (T,)}, zero for non-observed variables
    TrendCoeffs: np.ndarray = None                     # (n_endo,) slopes, declaration order
    # --- the calibration used
    parameter_set: str = "calibration"                 # or "theta" when a vector was passed
    theta: np.ndarray = None                           # estimated-parameter vector used (None: calibration)
    params: np.ndarray = None                          # structural parameters used (after the steady state)
    Sigma_e: np.ndarray = None                         # shock covariance used
    me_cov: np.ndarray = None                          # measurement-error covariance used (n_obs, n_obs)
    solution: object = None                            # first-order solution used (levels)
    raw: np.ndarray = None                             # data as loaded: all periods, before logs and prefilter
    first_obs: int = 1
    options_first_obs: int = 1                      # options_.first_obs (the data command does not change it): the trends' dates
    occbin: object = None                              # pydyn.occbin_filter.OccbinSmootherResult when the OccBin smoother ran
    occbin_model: object = None
    occbin_ivf: bool = False                           # ... the inversion filter's (no Init_State, updated variables NaN)

    @property
    def nobs(self):
        return self.smoothed.shape[0]


@dataclass
class ShockDecomposition:
    """``z`` has Dynare's layout ``(n_endo, n_columns, T)``: one column per shock (or per
    variable for the initial-condition decomposition, or per group), then the contribution of the
    initial conditions, then the smoothed deviation. ``columns`` labels the second axis."""
    z: np.ndarray
    endo_names: list
    columns: list
    kind: str = "shocks"               # "shocks", "initial_conditions" or "groups"
    init_state: int = 0
    steady_state: np.ndarray = None    # level steady state of the variables at the parameters used
    parameter_set: str = "calibration"
    first_period: int = 1              # number of the first period (Dynare counts the sample from 1)
    forecast_periods: int = 0          # the last periods, without observations, that forecast_periods= has added

    def __getitem__(self, name):
        return dict(zip(self.columns, self.z[self.endo_names.index(name)]))


# --------------------------------------------------------------------------------- linear algebra
def _rank(a, tol):
    if a.size == 0:
        return 0
    return int(np.sum(np.linalg.svd(a, compute_uv=False) > tol))


def _rcond(a):
    """Reciprocal condition number in the 1-norm (MATLAB's rcond up to its estimation error)."""
    a = np.atleast_2d(a)
    if not np.all(np.isfinite(a)):
        return 0.0
    n1 = np.linalg.norm(a, 1)
    if n1 == 0.0:
        return 0.0
    try:
        with np.errstate(all="ignore"):
            inv = np.linalg.inv(a)
    except np.linalg.LinAlgError:
        return 0.0
    if not np.all(np.isfinite(inv)):
        return 0.0
    return 1.0 / (n1 * np.linalg.norm(inv, 1))


def posterior_draw_with_qz_retry(call, qz_local, replicate=False, model=None):
    """``call(qz_criterium)`` for one draw of ``prior_posterior_statistics_core.m`` (lines 229-235): when the model cannot be
    solved at the draw with info 3 or 4, ``opts_local.qz_criterium`` becomes ``1 + (qz_criterium - 1) * 10`` and the draw is
    solved again. ``qz_local`` is a one-element list holding ``opts_local.qz_criterium``, which keeps the looser value for the
    later draws. A second failure is raised. With ``replicate`` the retry stops as Dynare's does (registered bug
    ``posterior-draw-qz-retry``: the second ``compute_decision_rules`` call has no steady state)."""
    from .perturbation import BlanchardKahnError
    from .dynare_errors import info_from_exception
    try:
        return call(qz_local[0])
    except BlanchardKahnError as exc:
        info = info_from_exception(exc)
        if not info or int(info[0]) not in (3, 4):
            raise
        if dynare_bug("posterior-draw-qz-retry", replicate, model):
            raise RuntimeError(f"'endo_steady_state' undefined (prior_posterior_statistics_core.m's retry after info {int(info[0])} "
                               "at a draw calls compute_decision_rules without the steady state)") from None
        qz_local[0] = 1.0 + (qz_local[0] - 1.0) * 10.0
    return call(qz_local[0])


def compute_Pinf_Pstar(mf, T, R, Q, qz_criterium=1 + 1e-6):
    """Initial covariances of the diffuse filter: ``compute_Pinf_Pstar.m`` (:func:`pydyn.kalman.compute_Pinf_Pstar`, which uses
    Dynare's own Schur back-substitution for ``Pstar``, and in Octave mode the m-file's operations).  ``mf``: indices of the
    observed variables in the state vector. Returns ``(Pstar, Pinf)``."""
    from .kalman import compute_Pinf_Pstar as _cpp
    return _cpp(mf, T, R, Q, qz_criterium)


def _flag(v):
    if isinstance(v, (list, tuple)):
        v = v[0] if v else False
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1")
    return bool(v)


# --------------------------------------------------------------------------------- multivariate smoother
def _decomp_inverse(ZQQ):
    """``inv(Z*QQ*Z')`` of the filter decomposition: Octave's inv of a singular matrix gives Inf (with a warning)."""
    from . import reflapack as _rl
    if _rl.exact():
        return _rl.inv(ZQQ)                      # Octave's inv (an Inf matrix and its warning where rcond is 0)
    try:
        return np.linalg.inv(ZQQ)
    except np.linalg.LinAlgError:
        return np.full(ZQQ.shape, np.inf)


def _smoother_multivariate(T, Z, R, Q, H, Pinf1, Pstar1, Y, di_list, nk, kalman_tol, dk_tol,
                           want_V, want_PK, compat, a_pred=None, a_zero=None, want_decomp=False, P0=None, change=None):
    """Port of ``missing_DiffuseKalmanSmootherH1_Z``. ``Y`` is (n_obs, T). Returns Dynare's error
    code (an int) when its routine reports a singular forecast-error variance: 420 (``F_inf``
    rank-deficient) or 421 (``F_star``) in the diffuse phase, 422 (``F``) in a stationary period;
    the caller then switches to the univariate smoother or stops, as ``DsgeSmoother`` does.

    ``compat=True`` reproduces three defects of Dynare 7.2 in the diffuse phase (see ``smooth``).
    ``a_pred`` is the state forecast for period 1 and ``a_zero`` the mean of the period-0 state
    (both zero by default; set by ``filter_initial_state``; with ``compat`` the diffuse phase applies T once more to a_pred, as Dynare does).
    ``change``: what the shock variances of period 1 change in the first prediction (:func:`pydyn.heteroskedastic.first_period_change`);
    a diffuse phase has them already.
    """
    mm = T.shape[0]
    pp, smpl = Y.shape
    Tt = T.T
    a = np.zeros((smpl + 1, mm))
    atilde = np.zeros((smpl, mm))
    v = np.zeros((smpl, pp))
    aK = np.zeros((nk, mm, smpl + nk))
    PK = np.zeros((nk, mm, mm, smpl + nk)) if want_PK else None
    iF = np.zeros((smpl, pp, pp))
    P = np.zeros((smpl + 1, mm, mm))
    # heteroskedastic_filter: Q is (n_exo, n_exo, smpl + 1); period t (0-based) predicts with Q[:, :, t + 1]
    # and its smoothed shocks use Q[:, :, t] (missing_DiffuseKalmanSmootherH1_Z.m)
    qvec = np.ndim(Q) == 3
    Qv = Q
    if qvec:
        Q = Qv[:, :, 0]
    QQ = R @ Q @ R.T
    QRt = Q @ R.T

    def QQ_at(t):
        return R @ Qv[:, :, t + 1] @ R.T if qvec else QQ

    def QRt_at(t):
        return Qv[:, :, t] @ R.T if qvec else QRt
    a0, P0 = (np.zeros(mm) if a_zero is None else np.asarray(a_zero, float)), (Pstar1.copy() if P0 is None else P0)
    if a_pred is not None:
        a[0] = a_pred
    diffuse = Pinf1 is not None
    Pstar = {0: Pstar1.copy()}
    Pinf = {0: Pinf1.copy()} if diffuse else {}
    Linf, Lstar, Kstar, iFinf, iFstar, Fstar, kind = {}, {}, {}, {}, {}, {}, {}

    t = 0
    new_rank = _rank(Z @ Pinf[0] @ Z.T, dk_tol) if diffuse else 0
    if new_rank:
        Pinf_init, Pstar_init, a_init = Pinf[0].copy(), Pstar[0].copy(), a0.copy()
        if a_pred is not None and dynare_bug("filter-initial-state", compat):
            a[0] = T @ a[0]                               # Dynare: a_pred is T*a_0 already
        Pstar[0] = T @ Pstar[0] @ Tt + QQ
    else:
        Pstar[0] = first_prediction(Pstar[0], change, compat, rest=(T != 0).any(axis=0) | (Z != 0).any(axis=0))
    while new_rank and t < smpl:
        di = di_list[t]
        QQ = QQ_at(t)
        store_forecast = True
        if len(di) == 0:
            kind[t] = "missing"
            atilde[t] = a[t]
            Linf[t] = T
            Pstar[t + 1] = T @ Pstar[t] @ Tt + QQ
            Pinf[t + 1] = T @ Pinf[t] @ Tt
            store_forecast = not dynare_bug("smoother-multivariate-diffuse", compat)           # Dynare leaves aK at zero here
        else:
            ZZ = Z[di]
            vt = Y[di, t] - ZZ @ a[t]
            v[t, di] = vt
            Finf = ZZ @ Pinf[t] @ ZZ.T
            # Dynare tests rcond(Finf) first; a Finf that is zero up to rounding (1e-30, say) but not
            # exactly zero then passes as regular and is inverted. Test for zero first instead.
            finf_zero = bool(np.all(np.abs(Finf) < dk_tol))
            if finf_zero or _rcond(Finf) < dk_tol:
                if not finf_zero:
                    return 420
                Fs = ZZ @ Pstar[t] @ ZZ.T + H[np.ix_(di, di)]
                Fstar[t] = Fs
                if _rcond(Fs) < kalman_tol:
                    if not np.all(np.abs(Fs) < kalman_tol):
                        return 421
                    kind[t] = "skip"
                    Pstar[t + 1] = T @ Pstar[t] @ Tt + QQ
                    Pinf[t + 1] = T @ Pinf[t] @ Tt
                    upd = a[t]
                    iFstar[t] = np.zeros_like(Fs)
                    Kstar[t] = np.zeros((mm, len(di)))
                    Lstar[t] = np.zeros((mm, mm)) if dynare_bug("smoother-multivariate-diffuse", compat) else T
                else:
                    kind[t] = "star"
                    iFstar[t] = np.linalg.inv(Fs)
                    Kstar[t] = Pstar[t] @ ZZ.T @ iFstar[t]
                    Pinf[t + 1] = T @ Pinf[t] @ Tt
                    Lstar[t] = T - T @ Kstar[t] @ ZZ
                    Pstar[t + 1] = T @ Pstar[t] @ Lstar[t].T + QQ
                    upd = a[t] + Kstar[t] @ vt
                # Dynare overwrites the state forecast with T*atilde where atilde was never set
                atilde[t] = 0.0 if dynare_bug("smoother-multivariate-diffuse", compat) else upd
            else:
                kind[t] = "inf"
                iFinf[t] = np.linalg.inv(Finf)
                Kinf = Pinf[t] @ ZZ.T @ iFinf[t]
                atilde[t] = a[t] + Kinf @ vt
                Linf[t] = T - T @ Kinf @ ZZ
                Fs = ZZ @ Pstar[t] @ ZZ.T + H[np.ix_(di, di)]
                Fstar[t] = Fs
                Kstar[t] = (Pstar[t] @ ZZ.T - Kinf @ Fs) @ iFinf[t]
                Pstar[t + 1] = T @ Pstar[t] @ Linf[t].T - T @ Kinf @ Finf @ Kstar[t].T @ Tt + QQ
                Pinf[t + 1] = T @ Pinf[t] @ Linf[t].T
        a[t + 1] = T @ atilde[t]
        if store_forecast:
            aK[0, :, t + 1] = a[t + 1]
            for j in range(1, nk):
                aK[j, :, t + 1 + j] = T @ aK[j - 1, :, t + j]
        t += 1
        new_rank = _rank(Z @ Pinf[t] @ Z.T, dk_tol)
    d = t
    P[d] = Pstar[d]
    fast = _ckernel.lib() is not None and (not qvec or _regroup())
    path = np.stack([R @ Qv[:, :, k] @ R.T for k in range(smpl + 1)]) if fast and qvec else None
    alphahat, etahat, r = np.zeros((smpl, mm)), np.zeros((smpl, Q.shape[0])), np.zeros((smpl + 1, mm))
    L, done, whole = np.zeros((smpl, mm, mm)) if want_V else None, None, False
    if fast and t < smpl and _regroup():                  # default mode: the same sums in a faster order (_ckernels/regroup.c)
        done = _ckernel.smoother_regrouped(T, Z, QQ, H, Y, di_list, kalman_tol, d, nk, a, P, atilde, v, iF, L, aK, PK, QRt, r, alphahat, etahat,
                                           path)
        if done:
            return done
        if done == 0:
            t, whole = smpl, not want_V
            if qvec:                                      # that of the last period, as the loop below leaves it (filter_decomposition reads it)
                QQ = path[smpl]
    if qvec and t < smpl:                                 # the other kernels take a constant covariance matrix
        fast = False
    if L is None and not whole:
        L = np.zeros((smpl, mm, mm))
    if fast and t < smpl:
        # compiled stationary phase, bit for bit with the loop below
        st, _ = _ckernel.smoother_forward(T, Z, QQ, H, Y, di_list, kalman_tol, d, nk, a, P, atilde, v, iF, L,
                                          aK, PK if want_PK else None)
        if st:
            return st
        t = smpl

    while t < smpl:
        P[t] = np.tril(P[t]) + np.tril(P[t], -1).T
        di = di_list[t]
        QQ = QQ_at(t)
        if len(di) == 0:
            atilde[t] = a[t]
            L[t] = T
            P[t + 1] = T @ P[t] @ Tt + QQ
        else:
            ZZ = Z[di]
            vt = Y[di, t] - ZZ @ a[t]
            v[t, di] = vt
            F = ZZ @ P[t] @ ZZ.T + H[np.ix_(di, di)]
            dF = np.diag(F)
            if np.any(dF < kalman_tol):
                return 422
            sig = np.sqrt(dF)
            ss = np.outer(sig, sig)
            if _rcond(F / ss) < kalman_tol:
                return 422
            iFt = np.linalg.inv(F / ss) / ss
            iF[t][np.ix_(di, di)] = iFt
            PZI = P[t] @ ZZ.T @ iFt
            atilde[t] = a[t] + PZI @ vt
            L[t] = T - T @ PZI @ ZZ
            P[t + 1] = T @ P[t] @ L[t].T + QQ
        a[t + 1] = T @ atilde[t]
        Pf = P[t + 1]
        aK[0, :, t + 1] = a[t + 1]
        for j in range(nk):
            if want_PK:
                if j > 0:
                    Pf = T @ Pf @ Tt + QQ
                PK[j, :, :, t + 1 + j] = Pf
            if j > 0:
                aK[j, :, t + 1 + j] = T @ aK[j - 1, :, t + j]
        t += 1

    # ---- backward pass
    N = np.zeros((smpl + 1, mm, mm)) if want_V else None
    V = np.zeros((smpl, mm, mm)) if want_V else None
    V0 = None
    if fast and d < smpl and not whole:
        _ckernel.smoother_backward(Z, di_list, iF, v, L, a, P, QRt, d, r, N, alphahat, etahat, V)
    if fast and qvec:
        etahat[d:] = np.einsum("ikt,tk->ti", Qv[:, :, d:smpl], r[d:smpl] @ R)
    for t in (range(smpl - 1, d - 1, -1) if not fast else ()):
        di = di_list[t]
        if len(di) == 0:
            r[t] = L[t].T @ r[t + 1]
            if want_V:
                N[t] = L[t].T @ N[t + 1] @ L[t]
        else:
            ZZ = Z[di]
            iFt = iF[t][np.ix_(di, di)]
            r[t] = ZZ.T @ iFt @ v[t, di] + L[t].T @ r[t + 1]
            if want_V:
                N[t] = ZZ.T @ iFt @ ZZ + L[t].T @ N[t + 1] @ L[t]
        alphahat[t] = a[t] + P[t] @ r[t]
        etahat[t] = QRt_at(t) @ r[t]
        if want_V:
            V[t] = P[t] - P[t] @ N[t] @ P[t]
    if d == 0:
        alphahat0 = a0 + P0 @ (Tt @ r[0])
        if want_V:
            V0 = P0 - P0 @ (Tt @ N[0] @ T) @ P0
    else:
        r0 = np.zeros((d + 1, mm))
        r1 = np.zeros((d + 1, mm))
        r0[d] = r[d]
        if want_V:
            N1 = np.zeros((d + 1, mm, mm))
            N2 = np.zeros((d + 1, mm, mm))
        for t in range(d - 1, -1, -1):
            di = di_list[t]
            k = kind[t]
            if k == "missing" or (k == "skip" and not dynare_bug("smoother-multivariate-diffuse", compat)):
                r1[t] = Tt @ r1[t + 1]
                if not dynare_bug("smoother-multivariate-diffuse", compat):
                    r0[t] = Tt @ r0[t + 1]
                    if want_V:
                        N[t] = Tt @ N[t + 1] @ T
                        N1[t] = Tt @ N1[t + 1] @ T
                        N2[t] = Tt @ N2[t + 1] @ T
            elif k == "inf":
                ZZ = Z[di]
                Li = Linf[t]
                r0[t] = Li.T @ r0[t + 1]
                r1[t] = ZZ.T @ (iFinf[t] @ v[t, di] - Kstar[t].T @ (Tt @ r0[t + 1])) + Li.T @ r1[t + 1]
                if want_V:
                    L_1 = -T @ Kstar[t] @ ZZ
                    N[t] = Li.T @ N[t + 1] @ Li
                    N1[t] = ZZ.T @ iFinf[t] @ ZZ + Li.T @ N1[t + 1] @ Li + L_1.T @ N[t + 1] @ Li
                    N2[t] = (ZZ.T @ (-iFinf[t] @ Fstar[t] @ iFinf[t]) @ ZZ + Li.T @ N2[t + 1] @ Li
                             + Li.T @ N1[t + 1] @ L_1 + L_1.T @ N1[t + 1].T @ Li + L_1.T @ N[t + 1] @ L_1)
            else:                                   # F_inf = 0 in this period
                ZZ = Z[di]
                Ls = Lstar[t]
                sign = -1.0 if dynare_bug("smoother-multivariate-diffuse", compat) else 1.0      # Dynare has "- Lstar' * r0"
                r0[t] = ZZ.T @ iFstar[t] @ v[t, di] + sign * (Ls.T @ r0[t + 1])
                r1[t] = Tt @ r1[t + 1]
                if want_V:
                    N[t] = ZZ.T @ iFstar[t] @ ZZ + Ls.T @ N[t + 1] @ Ls
                    N1[t] = Tt @ N1[t + 1] @ Ls
                    N2[t] = Tt @ N2[t + 1] @ (Tt if dynare_bug("smoother-multivariate-diffuse", compat) else T)     # Dynare has T' twice
            alphahat[t] = a[t] + Pstar[t] @ r0[t] + Pinf[t] @ r1[t]
            etahat[t] = QRt_at(t) @ r0[t]
            if want_V:
                x = Pinf[t] @ N1[t] @ Pstar[t]
                V[t] = Pstar[t] - Pstar[t] @ N[t] @ Pstar[t] - x.T - x - Pinf[t] @ N2[t] @ Pinf[t]
        alphahat0 = a_init + Pstar_init @ (Tt @ r0[0]) + Pinf_init @ (Tt @ r1[0])
        if want_V:
            x = Pinf_init @ (Tt @ N1[0] @ T) @ Pstar_init
            V0 = (Pstar_init - Pstar_init @ (Tt @ N[0] @ T) @ Pstar_init - x.T - x
                  - Pinf_init @ (Tt @ N2[0] @ T) @ Pinf_init)
    decomp = None
    if want_decomp:         # filter_decomposition (missing_DiffuseKalmanSmootherH1_Z.m): effect of the shocks on the filtered values
        decomp = np.zeros((nk, mm, Q.shape[0], smpl + nk))
        ZRQinv = _decomp_inverse(Z @ QQ @ Z.T)
        for t in range(max(d, 1) - 1, smpl):
            di = di_list[t]
            Zd = Z[di]
            eta = QRt_at(t) @ Zd.T @ iF[t][np.ix_(di, di)] @ v[t, di]
            AAA = P[t] @ Zd.T @ ZRQinv[np.ix_(di, di)] @ ((Zd @ R) * eta[None, :])
            decomp[0, :, :, t + 1] = AAA
            for h in range(1, nk):
                AAA = T @ AAA
                decomp[h, :, :, t + 1 + h] = AAA
    return dict(alphahat=alphahat, etahat=etahat, updated=atilde, P=P, aK=aK, PK=PK, V=V, V0=V0,
                d=d, alphahat0=alphahat0, decomp=decomp)


def _smoother_stationary_exact(T, Z, R, Q, H, Pstar1, Y, di_list, nk, kalman_tol, want_V, want_PK, a_pred=None, a_zero=None, _python=False, P0=None):
    """``missing_DiffuseKalmanSmootherH1_Z.m`` without a diffuse phase (``Pinf`` empty: ``lik_init`` 1, 2, 4 or 5) statement for
    statement with Octave's operators (:mod:`pydyn.reflapack`: reference BLAS products in Octave's association and dispatch,
    Octave's ``rcond`` and ``inv``), so that the smoother is Dynare's under Octave bit for bit.  The system must be in Dynare's
    order (decision-rule order, as ``DsgeSmoother.m`` builds it).  Same outputs as :func:`_smoother_multivariate`.

    Both passes run in the compiled kernel (``_ckernels/kalman.c``, the same bits) when it is loaded; ``_python``: this code."""
    from . import reflapack as rl
    mm = T.shape[0]
    pp, smpl = Y.shape
    mt = rl.mtimes

    def mv(A, x, ta=False):
        return mt(A, np.asarray(x, float).reshape(-1, 1), ta=ta).ravel()
    a = np.zeros((smpl + 1, mm))
    atilde = np.zeros((smpl, mm))
    v = np.zeros((smpl, pp))
    aK = np.zeros((nk, mm, smpl + nk))
    PK = np.zeros((nk, mm, mm, smpl + nk)) if want_PK else None
    iF = np.zeros((smpl, pp, pp))
    L = np.zeros((smpl, mm, mm))
    P = np.zeros((smpl + 1, mm, mm))
    QQ = mt(mt(R, Q), np.ascontiguousarray(R.T))          # R*Q*transpose(R): transpose() is a function, not the ' operator
    QRt = mt(Q, np.ascontiguousarray(R.T))
    a0 = np.zeros(mm) if a_zero is None else np.asarray(a_zero, float)
    if a_pred is not None:
        a[0] = a_pred
    P0 = Pstar1.copy() if P0 is None else P0
    P[0] = Pstar1
    fast = not _python and _ckernel.lib() is not None and smpl > 0
    if fast:
        st, _ = _ckernel.smoother_forward(T, Z, QQ, H, Y, di_list, kalman_tol, 0, nk, a, P, atilde, v, iF, L, aK, PK, octave=True)
        if st == 3:                       # non-finite values and the like: this code, from the start
            return _smoother_stationary_exact(T, Z, R, Q, H, Pstar1, Y, di_list, nk, kalman_tol, want_V, want_PK, a_pred, a_zero, True, P0)
        if st:
            return st
    for t in (() if fast else range(smpl)):
        P[t] = np.tril(P[t]) + np.tril(P[t], -1).T
        di = di_list[t]
        if len(di) == 0:
            atilde[t] = a[t]
            L[t] = T
            P[t + 1] = mt(mt(T, P[t]), T, tb=True) + QQ
        else:
            ZZ = Z[di]
            vt = Y[di, t] - mv(ZZ, a[t])
            v[t, di] = vt
            F = mt(mt(ZZ, P[t]), ZZ, tb=True) + H[np.ix_(di, di)]
            dF = np.diag(F)
            sig = np.sqrt(dF)
            sc = sig.reshape(-1, 1)
            ss = mt(sc, sc, tb=True, same=True)
            if np.any(dF < kalman_tol) or rl.rcond(F / ss) < kalman_tol:
                return 422
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                iFt = rl.inv(F / ss) / ss
            iF[t][np.ix_(di, di)] = iFt
            PZI = mt(mt(P[t], ZZ, tb=True), iFt)
            atilde[t] = a[t] + mv(PZI, vt)
            K = mt(T, PZI)
            L[t] = T - mt(K, ZZ)
            P[t + 1] = mt(mt(T, P[t]), L[t], tb=True) + QQ
        a[t + 1] = mv(T, atilde[t])
        Pf = P[t + 1]
        aK[0, :, t + 1] = a[t + 1]
        for j in range(nk):
            if want_PK:
                if j > 0:
                    Pf = mt(mt(T, Pf), T, tb=True) + QQ
                PK[j, :, :, t + 1 + j] = Pf
            if j > 0:
                aK[j, :, t + 1 + j] = mv(T, aK[j - 1, :, t + j])
    alphahat = np.zeros((smpl, mm))
    etahat = np.zeros((smpl, Q.shape[0]))
    r = np.zeros((smpl + 1, mm))
    N = np.zeros((smpl + 1, mm, mm)) if want_V else None
    V = np.zeros((smpl, mm, mm)) if want_V else None
    if fast:
        _ckernel.smoother_backward(Z, di_list, iF, v, L, a, P, QRt, 0, r, N, alphahat, etahat, V, octave=True)
    for t in (() if fast else range(smpl - 1, -1, -1)):
        di = di_list[t]
        if len(di) == 0:
            r[t] = mv(L[t], r[t + 1], ta=True)
            if want_V:
                N[t] = mt(mt(L[t], N[t + 1], ta=True), L[t])
        else:
            ZZ = Z[di]
            iFt = iF[t][np.ix_(di, di)]
            r[t] = mv(mt(ZZ, iFt, ta=True), v[t, di]) + mv(L[t], r[t + 1], ta=True)
            if want_V:
                N[t] = mt(mt(ZZ, iFt, ta=True), ZZ) + mt(mt(L[t], N[t + 1], ta=True), L[t])
        alphahat[t] = a[t] + mv(P[t], r[t])
        etahat[t] = mv(QRt, r[t])
        if want_V:
            V[t] = P[t] - mt(mt(P[t], N[t]), P[t])
    r0 = mv(T, r[0], ta=True)                                 # L0 = T; r0 = L0'*r(:,1)
    alphahat0 = a0 + mv(P0, r0)
    V0 = None
    if want_V:
        N0 = mt(mt(T, N[0], ta=True), T)
        V0 = P0 - mt(mt(P0, N0), P0)
    return dict(alphahat=alphahat, etahat=etahat, updated=atilde, P=P, aK=aK, PK=PK, V=V, V0=V0,
                d=0, alphahat0=alphahat0, decomp=None)


def _smoother_univariate_exact(T, Z, R, Q, Hd, Pstar1, Y, di_list, nk, kalman_tol, want_V, want_PK, a_pred=None, a_zero=None, P0=None):
    """``missing_DiffuseKalmanSmootherH3_Z.m`` without a diffuse phase, OccBin and ``filter_decomposition``, statement for statement
    with Octave's operators (as :func:`_smoother_stationary_exact`; the same order of the states).  The recursion treats the
    observables one by one, so with an almost singular forecast-error variance rounding is amplified by many orders of
    magnitude, and only the same operations in the same order give Dynare's numbers."""
    from . import reflapack as rl
    mt = rl.mtimes
    mm, (pp, smpl) = T.shape[0], Y.shape

    def mv(A, x, ta=False):
        return mt(A, np.asarray(x, float).reshape(-1, 1), ta=ta).ravel()

    def outer(x, y):
        return mt(np.asarray(x, float).reshape(-1, 1), np.asarray(y, float).reshape(1, -1))
    a, a1 = np.zeros((smpl, mm)), np.zeros((smpl + 1, mm))
    a0 = np.zeros(mm) if a_zero is None else np.asarray(a_zero, float)
    if a_pred is not None:
        a1[0] = a_pred
    v, Fi, Ki = np.zeros((smpl, pp)), np.zeros((smpl, pp)), np.zeros((smpl, pp, mm))
    aK = np.zeros((nk, mm, smpl + nk))
    PK = np.zeros((nk, mm, mm, smpl + nk)) if want_PK else None
    P, P1 = np.zeros((smpl + 1, mm, mm)), np.zeros((smpl + 1, mm, mm))
    QQ = mt(mt(R, Q), np.ascontiguousarray(R.T))
    QRt = mt(Q, np.ascontiguousarray(R.T))
    P[0] = Pstar1
    for t in range(smpl):
        x, S = a1[t].copy(), P[t].copy()
        P1[t] = S
        for i in di_list[t]:
            Zi = Z[i:i + 1]
            v[t, i] = Y[i, t] - mv(Zi, x)[0]
            Fi[t, i] = mt(mt(Zi, S), Zi, tb=True)[0, 0] + Hd[i]
            Ki[t, i] = k = mt(S, Zi, tb=True).ravel()
            if Fi[t, i] > kalman_tol:
                x = x + k * v[t, i] / Fi[t, i]
                S = S - outer(k, k) / Fi[t, i]
                S = (S + S.T) / 2
        a[t], P[t] = x, S
        a1[t + 1] = mv(T, x)
        S = mt(mt(T, S), T, tb=True) + QQ
        P[t + 1] = Pf = (S + S.T) / 2
        aK[0, :, t + 1] = a1[t + 1]
        for j in range(nk):
            if want_PK:
                if j > 0:
                    Pf = mt(mt(T, Pf), T, tb=True) + QQ
                PK[j, :, :, t + 1 + j] = Pf
            if j > 0:
                aK[j, :, t + 1 + j] = mv(T, aK[j - 1, :, t + j])
    P1[smpl] = P[smpl]
    alphahat, etahat = np.zeros((smpl, mm)), np.zeros((smpl, Q.shape[0]))
    V = np.zeros((smpl, mm, mm)) if want_V else None
    r, N, eye = np.zeros(mm), np.zeros((mm, mm)), np.eye(mm)
    for t in range(smpl - 1, -1, -1):
        for i in list(di_list[t])[::-1]:
            if Fi[t, i] > kalman_tol:
                Li = eye - outer(Ki[t, i], Z[i]) / Fi[t, i]
                r = Z[i] / Fi[t, i] * v[t, i] + mv(Li, r, ta=True)
                if want_V:
                    N = outer(Z[i] / Fi[t, i], Z[i]) + mt(mt(Li, N, ta=True), Li)
        alphahat[t] = a1[t] + mv(P1[t], r)
        etahat[t] = mv(QRt, r)
        r = mv(T, r, ta=True)
        if want_V:
            V[t] = P1[t] - mt(mt(P1[t], N), P1[t])
            N = mt(mt(T, N, ta=True), T)
    P0 = Pstar1 if P0 is None else P0
    V0 = P0 - mt(mt(P0, N), P0) if want_V else None
    return dict(alphahat=alphahat, etahat=etahat, updated=a, P=P1, aK=aK, PK=PK, V=V, V0=V0, d=0,
                alphahat0=a0 + mv(P0, r), decomp=None)


# --------------------------------------------------------------------------------- univariate smoother
def _smoother_univariate(T, Z, R, Q, Hd, Pinf1, Pstar1, Y, di_list, nk, kalman_tol, dk_tol,
                         want_V, want_PK, compat=False, a_pred=None, a_zero=None, want_decomp=False, P0=None, change=None):
    """Port of ``missing_DiffuseKalmanSmootherH3_Z`` (no OccBin). ``Hd`` is the diagonal of the
    measurement-error covariance. ``compat=True`` keeps a defect of Dynare 7.2 in the smoothed
    state uncertainty of the diffuse phase (see ``smooth``).  ``Q`` may be (n_exo, n_exo, smpl + 1) (heteroskedastic_filter):
    period t then predicts with ``Q[:, :, t + 1]`` and ``etahat`` uses ``Q[:, :, t]``; ``change``: see :func:`_smoother_multivariate`."""
    Qvec = None
    if np.ndim(Q) == 3:
        if want_decomp:
            raise NotImplementedError("filter_decomposition with heteroskedastic_filter")
        Qvec, Q = Q, Q[:, :, 0]
    mm = T.shape[0]
    pp, smpl = Y.shape
    Tt = T.T
    I = np.eye(mm)
    a = np.zeros((smpl, mm))
    a1 = np.zeros((smpl + 1, mm))
    v = np.zeros((smpl, pp))
    aK = np.zeros((nk, mm, smpl + nk))
    PK = np.zeros((nk, mm, mm, smpl + nk)) if want_PK else None
    Fstar = np.zeros((smpl, pp))
    Finf = np.zeros((smpl, pp))
    Fi = np.zeros((smpl, pp))
    Ki = np.zeros((smpl, mm, pp))
    Kstar, Kinf = {}, {}
    P = np.zeros((smpl + 1, mm, mm))
    P1 = np.zeros((smpl + 1, mm, mm))
    QQ = R @ Q @ R.T
    QRt = Q @ R.T
    if a_pred is not None:
        a1[0] = a_pred
    # P0: the covariance of the period-0 state when it is not the first prediction's (lik_init = 2 with Harvey_scale_factor = 0:
    # estimated initial states, P0 = 0 while Pstar(:,:,1) is R Q R'; lik_init = 4: the updated covariance of the Riccati equation's solution)
    ainit, Pinit = (a1[0].copy() if a_zero is None else np.asarray(a_zero, float)), (Pstar1.copy() if P0 is None else np.array(P0, float))
    diffuse = Pinf1 is not None
    Pstar = {0: Pstar1.copy()}
    Pinf = {0: Pinf1.copy()} if diffuse else {}
    Pstar_pred, Pinf_pred = {}, {}

    t = 0
    new_rank = _rank(Z @ Pinf[0] @ Z.T, dk_tol) if diffuse else 0
    if new_rank:
        Pinf_init, Pstar_init = Pinf[0].copy(), Pstar[0].copy()
        Pstar[0] = T @ Pstar[0] @ Tt + QQ
    else:
        Pstar[0] = first_prediction(Pstar[0], change, compat, rest=(T != 0).any(axis=0) | (Z != 0).any(axis=0))
    while new_rank and t < smpl:
        a[t] = a1[t]
        Pstar_pred[t], Pinf_pred[t] = Pstar[t].copy(), Pinf[t].copy()
        Kstar[t], Kinf[t] = np.zeros((mm, pp)), np.zeros((mm, pp))
        Ps, Pi = Pstar[t], Pinf[t]
        for i in di_list[t]:
            Zi = Z[i]
            v[t, i] = Y[i, t] - Zi @ a[t]
            Fstar[t, i] = Zi @ Ps @ Zi + Hd[i]
            Finf[t, i] = Zi @ Pi @ Zi
            Ks = Ps @ Zi
            Kstar[t][:, i] = Ks
            if Finf[t, i] > dk_tol:
                Kf = Pi @ Zi
                Kinf[t][:, i] = Kf
                KF = Kf / Finf[t, i]
                a[t] = a[t] + KF * v[t, i]
                Ps = Ps + np.outer(Kf, KF) * (Fstar[t, i] / Finf[t, i]) - np.outer(Ks, KF) - np.outer(KF, Ks)
                Pi = Pi - np.outer(Kf, Kf) / Finf[t, i]
            elif Fstar[t, i] > kalman_tol:
                a[t] = a[t] + Ks * v[t, i] / Fstar[t, i]
                Ps = Ps - np.outer(Ks, Ks) / Fstar[t, i]
        a1[t + 1] = T @ a[t]
        aK[0, :, t + 1] = a1[t + 1]
        for j in range(1, nk):
            aK[j, :, t + 1 + j] = T @ aK[j - 1, :, t + j]
        if Qvec is not None:
            QQ = R @ Qvec[:, :, t + 1] @ R.T
        Pstar[t + 1] = T @ Ps @ Tt + QQ
        Pinf[t + 1] = T @ Pi @ Tt
        t += 1
        new_rank = _rank(Z @ Pinf[t] @ Z.T, dk_tol)
    d = t
    P[d] = Pstar[d]

    while t < smpl:
        a[t] = a1[t]
        P1[t] = P[t]
        Pt = P[t].copy()
        for i in di_list[t]:
            Zi = Z[i]
            v[t, i] = Y[i, t] - Zi @ a[t]
            Fi[t, i] = Zi @ Pt @ Zi + Hd[i]
            Ki[t, :, i] = Pt @ Zi
            if Fi[t, i] > kalman_tol:
                a[t] = a[t] + Ki[t, :, i] * v[t, i] / Fi[t, i]
                Pt = Pt - np.outer(Ki[t, :, i], Ki[t, :, i]) / Fi[t, i]
                Pt = (Pt + Pt.T) / 2
        a1[t + 1] = T @ a[t]
        if Qvec is not None:
            QQ = R @ Qvec[:, :, t + 1] @ R.T
        P[t + 1] = T @ Pt @ Tt + QQ
        P[t + 1] = (P[t + 1] + P[t + 1].T) / 2
        Pf = P[t + 1]
        aK[0, :, t + 1] = a1[t + 1]
        for j in range(nk):
            if want_PK:
                if j > 0:
                    Pf = T @ Pf @ Tt + QQ
                PK[j, :, :, t + 1 + j] = Pf
            if j > 0:
                aK[j, :, t + 1 + j] = T @ aK[j - 1, :, t + j]
        t += 1
    P1[t] = P[t]

    # ---- backward pass
    alphahat = np.zeros((smpl, mm))
    etahat = np.zeros((smpl, Q.shape[0]))
    V = np.zeros((smpl, mm, mm)) if want_V else None
    V0 = None
    ri = np.zeros(mm)
    Ni = np.zeros((mm, mm))
    for t in range(smpl - 1, d - 1, -1):
        for i in di_list[t][::-1]:
            if Fi[t, i] > kalman_tol:
                Zi = Z[i]
                Li = I - np.outer(Ki[t, :, i], Zi) / Fi[t, i]
                ri = Zi / Fi[t, i] * v[t, i] + Li.T @ ri
                if want_V:
                    Ni = np.outer(Zi, Zi) / Fi[t, i] + Li.T @ Ni @ Li
        alphahat[t] = a1[t] + P1[t] @ ri
        if Qvec is not None:
            QRt = Qvec[:, :, t] @ R.T
        etahat[t] = QRt @ ri
        ri = Tt @ ri
        if want_V:
            V[t] = P1[t] - P1[t] @ Ni @ P1[t]
            Ni = Tt @ Ni @ T
    if d == 0:
        alphahat0 = ainit + Pinit @ ri
        if want_V:
            V0 = Pinit - Pinit @ Ni @ Pinit
    else:
        r0, r1 = ri, np.zeros(mm)
        N0, N1, N2 = Ni, np.zeros((mm, mm)), np.zeros((mm, mm))
        for t in range(d - 1, -1, -1):
            for i in di_list[t][::-1]:
                Zi = Z[i]
                if Finf[t, i] > dk_tol:
                    Kf, Ks = Kinf[t][:, i], Kstar[t][:, i]
                    Li = I - np.outer(Kf, Zi) / Finf[t, i]
                    L0 = np.outer(Kf * (Fstar[t, i] / Finf[t, i]) - Ks, Zi) / Finf[t, i]
                    r1 = Zi * v[t, i] / Finf[t, i] + L0.T @ r0 + Li.T @ r1
                    r0 = Li.T @ r0
                    if want_V:
                        zz = np.outer(Zi, Zi)
                        N2 = (-zz / Finf[t, i] ** 2 * Fstar[t, i] + Li.T @ N2 @ Li + Li.T @ N1 @ L0
                              + L0.T @ N1.T @ Li + L0.T @ N0 @ L0)
                        N1 = zz / Finf[t, i] + Li.T @ N1 @ Li + L0.T @ N0 @ Li
                        N0 = Li.T @ N0 @ Li
                elif Fstar[t, i] > kalman_tol:
                    Ks = Kstar[t][:, i]
                    Li = I - np.outer(Ks, Zi) / Fstar[t, i]
                    r0 = Zi / Fstar[t, i] * v[t, i] + Li.T @ r0
                    if want_V:
                        N0 = np.outer(Zi, Zi) / Fstar[t, i] + Li.T @ N0 @ Li
                        if not dynare_bug("smoother-univariate-uncertainty", compat):
                            N1 = N1 @ Li                # Dynare keeps N_1 fixed here
            Ps, Pi = Pstar_pred[t], Pinf_pred[t]
            alphahat[t] = a1[t] + Ps @ r0 + Pi @ r1
            if Qvec is not None:
                QRt = Qvec[:, :, t] @ R.T
            etahat[t] = QRt @ r0
            if want_V:
                x = Pi @ N1 @ Ps
                V[t] = Ps - Ps @ N0 @ Ps - x.T - x - Pi @ N2 @ Pi
            r0, r1 = Tt @ r0, Tt @ r1
            if want_V:
                N0, N1, N2 = Tt @ N0 @ T, Tt @ N1 @ T, Tt @ N2 @ T
        alphahat0 = ainit + Pstar_init @ r0 + Pinf_init @ r1
        if want_V:
            x = Pinf_init @ N1 @ Pstar_init
            V0 = Pstar_init - Pstar_init @ N0 @ Pstar_init - x.T - x - Pinf_init @ N2 @ Pinf_init
    if d == smpl and diffuse:
        warnings.warn("the diffuse filter never left the diffuse phase: the data do not identify "
                      "the initial conditions of the non-stationary variables")
    decomp = None
    if want_decomp:         # filter_decomposition (missing_DiffuseKalmanSmootherH3_Z.m)
        decomp = np.zeros((nk, mm, Q.shape[0], smpl + nk))
        ZRQinv = _decomp_inverse(Z @ QQ @ Z.T)
        for t in range(max(d, 1) - 1, smpl):
            ri_d = np.zeros(mm)
            for i in di_list[t][::-1]:
                if Fi[t, i] > kalman_tol:
                    ri_d = Z[i] / Fi[t, i] * v[t, i] + ri_d - (Ki[t, :, i] @ ri_d) / Fi[t, i] * Z[i]
            eta = QRt @ ri_d
            AAA = P1[t] @ Z.T @ ZRQinv @ Z @ R
            Ttok = np.eye(mm)
            for h in range(nk):
                decomp[h, :, :, t + 1 + h] = (Ttok @ AAA) * eta[None, :]
                Ttok = T @ Ttok
    return dict(alphahat=alphahat, etahat=etahat, updated=a, P=P1, aK=aK, PK=PK, V=V, V0=V0,
                d=d, alphahat0=alphahat0, decomp=decomp)


def _smoother_univariate_augmented(T, Z, R, Q, H, Pinf, Pstar, Y, di_list, nk, ktol, dtol, want_V, want_PK, compat,
                                   a_pred, a_zero, kalman_algo, recompute_P=None, want_decomp=False, Q_static=None, P0=None, change=None):
    """The univariate smoother with correlated measurement errors: DsgeSmoother.m augments the state vector by the
    measurement errors (Durbin and Koopman 2012, section 6.4.3: T = blkdiag(T, 0), R = blkdiag(R, I), Q = blkdiag(Q, H),
    Z = [Z I], H = 0, Pstar = blkdiag(Pstar, H), Pinf = blkdiag(Pinf, 0)), runs the smoother and drops the added states."""
    if kalman_algo == 4 and recompute_P is None:
        raise NotImplementedError("the diffuse univariate smoother (kalman_algo=4) with correlated measurement errors: "
                                  "Dynare recomputes the Schur decomposition for the augmented system")
    het = np.ndim(Q) == 3
    if het and kalman_algo == 4 and Q_static is None:
        raise NotImplementedError("the diffuse univariate smoother (kalman_algo=4) with correlated measurement errors and "
                                  "heteroskedastic_filter")
    mm, pp, nsh = T.shape[0], H.shape[0], Q.shape[0]
    Ta = np.zeros((mm + pp, mm + pp))
    Ta[:mm, :mm] = T
    Za = np.hstack([Z, np.eye(pp)])
    Ra = np.zeros((mm + pp, nsh + pp))
    Ra[:mm, :nsh] = R
    Ra[mm:, nsh:] = np.eye(pp)
    if het:                                   # DsgeSmoother.m: Q(:,:,k) = blkdiag(Qvec(:,:,k), H) for every period
        Qa = np.zeros((nsh + pp, nsh + pp, Q.shape[2]))
        Qa[:nsh, :nsh, :] = Q
        Qa[nsh:, nsh:, :] = H[:, :, None]
    else:
        Qa = np.zeros((nsh + pp, nsh + pp))
        Qa[:nsh, :nsh] = Q
        Qa[nsh:, nsh:] = H
    Pst = np.zeros((mm + pp, mm + pp))
    Pst[:mm, :mm] = Pstar
    Pst[mm:, mm:] = H
    Pin = None
    if Pinf is not None:
        Pin = np.zeros((mm + pp, mm + pp))
        Pin[:mm, :mm] = Pinf
    if kalman_algo == 4:
        # DsgeSmoother.m: "recompute Schur state space transformation with expanded state space"
        if het:                    # DsgeSmoother.m expands the calibrated Sigma_e, the time-varying Q is built afterwards
            Q2 = np.zeros((nsh + pp, nsh + pp))
            Q2[:nsh, :nsh] = Q_static
            Q2[nsh:, nsh:] = H
            Pst, Pin = recompute_P(Ta, Ra, Q2)
        else:
            Pst, Pin = recompute_P(Ta, Ra, Qa)
    if change is not None:
        change = change.padded(H)                         # (the measurement errors keep their variances)
    padded = [None if x is None else np.concatenate([x, np.zeros(pp)]) for x in (a_pred, a_zero)]
    if P0 is not None:
        # the measurement errors in the state at 0 (P0 = blkdiag(P0, H))
        P0a = np.zeros((mm + pp, mm + pp))
        P0a[:mm, :mm] = P0
        P0a[mm:, mm:] = H
        out = _smoother_univariate(Ta, Za, Ra, Qa, np.zeros(pp), Pin, Pst, Y, di_list, nk, ktol, dtol, want_V, want_PK, compat,
                                   *padded, want_decomp, P0=P0a, change=change)
    else:
        out = _smoother_univariate(Ta, Za, Ra, Qa, np.zeros(pp), Pin, Pst, Y, di_list, nk, ktol, dtol, want_V, want_PK, compat,
                                   *padded, want_decomp, change=change)
    k = slice(0, mm)
    out = dict(out)
    out["alphahat"] = out["alphahat"][:, k]
    out["epsilonhat"] = out["etahat"][:, nsh:]      # DsgeSmoother.m: epsilonhat = etahat(end-vobs+1:end,:) (finite at missing data)
    out["etahat"] = out["etahat"][:, :nsh]
    out["updated"] = out["updated"][:, k]
    out["P"] = out["P"][:, k, k] if out["P"] is not None else None
    out["aK"] = out["aK"][:, k, :]
    if out["PK"] is not None:
        out["PK"] = out["PK"][:, k, k, :]
    if out["V"] is not None:
        out["V"] = out["V"][:, k, k]
    if out["V0"] is not None:
        out["V0"] = out["V0"][k, k]
    out["alphahat0"] = out["alphahat0"][k]
    if out.get("decomp") is not None:       # DsgeSmoother.m: decomp(:,k,:,:): the shocks of the measurement errors stay
        out["decomp"] = out["decomp"][:, k, :, :]
    return out


# --------------------------------------------------------------------------------- parameter sets
def prior_mode(prior) -> np.ndarray:
    """Mode of each prior of a ``pydyn.priors.Prior`` (Dynare's ``bayestopt_.p5``, port of
    ``compute_prior_mode.m`` as called by ``set_prior.m``). NaN for a uniform prior, as in Dynare."""
    out = np.full(len(prior), np.nan)
    eps = np.finfo(float).eps
    for i, sh in enumerate(prior.shape):
        a, b, lo, hi = prior.p6[i], prior.p7[i], prior.p3[i], prior.p4[i]
        if sh == 1:
            if a > 1 and b > 1:
                m = (a - 1) / (a + b - 2)
            elif a < 1 and b < 1:
                m = 0.0                                    # two modes, 0 and 1: Dynare keeps the first
            elif (a < 1 and b > 1 - eps) or (abs(a - 1) < 2 * eps and b > 1):
                m = 0.0
            elif (a > 1 and b < 1 + eps) or (abs(a - 1) < 2 * eps and b < 1):
                m = 1.0
            else:
                m = 0.5
            out[i] = m * (hi - lo) + lo
        elif sh == 2:
            out[i] = (0.0 if a < 1 else (a - 1) * b) + lo
        elif sh == 3:
            out[i] = prior.p1[i]
        elif sh == 4:
            out[i] = 1 / np.sqrt((b + 1) / a) + lo
        elif sh == 6:
            out[i] = a / (b + 2) + lo
        elif sh == 8:
            out[i] = (0.0 if a <= 1 else b * ((a - 1) / a) ** (1 / a)) + lo
    return out


def parameter_vector(estimation, parameter_set, mode=None, mcmc=None) -> np.ndarray:
    """The estimated-parameter vector Dynare's ``evaluate_smoother`` uses for ``parameter_set``.

    ``posterior_mode`` / ``mle_mode``: ``mode`` (a ``ModeResult`` or a vector), else the attribute
    ``estimation.posterior_mode`` / ``estimation.mle_mode`` if the caller stored one there;
    ``posterior_mean`` / ``posterior_median``: from ``mcmc`` (an ``MCMCResult``: mean / median of
    the draws kept after ``mh_drop``, or a vector), else ``estimation.posterior_mean`` /
    ``estimation.posterior_median``; ``prior_mean`` and ``prior_mode`` from the priors.
    """
    est = estimation
    if est is None:
        raise SmootherError(f"parameter_set={parameter_set!r} needs estimation=<pydyn.Estimation> "
                            "(or pass the vector with theta=...)")

    def as_vector(x, what):
        if x is None:
            x = getattr(est, parameter_set, None)
        if x is None:
            raise SmootherError(f"parameter_set={parameter_set!r}: pass {what}, or store the vector as "
                                f"estimation.{parameter_set}")
        return np.asarray(getattr(x, "x", x), float)

    bayes = bool(est.prior.is_bayesian)
    if parameter_set in ("posterior_mode", "mle_mode"):
        if (parameter_set == "mle_mode") == bayes:
            raise SmootherError(f"parameter_set={parameter_set!r} does not fit "
                                f"{'a Bayesian' if bayes else 'a maximum-likelihood'} estimation")
        return as_vector(mode, "mode=estimation.mode() (a ModeResult) or mode=<vector>")
    if parameter_set in ("posterior_mean", "posterior_median"):
        if not bayes:
            raise SmootherError(f"parameter_set={parameter_set!r} needs priors")
        if mcmc is not None and hasattr(mcmc, "kept"):
            kept = mcmc.kept()
            return kept.mean(axis=0) if parameter_set == "posterior_mean" else np.median(kept, axis=0)
        return as_vector(mcmc, "mcmc=estimation.sample(...) (an MCMCResult) or mcmc=<vector>")
    if parameter_set in ("prior_mean", "prior_mode"):
        if not bayes:
            raise SmootherError(f"parameter_set={parameter_set!r} needs priors")
        x = np.array(est.prior.p1, float) if parameter_set == "prior_mean" else prior_mode(est.prior)
        if not np.all(np.isfinite(x)):
            bad = [n for n, v in zip(est.names, x) if not np.isfinite(v)]
            raise SmootherError(f"parameter_set={parameter_set!r} is not defined for {bad} (Dynare's "
                                "mode of a uniform prior is NaN and its smoother then fails too)")
        return x
    raise ValueError(f"unknown parameter_set {parameter_set!r}")


def _check_skewed_options(model, opts):
    """dynare_estimation_init.m's checks of skewed shocks against ``kalman_algo``."""
    from .declared import is_skew
    from .skewed_kalman import check_options, SkewedFilterError
    try:
        check_options(lambda k: opts.get(k), len(getattr(model, "Skew_e", ())) > 0, any(is_skew(e) for e in model.estimated_entries()))
    except SkewedFilterError as exc:
        err = SmootherError(str(exc))
        err.matlab_message = str(exc)
        raise err from None


def _calibrated_csn(model, Q, replicate):
    """The distribution of the shocks at the calibration.  calib_smoother in Dynare takes ``M_.csn`` as an earlier command left it and
    stops without one (bug skew-calib-smoother-stale); ``model._csn``, of a run of a .mod file, is that field."""
    from .skew_normal import CSNError, update_specification
    try:
        csn = update_specification(Q, model.Skew_e)
    except CSNError:
        if not replicate or not hasattr(model, "_csn"):
            raise
        csn = None
    if not hasattr(model, "_csn"):
        return csn
    old = model._csn
    if old is not None and csn is not None and all(map(np.array_equal, old, csn)):
        return csn
    if not dynare_bug("skew-calib-smoother-stale", replicate, model):
        return csn
    if old is None:
        err = SmootherError("M_.csn does not exist: calib_smoother with kalman_algo=5 needs an estimation or a stoch_simul with periods "
                            "before it (Dynare 7.2 stops too)")
        err.matlab_message = "structure has no member 'csn'"
        raise err
    return old


def _smooth_skewed(model, opts, estimation, theta, sol, G, Hs, Q, Hme, Yd, mf, ys, params, loglinear, names, lik_init, qz,
                   init_states=False):
    """``DsgeSmoother.m`` with ``kalman_algo = 5``: the pruned skewed smoother (:func:`pydyn.skewed_kalman.kalman_smoother`) in
    decision-rule order, mapped back.  Dynare computes neither updated variables (NaN) nor forecasts.  Missing observations: see
    :func:`pydyn.skewed_kalman.kalman_smoother`."""
    from . import reflapack as _rl
    from . import skewed_kalman as _sk
    from .kalman import (KalmanSteadyStateError, LyapunovError, kalman_steady_state, lyapunov_solver, unit_root_initial_covariance)
    from .skew_normal import CSNError, update_specification
    n, replicate = len(names), bool(opts["replicate_dynare_bugs"])
    ov = np.asarray(sol.order_var, int)
    inv = np.empty(n, int)
    inv[ov] = np.arange(n)
    T, R, z = G[np.ix_(ov, ov)], Hs[ov], inv[mf]
    lo = {"lyapunov_fp": _flag(opts["lyapunov_fp"]), "lyapunov_db": _flag(opts["lyapunov_db"]), "lyapunov_srs": _flag(opts["lyapunov_srs"]),
          "lyapunov_fixed_point_tol": float(opts["lyapunov_fixed_point_tol"]), "lyapunov_doubling_tol": float(opts["lyapunov_doubling_tol"]),
          "qz_criterium": qz, "lyapunov_complex_threshold": float(opts["lyapunov_complex_threshold"])}
    try:
        if theta is not None:                          # set_all_parameters.m
            csn = update_specification(Q, estimation.skewness(theta))
        else:
            csn = _calibrated_csn(model, Q, replicate)
        QQ = _rl.mtimes(_rl.mtimes(R, Q), R.T) if _rl.exact() else R @ Q @ R.T
        if lik_init == 1:
            P = lyapunov_solver(model, T, R, Q, lo)
        elif lik_init == 2:
            P = float(opts["Harvey_scale_factor"]) * np.eye(n)
        elif lik_init == 4:
            P = kalman_steady_state(T, QQ, z, Hme)
        else:
            P = unit_root_initial_covariance(T, R, Q, float(opts["Harvey_scale_factor"]), lambda Tt, Rt, Qt: lyapunov_solver(model, Tt, Rt, Qt, lo),
                                             smoother=True)
        # set_Kalman_smoother_starting_values.m: the estimated initial states, else a filter_initial_state block
        a = (estimation._init_state_deviation(np.asarray(theta, float), ys) if init_states
             else _initial_state(model, names, sol.state_var, ys, params, loglinear))
        a = np.zeros(n) if a is None else np.asarray(a, float)[ov]
        o = _sk.filter_options(opts["skewed_kalman"])
        o.pop("transform")
        P, predicted = _sk.first_prediction(lik_init, P, T, QQ, z, Hme, float(opts["Harvey_scale_factor"]), replicate, model, smoother=True)
        alphahat, _, etahat, alphahat0 = _sk.kalman_smoother(Yd, a, P, T, R, z, csn, Hme, kalman_tol=float(opts["kalman_tol"]),
                                                             rng=getattr(model, "_dynare_stream", None),
                                                             replicate=replicate, Q=Q if predicted else None, **o)
    except (CSNError, LyapunovError, KalmanSteadyStateError, _sk.SkewedFilterError) as exc:
        err = SmootherError(str(exc))
        err.matlab_message = str(exc)
        raise err from None
    smpl = Yd.shape[1]
    return dict(alphahat=alphahat[inv].T, etahat=etahat.T, alphahat0=alphahat0[inv], updated=np.full((smpl, n), np.nan),
                aK=np.full((1, n, smpl + 1), np.nan), P=None, PK=None, V=None, V0=None, d=0)


def _calibration(estimation, theta):
    """Structural parameters, shock covariance and measurement-error covariance at ``theta``,
    through the public interface of ``Estimation``; nothing is written to the model."""
    theta = np.asarray(theta, float).ravel()
    if theta.shape != (len(estimation.names),):
        raise SmootherError(f"theta has {theta.size} entries for the {len(estimation.names)} estimated "
                            f"parameters {estimation.names}")
    if hasattr(estimation, "calibration"):
        c = estimation.calibration(theta)
        params, Q, H = c["params"], c["Sigma_e"], c["H"]
    else:
        params = estimation.model_params(theta)
        Q, H = estimation.covariances(theta)
    return np.array(params, float), np.array(Q, float), np.array(H, float), theta


def _statements(model, kind):
    return [st for st in getattr(model, "statements", []) if st.get("statementName") == kind]


def _trend_coefficients(model, varobs, params):
    """Slopes of the ``observation_trends`` block in ``varobs`` order (``compute_trend_coefficients.m``)."""
    coeff = np.zeros(len(varobs))
    table = model.declared.trends
    unknown = [v for v in table or () if v not in varobs]
    if unknown:
        raise SmootherError(f"observation_trends on non-observed variable(s) {unknown}")
    for v, expr in (table or {}).items():
        coeff[varobs.index(v)] = float(model.eval_expr(expr, {"params": params}))
    return coeff, table is not None


def _initial_state_entries(model, names, state_var):
    """``[(position, entry)]`` of the state variables that the ``filter_initial_state`` block names (``position``: declaration order; a lagged
    variable is its auxiliary variable); the others are left out, as in Dynare."""
    states, out = set(int(k) for k in state_var), []
    for d in model.declared.initial_state or ():
        lag = int(d.get("lag", 0))
        if lag != 0:
            # the preprocessor stores a lagged variable under its auxiliary variable (M_.filter_initial_state{aux, ...}): the
            # endogenous-lag auxiliary variable of this variable and lag, a state of the augmented model
            j = names.index(d["var"]) + 1
            aux = [a for a in model.raw.get("aux_vars", []) if a.get("type") == 1 and int(a.get("orig_index", -1)) == j
                   and int(a.get("orig_lead_lag", 0)) == lag]
            if not aux:
                raise NotImplementedError(f"filter_initial_state: {d['var']}({lag}) has no auxiliary variable")
            i = int(aux[0]["endo_index"]) - 1
        else:
            i = names.index(d["var"])
        if i in states:
            out.append((i, d))
    return out


def _initial_state(model, names, state_var, ys, params, loglinear):
    """Deviation of the period-0 state set by a ``filter_initial_state`` block (zero elsewhere);
    ``None`` without a block. Only state variables are used, as in Dynare."""
    if model.declared.initial_state is None:
        return None
    a = np.zeros(len(names))
    for i, d in _initial_state_entries(model, names, state_var):
        from . import reflapack as _rl
        if _rl.exact() and not (loglinear and not ys[i] > 0):      # Octave: eval of the expression, log of the C library (scalars)
            val = float(model.eval_expr(str(d["value"]).rstrip(";"), {"params": params}, libm=True))
            a[i] = (math.log(val) if val > 0 else np.log(val)) - math.log(float(ys[i])) if loglinear else val - ys[i]
        else:
            val = float(model.eval_expr(str(d["value"]).rstrip(";"), {"params": params}))
            a[i] = np.log(val) - np.log(ys[i]) if loglinear else val - ys[i]
    return a


_FROM_ESTIMATION = ("datafile", "first_obs", "nobs", "prefilter", "loglinear", "logdata", "presample", "lik_init",
                    "diffuse_filter", "kalman_algo", "kalman_tol", "diffuse_kalman_tol", "Harvey_scale_factor",
                    "heteroskedastic_filter", "lyapunov_fp", "lyapunov_fixed_point_tol", "lyapunov_complex_threshold",
                    "lyapunov_db", "lyapunov_doubling_tol", "lyapunov_srs", "skewed_kalman")


# --------------------------------------------------------------------------------- public: smoother
@_scoped
def smooth(model, data=None, sol=None, estimation=None, theta=None, mode=None, mcmc=None, _reuse=None, _no_init_states=False, _loaded=None,
           _occbin_initial_state=None,
           **options) -> SmootherResult:
    """Kalman filter and smoother (Dynare's ``calib_smoother`` and ``evaluate_smoother``).

    ``data``: array ``(T, n_obs)`` with columns in ``varobs`` order, dict of series, or a file
    path; when omitted the ``datafile`` option is used (relative to the ``.mod`` file's folder).
    ``sol``: a first-order solution (computed if omitted; calibration only).

    Parameters used. By default the model's current calibration (``parameter_set="calibration"``).
    With ``estimation=`` (a ``pydyn.Estimation`` of the same model):

    * ``theta=vector``: the estimated-parameter vector, ordered as ``estimation.names`` (Dynare's
      ``xparam1``); it is mapped into structural parameters, shock standard deviations,
      measurement-error standard deviations and correlations as Dynare's ``set_all_parameters``;
    * ``parameter_set=`` ``"posterior_mode"`` / ``"mle_mode"`` (with ``mode=estimation.mode()`` or
      a vector), ``"posterior_mean"`` / ``"posterior_median"`` (with ``mcmc=estimation.sample()``
      or a vector), ``"prior_mean"``, ``"prior_mode"``: see ``parameter_vector``.

    The model object is never modified. With ``estimation`` the options that object was built with
    (sample, ``prefilter``, ``loglinear``, ``lik_init``, ...) are the defaults here; the data are
    still read from ``data`` / ``datafile``.

    Options are Dynare's and default to those of the ``estimation`` / ``calib_smoother``
    statements of the ``.mod`` file, in file order; keyword arguments take precedence:
    ``datafile, first_obs, nobs, prefilter, loglinear, logdata, diffuse_filter, lik_init (1 to 5),
    Harvey_scale_factor, kalman_algo (0-4), filtered_vars, filter_step_ahead, filter_covariance,
    smoothed_state_uncertainty, kalman_tol, diffuse_kalman_tol, varobs``. ``presample`` is
    accepted and has no effect on the smoother (as in Dynare).

    Blocks of the ``.mod`` file. ``observation_trends``: the linear trends are removed from the data
    (demeaned over the sample under ``prefilter``) and returned in ``Trend`` / ``TrendCoeffs``;
    smoothed, updated and filtered *observed* variables include them (k-step-ahead forecasts with
    the trend moved k periods ahead), as in Dynare. ``filter_initial_state``: the filter starts
    from the given state (stationary initialisations only).

    ``replicate_dynare_bugs`` (default False):

    * multivariate diffuse smoother (``kalman_algo=3``) when a period inside the diffuse phase has
      no observation at all or a zero ``F_inf``: Dynare 7.2 then drops terms of the backward
      recursion; its output breaks the transition equation and differs from its own univariate
      smoother. With False the textbook recursion is used (equal to Dynare's ``kalman_algo=4``);
      True reproduces Dynare's ``kalman_algo=3`` output;
    * ``filter_initial_state``: Dynare centres the smoothed period-0 state on ``T a`` instead of
      the prescribed state ``a`` (``Init_State`` only; later periods are unaffected). True
      reproduces that.
    """
    from . import options as _opt
    given = (data, sol, estimation, theta, mode, mcmc)
    user = dict(options)
    occ = user.pop("occbin", None)            # OccBin options of the run (pydyn.dynare passes them); None: the linear smoother
    if occ is None:
        _opt.refuse_occbin(model, "The smoother")
    elif not getattr(model, "occbin_constraints", None):
        occ = None
    from .perturbation import first_order

    first_option = None if _reuse is None else _reuse.options_first_obs       # options_.first_obs: the data command does not change it
    if estimation is not None:
        if list(estimation.model.endo_names) != list(model.endo_names):
            raise SmootherError("estimation= was built for another model")
        if "first_obs" not in user:
            first_option = getattr(estimation, "options_first_obs", None)
        eo = estimation.options
        for k in _FROM_ESTIMATION:
            if k in eo and k not in user and eo[k] is not None:
                user[k] = eo[k]
        # the sample is the one the estimation used (its options hold nobs=None under the data command, and the nobs an earlier
        # estimation left in options_ is not that of this data set)
        if data is None and not {"first_obs", "nobs", "datafile"} & set(options):
            user["nobs"] = estimation.nobs
    opts = _resolve_options(model, user)
    varobs = list(opts["varobs"] or model.varobs)
    if not varobs:
        raise SmootherError("no observed variables: declare varobs or pass varobs=[...]")
    names = list(model.endo_names)
    n, pp = len(names), len(varobs)
    try:
        mf = np.array([names.index(v) for v in varobs])
    except ValueError as exc:
        raise SmootherError(f"observed variable not in the model: {exc}") from exc

    # ---- parameters (Dynare's set_all_parameters when a vector is used)
    pset = opts["parameter_set"]
    if _reuse is not None:
        sol, Q, Hme, theta, pset = _reuse.solution, _reuse.Sigma_e, _reuse.me_cov, _reuse.theta, _reuse.parameter_set
    else:
        if theta is None and pset != "calibration":
            theta = parameter_vector(estimation, pset, mode=mode, mcmc=mcmc)
        elif theta is not None:
            if estimation is None:
                raise SmootherError("theta= needs estimation=<pydyn.Estimation> to map the vector into the model")
            if "parameter_set" not in options:
                pset = "theta"
        if theta is not None:
            if sol is not None:
                raise TypeError("sol= cannot be combined with a parameter vector")
            if list(varobs) != list(estimation.varobs):
                raise SmootherError("varobs differs from the observed variables of the estimation")
            params, Q, Hme, theta = _calibration(estimation, theta)
            # DsgeSmoother.m's dynare_resolve: options_.qz_criterium as the estimation set it (select_qz_criterium_value.m), or as
            # the caller gives it (prior_posterior_statistics_core.m's opts_local)
            qz_sol = opts["qz_criterium"] if opts["qz_criterium"] is not None else estimation.options.get("qz_criterium")
            sol = first_order(model, params=params, loglinear=False, qz_criterium=qz_sol)     # loglinear is applied below
        else:
            Q = np.array(model.Sigma_e, float)
            try:
                Hme = model.me_H(varobs)
            except ModelError as exc:
                raise SmootherError(str(exc)) from None
            if sol is None:
                qz_sol = opts["qz_criterium"]           # select_qz_criterium_value.m: a unit root needs the diffuse filter or lik_init=2
                if qz_sol is None:
                    qz_sol = 1 - 1e-6 if int(opts["lik_init"]) == 1 and not opts["diffuse_filter"] else 1 + 1e-6
                sol = first_order(model, loglinear=False, qz_criterium=qz_sol)
    opts["parameter_set"] = pset
    params = np.array(getattr(sol, "params", model.params), float)
    ys = np.asarray(sol.ys, float)
    loglinear = bool(opts["loglinear"])
    if loglinear:
        from .perturbation import log_mask, loglinearize, LoglinearError
        try:       # store_smoother_results.m: the auxiliary variables of exogenous leads and lags stay in levels
            const_all, G, Hs = loglinearize(ys, sol.G, sol.H, log_mask(model))
        except LoglinearError as exc:
            raise SmootherError(str(exc)) from None
    else:
        G, Hs = np.array(sol.G, float), np.array(sol.H, float)
        const_all = ys.copy()

    # ---- data (Dynare's makedataset)
    src = data if data is not None else opts["datafile"]
    first_option = opts["first_obs"] if first_option is None else int(first_option)
    if src is None and model.declared.dataset:
        from .dates import apply_data_command      # the data command (data(file=...), data(series=...)) names the file
        apply_data_command(model, opts, Path(model.json_dir).parents[2] if hasattr(model, "json_dir") else None)
        src = opts["datafile"]
    if src is None:
        raise SmootherError("no data: pass data=... or a datafile option")
    xls = {}
    for kind in ("estimation", "calib_smoother"):
        xls.update({k: v for k, v in getattr(model, "options", {}).get(kind, {}).items() if k in ("xls_sheet", "xls_range")})
    if isinstance(src, (str, Path)):
        from .dates import data_xls_options
        xls = data_xls_options(model, src, xls, Path(model.json_dir).parents[2] if hasattr(model, "json_dir") else None)
    key = (repr(src), tuple(varobs), repr(xls)) if _loaded is not None and isinstance(src, (str, Path)) else None
    if key is not None and _loaded.get("key") == key:              # (the draws of a posterior analysis: the same file)
        loaded = _loaded["data"].copy()
    else:
        loaded = load_data(src, varobs, base_dir=Path(model.json_dir).parents[2] if hasattr(model, "json_dir") else None,
                           xls_sheet=xls.get("xls_sheet"), xls_range=xls.get("xls_range"))
        if key is not None:
            _loaded.update(key=key, data=loaded.copy())
    raw = loaded
    if loglinear and not opts["logdata"]:
        with np.errstate(invalid="ignore", divide="ignore"):
            raw = np.log(raw)
    first = opts["first_obs"]
    nobs = opts["nobs"] if opts["nobs"] is not None else raw.shape[0] - first + 1
    if first < 1 or nobs < 1 or first - 1 + nobs > raw.shape[0]:
        raise SmootherError(f"first_obs={first}, nobs={nobs} do not fit the {raw.shape[0]} observations in the data")
    obs = raw[first - 1:first - 1 + nobs]
    obs_const = const_all[mf].copy()
    prefilter = int(opts["prefilter"]) == 1
    if prefilter:
        if np.any(np.abs(obs_const) > 1e-9):
            raise SmootherError("prefilter=1 is inconsistent with observed variables that have a "
                                "non-zero steady state (same check as Dynare)")
        from .estimation import nanmean0
        obs_const = nanmean0(obs)
    trend_coeff, with_trend = _trend_coefficients(model, varobs, params)
    trend = np.outer(np.arange(first_option, first_option + nobs), trend_coeff)       # (T, n_obs)
    if prefilter:
        trend = trend - trend.mean(axis=0)
    Yd = (obs - obs_const - trend).T                  # (n_obs, T), deviations
    smpl = Yd.shape[1]
    seen, all_ = ~np.isnan(Yd), np.arange(Yd.shape[0])
    di_list = [all_ if full else np.where(seen[:, t])[0] for t, full in enumerate(seen.all(axis=0).tolist())]

    def time_varying_q():
        from . import heteroskedastic
        from .dates import data_start_date
        fd = None
        if isinstance(opts["datafile"], str):
            s0 = data_start_date(opts["datafile"], model.json_dir.parents[2], (xls.get("xls_sheet"), xls.get("xls_range")))
            fd = None if s0 is None else s0 + (first - 1)
        return heteroskedastic.qvec(Q, *heteroskedastic.q_arrays(model, smpl, first_option, fd))

    occbin_result = None
    if occ is not None:
        # occbin.DSGE_smoother runs DsgeSmoother.m without the constraints first (not for the draws of a chain): it stops with a
        # singular F, and gives oo_.occbin.linear_smoother.decomp
        linear = None
        if _loaded is None and _occbin_initial_state is None and not occ.get("smoother.inversion_filter") and occ.get("smoother.linear_smoother", True) \
                and not (theta is not None and getattr(estimation, "obc_filter", None) in ("enkf", "particle")):
            linear = _occbins_linear_pass(model, given, _reuse, user, opts)
        occbin_result = _smooth_occbin(model, opts, occ, Q, Hme, Yd, di_list, mf, varobs, names, ys, params, loglinear, obs_const,
                              trend, trend_coeff, with_trend, sol, loaded, first, pset, theta, estimation,
                              time_varying_q() if opts["heteroskedastic_filter"] else None, _occbin_initial_state,
                              first_date=_data_date(src, model, xls, first),
                              given=estimation is None and _loaded is None)
        if linear is not None and occbin_result.occbin.dr:
            occbin_result.occbin.dr["lin_decomp"] = linear.FilteredVariablesShockDecomposition
        # occbin.DSGE_smoother runs DsgeSmoother.m without the constraints first (oo_.occbin.linear_smoother).  occbin_smoother has its values from
        # a smoother over all variables; where the reduced one can differ, the smoother below replaces those of the rebuilt variables.
        if not opts["smoother_redux"] or occbin_result.occbin_ivf or _occbin_initial_state is not None or not (
                opts["heteroskedastic_filter"] or opts["diffuse_filter"] or int(opts["lik_init"]) != 1 or model.declared.initial_state is not None
                or not seen.any(axis=0).all()):
            return occbin_result
        opts = dict(opts, use_univariate_smoother_if_singularity_is_detected=True)       # as occbin_smoother's own linear pass

    # ---- state space
    Z = np.zeros((pp, n))
    Z[np.arange(pp), mf] = 1.0
    kalman_algo = int(opts["kalman_algo"])
    lik_init = int(opts["lik_init"])
    _check_skewed_options(model, opts)
    if opts["diffuse_filter"] or kalman_algo in (3, 4):
        if lik_init == 2:
            raise SmootherError("options diffuse_filter, lik_init and/or kalman_algo have contradictory settings")
        lik_init = 3
    qz = opts["qz_criterium"]
    if qz is not None:                                # select_qz_criterium_value.m
        if lik_init == 1 and qz > 1 - np.finfo(float).eps and "qz_criterium" not in options:
            raise SmootherError("dynare_estimation_init: option qz_criterium is too large for estimating/smoothing a stationary "
                                "model. If your model contains unit roots, use option diffuse_filter")
        if lik_init != 1 and qz <= 1:
            qz = None
    algo4_asked = False
    skewed_out = None
    if kalman_algo == 5 and lik_init == 3:
        from .skewed_kalman import warn_ignored
        warn_ignored(model, "calib_smoother with diffuse_filter")
    if kalman_algo == 5 and lik_init != 3:            # (with lik_init = 3 DsgeSmoother.m runs the Gaussian diffuse smoother)
        Pstar = Pinf = None
        skewed_out = _smooth_skewed(model, opts, estimation, theta, sol, G, Hs, Q, Hme, Yd, mf, ys, params, loglinear, names, lik_init,
                      qz if qz is not None else (1 - 1e-6 if lik_init == 1 else 1 + 1e-6),
                      init_states=bool(estimation is not None and theta is not None and getattr(estimation, "_groups", {}).get("i")
                                       and not _no_init_states))
    elif lik_init == 1:
        qz = 1 - 1e-6 if qz is None else qz
        kalman_algo = 2 if kalman_algo == 2 else 1
        # DsgeSmoother.m: lyapunov_solver.m (fixed point with the persistent warm start of the run, doubling, square-root
        # solver, else lyapunov_symm.m's Schur method, which projects unit roots out and does not raise; Octave's operations
        # in Octave mode)
        from .kalman import lyapunov_solver, LyapunovError
        lo = {"lyapunov_fp": _flag(opts["lyapunov_fp"]), "lyapunov_db": _flag(opts["lyapunov_db"]),
              "lyapunov_srs": _flag(opts["lyapunov_srs"]), "lyapunov_fixed_point_tol": float(opts["lyapunov_fixed_point_tol"]),
              "lyapunov_doubling_tol": float(opts["lyapunov_doubling_tol"]), "qz_criterium": qz,
              "lyapunov_complex_threshold": float(opts["lyapunov_complex_threshold"])}
        from . import reflapack as _rl
        ov_ = np.asarray(getattr(sol, "order_var", ()), int)
        try:
            if _rl.exact() and ov_.size == n:
                # DsgeSmoother.m solves it in Dynare's (decision-rule) order; the rounding depends on the order
                Pstar = np.zeros((n, n))
                Pstar[np.ix_(ov_, ov_)] = lyapunov_solver(model, G[np.ix_(ov_, ov_)], Hs[ov_], Q, lo)
            else:
                Pstar = lyapunov_solver(model, G, Hs, Q, lo)
        except LyapunovError as exc:
            raise SmootherError(str(exc)) from None
        except np.linalg.LinAlgError:
            # lyapunov_symm.m projects out the roots of modulus above 2 - qz_criterium only; with qz_criterium = 1 - 1e-6 (the
            # default) a unit root stays in and Octave's \ of the singular system returns Inf/NaN with a warning (the likelihood is
            # then not finite); numpy's solve raises instead
            raise SmootherError("the model has a unit root and qz_criterium=%g does not project it out of lyapunov_symm's "
                                "stationary solve (Dynare solves a singular system there): use diffuse_filter=True or "
                                "qz_criterium=1+1e-6" % qz) from None
        Pinf = None
    elif lik_init == 2:                               # Dynare's "old" diffuse filter: a large variance
        kalman_algo = 2 if kalman_algo == 2 else 1
        Pstar, Pinf = float(opts["Harvey_scale_factor"]) * np.eye(n), None
    elif lik_init == 3:
        qz = 1 + 1e-6 if qz is None else qz
        algo4_asked = kalman_algo == 4                 # DsgeSmoother expands the state vector at this point (see recompute_P below)
        kalman_algo = 4 if kalman_algo == 4 else 3
        # Dynare's DsgeSmoother calls compute_Pinf_Pstar with T, R and the observed positions in decision-rule order; the routine
        # (which zeroes the diffuse directions that no observation loads on, with an indexing that depends on the ordering) does
        # not give the same Pinf in another order, so it is called in that order and mapped back to declaration order
        ov = np.asarray(getattr(sol, "order_var", np.arange(n)), int)
        if ov.size == n:
            pos = np.empty(n, int)
            pos[ov] = np.arange(n)
            Pstar_dr, Pinf_dr = compute_Pinf_Pstar(pos[mf], G[np.ix_(ov, ov)], Hs[ov], Q, qz)
            Pstar, Pinf = np.zeros((n, n)), np.zeros((n, n))
            Pstar[np.ix_(ov, ov)], Pinf[np.ix_(ov, ov)] = Pstar_dr, Pinf_dr
        else:
            Pstar, Pinf = compute_Pinf_Pstar(mf, G, Hs, Q, qz)
    elif lik_init == 4:                               # DsgeSmoother.m: the Riccati equation's solution (kalman_steady_state MEX)
        from .kalman import kalman_steady_state, KalmanSteadyStateError
        kalman_algo = 2 if kalman_algo == 2 else 1
        try:
            Pstar = kalman_steady_state(G, Hs @ Q @ Hs.T, mf, Hme)
        except KalmanSteadyStateError as exc:
            raise SmootherError(str(exc)) from None
        Pinf = None
    elif lik_init == 5:                               # DsgeSmoother.m: the old diffuse filter on the unit-root states only
        from .kalman import unit_root_initial_covariance, lyapunov_solver, LyapunovError
        kalman_algo = 2 if kalman_algo == 2 else 1
        lo = {"lyapunov_fp": _flag(opts["lyapunov_fp"]), "lyapunov_db": _flag(opts["lyapunov_db"]),
              "lyapunov_srs": _flag(opts["lyapunov_srs"]), "lyapunov_fixed_point_tol": float(opts["lyapunov_fixed_point_tol"]),
              "lyapunov_doubling_tol": float(opts["lyapunov_doubling_tol"]),
              "qz_criterium": 1 + 1e-6 if qz is None else qz, "lyapunov_complex_threshold": float(opts["lyapunov_complex_threshold"])}
        try:
            Pstar = unit_root_initial_covariance(G, Hs, Q, float(opts["Harvey_scale_factor"]),
                                                 lambda Tt, Rt, Qt: lyapunov_solver(model, Tt, Rt, Qt, lo), smoother=True)
        except LyapunovError as exc:
            raise SmootherError(str(exc)) from None
        Pinf = None
    else:
        raise SmootherError("DsgeSmoother:: Unknown initialization approach for the Kalman filter!")
    compat = bool(opts["replicate_dynare_bugs"])
    a_init = _initial_state(model, names, sol.state_var, ys, params, loglinear)
    a_pred = a_zero = None
    known_start = lik_init == 2 and float(opts["Harvey_scale_factor"]) == 0
    if a_init is not None and np.any(a_init) and not known_start and skewed_out is None:
        a_pred = G @ a_init
        a_zero = a_pred if dynare_bug("filter-initial-state", compat) else a_init
    P0_init = P0_smooth = None
    if lik_init == 4 and skewed_out is None:
        from .kalman import smoothed_start
        P0_smooth = smoothed_start(Pstar, G, mf, Hme, compat, model)
    # the reduced smoother takes Pstar for the covariance of period 0 when it rebuilds the variables that depend on the lagged states
    rebuilt = opts["smoother_redux"] and (lik_init in (2, 5) or lik_init == 4 and P0_smooth is None)
    if rebuilt:
        Pstar = _redux_initial_covariance(model, Pstar, G, Hs, Q, mf)
    if known_start:
        # DsgeSmoother.m: a_initial = [a_0, T a_0], Pstar = cat(3, 0, R Q R'): the period-0 state is known
        q1 = time_varying_q()[:, :, 0] if opts["heteroskedastic_filter"] else Q
        Pstar, P0_init = Hs @ q1 @ Hs.T, np.zeros((n, n))
        a_zero = np.zeros(n) if a_init is None else a_init
        a_pred = G @ a_zero
    if (estimation is not None and theta is not None and getattr(estimation, "_groups", {}).get("i") and not _no_init_states
            and skewed_out is None):
        # DsgeSmoother.m, estimated initial states (lik_init = 2, Harvey_scale_factor = 0): the period-0 state is the draw's initial
        # state with no uncertainty (P0 = 0), a_initial = [a_0, T a_0] and Pstar = cat(3, 0, R Q R')
        if lik_init != 2 or float(opts["Harvey_scale_factor"]) != 0 or kalman_algo not in (1, 2):
            raise NotImplementedError("estimated initial states need lik_init=2, Harvey_scale_factor=0 and kalman_algo 0, 1 or 2")
        if opts["heteroskedastic_filter"] or Pinf is not None:
            raise NotImplementedError("estimated initial states with heteroskedastic_filter or a diffuse filter")
        a_init = estimation._init_state_deviation(np.asarray(theta, float), ys)
        a_pred, a_zero = G @ a_init, a_init
        Pstar, P0_init = Hs @ Q @ Hs.T, np.zeros((n, n))
    P0_smooth = P0_smooth if P0_init is None else P0_init            # the covariance of period 0; None: Pstar
    nk = max(opts["filter_step_ahead"]) if opts["filter_step_ahead"] else 1
    want_V, want_PK = bool(opts["smoothed_state_uncertainty"]), bool(opts["filter_covariance"])
    want_decomp = bool(opts.get("filter_decomposition", False))
    ktol, dtol = float(opts["kalman_tol"]), float(opts["diffuse_kalman_tol"])

    Qs, change = Q, None
    if opts["heteroskedastic_filter"]:                # time-varying Q (pydyn.heteroskedastic)
        Qs = time_varying_q()
        if P0_init is None:                           # (with a known initial state Pstar has the variances of period 1)
            change = first_period_change(Hs, Q, Qs[:, :, 0])
            if change is not None and rebuilt:
                ov0, iv0, _st = _redux_partition(model, mf)
                rest = np.isin(np.arange(n), ov0[iv0])
                ix0 = np.ix_(rest, rest)
                M = Pstar + change.D
                Mr = valid_first_prediction(Pstar[ix0], FirstPeriod(change.D[ix0], change.new[ix0]), np.ones(rest.sum(), bool))
                if not np.array_equal(Mr, M[ix0]):       # the others follow from the states and the shocks of period 1, as always here
                    M[ix0] = Mr
                    change.valid = _redux_initial_covariance(model, M, G, Hs, Qs[:, :, 0], mf)
    out = skewed_out
    from . import reflapack as _rl
    ov_ = np.asarray(getattr(sol, "order_var", ()), int)
    exact = _rl.exact() and Pinf is None and P0_init is None and np.ndim(Qs) == 2 and not want_decomp and ov_.size == n

    def dynare_order(run, h):
        """Octave mode: Dynare's smoother with Octave's operators, in Dynare's (decision-rule) order, mapped back."""
        ix = np.ix_(ov_, ov_)
        out = run(G[ix], Z[:, ov_], Hs[ov_], Qs, h, Pstar[ix], Yd, di_list, nk, ktol, want_V, want_PK,
                  None if a_pred is None else np.asarray(a_pred, float)[ov_], None if a_zero is None else np.asarray(a_zero, float)[ov_],
                  P0=None if P0_smooth is None else P0_smooth[ix])
        if not isinstance(out, int):
            inv_ = np.empty(n, int)
            inv_[ov_] = np.arange(n)
            for k_ in ("alphahat", "updated"):
                out[k_] = out[k_][:, inv_]
            out["alphahat0"] = out["alphahat0"][inv_]
            out["P"] = out["P"][:, inv_][:, :, inv_]
            out["aK"] = out["aK"][:, inv_, :]
            if out["PK"] is not None:
                out["PK"] = out["PK"][:, inv_][:, :, inv_]
            if out["V"] is not None:
                out["V"] = out["V"][:, inv_][:, :, inv_]
                out["V0"] = out["V0"][np.ix_(inv_, inv_)]
        return out
    if kalman_algo in (1, 3) and exact:
        out = dynare_order(_smoother_stationary_exact, Hme)
    elif kalman_algo in (1, 3):
        out = _smoother_multivariate(G, Z, Hs, Qs, Hme, Pinf, Pstar, Yd, di_list, nk, ktol, dtol,
                                     want_V, want_PK, compat, a_pred, a_zero, want_decomp, P0=P0_smooth, change=change)
    if kalman_algo in (1, 3):
        if isinstance(out, int):
            # DsgeSmoother.m: a singular F in a stationary period (stochastic singularity, 422) stops
            # with an error (print_info) unless use_univariate_smoother_if_singularity_is_detected (or
            # noprint, under which print_info does not stop); otherwise, and for 420/421 in the
            # diffuse phase, switch to the univariate smoother
            if out == 422 and not (opts["use_univariate_smoother_if_singularity_is_detected"] or opts["noprint"]):
                print("DsgeSmoother: Stochastic singularity in stationary period detected. If you are sure the model is correctly "
                      "specified,\nDsgeSmoother: you may want to enable use_univariate_smoother_if_singularity_is_detected to deal "
                      "with pathological draws.")
                from .dynare_errors import get_error_message
                err = SmootherError(get_error_message(422))          # print_info(info, options_.noprint)
                err.matlab_message = str(err)
                raise err
            out = None
            kalman_algo += 1                        # Dynare: switch to the univariate filter
    if out is None:
        if not np.all(np.abs(Hme - np.diag(np.diag(Hme))) < 1e-14):
            def recompute_P(Ta, Ra, Qa):
                # compute_Pinf_Pstar(mf, ST, R1, Q, qz_criterium) on the expanded system, in decision-rule order (the measurement
                # errors, appended last, are static states)
                N = Ta.shape[0]
                ov0 = np.asarray(getattr(sol, "order_var", np.arange(n)), int)
                ov0 = ov0 if ov0.size == n else np.arange(n)
                ov2 = np.concatenate([ov0, np.arange(n, N)])
                pos2 = np.empty(N, int)
                pos2[ov2] = np.arange(N)
                # kalman_algo=4 asked for: the first block of DsgeSmoother.m expands the system and calls compute_Pinf_Pstar with
                # my_mf = find(any(Z)) of the expanded Z = [Z I], i.e. the observed states and the measurement-error states
                # (the indexing of that routine depends on this set); after a switch from kalman_algo=3 (singular F) the
                # second block recomputes it with the original mf
                mf2 = np.where(np.any(np.hstack([Z, np.eye(Z.shape[0])]), axis=0))[0] if algo4_asked else mf
                Pst_dr, Pin_dr = compute_Pinf_Pstar(pos2[mf2], Ta[np.ix_(ov2, ov2)], Ra[ov2], Qa, qz)
                Pst2, Pin2 = np.zeros((N, N)), np.zeros((N, N))
                Pst2[np.ix_(ov2, ov2)], Pin2[np.ix_(ov2, ov2)] = Pst_dr, Pin_dr
                return Pst2, Pin2
            out = _smoother_univariate_augmented(G, Z, Hs, Qs, Hme, Pinf, Pstar, Yd, di_list, nk, ktol, dtol,
                                                 want_V, want_PK, compat, a_pred, a_zero, kalman_algo, recompute_P, want_decomp,
                                                 Q_static=Q, P0=P0_smooth, change=change)
        elif exact:
            out = dynare_order(_smoother_univariate_exact, np.diag(Hme).copy())
        else:
            out = _smoother_univariate(G, Z, Hs, Qs, np.diag(Hme).copy(), Pinf, Pstar, Yd, di_list, nk,
                                       ktol, dtol, want_V, want_PK, compat, a_pred, a_zero, want_decomp, P0=P0_smooth, change=change)
    alphahat, updated, aK = out["alphahat"], out["updated"], out["aK"]
    if out.get("epsilonhat") is not None:             # expanded state vector (correlated measurement errors, univariate)
        eps = np.array(out["epsilonhat"], float)
    else:
        eps = Yd.T - alphahat[:, mf]                  # NaN where the observation is missing

    # ---- Dynare's store_smoother_results
    const = np.tile(const_all, (smpl, 1))
    const[:, mf] = obs_const
    full_trend = np.zeros((smpl, n))
    full_trend[:, mf] = trend
    step = np.zeros(n)
    step[mf] = trend_coeff
    sv, uv = alphahat + const + full_trend, updated + const + full_trend
    fv = aK[0, :, 1:smpl + 1].T + const + full_trend + step
    kstep = kvar = kdec = None
    fsa = opts["filter_step_ahead"]
    if fsa:
        idx = np.array(fsa) - 1
        kstep = aK[idx] + const_all[None, :, None]
        mx = max(fsa)
        for j, k in enumerate(fsa):                   # observed variables: constant and trend of the data
            hi = kstep.shape[2] - (mx - k)
            kstep[j, mf, k:hi] = aK[k - 1][mf, k:hi] + obs_const[:, None] + (trend + k * trend_coeff).T
        if want_PK:
            kvar = out["PK"][idx]
        if want_decomp and out.get("decomp") is not None:
            kdec = out["decomp"][idx]
    res = SmootherResult(
        endo_names=names, exo_names=list(model.exo_names), varobs=varobs,
        SmoothedVariables={v: sv[:, i] for i, v in enumerate(names)},
        UpdatedVariables={v: uv[:, i] for i, v in enumerate(names)},
        FilteredVariables={v: fv[:, i] for i, v in enumerate(names)},
        SmoothedShocks={v: out["etahat"][:, i] for i, v in enumerate(model.exo_names)},
        SmoothedMeasurementErrors=({v: eps[:, i] for i, v in enumerate(varobs)} if np.any(Hme) else {}),
        Constant={v: const[:, i] for i, v in enumerate(names)},
        Init_State={v: out["alphahat0"][i] + const_all[i] for i, v in enumerate(names)},
        Init_State_Vector=out["alphahat0"] + ys,      # Dynare adds the level steady state, also with loglinear
        SteadyState=ys, loglinear=loglinear,
        FilteredVariablesKStepAhead=kstep, FilteredVariablesKStepAheadVariances=kvar,
        FilteredVariablesShockDecomposition=kdec,
        filter_step_ahead=list(fsa),
        Variance=np.moveaxis(out["P"], 0, -1) if want_PK else None,
        State_uncertainty=np.moveaxis(out["V"], 0, -1) if want_V else None,
        Init_State_uncertainty=out["V0"] if want_V else None,
        smoothed=alphahat, updated=updated, aK=aK[np.array(fsa) - 1] if fsa else aK[:1], init_state=out["alphahat0"], shocks=out["etahat"],
        measurement_errors=eps, data=Yd.T, obs_constant=obs_const, me_variance=np.diag(Hme).copy(), G=G, H=Hs, obs_index=mf,
        kalman_algo=kalman_algo, diffuse_periods=out["d"], options=opts,
        Trend={v: full_trend[:, i] for i, v in enumerate(names)}, TrendCoeffs=step,
        parameter_set=pset, theta=None if theta is None else np.array(theta, float), params=params,
        Sigma_e=Q, me_cov=Hme, solution=sol, raw=loaded, first_obs=first, options_first_obs=first_option,
    )
    if opts["smoother_redux"]:
        _apply_redux(model, res, sol, mf, opts, out, None if np.ndim(Qs) == 2 else
                     dict(Q=Qs, Y=Yd, di_list=di_list, P1=Pstar, P0=Pstar if P0_init is None else P0_init, a_pred=a_pred, a_zero=a_zero),
                     Yd, di_list, dict(a0=a_init, a_zero=a_zero, a_pred=a_pred, P1=Pstar, P0=P0_init, known=P0_init is not None))
    if occbin_result is not None:
        ov, _iv, static = _redux_partition(model, mf)
        sm = occbin_result.occbin
        for key, field, new in (("lin_ahat", "linear_updated", res.updated), ("lin_alphahat", "linear_smoothed", res.smoothed)):
            a, b = np.array(sm.dr[key], float), np.array(getattr(sm, field), float)
            a[static], b[:, ov[static]] = new[:, ov[static]].T, new[:, ov[static]]
            sm.dr[key] = a
            setattr(sm, field, b)
        if res.Init_State_uncertainty is not None and sm.dr.get("lin_V0") is not None:
            sm.dr["lin_V0"] = res.Init_State_uncertainty[np.ix_(ov, ov)]
        return occbin_result
    return res


def _occbins_linear_pass(model, given, reuse, user, opts):
    """The linear smoother that occbin.DSGE_smoother runs first, for what OccBin's own smoother does not see: Dynare's stop at a
    stochastic singularity, and filter_decomposition.  None where this smoother cannot be run (OccBin's has its own checks)."""
    from . import options as _opt
    from .dynare_errors import get_error_message
    steps = opts["filter_step_ahead"] or [1]
    decompose = bool(opts.get("filter_decomposition"))
    more = dict(filter_step_ahead=list(range(1, max(steps) + 1)) if decompose else [], filtered_vars=False, filter_covariance=False,
                smoothed_state_uncertainty=False, filter_decomposition=decompose, smoother_redux=False)
    try:
        with _opt.linear_rules(model), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return smooth(model, *given, _reuse=reuse, **{**user, **more})
    except SmootherError as exc:
        if getattr(exc, "matlab_message", None) == get_error_message(422):
            raise
    except (NotImplementedError, ValueError, ArithmeticError, np.linalg.LinAlgError):
        pass
    return None


def _data_date(src, model, xls, first_obs):
    """The date of the first smoothed period of a data file, or None."""
    if not isinstance(src, (str, Path)):
        return None
    from .dates import data_start_date
    base = Path(model.json_dir).parents[2] if hasattr(model, "json_dir") else None
    start = data_start_date(src, base, (xls.get("xls_sheet"), xls.get("xls_range")))
    return None if start is None else start + (first_obs - 1)


def _smooth_occbin(model, opts, occ, Q, Hme, Yd, di_list, mf, varobs, names, ys, params, loglinear, obs_const, trend,
                   trend_coeff, with_trend, sol, loaded, first, pset, theta, estimation, Qvec=None, initial_state=None,
                   first_date=None, given=False):
    """The OccBin smoother (``occbin.DSGE_smoother`` as dynare_estimation_1.m calls it), as a :class:`SmootherResult`; the
    :class:`pydyn.occbin_filter.OccbinSmootherResult` is ``res.occbin``.  ``occ``: the OccBin options (``occbin_filter.occbin_options``)."""
    from . import occbin_filter as _of
    from .kalman import KalmanSteadyStateError, LyapunovError
    from .occbin import Occbin, OccbinError
    why = None
    if loglinear:
        from .occbin_estimation import _LOGLINEAR_REFUSAL as why
    elif with_trend and bool(occ.get("smoother.inversion_filter")):
        why = "observation_trends with the inversion filter"
    elif (opts["filtered_vars"] or opts["filter_step_ahead"]) and bool(occ.get("smoother.inversion_filter")):
        why = "filtered_vars with the inversion filter"
    elif opts["filter_covariance"] and bool(occ.get("smoother.inversion_filter")):
        why = "filter_covariance with the inversion filter"
    elif int(opts["lik_init"]) not in (1, 2, 3, 4, 5):
        why = f"lik_init={int(opts['lik_init'])}"
    elif int(opts["kalman_algo"]) in (3, 4) and not (opts["diffuse_filter"] or int(opts["lik_init"]) == 3):
        why = f"kalman_algo={int(opts['kalman_algo'])} without the diffuse filter"
    elif (opts["diffuse_filter"] or int(opts["lik_init"]) == 3) and bool(occ.get("smoother.inversion_filter")):
        why = "the diffuse filter with the inversion filter"
    if why:
        raise SmootherError(f"the OccBin smoother with {why} is not supported by pydyn" if not loglinear else why)
    # obc_filter='enkf': the ensemble smoother; its result takes the route of the inversion filter's (smoothed states, shocks and
    # initial state; no piecewise-Kalman fields)
    enkf = getattr(estimation, "obc_filter", None) in ("enkf", "particle") and theta is not None       # 'particle' refuses
    ivf = bool(occ.get("smoother.inversion_filter")) or enkf
    lik_init = 3 if opts["diffuse_filter"] else int(opts["lik_init"])
    qz = opts["qz_criterium"]
    qz = (1 - 1e-6 if lik_init == 1 else 1 + 1e-6) if qz is None else qz         # select_qz_criterium_value.m
    try:
        ob = Occbin(model, np.asarray(params, float), qz_criterium=qz)
    except OccbinError as exc:
        raise SmootherError(str(exc)) from None
    Y = Yd
    if ivf:
        # dynare_estimation_1.m: occbin.IVF_posterior gives the smoothed states and innovations; the updated variables are NaN, the
        # system starts at the steady state, and there are no Init_State fields (store_smoother_results is called with 12 arguments)
        try:
            if enkf:
                sm = estimation.occbin_smoother(np.asarray(theta, float))
            elif estimation is not None and len(estimation.data) == Yd.shape[1]:
                sm = estimation.occbin_smoother(np.asarray(theta, float), inversion_filter=True)
            else:       # calib_smoother (dynare_estimation_init.m checks first), and dsge_var, whose smoother has the VAR's initial rows
                mapping = occ.get("likelihood.IVF_shock_observable_mapping")
                mapping = None if mapping is None or np.size(mapping) == 0 else _of.ivf_mapping(model, mapping)
                mapping = _of.ivf_shocks(model, np.diag(np.asarray(Q, float)) != 0, mapping, list(varobs))
                if np.any(np.asarray(Hme) != 0):
                    raise SmootherError("IVF-filter: Measurement errors are not allowed with the inversion filter.")
                data_lev = Yd.T + obs_const[None, :]
                ivf_res = _of.inversion_filter(ob, data_lev, np.asarray(mf, int), mapping, occ,
                                               replicate_dynare_bugs=bool(opts.get("replicate_dynare_bugs", False)), run=model,
                                               check=False, initial_state=_of.period0_state(model, ob.ys, ob.params))
                sm = _of.inversion_filter_smoother(ivf_res, ob.ys, _of.smoothed_shock_columns(model, mapping), ob.n_exo)
        except (OccbinError, NotImplementedError) as exc:
            raise SmootherError(str(exc)) from None
        n = len(names)
        smpl = Yd.shape[1]
        const = np.tile(ys, (smpl, 1))
        const[:, mf] = obs_const
        full_trend, step, eps, me = np.zeros((smpl, n)), np.zeros(n), np.zeros((smpl, len(mf))), {}
        if enkf:                                         # the ensemble ran on the detrended data (observation_trends)
            full_trend[:, mf] = trend
            step[mf] = trend_coeff
            eps = Yd.T - sm.smoothed[:, mf]
            me = {v: eps[:, i] for i, v in enumerate(varobs)} if np.any(Hme) else {}
            left = [k for k in ("filtered_vars", "filter_step_ahead", "filter_covariance", "smoothed_state_uncertainty") if opts.get(k)]
            if left:
                from .dynare_bugs import warn_outer
                warn_outer(f"{', '.join(left)}: the ensemble smoother of obc_filter='enkf' does not give these results; nothing is stored for "
                           "them (OccbinEstimation.smoother(theta) has the means .filtered and the standard deviations .smoothed_std)", UserWarning)
        sv = sm.smoothed + const + full_trend
        nan = np.full((smpl, n), np.nan)
        updated = sm.updated if enkf else nan
        uv = sm.updated + const + full_trend if enkf else nan
        res = SmootherResult(
            endo_names=names, exo_names=list(model.exo_names), varobs=varobs,
            SmoothedVariables={v: sv[:, i] for i, v in enumerate(names)},
            UpdatedVariables={v: uv[:, i] for i, v in enumerate(names)},
            FilteredVariables={}, SmoothedShocks={v: sm.shocks[:, i] for i, v in enumerate(model.exo_names)},
            SmoothedMeasurementErrors=me, Constant={v: const[:, i] for i, v in enumerate(names)},
            Init_State={v: sm.smoothed0[i] + ys[i] for i, v in enumerate(names)} if enkf else {},
            Init_State_Vector=sm.smoothed0 + ys if enkf else None, SteadyState=ys, loglinear=False,
            smoothed=sm.smoothed, updated=updated, init_state=sm.smoothed0, shocks=sm.shocks,
            measurement_errors=eps, data=Yd.T, obs_constant=obs_const, me_variance=np.diag(Hme).copy(),
            G=ob.P, H=ob.Q, obs_index=mf, kalman_algo=1, diffuse_periods=0, options=opts,
            Trend={v: full_trend[:, i] for i, v in enumerate(names)}, TrendCoeffs=step, parameter_set=pset,
            theta=None if theta is None else np.array(theta, float), params=np.asarray(params, float), Sigma_e=Q, me_cov=Hme,
            solution=sol, raw=loaded, first_obs=first)
        res.occbin, res.occbin_model, res.occbin_ivf = sm, ob, True
        return res
    a0 = None
    if initial_state is not None:     # prior_posterior_statistics_core.m's drawn initial state: deviations, declaration order
        a0 = np.asarray(initial_state, float)
    elif estimation is not None and theta is not None and getattr(estimation, "_groups", {}).get("i"):
        # estimate_initial_states_endogenous_prior: the period-0 state is the 'init' entries of theta (DsgeSmoother.m, lik_init = 2)
        a0 = estimation._init_state_deviation(np.asarray(theta, float), ob.ys)
    else:                             # DsgeSmoother.m with OccBin: the filter_initial_state block, the state of period 0 as it is
        a0 = _initial_state(model, names, sol.state_var, ob.ys, ob.params, False)
    try:
        sm = _of.occbin_smoother(ob, Y, Q, Hme, np.asarray(mf, int), occ, di_list, lik_init=lik_init, qz_criterium=qz,
                                 Harvey_scale_factor=float(opts["Harvey_scale_factor"]), kalman_tol=float(opts["kalman_tol"]),
                                 want_V=bool(opts["smoothed_state_uncertainty"]), initial_state=a0, Qvec=Qvec,
                                 nk=max(opts["filter_step_ahead"] or [1]), want_PK=bool(opts["filter_covariance"]),
                                 redux=bool(opts["smoother_redux"]), diffuse_kalman_tol=float(opts["diffuse_kalman_tol"]),
                                 first_date=first_date if first_date is not None else getattr(estimation, "first_date", None),
                                 want_decomp=bool(opts.get("filter_decomposition")) and bool(opts["filter_step_ahead"]),
                                 final=given or (theta is not None and getattr(estimation, "periodic_final", None) is not None
                                                 and np.array_equal(theta, estimation.periodic_final)))
    except (OccbinError, NotImplementedError, KalmanSteadyStateError, LyapunovError) as exc:
        raise SmootherError(str(exc)) from None
    if opts["smoother_redux"]:
        # DsgeSmoother.m: with smoother_redux the reconstruction leaves the static variables of period 0 at zero and the
        # covariances of the restricted state space (observed and predetermined variables) embedded in zeros (Dynare bug
        # smoother-redux-zero-variances: corrected, the covariances of this smoother, which runs on every variable)
        from .perturbation import dr_ordering
        ov, _sv, cnt = dr_ordering(model.lead_lag_incidence)
        inv = np.empty(len(names), int)
        inv[ov] = np.arange(len(names))
        keep = np.zeros(len(names), bool)
        keep[np.union1d(inv[np.asarray(mf, int)], np.arange(cnt["nstatic"], cnt["nstatic"] + cnt["npred"] + cnt["nboth"]))] = True
        msk = keep[:, None] & keep[None, :]
        for k in ("alphahat0", "lin_alphahat0"):
            a_ = np.array(sm.dr[k], float)
            a_[~keep] = 0.0
            sm.dr[k] = a_
        sm.smoothed0 = np.where(keep[inv], sm.smoothed0, 0.0)
        zeros = not keep.all() and any(sm.dr.get(k) is not None for k in ("P", "PK", "V")) and dynare_bug(
            "smoother-redux-zero-variances", opts.get("replicate_dynare_bugs", False), model)
        if zeros and sm.dr.get("P") is not None:
            sm.dr["P"] = sm.dr["P"] * msk[:, :, None]
        if zeros and sm.dr.get("PK") is not None:
            sm.dr["PK"] = sm.dr["PK"] * msk[None, :, :, None]
    if opts["smoothed_state_uncertainty"] and sm.dr.get("V") is not None:
        from .perturbation import dr_ordering
        ov, _sv, cnt = dr_ordering(model.lead_lag_incidence)
        if opts["smoother_redux"] and zeros:
            # DsgeSmoother.m: with smoother_redux the uncertainty is that of the restricted state space (observed and predetermined
            # variables, dr.restrict_var_list) embedded in zeros
            for k in ("V", "V0", "lin_V"):
                sm.dr[k] = sm.dr[k] * msk
            # the linear smoother (status false) is DsgeSmoother's reconstruction: full-state matrices, alphahat0 zero for the
            # static variables, no rows or columns only for those depending on the lagged state beyond the restricted one
            T0 = np.asarray(sm.dr["T0"], float)
            iv = np.flatnonzero(keep)
            static = np.flatnonzero(~keep)
            if static.size:
                C = T0[np.ix_(static, iv)] @ _octave_pinv(T0[np.ix_(iv, iv)])
                ilag = np.any(np.abs(C @ T0[np.ix_(iv, iv)] - T0[np.ix_(static, iv)]).T > 1e-12, axis=0)
                v0 = np.array(sm.dr["lin_V0"], float)
                lag = static[ilag]
                v0[lag, :] = 0.0
                v0[:, lag] = 0.0
                sm.dr["lin_V0"] = v0
        Vd = np.zeros((len(names), len(names), Yd.shape[1]))
        Vd[np.ix_(ov, ov)] = np.moveaxis(sm.dr["V"], 0, -1)
        V0d = np.zeros((len(names), len(names)))
        V0d[np.ix_(ov, ov)] = sm.dr["V0"]
    else:
        Vd = V0d = None
    n = len(names)
    smpl = Yd.shape[1]
    const = np.tile(ys, (smpl, 1))
    const[:, mf] = obs_const
    full_trend = np.zeros((smpl, n))
    full_trend[:, mf] = trend                        # observation_trends: the filter ran on the detrended data
    step = np.zeros(n)
    step[mf] = trend_coeff
    eps = Yd.T - sm.smoothed[:, mf]
    ok = sm.error_flag == 0
    sv, uv = sm.smoothed + const + full_trend, sm.updated + const + full_trend
    # store_smoother_results.m line 205: FilteredVariables = aK(1,:,2:end) + constant (the one-step-ahead forecasts)
    fsa = list(opts["filter_step_ahead"] or [])
    fv = (sm.filtered + const + full_trend + step) if opts["filtered_vars"] or fsa else None
    kstep = kvar = kdec = Pall = None
    if sm.dr.get("aK") is not None and (fsa or opts["filter_covariance"]):
        from .perturbation import dr_ordering
        ov, _sv, _cnt = dr_ordering(model.lead_lag_incidence)
        inv = np.empty(n, int)
        inv[ov] = np.arange(n)
    if fsa:                                                 # store_smoother_results.m, as for the linear smoother above
        aKd = np.asarray(sm.dr["aK"], float)[:, inv, :]
        kstep = aKd[np.array(fsa) - 1] + ys[None, :, None]
        for j, k in enumerate(fsa):
            hi = kstep.shape[2] - (max(fsa) - k)
            kstep[j, mf, k:hi] = aKd[k - 1][mf, k:hi] + obs_const[:, None] + (trend + k * trend_coeff).T
        if sm.dr.get("decomp") is not None:
            kdec = np.asarray(sm.dr["decomp"], float)[np.array(fsa) - 1][:, inv]
    if opts["filter_covariance"] and sm.dr.get("P") is not None:
        Pall = np.asarray(sm.dr["P"], float)[np.ix_(inv, inv)]
        if fsa and sm.dr.get("PK") is not None:
            kvar = np.asarray(sm.dr["PK"], float)[np.ix_(np.array(fsa) - 1, inv, inv, np.arange(smpl + max(fsa)))]
    res = SmootherResult(
        endo_names=names, exo_names=list(model.exo_names), varobs=varobs,
        SmoothedVariables={v: sv[:, i] for i, v in enumerate(names)},
        UpdatedVariables={v: uv[:, i] for i, v in enumerate(names)},
        FilteredVariables=({} if fv is None else {v: fv[:, i] for i, v in enumerate(names)}),
        SmoothedShocks={v: sm.shocks[:, i] for i, v in enumerate(model.exo_names)},
        SmoothedMeasurementErrors=({v: eps[:, i] for i, v in enumerate(varobs)} if np.any(Hme) else {}),
        Constant={v: const[:, i] for i, v in enumerate(names)},
        Init_State={v: sm.smoothed0[i] + ys[i] for i, v in enumerate(names)},
        Init_State_Vector=sm.smoothed0 + ys, SteadyState=ys, loglinear=False,
        State_uncertainty=Vd, Init_State_uncertainty=V0d,
        FilteredVariablesKStepAhead=kstep, FilteredVariablesKStepAheadVariances=kvar, filter_step_ahead=fsa, Variance=Pall,
        FilteredVariablesShockDecomposition=kdec,
        smoothed=sm.smoothed, updated=sm.updated, init_state=sm.smoothed0, shocks=sm.shocks, measurement_errors=eps,
        data=Yd.T, obs_constant=obs_const, me_variance=np.diag(Hme).copy(), G=ob.P, H=ob.Q, obs_index=mf,
        kalman_algo=1, diffuse_periods=0, options=opts,
        Trend={v: full_trend[:, i] for i, v in enumerate(names)}, TrendCoeffs=step,
        parameter_set=pset, theta=None if theta is None else np.array(theta, float), params=np.asarray(params, float),
        Sigma_e=Q, me_cov=Hme, solution=sol, raw=loaded, first_obs=first)
    res.occbin, res.occbin_model = sm, ob
    return res


def _redux_partition(model, mf):
    """``(order_var, restricted, static)``: the decision-rule order, and in that order the positions of the observed and predetermined
    variables (``dr.restrict_var_list``) and of the others."""
    from .perturbation import dr_ordering
    ov, _sv, cnt = dr_ordering(model.lead_lag_incidence)
    n = len(ov)
    inv = np.empty(n, int)
    inv[ov] = np.arange(n)
    iv = np.union1d(inv[np.asarray(mf, int)], np.arange(cnt["nstatic"], cnt["nstatic"] + cnt["npred"] + cnt["nboth"]))
    return ov, iv, np.setdiff1d(np.arange(n), iv)


def _redux_initial_covariance(model, P, G, H, Q, mf):
    """The covariance matrix of the first prediction over all the variables that corresponds to Dynare's smoother_redux with an initial
    covariance that is not the model's (lik_init 2 and 5): the smoother runs on the restricted states and the static variables are
    rebuilt as ``C a(t) + D e(t)`` (``Tstar a(t-1) + Rstar e(t)`` where the current states do not determine them), in period 1 too."""
    ov, iv, static = _redux_partition(model, mf)
    if static.size == 0:
        return P
    Pd, Gd, Hd = P[np.ix_(ov, ov)], G[np.ix_(ov, ov)], H[ov]
    T, R, Tstar, Rstar, Pr = Gd[np.ix_(iv, iv)], Hd[iv], Gd[np.ix_(static, iv)], Hd[static], Pd[np.ix_(iv, iv)]
    C = Tstar @ _octave_pinv(T)
    lag = np.any(np.abs(C @ T - Tstar) > 1e-12, axis=1)
    D = Rstar - C @ R
    Psx = C @ Pr + D @ Q @ R.T
    CRQD = C @ R @ Q @ D.T
    Pss = C @ Pr @ C.T + D @ Q @ D.T + CRQD + CRQD.T
    if lag.any():
        Psx[lag] = Tstar[lag] @ Pr @ T.T + Rstar[lag] @ Q @ R.T
        nl = ~lag
        Pss[np.ix_(lag, nl)] = Psx[lag] @ C[nl].T + Rstar[lag] @ Q @ D[nl].T
        Pss[np.ix_(nl, lag)] = Pss[np.ix_(lag, nl)].T
        Pss[np.ix_(lag, lag)] = Tstar[lag] @ Pr @ Tstar[lag].T + Rstar[lag] @ Q @ Rstar[lag].T
    Pd = Pd.copy()
    Pd[np.ix_(static, iv)], Pd[np.ix_(iv, static)], Pd[np.ix_(static, static)] = Psx, Psx.T, Pss
    out = np.empty_like(Pd)
    out[np.ix_(ov, ov)] = Pd
    return out


def _apply_redux(model, res, sol, mf, opts, out, het, Yd, di_list, start):
    """``options_.smoother_redux`` (``DsgeSmoother.m``, ``missing_DiffuseKalmanSmootherH{1,3}_Z.m``): Dynare then smooths the
    restricted state space (the observed variables and the predetermined ones, ``dr.restrict_var_list``) and rebuilds the other
    ("static") variables from it.  The restricted block is the same as in the smoother over all variables (the static variables
    do not feed back), and so are the static variables that depend on the current state and shocks only (``y = C a + D e``; Dynare's
    own test checks the equality to 1e-12).  What the reconstruction leaves different, and what this function reproduces:

    * the smoothed period-0 state (``Init_State``) is zero for every static variable (only the restricted block is stored);
    * with ``replicate_dynare_bugs`` the variables that depend on the lagged state beyond the restricted one (``ilagged``:
      ``|C T - Tstar| > 1e-12``) get no rows or columns in the covariances (``Variance``, ``State_uncertainty``,
      ``Init_State_uncertainty``, the k-step variances): Dynare bug smoother-redux-zero-variances.

    After a diffuse phase two more things differ, and are reproduced too:

    * in the diffuse periods the updated shocks are not computed, so the updated static variables are ``C a(t|t)`` alone (zero,
      in deviations, for the lagged ones, one period longer);
    * the covariances of the static variables are rebuilt from the restricted block, ``C P C' + D Q D' + ...``, also in the
      periods where the smoother over all variables holds something else.

    With ``heteroskedastic_filter`` (``het``: the shock covariances and what the filter started from) the results are those of the
    smoother over all variables; ``replicate_dynare_bugs`` gives Dynare's (:func:`_redux_first_period_shocks`, Dynare bug
    redux-heteroskedastic).

    ``filter_decomposition`` and a diffuse phase with correlated measurement errors raise an error."""
    ov, iv, static = _redux_partition(model, mf)
    if static.size == 0:
        return                                       # the restricted state space is the whole state vector
    why = None
    correlated = np.any(np.abs(res.me_cov - np.diag(np.diag(res.me_cov))) >= 1e-14)
    replicate = bool(opts.get("replicate_dynare_bugs", False))
    if opts.get("filter_decomposition"):
        why = "filter_decomposition"
    elif res.diffuse_periods and correlated:
        why = "a diffuse phase and correlated measurement errors"
    if why:
        raise SmootherError(f"smoother_redux with {why} and static variables outside the restricted state space is not supported "
                            "(Dynare's reconstruction of that case is not ported)")
    multivariate = res.kalman_algo in (1, 3)
    het_bug = het is not None and (
        multivariate or res.State_uncertainty is not None or res.FilteredVariablesKStepAheadVariances is not None
        or not np.array_equal(het["Q"][:, :, 0], res.Sigma_e)) and dynare_bug("redux-heteroskedastic", replicate, model)
    if het_bug and res.diffuse_periods:
        raise SmootherError("smoother_redux with heteroskedastic_filter, a diffuse phase and replicate_dynare_bugs is not supported "
                            "(Dynare's results there are not ported); without replicate_dynare_bugs it runs")
    if het_bug and not multivariate and correlated:
        raise SmootherError("=: nonconformant arguments: Dynare 7.2 stops with smoother_redux, correlated measurement errors and the "
                            "univariate smoother (DsgeSmoother.m, reconstruction of the updated variables)")
    Gd, Hd = res.G[np.ix_(ov, ov)], res.H[ov]
    T, Tstar = Gd[np.ix_(iv, iv)], Gd[np.ix_(static, iv)]
    C = Tstar @ _octave_pinv(T)
    ilagged = np.any(np.abs(C @ T - Tstar).T > 1e-12, axis=0)
    # Init_State: only the restricted block is stored, the static variables stay at zero (their steady state in the level)
    names = res.endo_names
    gone = ov[static]
    for i in gone:
        res.Init_State[names[i]] = res.Init_State[names[i]] - res.init_state[i]
    res.Init_State_Vector = res.Init_State_Vector.copy()
    res.Init_State_Vector[gone] -= res.init_state[gone]
    res.init_state = res.init_state.copy()
    res.init_state[gone] = 0.0
    # the variables that depend on the lagged state: no rows or columns in the covariances
    lag = ov[static[ilagged]]
    stored = any(getattr(res, k) is not None for k in ("Variance", "State_uncertainty", "Init_State_uncertainty",
                                                       "FilteredVariablesKStepAheadVariances"))
    if lag.size and stored and dynare_bug("smoother-redux-zero-variances", replicate, model):
        for attr in ("Variance", "State_uncertainty"):
            a = getattr(res, attr)
            if a is not None:
                a = a.copy()
                a[lag, :, :] = 0.0
                a[:, lag, :] = 0.0
                setattr(res, attr, a)
        if res.Init_State_uncertainty is not None:
            v0 = res.Init_State_uncertainty.copy()
            v0[lag, :] = 0.0
            v0[:, lag] = 0.0
            res.Init_State_uncertainty = v0
        if res.FilteredVariablesKStepAheadVariances is not None:
            kv = res.FilteredVariablesKStepAheadVariances.copy()
            kv[:, lag, :, :] = 0.0
            kv[:, :, lag, :] = 0.0
            res.FilteredVariablesKStepAheadVariances = kv
    if het_bug:
        _redux_first_period_shocks(res, ov[iv], ov[static[~ilagged]], lag, C[~ilagged], Tstar[ilagged], het, mf, multivariate)
    after = [t for t in range(res.diffuse_periods + 1, len(di_list)) if len(di_list[t]) and not len(di_list[t - 1])]
    _redux_initial_state(res, ov[iv], lag, Tstar[ilagged], start, mf, Yd, di_list, replicate, model, done=het_bug)
    if lag.size and multivariate and after and dynare_bug("redux-updated-after-missing-period", replicate, model):
        _redux_updated_after_missing(res, after, ov[iv], lag, T, Tstar[ilagged], out, mf, Yd, di_list)
    if res.diffuse_periods and het is None:
        _redux_after_diffuse(res, ov[iv], nonlag=ov[static[~ilagged]], lag=lag, C=C[~ilagged], R=Hd[iv], Rstar=Hd[static[~ilagged]])


def _redux_after_diffuse(res, rest, nonlag, lag, C, R, Rstar):
    """The fields of DsgeSmoother.m's reconstruction that differ from the full smoother's after a diffuse phase (positions in
    declaration order; ``C``, ``Rstar``: the rows of the static variables that the current states and shocks determine)."""
    names, d, T = res.endo_names, res.diffuse_periods, res.updated.shape[0]
    new = res.updated.copy()
    new[:d, nonlag] = new[:d, rest] @ C.T
    new[:d + 1, lag] = 0.0
    for i in np.concatenate([nonlag, lag]):
        res.UpdatedVariables[names[i]] = res.UpdatedVariables[names[i]] + (new[:, i] - res.updated[:, i])
    res.updated = new
    D, Q = Rstar - C @ R, res.Sigma_e
    CRQD = C @ R @ Q @ D.T
    DQD, DQR = D @ Q @ D.T + CRQD + CRQD.T, D @ Q @ R.T

    def rebuild(P):                                  # P: (n, n) of one period, restricted block in place
        Prr = P[np.ix_(rest, rest)]
        P[np.ix_(nonlag, nonlag)] = C @ Prr @ C.T + DQD
        P[np.ix_(nonlag, rest)] = C @ Prr + DQR
        P[np.ix_(rest, nonlag)] = P[np.ix_(nonlag, rest)].T

    if res.Variance is not None:
        V = res.Variance.copy()
        for t in range(V.shape[2]):
            rebuild(V[:, :, t])
        res.Variance = V
    if res.FilteredVariablesKStepAheadVariances is not None:
        kv = res.FilteredVariablesKStepAheadVariances.copy()
        for j, k in enumerate(res.filter_step_ahead):
            for t in range(k, T + k):
                rebuild(kv[j, :, :, t])
        res.FilteredVariablesKStepAheadVariances = kv


def _redux_initial_state(res, rest, lag, Tlag, start, mf, Yd, di_list, replicate, model, done):
    """Period 1 of the variables ``Tlag a(0) + ...`` in DsgeSmoother.m's reconstruction (Dynare bug redux-filter-initial-state): the smoothed
    ones start from ``a_zero`` (with filter-initial-state ``T a_0``), the updated ones from ``P(1) T' g`` (``g = Z' F(1)^-1 v(1)``) where
    ``a_0 + P(0) T' g`` is right.  ``start``: ``a0``, ``a_zero``, ``a_pred``, ``P0``, ``P1``.  ``done``: Dynare's numbers are there already."""
    n = res.G.shape[0]
    a0, a_zero, a_pred = (np.zeros(n) if start[k] is None else np.asarray(start[k], float) for k in ("a0", "a_zero", "a_pred"))
    if not lag.size or not len(di_list):
        return
    T_a0 = a_zero if start["known"] else res.G @ a0        # the centre of Dynare's period-0 state
    smoothed, updated = Tlag @ (T_a0 - a0)[rest], np.zeros(lag.size)
    if not res.diffuse_periods:
        updated = -(Tlag @ a0[rest])
        if start["known"]:
            P, a, steps = start["P1"], a_pred, []
            for i in np.asarray(di_list[0], int):
                F = P[mf[i], mf[i]] + res.me_cov[i, i]
                if F > float(res.options["kalman_tol"]):
                    K = P[:, mf[i]]
                    steps.append((i, F, K, Yd[i, 0] - a[mf[i]]))
                    a, P = a + K * steps[-1][3] / F, P - np.outer(K, K) / F
            g = np.zeros(n)
            for i, F, K, v in reversed(steps):
                g = g + np.eye(n)[mf[i]] * (v - K @ g) / F
            updated = updated + Tlag @ ((start["P1"] - start["P0"]) @ (res.G.T @ g))[rest]
    size = 1e-12 * max(1.0, np.abs(a0).max(initial=0.0))
    if max(np.abs(smoothed).max(), np.abs(updated).max()) <= size or not dynare_bug("redux-filter-initial-state", replicate, model) or done:
        return
    res.smoothed, res.updated = res.smoothed.copy(), res.updated.copy()
    for what, levels, change in ((res.smoothed, res.SmoothedVariables, smoothed), (res.updated, res.UpdatedVariables, updated)):
        what[0, lag] += change
        for i, x in zip(lag, change):
            levels[res.endo_names[i]] = levels[res.endo_names[i]].copy()
            levels[res.endo_names[i]][0] += x


def _redux_updated_after_missing(res, periods, rest, lag, T, Tlag, out, mf, Yd, di_list):
    """missing_DiffuseKalmanSmootherH1_Z.m, ``smoother_redux`` (Dynare bug redux-updated-after-missing-period): in the period ``t`` after
    one without observations the state of ``t-1`` given the data up to ``t`` is ``a + P L(t)' g`` where it should be ``a + P T' g``
    (``g = Z' F(t)^-1 v(t)``, ``L = T - T P Z' F^-1 Z``); the updated values of the variables ``Tlag a(t-1) + ...`` take it over."""
    new = res.updated.copy()
    mf = np.asarray(mf, int)
    Z = (mf[:, None] == rest[None, :]).astype(float)
    for t in periods:
        di = np.asarray(di_list[t], int)
        P, P1 = (out["P"][k][np.ix_(rest, rest)] for k in (t, t - 1))
        v = Yd[di, t] - out["aK"][0, mf[di], t]
        iF = np.linalg.inv(Z[di] @ P @ Z[di].T + res.me_cov[np.ix_(di, di)])
        g = Z[di].T @ iF @ v
        new[t, lag] -= Tlag @ P1 @ Z[di].T @ iF @ Z[di] @ P @ T.T @ g
    for i in lag:
        res.UpdatedVariables[res.endo_names[i]] = res.UpdatedVariables[res.endo_names[i]] + (new[:, i] - res.updated[:, i])
    res.updated = new


def _redux_first_period_shocks(res, rest, nonlag, lag, C, Tlag, het, mf, multivariate):
    """DsgeSmoother.m's reconstruction of the static variables with ``smoother_redux`` and ``heteroskedastic_filter``, for
    ``replicate_dynare_bugs`` (Dynare bug redux-heteroskedastic).  ``y = C a + D e`` (``nonlag``) or ``Tlag a(-1) + R e`` (``lag``) with

    * the updated shocks from the shock covariance of the first period (missing_DiffuseKalmanSmootherH1_Z.m; not the univariate one);
    * the joint uncertainty of states and shocks from that covariance in every period, the initial one included;
    * the covariances several steps ahead left at zero;
    * smoothed values and one-step covariances from each period's own covariance, period 1 included (the smoother over all variables
      takes the unconditional covariance there)."""
    Qv, T, Rall = het["Q"], res.G[np.ix_(rest, rest)], res.H
    R, D, Rlag, Q1 = Rall[rest], Rall[nonlag] - C @ Rall[rest], Rall[lag], Qv[:, :, 0]
    names, smpl, m, nx = res.endo_names, res.smoothed.shape[0], len(rest), Rall.shape[1]
    ktol = float(res.options["kalman_tol"])
    Z = (np.asarray(mf, int)[:, None] == rest[None, :]).astype(float)
    P0 = het["P0"][np.ix_(rest, rest)]
    P = het["P1"][np.ix_(rest, rest)]
    a = np.zeros(m) if het["a_pred"] is None else np.asarray(het["a_pred"], float)[rest]
    want_V = res.State_uncertainty is not None
    gs, Ls, Ps, Zs = [], [], [], []                       # Z'F^-1 v, L, P(t), Z'F^-1 Z
    ee, aa = np.zeros((smpl, nx)), np.zeros((smpl + 1, m))         # eehat(t), aahat(t - 1): E(a(t-1) | Y(t))
    a_old = None
    for t in range(smpl):
        di = np.asarray(het["di_list"][t], int)
        ZZ, H = Z[di], res.me_cov[np.ix_(di, di)]
        P = (P + P.T) / 2
        g, W, J = np.zeros(m), np.zeros((m, m)), np.eye(m)             # J: P(t|t) = J P(t)
        if di.size and multivariate:
            iF = np.linalg.inv(ZZ @ P @ ZZ.T + H)
            g, W = ZZ.T @ iF @ (het["Y"][di, t] - ZZ @ a), ZZ.T @ iF @ ZZ
            J = np.eye(m) - P @ W
        elif di.size:
            Pi, ai = P, a
            steps = []
            for i, z in enumerate(ZZ):
                F = z @ Pi @ z + H[i, i]
                if F > ktol:
                    K = Pi @ z
                    v = het["Y"][di[i], t] - z @ ai
                    steps.append((z, F, K, v))
                    ai, Pi = ai + K * v / F, Pi - np.outer(K, K) / F
            for z, F, K, v in reversed(steps):
                Li = np.eye(m) - np.outer(K, z) / F
                g, W = z / F * v + Li.T @ g, np.outer(z, z) / F + Li.T @ W @ Li
                J = J @ Li
        ee[t] = (Q1 if multivariate else Qv[:, :, t]) @ R.T @ g
        if t:
            aa[t] = a_old + Ps[-1] @ (gs[-1] + Ls[-1].T @ g)
        else:
            aa[0] = P @ (T.T @ g)
        a_old = a
        gs.append(g)
        Ls.append(T @ J)
        Ps.append(P)
        Zs.append(W)
        a = T @ (a + P @ g)
        P = T @ J @ P @ T.T + R @ Qv[:, :, t + 1] @ R.T
    old_s, old_u = res.smoothed, res.updated
    new_s, new_u = old_s.copy(), old_u.copy()
    start = np.vstack([np.asarray(res.init_state, float)[rest], old_s[:-1][:, rest]])
    new_s[:, nonlag] = old_s[:, rest] @ C.T + res.shocks @ D.T
    new_u[:, nonlag] = old_u[:, rest] @ C.T + ee @ D.T
    new_s[:, lag] = start @ Tlag.T + res.shocks @ Rlag.T
    new_u[:, lag] = aa[:smpl] @ Tlag.T + ee @ Rlag.T
    for i in np.concatenate([nonlag, lag]):
        res.SmoothedVariables[names[i]] = res.SmoothedVariables[names[i]] + (new_s[:, i] - old_s[:, i])
        res.UpdatedVariables[names[i]] = res.UpdatedVariables[names[i]] + (new_u[:, i] - old_u[:, i])
    res.smoothed, res.updated = new_s, new_u
    rr, nr, nn = np.ix_(rest, rest), np.ix_(nonlag, rest), np.ix_(nonlag, nonlag)
    if res.Variance is not None:
        V = res.Variance.copy()
        for t in range(V.shape[2]):
            Pt, Q = V[:, :, t][rr], Qv[:, :, t]
            CRQD = C @ R @ Q @ D.T
            V[:, :, t][nn] = C @ Pt @ C.T + D @ Q @ D.T + CRQD + CRQD.T
            V[:, :, t][nr] = C @ Pt + D @ Q @ R.T
            V[:, :, t][np.ix_(rest, nonlag)] = V[:, :, t][nr].T
        res.Variance = V
    if want_V:
        M = np.hstack([C, D])
        RQ = R @ Q1

        def static(target, Pt, Nt):
            """``[C D] V [C D]'`` with ``V = p - p*n*p``, ``p = [P R*Q; (R*Q)' Q]``, ``n = [N 0; 0 0]``."""
            left = np.vstack([Pt, RQ.T])
            joint = np.block([[Pt, RQ], [RQ.T, Q1]]) - left @ Nt @ left.T
            target[nn] = M @ joint @ M.T
            target[nr] = (M @ joint)[:, :m]
            target[np.ix_(rest, nonlag)] = target[nr].T
        SU, N = res.State_uncertainty.copy(), np.zeros((m, m))
        for t in range(smpl - 1, -1, -1):
            N = Zs[t] + Ls[t].T @ N @ Ls[t]
            static(SU[:, :, t], Ps[t], N)
        S0 = res.Init_State_uncertainty.copy()
        static(S0, P0, T.T @ N @ T)
        res.State_uncertainty, res.Init_State_uncertainty = SU, S0
    if res.FilteredVariablesKStepAheadVariances is not None:
        kv = np.zeros_like(res.FilteredVariablesKStepAheadVariances)
        ix = np.ix_(range(kv.shape[0]), rest, rest, range(kv.shape[3]))
        kv[ix] = res.FilteredVariablesKStepAheadVariances[ix]
        res.FilteredVariablesKStepAheadVariances = kv


def _octave_pinv(A):
    """Octave's ``pinv``: SVD, singular values below ``max(size) * max(s) * eps`` dropped."""
    U, sv, Vt = np.linalg.svd(A, full_matrices=False)
    tol = max(A.shape) * (sv.max() if sv.size else 0.0) * np.finfo(float).eps
    keep = sv > tol
    return (Vt[keep].T / sv[keep]) @ U[:, keep].T


# --------------------------------------------------------------------------------- public: decompositions
#: options of the decomposition statements that only concern Dynare's figure files and menus
_DECOMP_COSMETIC = {"colormap", "fig_name", "graph_format", "nodisplay", "interactive", "nograph",
                    "shock_decomposition", "plot_shock_decomposition"}
_SMOOTH_ARGS = ("estimation", "theta", "mode", "mcmc", "sol")


def _short(key):
    return key.split(".")[-1]


_DECOMP_PREFIX = {"shock_decomposition": "shock_decomp.", "realtime_shock_decomposition": "shock_decomp.",
                  "plot_shock_decomposition": "plot_shock_decomp.", "initial_condition_decomposition": "initial_condition_decomp."}


def _decomp_statement_options(model, kind, which=None):
    """Options of the statements of one kind with the ``shock_decomp.`` / ``plot_shock_decomp.`` /
    ``initial_condition_decomp.`` prefixes removed. ``which=None`` merges them in file order;
    an integer picks one statement (Dynare resets the plot options before every plot statement).
    Returns ``(options, symbol_list)``."""
    if which is None and getattr(model, "_smoother_live", None) is not None:      # pydyn.dynare: options_ as it stands now
        pre = _DECOMP_PREFIX[kind]
        return {_short(k): v for k, v in model.options.get("estimation", {}).items() if k.startswith(pre)}, []
    sts = _statements(model, kind)
    if which is not None:
        sts = sts[which:][:1] if sts and -len(sts) <= which < len(sts) else []
    out, symbols = {}, []
    for st in sts:
        for k, v in (st.get("options") or {}).items():
            out[_short(k)] = v
        symbols = list(st.get("symbol_list", []) or [])
    return out, symbols


def _report_unused(model, kind, honoured, what, options=None):
    """Warn once (``pydyn.options``) about options of a statement that ``what`` does not act on."""
    from . import options as _opt
    if options is None:
        options, _ = _decomp_statement_options(model, kind)
    known = set(honoured) | _opt.COSMETIC | _DECOMP_COSMETIC
    unused = sorted(k for k in options if k not in known and f"no_graph.{k}" not in known)
    if unused and model is not None:
        _opt.warn_once(model, f"{what} does not act on these {kind} options from the .mod file: "
                              f"{', '.join(unused)}", stacklevel=4)
    return unused


def _as_result(model, res_or_data, options):
    if isinstance(res_or_data, SmootherResult):
        if options:
            raise TypeError("smoother options cannot be combined with an existing SmootherResult")
        return res_or_data
    return smooth(model, res_or_data, **options)


def _with_file_options(model, kind, options):
    """Smoother options of a decomposition statement as defaults under the keyword arguments."""
    file_opts, _ = _decomp_statement_options(model, kind)
    merged = {k: v for k, v in file_opts.items() if k in _DEFAULTS}
    merged.update(options)
    return file_opts, merged


def _forecast_periods(model, value, res=None):
    """``forecast_periods``: the argument, else ``options_.shock_decomp.forecast_periods`` as the .mod file leaves it."""
    from .forecast_decomp import forecast_periods, SETTING
    if value is None:
        from .options import matlab_option
        n = forecast_periods(matlab_option(model, "shock_decomp.forecast_periods"))
    else:
        n = forecast_periods(value, "forecast_periods")
    if n and res is not None and res.occbin is not None:
        raise NotImplementedError(
            f"forecast_periods ({SETTING}) works with the linear smoother; this result comes from the OccBin smoother, whose regimes "
            "after the sample must be worked out too. Add the periods to the data instead: append rows of NaN and run the OccBin "
            "smoother on them (without the inversion filter).")
    return n


def shock_decomposition(model, res_or_data=None, init_state=None, forecast_periods=None, **options) -> ShockDecomposition:
    """Historical shock decomposition (Dynare's ``shock_decomposition``).

    ``res_or_data``: a ``SmootherResult``, or data / nothing, in which case the smoother is run
    with ``options`` (defaults also read from the file's ``shock_decomposition`` statement,
    including ``parameter_set``). The parameter set is chosen as in ``smooth``:
    ``estimation=est, theta=vector`` or ``estimation=est, parameter_set="posterior_mode", mode=...``.
    ``init_state``: Dynare's option; shocks of periods ``1..init_state`` are attributed to the
    initial conditions (0: condition on the smoothed state of period 0).

    Returns ``z`` of shape ``(n_endo, n_exo + 2, T)``: shocks in declaration order, then initial
    conditions, then the smoothed deviation from the steady state (in logs with ``loglinear``).
    Observed variables under ``prefilter`` are measured from the model's steady state, not from
    the data mean, and observation trends are not part of the decomposition, as in Dynare.
    Shocks are never grouped here: ``use_shock_groups`` acts when plotting (``group_shocks``,
    ``decomposition_plot_data``), as in Dynare where ``oo_.shock_decomposition`` is ungrouped.

    ``forecast_periods=N`` (pydyn's own; default: ``options_.shock_decomp.forecast_periods`` of the .mod file, else 0) adds N
    periods without observations after the last period of the smoother: ``z`` then has T + N periods, and the figures mark the
    start of the forecast.  The smoother itself runs on the sample as it is (docs/FORECAST_DECOMPOSITIONS.md).
    """
    file_opts, merged = _with_file_options(model, "shock_decomposition", options)
    _report_unused(model, "shock_decomposition",
                   set(_DEFAULTS) | {"init_state", "use_shock_groups", "max_nrows", "forecast_periods"},
                   "shock_decomposition", file_opts)
    if init_state is None:
        init_state = int(file_opts.get("init_state", 0))
    if not isinstance(res_or_data, SmootherResult):
        options = merged
    res = _as_result(model, res_or_data, options)
    ahead = _forecast_periods(model, forecast_periods, res)
    from .forecast_decomp import continued
    smoothed, shocks = continued(res.smoothed, res.shocks, res.G, ahead)
    T, n = smoothed.shape
    nx = shocks.shape[1]
    z = np.zeros((n, nx + 2, T))
    z[:, nx + 1, :] = smoothed.T
    for t in range(T):
        if t > 0:
            z[:, :nx, t] = res.G @ z[:, :nx, t - 1]
        if t + 1 > init_state:
            z[:, :nx, t] += res.H * shocks[t][None, :]
        z[:, nx, t] = z[:, nx + 1, t] - z[:, :nx, t].sum(axis=1)
    return ShockDecomposition(z=z, endo_names=list(res.endo_names),
                              columns=list(res.exo_names) + ["initial_conditions", "smoothed"],
                              kind="shocks", init_state=int(init_state), steady_state=res.SteadyState.copy(),
                              parameter_set=res.parameter_set, forecast_periods=ahead)


def initial_condition_decomposition(model, res_or_data=None, forecast_periods=None, **options) -> ShockDecomposition:
    """Dynare's ``initial_condition_decomposition``: contribution of each variable's smoothed
    value in period 1 to the later path. ``z`` is ``(n_endo, n_endo + 2, T)``; column ``n_endo``
    (0-based) is the remainder, i.e. the contribution of all shocks from period 2 on, and the
    last column is the smoothed deviation. Parameter sets as in ``smooth``; ``forecast_periods`` as in
    :func:`shock_decomposition`."""
    file_opts, _ = _decomp_statement_options(model, "initial_condition_decomposition")
    _report_unused(model, "initial_condition_decomposition",
                   {"type", "steadystate", "diff", "flip", "detail_plot", "max_nrows"},
                   "initial_condition_decomposition", file_opts)
    res = _as_result(model, res_or_data, options)
    ahead = _forecast_periods(model, forecast_periods, res)
    from .forecast_decomp import continued
    smoothed, _ = continued(res.smoothed, res.shocks, res.G, ahead)
    T, n = smoothed.shape
    z = np.zeros((n, n + 2, T))
    z[:, n + 1, :] = smoothed.T
    z[np.arange(n), np.arange(n), 0] = res.smoothed[0]
    for t in range(T):
        if t > 0:
            z[:, :n, t] = res.G @ z[:, :n, t - 1]
        z[:, n, t] = z[:, n + 1, t] - z[:, :n, t].sum(axis=1)
    return ShockDecomposition(z=z, endo_names=list(res.endo_names),
                              columns=list(res.endo_names) + ["shocks", "smoothed"],
                              kind="initial_conditions", steady_state=res.SteadyState.copy(),
                              parameter_set=res.parameter_set, forecast_periods=ahead)


def shock_groups(model, name=None) -> dict:
    """Groups of a ``shock_groups`` block as ``{label: [shock, ...]}`` (the last block, or the one
    called ``name``; a block without a name is called ``default``)."""
    blocks = model.declared.of_kind("shock_groups")
    if name is not None:
        blocks = [b for b in blocks if b.get("name", "default") == name]
    if not blocks:
        raise SmootherError("no shock_groups block found" + (f" with name {name!r}" if name else ""))
    return {g["group_name"]: list(g["shocks"]) for g in blocks[-1]["groups"]}


def group_shocks(decomp: ShockDecomposition, groups=None, model=None, name=None, expand=None) -> ShockDecomposition:
    """Sum shock contributions by group, as Dynare does when plotting with ``use_shock_groups``
    (``make_the_groups`` in ``plot_shock_decomposition.m``).

    ``groups`` maps a label to a list of shock names; or pass ``model`` (and optionally the
    ``name`` of a ``shock_groups`` block) to use the groups of the ``.mod`` file. The result has
    one column per group, then one column holding the shocks in no group plus the initial
    conditions, then the smoothed deviation. That column is labelled ``"Others + Initial Values"``
    when some shock outside the groups contributes and ``"Initial values"`` otherwise (Dynare's
    labels). A shock listed in two groups counts in the first only.

    ``expand="label"`` reproduces Dynare's "expand group" menu entry: the shocks of that group
    one by one, everything else in ``"Others + Initial Values"``.
    """
    if decomp.kind != "shocks":
        raise SmootherError("group_shocks needs an ungrouped shock decomposition")
    if groups is None:
        groups = shock_groups(model, name)
    if expand is not None:
        if expand not in groups:
            raise SmootherError(f"no group {expand!r} to expand; groups are {list(groups)}")
        groups = {s: [s] for s in groups[expand]}
    nshocks = len(decomp.columns) - 2
    z = decomp.z.copy()
    out = np.zeros((z.shape[0], len(groups) + 2, z.shape[2]))
    for i, (label, members) in enumerate(groups.items()):
        for s in members:
            if s not in decomp.columns[:nshocks]:
                raise SmootherError(f"shock {s!r} of group {label!r} is not in the decomposition")
            k = decomp.columns.index(s)
            out[:, i, :] += z[:, k, :]
            z[:, k, :] = 0                              # a shock listed twice counts once, as in Dynare
    others = np.any(np.nan_to_num(z[:, :nshocks, :].sum(axis=1)) != 0)
    out[:, -2, :] = z[:, :nshocks + 1, :].sum(axis=1)
    out[:, -1, :] = z[:, nshocks + 1, :]
    return ShockDecomposition(z=out, endo_names=list(decomp.endo_names),
                              columns=list(groups) + ["Others + Initial Values" if others else "Initial values",
                                                      "smoothed"],
                              kind="groups", init_state=decomp.init_state, steady_state=decomp.steady_state,
                              parameter_set=decomp.parameter_set, first_period=decomp.first_period,
                              forecast_periods=decomp.forecast_periods)


def init2shocks(model, name=None) -> list:
    """Pairs ``(endogenous, exogenous)`` of an ``init2shocks`` block (the last one, or ``name``)."""
    blocks = model.declared.of_kind("init2shocks")
    if name is not None:
        blocks = [b for b in blocks if b.get("name", "default") == name]
    if not blocks:
        raise SmootherError("no init2shocks block found" + (f" with name {name!r}" if name else ""))
    return [(g["endogenous"], g.get("exogenous") or None) for g in blocks[-1]["groups"]]


def apply_init2shocks(decomp: ShockDecomposition, icd: ShockDecomposition, pairs, rename=True) -> ShockDecomposition:
    """Attribute the effect of the initial condition of some endogenous variables to shocks
    (Dynare's ``init2shocks`` option of ``plot_shock_decomposition``).

    ``pairs``: ``(endogenous, exogenous)`` tuples; ``icd`` the initial-condition decomposition of
    the same smoother run. For a shock decomposition the contribution of the variable's period-1
    value moves from the initial conditions to the shock, whose label becomes
    ``"shock + variable"`` (unless ``rename`` is false). For an initial-condition decomposition (pass it as ``decomp``; ``icd``
    is ignored) the listed variables are merged into the remainder (all shocks), as Dynare does
    in ``initial_condition_decomposition.m``.
    """
    z = decomp.z.copy()
    cols = list(decomp.columns)
    if decomp.kind == "initial_conditions":
        for endo, _ in pairs:
            j = decomp.endo_names.index(endo)
            z[:, -2, :] += z[:, j, :]
            z[:, j, :] = 0
    elif decomp.kind == "shocks":
        if icd is None or icd.kind != "initial_conditions":
            raise SmootherError("init2shocks needs the initial-condition decomposition (icd=...)")
        if icd.endo_names != decomp.endo_names:
            raise SmootherError("init2shocks: the initial-condition decomposition holds other variables "
                                "(apply init2shocks before squeezing)")
        T = z.shape[2]
        if icd.z.shape[2] < T:
            raise SmootherError(f"init2shocks: the initial-condition decomposition has {icd.z.shape[2]} periods and the shock "
                                f"decomposition {T}: compute both with the same forecast_periods")
        for endo, exo in pairs:
            j = icd.columns.index(endo)
            if exo is not None:
                jj = decomp.columns.index(exo)
                if rename:
                    cols[jj] = f"{cols[jj]} + {endo}"
                z[:, jj, :] += icd.z[:, j, :T]
            else:
                z[:, -1, :] -= icd.z[:, j, :T]
            z[:, -2, :] -= icd.z[:, j, :T]
    else:
        raise SmootherError("init2shocks applies before the shocks are grouped")
    return ShockDecomposition(z=z, endo_names=list(decomp.endo_names), columns=cols, kind=decomp.kind,
                              init_state=decomp.init_state, steady_state=decomp.steady_state,
                              parameter_set=decomp.parameter_set, first_period=decomp.first_period,
                              forecast_periods=decomp.forecast_periods)


def squeeze_shock_decomposition(obj, var_list):
    """Dynare's ``squeeze_shock_decomposition``: keep the decomposition of the listed variables
    only (in the order given). Works on a ``ShockDecomposition`` or a ``RealtimeDecomposition``."""
    def pick(names):
        missing = [v for v in var_list if v not in names]
        if missing:
            raise SmootherError(f"variable(s) {missing} not in the decomposition")
        return [names.index(v) for v in var_list]

    if isinstance(obj, RealtimeDecomposition):
        k = pick(obj.endo_names)
        sq = lambda d: {key: v[k] for key, v in d.items()}   # noqa: E731
        return RealtimeDecomposition(
            endo_names=list(var_list), columns=list(obj.columns), nobs=obj.nobs, forecast=obj.forecast,
            presample=obj.presample, realtime=sq(obj.realtime), conditional=sq(obj.conditional),
            realtime_forecast=sq(obj.realtime_forecast), realtime_conditional=sq(obj.realtime_conditional),
            steady_state=None if obj.steady_state is None else obj.steady_state[k], parameter_set=obj.parameter_set)
    k = pick(obj.endo_names)
    return ShockDecomposition(z=obj.z[k], endo_names=list(var_list), columns=list(obj.columns), kind=obj.kind,
                              init_state=obj.init_state,
                              steady_state=None if obj.steady_state is None else np.asarray(obj.steady_state)[k],
                              parameter_set=obj.parameter_set, first_period=obj.first_period,
                              forecast_periods=obj.forecast_periods)


# --------------------------------------------------------------------------------- realtime decomposition
@dataclass
class RealtimeDecomposition:
    """Output of ``realtime_shock_decomposition``; the four dicts mirror Dynare's ``oo_`` fields
    and hold arrays ``(n_endo, n_exo + 2, periods)`` with the columns of a shock decomposition.

    * ``realtime`` (``oo_.realtime_shock_decomposition``): ``"pool"`` (``nobs + forecast`` periods:
      period ``t`` as decomposed with the data up to ``t``; the periods up to ``presample + 1`` come
      from the first vintage, the forecast periods from the last) and ``"time_j"`` for the saved
      vintages (data up to ``j``, ``j + forecast`` periods);
    * ``conditional`` (``oo_.conditional_shock_decomposition``): ``"pool"`` (one-step: period ``t``
      given the smoothed state of ``t - 1``, vintage ``t``) and ``"time_j"`` (``forecast + 1``
      periods starting at ``j``, conditional on the state at ``j``, from vintage ``j + forecast``);
    * ``realtime_forecast``: ``"pool"`` (``nobs + 1`` periods: the one-step forecast of ``t`` made
      with the data up to ``t - 1``) and ``"time_j"`` (period ``j`` and the ``forecast`` periods
      after it, as forecast in vintage ``j``);
    * ``realtime_conditional``: ``"time_j"``: realtime pool minus the forecast made at ``j``
      (the forecast itself is added to the initial-condition column).
    """
    endo_names: list
    columns: list
    nobs: int
    forecast: int
    presample: int
    realtime: dict
    conditional: dict
    realtime_forecast: dict
    realtime_conditional: dict
    steady_state: np.ndarray = None
    parameter_set: str = "calibration"

    def select(self, realtime=1, vintage=0) -> ShockDecomposition:
        """The decomposition Dynare's ``plot_shock_decomposition(realtime=..., vintage=...)`` draws:
        ``realtime`` 1 (realtime), 2 (conditional), 3 (forecast); ``vintage`` 0 for the pooled one."""
        if realtime not in (1, 2, 3):
            raise ValueError("realtime must be 1 (realtime), 2 (conditional) or 3 (forecast)")
        key = f"time_{int(vintage)}" if vintage else "pool"
        if realtime == 1:
            store, first = self.realtime, 1
        elif realtime == 2:
            store, first = (self.realtime_conditional, int(vintage)) if vintage else (self.conditional, 1)
        else:
            store, first = self.realtime_forecast, (int(vintage) if vintage else 1)
        if key not in store:
            raise SmootherError(f"vintage {vintage} was not stored (save_realtime); available: {sorted(store)}")
        return ShockDecomposition(z=store[key], endo_names=list(self.endo_names), columns=list(self.columns),
                                  kind="shocks", steady_state=self.steady_state, parameter_set=self.parameter_set,
                                  first_period=first)


@_scoped
def realtime_shock_decomposition(model, data=None, forecast=None, presample=None, save_realtime=None,
                                 fast_realtime=None, epilogue=None, forecast_params=None, _qz_unset=None,
                                 **options) -> RealtimeDecomposition:
    """Dynare's ``realtime_shock_decomposition``: the smoother is re-run on the samples
    ``1..j`` for ``j = presample + 1, ..., nobs`` and each period is decomposed with the data
    available then. ``forecast`` (periods ahead, shocks set to zero), ``presample``,
    ``save_realtime`` (vintages to keep) and ``fast_realtime`` (vintages at which the smoother is
    really re-run; other vintages reuse the next such run truncated to ``j`` periods) default to
    the statement in the ``.mod`` file. Other keyword arguments are those of ``smooth``
    (parameter sets included; the parameters are the same for all vintages).

    ``forecast_params`` (Dynare's ``options_.shock_decomp.forecast_params``, a value for every parameter of the model):
    the decision rules of the forecast periods are those at these parameters.  Dynare 7.2 stops instead
    (``replicate_dynare_bugs=True`` does too).

    Conventions of Dynare 7.2 kept here:

    * ``presample`` is ``max(1, P - 1)`` with ``P`` the ``presample`` option of the *estimation*,
      and the option given here can only lower it (``min`` of the two), so with the default
      estimation ``presample=0`` the recursion always starts at ``j = 2`` whatever is asked;
    * the shocks of period 1 are attributed to the initial conditions (in
      ``shock_decomposition`` they are not), so the pooled result differs from the full-sample
      decomposition even in the last vintage.
    """
    if "forecast_periods" in options:
        raise TypeError("realtime_shock_decomposition has no forecast_periods: use forecast=N (N periods after each vintage)")
    if getattr(model, "_smoother_live", None) is None:           # (pydyn.dynare reads the live options_ and says it itself)
        ahead = _forecast_periods(model, None)
        if ahead:
            from .forecast_decomp import warn_realtime
            warn_realtime(ahead)
    file_opts, merged = _with_file_options(model, "realtime_shock_decomposition", options)
    _report_unused(model, "realtime_shock_decomposition",
                   set(_DEFAULTS) | {"forecast", "presample", "save_realtime", "fast_realtime", "forecast_params"},
                   "realtime_shock_decomposition", file_opts)
    forecast = int(_scalar(file_opts.get("forecast", 0)) if forecast is None else forecast)
    my_presample = file_opts.get("presample") if presample is None else presample
    if "presample" in file_opts and "presample" not in options:
        merged.pop("presample", None)                 # the statement's presample is not the estimation's
    save = [int(v) for v in np.atleast_1d(file_opts.get("save_realtime", []) if save_realtime is None else save_realtime)]
    fast = [int(v) for v in np.atleast_1d(file_opts.get("fast_realtime", 0) if fast_realtime is None else fast_realtime)]
    fast = [v for v in fast if v > 0]

    forecast_params = file_opts.get("forecast_params") if forecast_params is None else forecast_params
    full = smooth(model, data, **merged)
    G_forecast = _forecast_rules(model, forecast, forecast_params, merged, full, _qz_unset)
    nobs, n, nx = full.nobs, full.smoothed.shape[1], full.shocks.shape[1]
    pres = max(1, int(full.options["presample"]) - 1)
    if my_presample is not None:
        pres = min(pres, max(1, int(_scalar(my_presample))))
    G, H = full.G, full.H
    again = {k: v for k, v in merged.items() if k not in _SMOOTH_ARGS and k not in ("nobs", "datafile", "parameter_set")}

    def run(j):
        return full if j == nobs else smooth(model, full.raw, _reuse=full, estimation=merged.get("estimation"),
                                             nobs=j, **{**again, "first_obs": full.first_obs})

    # with_epilogue: ``epilogue(z)`` appends the rows of the epilogue variables to a decomposition
    na = n if epilogue is None else epilogue(np.zeros((n, nx + 2, 1))).shape[0]
    zreal = np.zeros((na, nx + 2, nobs + forecast))
    zcond = np.zeros((na, nx + 2, nobs))
    zfrcst = np.zeros((na, nx + 2, nobs + 1))

    def after(history, block):
        """The epilogue of a conditional decomposition: it follows the smoothed series ``history`` (in the last two columns),
        whose lags the definitions use."""
        h = np.zeros((n, nx + 2, history.shape[1]))
        h[:, nx, :] = history
        h[:, nx + 1, :] = history
        return epilogue(np.concatenate([h, block], axis=2))[:, :, history.shape[1]:]
    rt, cond, fc, rtc, fc_all = {}, {}, {}, {}, {}
    init, gend0, res0 = True, 0, None
    for j in range(pres + 1, nobs + 1):
        if not fast:
            res = run(j)
        else:
            if j < min(fast) and gend0 < j:
                res0, gend0 = run(min(fast)), min(fast)
            if j in fast and gend0 < j:
                res = res0 = run(j)
                gend0 = j
            else:
                if j > gend0:
                    gend0 = nobs if j > max(fast) else min(f for f in fast if f > j)
                    res0 = run(gend0)
                res = res0
        gend = j
        sm = res.smoothed[:gend].T                                  # (n, gend)
        eps = np.hstack([res.shocks[:gend].T, np.zeros((nx, forecast))])
        z = np.zeros((n, nx + 2, gend + forecast))
        z[:, -1, :gend] = sm
        for i in range(gend + forecast):
            if i > 0:
                A = G if i < gend else G_forecast
                if i >= gend:
                    z[:, -1, i] = A @ z[:, -1, i - 1]
                z[:, :nx, i] = A @ z[:, :nx, i - 1] + H * eps[:, i][None, :]
            z[:, nx, i] = z[:, -1, i] - z[:, :nx, i].sum(axis=1)
        if epilogue is not None:
            z = epilogue(z)
        # conditional decomposition one step ahead
        z1 = np.zeros((n, nx + 2))
        z1[:, -1] = sm[:, gend - 1]
        z1[:, :nx] = H * eps[:, gend - 1][None, :]
        z1[:, nx] = z1[:, -1] - z1[:, :nx].sum(axis=1)
        if epilogue is not None:
            z1 = after(sm[:, :gend - 1], z1[:, :, None])[:, :, -1]
        # conditional decomposition k steps ahead
        if forecast and forecast < j:
            zn = np.zeros((n, nx + 2, forecast + 1))
            zn[:, -1, :] = sm[:, gend - forecast - 1:gend]
            for i in range(forecast + 1):
                if i > 0:
                    zn[:, :nx, i] = G @ zn[:, :nx, i - 1] + H * eps[:, i + gend - forecast - 1][None, :]
                zn[:, nx, i] = zn[:, -1, i] - zn[:, :nx, i].sum(axis=1)
            if epilogue is not None:
                zn = after(sm[:, :gend - forecast - 1], zn)
            if j - forecast in save:
                cond[f"time_{j - forecast}"] = zn
        if init:
            zreal[:, :, :j] = z[:, :, :j]
        elif j < nobs:
            zreal[:, :, j - 1] = z[:, :, gend - 1]
        else:
            zreal[:, :, j - 1:] = z[:, :, gend - 1:]
        zcond[:, :, j - 1] = z1
        if j in save:
            rt[f"time_{j}"] = z
        if forecast:
            zfrcst[:, :, j] = z[:, :, gend]
            fc_all[j] = z[:, :, gend - 1:]
            if j in save:
                fc[f"time_{j}"] = fc_all[j]
            if j > forecast + pres:
                for back in ([forecast] + (list(range(forecast - 1, 0, -1)) if j == nobs else [])):
                    o = j - back
                    x = zreal[:, :, o - 1:j] - fc_all[o][:, :, :back + 1]
                    x[:, -2, :] += fc_all[o][:, -1, :back + 1]
                    x[:, -1, :] = zreal[:, -1, o - 1:j]
                    if o in save:
                        rtc[f"time_{o}"] = x
        init = False
    rt["pool"] = zreal
    cond["pool"] = zcond
    if forecast:
        fc["pool"] = zfrcst
    out = RealtimeDecomposition(
        endo_names=list(full.endo_names), columns=list(full.exo_names) + ["initial_conditions", "smoothed"],
        nobs=nobs, forecast=forecast, presample=pres, realtime=rt, conditional=cond, realtime_forecast=fc,
        realtime_conditional=rtc, steady_state=full.SteadyState.copy(), parameter_set=full.parameter_set)
    out.options, out.first_obs = full.options, full.first_obs                 # for the dates of its figures
    return out


def _forecast_rules(model, forecast, forecast_params, options, full, qz_unset):
    """The transition matrix of the forecast periods: ``full.G``, or with ``forecast_params`` that of the decision rules at
    these parameters (realtime_shock_decomposition.m means to do this and stops)."""
    if not forecast or forecast_params is None:
        return full.G
    fp = np.asarray(forecast_params, float).ravel()
    if not np.any(fp != 0):                                   # any(forecast_params)
        return full.G
    rep = options.get("replicate_dynare_bugs", getattr(model, "_replicate_dynare_bugs", False))
    qz = options.get("qz_criterium")
    qz_unset = qz is None if qz_unset is None else qz_unset
    if not model.info["maximum_endo_lead"] and qz_unset:
        if dynare_bug("realtime-decomp-backward-model", rep, model):
            raise SmootherError("mx_el_gt: nonconformant arguments (stochastic_solvers.m: options_.qz_criterium is empty)")
    if dynare_bug("realtime-decomp-forecast-params", rep, model):
        raise SmootherError("matrix cannot be indexed with .")
    if fp.size != len(np.ravel(full.params)):
        raise SmootherError(f"forecast_params: one value for each of the {len(np.ravel(full.params))} parameters is needed, "
                            f"not {fp.size}")
    if qz is None:
        qz = 1 - 1e-6 if int(full.options["lik_init"]) == 1 and not full.options["diffuse_filter"] else 1 + 1e-6
    from .perturbation import first_order
    sol = first_order(model, params=fp, loglinear=False, qz_criterium=qz)
    if not full.options["loglinear"]:
        return np.array(sol.G, float)
    from .perturbation import log_mask, loglinearize
    return loglinearize(np.asarray(sol.ys, float), sol.G, sol.H, log_mask(model))[1]


# --------------------------------------------------------------------------------- numbers behind the figures
@dataclass
class DecompositionPlotData:
    """What ``plot_shock_decomposition`` draws.

    ``z`` is ``(n_variables, n_components + 1, T)``: Dynare's ``z(i_var,:,:)`` after grouping,
    ``diff``, ``type`` and ``flip`` and before cropping; the rows are the components named in
    ``labels`` (the last one is the initial conditions, with the ungrouped shocks when groups are
    used) and then the line (the smoothed deviation). ``periods`` numbers the columns (sample
    periods from 1; years for ``type="aoa"``); ``steady_state`` is the value Dynare adds to the axis
    labels with the ``steadystate`` option (after the same transformations).

    ``panels`` holds one dict per figure, after cropping and screening: ``name``, ``labels``,
    ``contributions`` ``(n_components, T)``, ``total`` ``(T,)``, ``periods``, ``steady_state``.
    Variables whose bars span less than 1e-6 are skipped, as in Dynare.
    """
    var_list: list
    z: np.ndarray
    labels: list
    periods: np.ndarray
    steady_state: np.ndarray
    panels: list
    kind: str = "shocks"
    type: str = ""
    steadystate: bool = False
    title: str = ""
    parameter_set: str = "calibration"
    #: what colours belong to (pydyn.palettes): all shocks of the model (all groups of the block, all variables), and the
    #: one behind a label that is not its own name (init2shocks: "shock + variable")
    universe: list = field(default_factory=list)
    entities: dict = field(default_factory=dict)
    #: where the periods added by forecast_periods start, on the axis of ``periods`` (half a period after the last one of the
    #: sample; with type="aoa" after the last year whose fourth quarter is in the sample), None without them
    forecast_start: float = None


def stack_bars(contributions):
    """Bottom and top of every bar of a stacked decomposition: positive contributions pile up
    from zero in component order, negative ones pile down (``graph_decomp.m``). Returns
    ``(bottom, top)`` with the shape of ``contributions`` (components, periods); NaN stays NaN."""
    c = np.asarray(contributions, float)
    pos = np.where(c > 0, c, 0.0)
    neg = np.where(c > 0, 0.0, np.nan_to_num(c))
    base_p = np.cumsum(pos, axis=0) - pos
    base_n = np.cumsum(neg, axis=0) - neg
    bottom = np.where(c > 0, base_p, base_n)
    return bottom, bottom + c


def decomposition_plot_data(decomp, var_list=None, model=None, use_shock_groups=None, groups=None, expand=None,
                            init2shocks=None, icd=None, type="", diff=False, flip=False, steadystate=False,
                            plot_init_date=None, plot_end_date=None, screen_shocks=False, first_quarter=1,
                            steady_state=None) -> DecompositionPlotData:
    """The numbers of Dynare's ``plot_shock_decomposition`` (and of the figure of
    ``initial_condition_decomposition`` when ``decomp`` is one).

    ``decomp``: a ``ShockDecomposition`` (ungrouped shocks, already grouped, or initial
    conditions); for realtime results pass ``rt.select(realtime, vintage)``.
    ``var_list``: variables to show (default: the model's original variables, else all).
    ``use_shock_groups`` (name of a ``shock_groups`` block of ``model``) or ``groups``
    (``{label: [shocks]}``); ``expand``: label of a group to show shock by shock.
    ``init2shocks``: name of an ``init2shocks`` block or a list of ``(endogenous, shock)`` pairs,
    with ``icd`` the initial-condition decomposition of the same smoother run.
    ``diff``: first difference (first period NaN, steady state 0). ``type``: ``""``/``"qoq"``
    (as is), ``"yoy"`` (sum of four consecutive periods, steady state times 4) or ``"aoa"``
    (every fourth period, for variables that are already annualised in the model; the sample is
    taken to start in quarter ``first_quarter``). ``flip``: change the sign.
    ``steadystate``: show the steady state on the axis. ``plot_init_date`` / ``plot_end_date``:
    first and last period shown, as integers in the numbering of ``periods``.
    ``screen_shocks``: with more than 18 components and no groups, keep the 16 shocks with the
    largest mean absolute contribution for each variable and sum the rest in ``"Others"``.
    ``steady_state``: overrides the steady state stored in ``decomp`` (see the note on Dynare in
    ``plotting.plot_shock_decomposition``).
    """
    if type not in ("", None, "qoq", "yoy", "aoa"):
        raise ValueError("plot_shock_decomposition: wrong type (use '', 'qoq', 'yoy' or 'aoa')")
    type = type or ""
    is_icd = decomp.kind == "initial_conditions"
    original = list(decomp.columns[:-2]) if decomp.kind != "groups" else []
    title = "Initial condition decomposition" if is_icd else "Historical shock decomposition"
    pairs = None
    if init2shocks:
        pairs = init2shocks if not isinstance(init2shocks, str) else globals()["init2shocks"](model, init2shocks)
        will_group = bool(use_shock_groups or groups or expand) and decomp.kind == "shocks"
        decomp = apply_init2shocks(decomp, icd, pairs, rename=not will_group)
    grouped = False
    if (use_shock_groups or groups or expand) and not is_icd:
        if decomp.kind != "shocks":
            raise SmootherError("the decomposition is grouped already")
        decomp = group_shocks(decomp, groups, model=model, name=use_shock_groups or None, expand=expand)
        grouped = True
        if use_shock_groups:
            title += f" group {use_shock_groups}"
    elif decomp.kind == "groups":
        grouped = True
    if is_icd:
        screen_shocks = True                          # forced by Dynare's initial_condition_decomposition
        # the remainder is what the initial values leave (the shocks), and the initial values init2shocks moved into it
        moved = f" + initial values of {', '.join(endo for endo, _ in pairs)}" if pairs else ""
        labels = list(decomp.columns[:-2]) + ["All shocks" + moved]
    elif grouped:
        labels = list(decomp.columns[:-1])
    else:
        labels = list(decomp.columns[:-2]) + ["Initial values"]

    universe = list(decomp.columns[:-2]) if grouped and not expand else original
    names = list(decomp.endo_names)
    if var_list is None:
        orig = list(getattr(model, "orig_endo_names", [])) if model is not None else []
        var_list = [v for v in orig if v in names] or names
    var_list = list(dict.fromkeys(var_list))
    missing = [v for v in var_list if v not in names]
    if missing:
        raise SmootherError(f"variable(s) {missing} not in the decomposition")
    iv = [names.index(v) for v in var_list]
    z = decomp.z[iv].astype(float)
    ss = decomp.steady_state if steady_state is None else steady_state
    ss = np.zeros(len(names)) if ss is None else np.asarray(ss, float)
    ss = ss[iv].copy() if ss.shape[0] == len(names) else ss.copy()
    periods = decomp.first_period + np.arange(z.shape[2])
    sample = z.shape[2] - decomp.forecast_periods
    forecast_start = periods[0] + sample - 0.5 if decomp.forecast_periods else None

    if flip:
        title += " flip"
    if pairs:
        title += " init2shocks"
    if diff:
        title += " diff"
        z[:, :, 1:] = z[:, :, 1:] - z[:, :, :-1]
        z[:, :, 0] = np.nan
        ss = ss * 0
    if type == "yoy":
        if z.shape[2] < 4:
            raise SmootherError("type='yoy' needs at least four periods")
        z = z[:, :, :-3] + z[:, :, 1:-2] + z[:, :, 2:-1] + z[:, :, 3:]
        periods = periods[3:]
        ss = 4 * ss
    elif type == "aoa":
        if first_quarter not in (1, 2, 3, 4):
            raise ValueError("first_quarter must be 1, 2, 3 or 4")
        z = z[:, :, 4 - first_quarter::4]
        periods = 1 + np.arange(z.shape[2])           # years
        if forecast_start is not None:
            forecast_start = len(range(4 - first_quarter, sample, 4)) + 0.5
    if flip:
        z = -z
        ss = -ss

    a, b = 0, z.shape[2]
    if plot_init_date is not None:
        hit = np.flatnonzero(periods == int(plot_init_date))
        if hit.size == 0:
            raise SmootherError(f"plot_init_date={plot_init_date} is outside the periods "
                                f"{periods[0]}..{periods[-1]} of the decomposition")
        a = int(hit[0])
    if plot_end_date is not None:
        if int(plot_end_date) <= periods[-1]:
            hit = np.flatnonzero(periods == int(plot_end_date))
            if hit.size == 0:
                raise SmootherError(f"plot_end_date={plot_end_date} is before the first period {periods[0]}")
            b = int(hit[0]) + 1
        else:
            warnings.warn(f"plot_end_date={plot_end_date} is after the last period {periods[-1]}: "
                          "the last period is used")
    zc, pc = z[:, :, a:b], periods[a:b]

    ncomp = z.shape[1] - 1
    screen = bool(screen_shocks) and not grouped and ncomp > 18
    panels = []
    for k, v in enumerate(var_list):
        z1 = zc[k]
        lab = list(labels)
        if screen:
            with np.errstate(invalid="ignore"):
                size = np.mean(np.abs(z1[:-2]), axis=1)
            order = np.argsort(-size, kind="stable")  # NaN (diff shown from its first period) keeps the order
            z1 = np.vstack([z1[order[:16]], z1[order[16:]].sum(axis=0), z1[ncomp - 1:]])
            lab = [labels[i] for i in order[:16]] + ["Others", labels[-1]]
        contrib = z1[:-1]
        clean = np.nan_to_num(contrib)
        ymax = np.max(np.sum(np.where(clean > 0, clean, 0), axis=0)) * 1.1
        ymin = np.min(np.sum(np.where(clean < 0, clean, 0), axis=0)) * 1.1
        if ymax - ymin < 1e-6:
            continue
        panels.append(dict(name=v, labels=lab, contributions=contrib, total=z1[-1], periods=pc,
                           steady_state=float(ss[k])))
    if screen:
        title += " SCREEN"
    return DecompositionPlotData(var_list=var_list, z=z, labels=labels, periods=periods, steady_state=ss,
                                 panels=panels, kind=decomp.kind, type=type, steadystate=bool(steadystate),
                                 title=title, parameter_set=decomp.parameter_set, universe=universe,
                                 forecast_start=forecast_start,
                                 entities={lab: lab.split(" + ")[0] for lab in labels if lab not in universe})


# --------------------------------------------------------------------------------- public: checks
def check(res: SmootherResult, decomp: ShockDecomposition | None = None, sol=None) -> dict:
    """Internal-consistency errors of a smoother result (all should be at rounding level):

    * ``transition``: smoothed shocks fed through ``dev_t = G dev_{t-1} + H u_t`` from the
      smoothed initial state, one step at a time, against the smoothed variables;
    * ``simulation``: the same, iterated from the initial state without re-anchoring;
    * ``measurement``: data minus smoothed observable, for observables declared without
      measurement error (periods with data only);
    * ``decomposition``: contributions summed against the smoothed deviation (``decomp`` given);
    * ``decomposition_initial``: for a shock decomposition with ``init_state=0``, the
      initial-condition column against the smoothed period-0 state carried forward by ``G``.

    ``sol`` (a first-order solution) replaces the stored transition matrices; it must not be
    passed for a ``loglinear`` result, whose rules are in logs.
    """
    G, H = (res.G, res.H) if sol is None else (np.asarray(sol.G), np.asarray(sol.H))
    if sol is not None and res.loglinear:
        raise SmootherError("loglinear result: use the stored (log) decision rules, not sol")
    prev = np.vstack([res.init_state, res.smoothed[:-1]])
    one_step = prev @ G.T + res.shocks @ H.T
    y, sim = res.init_state, np.empty_like(res.smoothed)
    for t in range(res.nobs):
        y = G @ y + H @ res.shocks[t]
        sim[t] = y
    out = {"transition": float(np.max(np.abs(one_step - res.smoothed))),
           "simulation": float(np.max(np.abs(sim - res.smoothed)))}
    eps = res.measurement_errors
    exact = res.me_variance == 0                      # observables without measurement error
    seen = ~np.isnan(res.data[:, exact])
    out["measurement"] = float(np.max(np.abs(eps[:, exact][seen]))) if seen.any() else 0.0
    if decomp is not None:
        z = decomp.z
        nc = z.shape[1] - 2
        out["decomposition"] = max(float(np.max(np.abs(z[:, :-1, :].sum(axis=1) - z[:, -1, :]))),
                                   float(np.max(np.abs(z[:, -1, :] - res.smoothed.T))))
        if decomp.kind == "shocks" and decomp.init_state == 0:
            # the initial-condition column must be the smoothed period-0 state carried forward
            y, err = res.init_state, 0.0
            for t in range(res.nobs):
                y = G @ y
                err = max(err, float(np.max(np.abs(z[:, nc, t] - y))))
            out["decomposition_initial"] = err
    return out
