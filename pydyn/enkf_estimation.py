# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
"""The ensemble Kalman filter (:mod:`pydyn.enkf`) behind ``OccbinEstimation`` and ``NonlinearEstimation``."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from . import enkf as _en
from . import kalman
from . import occbin_filter as _of
from .estimation import EstimationError, _Rejected
from .perturbation import dr_ordering

#: periods of the unconstrained pruned recursion that start the second-order component
BURNIN2 = 200


def draws_for(est) -> _en.Draws:
    """The fixed draws of ``est`` (kept while the settings are the same: the same for every parameter vector)."""
    s = est.enkf_options
    key = (s["members"], s["draws"], s["moment_matching"], s["seed"])
    if getattr(est, "_enkf_draws_key", None) != key:
        est._enkf_draws_key, est._enkf_draws = key, _en.Draws(dict(s))
    est._enkf_draws.s = dict(s)
    return est._enkf_draws


def _stationary(F):
    return not F.size or np.abs(np.linalg.eigvals(F)).max() < 1 - 1e-8


_NO_UNIT_ROOT = ("the ensemble filter starts from the unconditional distribution, which does not exist with a unit root")


# ------------------------------------------------------------------------------------------------------- OBC models
def occbin_problem(est, theta):
    """(transition, data in deviations (p x T), H, Sigma_e, occbin object) at ``theta``."""
    from .obc import OBCError
    from .obc_ho import HigherOrderNews
    from .obc_irf import Engine
    name = est.obc_filter
    given = est.enkf_options if name == "enkf" else est.pf_options
    burnin, scale0 = given["burnin"], given["initial_scale"]
    Q, H = est.covariances(theta)
    ob = est.occbin_at(theta)
    order = est.obc_order
    if order == 2 and name == "enkf":
        _note_scale(est, ob.scale)
    if est.obc_method == "news":
        if est.obc_selection != "occbin":
            raise EstimationError(f"obc_selection other than 'occbin' is not available with obc_filter='{name}'")
        if est.obc_formulation == "hybrid":
            raise EstimationError(f"obc_formulation='hybrid' is not available with obc_filter='{name}': use 'auto', 'lcp' or 'regime'")
        kw = dict(order=order, horizon=est.obc_horizon, params=ob.params, Sigma_e=Q, obc_formulation=est.obc_formulation)
        kw.update(est.enkf_news_options)
        try:
            h = HigherOrderNews(est.model, **kw)
            limit = est.obc_milp_time_limit
            ob._set_milp_limit(h, 0.0 if limit is None else limit)          # as the inversion filter: fail fast
            if not _stationary(h.ghxs):
                raise _Rejected(_NO_UNIT_ROOT, 6)
            trans = _en.EngineTransition(Engine(h), burnin=given.get("start_periods", BURNIN2), constrained_burnin=burnin, initial_scale=scale0)
        except OBCError as exc:
            raise _Rejected(f"news solver: {exc}", 320, 0.1) from None
        ob_t = h.ob
    else:
        if order != 1:
            raise EstimationError("obc_order = 2 with obc_filter='enkf' needs obc_method='news'")
        o = est.options
        if not _stationary(ob.P):
            raise _Rejected(_NO_UNIT_ROOT, 6)
        P0 = kalman.lyapunov_symm(ob.P, ob.Q @ Q @ ob.Q.T, o["qz_criterium"], o["lyapunov_complex_threshold"])
        trans = _en.OccbinTransition(ob, _of._sim_kwargs(est.occbin_options, "likelihood"), P0, Q,
                                     dr_ordering(est.model.lead_lag_incidence)[1], burnin=burnin, initial_scale=scale0)
        ob_t = ob
    trans.shift = est._filter_initial_state(ob_t.ys, ob_t.params)
    if trans.shift is not None and trans.order == 2:           # the mean is the stated value: no second-order part of the named states
        from .smoother import _initial_state_entries
        sv = dr_ordering(est.model.lead_lag_incidence)[1]
        named = [i for i, _ in _initial_state_entries(est.model, list(est.model.endo_names), sv)]
        trans.shift2 = np.zeros(trans.n)
        trans.shift2[named] = -trans.start_mean()[named]
    if trans.shift is not None and burnin:
        raise EstimationError(f"obc_{'enkf' if name == 'enkf' else 'pf'}_burnin with a filter_initial_state block is not available: the block sets the mean of the state "
                              "before the sample, which the extra periods would move away from it. Leave one of the two out")
    Y = est._observations(ob_t)
    return trans, Y, H, Q, ob_t


def shock_path(est, Q):
    """``[Q_1, ..., Q_T]``: the shocks' covariance matrix of every period with ``heteroskedastic_filter`` (equal ones are one object), or None.
    The decision rules, and the distribution of the state before the sample, stay those of the ordinary variances ``Q``."""
    if not est.options["heteroskedastic_filter"]:
        return None
    from .nonlinear_options import shock_path as path
    est._qvec(Q)                                                              # (reads the blocks into est._het_arrays)
    values, scales = est._het_arrays
    return path(np.asarray(Q, float), (values[:, :est.nobs], scales[:, :est.nobs]))


def _note_scale(est, scale):
    """Order 2 with variables in very small units: say once per model that the numbers lose digits, and what to do."""
    if not scale.large or est.model.__dict__.get("_scale_said"):
        return
    est.model._scale_said = True
    from .dynare_bugs import warn_outer
    some = list(scale.large.items())
    shown = ", ".join(f"{k} ({v:.1e})" for k, v in some[:5]) + (f" and {len(some) - 5} more" if len(some) > 5 else "")
    warn_outer(f"Ensemble filter at order 2: the first-order rules of these variables have coefficients more than 10,000 times those of the median variable: "
               f"{shown}; median {scale.median:.1e}. The second-order coefficients are larger still, so that rounding can move the likelihood, "
               "from one computer or random seed to another even by several log points. Give these variables a more usual size: divide each by a "
               "constant such as its steady state (for example f = f_old/f_scale in the equations of a recursive sum); the model stays the same. "
               "The sizes are in the attribute scale of a first-order solution, pydyn.first_order(model).scale.", UserWarning)


def run(est, theta, store=False, means=True):
    """The ensemble filter at ``theta``: an :class:`pydyn.enkf.EnKFResult` (with ``.transition`` and ``.occbin``).
    Raises ``_Rejected`` where the likelihood is not defined.  ``means=False``: see ``enkf_filter``."""
    from .obc import OBCError
    trans, Y, H, Q, ob = occbin_problem(est, theta)
    rows = trans.obs_rows_of(est._obs_decl)
    Qs = shock_path(est, Q)
    path = None
    if Qs is not None:
        pairs = {id(x): (trans, x) for x in Qs}
        path = [pairs[id(x)] for x in Qs]
    try:
        if hasattr(trans, "eng"):
            trans.eng.reset_counts()
        res = _en.enkf_filter(trans, Y, H, Q, est.enkf_options, draws=draws_for(est),
                              presample=int(est.options["presample"]), store=store, obs_rows=rows, means=means, path=path)
        if hasattr(trans, "eng"):
            trans.eng.check_drops()
    except _en.EnKFError as exc:
        est.last_failure = dict(period=exc.period, primary=exc.cause, advice=str(exc))
        raise _Rejected(f"ensemble Kalman filter: {exc}", 320, 0.1) from None
    except OBCError as exc:
        raise _Rejected(f"news solver: {exc}", 320, 0.1) from None
    res.transition, res.occbin, res.data = trans, ob, Y
    return res


@dataclass
class EnKFSmootherResult(_of.OccbinSmootherResult):
    """``OccbinSmootherResult`` of the ensemble smoother.  ``smoothed`` and ``shocks`` are ensemble means."""
    smoothed_std: np.ndarray = None          # (T, n) ensemble standard deviations
    shocks_std: np.ndarray = None            # (T, n_exo)
    measurement_errors: np.ndarray = None    # (T, p) data - smoothed observables (NaN where missing)
    binding_share: np.ndarray = None         # (T, n_c) share of the smoothed members' periods at the bound (filter forecast)
    replay_gap: np.ndarray = None            # (n,) root mean square of (simulation with the smoothed shocks - smoothed)
    filter: object = None                    # the EnKFResult
    trend: np.ndarray = None                 # (T, p) the observation_trends removed from the data (None: no trend)


def _majority_regimes(share):
    """Per period, the current-period regime of the majority of the members (no expected durations)."""
    if share is None:
        return []
    return [_of.as_regime([([1], [1]) if x > 0.5 else ([0], [1]) for x in row]) for row in share]


def smoother(est, theta) -> EnKFSmootherResult:
    """Ensemble Rauch-Tung-Striebel smoother at ``theta``.

    ``piecewise`` is the simulation of the model with the mean smoothed shocks from the mean smoothed initial state.  It
    equals ``smoothed + ys`` only where the model is linear; ``replay_gap`` measures the difference (Boehl and Strobel's
    path adjustment, which removes it, is not implemented)."""
    res = run(est, np.asarray(theta, float), store=True)
    return _smooth(est, res, res.transition, res.occbin.ys, res.data)


def _smooth(est, res, trans, ys, Y, path=None) -> EnKFSmootherResult:
    Xs, Us, X0 = _en.enkf_smoother(res)
    T = Xs.shape[0]
    total = np.array([trans.total(Xs[t]) for t in range(T)])                  # (T, n, N)
    smoothed, sd = total.mean(axis=2), total.std(axis=2, ddof=1)
    shocks = Us.mean(axis=2)
    s0 = trans.total(X0).mean(axis=1)
    n, ne = smoothed.shape[1], shocks.shape[1]
    updated = np.array([trans.total(res.filtered[t][:, None])[:, 0] for t in range(T)])
    predicted = np.array([trans.total(res.predicted[t][:, None])[:, 0] for t in range(T)])
    me = Y.T - smoothed[:, est._obs_decl]
    piece, base = np.full((T, n), np.nan), np.full((T, n), np.nan)
    x = X0.mean(axis=1)[:, None]
    try:
        for t in range(T):
            if path is not None:
                trans = path[t][0]
            x, failed = trans.step(x, shocks[t][:, None])
            if failed is not None and failed.any():
                break
            piece[t] = ys + trans.total(x)[:, 0]
            if hasattr(trans, "eng"):
                y1, y2 = trans._unpack(x)[:2]
                b = np.empty(n)
                b[trans.h.ov] = (y1 + y2)[:, 0]
                base[t] = ys + b
    except _en.EnKFError:
        pass
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gap = np.sqrt(np.nanmean((piece - ys - smoothed) ** 2, axis=0))
    return EnKFSmootherResult(smoothed=smoothed, shocks=shocks, updated=updated, filtered=predicted, smoothed0=s0,
                              regime_history=_majority_regimes(res.binding_share), realtime_regime_history=[], ys=ys, piecewise=piece,
                              linear=None if np.all(np.isnan(base)) else base, smoothed_std=sd,
                              shocks_std=Us.std(axis=2, ddof=1), measurement_errors=me, binding_share=res.binding_share,
                              replay_gap=gap, filter=res)


# -------------------------------------------------------------------------------- smooth models at second order
def smooth_problem(est, theta):
    """(transition, data in deviations (p x T), H, Sigma_e, steady state) of a model without constraints at ``theta``."""
    from scipy.linalg import solve_discrete_lyapunov
    theta = np.asarray(theta, float)
    _, H = est.covariances(theta)
    dr, Q = est.full_order2_rules(theta)
    sv, ov = np.asarray(dr["state_var"]), np.asarray(dr["order_var"])
    pos = {v: i for i, v in enumerate(ov)}
    ist = np.array([pos[v] for v in sv], int)
    ghx, ghu = np.asarray(dr["ghx"], float), np.asarray(dr["ghu"], float)
    if not _stationary(ghx[ist]):
        raise _Rejected(_NO_UNIT_ROOT, 6)
    P0 = solve_discrete_lyapunov(ghx[ist], ghu[ist] @ Q @ ghu[ist].T) if ist.size else np.zeros((0, 0))
    ys = np.asarray(dr["ys"], float).ravel()
    arrays = [np.asarray(dr[k], float) for k in ("ghxx", "ghxu", "ghuu", "ghs2")]
    if not all(np.all(np.isfinite(a)) for a in [ghx, ghu] + arrays):
        raise _Rejected("the decision rule contains NaN or Inf", 6)
    trans = _en.SecondOrderTransition(ghx, ghu, *arrays, ist, ov, Q, est._obs_decl, (P0 + P0.T) / 2, burnin=est.enkf_options["start_periods"])
    params = est._solution_at(theta)[2]
    if est.extensions.initial_state:
        from .nonlinear_options import initial_state
        trans.start = initial_state(est, ys, params, sv, trans.mean2()[0])
    Y = est._data_without_trend(params) - ys[est._obs_decl][:, None]
    return trans, Y, H, Q, ys


def _period_transitions(est, theta, trans, Q):
    """``[(transition, Q)]`` of every period with ``heteroskedastic_filter``, or None: the same objects for equal variances."""
    dr = est._solution_at(theta)[0]
    rules = est.period_rules(theta, dr, Q)
    if rules is None:
        return None
    made = {}
    for rule in rules:
        if id(rule) not in made:
            d, Qt = rule
            tr = trans
            if d is not dr:
                tr = _en.SecondOrderTransition(*(np.asarray(d[k], float) for k in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2")),
                                               trans.ist, trans.ov, Qt, est._obs_decl, trans.P0s, burnin=trans.nburn)
            made[id(rule)] = (tr, Qt)
    return [made[id(r)] for r in rules]


def run_smooth(est, theta, store=False):
    trans, Y, H, Q, ys = smooth_problem(est, theta)
    from .perturbation import rule_scale
    _note_scale(est, rule_scale(trans.ghx, trans.ghu, [est.model.endo_names[i] for i in trans.ov]))
    path = _period_transitions(est, theta, trans, Q)
    try:
        res = _en.enkf_filter(trans, Y, H, Q, est.enkf_options, draws=draws_for(est),
                              presample=int(est.options["presample"]), store=store, path=path, means=False)
    except _en.EnKFError as exc:
        raise _Rejected(f"ensemble Kalman filter: {exc}", 320, 0.1) from None
    res.transition, res.ys, res.data, res.path = trans, ys, Y, path
    return res


def smoother_smooth(est, theta) -> EnKFSmootherResult:
    res = run_smooth(est, theta, store=True)
    out = _smooth(est, res, res.transition, res.ys, res.data, res.path)
    if est.extensions.trends:
        out.trend = est._trend(est._solution_at(theta)[2], est.nobs).T
    return out
