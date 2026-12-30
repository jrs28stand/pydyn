# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``observation_trends``, ``heteroskedastic_filter``, ``endogenous_prior`` and ``filter_initial_state`` with the nonlinear filters: extensions of pydyn.

Dynare 7.2 has them for the Kalman filter only.  At order > 1 it stops with the first two (initial_estimation_checks.m) and ignores
the others (non_linear_dsge_likelihood.m never calls endogenous_prior.m nor set_Kalman_starting_values.m); the online sampler ignores all
four at order 1.  Here

* the linear trend is removed from the data before the filter, at every parameter vector;
* the innovations of period ``t`` have the covariance matrix ``Q_t`` of ``get_Qvec_heteroskedastic_filter.m`` (:func:`shock_path`).
  Setting ``heteroskedastic_expectations``: ``normal`` (default), the decision rules are those of the normal variances;
  ``permanent``, the rules of period ``t`` are solved with ``Q_t``, as if the agents expected these variances for ever;
* the endogenous prior compares the sample variances with the model's.  Setting ``endogenous_prior_variances``: ``solution`` (default),
  the variances of the pruned state space at the order of the solution; ``first_order``, those of the linear solution
  (:func:`model_variances` is the only place that knows).  Its other settings: :mod:`pydyn.endogenous_prior`;
* the ``filter_initial_state`` block gives the mean of the states before the sample, as for the Kalman filter with ``lik_init = 1`` or ``2``;
  their covariance matrix stays that of ``nonlinear_filter_initialization`` (:func:`initial_state`).

The settings are keywords of :class:`~pydyn.nonlinear_estimation.NonlinearEstimation` or ``options_.particle.<name>`` in a .mod file.
See docs/NONLINEAR_FILTERS.md."""
from __future__ import annotations

import dataclasses

import numpy as np

from . import heteroskedastic
from .dynare_bugs import dynare_bug, warn_outer
from .estimation import EstimationError

#: name -> values, the first one is the default
SETTINGS = {"heteroskedastic_expectations": ("normal", "permanent"), "endogenous_prior_variances": ("solution", "first_order")}
#: the option each setting belongs to
_OPTION_OF = {"heteroskedastic_expectations": "heteroskedastic_filter", "endogenous_prior_variances": "endogenous_prior"}

#: what Dynare 7.2 does at order > 1 (None: nothing, the option is ignored)
_DYNARE_STOPS = {
    "observation_trends": "initial_estimation_checks:: particle filtering does not support trends",
    "heteroskedastic_filter": "initial_estimation_checks:: heteroskedastic shocks are only supported with the Kalman filter/smoother",
    "endogenous_prior": None}
_WHAT_PYDYN_DOES = {
    "observation_trends": "pydyn removes the trends from the data before the filter",
    "heteroskedastic_filter": "pydyn uses the shock variances of each period",
    "endogenous_prior": "pydyn adds the endogenous prior to the posterior"}


class NonlinearExtensionWarning(UserWarning):
    """An option that Dynare 7.2 refuses or ignores in this kind of estimation and pydyn honours (or, with
    ``replicate_dynare_bugs``, ignores as Dynare does)."""


def settings(raw, native):
    """The settings: taken out of the keywords ``raw``, else from ``options_.particle`` (``native``), else the defaults."""
    out = {}
    for name, values in SETTINGS.items():
        left = raw.pop("particle." + name, None)               # pydyn.dynare: options_ as the lines before the command left it
        v = raw.pop(name) if name in raw else left if left is not None else native.get(name)
        v = v[0] if isinstance(v, (list, tuple)) and len(v) == 1 else v
        v = values[0] if v is None else str(v).strip("'\"").strip().lower()
        if v not in values:
            raise EstimationError(f"{name} must be {' or '.join(repr(x) for x in values)} (got {v!r})")
        out[name] = v
    return out


def check_settings_used(given, options):
    """A setting passed as a keyword without its option would do nothing."""
    for name in SETTINGS:
        if name in given and not options.get(_OPTION_OF[name]):
            raise EstimationError(f"{name} needs the option {_OPTION_OF[name]}")


class Extensions:
    """The options in force for ``est`` (an Estimation whose data are read).  ``trends``, ``endogenous_prior``, ``initial_state``: flags; ``shocks``:
    ``(Qvalue, Qscale)`` of the sample's periods, or None.  ``online``: for the online sampler, which Dynare lets run at order 1."""

    def __init__(self, est, order, chosen=None, online=False):
        chosen = chosen or {k: v[0] for k, v in SETTINGS.items()}
        self.permanent = chosen["heteroskedastic_expectations"] == "permanent"
        self.variances = chosen["endogenous_prior_variances"]
        on = {"observation_trends": est._trend_expr is not None, "heteroskedastic_filter": bool(est.options["heteroskedastic_filter"]),
              "endogenous_prior": bool(est.options["endogenous_prior"])}
        replicate = bool(getattr(est.model, "_replicate_dynare_bugs", False))
        where = f"the online sampler at order {order}" if online else f"estimation at order {order}"
        for name in [k for k in on if on[k]]:
            stop = _DYNARE_STOPS[name] if order > 1 else None
            if replicate and stop:
                raise NotImplementedError(f"{stop} (Dynare 7.2 stops here; leave replicate_dynare_bugs out: "
                                          f"{_WHAT_PYDYN_DOES[name]})")
            does = f"stops with this option (\"{stop}\")" if stop else f"ignores this option without a message"
            warn_outer(f"{name} with {where}: Dynare 7.2 {does}. " + (
                "It is ignored here too (replicate_dynare_bugs)." if replicate else
                f"Here {_WHAT_PYDYN_DOES[name]}: an extension, see docs/NONLINEAR_FILTERS.md."),
                NonlinearExtensionWarning, stacklevel=4)
            on[name] = not replicate
        #: a filter_initial_state block (Dynare bug initial-state-block-ignored, see :func:`initial_state`)
        self.initial_state = est.model.declared.initial_state is not None
        self.names = [k for k in on if on[k]] + ["filter_initial_state"] * (self.initial_state and not replicate)
        self.trends, self.endogenous_prior = on["observation_trends"], on["endogenous_prior"]
        self.shocks = _shock_arrays(est) if on["heteroskedastic_filter"] else None
        if self.endogenous_prior and self.variances == "solution" and order > 3:
            raise NotImplementedError(f"endogenous_prior at order {order}: the pruned state space, which gives the variances of the model, "
                                      "exists at orders 2 and 3 only. Use endogenous_prior_variances = 'first_order' "
                                      "(options_.particle.endogenous_prior_variances in the .mod file), or order <= 3")

    def __bool__(self):
        return bool(self.names)


def _shock_arrays(est):
    try:
        values, scales = heteroskedastic.q_arrays(est.model, est.nobs, int(est.options_first_obs), getattr(est, "first_date", None))
    except ValueError as exc:
        raise EstimationError(str(exc)) from None
    return values[:, :est.nobs], scales[:, :est.nobs]          # (the last column is for the forecast after the sample)


# ----------------------------------------------------------------------------------------------- the states before the sample
def initial_state(est, ys, params, states, mean):
    """``(deviation, named)`` for the variables ``states`` (declaration order): the values of the ``filter_initial_state`` block less the steady
    state, and which states the block names (the others keep the mean they have without it).  None without a block, where the block says
    what holds without it (``mean``: the mean of the states then, less the steady state), and with ``replicate_dynare_bugs``: Dynare
    ignores the block (Dynare bug initial-state-block-ignored)."""
    if est.model.declared.initial_state is None:
        return None
    from .smoother import _initial_state_entries
    dev = est._filter_initial_state(np.asarray(ys, float).ravel(), params)
    named = {i for i, _ in _initial_state_entries(est.model, list(est.model.endo_names), states)}
    dev, named = dev[states], np.array([int(i) in named for i in states], bool)
    if np.array_equal(dev[named], np.asarray(mean, float)[named]) or dynare_bug(
            "initial-state-block-ignored", getattr(est.model, "_replicate_dynare_bugs", False), est.model):
        return None
    return dev, named


# ------------------------------------------------------------------------------------------------ shock variances by period
def shock_covariance(Q, shocks, t):
    """``Q_t``: the covariance matrix of the innovations that move the state from ``t - 1`` to ``t`` (0-based), so that of the first
    observation is ``t = 0``."""
    values, scales = shocks
    return heteroskedastic.qvec(Q, values[:, t:t + 1], scales[:, t:t + 1])[:, :, 0].copy()


def shock_path(Q, shocks):
    """``[Q_0, Q_1, ...]`` over the sample; equal matrices are the same object."""
    seen, out = {}, []
    for t in range(shocks[0].shape[1]):
        key = shocks[0][:, t].tobytes() + shocks[1][:, t].tobytes()
        if key not in seen:
            seen[key] = shock_covariance(Q, shocks, t)
        out.append(seen[key])
    return out


def by_period(path, make):
    """``[make(Q_t)]``, made once per different matrix of :func:`shock_path`."""
    made = {}
    out = []
    for Q in path:
        key = Q.tobytes()
        if key not in made:
            made[key] = make(Q)
        out.append(made[key])
    return out


def reduced_forms(rf, shocks, solve=None):
    """``ReducedForm.path``: the reduced form of every period.  ``solve(Q)`` gives the fields of the decision rule for the agents who
    expect ``Q`` for ever; None: the rules of ``rf`` in all periods."""
    base = dataclasses.replace(rf, path=None)

    def make(Q):
        if np.array_equal(Q, rf.Q):
            return base
        return dataclasses.replace(base, Q=Q) if solve is None else solve(Q)
    return by_period(shock_path(np.asarray(rf.Q, float), shocks), make)


# ------------------------------------------------------------------------------------------------------- endogenous prior
def model_variances(model, dr, Q, observed, order, options):
    """The covariance matrix of the variables ``observed`` (declaration order) in the pruned state space of the solution ``dr`` at
    ``order`` (1, 2 or 3): what the endogenous prior compares with the data."""
    from . import moments as MO
    from .pruned_ss import PrunedStateSpaceMixin
    R = MO._Rules(model, dr)
    o = {"ar": 0, "schur_vec_tol": 1e-11, **{k: options[k] for k in ("qz_criterium", "lyapunov_complex_threshold", "lyapunov_doubling_tol")}}
    try:
        if order == 1:
            V = PrunedStateSpaceMixin._pruned_first_order(R, Q, R.inv_order_var[observed], o, 0, False)["Var_y"]
        else:
            V = (MO._pruned_order3 if order == 3 else MO._pruned_order2)(R, Q, observed, o)[1]
    except NotImplementedError:                                 # a unit root
        V = np.full((len(observed),) * 2, np.nan)
    if not np.all(np.isfinite(np.diag(V))):
        raise EstimationError("Endogenous prior not supported with non-stationary models")       # as dsge_likelihood.m
    return V


def finite_sample_model(model, dr, Q, observed, order, names):
    """The solution as :func:`pydyn.endogenous_prior.EndogenousPrior.expected` takes it (order 1, 2 or 3)."""
    from . import moments as MO, pruned_moments as PM
    R, Q = MO._Rules(model, dr), np.asarray(Q, float)
    if order == 1:
        s, r = R.index_states, R.inv_order_var[observed]
        return PM.linear_of_rules(R.ghx[s], R.ghu[s], R.ghx[r], R.ghu[r], Q, names)
    return (PM.PrunedOrder3 if order == 3 else PM.PrunedOrder2)(R, Q, observed, names)


def endogenous_log_prior(est, dr, Q, H, Y, order, variances="solution"):
    """The term of the log posterior for the data ``Y`` (observables x periods, without the trend)."""
    order = 1 if variances == "first_order" else order
    return est._endo_prior.log_density(Y, lambda: model_variances(est.model, dr, Q, est._obs_decl, order, est.options),
                                       lambda: finite_sample_model(est.model, dr, Q, est._obs_decl, order, est.varobs), H)
