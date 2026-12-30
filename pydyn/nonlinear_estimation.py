# This file is part of pydyn. It follows matlab/estimation/non_linear_dsge_likelihood.m,
# matlab/estimation/check_particle_filter_options.m, the particle branches of
# matlab/estimation/{dynare_estimation_1, dynare_estimation_init, select_qz_criterium_value}.m and
# matlab/kalman_transition_matrix.m of Dynare 7.2 (Copyright (C) Dynare Team, GPL-3.0-or-later),
# modified in 2026.
# Released under the GNU General Public License, version 3 or later; see LICENSE. No warranty.
"""Estimation of second- and higher-order approximated models with Dynare's nonlinear filters.

:class:`NonlinearEstimation` is :class:`pydyn.estimation.Estimation` (data, priors, bounds,
parameter mapping, posterior mode, Hessian, Metropolis-Hastings) with the likelihood of
``non_linear_dsge_likelihood.m``: the model is solved at ``order`` (2: the order-2 algorithm in force; 3 and above:
Dynare's k-order solver), reduced to the state and observed variables, and one of the filters of
:mod:`pydyn.nonlinear_filters` is run (the transition: ``local_state_space_iteration_2`` at order 2, Dynare's
``local_state_space_iteration_3`` MEX file at order 3, pruned or not, and ``local_state_space_iteration_k`` above 3,
where Dynare 7.2 passes zero shocks of the wrong size: see ``nonlinear_filters.iterate_law_of_motion``):

* ``sis`` (default): sequential importance (bootstrap) particle filter;
* ``apf``: auxiliary particle filter;
* ``cpf``: conditional particle filter (sigma-point proposal per particle);
* ``gf``: Gaussian filter (``proposal_approximation`` and ``distribution_approximation``:
  ``unscented`` (default), ``cubature`` or ``montecarlo``);
* ``nlkf``: nonlinear (sigma-point) Kalman filter;
* ``gmf``: Gaussian mixture (Gaussian sum) filter.
* ``enkf`` (pydyn only, order 2, pruned): the ensemble Kalman filter of :mod:`pydyn.enkf`, which also handles missing
  observations and has a smoother.  Options ``enkf_members``, ``enkf_update``, ... (docs/OBC_ENKF.md); in a .mod file
  ``options_.particle.enkf = true;`` and ``options_.particle.enkf_members = 400;``.

The defects of Dynare 7.2's filters are corrected by default (``replicate_dynare_bugs`` reproduces them); missing observations
(NaN in the data) are accepted, which Dynare refuses at order > 1. See docs/NONLINEAR_FILTERS.md: which filter to use, accuracy,
missing data and temporal aggregates.

Options are read from the ``estimation`` command (``filter_algorithm``, ``number_of_particles``,
``resampling`` = systematic/none/generic, ``resampling_threshold``, ``resampling_method`` =
kitagawa/stratified/smooth, ``proposal_approximation``, ``distribution_approximation``,
``cpf_weights``, ``nonlinear_filter_initialization`` 1 or 3, ``particle_filter_options`` with
``pruning``, ``unscented_alpha``/``beta``/``kappa``, ``initial_state_prior_std``) and can be given as
keyword arguments with the same names.

Random numbers: as Dynare, every likelihood evaluation starts the filter's random numbers afresh
(``set_dynare_seed_local_options([], false, 'default')``), so the particle likelihood is a
deterministic function of the parameters (common random numbers) and the optimisers and the
Metropolis-Hastings sampler of :class:`~pydyn.estimation.Estimation` work unchanged. ``rng='octave'``
(default) draws Octave's numbers for seed 0, so the likelihood equals Dynare's under Octave;
``rng='numpy'`` uses numpy's generator; ``particle_seed`` changes the seed of either.

Refused (``NotImplementedError``): ``particle.pruning`` above order 3 (an error in Dynare), OccBin constraints, ``loglinear`` (Dynare
refuses it too), ``dsge_var`` (Dynare's likelihood is then the linear one) and ``prefilter`` (Dynare refuses it too), with
``replicate_dynare_bugs`` also missing observations, ``observation_trends``, ``heteroskedastic_filter`` and what Dynare 7.2 does not implement,
``resampling_method`` residual/multinomial (Dynare stops: "Unknown sampling method!"), and the
combinations of options with which Dynare's code stops with an error.

Extensions of pydyn (:mod:`pydyn.nonlinear_options`): ``observation_trends``, ``heteroskedastic_filter`` (with the setting
``heteroskedastic_expectations``) and ``endogenous_prior`` (with ``endogenous_prior_variances``), which Dynare 7.2 has at order 1 only.
"""
from __future__ import annotations

import math

import numpy as np

from . import kalman
from . import obc_options as _op
from . import nonlinear_filters as nlf
from . import nonlinear_options as nlo
from .estimation import Estimation, EstimationError, _Rejected, _ispd, _pd_penalty, note_unused_lik_init, steady_state_introduced_nan
from .korder import KOrderError, k_order
from .nonlinear_filters_corrected import semidefinite_root
from .perturbation import SolverOptionError, dr_ordering
from .dynare_bugs import dynare_bug, warn_outer
from .octave_rng import make_stream
from .steady import SteadyStateError, steady_state

#: non_linear_dsge_likelihood.m (line 89): the info codes whose info(2) is the penalty (0.1 if it is not finite); 0.1 for the others
_PENALTY_FROM_INFO2 = (3, 4, 5, 6, 19, 20, 21, 23, 26, 81, 84, 85)

__all__ = ["NonlinearEstimation", "particle_options"]

#: keyword names accepted for the options of options_.particle (preprocessor names and manual names)
_MIXTURES = ("mixture_state_variables", "mixture_structural_shocks", "mixture_measurement_shocks")
_PARTICLE_KEYS = {
    "filter_algorithm", "number_of_particles", "resampling", "resampling_threshold", "resampling_method",
    "proposal_approximation", "distribution_approximation", "cpf_weights", "nonlinear_filter_initialization",
    "particle_filter_options", "initial_state_prior_std", "unscented_alpha", "unscented_beta",
    "unscented_kappa", "particle_pruning", *_MIXTURES,
}


def _components(name, v, least):
    """A number of components of the Gaussian mixture filter."""
    x = float(v)
    if x != round(x) or x < least:
        raise EstimationError(f"check_particle_filter_options:: the {name} option takes a positive integer (got {v})")
    return int(x)


def _flag_group(opts, group):
    """The option set to true among the mutually exclusive flags ``particle.<group>.*``."""
    on = [k.split(".")[-1] for k, v in opts.items() if k.startswith(f"particle.{group}.") and v]
    return on[-1] if on else None


def _parse_key_values(s):
    """``read_key_value_string``: "'key', value, 'key', value" with numbers or true/false."""
    s = s.replace("''", "'")
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if len(parts) % 2:
        raise EstimationError("read_key_value_string: Wrong number of Key-Value pairs!")
    out = {}
    for k, v in zip(parts[0::2], parts[1::2]):
        k = k.strip("'\"")
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v.strip("'\"")
    return out


def particle_options(raw: dict, replicate: bool = False) -> tuple[nlf.ParticleOptions, dict]:
    """Split estimation options into :class:`~pydyn.nonlinear_filters.ParticleOptions` (as
    ``check_particle_filter_options.m``) and the remaining options."""
    po = nlf.ParticleOptions()
    rest = {}
    pfo = None
    # .mod-file names (particle.*) first, then their flag groups, then keyword names (which win)
    items = sorted(raw.items(), key=lambda kv: 0 if kv[0].startswith("particle.") else 1)
    for k, v in items:
        if isinstance(v, (list, tuple)) and len(v) == 1:
            v = v[0]
        if k.startswith("particle."):
            sub = k[len("particle."):]
            if sub == "filter_algorithm":
                po.filter_algorithm = str(v)
            elif sub == "number_of_particles":
                po.number_of_particles = int(v)
            elif sub == "resampling.threshold":
                po.resampling_threshold = float(v)
            elif sub == "initialization":
                po.initialization = int(v)
            elif sub == "pruning":
                po.pruning = bool(v)
            elif sub == "particle_filter_options":
                pfo = v
            elif sub in ("unscented.alpha", "unscented.beta", "unscented.kappa"):
                setattr(po, sub.replace(".", "_"), float(v))     # options_.particle.unscented.*, unchecked as in Dynare
            elif sub in _MIXTURES:                               # 0 structural shocks: one component around their mean
                setattr(po, sub, _components(sub, v, int(sub == "mixture_state_variables")))
            elif sub == "initial_state_prior_std":
                po.initial_state_prior_std = float(v)
            elif sub == "status":
                pass
            elif sub.split(".")[0] in ("resampling", "proposal_approximation", "distribution_approximation",
                                       "cpf_weights_method"):
                pass                                   # flag groups, below
            else:
                raise NotImplementedError(f"particle option {k} is not supported")
        elif k in _PARTICLE_KEYS:
            if k == "particle_filter_options":
                pfo = v
            elif k == "nonlinear_filter_initialization":
                po.initialization = int(v)
            elif k == "number_of_particles":
                po.number_of_particles = int(v)
            elif k == "resampling_threshold":
                po.resampling_threshold = float(v)
            elif k == "particle_pruning":
                po.pruning = bool(v)
            elif k in ("unscented_alpha", "unscented_beta", "unscented_kappa", "initial_state_prior_std"):
                setattr(po, k, float(v))
            elif k in _MIXTURES:
                setattr(po, k, _components(k, v, int(k == "mixture_state_variables")))
            elif k == "cpf_weights":
                po.cpf_weights = str(v)
            else:
                setattr(po, k, str(v))
        else:
            rest[k] = v
    keyword_set = {k for k in raw if k in _PARTICLE_KEYS}
    if "resampling" not in keyword_set and any(k.startswith("particle.resampling.status.") for k in raw):
        # the three flags as the filters read them (sequential_importance_particle_filter.m, lines 112-131): systematic, then generic with
        # the threshold; none moves the particles in a period without resampling
        on = {k: bool(np.all(raw.get("particle.resampling.status." + k, k == "systematic"))) for k in ("systematic", "generic", "none")}
        po.resampling = "systematic" if on["systematic"] else "generic" if on["generic"] or not on["none"] else "none"
        po.move_without_resampling = on["none"]
        if not any(on.values()):                       # no resampling, and nobody moves the particles of sis
            po.resampling_threshold = 0.0
    for group, attr in (("resampling.method", "resampling_method"),
                        ("proposal_approximation", "proposal_approximation"),
                        ("distribution_approximation", "distribution_approximation"),
                        ("cpf_weights_method", "cpf_weights")):
        val = _flag_group(raw, group)
        kw = {"resampling_method": "resampling_method", "cpf_weights": "cpf_weights",
              "proposal_approximation": "proposal_approximation",
              "distribution_approximation": "distribution_approximation"}[attr]
        if val is not None and kw not in keyword_set:
            setattr(po, attr, val)
    if pfo:
        for k, v in (_parse_key_values(pfo) if isinstance(pfo, str) else dict(pfo)).items():
            if k == "pruning":
                if not isinstance(v, bool):
                    raise EstimationError("check_particle_filter_options:: the pruning options takes only true or false")
                po.pruning = v
            elif k in ("unscented_alpha", "unscented_beta", "unscented_kappa", "initial_state_prior_std"):
                negative_kappa = k == "unscented_kappa" and not replicate    # Dynare's check refuses it, pydyn accepts it
                if (k in ("unscented_alpha", "initial_state_prior_std") and v <= 0) or (v < 0 and not negative_kappa):
                    raise EstimationError(f"check_particle_filter_options:: the {k} option takes a positive argument")
                setattr(po, k, float(v))
            elif k in _MIXTURES:
                setattr(po, k, _components(k, v, 1))
            else:
                raise NotImplementedError(f"particle_filter_options: {k} is not supported")
    _check(po)
    if po.filter_algorithm == "gmf" and po.mixture_structural_shocks > 1 and not replicate:
        raise NotImplementedError(f"mixture_structural_shocks = {po.mixture_structural_shocks}: mixtures for the structural shocks are not "
                                  "implemented (Dynare 7.2's do not have the covariance matrix of the shocks: gmf-shock-mixture-variance in "
                                  "docs/DYNARE_BUGS.md); mixture_state_variables sets the number of components of the states")
    return po, rest


def _check(po):
    if po.filter_algorithm not in nlf.FILTERS:
        raise EstimationError(f"Estimation: Unknown filter {po.filter_algorithm}")
    if po.resampling not in ("systematic", "none", "generic"):
        raise EstimationError(f"unknown resampling option {po.resampling}")
    if po.resampling_method not in ("kitagawa", "stratified", "smooth"):
        raise NotImplementedError(f"resampling_method={po.resampling_method}: Dynare 7.2 stops with 'Unknown "
                                  "sampling method!' (resample.m only has kitagawa, stratified and smooth)")
    for name in ("proposal_approximation", "distribution_approximation"):
        if getattr(po, name) not in ("unscented", "cubature", "montecarlo"):
            raise EstimationError(f"unknown {name} {getattr(po, name)}")
    if po.cpf_weights not in ("amisanotristani", "murrayjonesparslow"):
        raise EstimationError(f"unknown cpf_weights {po.cpf_weights}")
    if po.initialization not in (1, 2, 3):
        raise EstimationError("Unknown initialization option!")
    if po.pruning and po.filter_algorithm in ("gf", "nlkf", "cpf"):
        name = {"gf": "gaussian_filter", "nlkf": "nonlinear_kalman_filter", "cpf": "conditional_particle_filter"}
        raise NotImplementedError(f"{name[po.filter_algorithm]}: pruning is not yet implemented (Dynare 7.2 stops too)")
    if po.filter_algorithm == "apf" and po.resampling_method == "smooth":
        raise NotImplementedError("auxiliary_particle_filter: resampling_method=smooth is not supported (Dynare 7.2)")


def _state_path(ghx, ghu, hxx, huu, ghxu, const, yss, y0, ex, pruning, compiled=True):
    """simult_.m at order 2 for the state variables only: (ns, periods + 1), the first column ``y0``.  ``hxx``, ``huu``: half of ghxx, ghuu."""
    from . import _ckernel
    y = _ckernel.state_path2((ghx, ghu, hxx, huu, ghxu), const, yss, y0, ex, pruning) if compiled else None
    if y is not None:
        return y
    y = np.zeros((len(y0), len(ex) + 1))
    y[:, 0] = y0
    y1 = np.array(y0, float)
    for i in range(1, len(ex) + 1):
        u = ex[i - 1]
        if pruning:
            yh1 = y1 - yss
            yh2 = y[:, i - 1] - yss
        else:
            yh1 = yh2 = y[:, i - 1] - yss
        y[:, i] = (const + ghx @ yh2 + ghu @ u + hxx @ np.multiply.outer(yh1, yh1).ravel()
                   + huu @ np.multiply.outer(u, u).ravel() + ghxu @ np.multiply.outer(yh1, u).ravel())
        if pruning:
            y1 = yss + ghx @ yh1 + ghu @ u
    return y


class NlkfSpreadAdvice(UserWarning):
    """Advice, not a fault: Dynare's default sigma points of ``nlkf`` are spread very wide on a large model."""


def _check_unscented_spread(po, states, shocks, replicate):
    """The bound on a negative ``unscented_kappa``, and the advice on ``nlkf`` with Dynare's defaults on a large model
    (docs/NONLINEAR_FILTERS.md#nlkf-large-models)."""
    n = states + shocks
    # nlkf draws its points jointly over states and shocks; the other filters also over either alone
    smallest, what = (n, "states and shocks") if po.filter_algorithm == "nlkf" else (min(states, shocks), "states or shocks")
    if po.unscented_kappa < 0 and not po.unscented_kappa > -smallest:
        raise EstimationError(f"unscented_kappa = {po.unscented_kappa:g} must be greater than -{smallest}, minus the number "
                              f"of {what} ({states} states, {shocks} shocks): the sigma points do not exist otherwise")
    if (not replicate and po.filter_algorithm == "nlkf" and po.proposal_approximation == "unscented" and n >= 6
            and po.unscented_alpha == 1.0 and po.unscented_kappa == 1.0):
        warn_outer(f"nlkf with {states} states and {shocks} shocks and Dynare's default unscented_kappa = 1: the sigma points "
                   f"are spread very wide, which can bias the likelihood. unscented_kappa = {3 - n} (that is 3 - {n}) is "
                   f"usually closer. With values Dynare allows, the same points and weights are unscented_alpha = "
                   f"sqrt(3/{n + 1}) = {math.sqrt(3 / (n + 1)):.10g}, unscented_beta = 1 + 3/{n + 1} = {1 + 3 / (n + 1):.10g}, "
                   f"unscented_kappa = 1. See docs/NONLINEAR_FILTERS.md#nlkf-large-models.", NlkfSpreadAdvice)


class MissingObservationsNote(UserWarning):
    """Information, not a fault: the data of an order > 1 estimation have missing observations, which Dynare refuses."""


def _refuse_as_dynare(po, missing):
    """What Dynare 7.2 refuses or cannot do and pydyn's default can: refused with ``replicate_dynare_bugs``."""
    if po.filter_algorithm == "enkf":            # not in Dynare: nothing to reproduce
        return
    if missing:
        raise NotImplementedError("initial_estimation_checks:: particle filtering does not support missing observations "
                                  "(Dynare 7.2; leave replicate_dynare_bugs out to use pydyn's filters, which handle them)")
    if po.filter_algorithm == "cpf" and po.cpf_weights == "murrayjonesparslow" and po.proposal_approximation != "unscented":
        raise NotImplementedError("cpf_weights=murrayjonesparslow with proposal_approximation=cubature or montecarlo: "
                                  "Dynare 7.2 uses a (points x points) matrix as the predicted state variance there")


def _chol_ok(V):
    """``[~, flag] = chol(V); flag == 0`` (non_linear_dsge_likelihood.m, info 201): Octave's chol (reference dpotrf) in
    Octave mode, numpy's otherwise."""
    from . import reflapack as _rl
    V = np.atleast_2d(np.asarray(V, float))
    if V.size == 0:
        return True
    if _rl.exact():
        return _rl.chol(V)[1] == 0
    return _ispd(V)


def _octave_cov(x):
    """``cov(x')`` of the rows of ``x`` (variables) in Octave's order of operations, as ``_ckernels/kalman.c``'s
    ``pydyn_simult2_cov``: sequential sums for the means and the cross products, then the division by ``n - 1``."""
    x = np.asarray(x, float)
    ns, cnt = x.shape
    mu = np.cumsum(x, axis=1)[:, -1] / cnt
    xc = x - mu[:, None]
    cov = np.empty((ns, ns))
    for j in range(ns):
        for i in range(j + 1):
            cov[i, j] = cov[j, i] = np.cumsum(xc[i] * xc[j])[-1]
    return cov / (cnt - 1)


class NonlinearEstimation(Estimation):
    """Estimation of a second- or higher-order approximated model with a nonlinear filter (``estimation(order=k,
    ...)``, ``k >= 2``, in Dynare). Parameters are those of :class:`pydyn.estimation.Estimation`, the particle
    options (see the module docstring), ``rng`` ('octave', 'numpy', a stream factory or stream) and
    ``particle_seed`` (default 0, Dynare's)."""
    ignores_skewness = "estimation at order > 1 (particle filters)"

    def __init__(self, model, data=None, rng="octave", particle_seed=0, **options):
        if getattr(model, "occbin_constraints", None):
            raise NotImplementedError("OccBin constraints with a second-order approximation (nonlinear filters) "
                                      "are not a Dynare feature")
        raw = dict(model.options.get("estimation", {}))
        raw.update(options)
        order = raw.pop("order", 2)
        order = int(order[0] if isinstance(order, (list, tuple)) else order)
        if order == 1:
            raise EstimationError("order=1: use pydyn.Estimation (Kalman filter); nonlinear filters need order >= 2")
        if order < 1:
            raise EstimationError("the order of the Taylor approximation cannot be 0")
        if order > model.max_deriv_order:
            raise EstimationError(f"estimation at order {order}: the preprocessor output only has derivatives up to order "
                                  f"{model.max_deriv_order}")
        native = (getattr(model, "matlab_options", None) or {}).get("particle", {})
        native = dict(native) if hasattr(native, "get") else {}
        # pydyn.dynare merges the MATLAB lines before the command into its options
        native.update({k[len("particle."):]: raw.pop(k) for k in list(raw) if k.startswith("particle.enkf")})
        # the keyword wins, then options_.particle.enkf = true, then the estimation line (particle.filter_algorithm)
        chosen = raw.get("filter_algorithm", raw.get("particle.filter_algorithm", ""))
        chosen = chosen[0] if isinstance(chosen, (list, tuple)) and len(chosen) == 1 else chosen
        use_enkf = str(chosen).strip("'\"") == "enkf" or \
            ("filter_algorithm" not in options and _op.parse_flag(native.get("enkf", False), "particle.enkf"))
        given = {k: raw.pop(k) for k in list(raw) if k.startswith("enkf_")}
        if use_enkf:
            from . import enkf as _en
            raw.pop("filter_algorithm", None)
            raw.pop("particle.filter_algorithm", None)
            merged = dict({k: _op.scalar(v, k) for k, v in native.items() if k.startswith("enkf_")}, **given)
            self.enkf_options = _en.settings(merged, "enkf_")
            if order != 2:
                raise NotImplementedError("filter_algorithm='enkf' is available at order 2 only")
        elif given or any(k.startswith("enkf_") for k in native):
            raise ValueError("enkf_* are options of filter_algorithm='enkf'")
        chosen_settings = nlo.settings(raw, native)
        po, rest = particle_options(raw, getattr(model, "_replicate_dynare_bugs", False))
        if use_enkf:
            po.filter_algorithm = "enkf"
        if order > 3 and po.pruning:
            # dynare_estimation_init.m (before initial_estimation_checks.m says the same)
            raise EstimationError("Higher order nonlinear filters are not compatible with pruning option.")
        self.model_pruning = bool(rest.pop("pruning", False))      # options_.pruning
        if po.filter_algorithm == "cpf" and self.model_pruning:
            raise NotImplementedError("filter_algorithm=cpf with the pruning option: Dynare 7.2 stops with an error "
                                      "(iterate_law_of_motion called with pruning but without the pruned states)")
        if rest.get("loglinear"):
            raise NotImplementedError("non_linear_dsge_likelihood: It is not possible to use a non linear filter "
                                      "with the option loglinear!")
        dv = rest.get("dsge_var")
        if dv is not None and dv is not False:
            raise NotImplementedError("dsge_var with order=2: Dynare 7.2 then evaluates the linear DSGE-VAR likelihood "
                                      "(dsge_var_likelihood takes precedence over the nonlinear filters); not supported")
        nlo.check_settings_used(options, rest)
        if rest.get("prefilter"):
            raise NotImplementedError("initial_estimation_checks:: particle filtering does not support the prefilter option "
                                      "(Dynare 7.2 stops here)")
        user_qz = rest.get("qz_criterium")
        if user_qz is None:
            from .options import matlab_option
            user_qz = matlab_option(model, "qz_criterium")
        saved = model.options.get("estimation")
        self._mod_option_names = set(saved or ())
        model.options["estimation"] = {}
        try:
            super().__init__(model, data, order=1, **rest)
        finally:
            if saved is None:
                model.options.pop("estimation", None)
            else:
                model.options["estimation"] = saved
        self.options["order"] = order
        self.order = order
        note_unused_lik_init(self.options, f"estimation at order {order}",
                             "the ensemble filter starts from the unconditional distribution" if use_enkf else
                             "the option nonlinear_filter_initialization sets the initial covariance matrix of the nonlinear filters")
        if use_enkf and po.initialization != 1:
            warn_outer(f"nonlinear_filter_initialization = {po.initialization} has no effect with filter_algorithm='enkf': the ensemble starts from the "
                       "unconditional distribution.", UserWarning)
        self.particle = po
        self.rng, self.particle_seed = rng, particle_seed
        #: observation_trends, heteroskedastic_filter and endogenous_prior as this estimation honours them
        self.extensions = nlo.Extensions(self, order, chosen_settings)
        self._solved = None               # (theta, dr, Q, params) of the last solution, for the endogenous prior and the trends
        if getattr(model, "_replicate_dynare_bugs", False):
            _refuse_as_dynare(po, self.missing)
        elif self.missing:
            warn_outer("the data have missing observations: pydyn's nonlinear filters use the observed series of each period (Dynare "
                       "refuses missing observations at order > 1). A low-frequency aggregate of a high-frequency variable needs an "
                       "accumulator variable in the model: see docs/NONLINEAR_FILTERS.md.", MissingObservationsNote)
        # select_qz_criterium_value.m (particle filters)
        if po.initialization == 3 and (user_qz is None or float(user_qz) <= 1):
            self.options["qz_criterium"] = 1 + 1e-6
        elif user_qz is None:
            self.options["qz_criterium"] = 1 - 1e-6
        else:
            self.options["qz_criterium"] = float(user_qz)
        m = model
        order_var, _, counts = dr_ordering(m.lead_lag_incidence)
        inv = np.empty(m.n_endo, int)
        inv[order_var] = np.arange(m.n_endo)
        obs_dr = inv[self._obs_decl]
        state_dr = np.arange(counts["nstatic"], counts["nstatic"] + counts["npred"] + counts["nboth"])
        self._k2 = np.union1d(obs_dr, state_dr)                     # dr.restrict_var_list (0-based)
        self._mf0 = np.searchsorted(self._k2, state_dr)              # bayestopt_.mf0
        _check_unscented_spread(po, len(state_dr), m.n_exo, getattr(model, "_replicate_dynare_bugs", False))
        self._mf1 = np.searchsorted(self._k2, obs_dr)                # bayestopt_.mf1
        self._order_var = order_var
        self.filter = nlf.FILTERS.get(po.filter_algorithm)        # None: the ensemble Kalman filter
        if po.pruning:
            nlf.warn_mex_pruning(m.n_exo, len(state_dr))
        self.last_filter = f"nonlinear ({po.filter_algorithm})"
        self.last_result = None
        self.global_rng = None            # the run's Octave generator pair (OctaveRandom); initialization=2 draws from it
        self.k_order_solver = False       # options_.k_order_solver when the likelihood runs (resol: k_order_pert at order 2)

    # ------------------------------------------------------------------ reduced form
    def reduced_form(self, theta) -> nlf.ReducedForm:
        """Second-order reduced form and initial state distribution at ``theta`` (the ReducedForm
        of ``non_linear_dsge_likelihood.m``); raises ``_Rejected`` with Dynare's info codes."""
        theta = np.asarray(theta, float)
        Q, Hm = self.covariances(theta)
        m = self.model
        try:
            ys, params = steady_state(m, self.model_params(theta))
        except SteadyStateError as exc:
            raise _Rejected(f"steady state: {exc}", 20) from None
        params = np.array(params, float)
        if steady_state_introduced_nan(m, self.model_params(theta), params):
            raise _Rejected("the steady-state computation made a parameter NaN", 24)
        dr = self._rules(theta, ys, params, Q)
        self._solved = (theta.tobytes(), dr, Q, params)
        rf = self._restricted_rules(dr, ys, Q, Hm)
        rf.params = params
        mf0, k2 = self._mf0, self._k2
        g = {"ghx": rf.ghx, "ghu": rf.ghu}
        po = self.particle
        po.replicate_bugs = rf.replicate_bugs
        shocks = self.extensions.shocks
        if shocks is not None:
            solve = None
            if self.extensions.permanent:         # the agents expect the variances of the period for ever: same steady state
                solve = lambda Qt: self._restricted_rules(self._rules(theta, ys, params, Qt), ys, Qt, Hm)   # noqa: E731
            path = nlo.reduced_forms(rf, shocks, solve)
            rf.path = path if any(r.Q is not path[0].Q for r in path) or not np.array_equal(path[0].Q, Q) else None
        rf.StateVectorMean = rf.constant[mf0].copy()
        if self.extensions.initial_state:         # filter_initial_state: the mean of the named states, all of it of first order
            start = nlo.initial_state(self, ys, params, self._order_var[k2][mf0], rf.StateVectorMean - rf.state_variables_steady_state)
            if start is not None:
                rf.first_order_mean = rf.state_variables_steady_state + start[0]
                rf.StateVectorMean = np.where(start[1], rf.first_order_mean, rf.StateVectorMean)
        if po.initialization == 1:
            # kalman_transition_matrix(dr, restrict_var_list, restrict_columns); lyapunov_symm
            A = np.zeros((len(k2), len(k2)))
            A[:, mf0] = g["ghx"]
            B = g["ghu"]
            from . import reflapack as _rl
            if _rl.exact():                      # B*Q*B' and lyapunov_symm.m with Octave's operators
                V = kalman.lyapunov_symm_octave(A, _rl.mtimes(_rl.mtimes(B, Q), B, tb=True), self.options["qz_criterium"],
                                                self.options["lyapunov_complex_threshold"])
            else:
                V = kalman.lyapunov_symm(A, B @ Q @ B.T, self.options["qz_criterium"],
                                         self.options["lyapunov_complex_threshold"])
            rf.StateVectorVariance = V[np.ix_(mf0, mf0)]
        elif po.initialization == 2:
            # a 5000-period simulation (simult.m) from the global stream; the covariance of periods 2001:5000
            rf.StateVectorVariance = self._simulated_state_variance(rf, Q, dr)
        else:
            rf.StateVectorVariance = po.initial_state_prior_std * np.eye(len(mf0))
        V = rf.StateVectorVariance
        if not np.all(np.isfinite(V)) or not _chol_ok(V) and (
                semidefinite_root(V) is None or dynare_bug("nonlinear-singular-initial-covariance", rf.replicate_bugs)):
            raise _Rejected("the initial state covariance matrix is not positive definite (info 201)", 201)
        return rf

    def _restricted_rules(self, dr, ys, Q, Hm) -> nlf.ReducedForm:
        """The rows of the decision rule ``dr`` the filters need, without the initial distribution."""
        order, k2 = self.order, self._k2
        names = ("ghx", "ghu", "ghxx", "ghuu", "ghxu") + (("ghxxx", "ghuuu", "ghxxu", "ghxuu", "ghxss", "ghuss")
                                                         if order == 3 else ())
        g = {k: np.asarray(dr[k], float)[k2] for k in names}
        if not all(np.all(np.isfinite(v)) for v in g.values()):
            raise _Rejected("the decision rule contains NaN or Inf", 6)
        ghs2 = np.asarray(dr["ghs2"], float).ravel()[k2]
        mf0 = self._mf0
        yss = np.asarray(ys, float)[self._order_var[k2]]
        rf = nlf.ReducedForm(**g, ghs2=ghs2, steadystate=yss, constant=yss + 0.5 * ghs2,
                             state_variables_steady_state=yss[mf0], mf0=mf0, mf1=self._mf1, Q=Q, H=Hm, order=order)
        rf.replicate_bugs = bool(getattr(self.model, "_replicate_dynare_bugs", False))
        if order > 3:
            self._k_order_reduced_form(rf, dr)
        return rf

    def _rules(self, theta, ys, params, Q):
        """``compute_decision_rules`` at ``theta``: order 2 by the order-2 algorithm in force, order 3 and above by the k-order
        solver (the preprocessor sets ``k_order_solver`` for ``order >= 3``); raises ``_Rejected``."""
        try:
            if self.order == 2:
                from .second_order import order2_rules
                return order2_rules(self.model, solver="korder" if self.k_order_solver else None, ys=np.asarray(ys, float),
                                    params=params, pruning=False, loglinear=False,
                                    qz_criterium=self.options["qz_criterium"], Sigma_e=Q)
            return k_order(self.model, order=self.order, ys=np.asarray(ys, float), params=params,
                           pruning=self.model_pruning, loglinear=False, qz_criterium=self.options["qz_criterium"], Sigma_e=Q)
        except SolverOptionError:                 # an error() of Dynare's (KOrderOptionError included): stops the run
            raise
        except KOrderError as exc:
            # a failure to solve at this draw, with the info code of Dynare's path: k_order_pert.m turns every error of the k-order
            # library (Blanchard-Kahn included) into info 9; stochastic_solvers.m + dyn_first_order_solver.m report their own
            # codes (8, 10, 11, 12; 3, 4, 5, ... with info(2)); non_linear_dsge_likelihood.m takes info(2) as the penalty for
            # the codes of _PENALTY_FROM_INFO2 and 0.1 for the others
            info = exc.info
            if self.k_order_solver or self.order >= 3:
                code, pen = 9, 0.1
            elif info is None:                   # the library standing in for Dynare's MATLAB path: dyn_first_order_solver.m's codes
                code, pen = self._bk_penalty(theta)
            else:
                code = int(info[0])
                i2 = float(info[1]) if len(info) > 1 else float("nan")
                pen = i2 if code in _PENALTY_FROM_INFO2 and np.isfinite(i2) else 0.1
            raise _Rejected(f"solution: {exc}", code, pen) from None

    def _k_order_reduced_form(self, rf, dr):
        """non_linear_dsge_likelihood.m, ``options_.order > 3``: ``ReducedForm.use_k_order_solver``, ``dr`` and
        ``udr = folded_to_unfolded_dr(dr, M_, options_)`` for local_state_space_iteration_k."""
        cnt = dr["_counts"]
        n = self.model.n_endo
        kM = {"nstatic": float(cnt["nstatic"]), "npred": float(cnt["npred"]), "nboth": float(cnt["nboth"]),
              "nfwrd": float(cnt["nfwrd"]), "exo_nbr": float(self.model.n_exo)}
        kopt = {"order": float(self.order), "threads": {"local_state_space_iteration_k": 1.0}}
        kdr = {"order_var": (np.asarray(dr["order_var"], float) + 1).reshape(-1, 1),
               "ys": np.asarray(dr["ys"], float).reshape(-1, 1),
               "restrict_var_list": (np.asarray(self._k2, float) + 1).reshape(-1, 1)}
        for i in range(self.order + 1):
            kdr[f"g_{i}"] = np.asarray(dr[f"g_{i}"], float).reshape(n, -1, order="F")
        from . import reflapack as _rl
        udr = None                        # the blocks of _pfold.py read the folded tensors: unfolded only if they are needed after all
        if not _rl.regroup() or not all(np.isfinite(kdr[f"g_{i}"]).all() for i in range(self.order + 1)):
            try:
                udr = nlf.unfolded_dr(kdr, kM, kopt)
            except nlf.NonlinearFilterError as exc:
                raise _Rejected(str(exc), 9) from None
        rf.use_k_order_solver = True
        rf.k_dr, rf.k_udr, rf.k_M, rf.k_options = kdr, udr, kM, kopt

    def full_order2_rules(self, theta):
        """The second-order decision rule of all variables (``resol`` at ``theta``, for the posterior IRFs) and the shock
        covariance matrix: ``(dr, Q)``; raises ``_Rejected`` as :meth:`reduced_form` does."""
        from .second_order import order2_rules
        theta = np.asarray(theta, float)
        Q, _ = self.covariances(theta)
        m = self.model
        try:
            ys, params = steady_state(m, self.model_params(theta))
        except SteadyStateError as exc:
            raise _Rejected(f"steady state: {exc}", 20) from None
        params = np.array(params, float)
        if steady_state_introduced_nan(m, self.model_params(theta), params):
            raise _Rejected("the steady-state computation made a parameter NaN", 24)
        dr = self._rules(theta, ys, params, Q)
        self._solved = (theta.tobytes(), dr, Q, params)
        return dr, Q

    def period_rules(self, theta, dr, Q):
        """``[(dr, Q)]`` of every period with ``heteroskedastic_filter`` (``dr``, ``Q``: the normal ones, of :meth:`full_order2_rules`), or
        None.  Used by the ensemble filter; the other filters read :attr:`~pydyn.nonlinear_filters.ReducedForm.path`."""
        ex = self.extensions
        if ex.shocks is None:
            return None
        params = self._solution_at(theta)[2]

        def rules(Qt):
            if not ex.permanent or np.array_equal(Qt, Q):
                return dr, Qt
            return self._rules(theta, np.asarray(dr["ys"], float).ravel(), params, Qt), Qt
        return nlo.by_period(nlo.shock_path(np.asarray(Q, float), ex.shocks), rules)

    def _solution_at(self, theta):
        """``(dr, Q, params)`` at ``theta``: those of the likelihood just evaluated there, or a new solution."""
        theta = np.asarray(theta, float)
        if self._solved is None or self._solved[0] != theta.tobytes():
            self.full_order2_rules(theta)
        return self._solved[1:]

    def _data_without_trend(self, params):
        """The data (observables x periods), less the ``observation_trends`` at these parameters."""
        return self.data.T - self._trend(params, self.nobs) if self.extensions.trends else self.data.T

    def _endogenous_prior(self, theta):
        """The log density :meth:`log_posterior` adds with ``endogenous_prior`` (pydyn.nonlinear_options)."""
        ex = self.extensions
        if not ex.endogenous_prior:                  # replicate_dynare_bugs: ignored, as non_linear_dsge_likelihood.m does
            return 0.0
        dr, Q, params = self._solution_at(theta)
        self._solved = None                          # (the calibration may change before the next call at the same theta)
        _, H = self.covariances(np.asarray(theta, float))
        return nlo.endogenous_log_prior(self, dr, Q, H, self._data_without_trend(params), self.order, ex.variances)

    def _start_state_steady(self, rf):
        """The state variables' steady state at the initial values of the estimated parameters (what Dynare's
        ``oo_.steady_state`` holds during the estimation)."""
        if getattr(self, "_ys_start", None) is None:
            try:
                ys0, _ = steady_state(self.model, self.model_params(self.x0))
            except SteadyStateError as exc:
                raise _Rejected(f"steady state at the initial values: {exc}", 20) from None
            self._ys_start = np.asarray(ys0, float)[self._order_var[self._k2]][self._mf0]
        return self._ys_start

    def _start_steady_full(self):
        """``endo_steady_state`` of the likelihood (the steady state at the initial values of the estimated parameters)."""
        if getattr(self, "_ys_start_full", None) is None:
            try:
                ys0, _ = steady_state(self.model, self.model_params(self.x0))
            except SteadyStateError as exc:
                raise _Rejected(f"steady state at the initial values: {exc}", 20) from None
            self._ys_start_full = np.asarray(ys0, float)
        return self._ys_start_full

    @staticmethod
    def _not_finite(y, pruning, rf):
        """The test for exploding simulations: Dynare 7.2 lets infinite values pass with pruning."""
        if np.any(np.isnan(y)):
            return True
        return bool(np.any(np.isinf(y))) and not (
            pruning and dynare_bug("particle-initialization-2-finite-check", rf.replicate_bugs))

    def _simulated_state_variance(self, rf, Q, dr=None, start=None, start_full=None):
        """``non_linear_dsge_likelihood.m``, ``nonlinear_filter_initialization=2``: ``simult`` over 5000 periods at order 2
        (pruned if ``particle.pruning``), shocks ``randn(nxs, 5000)' * chol(Sigma_e)`` drawn from the global stream
        (row-wise, column-major fill), ``cov`` of the state variables over periods 2001:5000. The recursion of simult_.m
        for the state variables only (they do not depend on the other variables), on the restricted reduced form.
        The simulation starts at the steady state passed to the likelihood (``endo_steady_state``: that of the initial
        values of the estimated parameters, not of ``theta``), as Dynare.  ``start``/``start_full`` replace it (the online
        filter simulates from the steady state at its own parameters)."""
        from .octave_rng import OctaveRandom
        if self.global_rng is None:
            self.global_rng = OctaveRandom(0)
        pruning = bool(self.particle.pruning)
        mf0 = rf.mf0
        nexo = Q.shape[0]
        periods = 5000
        iv = [i for i in range(nexo) if Q[i, i] != 0]
        ex = np.zeros((periods, nexo))
        from . import reflapack as _rl
        octave = _rl.exact()
        if iv:
            if octave:                                            # chol(Sigma_e) (dpotrf), transpose(randn(nxs, periods))*chol_S
                L, p_ = _rl.chol(Q[np.ix_(iv, iv)])
                if p_:
                    raise _Rejected("chol: the covariance matrix of the shocks is not positive definite", 45)
                ex[:, iv] = _rl.mtimes(self.global_rng.randn((len(iv), periods)).T, L)
            else:
                L = np.linalg.cholesky(Q[np.ix_(iv, iv)]).T          # chol returns the upper factor
                ex[:, iv] = self.global_rng.randn((len(iv), periods)).T @ L
        if self.order >= 3:
            # simult(endo_steady_state, dr, M_, options_) with periods = 5000: simult_.m on the full rule (k_order_simul at
            # order 3 without pruning and above 3, the pruned third-order recursion otherwise)
            from .simulate import simulate
            y = simulate(dr, ex, order=self.order, pruning=pruning, y0=self._start_steady_full() if start_full is None else start_full)
            ysim = y[2000:5000][:, self._order_var[self._k2][mf0]].T
            if self._not_finite(ysim, pruning, rf):
                raise _Rejected("the simulated initial state contains NaN or Inf (info 202)", 202)
            return np.atleast_2d(_octave_cov(ysim) if octave else np.cov(ysim))
        if start is None:
            start = self._start_state_steady(rf)
        if octave:
            from . import _ckernel
            out = _ckernel.simult2_cov(rf.ghx[mf0], rf.ghu[mf0], rf.ghxx[mf0], rf.ghuu[mf0], rf.ghxu[mf0],
                                       rf.constant[mf0], rf.state_variables_steady_state, start, ex,
                                       pruning, 2001, 5000)
            if out is not None:
                cov, path = out
                ysim = path[:, 2001:5001]
                if self._not_finite(ysim, pruning, rf):
                    raise _Rejected("the simulated initial state contains NaN or Inf (info 202)", 202)
                return cov
        ghx, ghu = rf.ghx, rf.ghu[mf0]
        ghxx, ghuu, ghxu = rf.ghxx[mf0], rf.ghuu[mf0], rf.ghxu[mf0]
        ghx = ghx[mf0]
        yss = rf.state_variables_steady_state
        const = rf.constant[mf0]
        y = _state_path(ghx, ghu, 0.5 * ghxx, 0.5 * ghuu, ghxu, const, yss, start, ex, pruning)
        ysim = y[:, 2001:5001]
        if self._not_finite(ysim, pruning, rf):
            raise _Rejected("the simulated initial state contains NaN or Inf (info 202)", 202)
        return np.atleast_2d(np.cov(ysim))

    # ------------------------------------------------------------------ likelihood
    def new_stream(self):
        """The random-number stream of one likelihood evaluation (reset at every evaluation)."""
        return make_stream(self.rng, self.particle_seed)

    def run_filter(self, theta, rng=None):
        """``(LIK, lik, reduced form)`` at ``theta``: minus the log likelihood from period presample+1 and
        the log density of every period. Raises ``_Rejected`` as ``non_linear_dsge_likelihood.m``."""
        theta = np.asarray(theta, float)
        Q, Hm = self.covariances(theta)
        self._check_covariances(Q, Hm)
        rf = self.reduced_form(theta)
        Y = self._data_without_trend(rf.params)
        start = int(self.options["presample"]) + 1
        stream = self.new_stream() if rng is None else rng
        kw = {"model_pruning": self.model_pruning} if self.particle.filter_algorithm == "cpf" else {}
        with np.errstate(all="ignore"):
            LIK, lik = self.filter(rf, Y, start, self.particle, stream, **kw)
        if np.iscomplexobj(LIK) and np.imag(LIK) != 0:
            raise _Rejected("the likelihood is complex (info 46)", 46)
        LIK = float(np.real(LIK))
        if np.isnan(LIK):
            raise _Rejected("the likelihood is NaN (info 45)", 45)
        if np.isinf(LIK):
            raise _Rejected("the likelihood is Inf (info 50)", 50)
        return LIK, lik, rf

    def _minus_loglik(self, theta, return_lik=False):
        if self.particle.filter_algorithm == "enkf":
            from . import enkf_estimation
            res = enkf_estimation.run_smooth(self, theta)
            LIK, lik = res.LIK, res.lik
        else:
            LIK, lik, rf = self.run_filter(theta)
        self.last_result = (LIK, lik)
        if return_lik:
            return LIK, np.asarray(lik)[int(self.options["presample"]):]
        return LIK

    def smoother(self, theta, *args, **kwargs):
        if self.particle.filter_algorithm == "enkf":
            from . import enkf_estimation
            return enkf_estimation.smoother_smooth(self, theta)
        raise NotImplementedError("Dynare has no smoother for nonlinear filters (order > 1)")
