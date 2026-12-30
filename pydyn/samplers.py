# This file is part of pydyn.
#
# It is a Python port of matlab/estimation/{posterior_sampler_iteration, slice_sampler, rotated_slice_sampler,
# check_posterior_sampler_options, posterior_sampler_initialization, posterior_sampler_core, TaRB_optimizer_wrapper,
# chol_SE, compute_mh_covariance_matrix}.m, matlab/estimation/smc/{hssmc, dsmh, smc_samplers_initialization,
# tempered_likelihood}.m, matlab/estimation/resampler/kitagawa.m, matlab/@dprior/{draw, admissible}.m,
# matlab/distributions/{rand_multivariate_normal, rand_multivariate_student, multivariate_normal_pdf,
# multivariate_student_pdf, compute_prior_mode}.m and matlab/read_key_value_string.m of Dynare 7.2
# (Copyright (C) 2003-2026 Dynare Team, https://www.dynare.org; chol_SE.m: Copyright (C) 2015 Johannes Pfeifer,
# Copyright (C) 2015-2023 Dynare Team), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Dynare's posterior samplers other than the default random-walk Metropolis-Hastings, and the options they share.

Called by :meth:`pydyn.estimation.Estimation.sample` when ``posterior_sampling_method`` is not the default, when
``posterior_sampler_options`` ask for something the default sampler does not do (a Student proposal), or when
``rng='octave'`` asks for Dynare's random numbers. The samplers return the chain format of
:class:`pydyn.estimation.MCMCResult` (as :class:`SamplerResult`), so :mod:`pydyn.posterior` works on their draws.

MCMC samplers (``posterior_sampler_iteration.m``)
    ``'random_walk_metropolis_hastings'`` with ``proposal_distribution='rand_multivariate_student'``,
    ``'slice'`` (univariate stepping-out slice sampler, the rotated variant along the eigenvectors of the proposal
    covariance, and the multimodal variant along the differences between modes),
    ``'tailored_random_block_metropolis_hastings'`` (TaRB: random blocks, the block's mode found by csminwel, a proposal
    from the inverse Hessian there), ``'independent_metropolis_hastings'``.
Sequential Monte Carlo (``matlab/estimation/smc``): :func:`hssmc` (Herbst and Schorfheide) and :func:`dsmh`
    (dynamic striated Metropolis-Hastings); :meth:`Estimation.sample` returns an :class:`SMCResult` for them.
Estimated initial states (``estimate_initial_states_endogenous_prior``, slice sampler only): ``draw_init_state_from_smoother`` (the
    default with the option) or ``draw_init_state_with_rotated_slice`` (:mod:`pydyn.init_states`), with the coordinate, rotated,
    multimodal and ``maximize`` variants.
``'dime_mcmc'`` is in :mod:`pydyn.dime`.
``'online'`` (Liu and West) is in :mod:`pydyn.online`.
With several modes the rotated state draws use the states' own directions (Dynare stops: registered bug
slice-modes-rotated-initial-states).
Refused: ``use_prior_draws`` with estimated initial states (Dynare does not finish),
    ``draw_init_state_from_smoother`` without estimated initial states (Dynare stops), ``maximize`` with
    ``mode_compute=5`` and estimated initial states.

Bounds: the manual says the ``estimated_params`` bounds act only during mode finding. Dynare 7.2's samplers nevertheless test
their proposals against the prior support cut by those bounds (``mcmc-estimated-params-bounds``), and ``hssmc``, ``dsmh`` and
``dime`` truncate the posterior there (``smc-estimated-params-bounds``). pydyn uses the prior support (``prior_trunc`` applied);
``replicate_dynare_bugs`` does as Dynare (verified against Dynare's chains).

Random numbers: ``rng='octave'`` reproduces Dynare under Octave (:mod:`pydyn.octave_rng`): chain ``j`` uses Octave's
``rand``/``randn`` seeded as Dynare seeds it, the starting points of several chains come from the global seed, so a
chain is Dynare's chain draw for draw (to rounding) given the same mode and starting point. Draws from priors other
than normal and uniform cannot be reproduced: Octave's ``gamrnd``/``betarnd``/``wblrnd`` (statistics package) use
``randg``/``rande``, whose state Dynare does not seed. The default (``rng=None``) uses numpy generators seeded from
``seed``.
"""
from __future__ import annotations

import contextlib
import functools
import math
import re
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import linalg

from . import _parallel
from . import reflapack as _rl
from .dynare_bugs import dynare_bug
from .octave_rng import NumpyRandom, OctaveRandom, dynare_chain_seeds

__all__ = ["SamplerResult", "SMCResult", "sampler_options", "read_key_value_string", "sample", "slice_iteration",
           "rotated_slice_iteration", "tarb_iteration", "tarb_block", "tarb_blocks", "chol_SE", "prior_mode", "prior_draw", "hssmc", "dsmh",
           "kitagawa", "IMPLEMENTED", "rand_multivariate_normal", "rand_multivariate_student",
           "multivariate_normal_pdf", "multivariate_student_pdf"]

RWMH = "random_walk_metropolis_hastings"
SLICE = "slice"
TARB = "tailored_random_block_metropolis_hastings"
IMH = "independent_metropolis_hastings"
IMPLEMENTED = (RWMH, SLICE, TARB, IMH, "hssmc", "dsmh", "dime_mcmc", "online")
SMC = ("hssmc", "dsmh")
_NOT_PORTED = {}

# default_option_values.m (posterior_sampler_options.*)
DEFAULTS = {
    RWMH: dict(proposal_distribution="rand_multivariate_normal", student_degrees_of_freedom=3,
               use_mh_covariance_matrix=0, save_tmp_file=0),
    TARB: dict(proposal_distribution="rand_multivariate_normal", student_degrees_of_freedom=3, mode_compute=4,
               new_block_probability=0.25, optim_opt="", save_tmp_file=1),
    SLICE: dict(proposal_distribution="", rotated=0, slice_initialize_with_mode=0, use_mh_covariance_matrix=0,
                WR=None, mode_files=None, mode=None, maximize=False, maximize_using_mh_bounds=False, mode_compute=5,
                initial_step_size=0.8, use_prior_draws=False, save_tmp_file=1, save_iter_info_file=True,
                fast_likelihood_evaluation_for_rejection=False, fast_likelihood_evaluation_for_rejection_penalty=10,
                draw_init_state_from_smoother=False, draw_init_state_with_rotated_slice=False),
    IMH: dict(proposal_distribution="rand_multivariate_normal", use_mh_covariance_matrix=0, save_tmp_file=0),
    "hssmc": dict(steps=25, **{"lambda": 2}, particles=20000, scale=0.5, acpt=1.0, target=0.25),
    "dsmh": dict(H=25, M=20, N=200, G=10, K=10, alpha0=0.2, alpha1=0.3, tau=10),
    # nchain (5 per parameter), tune (ceil(50000/nchain)) and gamma (2.38/sqrt(2 npar)) are worked out by pydyn.dime
    "dime_mcmc": dict(niter=1500, aimh_prob=0.1, sigma=1e-5, df_proposal_dist=10, rho=0.999, nchain=None, tune=None, gamma=None),
    "online": dict(particles=5000, liu_west_delta=0.99, liu_west_max_resampling_tries=5000, second_resampling=False),
}
#: options each sampler accepts (check_posterior_sampler_options.m); others give Dynare's "Unknown option" warning
_ACCEPTED = {
    RWMH: {"proposal_distribution", "student_degrees_of_freedom", "use_mh_covariance_matrix", "scale_file",
           "save_tmp_file"},
    TARB: {"proposal_distribution", "student_degrees_of_freedom", "mode_compute", "optim", "new_block_probability",
           "scale_file", "save_tmp_file"},
    IMH: {"proposal_distribution", "student_degrees_of_freedom", "use_mh_covariance_matrix", "save_tmp_file"},
    SLICE: {"rotated", "mode", "mode_files", "slice_initialize_with_mode", "initial_step_size", "use_mh_covariance_matrix",
            "save_tmp_file", "save_iter_info_file", "fast_likelihood_evaluation_for_rejection",
            "fast_likelihood_evaluation_for_rejection_penalty", "use_prior_draws", "draw_init_state_from_smoother",
            "draw_init_state_with_rotated_slice", "maximize", "maximize_using_mh_bounds", "mode_compute"},
    "hssmc": {"target", "steps", "scale", "particles", "lambda"},
    "dsmh": {"H", "M", "N", "G", "K", "tau", "alpha0", "alpha1"},
    "dime_mcmc": {"nchain", "niter", "tune", "aimh_prob", "sigma", "gamma", "df_proposal_dist", "rho"},
    "online": {"particles", "liu_west_delta", "liu_west_max_resampling_tries", "second_resampling"},
}
_WARN_NAME = {RWMH: "rwmh_sampler", TARB: "tarb_sampler", IMH: "imh_sampler", SLICE: "slice_sampler",
              "hssmc": "hssmc", "dsmh": "dsmh", "dime_mcmc": "dime", "online": "online"}


class SamplerError(Exception):
    pass


#: the sampler of each struct options_.posterior_sampler_options.<name> (default_option_values.m)
_STRUCTS = {"rwmh": RWMH, "tarb": TARB, "slice": SLICE, "imh": IMH, "hssmc": "hssmc", "dsmh": "dsmh", "dime": "dime_mcmc", "online": "online"}


def _whole(v):
    """A number as MATLAB holds it (a double), as the int the samplers count with where it is one."""
    if isinstance(v, (list, tuple)) and len(v) == 1:
        v = v[0]
    return int(v) if isinstance(v, (float, np.floating)) and float(v).is_integer() else v


def matlab_fields(written, method, use_mh=False):
    """``{(struct, field): value}``, what MATLAB lines of the .mod file wrote to options_.posterior_sampler_options.<struct>.<field>,
    as ``({field: value} of ``method``'s sampler, notes)``.  check_posterior_sampler_options.m copies every field of the sampler's struct
    into its options at each estimation command, and the estimation option ``posterior_sampler_options=(...)`` overrides them.  A note
    says what has no effect; what pydyn cannot honour raises :class:`SamplerError`."""
    out, notes = {}, []
    for (struct, field), v in written.items():
        name = f"options_.posterior_sampler_options.{struct}.{field}"
        if isinstance(v, (list, tuple, str)) and not len(v) and field != "optim_opt":
            continue                                                    # [] is Dynare's "not set"
        if _STRUCTS.get(struct) != method:
            notes.append(f"{name} has no effect: the sampler is {method}")
        elif field.startswith("use_prior_draws"):
            if field != "use_prior_draws.status":
                raise SamplerError(f"{name}: pydyn takes options_.posterior_sampler_options.slice.use_prior_draws.status only")
            out["use_prior_draws"] = bool(_whole(v))
        elif field in ("mode", "mode_files", "WR"):
            raise SamplerError(f"{name} set by a MATLAB line is not supported: give the modes with posterior_sampler_options=('mode_files',...)")
        elif field == "use_mh_covariance_matrix" and method in (RWMH, IMH) and not use_mh:
            # posterior_sampler_initialization.m goes by options_.use_mh_covariance_matrix (``use_mh``), which the estimation option
            # sets too: without it, load_mh_file takes the proposal of the earlier chain whatever the field says
            if _whole(v):
                notes.append(f"{name} alone does not change the proposal, as in Dynare 7.2: give "
                             "posterior_sampler_options=('use_mh_covariance_matrix',1)")
        elif field == "optim_opt":
            out["optim"] = str(v)
        elif field in DEFAULTS[method] or field == "student_degrees_of_freedom" and method == IMH:
            out[field] = str(v) if field == "proposal_distribution" else _whole(v)
            if field == "save_tmp_file" and out[field]:
                notes.append(f"{name} has no effect: pydyn writes no temporary files inside a block of draws")
        else:
            notes.append(f"{name} has no effect: Dynare 7.2 does not read it")
    return out, notes


# ====================================================================== options
def _str2num(s):
    """MATLAB's str2num for the values found in option strings: numbers, logicals, vectors and matrices."""
    t = s.strip()
    if t in ("true", "false"):
        return t == "true"
    body = t[1:-1] if t.startswith("[") and t.endswith("]") else t
    rows = [r for r in body.split(";")]
    try:
        mat = [[float(v) for v in re.split(r"[\s,]+", r.strip()) if v] for r in rows]
    except ValueError:
        return None
    mat = [r for r in mat if r]
    if not mat or len({len(r) for r in mat}) != 1:
        return None
    a = np.array(mat)
    if a.size == 1:
        v = float(a[0, 0])
        return int(v) if v == int(v) and not re.search(r"[.eE]", t) else v
    return a[0] if a.shape[0] == 1 else a


def read_key_value_string(s) -> list:
    """``read_key_value_string.m``: ``'key1',value1,'key2',value2`` -> [(key, value), ...]. A value that MATLAB's
    ``str2num`` reads is a number (or matrix); otherwise the string without its quotes; ``'(...)'`` sublists are kept
    as strings. The doubled quotes of the preprocessor's JSON are accepted."""
    if not s:
        return []
    s = s.replace("''", "'")
    s = re.sub(r",\s*", ",", s)
    if s.count("(") != s.count(")"):
        raise SamplerError("read_key_value_string: The number of opening and closing brackets does not match!")
    begin = [m.start() for m in re.finditer(r"'\(", s)]
    end = [m.start() + 1 for m in re.finditer(r"\)'", s)]
    if len(begin) != len(end):
        raise SamplerError("read_key_value_string: Sublists could not be identified!")
    commas = [i for i, ch in enumerate(s) if ch == ","]
    commas = [c for c in commas if not any(b <= c <= e for b, e in zip(begin, end))]
    if len(commas) % 2 == 0:
        raise SamplerError("read_key_value_string: Wrong number of Key-Value pairs!")
    out = []
    bounds = [-1] + commas + [len(s)]
    pieces = [s[bounds[k] + 1:bounds[k + 1]] for k in range(len(bounds) - 1)]
    for key, val in zip(pieces[::2], pieces[1::2]):
        key = key.strip()[1:-1]
        num = _str2num(val)
        if num is None:
            v = val.strip()
            if v.startswith("'(") and v.endswith(")'"):
                v = v[2:-2]
            else:
                v = v[1:-1] if len(v) >= 2 and v[0] == "'" and v[-1] == "'" else v
            out.append((key, v))
        else:
            out.append((key, num))
    return out


def sampler_options(method, spec=None, est=None, nblocks=None, warn=True) -> dict:
    """Options of ``method`` (``check_posterior_sampler_options.m``, first call): Dynare's defaults overridden by
    ``spec``, the ``posterior_sampler_options`` string of the ``.mod`` file (``'key',value,...``), a dict or a list of
    pairs. Unknown keys give Dynare's warning; invalid values raise :class:`SamplerError` with Dynare's message."""
    if method in _NOT_PORTED:
        raise NotImplementedError(f"posterior_sampling_method={method!r}: {_NOT_PORTED[method]}")
    if method not in DEFAULTS:
        raise SamplerError(f"check_posterior_sampler_options:: Unknown posterior_sampling_method option {method}")
    opts = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in DEFAULTS[method].items()}
    if spec is None or (isinstance(spec, str) and not spec.strip()):
        pairs = []
    elif isinstance(spec, str):
        pairs = read_key_value_string(spec)
    elif isinstance(spec, dict):
        pairs = list(spec.items())
    else:
        pairs = list(spec)
    fields = getattr(est, "options", {}).get("posterior_sampler_fields") or {}
    if method == SLICE and fields.get("method") == method and fields.get("use_prior_draws") and not _has_key(spec, "use_prior_draws"):
        raise SamplerError("options_.posterior_sampler_options.slice.use_prior_draws.status without use_prior_draws.mh_blck: Dynare 7.2 "
                           "stops (slice_sampler.m indexes the empty mh_blck); use posterior_sampler_options=('use_prior_draws',1)")
    pairs = list(fields.items() if method == fields.get("method") else ()) + list(pairs)
    for key, val in pairs:
        if key == "method":
            continue
        if key not in _ACCEPTED[method] and key not in fields:
            if warn:
                warnings.warn(f"{_WARN_NAME[method]}: Unknown option ({key})!")
            continue
        if key == "proposal_distribution":
            if str(val).lower() not in ("rand_multivariate_student", "rand_multivariate_normal"):
                raise SamplerError("initial_estimation_checks:: the proposal_distribution option to estimation takes "
                                   "either rand_multivariate_student or rand_multivariate_normal as options")
            val = str(val).lower()
        elif key == "student_degrees_of_freedom":
            if not np.isscalar(val) or val <= 0:
                raise SamplerError("initial_estimation_checks:: the student_degrees_of_freedom takes a positive integer "
                                   "argument")
        elif key == "new_block_probability":
            if val < 0 or val > 1:
                raise SamplerError("check_posterior_sampler_options:: The tarb new_block_probability must be between 0 "
                                   "and 1!")
        elif key == "initial_step_size":
            if val <= 0 or val >= 1:
                raise SamplerError("check_posterior_sampler_options:: slice initial_step_size must be between 0 and 1")
        elif key == "optim":
            key = "optim_opt"
        elif key == "mode":
            m = np.atleast_2d(np.asarray(val, float))
            val = [m[:, j].copy() for j in range(m.shape[1])]
        opts[key] = val
    if method == SLICE:
        if opts["mode"] is not None and len(opts["mode"]) > 0:
            opts["rotated"] = 1
            opts["WR"] = None
        with_init = bool(est is not None and est.options.get("estimate_initial_states_endogenous_prior"))
        if with_init and not opts["draw_init_state_from_smoother"] and not opts["draw_init_state_with_rotated_slice"]:
            opts["draw_init_state_from_smoother"] = True      # check_posterior_sampler_options.m: the default with this option
        elif (opts["draw_init_state_from_smoother"] or opts["draw_init_state_with_rotated_slice"]) and not with_init:
            # slice_sampler.m still projects every slice step on the initial states: set_init_state.m -> get_init_state.m reads
            # M_.endo_initial_state.values, which only dynare_estimation_init.m creates (Octave probe of 16 Dec)
            raise SamplerError("structure has no member 'values' (get_init_state.m: draw_init_state_from_smoother / "
                               "draw_init_state_with_rotated_slice need estimate_initial_states_endogenous_prior)")
        if with_init:
            if opts["use_prior_draws"]:
                # slice_sampler.m keeps a prior draw only inside thetaprior0, whose rows for the initial states are the current values
                # (a zero-width interval, set at the top of the function), so no draw is ever valid and Dynare 7.2 loops for ever
                # (Octave probe of 16 Dec, killed after 1500 s)
                raise NotImplementedError("slice: use_prior_draws with estimate_initial_states_endogenous_prior is refused: Dynare 7.2 "
                                          "never finds a valid prior draw (slice_sampler.m fixes the bounds of the initial states at "
                                          "their current values) and does not finish")
            if opts["maximize"] and opts["mode_compute"] == 5:
                raise NotImplementedError("slice: maximize with mode_compute=5 (its default) and estimated initial states is not "
                                          "supported: give 'mode_compute',4 among the posterior_sampler_options")
        if opts["maximize_using_mh_bounds"] and not opts["maximize"]:
            raise SamplerError("check_posterior_sampler_options:: the maximize_using_mh_bounds requires the maximize option.")
        if opts["use_prior_draws"]:
            opts["use_prior_draws"] = True
    if method == "dsmh" and (opts["N"] * opts["G"]) % opts["M"] != 0:
        raise SamplerError(f"check_posterior_sampler_options:: DSMH requires M to divide N*G = {opts['N'] * opts['G']} "
                           "evenly.")
    return opts


# ====================================================================== proposals (matlab/distributions)
def _rowmat(z, M):
    """``z * M`` for a row vector ``z``: Octave's ``dgemv`` (reference BLAS order) when ``reflapack.exact()``."""
    if _rl.exact():
        return _rl.mtimes(np.asarray(z, float).reshape(1, -1), np.asarray(M, float)).ravel()
    return z @ M


def _exact_log(v):
    v = float(v)
    return math.log(v) if v > 0 else float(np.log(v))


def rand_multivariate_normal(r, mean, chol_upper):
    """``rand_multivariate_normal.m``: ``mean + randn(1, n) * chol_upper``."""
    n = chol_upper.shape[0]
    return np.asarray(mean, float) + _rowmat(np.atleast_1d(r.randn(n)), chol_upper)


def rand_multivariate_student(r, mean, chol_upper, df):
    """``rand_multivariate_student.m`` with one draw: ``mean + (randn(1, dim) * chol) * sqrt(df / sum(randn(1, df).^2))``
    (the normals of the scale drawn after those of the direction)."""
    dim = len(mean)
    z = _rowmat(np.atleast_1d(r.randn(dim)), chol_upper)
    df_i = int(df)
    if df_i != df:
        raise SamplerError("rand_multivariate_student: student_degrees_of_freedom must be an integer (randn(1, df))")
    w = np.atleast_1d(r.randn(df_i))
    return np.asarray(mean, float) + z * math.sqrt(df / float(np.sum(w ** 2)))


def multivariate_normal_pdf(x, mean, chol_upper, n):
    """``multivariate_normal_pdf.m`` (density, not log; it underflows to 0 where Dynare's does)."""
    d = np.asarray(x, float) - np.asarray(mean, float)
    if _rl.exact():                          # Octave: R \ (transpose(R) \ transpose(X - Mean)), then the row product
        R = np.asarray(chol_upper, float)
        v = _rl.mldivide(R, _rl.mldivide(np.array(R.T), d.reshape(-1, 1)))
        q = float(_rl.mtimes(d.reshape(1, -1), v)[0, 0])
        pr = 1.0
        for e in np.diag(R):
            pr = pr * float(e)
        return math.pow(2 * math.pi, -0.5 * n) * math.pow(pr, -1) * math.exp(-0.5 * q)
    v = linalg.solve_triangular(chol_upper, linalg.solve_triangular(chol_upper.T, d, lower=True), lower=False)
    return (2 * np.pi) ** (-0.5 * n) * np.prod(np.diag(chol_upper)) ** (-1) * math.exp(-0.5 * float(d @ v))


def multivariate_student_pdf(x, mean, chol_upper, df):
    """``multivariate_student_pdf.m``."""
    if df <= 0:
        raise SamplerError("Degrees of freedom 'df' must be positive")
    d = np.atleast_1d(np.asarray(x, float) - np.asarray(mean, float))
    nn = d.size
    if _rl.exact():                          # Octave: gamma (tgamma), (X - Mean) / R (dtrtrs), sum of squares in order
        t1 = _rl.tgamma(0.5 * (nn + df)) / (_rl.tgamma(0.5 * df) * math.pow(df * math.pi, 0.5 * nn))
        pr = 1.0
        for e in np.diag(chol_upper):
            pr = pr * float(e)
        t2 = t1 / pr
        q = _rl.mldivide(np.asarray(chol_upper, float), d.reshape(-1, 1), trans=True, typ="upper").ravel()
        ss = 0.0
        for e in q:
            ss = ss + e * e
        return t2 / math.pow(1 + ss / df, 0.5 * (nn + df))
    t1 = math.gamma(0.5 * (nn + df)) / (math.gamma(0.5 * df) * (df * np.pi) ** (0.5 * nn))
    t2 = t1 / np.prod(np.diag(chol_upper))
    q = linalg.solve_triangular(chol_upper.T, d, lower=True)          # (X - Mean) / chol, row vector
    return t2 / (1 + float(np.sum(q ** 2)) / df) ** (0.5 * (nn + df))


def chol_SE(A):
    """Generalised Cholesky factorisation of Schnabel and Eskow (``chol_SE.m`` without pivoting): upper triangular
    ``R`` with ``R' R = A + diag(E)``, ``E >= 0`` as small as the algorithm makes it. Returns (R, indefinite, E)."""
    A = np.array(A, float)
    if np.sum(np.abs(A - A.T)) > 1e-8:
        raise SamplerError("A is not symmetric")
    if np.sum(np.abs(A - A.T)) > 0:
        A = (A + A.T) / 2
    n = A.shape[0]
    eps = np.finfo(float).eps
    tau1 = eps ** (1 / 3)
    tau2 = eps ** (1 / 3)
    phase1 = True
    delta = 0.0
    g = np.zeros(n)
    E = np.zeros(n)
    gammma = float(np.max(np.diag(A)))
    if np.any(np.diag(A) < 0):
        phase1 = False
    taugam = tau1 * gammma

    def gersh(A, j):
        gg = np.zeros(n)
        for ii in range(j, n):
            up = 0.0 if ii == 0 else float(np.sum(np.abs(A[ii, j:ii])))
            after = 0.0 if ii == n - 1 else float(np.sum(np.abs(A[ii + 1:n, ii])))
            gg[ii] = up + after - A[ii, ii]
        return gg

    if not phase1:
        g = gersh(A, 0)
    if n == 1:
        delta = tau2 * abs(A[0, 0]) - A[0, 0]
        if delta > 0:
            E[0] = delta
        if A[0, 0] == 0:
            E[0] = tau2
        A[0, 0] = math.sqrt(A[0, 0] + E[0])
    for j in range(n - 1):                        # MATLAB's j = 1..n-1
        if phase1:
            jp1 = j + 1
            if A[j, j] > 0:
                if np.min(np.diag(A[j + 1:, j + 1:]) - A[j + 1:, j] ** 2 / A[j, j]) < taugam:
                    phase1 = False
            else:
                phase1 = False
            if phase1:
                A[j, j] = math.sqrt(A[j, j])
                tempjj = A[j, j]
                for ii in range(jp1, n):
                    A[ii, j] = A[ii, j] / tempjj
                for ii in range(jp1, n):
                    temp = A[ii, j]
                    for k in range(jp1, ii + 1):
                        A[ii, k] = A[ii, k] - temp * A[k, j]
                if j == n - 2:
                    A[n - 1, n - 1] = math.sqrt(A[n - 1, n - 1]) if A[n - 1, n - 1] >= 0 else np.nan
            else:
                g = gersh(A, j)
        if not phase1:
            if j != n - 2:
                normj = float(np.sum(np.abs(A[j + 1:n, j])))
                delta = max(0.0, delta, -A[j, j] + normj, -A[j, j] + taugam)
                E[j] = delta
                A[j, j] = A[j, j] + E[j]
                if A[j, j] != normj:
                    temp = normj / A[j, j] - 1
                    for ii in range(j + 1, n):
                        g[ii] = g[ii] + abs(A[ii, j]) * temp
                A[j, j] = math.sqrt(A[j, j])
                tempjj = A[j, j]
                for ii in range(j + 1, n):
                    A[ii, j] = A[ii, j] / tempjj
                for ii in range(j + 1, n):
                    temp = A[ii, j]
                    for k in range(j + 1, ii + 1):
                        A[ii, k] = A[ii, k] - temp * A[k, j]
            else:
                A[n - 2, n - 1] = A[n - 1, n - 2]
                ev = np.linalg.eigvalsh(A[n - 2:, n - 2:])
                delta = max(0.0, delta, -ev.min() + tau2 * max((ev.max() - ev.min()) / (1 - tau1), gammma))
                if delta > 0:
                    A[n - 2, n - 2] += delta
                    A[n - 1, n - 1] += delta
                    E[n - 2] = delta
                    E[n - 1] = delta
                A[n - 2, n - 2] = math.sqrt(A[n - 2, n - 2])
                A[n - 1, n - 2] = A[n - 1, n - 2] / A[n - 2, n - 2]
                A[n - 1, n - 1] = A[n - 1, n - 1] - A[n - 1, n - 2] ** 2
                A[n - 1, n - 1] = math.sqrt(A[n - 1, n - 1])
    return np.tril(A).T, (not phase1), E


# ====================================================================== priors (@dprior, compute_prior_mode.m)
def prior_mode(prior) -> np.ndarray:
    """``bayestopt_.p5`` (``set_prior.m`` / ``compute_prior_mode.m``): NaN for uniform priors; the first mode of a
    beta prior with two modes."""
    eps = np.finfo(float).eps
    out = np.full(len(prior), np.nan)
    for i, sh in enumerate(prior.shape):
        a, b, p3, p4 = prior.p6[i], prior.p7[i], prior.p3[i], prior.p4[i]
        m = np.nan
        if sh == 1:
            if a > 1 and b > 1:
                m = (a - 1) / (a + b - 2)
            elif a < 1 and b < 1:
                m = 0.0                           # [0; 1]: the first is kept
            elif (a < 1 and b > 1 - eps) or (abs(a - 1) < 2 * eps and b > 1):
                m = 0.0
            elif (a > 1 and b < 1 + eps) or (abs(a - 1) < 2 * eps and b < 1):
                m = 1.0
            elif abs(a - 1) < 2 * eps and abs(b - 1) < 2 * eps:
                m = 0.5
            m = m * (p4 - p3) + p3
        elif sh == 2:
            m = (0.0 if a < 1 else (a - 1) * b) + p3
        elif sh == 3:
            m = prior.p1[i]
        elif sh == 4:
            m = 1 / math.sqrt((b + 1) / a) + p3
        elif sh == 5:
            m = np.nan
        elif sh == 6:
            m = a / (b + 2) + p3
        elif sh == 8:
            m = (0.0 if a <= 1 else b * ((a - 1) / a) ** (1 / a)) + p3
        out[i] = m
    return out


def prior_draw(prior, lb, ub, r, gen=None) -> np.ndarray:
    """One draw from the priors truncated to [lb, ub] (``@dprior/draw.m``): uniform priors from ``r.rand``, normal
    priors from ``r.randn`` (Dynare's numbers with an :class:`~pydyn.octave_rng.OctaveRandom`), the others from the numpy
    generator ``gen`` (Octave's ``randg``/``rande`` are not seeded by Dynare, so these cannot be reproduced)."""
    from . import prior_sampler, replay
    if replay.current() is not None:              # a recording is active: randg/rande are replayed (docs/REPLAY.md)
        return prior_sampler.draw(prior, lb, ub, r)
    gen = gen if gen is not None else np.random.default_rng()
    sh = prior.shape
    p = np.full(len(prior), np.nan)
    p3, p4, p6, p7 = prior.p3, prior.p4, prior.p6, prior.p7

    def oob(idx):
        return idx[(p[idx] > ub[idx]) | (p[idx] < lb[idx])]

    idx = np.flatnonzero(sh == 5)
    if idx.size:
        p[idx] = np.atleast_1d(r.rand(idx.size)) * (p4[idx] - p3[idx]) + p3[idx]
        while oob(idx).size:
            p[idx] = np.atleast_1d(r.rand(idx.size)) * (p4[idx] - p3[idx]) + p3[idx]
    idx = np.flatnonzero(sh == 3)
    if idx.size:
        p[idx] = np.atleast_1d(r.randn(idx.size)) * p7[idx] + p6[idx]
        bad = oob(idx)
        while bad.size:
            p[bad] = np.atleast_1d(r.randn(bad.size)) * p7[bad] + p6[bad]
            bad = oob(idx)
    makers = {2: lambda k: gen.gamma(p6[k], p7[k]) + p3[k],
              1: lambda k: (p4[k] - p3[k]) * gen.beta(p6[k], p7[k]) + p3[k],
              4: lambda k: np.sqrt(1.0 / gen.gamma(p7[k] / 2, 2.0 / p6[k])) + p3[k],
              6: lambda k: 1.0 / gen.gamma(p7[k] / 2, 2.0 / p6[k]) + p3[k],
              8: lambda k: p7[k] * gen.weibull(p6[k]) + p3[k]}
    for code in (2, 1, 4, 6, 8):                  # the order of draw.m
        idx = np.flatnonzero(sh == code)
        if idx.size:
            p[idx] = makers[code](idx)
            bad = oob(idx)
            while bad.size:
                p[bad] = makers[code](bad)
                bad = oob(idx)
    return p


# ====================================================================== iterations
def _safe(logpost, x):
    """The ``try ... catch logpost = -inf`` of posterior_sampler_iteration.m."""
    try:
        v = float(logpost(x))
    except Exception:                             # noqa: BLE001 - as Dynare: any failure is a rejection
        return -np.inf
    return v


def _pure(est):
    """Whether the posterior kernel is a fixed function of the parameters, so that a value found once can stand for a second evaluation."""
    from .estimation import Estimation
    from .occbin_estimation import OccbinEstimation
    return type(est) in (Estimation, OccbinEstimation) and est._parallel_blocker() is None


def _fixed_function(est):
    """Whether the likelihood gives the same number for the same parameters whichever process evaluates it, and whenever."""
    from .nonlinear_estimation import NonlinearEstimation
    return _pure(est) or (type(est) is NonlinearEstimation and est._parallel_blocker() is None and est.particle.initialization != 2)


def _point_workers(est, evaluations, r):
    """Processes for the evaluations of one step of a sampler (dime_mcmc, hssmc, online): ``parallel_workers`` (None: every core when the run has 5000
    evaluations or more; 1: none).  One where the kernel is not a fixed function of the parameters, or the random source cannot go back."""
    if not _fixed_function(est) or type(r) not in (OctaveRandom, NumpyRandom):
        return 1
    w = est.parallel_workers
    w = (_parallel.cpu_count() if evaluations >= 5000 else 1) if w is None else int(w)
    return max(1, min(w, _parallel.cpu_count()))


def _last_kept(f):
    """``f`` with its last argument and value kept."""
    last = [None, None]

    def g(x):
        key = np.asarray(x, float).tobytes()
        if key != last[0]:
            v = f(x)
            last[:] = key, v
        return last[1]
    return g


def slice_iteration(logpost, theta, lb, ub, W1, r, prior_draw_fn=None, use_prior_draws=False, last_posterior=None,
                    log=None, init_states=None, replicate_bugs=False, rejection=None, rejection_penalty=10.0):
    """One iteration of Dynare's univariate slice sampler (``slice_sampler.m``) through every parameter in turn.

    ``logpost(x)`` is the log posterior kernel (``-inf`` where it is not defined), ``[lb, ub]`` the sampling box
    (``thetaprior``), ``W1`` the initial interval widths and ``r`` the random source. Returns ``(theta, fxsim, neval,
    use_prior_draws)``: the new point, the kernel at it as Dynare reports it (that of the last parameter updated),
    the evaluations per parameter, and whether prior draws are still tried (``use_prior_draws``).

    ``init_states``: a :class:`pydyn.init_states.InitStates` when the initial states are estimated
    (``estimate_initial_states_endogenous_prior``; ``draw_init_state_from_smoother``): the box is closed on the 'init' parameters
    (they are not moved by the slice steps; states tied by exact relations: :meth:`InitStates.standardised`), every trial point goes through ``set_init_state`` and the states are drawn from the
    smoother (``draw_init_state_from_smoother.m``) as in ``slice_sampler.m``; with ``draw_init_state_with_rotated_slice``
    (``init_states.rotated_draws``) at the end along the eigenvectors of the states' prior.

    ``rejection``: ``rejection(x, threshold)``, the log posterior with ``fast_likelihood_evaluation_for_rejection``
    (``-rejection_objective_function``: the piecewise Kalman filter stops early once an upper bound of the likelihood is below
    the threshold; other filters ignore it), used at the trial points with ``Z - rejection_penalty``."""
    log = log or (lambda *_: None)

    def rlogpost(x, Zt):
        if extra == -np.inf:
            return extra
        return (logpost(x) if rejection is None else rejection(x, Zt - extra - rejection_penalty)) + extra

    def flogpost(x):
        return logpost(x) + extra if extra > -np.inf else extra

    def move(th0):
        """The trial point with the initial states that belong to its parameters."""
        nonlocal icheck, extra
        if states is not None:
            x, extra = states(th0)
        else:
            x, icheck = init_states.set_init_state(th0, ys0)
        return x
    theta = np.array(theta, float)
    npar = theta.size
    endo_init = init_states is not None
    icheck = False
    ys0 = states = None
    extra = 0.0                                   # minus the log prior density of the states (init_states.standardised)
    if endo_init:
        lb, ub = np.array(lb, float), np.array(ub, float)
        idx0 = int(init_states.index[0]) if len(init_states.index) else 0
        lb[init_states.index] = theta[init_states.index]      # thetaprior(index_init_state,:) = theta(index_init_state)
        ub[init_states.index] = theta[init_states.index]
    neval = np.zeros(npar)
    sqrt_eps = math.sqrt(np.finfo(float).eps)
    fxsim = np.nan
    if use_prior_draws:
        fxsim = float(last_posterior)
        Z1 = fxsim + math.log(r.rand())
        ilogpo2, nattempts, best = -np.inf, 0, None
        while ilogpo2 < Z1 and nattempts < 10:
            nattempts += 1
            while True:
                cand = prior_draw_fn()
                if np.all(cand >= lb) and np.all(cand <= ub):
                    if rejection is not None:
                        # slice_sampler.m (Dynare 7.2) evaluates the current point theta, not the candidate, with the rejection threshold
                        itest = rlogpost(theta if dynare_bug("slice-prior-draws-rejection-theta", replicate_bugs) else cand, Z1)
                    else:
                        itest = logpost(cand)
                    if np.isfinite(itest):
                        break
            if itest > ilogpo2:
                ilogpo2, best = itest, cand
        if ilogpo2 >= Z1:
            theta, fxsim = best.copy(), ilogpo2
        else:
            use_prior_draws = False
    islow = np.zeros(npar, bool)
    it = 0                                        # MATLAB's 1-based counter
    while it < npar:
        it += 1
        k = it - 1
        neval[k] = 0
        W = W1[k]
        xold = theta[k]
        XLB, XUB = lb[k], ub[k]
        theta0 = theta.copy()
        if XLB == XUB:
            continue
        if endo_init and init_states.tied(theta):
            states = init_states.standardised(theta, r)
            theta0 = move(theta0)
            theta = theta0.copy()
        fxold = logpost(theta)
        if endo_init and states is None:
            ys0 = init_states.ys_of(theta)
        if not np.isfinite(fxold):
            log(f"slice_sampler:: Iteration {it} started with bad parameter set (fval is inf or nan)")
            icount = 0
            while not np.isfinite(fxold) and icount < 1000:
                icount += 1
                theta = prior_draw_fn()
                if np.all(theta >= lb) and np.all(theta <= ub):
                    fxold = logpost(theta)
            it, k = 1, 0
            neval[k] = 0
            W = W1[k]
            xold = theta[k]
            XLB, XUB = lb[k], ub[k]
            if states is not None:
                states = init_states.standardised(theta, r)
                theta0 = move(theta)
                theta = theta0.copy()
                fxold = logpost(theta)
        neval[k] += 1
        start, extra0 = theta.copy(), extra
        Z = fxold + extra + math.log(r.rand())
        u = r.rand()
        L = max(XLB, xold - W * u)
        R = min(XUB, L + W)
        while L > XLB:
            theta[k] = L
            if endo_init:
                theta0[k] = L
                theta = move(theta0)
            fxl = rlogpost(theta, Z)
            neval[k] += 1
            if fxl <= Z:
                break
            L = max(XLB, L - W)
            if neval[k] > 30:
                if endo_init and dynare_bug("slice-init-state-missing-ys0", replicate_bugs):
                    raise SamplerError("slice_sampler.m (Dynare 7.2) calls set_init_state(theta0, options_, ...) without ys0 in the "
                                       "branch that sets the left end of the interval after 30 evaluations: the arguments shift "
                                       "and Octave stops with an error")
                L = XLB
                theta[k] = L
                if endo_init:
                    theta0[k] = L
                    theta = move(theta0)
                fxl = flogpost(theta)
                icount = 0
                while (np.isinf(fxl) or np.isnan(fxl)) and icount < 300:
                    icount += 1
                    L = L + sqrt_eps
                    theta[k] = L
                    if endo_init:
                        theta0[k] = L
                        theta = move(theta0)
                    fxl = flogpost(theta)
        neval1 = neval[k]
        while R < XUB:
            theta[k] = R
            if endo_init:
                theta0[k] = R
                theta = move(theta0)
            fxr = rlogpost(theta, Z)
            neval[k] += 1
            if fxr <= Z:
                break
            R = min(XUB, R + W)
            if neval[k] > neval1 + 30:
                R = XUB
                theta[k] = R
                if endo_init:
                    theta0[k] = R
                    theta = move(theta0)
                fxr = flogpost(theta)
                icount = 0
                while (np.isinf(fxr) or np.isnan(fxr)) and icount < 300:
                    icount += 1
                    R = R - sqrt_eps
                    theta[k] = R
                    if endo_init:
                        theta0[k] = R
                        theta = move(theta0)
                    fxr = flogpost(theta)
        fxsim = Z - 1
        while fxsim < Z:
            u = r.rand()
            xsim = L + u * (R - L)
            theta[k] = xsim
            if endo_init:
                theta0[k] = xsim
                theta = move(theta0)
            fxsim = rlogpost(theta, Z)
            neval[k] += 1
            if xsim > xold:
                R = xsim
            else:
                L = xsim
            if (R - L) < 1e-6 and fxsim < Z:
                log(f"The sampling for parameter number {it} is taking too long as the sampling set is too tight. "
                    "Check the prior.")
                islow[k] = True
                if states is not None:
                    theta, extra = start, extra0
                theta[k] = xold
                fxsim = fxold + extra
                break
        fxsim = fxsim - extra
        extra = 0.0
        if np.isinf(fxsim) or np.isnan(fxsim):
            theta[k] = xold
            fxsim = fxold
            log("SLICE: posterior density is infinite. Reset values at initial ones.")
        if endo_init and icheck and states is None:
            theta, fxsim, neval_init = init_states.draw((False, 1), theta, fxsim, r)
            neval[idx0] += neval_init
            if np.isinf(fxsim) or np.isnan(fxsim):
                theta[k] = xold
                fxsim = fxold
                log("SLICE: posterior density is infinite. Reset values at initial ones.")
    if np.any(islow):
        fxsim = logpost(theta)
        Z1 = fxsim + math.log(r.rand())
        ilogpo2, nattempts, best = -np.inf, 0, None
        while ilogpo2 < Z1 and nattempts < 10:
            nattempts += 1
            while True:
                cand = theta.copy()
                mine = prior_draw_fn()
                cand[islow] = mine[islow]
                if np.all(cand[islow] >= lb[islow]) and np.all(cand[islow] <= ub[islow]):
                    if endo_init:
                        cand = init_states.draw(True, cand, np.nan, r)[0]
                    itest = logpost(cand)
                    if np.isfinite(itest):
                        break
            if itest > ilogpo2:
                ilogpo2, best = itest, cand
        if ilogpo2 > Z1:
            theta, fxsim = best, ilogpo2
    if endo_init:
        if init_states.rotated_draws:
            theta, fxsim, nev_r = init_states.rotated_draw(logpost, theta, lb, ub, r, rejection=rejection,
                                                           rejection_penalty=rejection_penalty)
            neval[init_states.index[:len(nev_r)]] = nev_r              # neval(index_init_state(1:nslice)) = neval1(1:nslice)
        else:
            theta, fxsim, neval_init = init_states.draw((False, 5), theta, fxsim, r)
            neval[idx0] += neval_init
    return theta, fxsim, neval, use_prior_draws


def rotated_slice_iteration(logpost, theta, lb, ub, V1, W1, r, rejection=None, rejection_penalty=10.0, init_states=None,
                            rthetaprior=None):
    """``rotated_slice_sampler.m``: a slice step along every column of ``V1`` in turn, within the part of the line that stays in
    the box [lb, ub] (``rthetaprior``: one interval per direction instead); ``W1`` the initial widths (``None``: the whole
    feasible segment).  ``rejection``: as for :func:`slice_iteration`.  ``init_states`` (estimated initial states,
    ``sampler_options.endo_init_state``): the directions move the other parameters only, every trial point goes through
    ``set_init_state``, and the states are drawn from the smoother after a direction whose last point was projected.  Returns
    ``(theta, fxsim, neval)``, ``neval`` over the parameters."""
    def rlogpost(x, Zt):
        if extra == -np.inf:
            return extra
        return (logpost(x) if rejection is None else rejection(x, Zt - extra - rejection_penalty)) + extra
    theta = np.array(theta, float)
    npar = V1.shape[1]
    neval = np.zeros(len(theta))
    fxsim = np.nan
    endo = init_states is not None
    IP = np.setdiff1d(np.arange(len(theta)), init_states.index) if endo else np.arange(len(theta))
    icheck = False
    ys0 = states = None
    extra = 0.0                                   # minus the log prior density of the states (init_states.standardised)

    def trial(base, xs, v):
        nonlocal icheck, extra
        th = base + xs * v
        if not endo:
            return th
        if states is not None:
            th1 = base.copy()
            th1[IP] = th[IP]
            th1, extra = states(th1)
            return th1
        th1 = base.copy()
        th1[IP] = th[IP]
        th2, icheck = init_states.set_init_state(th1, ys0)
        return th2
    for it in range(npar):
        theta0 = theta.copy()
        v = V1[:, it]
        xold = 0.0
        if rthetaprior is not None:
            XLB, XUB = float(rthetaprior[it, 0]), float(rthetaprior[it, 1])
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                tb = np.sort(np.column_stack([(lb[IP] - theta[IP]) / v[IP], (ub[IP] - theta[IP]) / v[IP]]), axis=1)
            XLB = float(np.nanmax(tb[:, 0]))          # MATLAB's max and min ignore NaN
            XUB = float(np.nanmin(tb[:, 1]))
        W = (XUB - XLB) if W1 is None else W1[it]
        if endo and init_states.tied(theta):
            states = init_states.standardised(theta, r)
            theta0, extra = states(theta)
            theta = theta0.copy()
        fxold = logpost(theta)
        if endo and states is None:
            ys0 = init_states.ys_of(theta)
        neval[it] += 1
        Z = fxold + extra + math.log(r.rand())
        u = r.rand()
        L = max(XLB, xold - W * u)
        R = min(XUB, L + W)
        while L > XLB:
            theta = trial(theta0, L, v)
            fxl = rlogpost(theta, Z)
            neval[it] += 1
            if fxl <= Z:
                break
            L = max(XLB, L - W)
        while R < XUB:
            theta = trial(theta0, R, v)
            fxr = rlogpost(theta, Z)
            neval[it] += 1
            if fxr <= Z:
                break
            R = min(XUB, R + W)
        fxsim = Z - 1
        while fxsim < Z:
            u = r.rand()
            xsim = L + u * (R - L)
            theta = trial(theta0, xsim, v)
            fxsim = rlogpost(theta, Z)
            neval[it] += 1
            if xsim > xold:
                R = xsim
            else:
                L = xsim
        fxsim = fxsim - extra
        extra = 0.0
        if endo and icheck and states is None:
            theta, fxsim, neval_init = init_states.draw((False, 1), theta, fxsim, r)
            neval[it] += neval_init
    return theta, fxsim, neval


def _draw_states_after_rotated(istates, logpost, x, lp, nev, lb, ub, r, rejection, rejection_penalty, replicate_bugs):
    """``slice_sampler.m`` after the rotated part with estimated initial states: they are drawn from the smoother
    (draw_init_state_from_smoother), or by the rotated slice along the eigenvectors of their prior
    (draw_init_state_with_rotated_slice).  With several modes Dynare leaves the modes set for the latter, so
    ``rotated_slice_sampler.m`` moves along the lines between them again instead (registered bug
    slice-modes-rotated-initial-states, noted only: Dynare stops); :meth:`InitStates.rotated_draw` takes the states' own
    directions.  ``nev`` is updated in place.  Returns (x, lp)."""
    if not istates.rotated_draws:
        x, lp, nev_i = istates.draw((False, 5), x, lp, r)
        nev[istates.index[0]] += nev_i
        return x, lp
    x, lp, nev_r = istates.rotated_draw(logpost, x, lb, ub, r, rejection=rejection, rejection_penalty=rejection_penalty)
    nev[istates.index[:len(nev_r)]] = nev_r
    # slice_sampler.m line 100 calls set_init_state(theta, varargin{3:end}) without ys0 (its result is not used): the
    # arguments shift and Octave stops in set_all_parameters.m
    if dynare_bug("slice-init-state-missing-ys0", replicate_bugs):
        raise SamplerError("slice_sampler.m (Dynare 7.2) calls set_init_state(theta, options_, ...) without ys0 after "
                           "draw_init_state_with_rotated_slice in the rotated branch: the arguments shift and Octave stops "
                           "with an error (structure has no member 'nvx')")
    return x, lp


def multimodal_directions(theta, modes, r):
    """Directions of the multimodal rotated slice (``rotated_slice_sampler.m`` with ``sampler_options.mode``): the unit
    vectors from the mode nearest ``theta`` to each other mode, in the order of ``randperm(n - 1)``."""
    n = len(modes)
    dist = [math.sqrt(float(np.sum((theta - m) ** 2))) for m in modes]
    im = int(np.argmin(dist))
    cols = []
    for j in range(n):
        if j != im:
            tmp = modes[j] - modes[im]
            cols.append(tmp / np.linalg.norm(tmp))
    V1 = np.column_stack(cols)
    perm = r.randperm(n - 1, n - 1)
    return V1[:, perm]


def tarb_block(est, current, last_posterior, idx, lb, ub, mlb, mub, jscale, opts, r, optimizer, counter=None):
    """One block of a TaRB-MH iteration (the body of the block loop in ``posterior_sampler_iteration.m``): the block's
    conditional mode from ``current`` by ``optimizer``, the proposal from the inverse Hessian there, Chib and
    Ramamurthy's acceptance. Returns ``(current, last_posterior, accepted, record)``; ``record`` holds the optimum,
    the proposal, the kernel there, the acceptance log-probability and the uniform used."""
    from .estimation import hessian
    counter = [0] if counter is None else counter
    current = np.array(current, float)
    nx = idx.size
    start = current[idx].copy()

    def wrapper(v):
        x = current.copy()
        x[idx] = v
        return x
    kw = ({"bounds": (np.asarray(lb)[idx], np.asarray(ub)[idx]), "assemble": wrapper, "kernel_bounds": (mlb, mub)}
          if getattr(optimizer, "wants_bounds", False) else {})
    xopt = optimizer(lambda v: est.objective(wrapper(v), bounds=(mlb, mub)), start, idx, r, counter, **kw)
    info = {}
    if isinstance(xopt, tuple):
        xopt, info = xopt
    rec = dict(block=np.array(idx), xopt=np.array(xopt), **info)

    def fneg(v):
        counter[0] += 1
        return -est.log_posterior(wrapper(v), bounds=(mlb, mub))
    with np.errstate(all="ignore"):
        hmat = np.reshape(hessian(fneg, xopt, est.options["gstep"]), (nx, nx))
    exact = _rl.exact()
    if np.any(~np.isfinite(hmat)):
        ih = np.eye(nx) * 1e-4
    else:
        if exact:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ih = _rl.inv(hmat)
        else:
            try:
                ih = np.linalg.inv(hmat)
            except np.linalg.LinAlgError:
                ih = np.full((nx, nx), np.inf)
        if np.any(~np.isfinite(ih)):
            ih = np.eye(nx) * 1e-4
    if exact:
        cu, neg = _rl.chol(ih)
        if neg:
            cu = chol_SE(ih)[0]
    else:
        try:
            cu = np.linalg.cholesky(ih).T
        except np.linalg.LinAlgError:
            cu = chol_SE(ih)[0]
    cu = cu * np.asarray(jscale[idx], float)[None, :]                 # R * diag(jscale): column scaling
    if opts["proposal_distribution"] == "rand_multivariate_normal":
        n = nx
        prop = rand_multivariate_normal(r, xopt, cu)
    else:
        n = opts["student_degrees_of_freedom"]
        prop = rand_multivariate_student(r, xopt, cu, n)
    if np.all(prop > lb[idx]) and np.all(prop < ub[idx]):
        counter[0] += 1
        logpost = _safe(lambda y: est.log_posterior(y, bounds=(mlb, mub)), wrapper(prop))
    else:
        logpost = -np.inf
    rec.update(chol=cu, proposal=np.array(prop), log_posterior=logpost)
    accepted = False
    if logpost > -np.inf:
        if opts["proposal_distribution"] == "rand_multivariate_normal":
            fwd = multivariate_normal_pdf(prop, xopt, cu, n)
            bwd = multivariate_normal_pdf(start, xopt, cu, n)
        else:
            fwd = multivariate_student_pdf(prop, xopt, cu, n)
            bwd = multivariate_student_pdf(start, xopt, cu, n)
        with np.errstate(divide="ignore", invalid="ignore"):
            accprob = logpost - last_posterior + _exact_log(bwd) - _exact_log(fwd)   # (6) of Chib and Ramamurthy
        u = r.rand()
        rec.update(accprob=float(accprob), u=u)
        if math.log(u) < accprob:
            current[idx] = prop
            last_posterior = logpost
            accepted = True
    return current, last_posterior, accepted, rec


def tarb_blocks(npar, new_block_probability, r):
    """Random blocks of a TaRB iteration: ``randperm(npar)`` and a new block after each parameter with probability
    ``new_block_probability`` (``rand(npar - 1, 1)``). Returns the list of 0-based index arrays."""
    indices = r.randperm(npar)
    flags = np.atleast_1d(r.rand(npar - 1)) > (1 - new_block_probability) if npar > 1 else np.zeros(0, bool)
    blocks = np.concatenate([[1], 1 + np.cumsum(flags)]).astype(int)
    return [indices[blocks == b] for b in range(1, int(blocks[-1]) + 1)]


def tarb_iteration(est, theta, last_posterior, lb, ub, mlb, mub, jscale, opts, r, optimizer, trace=None):
    """One TaRB-MH iteration (``posterior_sampler_iteration.m``, case ``tailored_random_block_metropolis_hastings``):
    random blocks (:func:`tarb_blocks`), then :func:`tarb_block` for each: the block's conditional mode found by
    ``optimizer`` from the current values, a proposal centred there with the inverse Hessian (``hessian.m``) as
    covariance (``chol_SE`` if it is not positive definite, ``1e-4 I`` if it is not finite) times the block's
    ``jscale``, accepted with Chib and Ramamurthy's probability. ``lb``/``ub``: bounds of the proposals (sampler
    bounds), ``mlb``/``mub``: bounds of the posterior kernel. ``trace``: a list that receives the record of every
    block. Returns ``(theta, log posterior, share of blocks accepted, function evaluations)``."""
    blocks = tarb_blocks(theta.size, opts["new_block_probability"], r)
    current = np.array(theta, float)
    accepted = 0
    counter = [0]
    for idx in blocks:
        current, last_posterior, a, rec = tarb_block(est, current, last_posterior, idx, lb, ub, mlb, mub, jscale, opts,
                                                     r, optimizer, counter)
        accepted += a
        if trace is not None:
            trace.append(rec)
    return current, last_posterior, accepted / len(blocks), counter[0]


# ====================================================================== results
def _mcmc_result_class():
    from .estimation import MCMCResult

    @dataclass
    class SamplerResult(MCMCResult):
        """:class:`pydyn.estimation.MCMCResult` with the sampler's name and diagnostics. For TaRB ``accepted`` holds
        the share of blocks accepted at each iteration and ``acceptance_rate`` its mean (Dynare's
        ``AcceptanceRatio``); for the slice sampler every iteration counts as accepted and ``neval`` (function
        evaluations per iteration; Dynare's ``FunctionEvalPerIteration`` is its mean) is the useful measure."""
        method: str = RWMH
        neval: np.ndarray = field(default=None, repr=False)
        sampler_options: dict = field(default=None, repr=False)
        proposal_center: np.ndarray = field(default=None, repr=False)     # IMH: the mode
        rotation: np.ndarray = field(default=None, repr=False)            # rotated slice: V1
        rotation_widths: np.ndarray = field(default=None, repr=False)     # rotated slice: WR

        @property
        def function_evaluations_per_iteration(self):
            return None if self.neval is None else self.neval.mean(axis=1)
    return SamplerResult


SamplerResult = None          # set on first use (avoids a circular import with pydyn.estimation)


def _result_cls():
    global SamplerResult
    if SamplerResult is None:
        SamplerResult = _mcmc_result_class()
        globals()["SamplerResult"] = SamplerResult
    return SamplerResult


@dataclass
class SMCResult:
    """Result of a sequential Monte Carlo sampler: the final particles (``particles``: (n, parameters), equally
    weighted), their tempered log posterior kernel (``log_posterior``) and log likelihood, the log marginal data
    density estimate (``log_marginal_density``), and per stage the tempering parameter, effective sample size,
    acceptance rate and scale. ``as_mcmc()`` presents the particles as one chain without burn-in, for
    :mod:`pydyn.posterior`."""
    method: str
    particles: np.ndarray
    log_posterior: np.ndarray
    log_likelihood: np.ndarray
    log_marginal_density: float
    names: list
    tempering: np.ndarray
    ess: np.ndarray
    acceptance: np.ndarray
    scale: np.ndarray
    weights: np.ndarray = None
    stages: list = field(default=None, repr=False)
    #: the random source after the sampler's last draw: what Dynare's posterior analyses draw from
    final_rng: object = field(default=None, repr=False)

    @property
    def draws(self):
        """The particles as one chain, (1, n, parameters)."""
        return self.particles[None]

    def as_mcmc(self):
        from .estimation import MCMCResult
        n = self.particles.shape[0]
        return MCMCResult(draws=self.particles[None].copy(), log_posterior=self.log_posterior[None].copy(),
                          acceptance_rate=np.array([np.nan]), names=list(self.names), x0=self.particles[:1].copy(),
                          drop=0.0, accepted=np.ones((1, n), bool))

    def mean(self):
        return self.particles.mean(axis=0)

    def std(self):
        return self.particles.std(axis=0, ddof=1)


# ====================================================================== random sources
def _sources(rng, random, seed, nblocks, previous_draws=0, states=None):
    """(per-chain sources, source for the starting points, numpy generator for prior draws).  ``states``: Octave generator
    states ``[(state_u, state_n), ...]`` (625-element vectors, Dynare's ``record.LastSeeds``) the chains continue from."""
    if random is not None:
        chains = list(random)
        if len(chains) < nblocks:
            raise SamplerError(f"random: {nblocks} random sources needed (one per chain)")
        init = chains[nblocks] if len(chains) > nblocks else None
        gen = np.random.default_rng(seed if seed is not None else 0)
        return chains[:nblocks], init, gen
    if rng == "octave" and states is not None:
        if len(states) < nblocks:
            raise SamplerError(f"states: {nblocks} generator states needed (one per chain)")
        return ([OctaveRandom(0, state_u=u, state_n=n) for u, n in states[:nblocks]], OctaveRandom(seed),
                np.random.default_rng(seed))
    if rng == "octave":
        if previous_draws:
            raise SamplerError("rng='octave' cannot continue chains without the generator states Dynare stored "
                               "(states=...); use the default generators")
        seeds = dynare_chain_seeds(seed, nblocks)
        return [OctaveRandom(s) for s in seeds], OctaveRandom(seed), np.random.default_rng(seed)
    if rng not in (None, "numpy"):
        raise SamplerError(f"rng={rng!r}: use None (numpy generators) or 'octave'")
    ss = np.random.SeedSequence(seed if not previous_draws else [int(seed), int(previous_draws)])
    ch = ss.spawn(nblocks + 2)
    return ([NumpyRandom(np.random.default_rng(c)) for c in ch[:nblocks]], NumpyRandom(np.random.default_rng(ch[nblocks])),
            np.random.default_rng(ch[nblocks + 1]))


# ====================================================================== driver
def _scale_file(path, est):
    from pathlib import Path
    base = est.model.json_dir.parents[2] if hasattr(est.model, "json_dir") else Path(".")
    for c in (Path(path), Path(str(path) + ".mat"), base / path, base / (str(path) + ".mat")):
        if c.is_file():
            from scipy.io import loadmat
            d = loadmat(c, squeeze_me=True)
            if "Scale" not in d:
                raise SamplerError(f"scale_file {c}: no variable Scale")
            return float(d["Scale"])
    raise SamplerError("initial_estimation_checks:: The specified scale_file does not exist.")


def _load_modes(path, est):
    from pathlib import Path
    base = est.model.json_dir.parents[2] if hasattr(est.model, "json_dir") else Path(".")
    for c in (Path(path), Path(str(path) + ".mat"), Path(str(path) + ".npz"), base / path, base / (str(path) + ".mat"),
              base / (str(path) + ".npz")):
        if c.is_file():
            if c.suffix == ".npz":
                with np.load(c) as z:
                    xp = z["xparams"]
            else:
                from scipy.io import loadmat
                xp = loadmat(c)["xparams"]
            xp = np.atleast_2d(np.asarray(xp, float))
            if xp.shape[1] < 2:
                raise SamplerError(f"check_posterior_sampler_options:: Variable xparams loaded in file <{path}> has size "
                                   f"[{xp.shape[0]}x{xp.shape[1]}]: it must contain at least two columns, to allow "
                                   "multi-modal sampling.")
            return [xp[:, j].copy() for j in range(xp.shape[1])]
    raise SamplerError(f"mode_files {path}: no such file")


def _mh_covariance(previous, drop):
    """Mean and covariance of the kept draws of earlier chains (``compute_mh_covariance_matrix.m``)."""
    from . import posterior as _post
    first = getattr(previous, "kept_from", None)                 # record.KeepedDraws: the burn-in of the run that wrote the chain
    if first is None:
        first = _post.first_kept(previous.draws.shape[1], drop)
    x = previous.draws[:, first:, :].reshape(-1, previous.draws.shape[2])
    return _post._recursive_moments(x)


def rotation_from_covariance(V):
    """``[V1, D] = eig(invhess)`` of ``check_posterior_sampler_options.m`` and ``WR = 3 sqrt(diag(D))``.

    Octave inverts the (symmetric positive definite) Hessian through its Cholesky factor, so Dynare's ``invhess`` is
    exactly symmetric and ``eig`` uses LAPACK's symmetric solver ``dsyev`` on the upper triangle: eigenvalues in
    ascending order, eigenvectors with ``dsyev``'s signs. The same call is made here for a matrix that is symmetric up
    to rounding (pydyn's inverse is not exactly symmetric); checked against Dynare's ``V1`` (1e-13). A clearly
    non-symmetric matrix goes to the general solver, as in Octave."""
    V = np.asarray(V, float)
    if _rl.exact():
        # Octave mode: check_posterior_sampler_options.m's eig(invhess) as Octave runs it (dsyev for an exactly symmetric matrix, dgeevx
        # otherwise)
        w, V1 = _rl.eig(V, vectors=True)
        if np.any(np.imag(w) != 0) or np.any(np.imag(V1) != 0):
            raise SamplerError("rotated slice: the proposal covariance has complex eigenvalues")
        d, V1 = np.real(w), np.real(V1)
    elif np.max(np.abs(V - V.T)) <= 1e-10 * np.max(np.abs(V)):
        d, V1 = linalg.eigh(V, driver="ev", lower=False)
    else:
        d, V1 = linalg.eig(V)
        if np.any(np.abs(np.imag(d)) > 0) or np.any(np.abs(np.imag(V1)) > 0):
            raise SamplerError("rotated slice: the proposal covariance has complex eigenvalues")
        d, V1 = np.real(d), np.real(V1)
    return V1, np.sqrt(d) * 3


_EXTRA_KW = {"method", "rng", "random", "sampler_options", "rotation", "optimizer", "verbose", "sampler_bounds",
             "kernel_bounds", "states", "resume", "snapshots", "init_prev", "init_stream", "recover", "dynare_start"}


def dispatch(est, kw) -> bool:
    """True if :meth:`Estimation.sample` must hand over to :func:`sample`: another sampler, keywords of this module,
    or ``posterior_sampler_options`` that the default random-walk sampler does not handle."""
    unknown = set(kw) - _EXTRA_KW
    if unknown:
        raise TypeError(f"sample() got unexpected keyword arguments {sorted(unknown)}")
    method = kw.get("method") or est.options["posterior_sampling_method"]
    if method != RWMH or any(kw.get(k) is not None for k in ("rng", "random", "sampler_options")):
        return True
    opts = sampler_options(RWMH, est.options["posterior_sampler_options"], est, warn=False)
    return opts["proposal_distribution"] != "rand_multivariate_normal" or bool(opts["use_mh_covariance_matrix"]) \
        or _has_key(est.options["posterior_sampler_options"], "scale_file")


def _pairs(spec):
    if not spec:
        return []
    if isinstance(spec, str):
        return read_key_value_string(spec)
    return list(spec.items()) if isinstance(spec, dict) else list(spec)


def _has_key(spec, key):
    return any(k == key for k, _ in _pairs(spec))


def _global_stream_kept_on_stop(fn):
    """A sampler run that stops (an error or an interrupt, e.g. while the starting points are drawn) puts the estimation's
    ``global_rng`` back: the next run on the same object must not go on with the stopped run's generator."""
    @functools.wraps(fn)
    def inner(est, *args, **kwargs):
        missing = object()
        stream = getattr(est, "global_rng", missing)
        try:
            return fn(est, *args, **kwargs)
        except BaseException:
            if stream is not missing:
                est.global_rng = stream
            raise
    return inner


class _SharedGeneratorNeeded(Exception):
    """A slice chain in a worker process needs a draw from the one generator that all chains share (rng='octave', exact mode): the
    chains are then run one after the other."""


#: evaluations of the posterior per parameter and draw of the slice sampler (six to eight), and per parameter of one mode search
#: (``maximize``): only to decide whether starting worker processes repays itself
_SLICE_EVALUATIONS, _MAXIMIZE_EVALUATIONS = 7, 100


@contextlib.contextmanager
def _bounded_support(est, trunc):
    """``prior_trunc = trunc``, with the bounds that follow from it, for one look at ``est``; everything is put back."""
    old = est.options["prior_trunc"], est.lb, est.ub
    try:
        est.options["prior_trunc"] = trunc
        plb, pub = est.prior.bounds(trunc)
        est.lb, est.ub = np.fmax(plb, getattr(est, "user_lb", old[1])), np.fmin(pub, getattr(est, "user_ub", old[2]))
        yield
    finally:
        est.options["prior_trunc"], est.lb, est.ub = old


def _note(text):
    warnings.warn(text, UserWarning, stacklevel=4)


@_global_stream_kept_on_stop
def sample(est, method=None, *, replic=None, nblocks=None, mode=None, cov=None, jscale=None, seed=0, x0=None, drop=None,
           init_scale_factor=None, jumping_covariance=None, load=None, save=None, rng=None, random=None,
           sampler_options=None, rotation=None, optimizer=None, verbose=False, innovations=None, uniforms=None,
           init_innovations=None, tune_jscale=None, sampler_bounds=None, kernel_bounds=None, states=None, resume=None,
           snapshots=None, init_prev=None, init_stream=None, recover=None, dynare_start=False):
    """Run ``method`` (default: the ``posterior_sampling_method`` option) for an :class:`~pydyn.estimation.Estimation`.

    Arguments as :meth:`Estimation.sample <pydyn.estimation.Estimation.sample>`; in addition:

    ``sampler_options``
        overrides the ``posterior_sampler_options`` of the ``.mod`` file (string ``'key',value,...``, dict or pairs).
    ``rng``
        ``None`` (numpy generators from ``seed``) or ``'octave'`` (Dynare's random numbers under Octave: chain ``j``
        seeded with ``seed + 1 + ... + j``, the starting points of several chains drawn after seeding with ``seed``).
    ``random``
        a list of random sources (objects with ``rand``, ``randn``, ``randperm``, such as
        :class:`~pydyn.octave_rng.ArrayRandom`), one per chain and optionally one more for the starting points.
    ``rotation``
        ``(V1, WR)`` for the rotated slice sampler in place of the eigen decomposition of the proposal covariance.
    ``optimizer``
        for TaRB, a function ``(objective, x0, block, random, counter) -> x`` replacing the block mode search.
    ``sampler_bounds``, ``kernel_bounds``
        ``(lb, ub)`` replacing the bounds the proposals are checked against (default: ``est.lb``, ``est.ub``) and those
        of the posterior kernel (default: the prior support with ``prior_trunc``). With ``prior_trunc > 0`` Dynare's
        bounds come from the inverse CDFs of Octave's statistics package evaluated at ``1 - prior_trunc``, which differ
        from scipy's by up to about 1e-8 (relative); passing Dynare's bounds removes that source of difference when
        replaying Dynare's chains.

    ``states``
        with ``rng='octave'`` and ``load``/``resume``: the generator states ``[(uniform, normal), ...]`` (625-element Octave
        state vectors) the chains continue from (Dynare's ``record.LastSeeds``; the draws then equal Dynare's).
    ``resume``
        chains continued from stored points without their earlier draws (``mh_recover``): a dict with ``starts``
        (chains x parameters), ``lp`` (their log posterior), ``d`` (upper Cholesky factor of the proposal covariance, or
        None) and ``js`` (the scale of every parameter); ``load`` is the version that also returns the earlier draws.
    ``snapshots``
        per chain, the numbers of draws after which the state of the Octave generators is recorded (``rng='octave'``):
        the result's ``rng_snapshots[j][count]`` (Dynare stores the state at the end of every MH file).
    ``recover``
        the chains of a run whose processes died (:mod:`pydyn.stopped_chains`): the same call goes on from there.
    ``init_stream``
        with estimated initial states (``estimate_initial_states_endogenous_prior``): the random source Dynare's global stream is
        when the sampler starts, which the initial draw of the states (``posterior_sampler_initialization.m``) uses; by default
        the source of the starting points (the stream seeded with ``seed``).
    ``init_prev``
        ``mh_initialize_from_previous_mcmc``: a dict with ``ix2`` (chains x parameters, the last parameters of the earlier MCMC
        placed on the parameters both runs estimate) and ``new`` (a boolean per parameter: those that start from a draw around
        the mode, as in the several-chains search of ``posterior_sampler_initialization.m``, which a single chain also uses here).

    ``dynare_start``
        set by pydyn's own runs of ``.mod`` files: the slice sampler then starts where Dynare starts even though ``mode=`` is
        passed (below), and nothing is said about it.

    Starting points (``posterior_sampler_initialization.m``): with one chain the mode (the prior mode for the slice
    sampler unless ``slice_initialize_with_mode``); with several, draws around the mode as for the random-walk sampler
    (``mh_init_scale_factor``), or for the slice sampler draws from the truncated priors. ``x0`` overrides them.

    The slice sampler called from Python:

    * ``mode=`` starts there: one chain at the mode, several around it with the proposal covariance (``cov``, else what
      ``jumping_covariance`` selects, by default the inverse Hessian of the mode object), as with
      ``slice_initialize_with_mode``.  Dynare's start (prior mode, or prior draws for several chains) is kept without ``mode=``,
      with ``rng='octave'`` or in the exact mode, and where the sampler options say ``slice_initialize_with_mode`` 0; a
      warning then says what happens.
    * the rotated slice (``rotated`` 1) takes its directions from ``rotation=``, else from ``cov=`` or the inverse Hessian of
      the mode object.
    * with ``prior_trunc=0`` the call uses 1e-10, as ``dynare_estimation_init.m``, and leaves the object's options alone.
    * arguments without effect (``jscale``, ``jumping_covariance``, ``init_scale_factor``, ``cov``, ...) are named in a warning.
    * several chains run in worker processes (``parallel_workers``) when the run is long enough and the numbers are those of
      running them one after the other; ``recover=`` works as for the random-walk sampler.
    """
    from . import posterior as _post
    o = est.options
    method = method or o["posterior_sampling_method"]
    if method in _NOT_PORTED:
        raise NotImplementedError(f"posterior_sampling_method={method!r}: {_NOT_PORTED[method]}")
    bad = [k for k, v in (("innovations", innovations), ("uniforms", uniforms), ("init_innovations", init_innovations))
           if v is not None]
    if bad:
        raise SamplerError(f"{bad} are arguments of the default random-walk sampler; here use random=[ArrayRandom(...), "
                           "...] (pydyn.octave_rng) to supply random numbers")
    target = o["mh_tune_jscale"] if tune_jscale is None else tune_jscale
    if target is not None and target is not False:
        if method != RWMH:
            warnings.warn(("" if tune_jscale is None else "tune_jscale= has no effect here: ")
                          + "mh_tune_jscale is only available with Random Walk Metropolis Hastings!")
        else:
            raise NotImplementedError("mh_tune_jscale with a Student proposal or rng='octave' is not implemented")
    spec = o["posterior_sampler_options"] if sampler_options is None else sampler_options
    opts = globals()["sampler_options"](method, spec, est)
    if recover is not None and method not in (RWMH, IMH, TARB, SLICE):
        raise SamplerError(f"recover: only the random-walk, slice, independent and tailored Metropolis-Hastings samplers run their chains in several processes "
                           f"and keep stopped chains, not {method}")
    if method == "online":
        if load is not None or save is not None:
            raise SamplerError(f"{method}: load and save are not supported for SMC samplers")
        from .online import OnlineError, online_filter
        po = getattr(est, "particle", None)          # None at order 1: results_est then sets est.online_particle
        threshold, initialization = (getattr(est, "online_particle", (0.5, (1, 0.1))) if po is None else
                                     (po.resampling_threshold, (po.initialization, po.initial_state_prior_std)))
        try:
            return online_filter(est, est.x0 if mode is None else mode.x, opts, pruning=bool(po is not None and po.pruning),
                                 threshold=threshold, verbose=verbose, initialization=initialization)
        except OnlineError as exc:
            raise SamplerError(str(exc)) from None
    if method == "dime_mcmc":
        if load is not None or save is not None:
            raise SamplerError(f"{method}: load and save are not supported for SMC samplers")
        from .dime import dime
        return dime(est, opts, seed=seed, rng=rng, random=random, verbose=verbose)
    if method in SMC:
        if load is not None or save is not None:
            raise SamplerError(f"{method}: load and save are not supported for SMC samplers")
        fn = hssmc if method == "hssmc" else dsmh
        return fn(est, opts=opts, seed=seed, rng=rng, random=random, verbose=verbose)
    if not est.prior.is_bayesian:
        raise SamplerError("the sampler needs priors")
    log = print if verbose else (lambda *_: None)
    replic = int(o["mh_replic"] if replic is None else replic)
    drop = o["mh_drop"] if drop is None else drop
    trunc = o["prior_trunc"]
    bounded = contextlib.nullcontext
    if method == SLICE and not trunc:
        trunc = 1e-10                              # dynare_estimation_init.m: slice requires bounded support
        warnings.warn("slice requires bounded support: prior_trunc=1e-10 is used for this call (as Dynare's "
                      "dynare_estimation_init.m sets it); the estimation object keeps prior_trunc=0", UserWarning, stacklevel=3)

        def bounded():
            return _bounded_support(est, 1e-10)
    mlb, mub = est.prior.bounds(trunc) if kernel_bounds is None else (np.asarray(kernel_bounds[0], float),
                                                                       np.asarray(kernel_bounds[1], float))
    if sampler_bounds is None:                                                           # sampler_options.bounds
        with bounded():
            slb, sub = (np.array(b, float) for b in est.mcmc_sampler_bounds())
    else:
        slb, sub = np.asarray(sampler_bounds[0], float), np.asarray(sampler_bounds[1], float)
    istates = None
    if o.get("estimate_initial_states_endogenous_prior"):
        from .init_states import InitStates
        if method != SLICE:
            raise SamplerError("Init state estimation with endogenous prior is only compatible with slice sampler")
        if o.get("kalman_algo") == 5 and replic > 0:
            # posterior_sampler_initialization.m draws the first initial states with draw_init_state_from_smoother.m, which runs
            # DsgeSmoother with kalman_algo=5 and smoother_redux: Dynare 7.2 stops there with this message (Octave probe of 26 Dec)
            raise SamplerError("eehat(_,1): out of bound 0 (dimensions are 0x0): Dynare 7.2 cannot draw estimated initial states "
                               "with kalman_algo=5, so no chain can be run. The likelihood, the mode (mode_compute, mh_replic=0) and "
                               "the smoother work; to sample use kalman_algo=1 (normal shocks only)")
        # several chains, slice_initialize_with_mode and mh_initialize_from_previous_mcmc start as Dynare's
        # (posterior_sampler_initialization.m: the initial states of each starting point are drawn from the smoother); load_mh_file /
        # mh_recover continue the stored chains; x0 (pydyn's own starting points, no Dynare counterpart) is taken as given
        rep_ = bool(getattr(est.model, "_replicate_dynare_bugs", False))
        istates = InitStates(est, (mlb, mub), (slb, sub), fast_rejection=bool(opts.get("fast_likelihood_evaluation_for_rejection")),
                             replicate_bugs=rep_, rotated_draws=bool(opts["draw_init_state_with_rotated_slice"])
                             and not opts["draw_init_state_from_smoother"])
        # posterior_sampler_iteration.m: with draw_init_state_from_smoother the objective must be dsge_likelihood (the smoother's
        # arguments are dsge_likelihood's); dsge_conditional_likelihood_1, dsge_var_likelihood, non_linear_dsge_likelihood and
        # occbin.IVF_posterior stop at the first slice iteration
        from .nonlinear_estimation import NonlinearEstimation
        other = bool(o["conditional_likelihood"] or (o["dsge_var"] is not None and o["dsge_var"] is not False)
                     or isinstance(est, NonlinearEstimation) or getattr(est, "uses_inversion_filter", lambda: False)())
        if other and not istates.rotated_draws:
            raise SamplerError("draw_init_state_from_smoother:: I cannot determine the input arguments for DsgeSmoother")
        if other:
            # draw_init_state_with_rotated_slice with another objective function: Dynare 7.2 draws the initial states along the prior of
            # the Kalman filter's state while the chain's posterior is that other function, and still calls
            # draw_init_state_from_smoother (dsge_likelihood and the Kalman smoother) after projected slice steps
            raise NotImplementedError("slice: draw_init_state_with_rotated_slice with an objective function other than dsge_likelihood "
                                      "(conditional_likelihood, dsge_var, order 2 and 3, the OccBin inversion filter) is refused: "
                                      "Dynare 7.2 mixes the two objectives there")
    if method == SLICE and (np.any(np.isinf(slb)) or np.any(np.isinf(sub))):
        raise SamplerError('The option "slice" is inconsistent with prior_trunc=0.')

    def logpost(x):
        return est.log_posterior(x, bounds=(mlb, mub))
    if method == SLICE and _pure(est):
        # slice_sampler.m evaluates the posterior again at the current point before every parameter's step: one evaluation in six to eight
        logpost = _last_kept(logpost)

    # slice: fast_likelihood_evaluation_for_rejection (rejection_objective_function.m)
    rejpost = None
    if method == SLICE and opts.get("fast_likelihood_evaluation_for_rejection"):
        def rejpost(x, thr):
            return est.rejection_log_posterior(x, thr, bounds=(mlb, mub))
    rej_pen = float(opts.get("fast_likelihood_evaluation_for_rejection_penalty", 10.0))

    previous, asked_blocks = None, nblocks
    if load is not None:
        previous = load if hasattr(load, "draws") else _post.load_chains(load)
        if list(previous.names) != list(est.names):
            raise SamplerError("load: the stored chains are for other parameters")
        nblocks = previous.draws.shape[0]
        if replic == 0:
            return previous
    if resume is not None:
        nblocks = len(resume["starts"])
    nblocks = int(o["mh_nblck"] if nblocks is None else nblocks)
    from . import stopped_chains as _stopped
    stopped = None if recover is None else _stopped.read(recover, est.names, method, replic, nblocks, int(seed))
    cont = previous is not None or resume is not None or stopped is not None       # chains continued from stored points
    stored = previous is not None or resume is not None          # the same, as the run that recover= repeats saw it
    chain_rand, init_rand, gen = _sources(rng, random, seed, nblocks, 0 if previous is None else previous.draws.shape[1],
                                          states)
    init_states = [r.get_state() for r in chain_rand] if all(hasattr(r, "get_state") for r in chain_rand) else None
    # jscale (set_prior.m, dynare_estimation_init.m) and scale_file
    js, base = est.jscale(jscale)
    if getattr(mode, "scale", None) is not None and jscale is None:
        js, base = np.full(est.n, float(mode.scale)), float(mode.scale)     # mode_compute=6: options_.mh_jscale = Scale
    if method in (RWMH, TARB) and _has_key(spec, "scale_file"):
        sc = _scale_file(dict(_pairs(spec))["scale_file"], est)
        js, base = np.full(est.n, sc), sc
    # the proposal covariance (invhess after set_mcmc_jumping_covariance.m) and xparam1
    xmode = np.asarray(mode.x if hasattr(mode, "x") else (est.x0 if mode is None else mode), float)
    inv_h = getattr(mode, "inv_hessian", None)
    use_mh_cov = bool(opts.get("use_mh_covariance_matrix", 0))
    kind = o["mcmc_jumping_covariance"] if jumping_covariance is None else jumping_covariance

    used = set()                                  # the arguments that took part (for the warnings of the slice sampler)

    def mode_covariance():
        return np.asarray(cov, float) if cov is not None else _post.jumping_covariance(est, kind, inv_h)
    V = None
    prior_start = False                           # slice: start from the prior mode / prior draws
    V1 = WR = None
    if method == SLICE:
        if opts["mode_files"] is not None:
            opts["mode"] = _load_modes(opts["mode_files"], est)
            opts["rotated"], opts["WR"] = 1, None
        multimodal = bool(opts.get("mode"))
        with_mode = bool(opts["slice_initialize_with_mode"]) and not stored   # reset to 0 by load_mh_file
        # mode= passed from Python starts there (at_mode), unless the call reproduces Dynare or the options say otherwise
        dynare_like = rng == "octave" or _rl.exact()
        written_off = not opts["slice_initialize_with_mode"] and (
            _has_key(spec, "slice_initialize_with_mode")
            or "slice_initialize_with_mode" in (o.get("posterior_sampler_fields") or {}))
        at_mode = (not dynare_start and mode is not None and not with_mode and not stored and x0 is None and init_prev is None
                   and not dynare_like and not written_off)
        no_covariance = cov is None and inv_h is None and isinstance(kind, str) and kind == "hessian"
        if at_mode and nblocks > 1 and no_covariance:
            raise SamplerError(f"slice: {nblocks} chains start around mode=, and the draws of their starting points need a covariance. "
                               "Pass cov=..., or a mode object that has inv_hessian (mode=est.mode()), or "
                               "jumping_covariance='prior_variance', or the starting points themselves as x0= (chains x parameters)")
        if with_mode and mode is None and cov is None:
            raise SamplerError('check_posterior_sampler_options:: The option "slice_initialize_with_mode" is inconsistent '
                               "with mode_compute=0 or empty mode_file.")
        if not with_mode and not stored and not at_mode:
            # dynare_estimation_1.m with mh_posterior_mode_estimation: start at the prior mode (the prior mean for
            # uniform priors and where the mode is outside the bounds); invhess is the diagonal of the prior variances
            prior_start = True
            xmode = prior_mode(est.prior)
            k = np.isnan(xmode)
            xmode[k] = est.prior.p1[k]
            out = (xmode < slb) | (xmode > sub)
            xmode[out] = est.prior.p1[out]
        if previous is not None and use_mh_cov:
            V = _mh_covariance(previous, drop)[1]
        elif with_mode or (at_mode and nblocks > 1):
            V = mode_covariance()
            used.add("covariance")
        elif multimodal:
            var = np.asarray(est.prior.p2, float) ** 2
            var[np.isinf(var)] = 1.0
            V = np.diag(var)
        if opts["rotated"] and not multimodal:
            if rotation is not None:
                used.add("rotation")
                V1 = np.asarray(rotation[0], float)
                WR = None if rotation[1] is None else np.asarray(rotation[1], float)
            else:
                Vr = V
                if previous is not None and use_mh_cov:
                    used.add("earlier chains")
                elif Vr is None and not dynare_start and (cov is not None or inv_h is not None or jumping_covariance is not None
                                                          or (at_mode and not no_covariance)):
                    # called from Python: cov= or the mode object's Hessian give the directions without slice_initialize_with_mode
                    Vr = mode_covariance()
                    used.add("covariance")
                    if np.linalg.eigvalsh(0.5 * (Vr + Vr.T)).min() <= 0:
                        raise SamplerError("rotated slice: the covariance that gives the directions (cov=, or the inverse of the "
                                           f"Hessian at the mode) is not positive definite. {est.NOT_PD_REMEDY}")
                if Vr is None:
                    raise SamplerError("check_posterior_sampler_options:: Rotated slice cannot start: there is no previous "
                                       "MCMC to load (with use_mh_covariance_matrix) or the Hessian at the mode is not "
                                       "computed (use slice_initialize_with_mode)"
                                       + ("" if dynare_start else ". From Python: pass cov=..., a mode object that has inv_hessian "
                                                                   "(mode=est.mode()) or rotation=(V1, WR)"))
                V1, WR = rotation_from_covariance(Vr)
        if not opts["rotated"] and not with_mode and not stored and not (at_mode and nblocks > 1):
            V = None                              # invhess = []: several chains start from prior draws
    elif previous is not None and use_mh_cov and stopped is None:
        V = _mh_covariance(previous, drop)[1]
    elif method in (RWMH, IMH, TARB) and not cont:
        V = mode_covariance()                     # TaRB: only for the starting points of several chains
    d = None
    if stopped is not None:
        d, js, base, xmode = stopped.proposal_chol, stopped.jscale_vector, stopped.jscale, stopped.center.copy()
    elif cont and method in (RWMH, IMH, TARB) and not use_mh_cov:
        # set_proposal_density_to_previous_value.m: the stored proposal covariance and scales
        if resume is not None:
            d, js = resume["d"], np.asarray(resume["js"], float)
            base = float(np.mean(js))
        else:
            d, js, base = previous.proposal_chol, np.asarray(previous.jscale_vector, float), previous.jscale
        if d is None and method != TARB:
            raise SamplerError("load: the stored chains carry no proposal density")
    elif V is not None:
        if _rl.exact():                           # posterior_sampler_initialization.m: d = chol(vv)
            d, neg = _rl.chol(V)
        else:
            try:
                d, neg = np.linalg.cholesky(V).T, 0
            except np.linalg.LinAlgError:
                neg = 1
        if neg:                                   # Dynare stops here too
            what = ("the inverse of the Hessian at the mode" if cov is None and isinstance(kind, str) and kind == "hessian"
                    else "the proposal covariance matrix")
            raise SamplerError(f"chol: input matrix must be positive definite: {what} is not positive definite, so the "
                               f"sampler has no proposal distribution. {est.NOT_PD_REMEDY}")
    if method == IMH and previous is not None and mode is None and stopped is None:
        if getattr(previous, "proposal_center", None) is None:
            raise SamplerError("load: the independent sampler needs the mode (proposal centre): pass mode=...")
        xmode = np.asarray(previous.proposal_center, float)
    W1 = opts.get("initial_step_size", 0.8) * (sub - slb) if method == SLICE else None
    # a likelihood that draws from Dynare's global stream (pydyn.nonlinear_estimation, nonlinear_filter_initialization=2)
    # draws, during the sampler, from the generator that is Dynare's global stream at that moment (rng='octave')
    _global0 = getattr(est, "global_rng", None) if hasattr(est, "global_rng") else None
    _swap = hasattr(est, "global_rng") and rng == "octave" and random is None

    def _use_global(gen_):
        if _swap and gen_ is not None:
            est.global_rng = gen_
    # starting points
    starts, lp0 = np.empty((nblocks, est.n)), np.empty(nblocks)
    if stopped is not None:
        starts, lp0 = stopped.starts.copy(), stopped.start_log_posterior.copy()
    elif resume is not None:
        starts, lp0 = np.array(resume["starts"], float).reshape(nblocks, est.n), np.array(resume["lp"], float).reshape(nblocks)
    elif previous is not None:
        starts, lp0 = previous.draws[:, -1, :].copy(), previous.log_posterior[:, -1].copy()
    elif x0 is not None:
        x0 = np.asarray(x0, float).reshape(nblocks, est.n)
        for j in range(nblocks):
            starts[j], lp0[j] = x0[j], logpost(x0[j])
            if not np.isfinite(lp0[j]):
                raise SamplerError(f"chain {j}: the log posterior is not finite at the starting point")
    elif nblocks == 1 and init_prev is None:
        if not (np.all(xmode >= mlb) and np.all(xmode <= mub)):
            raise SamplerError("Initialization failed: the " + ("prior" if prior_start else "posterior")
                               + " mode lies outside the prior bounds")
        if istates is not None:
            # posterior_sampler_initialization.m, one chain: draw_init_state_from_smoother(init=true) with Dynare's global stream
            xmode = istates.draw(True, xmode, np.nan, init_stream if init_stream is not None else init_rand)[0]
            if not (np.all(xmode >= mlb) and np.all(xmode <= mub)):
                raise SamplerError("Initialization failed: the prior mode lies outside the prior bounds")
        starts[0], lp0[0] = xmode, logpost(xmode)
    else:
        factor = o["mh_init_scale_factor"] if init_scale_factor is None else init_scale_factor
        fixed = o["mh_init_scale"] if init_scale_factor is None else None
        # posterior_sampler_initialization.m resets Dynare's global stream to the seed (init_rand) and evaluates the
        # candidates with it: a likelihood that draws from the global stream (nonlinear_filter_initialization=2) takes
        # its numbers between the candidates'
        _use_global(init_rand)
        # posterior_sampler_initialization.m: starting points drawn from the prior evaluate the likelihood with OccBin's
        # brute_force_extra_regime_guess off (a local copy of options_)
        scope = est.starting_point_scope() if (d is None and hasattr(est, "starting_point_scope")) else contextlib.nullcontext()
        with scope:
            for j in range(nblocks):
                validate, init_iter, trial = False, 0, 1
                while not validate and trial <= 10:
                    if d is None:
                        cand = prior_draw(est.prior, mlb, mub, init_rand, gen)
                    else:
                        # d * mh_init_scale, or d * mh_init_scale_factor * mh_jscale (left to right)
                        cand = rand_multivariate_normal(init_rand, xmode, d * fixed if fixed is not None else (d * factor) * base)
                    if np.all(cand >= mlb) and np.all(cand <= mub):
                        if istates is not None:
                            # estimated initial states: draw_init_state_from_smoother(init=true) on the candidate, from Dynare's global stream
                            # (case 1 of posterior_sampler_initialization.m reseeds the global stream first: init_rand)
                            cand = istates.draw(True, cand, np.nan, init_rand)[0]
                        if init_prev is not None:            # ix2(j,new_estimated_parameters) = candidate(new_estimated_parameters)
                            full = np.array(init_prev["ix2"], float).reshape(nblocks, est.n)[j].copy()
                            new = np.asarray(init_prev["new"], bool)
                            full[new] = cand[new]
                            cand = full
                        lp = logpost(cand)
                        if np.isfinite(lp):
                            starts[j], lp0[j], validate = cand, lp, True
                    init_iter += 1
                    if not validate and init_iter > 100:
                        if fixed is not None:
                            fixed *= 0.9
                        else:
                            factor *= 0.9
                        trial += 1
                if not validate:
                    raise SamplerError(f"I'm unable to find a starting value for block {j + 1}.")
    if method == SLICE and not dynare_start:
        if at_mode and nblocks == 1 and not cont and not np.isfinite(lp0[0]):
            raise SamplerError("slice: the log posterior is not finite at mode=; pass another starting point as mode= or x0=")
        drawn_at_start = not cont and x0 is None and not (nblocks == 1 and init_prev is None)
        around = drawn_at_start and d is not None
        rotation_from_V = "covariance" in used and V1 is not None
        covariance_used = "covariance" in used and (around or rotation_from_V)
        start_is_mode = not stored and x0 is None and (at_mode or with_mode)
        if stopped is None and not stored and x0 is None and not at_mode and not with_mode:
            if mode is not None:
                why = ("with rng='octave' or in the exact mode the sampler starts where Dynare starts" if dynare_like
                       else "the sampler options say slice_initialize_with_mode 0" if written_off
                       else "mh_initialize_from_previous_mcmc gives the starting points")
                _note(f"slice: mode= is not the starting point, because {why}"
                      + (" (its Hessian still gives the directions of the rotated slice)" if rotation_from_V and cov is None else "")
                      + ". To start at the mode put 'slice_initialize_with_mode',1 among the sampler options, or pass x0=")
            if mode is not None or not dynare_like:
                values = ", ".join(f"{v:.6g}" for v in lp0)
                where = ("from the prior mode" if nblocks == 1 and init_prev is None else
                         "from draws from the priors" if d is None else "from draws around the prior mode")
                how = ("" if mode is not None else
                       ". To start at the posterior mode pass mode=est.mode()" if not dynare_like else "")
                _note(f"slice: the chains start {where}, as in Dynare; log posterior there: {values}{how}")
        elif mode is not None and not start_is_mode and not (cov is None and covariance_used):
            _note("slice: mode= has no effect here: " + ("continued chains start from their stored points" if cont else
                                                       "x0= gives the starting points"))
        if cov is not None and not covariance_used:
            _note("slice: cov= has no effect here: it gives the directions of the rotated slice (without rotation=) and the spread of "
                  "several starting points around the mode, and this call has neither")
        if jumping_covariance is not None and not (covariance_used and cov is None):
            _note("slice: jumping_covariance= has no effect here" + (": cov= is used" if cov is not None else ""))
        if jscale is not None and not around:
            _note("slice: jscale= has no effect here: the slice sampler has no jumping scale (it only widens the draws of several "
                  "starting points around the mode)")
        if init_scale_factor is not None and not around:
            _note("slice: init_scale_factor= has no effect here: no starting point is drawn around the mode")
        if rotation is not None and "rotation" not in used:
            _note("slice: rotation= has no effect here: " + ("the multimodal slice takes its directions from the modes" if opts["rotated"]
                                                           else "the sampler options do not set rotated 1"))
        if x0 is not None and cont:
            _note("slice: x0= has no effect here: continued chains start from their stored points")
    if method == SLICE and not dynare_start:
        if optimizer is not None:
            _note("slice: optimizer= has no effect: it is the block optimiser of the tailored random block sampler")
        if previous is not None and asked_blocks is not None and int(asked_blocks) != nblocks:
            _note(f"slice: nblocks= has no effect with load=: the {nblocks} stored chains are continued")
        for name, value in (("states", states), ("snapshots", snapshots)):
            if value is not None and not (rng == "octave" and random is None):
                _note(f"slice: {name}= has no effect without rng='octave'")
        if init_stream is not None and istates is None:
            _note("slice: init_stream= has no effect: no initial states are estimated")
    # TaRB optimiser
    if method == TARB:
        optimizer = optimizer or _tarb_optimizer(est, opts)
    maximize = None
    if method == SLICE and opts["maximize"]:
        # posterior_sampler_iteration.m: each "draw" is a full mode search from the last one by mode_compute, with the
        # estimation's optim options and the sampler's bounds
        maximize = _tarb_block_minimizer(est, {}, opts["mode_compute"])
    if method == SLICE and opts["maximize_using_mh_bounds"]:
        if previous is None:
            raise SamplerError("check_posterior_sampler_options:: the maximize_using_mh_bounds requires the load_mh_file option.")
        # check_posterior_sampler_options.m: the search stays near the range of the stored draws
        stored = np.asarray(previous.draws, float).reshape(-1, est.n)
        lo, hi = stored.min(axis=0), stored.max(axis=0)
        slb, sub = (np.maximum(np.minimum(lo * 0.99, lo - 1e-6), 0.5 * (lo + slb)),
                    np.minimum(np.maximum(hi * 1.01, hi + 1e-6), 0.5 * (hi + sub)))
    chol_prop = None if d is None else d * js[None, :]
    student = opts.get("proposal_distribution") == "rand_multivariate_student"
    if method == IMH and student and "student_degrees_of_freedom" not in opts:
        raise SamplerError("independent_metropolis_hastings with rand_multivariate_student: set "
                           "student_degrees_of_freedom (Dynare 7.2 has no default for this sampler and stops)")
    dof = opts.get("student_degrees_of_freedom")
    draws = np.empty((nblocks, replic, est.n))
    logpo = np.empty((nblocks, replic))
    acc = np.empty((nblocks, replic), float if method == TARB else bool)
    neval = np.empty((nblocks, replic))
    prior_flags = [bool(opts.get("use_prior_draws", False))] * nblocks
    want = [set(int(c) for c in w) for w in snapshots] if snapshots is not None else [set()] * nblocks
    # prior draws of a slice chain (use_prior_draws, a stuck parameter, a point without a posterior): with numpy random numbers every
    # chain and draw has its own generator for the gamma, beta, ... priors; rng='octave' and the exact mode keep the one generator
    # that the starting points and then the chains use in turn
    own_generators = method == SLICE and random is None and rng != "octave" and not _rl.exact()
    needs_generator = not bool(np.all(np.isin(est.prior.shape, (3, 5)))) if method == SLICE else False
    before_draws = 0 if previous is None else previous.draws.shape[1]
    if own_generators:
        entropy = int(seed) if seed is not None else int(gen.integers(2 ** 63))
    if stopped is not None and "generator" in stopped.extra:
        gen.bit_generator.state = stopped.extra["generator"]
    after_starts = gen.bit_generator.state

    def run_chain(j, record=None):
        # one chain: its own random source, its own outputs (so chains can run in parallel processes)
        r = chain_rand[j]
        _use_global(r)                             # posterior_sampler_core.m: the chain's generator is the global stream
        snap = {}
        dj, lj = np.empty((replic, est.n)), np.empty(replic)
        aj, nj = np.empty(replic, acc.dtype), np.empty(replic)
        x, lp = starts[j].copy(), float(lp0[j])

        made = [None, None]                        # (draw number, its generator)

        def pdraw(r=r):
            if own_generators:
                if made[0] != t:
                    made[:] = t, np.random.default_rng(np.random.SeedSequence([entropy, 0x51CE, j, before_draws + t]))
                return prior_draw(est.prior, mlb, mub, r, made[1])
            if method == SLICE and needs_generator and record is not None:
                raise _SharedGeneratorNeeded("a slice chain needs the generator that all chains share")
            return prior_draw(est.prior, mlb, mub, r, gen)
        first = 0
        if stopped is not None and stopped.done[j]:
            before = stopped.chains[j]
            first = stopped.done[j]
            dj[:first], lj[:first], aj[:first], nj[:first] = (before[k] for k in ("draws", "log_posterior", "accepted", "neval"))
            x, lp = dj[first - 1].copy(), float(lj[first - 1])
            prior_flags[j] = prior_flags[j] and bool(before.get("flag", 1))
            _stopped.unpack(before["state"], r)
            snap.update({int(v[0]): (v[1:626].copy(), v[626:].copy()) for v in before["snap"]})
            if record is not None:
                record.save(first, dj, lj, aj, nj, r, snap, prior_flags[j])
        for t in range(first, replic):
            if method == SLICE and maximize is not None:
                x = maximize(lambda v: est.objective(v, bounds=(mlb, mub)), np.array(x, float), np.arange(est.n), r, [0],
                                   bounds=(slb, sub), assemble=lambda v: v, kernel_bounds=(mlb, mub))[0]
                lp = logpost(x)                     # -fval of the optimiser
                a, ne = True, 1.0
            elif method == SLICE:
                rep_bugs = bool(getattr(est.model, "_replicate_dynare_bugs", False))
                if opts["rotated"]:
                    if opts.get("mode"):
                        Vm = multimodal_directions(x, opts["mode"], r)
                        x, lp, nev = rotated_slice_iteration(logpost, x, slb, sub, Vm, None, r, rejection=rejpost,
                                                             rejection_penalty=rej_pen, init_states=istates)
                        if istates is not None:
                            # slice_sampler.m: the states are drawn after the rotated part, and the coordinate part draws
                            # them again at its end
                            x, lp = _draw_states_after_rotated(istates, logpost, x, lp, nev, slb, sub, r, rejpost, rej_pen,
                                                               rep_bugs)
                        x, lp, nev2, prior_flags[j] = slice_iteration(logpost, x, slb, sub, W1, r, pdraw,
                                                                      prior_flags[j], lp, log, init_states=istates,
                                                                      replicate_bugs=rep_bugs,
                                                                      rejection=rejpost, rejection_penalty=rej_pen)
                        nev = np.sum(nev) + np.sum(nev2)
                    else:
                        x, lp, nev = rotated_slice_iteration(logpost, x, slb, sub, V1, WR, r, rejection=rejpost,
                                                             rejection_penalty=rej_pen, init_states=istates)
                        if istates is not None:
                            x, lp = _draw_states_after_rotated(istates, logpost, x, lp, nev, slb, sub, r, rejpost, rej_pen,
                                                               rep_bugs)
                else:
                    x, lp, nev, prior_flags[j] = slice_iteration(logpost, x, slb, sub, W1, r, pdraw, prior_flags[j], lp,
                                                                 log, init_states=istates, replicate_bugs=rep_bugs,
                                                                 rejection=rejpost, rejection_penalty=rej_pen)
                a, ne = True, float(np.sum(nev))
            elif method == TARB:
                x, lp, a, ne = tarb_iteration(est, x, lp, slb, sub, mlb, mub, js, opts, r, optimizer)
            else:
                center = x if method == RWMH else xmode
                if student:
                    par = rand_multivariate_student(r, center, chol_prop, dof)
                else:
                    par = rand_multivariate_normal(r, center, chol_prop)
                if np.all(par > slb) and np.all(par < sub):
                    lpp = _safe(logpost, par)
                else:
                    lpp = -np.inf
                if method == RWMH:
                    ratio = lpp - lp
                else:
                    if student:
                        qo, qn = (multivariate_student_pdf(x, xmode, chol_prop, dof),
                                  multivariate_student_pdf(par, xmode, chol_prop, dof))
                    else:
                        qo, qn = (multivariate_normal_pdf(x, xmode, chol_prop, est.n),
                                  multivariate_normal_pdf(par, xmode, chol_prop, est.n))
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ratio = lpp - lp + np.log(qo) - np.log(qn)
                a = bool(lpp > -np.inf and math.log(r.rand()) < ratio)
                if a:
                    x, lp = par, lpp
                ne = 1.0
            dj[t], lj[t], aj[t], nj[t] = x, lp, a, ne
            every = getattr(est, "_progress", None)
            if every is not None and ((t + 1) % every == 0 or t + 1 == replic):
                from .estimation import progress_line
                progress_line(j, t + 1, replic, aj[:t + 1], lp)
            if t + 1 in want[j]:
                snap[t + 1] = r.get_state()
            if record is not None and (record.due() or t + 1 == replic):
                record.save(t + 1, dj, lj, aj, nj, r, snap, prior_flags[j])
        tied = None if istates is None else (istates._tied, istates.saw_untied)
        return dj, lj, aj, nj, r, prior_flags[j], snap, tied

    # chains in parallel processes when possible: each returns its generator, whose final state is copied back (the
    # last one continues Dynare's global stream), so the results are those of running the chains one after the other
    workers = est._parallel_workers(nblocks, replic) if hasattr(est, "_parallel_workers") else 1
    if method == SLICE and hasattr(est, "_parallel_workers"):
        # one draw of the slice sampler costs many evaluations: the decision goes by evaluations, not by draws
        per_draw = (_MAXIMIZE_EVALUATIONS if maximize is not None else _SLICE_EVALUATIONS) * est.n
        workers = est._parallel_workers(nblocks, replic * per_draw)
        # one after the other where a chain leaves something for the next: a likelihood that depends on the evaluations before it,
        # recorded random numbers (pydyn.replay), use_prior_draws with the shared generator
        from . import replay
        if workers > 1 and (not _fixed_function(est) or replay.current() is not None or not _parallel.available()
                            or (not own_generators and needs_generator and any(prior_flags))):
            workers = 1
            if (est.parallel_workers or 1) > 1:
                warnings.warn("slice: the chains run one after the other (with these options a chain depends on the ones before it, or "
                              "no worker processes are available); the numbers are those of a serial run",
                              _parallel.ParallelFallbackWarning, stacklevel=3)
    if not all(type(r) in (OctaveRandom, NumpyRandom) for r in chain_rand[:nblocks]):
        workers = 1      # caller-supplied sources

    def make_stopped(chains):
        out = _stopped.StoppedChains(list(est.names), method, replic, int(seed), starts, lp0, d, np.asarray(js, float), float(base),
                                     xmode, chains)
        if method == SLICE:
            out.extra["generator"] = after_starts
        return out

    def chain(j, record):
        if method != SLICE or record is None:
            return run_chain(j, record)
        # a slice chain in a worker process hands its warnings back, so that they reach the caller as in a serial run
        with warnings.catch_warnings(record=True) as said:
            out = run_chain(j, record)
        return out + ([(str(w.message), w.category, w.filename, w.lineno) for w in said],
                      set(getattr(est.model, "_dynare_bug_seen", ())))

    def one_after_the_other():
        return [run_chain(j, None) for j in range(nblocks)]
    try:
        try:
            results = _stopped.run(est, chain, nblocks, workers, make_stopped, save, want)
        except _SharedGeneratorNeeded:           # the workers' copies are dropped: nothing here has moved
            results = one_after_the_other()
        else:
            # the slice sampler's test for tied initial states stays on once it has been met: a later chain that met an untied
            # point on its own would not have, had it run after the chain that found the tie
            ties = [r[7] for r in results]
            if workers > 1 and istates is not None and any(a[0] and b[1] for i, a in enumerate(ties) for b in ties[i + 1:]):
                results = one_after_the_other()
    finally:
        if _swap:
            est.global_rng = _global0                  # the caller copies the last chain's state into it (final_rng)
    rng_snapshots, passed_on = [], set()
    for j, (dj, lj, aj, nj, rj, pf, sj, _, *from_worker) in enumerate(results):
        if from_worker:
            for text, category, filename, lineno in from_worker[0]:
                if (text, category) not in passed_on:
                    passed_on.add((text, category))
                    warnings.warn_explicit(text, category, filename, lineno)
            if hasattr(est.model, "_dynare_bug_seen"):
                est.model._dynare_bug_seen |= from_worker[1]
        draws[j], logpo[j], acc[j], neval[j], prior_flags[j] = dj, lj, aj, nj, pf
        rng_snapshots.append(sj)
        if rj is not chain_rand[j]:
            chain_rand[j].__dict__.update(rj.__dict__)
    cls = _result_cls()
    x_init = starts
    if previous is not None:
        draws = np.concatenate([previous.draws, draws], axis=1)
        logpo = np.concatenate([previous.log_posterior, logpo], axis=1)
        if previous.accepted is not None:
            acc = np.concatenate([np.asarray(previous.accepted, acc.dtype), acc], axis=1)
        pn = getattr(previous, "neval", None)
        neval = np.concatenate([pn if pn is not None else np.ones(previous.log_posterior.shape), neval], axis=1)
        x_init = previous.x0
    out = cls(draws=draws, log_posterior=logpo, acceptance_rate=np.asarray(acc, float).mean(axis=1), names=list(est.names),
              x0=x_init, drop=drop, accepted=acc, jscale=float(base), jscale_vector=np.array(js, float),
              proposal_chol=None if d is None else np.array(d), method=method, neval=neval, sampler_options=opts,
              proposal_center=xmode.copy() if method == IMH else None, rotation=V1, rotation_widths=WR)
    # the generators of the last chain: under rng='octave' they are Dynare's global streams when the chains are done
    # (posterior_sampler.m runs the chains one after the other, each loading its own generator state)
    out.final_rng = chain_rand[-1] if (rng == "octave" and random is None and nblocks) else None
    # what Dynare's record keeps: the starting points and their log posterior, the generator states at the start, at the
    # requested draw counts and at the end of every chain (rng='octave')
    out.initial_log_posterior = np.array(lp0, float)
    octave = rng == "octave" and random is None
    out.init_states = init_states if octave else None
    out.rng_snapshots = rng_snapshots if octave else None
    out.final_states = [r.get_state() for r in chain_rand] if octave else None
    if save is not None:
        _post.save_chains(save, out)
    return out


def _tarb_optimizer(est, opts):
    """The block mode search of TaRB: ``mode_compute`` of the sampler options (default 4, csminwel with Dynare's
    defaults and ``optim`` overrides, silent). The random numbers csminwel uses at a "cliff" come from the chain's
    uniform stream, as in Dynare."""
    from .estimation import _parse_optim, csminwel
    mc = opts["mode_compute"]
    if mc != 4:
        return _tarb_block_minimizer(est, opts, mc)
    opt = _parse_optim(opts.get("optim_opt") or est.options["optim"])
    from .estimation import refuse_use_parallel
    refuse_use_parallel(opt, "posterior_sampler (tailored_random_block_metropolis_hastings, block optimisation)", SamplerError)
    H0 = opt.get("InitialInverseHessian")
    crit = float(opt.get("TolFun", 1e-7))
    nit = int(opt.get("MaxIter", 1000))
    method = int(opt.get("NumgradAlgorithm", est.options["gradient_method"]))
    epsilon = float(opt.get("NumgradEpsilon", est.options["gradient_epsilon"]))

    def run(objective, x0, idx, r, counter):
        def counted(v):
            counter[0] += 1
            return objective(v)
        h0 = None
        if isinstance(H0, str):
            mt = re.fullmatch(r"\s*([-+0-9.eE]+)\s*\*\s*eye\(\s*(\d+)\s*\)\s*", H0)
            h0 = float(mt.group(1)) * np.eye(len(x0)) if mt else None
        res = csminwel(counted, x0, H0=h0, crit=crit, nit=nit, method=method, epsilon=epsilon,
                       rand=lambda n: np.atleast_1d(r.rand(n)),
                       replicate_dynare_bugs=bool(getattr(est.model, "_replicate_dynare_bugs", False)))
        if res["retcode"] == -1:
            raise SamplerError("TaRB: csminwel: bad initial parameter")
        return res["x"], dict(fopt=res["f"], iterations=res["iterations"], fcount=res["fcount"], retcode=res["retcode"])
    return run


#: the ``mode_compute`` values pydyn implements, which the block search of TaRB can call (``dynare_minimize_objective.m``)
TARB_BLOCK_OPTIMISERS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 101)


def _newrat_full_objective(est, bounds):
    from .newrat import estimation_objective
    return estimation_objective(est, bounds=bounds)


def _tarb_block_minimizer(est, opts, mc):
    """The block mode search of TaRB for a ``mode_compute`` other than 4: :class:`pydyn.estimation.BlockEstimation` runs
    :meth:`Estimation.mode <pydyn.estimation.Estimation.mode>` on the block, i.e. the same ported optimiser, options (the sampler's
    ``optim``, else the estimation's), bounds (the block's sampler bounds) and random stream (the chain's) that
    ``dynare_minimize_objective.m`` gives it.  Values pydyn does not implement are refused."""
    from .estimation import BlockEstimation, _parse_optim, refuse_use_parallel
    try:
        step = int(mc)
        ok = step == mc and step in TARB_BLOCK_OPTIMISERS
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise NotImplementedError(f"TaRB with mode_compute={mc}: the block search can use {list(TARB_BLOCK_OPTIMISERS)} (the "
                                  "optimisers pydyn implements); other values (0, 11-13, 102, a user function) are not available")
    opt = _parse_optim(opts.get("optim_opt") or est.options["optim"])
    refuse_use_parallel(opt, "posterior_sampler (tailored_random_block_metropolis_hastings, block optimisation)", SamplerError)

    def run(objective, x0, idx, r, counter, bounds=None, assemble=None, kernel_bounds=None):
        lb, ub = bounds
        problem = BlockEstimation(est, objective, x0, lb, ub)
        problem._block_index = np.asarray(idx, int)
        if assemble is not None:             # newrat needs the per-observation contributions of dsge_likelihood (its DLIK)
            full = _newrat_full_objective(est, kernel_bounds)
            problem._contributions = lambda v: full(assemble(v))
        res = problem.mode(mode_compute=step, optim=dict(opt), rng=r, x0=x0, compute_hessian=False,
                           additional_optimizer_steps=[], mode_file="")
        counter[0] += res.nfev
        return res.x, dict(nfev=res.nfev, message=res.message)
    run.wants_bounds = True
    return run


# ====================================================================== sequential Monte Carlo
def _exp(x):
    with np.errstate(over="ignore", invalid="ignore"):
        return float(np.exp(x))


def kitagawa(weights, noise, m=None):
    """Systematic resampling (``kitagawa.m``): 0-based indices of ``m`` (default: as many as weights) particles."""
    n = len(weights) if m is None else int(m)
    cw = np.cumsum(weights)
    ww = (np.arange(n) + noise) * (1.0 / n)
    out = np.empty(n, int)
    j = 0
    for i in range(n):
        while ww[i] > cw[j]:
            j += 1
        out[i] = j
    return out


def _smc_kernel_bounds(est):
    """``(lb, ub, check)``: the bounds of the posterior kernel of ``hssmc``, ``dsmh`` and ``dime``, the prior's support.  hssmc.m,
    dsmh.m and dime.m get ``mh_bounds``, which dynare_estimation_1.m resets from the mode search's bounds (the support cut by the
    ``estimated_params`` bounds) only ``if ~issmc``, so Dynare truncates the posterior at the ``estimated_params`` bounds
    (``smc-estimated-params-bounds``; ``replicate_dynare_bugs`` does as Dynare).  ``check(x)`` warns when a parameter vector falls
    where the two differ."""
    plb, pub = est.support
    lb, ub = np.asarray(est.lb, float), np.asarray(est.ub, float)
    replicate = bool(getattr(est.model, "_replicate_dynare_bugs", False))

    def check(x):
        if (np.any(x < lb) or np.any(x > ub)) and np.all(x >= plb) and np.all(x <= pub):
            dynare_bug("smc-estimated-params-bounds", replicate, est.model)
    return (*((plb, pub), (lb, ub))[replicate], check)


def _smc_setup(est, rng, random, seed, n, name):
    trunc = est.options["prior_trunc"]
    lb, ub = est.prior.bounds(trunc)                  # the initial particles: draws from the priors (Prior.admissible)
    klb, kub, check = _smc_kernel_bounds(est)

    def posterior(x, bounds=(klb, kub)):
        check(x)
        return est.log_posterior(x, bounds=bounds)

    def tempered(x, lam):
        lpk = _safe(posterior, x)
        if lpk == -np.inf:                     # (a rejection whatever the prior is: the callers ask for a finite likelihood first)
            return lpk, lpk
        lprior = est.prior.density(x)          # tempered_likelihood.m: Prior.density(xparam) (dprior), not priordens.m
        ll = lpk - lprior
        return lam * ll + lprior, ll
    if random is not None:
        r = random
        gen = np.random.default_rng(seed)
    elif rng == "octave":
        r, gen = OctaveRandom(int(seed) + n), np.random.default_rng(seed)
    else:
        gen = np.random.default_rng(seed)
        r = NumpyRandom(np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0]))
    return lb, ub, tempered, r, gen


def _smc_init(est, n, lb, ub, tempered, gen, seed, rng, initial):
    """``smc_samplers_initialization.m``: particle j drawn from the truncated priors (generator seeded with
    ``seed + j`` under rng='octave'), redrawn until the likelihood is finite. ``initial``: given particles (n, npar)."""
    npar = est.n
    P = np.empty((n, npar))
    tlp, ll = np.empty(n), np.empty(n)
    for j in range(n):
        if initial is not None:
            P[j] = initial[j]
            tlp[j], ll[j] = tempered(P[j], 0.0)
            if not np.isfinite(ll[j]):
                raise SamplerError(f"initial particle {j}: the likelihood is not finite")
            continue
        rj = OctaveRandom(int(seed) + j + 1) if rng == "octave" else NumpyRandom(gen)
        while True:
            cand = prior_draw(est.prior, lb, ub, rj, gen)
            if np.all(cand >= lb) and np.all(cand <= ub):
                P[j] = cand
                tlp[j], ll[j] = tempered(cand, 0.0)
                if np.isfinite(ll[j]):
                    break
    return P, tlp, ll


def hssmc(est, opts=None, seed=0, rng=None, random=None, initial=None, verbose=False):
    """Herbst and Schorfheide's sequential Monte Carlo sampler (``hssmc.m``): ``particles`` draws from the priors
    tempered towards the posterior in ``steps`` stages (``phi_i = ((i-1)/(steps-1))^lambda``), resampled (systematic)
    when the effective sample size falls below half the particles, mutated by one random-walk Metropolis step with the
    weighted particle covariance scaled adaptively towards the acceptance ``target``.

    ``initial`` (particles x parameters) replaces the prior draws of the first stage. With ``rng='octave'`` the random
    numbers after the initialisation are Dynare's (Octave seeded with ``seed + particles``)."""
    opts = opts or sampler_options("hssmc", est.options["posterior_sampler_options"], est)
    log = print if verbose else (lambda *_: None)
    N, steps = int(opts["particles"]), int(opts["steps"])
    lb, ub, tempered, r, gen = _smc_setup(est, rng, random, seed, N, "hssmc")
    phi = (np.arange(steps) / (steps - 1)) ** opts["lambda"]
    P, tlp, ll = _smc_init(est, N, lb, ub, tempered, gen, seed, rng, initial)
    mdd = 0.0
    scl, ess, acpt_hist = np.zeros(steps), np.zeros(steps), np.zeros(steps)
    weights = np.ones(N) / N
    scale, acpt = float(opts["scale"]), float(opts["acpt"])
    target = float(opts["target"])
    stages = [dict(particles=P.copy(), log_posterior=tlp.copy(), log_likelihood=ll.copy())]
    resampled = False
    ex = _rl.exact()
    if ex:
        from . import refblas as _rb
    check = _smc_kernel_bounds(est)[2]
    with _parallel.Points(lambda p: tempered(*p), _point_workers(est, N * (steps - 1), r)) as points:
        for i in range(1, steps):
            if ex:                  # Octave's arithmetic: libm exp, sequential sums, reference dgemv/dgemm, dpotrf
                weights = weights * _rl.exp((phi[i] - phi[i - 1]) * ll)
                sw = _rb.seqsum(weights)
                weights = weights / sw
                mdd += math.log(sw)
                ess[i] = 1.0 / _rb.seqsum(weights * weights)
            else:
                step = (phi[i] - phi[i - 1]) * ll
                new = weights * np.exp(step)
                sw, top = float(np.sum(new)), 0.0
                if not 0.0 < sw < math.inf:                    # exp() underflows for every particle (few steps, a long sample) or overflows
                    top = float(np.max(step))
                    new = weights * np.exp(step - top)
                    sw = float(np.sum(new))
                weights = new / sw
                mdd += top + math.log(sw)
                ess[i] = 1.0 / float(np.sum(weights ** 2))
            if 2 * ess[i] < N:
                resampled = True
                k = kitagawa(weights, r.rand())
                P, ll, tlp = P[k], ll[k], tlp[k]
                weights = np.ones(N) / N
            scale = scale * (0.95 + 0.1 / (1 + math.exp(-16 * (acpt - target))))
            scl[i] = scale
            if ex:
                mu = _rb.gemv_n(P.T, weights)
                z = P.T - mu[:, None]
                Rm = _rb.gemm(z, z.T * weights[:, None])
                Rm = 0.5 * (Rm + Rm.T)
                RR, info = _rl._potrf_lower(np.tril(Rm))
                if info:
                    raise np.linalg.LinAlgError("Matrix is not positive definite")
                RR = np.tril(RR)
            else:
                mu = P.T @ weights
                z = P.T - mu[:, None]
                Rm = z @ (z.T * weights[:, None])
                Rm = 0.5 * (Rm + Rm.T)
                RR = np.linalg.cholesky(Rm)
            tlp = tlp + (phi[i] - phi[i - 1]) * ll
            accepted = np.zeros(N, bool)
            def propose(j, i=i, RR=RR, scale=scale):
                step = _rb.gemv_n(RR, r.randn(est.n)) if ex else RR @ np.atleast_1d(r.randn(est.n))
                cand = P[j] + scale * step
                return cand, (cand >= lb).all() and (cand <= ub).all()

            def decide(j, cand, tl, lk, u):
                d = tl - tlp[j]
                if ex:
                    ok = u < float(_rl.exp(np.array([d]))[0])
                elif d < 700:                                  # no overflow, no NaN
                    ok = u < np.exp(d)
                else:
                    with np.errstate(over="ignore", invalid="ignore"):
                        ok = u < np.exp(d)
                if ok:
                    accepted[j] = True
                    P[j], ll[j], tlp[j] = cand, lk, tl

            def one(j, phi_i=phi[i]):
                cand, inside = propose(j)
                if inside:
                    tl, lk = tempered(cand, phi_i)
                    if np.isfinite(lk):
                        decide(j, cand, tl, lk, r.rand())

            def draw(j, phi_i=phi[i]):
                cand, inside = propose(j)
                if not inside:
                    return None, None
                check(cand)
                return (cand, phi_i), (cand, r.rand())

            def accept(j, rest, value):
                if value is not None:
                    decide(j, rest[0], *value, rest[1])
            if points.workers > 1:
                _parallel.speculate(N, r, points, draw, lambda v: np.isfinite(v[1]), accept, one)
            else:
                for j in range(N):
                    one(j)
            acpt = float(np.sum(accepted)) / N
            acpt_hist[i] = acpt
            log(f"{i + 1:3d}  {phi[i]:5.4f}  {ess[i]:9.5E}  {acpt:5.4f}  {scale:4.3f}  {'yes' if resampled else 'no'}")
            if i == steps - 1 and not resampled:
                # Dynare leaves the log posteriors, the likelihoods and the weights of the particles before this resampling in place
                k = kitagawa(weights, r.rand())
                P = P[k]
                if not np.array_equal(k, np.arange(N)) and not dynare_bug("hssmc-final-resampling-log-posterior",
                                                                          getattr(est.model, "_replicate_dynare_bugs", False), est.model):
                    ll, tlp, weights = ll[k], tlp[k], np.ones(N) / N
            stage = dict(particles=P.copy(), log_posterior=tlp.copy(), log_likelihood=ll.copy())
            if not resampled:
                stage["weights"] = weights.copy()
            stages.append(stage)
            resampled = False
    return SMCResult(method="hssmc", particles=P, log_posterior=tlp, log_likelihood=ll, log_marginal_density=mdd,
                     names=list(est.names), tempering=phi, ess=ess, acceptance=acpt_hist, scale=scl, weights=weights,
                     stages=stages, final_rng=r)


def dsmh(est, opts=None, seed=0, rng=None, random=None, initial=None, verbose=False):
    """Dynamic striated Metropolis-Hastings (``dsmh.m``): ``N*G`` particles from the priors, ``H`` tempering stages
    (``lambda_i`` geometric from ``1/(10 npar T)`` to 1), each with importance weights, a tuning of the random-walk scale
    ``c`` on ``G`` resampled particles (``K`` steps each) until the acceptance is in [alpha0, alpha1], and a striated
    mutation (``N*tau`` sweeps over ``G`` resampled particles mixing random-walk moves and jumps between ``M`` strata of
    the previous kernel). Returns an :class:`SMCResult` whose ``log_marginal_density`` is Dynare's ``zhat``."""
    opts = opts or sampler_options("dsmh", est.options["posterior_sampler_options"], est)
    log = print if verbose else (lambda *_: None)
    H, M, N, G, K, tau = (int(opts[k]) for k in ("H", "M", "N", "G", "K", "tau"))
    a0, a1 = float(opts["alpha0"]), float(opts["alpha1"])
    npar = est.n
    lb, ub, tempered, r, gen = _smc_setup(est, rng, random, seed, N * G, "dsmh")
    mlb, mub, check = _smc_kernel_bounds(est)           # dsmh.m tests its proposals against mh_bounds
    T = est.nobs
    lambda1 = 1 / (10 * npar * T)
    lam = np.exp((H - np.arange(1, H + 1)) / (H - 1) * math.log(lambda1))
    c = 1.0
    param, tlp_prev, ll = _smc_init(est, N * G, lb, ub, tempered, gen, seed, rng, initial)
    ess, acc_hist, c_hist = np.zeros(H), np.zeros(H), np.zeros(H)
    zhat = 0.0
    stages = []
    for i in range(H):
        order = np.argsort(tlp_prev, kind="stable")          # sortrows
        tlp_prev, ll, param = tlp_prev[order], ll[order], param[order]
        dl = lam[i] if i == 0 else lam[i] - lam[i - 1]
        tlp_i = tlp_prev + ll * dl
        weights, top = np.exp(tlp_i - tlp_prev), 0.0
        if not 0.0 < float(np.sum(weights)) < math.inf and not _rl.exact():     # as in hssmc
            top = float(np.max(tlp_i - tlp_prev))
            weights = np.exp(tlp_i - tlp_prev - top)
        zhat += top + math.log(float(np.mean(weights)))
        weights = weights / np.sum(weights)
        ess[i] = 1 / float(np.sum(weights ** 2))
        mu = param.T @ weights
        z = param.T - mu[:, None]
        Om = (z * weights[None, :]) @ z.T
        Oc = np.linalg.cholesky((Om + Om.T) / 2)
        # tune_c
        lower, upper = (0.5 * (a0 + a1)) ** 5, (0.5 * (a0 + a1)) ** (1 / 5)
        while True:
            acpt = 0.0
            k = kitagawa(weights, r.rand(), G)
            p0, t0 = param[k].copy(), tlp_i[k].copy()
            for j in range(G):
                for _ in range(K):
                    cand = p0[j] + math.sqrt(c) * (Oc @ np.atleast_1d(r.randn(npar)))
                    check(cand)
                    if np.all(cand >= mlb) and np.all(cand <= mub):
                        tx, lx = tempered(cand, lam[i])
                        if np.isfinite(lx) and r.rand() < _exp(tx - t0[j]):
                            acpt += 1 / (G * K)
                            p0[j], t0[j] = cand, tx
            if a0 <= acpt <= a1:
                break
            if acpt < lower:
                c = c / 5
            elif lower <= acpt <= upper:
                c = c * math.log(0.5 * (a0 + a1)) / math.log(acpt)
            else:
                c = 5 * c
        # mutation_DSMH
        idx_levels = (np.arange(1, M) * N * G // M) - 1
        p = 0.1 / tau
        levels = np.concatenate([[-np.inf], tlp_prev[idx_levels]])
        out_param, out_tlp, out_ll = param.copy(), tlp_i.copy(), ll.copy()
        k = kitagawa(weights, r.rand(), G)
        p0, tm0, ti0, l0 = param[k].copy(), tlp_prev[k].copy(), tlp_i[k].copy(), ll[k].copy()
        for l_ in range(1, N * tau + 1):
            for j in range(G):
                u1, u2 = r.rand(), r.rand()
                if u1 < p:
                    kk = M
                    for m_ in range(1, M):
                        if tm0[j] < levels[m_]:
                            kk = m_
                            break
                    indx = int(math.floor((kk - 1) * N * G / M + 1 + u2 * (N * G / M - 1))) - 1
                    alp = (ll[indx] - l0[j]) * dl
                    if u2 < _exp(alp):
                        p0[j], ti0[j], l0[j], tm0[j] = param[indx], tlp_i[indx], ll[indx], tlp_prev[indx]
                else:
                    cand = p0[j] + math.sqrt(c) * (Oc @ np.atleast_1d(r.randn(npar)))
                    check(cand)
                    if np.all(cand >= mlb) and np.all(cand <= mub):
                        tx, lx = tempered(cand, lam[i])
                        if np.isfinite(lx) and u2 < _exp(tx - ti0[j]):
                            p0[j], ti0[j], l0[j] = cand, tx, lx
                            tm0[j] = tx - lx * dl
            if l_ % tau == 0:
                rng_ = slice((l_ // tau - 1) * G, l_ * G // tau)
                out_param[rng_], out_tlp[rng_], out_ll[rng_] = p0, ti0, l0
        param, tlp_prev, ll = out_param, out_tlp, out_ll
        acc_hist[i], c_hist[i] = acpt, c
        stages.append(dict(particles=param.copy(), log_posterior=tlp_prev.copy(), log_likelihood=ll.copy()))
        log(f"{i + 1:4d}  {lam[i]:5.4f}  {ess[i]:9.5E}  {c:5.4f}  {acpt:5.4f}  {zhat:+5.4f}")
    return SMCResult(method="dsmh", particles=param, log_posterior=tlp_prev, log_likelihood=ll, log_marginal_density=zhat,
                     names=list(est.names), tempering=lam, ess=ess, acceptance=acc_hist, scale=c_hist, stages=stages, final_rng=r)
