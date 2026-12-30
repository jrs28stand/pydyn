# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# The messages are those of Dynare 7.2's matlab/get_error_message.m (Copyright (C) 2005-2025 Dynare Team, GPL-3.0-or-later).
"""Dynare's ``info`` codes and their messages: ports of ``get_error_message.m`` and ``print_info.m`` (Dynare 7.2).

``get_error_message(info, options)`` returns the text Dynare gives for ``info`` (a code, or a sequence whose first entry is the
code; ``info[1]``, ``info[2]`` feed the messages that show them).  ``print_info(info, noprint, options)`` raises
:class:`DynareInfoError` with that text unless ``noprint`` is true, as ``print_info.m`` calls ``error(message)``.
"""
from __future__ import annotations

import numpy as np

__all__ = ["DynareInfoError", "get_error_message", "print_info", "MESSAGES"]


class DynareInfoError(RuntimeError):
    """``print_info``'s ``error(message)``: ``info`` is Dynare's info vector, ``matlab_message`` the message."""

    def __init__(self, message, info=None):
        super().__init__(message)
        self.info = info
        self.matlab_message = message


#: fixed texts (get_error_message.m); the codes whose text depends on info(2:) or options_ are in get_error_message
MESSAGES = {
    0: "",
    1: "The model doesn't determine the current variable uniquely.",
    3: "Blanchard & Kahn conditions are not satisfied: no stable equilibrium.",
    4: "Blanchard & Kahn conditions are not satisfied: indeterminacy.",
    5: "Blanchard & Kahn conditions are not satisfied: indeterminacy due to rank failure.",
    6: "The Jacobian matrix evaluated at the steady state contains elements that are not real or are infinite.",
    9: "k_order_pert was unable to compute the solution",
    10: "The Jacobian of the dynamic model contains Inf. For more information, use options_.debug.",
    11: "The Hessian of the dynamic model used for second order solutions must not contain Inf",
    12: "The Hessian of the dynamic model used for second order solutions must not contain NaN",
    19: "The steadystate file did not compute the steady state",
    22: "The steady state has NaNs or Inf.",
    23: "Parameters have been updated in the steadystate routine and some have complex values.",
    24: "Parameters have been updated in the steadystate routine and some are NaNs or Inf.",
    25: ("The solution to the static equations is not a steady state of the dynamic model: verify that the equations tagged by "
         "[static] and [dynamic] are consistent"),
    26: "The loglinearization of the model cannot be performed, because the steady state is not strictly positive.",
    30: "Ergodic variance can't be computed.",
    40: "Prior density is Inf",
    41: "one (many) parameter(s) do(es) not satisfy the lower bound",
    42: "one (many) parameter(s) do(es) not satisfy the upper bound",
    43: "Covariance matrix of structural shocks is not positive definite",
    44: "The covariance matrix of the measurement errors is not positive definite.",
    45: "Likelihood is not a number (NaN)",
    46: "Likelihood is a complex number",
    47: "Prior density is not a number (NaN)",
    48: "Prior density is a complex number",
    49: "The model violates one (many) endogenous prior restriction(s)",
    50: "Likelihood is Inf",
    52: ("You are estimating a DSGE-VAR model, but the implied covariance matrix of the VAR's innovations, based on artificial and "
         "actual sample is not positive definite!"),
    53: ("You are estimating a DSGE-VAR model, but the implied covariance matrix of the VAR's innovations, based on the artificial "
         "sample, is not positive definite!"),
    55: ("Fast Kalman filter only works with stationary models [lik_init=1] or stationary observables for non-stationary models "
         "[lik_init=3]"),
    56: "Cannot compute the CSN density due to error in the computation of the Gaussian probability density function",
    57: "Cannot compute the CSN density due to error in the computation of the bottom Gaussian cumulative distribution function",
    58: "Cannot compute the CSN density due to error in the computation of the top Gaussian cumulative distribution function",
    60: "The variance of the forecast error remains singular until the end of the sample",
    61: "Discretionary policy: maximum number of iterations has been reached. Procedure failed.",
    62: "Discretionary policy: some eigenvalues greater than options_.qz_criterium. Model potentially unstable.",
    63: "Discretionary policy: NaN elements are present in the solution. Procedure failed.",
    64: "discretionary_policy: the derivatives of the objective function contain NaN.",
    65: ("discretionary_policy: the model must be written in deviation form and not have constant terms or an analytical steady "
         "state meeds to be provided."),
    66: "discretionary_policy: the objective function must have zero first order derivatives.",
    71: "Calibrated covariance of the structural errors implies correlation larger than +-1.",
    72: "Calibrated covariance of the measurement errors implies correlation larger than +-1.",
    81: ("Ramsey: The solution to the static first order conditions for optimal policy could not be found. Either the model"
         " doesn't have a steady state, there are an infinity of steady states, "
         " or the guess values are too far from the solution"),
    82: "Ramsey: The steady state computation resulted in NaN in the static first order conditions for optimal policy",
    83: "Ramsey: The steady state computation resulted in NaN in the auxiliary equations for optimal policy",
    84: "Ramsey: The steady state file computation for the Ramsey problem resulted in NaNs at the initial values of the instruments",
    85: "Ramsey: The steady state file does not solve the static first order conditions conditional on the instruments.",
    86: "Ramsey: The steady state file provides complex numbers conditional on the instruments.",
    87: "Ramsey: The maximum number of iterations has been reached. Try increasing maxit.",
    102: "Aim: roots not correctly computed by real_schur",
    103: "Aim: too many explosive roots: no stable equilibrium",
    135: "Aim: too many explosive roots, and q(:,right) is singular",
    104: "Aim: too few explosive roots: indeterminacy",
    145: "Aim: too few explosive roots, and q(:,right) is singular",
    105: "Aim: q(:,right) is singular",
    161: "Aim: too many exact shiftrights",
    162: "Aim: too many numeric shiftrights",
    163: "Aim: A is NaN or Inf.",
    164: "Aim: Problem in SPEIG.",
    174: "OSR: the loss is Inf",
    175: "OSR: the loss is NaN",
    176: "OSR: the loss is a complex number",
    177: "method_of_moments: the sum of squared residuals is Inf",
    178: "method_of_moments: the sum of squared residuals is NaN",
    179: "method_of_moments: the sum of squared residuals is a complex number",
    180: "SMM: simulation resulted in NaN/Inf. You may need to enable pruning.",
    181: ("IRF Matching: simulated IRFs were explosive. Either reduce the shock size, use pruning, or set the approximation order "
          "to 1."),
    182: "IRF Matching: transformations in irf_matching_file returned with an error.",
    201: ("Particle Filter: Initial covariance of the states is not positive definite. Try a different "
          "nonlinear_filter_initialization"),
    202: ("Particle Filter: Initial covariance of the states based on simulation resulted in NaN/Inf. Use pruning or try a "
          "different nonlinear_filter_initialization"),
    300: "IVF: The likelihood is a complex number.",
    301: "IVF: The likelihood is Inf.",
    302: "IVF: The likelihood is NaN.",
    303: "IVF: The residuals are not 0.",
    304: "IVF: The solver returned with an error code.",
    305: "IVF: The returned shocks are bigger than 1e8.",
    310: "OccBin: Simulation terminated with periodic solution (no convergence).",
    311: "OccBin: Simulation did not converge, increase maxit or check_ahead_periods.",
    312: "OccBin: Constraint(s) are binding at the end of the sample.",
    313: "OccBin: Simulation did not converge -- infinite loop of guess regimes",
    314: ("OccBin: the decision rules of a regime guess explode (pydyn's option max_rule_size): the constraint does not let go at these parameters, or there "
          "is no stable path back."),
    320: "Piecewise linear Kalman filter: There was a problem in obtaining the likelihood.",
    321: "OccBin: there was a problem in running the smoother. Simulation within smoother failed.",
    322: "OccBin: smoother did not converge.",
    323: "Piecewise linear Kalman filter: the likelihood is NaN.",
    324: "Piecewise linear Kalman filter: updated state vector is NaN.",
    325: "Piecewise linear Kalman filter: filter covariance NaN.",
    326: ("Piecewise linear Kalman filter: the forecast error variance became singular, maybe because a shop dropped out in a "
          "regime."),
    327: "OccBin: there was a problem in running the smoother redux. Simulation within smoother redux failed.",
    330: "Piecewise linear Kalman filter: update step did not reach a fixed point (periodic loop).",
    331: "Piecewise linear Kalman filter: update step did not reach a fixed point (max number of iterations reached).",
    401: "Cycle reduction reached the iteration limit. Try increasing maxit.",
    402: "Cycle reduction terminated with NaN/Inf.",
    403: "Cycle reduction converged to a solution that does not solve the matrix equation.",
    411: "Logarithmic reduction reached the iteration limit. Try increasing maxit.",
    412: "Logarithmic reduction terminated with NaN/Inf.",
    413: "Logarithmic reduction converged to a solution that does not solve the matrix equation.",
    420: ("Kalman filter: Finf is rank-deficient in diffuse period. This may indicate co-integration or fewer stochastic trends "
          "than observables."),
    421: "Kalman filter: Fstar is rank-deficient when Finf=0 in diffuse period.",
    422: "Kalman filter: F is singular in stationary period. Stochastic singularity detected.",
}
OTHERWISE = "This case shouldn't happen. Contact the authors of Dynare"


def _info_list(info):
    a = np.atleast_1d(np.asarray(info, dtype=float)).ravel(order="F")
    return [float(v) for v in a]


def _opt(options, name, default):
    """``options_.<name>`` from a dict, a results Struct or any object with the attribute."""
    if options is None:
        return default
    try:
        v = options[name]
    except (KeyError, TypeError, IndexError):
        v = getattr(options, name, default)
    try:
        return float(np.asarray(v, dtype=float).ravel()[0])
    except (TypeError, ValueError, IndexError):
        return default


def _f54(x):
    """``sprintf('%5.4f', x)``: Octave writes NaN, Inf and -Inf as such (padded to the width 5)."""
    if np.isnan(x):
        return "  NaN"
    if np.isinf(x):
        return "  Inf" if x > 0 else " -Inf"
    return "%5.4f" % x


def _matlab_int(x):
    """``sprintf('%d', x)`` of a double: an integer as such, otherwise MATLAB/Octave switch to the %f/%e form."""
    if x == int(x):
        return str(int(x))
    return repr(x)


def get_error_message(info, options=None, param_names=None) -> str:
    """``get_error_message (info, options_)``.  ``options`` gives ``linear`` (code 20) and ``qz_zero_threshold`` (code 7);
    ``param_names`` (``M_.param_names``, read from the global M_ in Dynare) the names of code 8."""
    v = _info_list(info)
    code = v[0]
    i2 = v[1] if len(v) > 1 else float("nan")
    if code == int(code) and int(code) in MESSAGES:
        return MESSAGES[int(code)]
    c = int(code) if code == int(code) else None
    if c == 2:
        i3 = v[2] if len(v) > 2 else float("nan")
        return ("The generalized Schur (QZ) decomposition failed. For more information, see the documentation for Lapack function "
                f"dgges: info={_matlab_int(i2)}, n={_matlab_int(i3)}. You can also run model_diagnostics to get more information "
                "on what may cause this problem.")
    if c == 7:
        return ("One of the eigenvalues is close to 0/0 (the absolute value of numerator and denominator is smaller than "
                + _f54(_opt(options, "qz_zero_threshold", 1e-6))
                + "!\n If you believe that the model has a unique solution you can try to reduce the value of qz_zero_threshold.")
    if c == 8:
        if len(v) >= 2 and v[1] != 0 and v[1] == v[1]:
            names = list(param_names or [])
            idx = [int(x) - 1 for x in v[1:]]
            try:
                disp = ", ".join(names[i] for i in idx)
            except IndexError:
                disp = ", ".join(str(i + 1) for i in idx)
            return "The Jacobian contains NaNs because the following parameters are NaN: " + disp
        return "The Jacobian contains NaNs. For more information, use options_.debug."
    if c == 20:
        if _opt(options, "linear", 0.0):
            return ("Impossible to find the steady state (the sum of squared residuals of the static equations is " + _f54(i2)
                    + "). Either the model doesn't have a steady state or there are an infinity of steady states. Check whether "
                    "your model is truly linear or whether there is a mistake in linearization.")
        return ("Impossible to find the steady state (the sum of squared residuals of the static equations is " + _f54(i2)
                + "). Either the model doesn't have a steady state, there are an infinity of steady states, or the guess values "
                "are too far from the solution")
    if c == 21:
        return "The steady state is complex (the sum of square residuals of imaginary parts of the steady state is " + _f54(i2) + ")"
    if c == 51:
        i3 = v[2] if len(v) > 2 else float("nan")
        return ("\n The dsge_prior_weight is dsge_var=" + _f54(i2) + ", but must be at least " + _f54(i3) + " for the prior to be "
                "proper.\n You are estimating a DSGE-VAR model, but the value of the dsge prior weight is too low!")
    return OTHERWISE


def _truthy(v):
    if v is None or isinstance(v, str):
        return bool(v)
    a = np.asarray(v).ravel()
    return bool(a.size) and bool(np.all(a != 0))       # MATLAB's "if x": all elements non-zero


def print_info(info, noprint, options=None, param_names=None, error=DynareInfoError):
    """``print_info (info, noprint, options_)``: unless ``noprint``, Dynare's ``error(get_error_message(info, options_))``
    (raised as ``error(message)``, the class given; :class:`DynareInfoError` by default)."""
    if _truthy(noprint):
        return
    message = get_error_message(info, options, param_names)
    if error is DynareInfoError:
        raise DynareInfoError(message, info)
    exc = error(message)
    try:
        exc.matlab_message = message
    except AttributeError:
        pass
    raise exc


def info_vector(exc):
    """The ``info`` that resol / evaluate_steady_state return for a solver exception, with as many elements as Dynare's (codes whose
    info(2) is never assigned are scalars); None for an exception without a code (an ``error()``)."""
    info = info_from_exception(exc)
    if info is None:
        return None
    unset = len(info) == 2 and info[1] != info[1] and info[0] in (7, 8, 9, 10, 11, 12, 25, 82, 83)
    if unset or getattr(exc, "scalar_info", False):
        return info[:1]
    return info


def info_from_exception(exc):
    """Dynare's info vector for one of pydyn's solver exceptions, or None when the exception carries none: ``info`` of a
    Blanchard-Kahn / solver failure (``dyn_first_order_solver.m``, ``stochastic_solvers.m``), ``(code, info2)`` of a
    SteadyStateError."""
    if getattr(exc, "dynare_error", False):          # an error() of Dynare's with its own message, not an info code
        return None
    info = getattr(exc, "info", None)
    if info is not None:
        try:
            v = [float(x) for x in np.atleast_1d(np.asarray(info, dtype=float)).ravel()]
            return tuple(v) if v else None
        except (TypeError, ValueError):
            return None
    code = getattr(exc, "code", None)
    if code is not None:
        return (float(code), float(getattr(exc, "info2", float("nan"))))
    return None


def posterior_irf_errordef(info, options=None, param_names=None) -> str:
    """``errordef`` of PosteriorIRF_core1.m for a failed draw: its own texts for info 1-5, get_error_message's otherwise."""
    code = int(np.atleast_1d(np.asarray(info, dtype=float)).ravel()[0])
    own = {1: "Static variables are not uniquely defined", 2: "Dll problem", 3: "No stable trajectory", 4: "Indeterminacy",
           5: "Rank condition  is not satisfied"}
    return own.get(code) or get_error_message(info, options, param_names)
