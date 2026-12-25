# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License for more details.
"""The ``model_diagnostics`` command: ports ``model_diagnostics.m``, ``compute_nullspace.m``,
``display_problematic_vars_Jacobian.m`` and ``test_for_deep_parameters_calibration.m``.

The command only prints (and warns): it changes nothing in ``oo_``, ``M_`` or ``options_``."""

from __future__ import annotations

import warnings

import numpy as np

from . import matlab as _ml
from . import reflapack
from .matlab import farr

_BAR = "=" * 80


def _rank(A, tol):
    s = reflapack.svd_values(A) if reflapack.exact() else np.linalg.svd(A, compute_uv=False)
    if tol is None:
        tol = max(A.shape) * (s[0] if s.size else 0.0) * np.finfo(float).eps
    return int(np.count_nonzero(s > tol))


def _null(A, tol):
    """Octave's ``null (A, tol)``."""
    if reflapack.exact():
        _, s, Vt = reflapack.svd_full(A)
    else:
        _, s, Vt = np.linalg.svd(A)
    if tol is None:
        tol = max(A.shape) * (s[0] if s.size else 0.0) * np.finfo(float).eps
    Z = Vt[int(np.count_nonzero(s > tol)):].T.copy()
    Z[np.abs(Z) < np.finfo(float).eps] = 0
    return Z


def _collinear(ncol_i, product):
    """The indices of the relation: the first threshold 10^-j at which they satisfy it."""
    for j in range(1, 11):
        k = np.flatnonzero(np.abs(ncol_i) > 10.0 ** -j)
        if k.size and np.max(np.abs(product(k))) < 1e-6:
            break
    return k


def run(res):
    """``model_diagnostics(M_, options_, oo_)``; ``res`` is the :class:`pydyn.results.Results`."""
    from .steady import SteadyStateError, steady_state
    m = res.model
    out = []

    def say(*lines):
        out.extend(lines)
        _ml._emit("".join(line + "\n" for line in lines))

    endo = [str(v) for v in res.M_["endo_names"].items]
    exo_names = [str(v) for v in res.M_["exo_names"].items]
    orig_nbr = len(m.orig_endo_names)
    num = lambda k: int(np.ravel(farr(res.M_[k]))[0]) if k in res.M_ else 0                         # noqa: E731
    problem = False

    if res.opt_flag("ramsey_policy"):
        inst = res.options_.get("instruments")
        n_inst = 0 if inst is None else len(getattr(inst, "items", ()))
        if n_inst:
            implied = num("ramsey_orig_endo_nbr") - num("ramsey_orig_eq_nbr")
            if n_inst != implied:
                word = "more" if n_inst > implied else "fewer"
                warnings.warn(f"You have specified {word} steady state instruments than there are omitted equations. While there "
                              "are use cases for this setup, it is rather unusual. Check whether this is desired.")
        elif res.opt_flag("steadystate_flag"):
            warnings.warn("You have specified a steady state file, but not provided steady state instruments. In this case, you "
                          "typically need to make sure to provide all steady state values, including the ones for the planner's "
                          "instrument(s).")
    if res.opt_flag("steadystate_flag"):
        for name, kind, names in (("ys", "an endogenous variable", endo), ("ys", "a parameter", m.param_names),
                                  ("M_", "an endogenous variable", endo), ("M_", "a parameter", m.param_names)):
            if name in names:
                say(f"MODEL_DIAGNOSTICS: using the name {name} for {kind} will typically conflict with the internal naming in "
                    "user-defined steady state files.")
                problem = True

    lli = np.asarray(m.lead_lag_incidence)                     # (variables, [lag, current, lead])
    absent = np.flatnonzero(lli[:, 1] == 0)
    if absent.size:
        problem = True
        say("MODEL_DIAGNOSTICS: The following endogenous variables aren't present at the current period in the model:",
            *[endo[i] for i in absent])

    nan_params = [str(v) for v, x in zip(m.param_names, m.params) if np.isnan(x)]
    if nan_params:                                             # test_for_deep_parameters_calibration.m
        problem = True
        warnings.warn(f"Some of the parameters have no value ({', '.join(nan_params)}) when using model_diagnostics. If these "
                      "parameters are not initialized in a steadystate file or a steady_state_model-block, Dynare may not be able "
                      "to solve the model. Note that simul, perfect_foresight_setup, and perfect_foresight_solver do not "
                      "automatically call the steady state file.")

    # ------------------------------------------------------------------ the steady state
    x = np.array([m._oo.get(v, 0.0) for v in m.exo_names], float)
    if getattr(m, "occbin_constraints", None) and np.any(x):
        say("MODEL_DIAGNOSTICS: OccBin was detected in conjunction with a non-zero steady state of the exogenous "
            "variables. That will usually create issues.")
        problem = True
    kept = m.params.copy()
    failed = False
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            ys, params = steady_state(m, params=m.params.copy(), guess=np.asarray(res._ss_start(), float).ravel(), exo=x,
                                      solve_algo=int(res.opt("solve_algo", 4)), maxit=int(res.opt("steady.maxit", 50)),
                                      check=not res.opt_flag("steady.nocheck"))
    except SteadyStateError as exc:
        failed = True
        ys = getattr(exc, "ys", None)
        params = getattr(exc, "params", kept)
    finally:
        m.params[:] = kept
    if failed:
        say("MODEL_DIAGNOSTICS: The steady state cannot be computed")
        if ys is not None and np.any(np.isnan(ys)):
            say("MODEL_DIAGNOSTICS: Steady state contains NaNs")
        if ys is not None and np.any(np.isinf(ys)):
            say("MODEL_DIAGNOSTICS: Steady state contains Inf")
        return "\n".join(out)
    ys = np.asarray(ys)
    if np.iscomplexobj(ys) and np.any(ys.imag != 0):
        say("MODEL_DIAGNOSTICS: Steady state contains complex numbers")
        return "\n".join(out)
    ys = np.real(ys).astype(float)
    params = np.real(np.asarray(params)).astype(float)

    eqs = m.raw.get("model", [])                               # M_.equations_tags: the name tag of each equation
    tags = {i + 1: (e.get("tags") or {}).get("name") for i, e in enumerate(eqs)}
    equation = lambda i: f"    Equation {i}: {tags[i]}" if tags.get(i) else f"    Equation {i}"       # noqa: E731
    tol = res.opt("jacobian_tolerance", None)
    tol = None if tol is None or np.size(farr(tol)) == 0 else float(np.ravel(farr(tol))[0])

    def variable_lines(k, names):
        picked = [names[i] for i in k]
        if len(picked) > 5:
            return ["    " + ", ".join(picked[i:i + 10]) for i in range(0, len(picked), 10)]
        return ["    " + v for v in picked]

    def singular(title, matrix, var_ids, eq_ids):
        """The collinear variables and equations of one singular Jacobian."""
        ncol = _null(matrix, tol)
        for i in range(ncol.shape[1]):
            k = _collinear(ncol[:, i], lambda k: matrix[:, k] * ncol[k, i])
            say("", f"--- {title}: Collinear variables (relation {i + 1} of {ncol.shape[1]}) ---",
                *variable_lines(k, [endo[v] for v in var_ids]))
        neq = _null(matrix.T, tol)
        for i in range(neq.shape[1]):
            k = _collinear(neq[:, i], lambda k: matrix[k, :].T @ neq[k, i])
            say("", f"--- {title}: Collinear equations (relation {i + 1} of {neq.shape[1]}) ---",
                *[equation(int(eq_ids[e]) + 1) for e in k])

    def problematic(rows, cols, dynamic):
        """``display_problematic_vars_Jacobian.m``."""
        lines = [""]
        initial = num("ramsey_orig_endo_nbr")
        aux = m.raw.get("aux_vars", [])
        n = len(endo)
        for row, col in zip(rows, cols):
            head = (f"Derivative of Auxiliary Equation {row + 1}" if row + 1 <= initial
                    else f"Derivative of Equation {row + 1 - initial}")
            lag, var = "", col
            if dynamic:
                if col >= 3 * n + len(exo_names):
                    continue
                if col >= 3 * n:
                    lines.append(f"{head} with respect to  shock {exo_names[col - 3 * n]} ")
                    continue
                var, lag = col % n, ("lag of", "", "lead of")[col // n]
            word = f"{lag} Variable" if dynamic else "Variable"
            a = next((a for a in aux if int(a.get("endo_index", 0)) - 1 == var), None) if var >= orig_nbr else None
            if a is not None and int(a["type"]) == 6:
                mult = int(a.get("eq_nbr", 0))
                of = f"{lag} of " if dynamic else ""
                lines.append(f"{head} with respect to {of}Lagrange multiplier of equation {mult} (initial value: {ys[var]:g}) ")
                continue
            shown = var if a is None else int(a["orig_index"]) - 1
            value = ys[shown] if a is None else ys[var]
            lines.append(f"{head} with respect to {word} {endo[shown]}  (initial value of {endo[shown]}: {value:g}) ")
        c = "MODEL_DIAGNOSTICS: "
        lines += ["", f"{c}  The problem most often occurs, because a variable with",
                  f"{c}  exponent smaller than {0 if dynamic else 1} has been initialized to 0. Taking the derivative",
                  f"{c}  and evaluating it at the steady state then results in a division by 0.",
                  f"{c}  If you are using model-local variables (# operator), check their values as well."]
        say(*lines)

    def not_finite(J, kind):
        nonlocal problem
        bad = np.argwhere(~np.isfinite(J).T)                   # find(): column by column
        if bad.size:
            problem = True
            say("", f"MODEL_DIAGNOSTICS: The Jacobian of the {kind} model contains Inf or NaN. The problem arises from: ", "")
            problematic(bad[:, 1], bad[:, 0], kind == "dynamic")
        if np.iscomplexobj(J) and np.any(J.imag != 0):
            bad = np.argwhere((np.abs(J.imag) > 1e-15).T)
            if bad.size:
                problem = True
                say("", f"MODEL_DIAGNOSTICS: The Jacobian of the {kind} model contains imaginary parts. The problem arises "
                    "from: ", "")
                problematic(bad[:, 1], bad[:, 0], kind == "dynamic")

    # ------------------------------------------------------------------ static Jacobian, block by block under block
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        static = np.asarray(m.static_jac(ys, x, params))
    n = len(endo)
    blocks = [(np.arange(n), np.arange(n))]
    stat = res.M_.get("block_structure_stat") if res.opt_flag("block") else None
    if stat is not None:
        structs = stat["block"]
        structs = structs.items if hasattr(structs, "items") and not isinstance(structs, dict) else [structs]
        ints = lambda v: np.asarray(farr(v), float).ravel(order="F").astype(int) - 1                  # noqa: E731
        blocks = [(ints(b["equation"]), ints(b["variable"])) for b in structs
                  if int(np.ravel(farr(b["Simulation_Type"]))[0]) not in (1, 2)]
    singularity = False
    for eqs, variables in blocks:
        J = static[np.ix_(eqs, variables)]
        not_finite(J, "static")
        J = np.real(J).astype(float)
        try:
            r = _rank(J, tol) if np.all(np.isfinite(J)) else J.shape[0]
        except np.linalg.LinAlgError:
            r = J.shape[0]
        if r < J.shape[0]:
            problem = singularity = True
            say("", _BAR, "MODEL_DIAGNOSTICS: Singularity in Static Jacobian", _BAR, "The Jacobian of the static model is singular.",
                f"There are {J.shape[1] - r} collinear relationship(s) between the variables and the equations.")
            singular("Static Jacobian", J, variables, eqs)
            say("")
    if singularity:
        try:
            eig = np.asarray(res.compute_check()[0])
            if np.any(np.abs(np.abs(eig) - 1) < 1e-6):
                say("MODEL_DIAGNOSTICS:  The singularity seems to be (partly) caused by the presence of a unit root",
                    "MODEL_DIAGNOSTICS:  as the absolute value of one eigenvalue is in the range of +-1e-6 to 1.",
                    "MODEL_DIAGNOSTICS:  If the model is actually supposed to feature unit root behavior, such a warning is expected,",
                    "MODEL_DIAGNOSTICS:  but you should nevertheless check whether there is an additional singularity problem.")
        except Exception:                                  # noqa: BLE001 - model_diagnostics.m: an empty catch
            pass
        say("MODEL_DIAGNOSTICS:  The presence of a singularity problem typically indicates that there is one",
            "MODEL_DIAGNOSTICS:  redundant equation entered in the model block, while another non-redundant equation",
            "MODEL_DIAGNOSTICS:  is missing. The problem often derives from Walras Law.")

    # ------------------------------------------------------------------ dynamic Jacobian
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        yy = np.tile(ys, 3)
        g1 = np.asarray(m.dynamic_jac(yy, x, params, ys))
        hessian = None
        if int(res.opt("order", 2)) >= 2:
            try:
                hessian = np.asarray(m._values("dynamic_hess", yy, x, params, ys))
            except (KeyError, AttributeError):             # the preprocessor wrote no second derivatives
                pass
    not_finite(g1, "dynamic")
    g1 = np.real(g1).astype(float)
    finite = bool(np.all(np.isfinite(g1)))
    r = _rank(g1, tol) if finite else n
    if r < n:
        problem = True
        say("", _BAR, "MODEL_DIAGNOSTICS: Singularity in Dynamic Jacobian", _BAR, "The Jacobian of the dynamic model is singular.",
            f"There are {n - r} redundant equation(s) in the model.")
        neq = _null(g1.T, tol)
        for i in range(neq.shape[1]):
            k = _collinear(neq[:, i], lambda k: g1[k, :].T @ neq[k, i])
            say("", f"--- Dynamic Jacobian: Collinear equations (relation {i + 1} of {neq.shape[1]}) ---",
                *[equation(int(e) + 1) for e in k])
        say("")
    contemp = g1[:, n:2 * n]
    r = _rank(contemp, tol) if finite else n
    if r < n:
        problem = True
        say("", _BAR, "MODEL_DIAGNOSTICS: Singularity in Contemporaneous Dynamic Jacobian", _BAR,
            "The contemporaneous part of the Jacobian of the dynamic model is singular.",
            f"There are {n - r} collinear relationship(s) between the variables and the equations.")
        singular("Contemporaneous Dynamic Jacobian", contemp, np.arange(n), np.arange(n))
        say("")
    if hessian is not None and not np.all(np.isfinite(hessian)):
        problem = True
        say("", "MODEL_DIAGNOSTICS: The Hessian of the dynamic model contains Inf or NaN.")
    if not problem:
        say("MODEL_DIAGNOSTICS:  No obvious problems with this mod-file were detected.")
    return "\n".join(out)
