# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""First-order perturbation solution."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy import linalg
from scipy.linalg import lapack

from . import _ckernel
from .dynare_bugs import dynare_bug

QZ_CRITERIUM = 1.0 + 1e-6  # Dynare's default: eigenvalues below this count as stable


class BlanchardKahnError(Exception):
    """A failure of Dynare's first-order solver (``info`` codes of dyn_first_order_solver.m).

    ``partial`` (set where Dynare leaves them in ``oo_.dr`` before returning the error code): the fields of the decision rule
    Dynare's ``stochastic_solvers.m`` has filled when it returns, ``{"eigval": ..., "sdim": ...}``; ``dr.ghx = []``,
    ``dr.ghu = []`` and ``dr.state_var`` are always there for an error of the first-order solver.  ``stoch_simul(noprint)``
    returns silently after such an error and its ``oo_.dr`` is that partial rule."""
    partial = None


def _nonfinite_jacobian(J):
    """stochastic_solvers.m: ``info`` 10 if the Jacobian contains Inf, else 8 (NaN)."""
    err = BlanchardKahnError("the Jacobian of the dynamic model contains NaN or Inf")
    err.info = (10 if np.isinf(J).any() else 8, float("nan"))
    return err


class LoglinearError(ValueError):
    pass


class SolverOptionError(ValueError):
    """An error Dynare raises with ``error()`` for the solver options (not a Blanchard-Kahn failure)."""


def aim_solver_set(model) -> bool:
    """``options_.aim_solver`` (``aim_solver``, ``dr=aim``) as the .mod file's statements (or the run's options_) set it."""
    from . import options as _opt
    return _aim_flag(_opt._kept(model, _opt.STOCH_KINDS)[1].get("aim_solver"))


def _aim_flag(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        v = np.ravel(v)[0] if np.size(v) else False
    return bool(v.strip().lower() in ("true", "1") if isinstance(v, str) else v)


def check_aim_solver(model, order, k_order_solver=False):
    """``options_.aim_solver`` (``aim_solver``, or ``dr=aim``) beyond what AIM can do, with Dynare's own errors:
    ``stochastic_solvers.m`` (line 60) at order >= 2 (``order`` is the order actually solved, ``local_order``: 1 when the
    Hessian is zero), and ``k_order_pert.m`` (line 33) when the k-order library solves (``k_order_solver``) at order 1."""
    if not aim_solver_set(model):
        return
    if order > 1:
        raise SolverOptionError('Option "aim_solver" is incompatible with order >= 2')
    if k_order_solver:
        raise SolverOptionError("Option aim_solver is not compatible with k_order_solver")


def log_mask(model) -> np.ndarray:
    """Variables Dynare takes logs of under ``loglinear``: every endogenous variable except the
    auxiliary variables for leads and lags of exogenous variables (types 2 and 3), which stay in levels
    (Dynare's ``log_variable`` / ``indices_lagged_leaded_exogenous_variables``)."""
    mask = np.ones(model.n_endo, bool)
    for a in model.raw.get("aux_vars", []):
        if a.get("type") in (2, 3):
            mask[a["endo_index"] - 1] = False
    return mask


def loglinearize(ys, G, H, mask):
    """Rules in log deviations for the variables in ``mask``: ``D^-1 G D`` and ``D^-1 H`` with
    ``D = diag(ys)`` on logged variables (identity elsewhere), as ``stochastic_solvers.m`` does.
    Returns ``(log_ys, G, H)``, where ``log_ys`` holds logs for logged variables and levels otherwise."""
    ys = np.asarray(ys, float)
    if np.any(ys[mask] <= 0) or not np.isfinite(ys[mask]).all():
        bad = np.nonzero(mask & ~(ys > 0))[0]
        raise LoglinearError("The loglinearization of the model cannot be performed, because the steady "
                             f"state is not strictly positive (variables at positions {bad.tolist()})")
    d = np.where(mask, ys, 1.0)
    from .reflapack import log as _clog
    log_ys = np.where(mask, _clog(np.where(mask, ys, 1.0)), ys)
    inv = 1.0 / d                       # stochastic_solvers.m: (1./ys(i)) .* ghx .* ys(j)', (1./ys(i)) .* ghu
    return log_ys, (inv[:, None] * G) * d[None, :], inv[:, None] * H


#: a variable whose largest coefficient is this many times that of the median variable is named in ``RuleScale.large``
LARGE = 1e4


class RuleScale(NamedTuple):
    """The size of the coefficients of a first-order decision rule."""
    largest: float              #: the largest coefficient (absolute value)
    variable: str               #: the variable that it belongs to
    median: float               #: the largest coefficient of the median variable
    large: dict                 #: the variables above ``LARGE`` times the median, the largest first: name -> largest coefficient
    by_variable: dict           #: all variables: name -> largest coefficient


def rule_scale(G, H, names=None) -> RuleScale:
    """:class:`RuleScale` of the rule ``y = G y(-1) + H u`` (rows: ``names``)."""
    size = np.maximum(np.abs(G).max(axis=1, initial=0.0), np.abs(H).max(axis=1, initial=0.0))
    names = [f"variable {i + 1}" for i in range(len(size))] if names is None else list(names)
    some = size[size > 0]
    median = float(np.median(some)) if some.size else 0.0
    order = np.argsort(-size, kind="stable")
    large = {names[i]: float(size[i]) for i in order if size[i] > LARGE * median > 0}
    top = int(order[0]) if len(order) else None
    return RuleScale(0.0 if top is None else float(size[top]), "" if top is None else names[top], median, large, {n: float(x) for n, x in zip(names, size)})


@dataclass
class FirstOrderSolution:
    """y_t - ys = G (y_{t-1} - ys) + H u_t, variables in declaration order.

    ``ghx`` / ``ghu`` reproduce Dynare's ``oo_.dr.ghx`` / ``oo_.dr.ghu``: rows in
    decision-rule order (``order_var``), ``ghx`` columns restricted to the state variables.
    """
    ys: np.ndarray
    G: np.ndarray
    H: np.ndarray
    order_var: np.ndarray      # 0-based indices into declaration order
    state_var: np.ndarray      # 0-based declaration indices of states, in DR order
    eigenvalues: np.ndarray
    jacobian: np.ndarray
    params: np.ndarray = None
    loglinear: bool = False                 # rules and ys are in logs (log deviations) for logged variables
    steady_state: np.ndarray = None         # the steady state in levels
    gx: np.ndarray = None                   # Dynare's dr.gx (levels) when the solver reports it (solve_linear_re's extras)
    exo_names: list = None                  # with Sigma_e: what pydyn.irf needs to take a shock by name
    Sigma_e: np.ndarray = None
    names: list = None                      # the endogenous variables, in declaration order

    def as_dr(self) -> dict:
        """Decision rule in the dict form used by ``pydyn.simulate`` / ``pydyn.irf``."""
        return {"ys": self.ys, "order_var": self.order_var, "state_var": self.state_var,
                "ghx": self.ghx, "ghu": self.ghu, "order": 1}

    @property
    def ghx(self):
        return self.G[np.ix_(self.order_var, self.state_var)]

    @property
    def ghu(self):
        return self.H[self.order_var]

    @property
    def scale(self) -> "RuleScale":
        """The size of the coefficients of the rule: the largest one, its variable, and the variables far above the others (:class:`RuleScale`)."""
        return rule_scale(self.G, self.H, self.names)

    def irf(self, shock: np.ndarray, periods: int = 40) -> np.ndarray:
        """Deviations from steady state after a one-off shock vector at t=1; shape (periods, n)."""
        y = self.H @ np.asarray(shock, float)
        out = _ckernel.irf(self.G, y, periods)
        if out is not None:
            return out
        out = np.empty((periods, self.G.shape[0]))
        for t in range(periods):
            out[t] = y
            y = self.G @ y
        return out

    def simulate(self, shocks: np.ndarray, y0=None) -> np.ndarray:
        """Simulate deviations from steady state for a (T, n_exo) shock array."""
        y = np.zeros(self.G.shape[0]) if y0 is None else np.asarray(y0, float)
        out = np.empty((len(shocks), y.size))
        for t, u in enumerate(shocks):
            y = self.G @ y + self.H @ u
            out[t] = y
        return out


def dr_ordering(lead_lag_incidence: np.ndarray):
    """Dynare's decision-rule ordering: static, purely backward, mixed, purely forward."""
    lli = np.asarray(lead_lag_incidence)
    key = (lli.shape, lli.dtype.str, lli.tobytes())
    kept = _ORDERINGS.get(key)
    if kept is None:
        if len(_ORDERINGS) > 64:
            _ORDERINGS.clear()
        kept = _ORDERINGS[key] = _dr_ordering(lli)
    return kept[0].copy(), kept[1].copy(), dict(kept[2])


_ORDERINGS: dict = {}


def _dr_ordering(lead_lag_incidence):
    lag = lead_lag_incidence[:, 0] > 0
    lead = lead_lag_incidence[:, 2] > 0
    idx = np.arange(len(lag))
    static, pred, both, fwrd = idx[~lag & ~lead], idx[lag & ~lead], idx[lag & lead], idx[~lag & lead]
    order_var = np.concatenate([static, pred, both, fwrd])
    return order_var, np.concatenate([pred, both]), dict(nstatic=len(static), npred=len(pred),
                                                         nboth=len(both), nfwrd=len(fwrd))


#: "reduced" (Dynare's dyn_first_order_solver algorithm: static variables removed by QR, QZ on the
#: dynamic block only) or "full" (the original 2n x 2n pencil). Environment variable
#: PYDYN_FIRST_ORDER overrides the default.
SOLVER = os.environ.get("PYDYN_FIRST_ORDER", "reduced")


#: equations whose largest coefficients differ by more than this factor are brought to one size before the first-order solution
UNBALANCED = 1e3


def _balanced_equations(fm, f0, fp, fu, jac=None):
    """The equations, each divided by the power of two next to its largest coefficient, where their sizes differ much (UNBALANCED); as they
    are otherwise.  The QR factorisation that eliminates the static variables mixes the equations, and the rounding errors of a large one
    would hide a small one: with factors between 1e-4 and 4e5 up to nine digits are lost.  Not in Octave mode (Dynare does not do it).
    Where the balanced equations have no solution the caller solves the equations as they are."""
    size = np.abs(jac).max(axis=1) if jac is not None else np.maximum(np.maximum(np.abs(fm).max(axis=1), np.abs(f0).max(axis=1)), np.abs(fp).max(axis=1))
    low = size.min(initial=np.inf)
    if not low > 0 or not size.max() > UNBALANCED * low or not np.isfinite(size).all():
        return fm, f0, fp, fu, jac
    d = np.ldexp(1.0, 1 - np.frexp(size)[1])[:, None]
    if jac is None:
        return fm * d, f0 * d, fp * d, fu * d, None
    n, J = len(size), jac * d
    return J[:, :n], J[:, n:2 * n], J[:, 2 * n:3 * n], J[:, 3 * n:], J


def solve_linear_re(fm, f0, fp, fu, qz_criterium=QZ_CRITERIUM, lead_lag_incidence=None, method=None,
                    qz_zero_threshold=None, reduction=None, extras=None, jac=None):
    """Solve fp E y(+1) + f0 y + fm y(-1) + fu u = 0 for y = G y(-1) + H u.

    ``lead_lag_incidence`` (n x 3, non-zero where a variable appears with a lag / lead) lets the
    reduced solver use the model's structure; without it the structure is read off the non-zero
    columns of ``fm`` and ``fp``. ``method`` is "reduced" or "full" (default: ``SOLVER``).

    ``reduction`` (dict ``kind`` = ``"cycle"`` / ``"logarithmic"``, ``tol``, ``maxiter``, ``check``) replaces the QZ step by
    Dynare's cycle or logarithmic reduction (``dr=cycle_reduction`` / ``dr=logarithmic_reduction`` of ``stoch_simul``,
    ``dyn_first_order_solver.m``); the returned eigenvalues are then ``None`` (Dynare computes none) and the Blanchard-Kahn
    conditions are not checked, as in Dynare. A failure of the iteration raises :class:`BlanchardKahnError` with
    ``info = (code, value)`` (Dynare's info 401-403, 411-413).  ``extras``, a dict, receives ``gx``: Dynare's ``dr.gx`` (the
    forward-looking block from the QZ or the reduction, rows of the mixed and purely forward variables; the mixed rows are
    not those of ``ghx``, which come from the transition matrix ``hx``), when the reduced solver runs.  ``jac``: the array
    ``[fm f0 fp fu]`` when the four matrices are views of one (the compiled solver then takes one address)."""
    method = SOLVER if method is None else method
    if method == "reduced" and reduction is None and lead_lag_incidence is not None:
        from . import reflapack as _rl
        if _rl.exact():                 # dyn_first_order_solver.m with Octave's operators (pydyn.reflapack), bit for bit
            return solve_first_order_octave(fm, f0, fp, fu, lead_lag_incidence, qz_criterium, qz_zero_threshold, extras=extras)
    if reduction is not None:
        if method == "full":
            raise SolverOptionError("the cycle/logarithmic reduction solver needs the reduced solver (PYDYN_FIRST_ORDER=full)")
        if lead_lag_incidence is None:
            present = np.any(f0 != 0, axis=0)
        else:
            present = lead_lag_incidence[:, 1] > 0
        if not np.all(present):
            name = "cycle" if reduction["kind"] == "cycle" else "logarithmic"
            raise SolverOptionError(f"The {name} reduction algorithm can't be used when the coefficient matrix for current "
                                    "variables isn't invertible")
        from . import reflapack as _rl
        if _rl.exact() and lead_lag_incidence is not None:
            return solve_first_order_octave(fm, f0, fp, fu, lead_lag_incidence, qz_criterium, qz_zero_threshold, extras, reduction)
    if method == "full":
        return _solve_full(fm, f0, fp, fu, qz_criterium)
    if method != "reduced":
        raise ValueError(f"unknown first-order solver {method!r}")
    from . import reflapack as _rl
    if reduction is None and not _rl.exact():
        b = _balanced_equations(fm, f0, fp, fu, jac)
        if b[1] is not f0:
            try:
                return _reduced(*b, qz_criterium, lead_lag_incidence, qz_zero_threshold, None, extras)
            except BlanchardKahnError:
                pass         # the test for an eigenvalue 0/0 has an absolute threshold: whether there is a solution is for the equations as they are
    return _reduced(fm, f0, fp, fu, jac, qz_criterium, lead_lag_incidence, qz_zero_threshold, reduction, extras)


def _reduced(fm, f0, fp, fu, jac, qz_criterium, lead_lag_incidence, qz_zero_threshold, reduction, extras):
    """The reduced solver: compiled, or in Python."""
    if reduction is None:
        lli = lead_lag_incidence
        r = _solve_compiled(fm, f0, fp, fu, None if lli is None else lli[:, 0] > 0, None if lli is None else lli[:, 2] > 0,
                            qz_criterium, qz_zero_threshold, extras, jac)
        if r is not None:
            return r
    if lead_lag_incidence is None:
        lag, lead = np.any(fm != 0, axis=0), np.any(fp != 0, axis=0)
    else:
        lag, lead = lead_lag_incidence[:, 0] > 0, lead_lag_incidence[:, 2] > 0
    return _solve_reduced(fm, f0, fp, fu, lag, lead, qz_criterium, qz_zero_threshold, reduction, extras=extras)


def _np_solve(a, b):
    """``numpy.linalg.solve`` (the same dgesv, through the compiled kernels when available: no Python overhead per call)."""
    r = _ckernel.np_solve(a, b)
    return np.linalg.solve(a, b) if r is None else r


def _zero_eigenvalue_error(eig):
    err = BlanchardKahnError("one of the generalised eigenvalues is close to 0/0 "
                             "(the model has a singularity: Dynare's error 7)")
    err.info = (7, float("nan"))
    err.partial = {"eigval": eig}
    return err


def _bk_error(eig, sdim, nspred, nsfwrd, qz_criterium):
    """Dynare's info vector (dyn_first_order_solver.m): code 3 (no stable solution) or 4 (indeterminacy), and a measure of the
    distance to the Blanchard-Kahn conditions."""
    nd = nspred + nsfwrd
    nba = nd - sdim
    kind = "indeterminacy" if sdim > nspred else "no stable solution"
    err = BlanchardKahnError(
        f"Blanchard-Kahn conditions not satisfied ({kind}): {nba} unstable roots for "
        f"{nsfwrd} forward-looking variables")
    with np.errstate(all="ignore"):
        temp = np.sort(np.abs(eig))
    temp = (temp[nd - nba:nd - nsfwrd] if nba > nsfwrd else temp[nd - nsfwrd:nd - nba]) - 1 - qz_criterium
    err.info = (3 if nba > nsfwrd else 4, float(temp @ temp))
    err.partial = {"eigval": eig, "sdim": sdim, "edim": len(eig) - sdim}
    return err


def _rank_error(eig, sdim, rc):
    err = BlanchardKahnError("rank condition not satisfied")
    err.info = (5, float(-np.log(rc)) if rc > 0 else np.inf)
    err.partial = {"eigval": eig, "sdim": sdim, "edim": len(eig) - sdim}
    return err


def _solve_compiled(fm, f0, fp, fu, lag, lead, qz_criterium, qz_zero_threshold, extras, jac=None):
    """:func:`_solve_reduced` (QZ) through ``_ckernels/perturbation.c``: the same bits and the same errors; None when the Python code
    has to run.  ``lag``/``lead`` None: read off the non-zero columns of ``fm``/``fp``."""
    zt = QZ_ZERO_THRESHOLD if qz_zero_threshold is None else float(qz_zero_threshold)
    r = _ckernel.first_order(fm, f0, fp, fu, lag, lead, qz_criterium, zt, extras is not None, jac)
    if r is None:
        return None
    status, G, H, eig, gx, (_, npred, nboth, nfwrd, sdim), rc = r
    if status == 2:
        raise _zero_eigenvalue_error(eig)
    if status == 3:
        raise _bk_error(eig, sdim, npred + nboth, nboth + nfwrd, qz_criterium)
    if status == 5:
        raise _rank_error(eig, sdim, rc)
    if extras is not None:
        extras["gx"] = gx
    return G, H, eig


def _reduced_solution(A, B, C, reduction):
    """The solution of the dynamic block by cycle or logarithmic reduction; ``A``, ``B``, ``C``: its lagged, current and led columns.
    With it, whether it is a logarithmic reduction that solves nothing, reproduced as Dynare returns it."""
    from .reduction import cycle_reduction, logarithmic_reduction, residual_ratio, REDUCTION_MESSAGES
    ndyn, unsolved = B.shape[0], False
    A1r = np.zeros((ndyn, ndyn))
    A1r[:, :A.shape[1]] = A
    B1r = np.ascontiguousarray(B)
    C1r = np.zeros((ndyn, ndyn))
    C1r[:, ndyn - C.shape[1]:] = C
    if reduction["kind"] == "cycle":
        X, rinfo = cycle_reduction(A1r, B1r, C1r, reduction["tol"], reduction["maxiter"], reduction.get("check", False),
                                   reduction.get("stats"), reduction.get("dynare_call", False))
    else:
        X, rinfo = logarithmic_reduction(C1r, B1r, A1r, reduction["tol"], reduction["maxiter"], reduction.get("check", False),
                                         reduction.get("stats"))
        if not rinfo:
            # Dynare's mex call leaves the residual unchecked; the limit allows for a loose tolerance of the user
            ratio = residual_ratio(A1r, B1r, C1r, X)
            if ratio > max(1e-6, 10 * reduction["tol"]):
                unsolved = True
                if not dynare_bug("logarithmic-reduction-unchecked", reduction.get("replicate", False)):
                    rinfo = (413, float(np.log(ratio)))
    if rinfo:
        err = BlanchardKahnError(REDUCTION_MESSAGES[rinfo[0]])
        err.info = rinfo
        err.partial = {}
        if unsolved:
            err.advice = " Use the default solver (dr=default)."
        raise err
    return X, unsolved


def _solve_reduced(fm, f0, fp, fu, lag, lead, qz_criterium=QZ_CRITERIUM, qz_zero_threshold=None, reduction=None, extras=None):
    """Port of the QZ branch of Dynare's dyn_first_order_solver.m.

    Variables are put in decision-rule order (static, purely backward, mixed, purely forward).
    The static variables are eliminated with a QR factorisation of their columns of ``f0``; the
    generalised Schur decomposition is then taken of a pencil of size npred + 2*nboth + nfwrd
    instead of 2n. ``_ckernels/perturbation.c`` runs these steps in C (:func:`_solve_compiled`); this function is their definition and
    the fallback. With ``reduction`` the branch of ``dyn_first_order_solver.m`` that calls ``cycle_reduction`` /
    ``logarithmic_reduction`` on the dynamic block replaces the QZ step (see :func:`solve_linear_re`)."""
    n = f0.shape[0]
    key = (lag.tobytes(), lead.tobytes())
    st = _STRUCT.get(key)
    if st is None:
        idx = np.arange(n)
        static, pred, both, fwrd = idx[~lag & ~lead], idx[lag & ~lead], idx[lag & lead], idx[~lag & lead]
        ov = np.concatenate([static, pred, both, fwrd])
        ns, npred, nboth, nfwrd = len(static), len(pred), len(both), len(fwrd)
        sv = ov[ns:ns + npred + nboth]
        if len(_STRUCT) > 64:
            _STRUCT.clear()
        st = _STRUCT[key] = (ov, sv, ov[ns + npred:], np.ix_(ov, sv), ns, npred, nboth, nfwrd)
    ov, sv, jv, ov_sv, ns, npred, nboth, nfwrd = st
    unsolved = False          # a logarithmic reduction that is not a solution, reproduced as Dynare returns it
    nspred, nsfwrd, ndyn = npred + nboth, nboth + nfwrd, n - ns
    nd = nspred + nsfwrd
    k = fu.shape[1]
    # [A | B | C | fu]: lagged states, all current variables, led jumpers, shocks (DR order)
    aa = np.empty((n, nspred + n + nsfwrd + k), order="F")
    aa[:, :nspred] = fm[:, sv]
    aa[:, nspred:nspred + n] = f0[:, ov]
    aa[:, nspred + n:nspred + n + nsfwrd] = fp[:, jv]
    aa[:, nspred + n + nsfwrd:] = fu
    if not np.isfinite(aa).all():
        raise _nonfinite_jacobian(aa)
    if ns:
        qr_, tau, _, _ = lapack.dgeqrf(aa[:, nspred:nspred + ns])
        aa, _, info = lapack.dormqr("L", "T", qr_, tau, aa, max(64 * aa.shape[1], 1), overwrite_c=1)
        if info:
            raise BlanchardKahnError("QR factorisation of the static block failed")
    A, B = aa[:, :nspred], aa[:, nspred:nspred + n]
    C, FU = aa[:, nspred + n:nspred + n + nsfwrd], aa[:, nspred + n + nsfwrd:]

    if reduction is not None:
        # A1 = [A(dyn, states) 0], B1 = B(dyn, dyn), C1 = [0 C(dyn, jumpers)]: all ndyn x ndyn, solve A1 + B1 X + C1 X^2 = 0
        X, unsolved = _reduced_solution(A[ns:], B[ns:, ns:], C[ns:], reduction)
        X = X[:, :nspred]
        hx, gx = X[:nspred], X[npred:]
        eig, sdim = None, nspred
        S = T = w = None
    elif nd:
        D, E = np.zeros((nd, nd), order="F"), np.zeros((nd, nd), order="F")
        D[:ndyn, :npred] = B[ns:, ns:ns + npred]
        D[:ndyn, nspred:] = C[ns:]
        E[:ndyn, :nspred] = -A[ns:]
        E[:ndyn, nspred:] = -B[ns:, ns + npred:]
        if nboth:
            r = np.arange(nboth)
            D[ndyn + r, npred + r] = 1.0
            E[ndyn + r, nspred + r] = 1.0
        S, T, alpha, beta, w, sdim = _ordered_qz(E, D, qz_criterium)
        with np.errstate(divide="ignore", invalid="ignore"):
            eig = alpha / beta
        zt = QZ_ZERO_THRESHOLD if qz_zero_threshold is None else float(qz_zero_threshold)   # options_.qz_zero_threshold
        if ((np.abs(alpha) <= zt) & (np.abs(beta) <= zt)).any():
            raise _zero_eigenvalue_error(eig)
    else:
        S = T = w = np.zeros((0, 0))
        eig, sdim = np.zeros(0), 0
    if reduction is not None:
        pass
    elif sdim != nspred:
        raise _bk_error(eig, sdim, nspred, nsfwrd, qz_criterium)
    if reduction is None:
        w11, w12, w22 = w[:nspred, :nspred], w[:nspred, nspred:], w[nspred:, nspred:]
        if nsfwrd:
            lu, piv, info = lapack.dgetrf(w22.T)
            rc = lapack.dgecon(lu, np.abs(w22).sum(axis=1).max())[0] if info == 0 else 0.0
            if rc < 1e-9:
                raise _rank_error(eig, sdim, rc)
            gx = -lapack.dgetrs(lu, piv, w12.T)[0]                     # jumpers on states
        else:
            gx = np.zeros((0, nspred))
        if nspred:
            # hx = w11 T11^-1 S11 w11^-1: transition matrix of the states
            hx = lapack.dtrtrs(T[:nspred, :nspred], w11.T, lower=0, trans=1)[0].T
            hx = hx @ _np_solve(w11.T, S[:nspred, :nspred].T).T
        else:
            hx = np.zeros((0, 0))
    ghx = np.empty((n, nspred))
    ghx[ns:ns + nspred] = hx
    ghx[ns + nspred:] = gx[nboth:]
    if extras is not None:
        extras["gx"] = np.array(gx)
    Cgx = C @ gx
    if ns:
        rhs = -(Cgx[:ns] @ hx) - A[:ns] - B[:ns, ns:] @ ghx[ns:]
        ghx[:ns] = lapack.dtrtrs(B[:ns, :ns], rhs, lower=0)[0]
    A_ = B.copy()
    A_[:, ns:ns + nspred] += Cgx
    G, H = np.zeros((n, n)), np.empty((n, k))
    G[ov_sv] = ghx
    if unsolved and k:         # A_ can be singular here: Octave's A\B then returns the least-squares solution
        from . import reflapack as rl
        H[ov] = rl.mldivide(-A_, FU) if rl.available() else np.linalg.lstsq(-A_, FU, rcond=None)[0]
    else:
        H[ov] = -_np_solve(A_, FU) if k else np.zeros((n, 0))
    return G, H, eig


_OCT_STRUCT: dict = {}


def _octave_structure(lli, k):
    """The index sets of dyn_first_order_solver.m (its persistent variables), per lead/lag structure."""
    key = (lli.tobytes(), lli.shape, k)
    st = _OCT_STRUCT.get(key)
    if st is not None:
        return st
    n = lli.shape[0]
    lag, cur, lead = lli[:, 0] > 0, lli[:, 1] > 0, lli[:, 2] > 0
    idx = np.arange(n)
    static, pred, both, fwrd = idx[~lag & ~lead], idx[lag & ~lead], idx[lag & lead], idx[~lag & lead]
    ov = np.concatenate([static, pred, both, fwrd])
    ns, npred, nboth, nfwrd = len(static), len(pred), len(both), len(fwrd)
    nspred, nsfwrd, ndyn = npred + nboth, nboth + nfwrd, n - ns
    nd = npred + nfwrd + 2 * nboth
    cur_ov = cur[ov]
    cols_b = np.flatnonzero(cur_ov)                     # positions (order_var order) of the variables present at t
    n_current = len(cols_b)
    index_s = nspred + np.arange(ns)
    npred0 = int(np.count_nonzero(cur[pred]))
    index_0m = nspred + ns + np.arange(npred0)
    nfwrd0 = int(np.count_nonzero(cur[np.sort(np.concatenate([both, fwrd]))]))
    index_0p = nspred + ns + npred0 + np.arange(nfwrd0)
    index_m = np.arange(nspred)
    index_p = nspred + n_current + np.arange(nsfwrd)
    index_c = nspred + np.arange(n_current)
    row_indx = ns + np.arange(ndyn)
    index_d = np.concatenate([index_0m, index_p])
    index_d1 = np.concatenate([np.flatnonzero(cur_ov[ns:ns + npred]), nspred + np.arange(nsfwrd)])
    index_d2 = npred + np.arange(nboth)
    index_e = np.concatenate([index_m, index_0p])
    index_e1 = np.concatenate([np.arange(nspred), nspred + np.flatnonzero(cur_ov[ns + npred:ns + npred + nsfwrd])])
    index_e2 = nspred + np.arange(nboth)
    innov = nspred + n_current + nsfwrd + np.arange(k)
    st = dict(ov=ov, ns=ns, npred=npred, nboth=nboth, nfwrd=nfwrd, nspred=nspred, nsfwrd=nsfwrd, ndyn=ndyn, nd=nd,
              cols_b=cols_b, n_current=n_current, index_s=index_s, index_m=index_m, index_p=index_p, index_c=index_c,
              innov=innov, jcols=(ov[ns:ns + nspred], ov[cols_b], ov[ns + npred:]),
              D1=np.ix_(np.arange(ndyn), index_d1), D1src=np.ix_(row_indx, index_d),
              D2=np.ix_(ndyn + np.arange(nboth), index_d2),
              E1=np.ix_(np.arange(ndyn), index_e1), E1src=np.ix_(row_indx, index_e),
              E2=np.ix_(ndyn + np.arange(nboth), index_e2),
              G=np.ix_(ov, ov[ns:ns + nspred]))
    if len(_OCT_STRUCT) > 64:
        _OCT_STRUCT.clear()
    _OCT_STRUCT[key] = st
    return st


def solve_first_order_octave(fm, f0, fp, fu, lead_lag_incidence, qz_criterium=QZ_CRITERIUM, qz_zero_threshold=None, extras=None,
                             reduction=None):
    """``dyn_first_order_solver.m`` (the QZ branch, with ``reduction`` the other) of Dynare 7.2 statement for statement, with Octave's own operators
    (:mod:`pydyn.reflapack`: reference BLAS/LAPACK, Octave's ``qr``, ``mjdgges``, ``linsolve``, ``\\``), so that ``ghx``
    and ``ghu`` are those of Dynare under Octave bit for bit.  Same inputs and outputs as :func:`solve_linear_re`;
    ``lead_lag_incidence`` is required (Dynare's index sets come from it, not from the non-zero pattern)."""
    from . import reflapack as rl
    lli = np.asarray(lead_lag_incidence)
    n, k = f0.shape[0], fu.shape[1]
    S = _octave_structure(lli, k)
    ov, ns, npred, nboth, nfwrd = S["ov"], S["ns"], S["npred"], S["nboth"], S["nfwrd"]
    nspred, nsfwrd, ndyn, nd = S["nspred"], S["nsfwrd"], S["ndyn"], S["nd"]
    cols_b, index_s, index_m, index_p, index_c, innov = (S["cols_b"], S["index_s"], S["index_m"], S["index_p"],
                                                         S["index_c"], S["innov"])
    if not np.any(lli[:, 2] > 0):
        # stochastic_solvers.m, purely backward model at order 1: ghx = -b \ g1(:, states), ghu = -b \ g1(:, shocks) with
        # b the current columns (order_var order); the eigenvalues of the transition matrix for the stability test
        b = f0[:, ov[cols_b]]
        Gs = rl.mldivide(-b, fm[:, ov[ns:ns + nspred]]) if nspred else np.zeros((n, 0))
        Hs = rl.mldivide(-b, fu) if k else np.zeros((n, 0))
        G, H = np.zeros((n, n)), np.zeros((n, k))
        G[S["G"]] = Gs
        H[ov] = Hs
        A = Gs[ns:ns + nspred, :] if nspred else np.zeros((0, 0))
        eig = np.linalg.eigvals(A) if A.size else np.zeros(0)
        if not np.any(np.imag(eig)):
            eig = np.real(eig)
        edim = int(np.count_nonzero(np.abs(eig) > qz_criterium))
        if edim:
            temp = np.sort(np.abs(eig))[nd - edim:nd] - 1 - qz_criterium
            err = BlanchardKahnError(f"Blanchard-Kahn conditions not satisfied: {edim} explosive roots in a purely "
                                     "backward model")
            err.info = (3, float(temp @ temp))
            # the simplified branch of stochastic_solvers.m fills ghx, ghu, eigval, full_rank, edim and sdim before it flags info 3
            err.partial = {"eigval": eig, "full_rank": 1, "edim": edim, "sdim": nd - edim,
                           "ghx": Gs, "ghu": Hs}
            raise err
        return G, H, eig
    # jacobia = g1(:, reorder_jacobian_columns): lagged states, current (order_var order), led jumpers, shocks
    c1, c2, c3 = S["jcols"]
    jac = np.hstack([fm[:, c1], f0[:, c2], fp[:, c3], fu])
    if not np.isfinite(jac).all():
        raise _nonfinite_jacobian(jac)
    if ns > 0:
        Q = rl.qr_q(jac[:, index_s])
        aa = rl.mtimes(Q, jac, ta=True)
    else:
        Q = None
        aa = jac
    A = aa[:, index_m]
    B = np.zeros((n, n))
    B[:, cols_b] = aa[:, index_c]
    C = aa[:, index_p]
    if reduction is not None:
        X = _reduced_solution(A[ns:], B[ns:, ns:], C[ns:], reduction)[0][:, :nspred]
        hx, gx, eig = np.array(X[:nspred]), np.array(X[npred:]), None
    else:
        D = np.zeros((nd, nd))
        E = np.zeros((nd, nd))
        D[S["D1"]] = aa[S["D1src"]]
        D[S["D2"]] = np.eye(nboth)
        E[S["E1"]] = -aa[S["E1src"]]
        E[S["E2"]] = np.eye(nboth)
        if nd:
            ss, tt, w, sdim, eig, info1 = rl.mjdgges(E, D, qz_criterium,
                                                      QZ_ZERO_THRESHOLD if qz_zero_threshold is None else float(qz_zero_threshold))
            if info1:
                if info1 == -30:
                    err = BlanchardKahnError("one of the generalised eigenvalues is close to 0/0 "
                                             "(the model has a singularity: Dynare's error 7)")
                    err.info = (7, float("nan"))
                    err.partial = {"eigval": eig}               # [ss,tt,w,sdim,dr.eigval,info1] = mjdgges(...) assigns it before the return
                    raise err
                err = BlanchardKahnError(f"generalised Schur decomposition failed (LAPACK dgges info={info1})")
                err.info = (2, info1, nd)
                err.partial = {}
                raise err
        else:
            ss = tt = w = np.zeros((0, 0))
            sdim, eig = 0, np.zeros(0, complex)
        if not np.any(np.imag(eig)):
            eig = np.real(eig)
        nba = nd - sdim
        if nba != nsfwrd:
            kind = "indeterminacy" if nba < nsfwrd else "no stable solution"
            err = BlanchardKahnError(
                f"Blanchard-Kahn conditions not satisfied ({kind}): {nba} unstable roots for {nsfwrd} forward-looking variables")
            with np.errstate(all="ignore"):
                temp = np.sort(np.abs(eig))
            temp = (temp[nd - nba:nd - nsfwrd] if nba > nsfwrd else temp[nd - nsfwrd:nd - nba]) - 1 - qz_criterium
            err.info = (3 if nba > nsfwrd else 4, float(rl.mtimes(temp.reshape(1, -1), temp.reshape(-1, 1))[0, 0])
                        if temp.size else 0.0)
            err.partial = {"eigval": eig, "sdim": sdim, "edim": len(eig) - sdim}
            raise err
        Z = np.array(w.T)
        Z11, Z21, Z22 = Z[:nspred, :nspred].copy(), Z[nspred:nd, :nspred].copy(), Z[nspred:nd, nspred:nd].copy()
        if nsfwrd:
            minus_gx = rl.mldivide(Z22, Z21)
            rc = rl.rcond(Z22)
            if rc < 1e-9:
                err = BlanchardKahnError("rank condition not satisfied")
                err.info = (5, float(-np.log(rc)) if rc > 0 else np.inf)
                err.partial = {"eigval": eig, "sdim": sdim, "edim": len(eig) - sdim}
                raise err
            gx = -minus_gx
        else:
            gx = np.zeros((0, nspred))
        if nspred:
            hx1 = rl.mldivide(tt[:nspred, :nspred].copy(), Z11, trans=True, typ="upper").T
            hx2 = rl.mldivide(Z11, np.array(ss[:nspred, :nspred].T)).T
            hx = rl.mtimes(hx1, hx2)
        else:
            hx = np.zeros((0, 0))
    ghx = np.vstack([hx, gx[nboth:]])
    if extras is not None:
        extras["gx"] = np.array(gx)
    if ns > 0:
        temp = rl.mtimes(rl.mtimes(-C[:ns], gx), hx)
        b10, b11 = B[:ns, :ns], B[:ns, ns:]
        temp = temp - A[:ns]
        temp = rl.mldivide(b10, temp - rl.mtimes(b11, ghx))
        ghx = np.vstack([temp, ghx])
    A_ = np.hstack([B[:, :ns], rl.mtimes(C, gx) + B[:, ns:ns + nspred], B[:, ns + nspred:]])
    if k:
        fu_ = rl.mtimes(Q, jac[:, innov], ta=True) if ns > 0 else jac[:, innov]
        ghu = rl.mldivide(-A_, fu_)
    else:
        ghu = np.zeros((n, 0))
    G, H = np.zeros((n, n)), np.zeros((n, k))
    G[S["G"]] = ghx
    H[ov] = ghu
    return G, H, eig


QZ_ZERO_THRESHOLD = 1e-6      # Dynare's options_.qz_zero_threshold
_STRUCT: dict = {}            # index sets per lead/lag structure


def _ordered_qz(E, D, qz_criterium):
    """Real generalised Schur form of (E, D) with the eigenvalues below ``qz_criterium`` in modulus
    first. Returns S, T, alpha, beta, Z, sdim.

    This is the LAPACK call Dynare's mjdgges makes (dgges with a selection function). SciPy's
    ``ordqz`` (dgges followed by dtgsen) is the fallback: it gives the same decomposition but costs
    20 to 40% more, and it is used on Windows, where SciPy avoids LAPACK callbacks."""
    c2 = qz_criterium * qz_criterium
    if os.name != "nt":
        S, T, sdim, ar, ai, beta, _, Z, _, info = lapack.dgges(
            lambda re, im, b: re * re + im * im < c2 * b * b, E, D, jobvsl=0, jobvsr=1, sort_t=1,
            overwrite_a=1, overwrite_b=1)
        if info == 0:
            return S, T, (ar + 1j * ai if ai.any() else ar), beta, Z, int(sdim)
        if info < 0 or info <= E.shape[0]:
            raise BlanchardKahnError(f"generalised Schur decomposition failed (LAPACK dgges info={info})")
        # info = n+2 / n+3: reordering changed or could not order the eigenvalues; let ordqz decide
    stable = lambda alpha, beta: np.abs(alpha) < qz_criterium * np.abs(beta)  # noqa: E731
    S, T, alpha, beta, _, Z = linalg.ordqz(E, D, sort=stable, output="real", check_finite=False)
    return S, T, alpha, beta, Z, int(np.sum(stable(alpha, beta)))


def _solve_full(fm, f0, fp, fu, qz_criterium=QZ_CRITERIUM):
    """The original solver: QZ of the full 2n x 2n pencil. Kept as a cross-check."""
    n = f0.shape[0]
    I, Z0 = np.eye(n), np.zeros((n, n))
    # A x_{t+1} = B x_t with x_t = [y_{t-1}; y_t]
    A = np.block([[I, Z0], [f0, fp]])
    B = np.block([[Z0, I], [-fm, Z0]])
    stable = lambda alpha, beta: np.abs(alpha) < qz_criterium * np.abs(beta)  # noqa: E731
    S, T, alpha, beta, Q, Z = linalg.ordqz(B, A, sort=stable, output="real")
    with np.errstate(divide="ignore", invalid="ignore"):
        eig = alpha / beta
    n_stable = int(np.sum(np.abs(alpha) < qz_criterium * np.abs(beta)))
    if n_stable != n:
        kind = "indeterminacy" if n_stable > n else "no stable solution"
        raise BlanchardKahnError(
            f"Blanchard-Kahn conditions not satisfied ({kind}): {n_stable} stable roots for {n} variables")
    Z11, Z21 = Z[:n, :n], Z[n:, :n]
    if np.linalg.cond(Z11) > 1e12:
        raise BlanchardKahnError("rank condition not satisfied")
    G = np.linalg.solve(Z11.T, Z21.T).T
    H = -np.linalg.solve(fp @ G + f0, fu)
    return G, H, eig


_UNSET = object()


def aim_solve(model, J, qz_criterium):
    """``AIM_first_order_solver.m`` on the dynamic Jacobian ``J`` (``[lags, current, leads, shocks]``, n columns each for the
    variables): ``(G, H, eigval)`` as :func:`solve_linear_re` returns them (``G`` columns of the state variables only)."""
    from . import aim as _aim
    n = model.n_endo
    order_var, state_var, cnt = dr_ordering(model.lead_lag_incidence)
    nspred = cnt["npred"] + cnt["nboth"]
    sol = _aim.first_order_solver(J, n, cnt["nstatic"], nspred, cnt["nboth"] + cnt["nfwrd"], order_var, qz_criterium,
                                  replicate=getattr(model, "_replicate_dynare_bugs", False), model=model)
    if getattr(model, "n_exo_det", 0):
        # stochastic_solvers.m (line 260) then computes the rules of the deterministic exogenous variables from dr.gx, which
        # AIM_first_order_solver.m does not set: Dynare 7.2 stops (Octave 8.4: "structure has no member 'gx'")
        msg = "structure has no member 'gx'"
        raise _aim.AimError(f"{msg} (Dynare 7.2 cannot solve a model with varexo_det with aim_solver: stochastic_solvers.m "
                            "reads dr.gx, which AIM_first_order_solver.m does not set)", matlab_message=msg)
    G = np.zeros((n, n))
    G[:, state_var] = sol.bb[:, state_var]
    H = np.zeros((n, sol.ghu.shape[1]))
    H[order_var] = sol.ghu
    return G, H, sol.eigval


def first_order(model, ys=None, params=None, qz_criterium=None, loglinear=None, reduction=_UNSET, aim=None) -> FirstOrderSolution:
    """First-order solution. ``qz_criterium`` defaults to the value set in the .mod file
    (``stoch_simul``/``check``/``estimation``), else Dynare's 1 + 1e-6.

    ``loglinear`` (default: the .mod file's ``stoch_simul``/``estimation`` option) returns the rules in
    log deviations as Dynare does: ``ys``, ``ghx``, ``ghu`` and everything computed from them
    (``simulate``, ``irf``, moments) are then in logs, except for the auxiliary variables of leads and
    lags of exogenous variables, which Dynare keeps in levels. ``steady_state`` keeps the levels.

    ``reduction`` (dict ``kind`` = ``"cycle"``/``"logarithmic"``, ``tol``, ``maxiter``; see :func:`solve_linear_re`) solves with
    Dynare's cycle/logarithmic reduction instead of QZ; ``eigenvalues`` is then ``None``.  Left out, it is the reduction the
    statement being run asks for (``model._reduction_default``, set by :func:`pydyn.dynare` for ``estimation`` and ``osr`` from
    ``options_.dr_cycle_reduction`` / ``dr_logarithmic_reduction``, as ``dyn_first_order_solver.m`` reads them) or QZ; an explicit
    ``None`` is QZ.  ``discretionary_policy`` ignores it (``discretionary_policy_1.m`` replaces the solver).

    ``aim`` (default: ``options_.aim_solver``) solves with Dynare's AIM (:mod:`pydyn.aim`, ``AIM_first_order_solver.m``), which
    ``stochastic_solvers.m`` tries before the reductions and QZ; ``eigenvalues`` are then AIM's ``dr.eigval`` (those of the
    state transition matrix).  ``check`` (task 1) does not use it.
    """
    from . import options as _opt
    from .steady import steady_state

    if reduction is _UNSET:
        reduction = getattr(model, "_reduction_default", None)

    if reduction is not None:
        reduction = dict(reduction)
        reduction.setdefault("replicate", getattr(model, "_replicate_dynare_bugs", False))

    so = _opt._kept(model, _opt.STOCH_KINDS)[1]  # (read only)  one accumulation for the lookups below (nothing changes the options between them)
    if loglinear is None:
        loglinear = bool(so.get("loglinear", False))
    if aim is None:
        aim = _aim_flag(so.get("aim_solver"))
    if so.get("partial_information") and "_replicate_dynare_bugs" not in model.__dict__:                 # (set by pydyn.dynare())
        _opt.warn_once(model, "the .mod file sets partial_information: this function solves the model under full information; "
                              "pydyn.dynare() solves it under partial information (docs/PARTIAL_INFORMATION.md)")
    for key in ("dr", "dr_cycle_reduction_tol", "sylvester"):
        if key in so and reduction is None and not aim:
            _opt.warn_once(model, f"the .mod file sets {key}: pydyn always uses its QZ-based solver")

    from . import optimal_policy as _op
    if _op.is_discretionary(model):
        aim = False
    if not model.info["maximum_endo_lead"]:          # stochastic_solvers.m: purely backward models never reach AIM or a reduction
        aim, reduction = False, None
    if reduction is None and _op.is_discretionary(model):
        # compute_decision_rules.m: options_.discretionary_policy replaces the solver by discretionary_policy_1
        # (the model has fewer equations than variables: the instruments are the unmatched ones)
        try:
            dp = _op.discretionary_policy(model, params=model.params if params is None else params, welfare=False,
                                          qz_criterium=qz_criterium)
        except _op.OptimalPolicyError as exc:
            raise BlanchardKahnError(f"discretionary_policy: {exc}") from None
        nn = model.n_endo
        mask_ = np.ones(nn, bool)
        mask_[dp.dr["state_var"]] = False
        Gd = dp.H.copy()
        Gd[:, mask_] = 0.0
        levels = np.asarray(dp.dr["ys"], float)
        return FirstOrderSolution(names=list(model.endo_names), ys=levels, G=Gd, H=dp.G.copy(), order_var=np.asarray(dp.dr["order_var"], int),
                                  state_var=np.asarray(dp.dr["state_var"], int), eigenvalues=np.zeros(0), jacobian=None,
                                  params=np.array(dp.dr["params"], float), loglinear=False, steady_state=levels,
                                  exo_names=list(model.exo_names), Sigma_e=np.array(model.Sigma_e, float))
    J = None
    if ys is None:
        from ._quick_solution import _STEADY_STATE, steady_and_jacobian
        from .reflapack import regroup
        quick = steady_and_jacobian(model, params) if params is not None and steady_state is _STEADY_STATE and regroup() else None
        if quick is not None:
            ys, params, J = quick
        else:
            ys, params = steady_state(model, params)
    params = model.params if params is None else params
    if loglinear:                                        # Dynare checks this before solving (info 26)
        mask = log_mask(model)
        if np.any(~(np.asarray(ys, float)[mask] > 0)):
            bad = [model.endo_names[i] for i in np.nonzero(mask & ~(np.asarray(ys, float) > 0))[0]]
            err = LoglinearError("The loglinearization of the model cannot be performed, because the steady "
                                 f"state is not strictly positive: {', '.join(bad)}")
            y_ = np.asarray(ys, float)
            err.info = (26, float(np.sum(y_[y_ < 1e-16] ** 2)))        # resol.m
            raise err
    n = model.n_endo
    from . import bytecode as _bc
    if J is not None:
        pass
    elif _bc.uses_bytecode(model):         # stochastic_solvers.m, order 1, options_.bytecode: the bytecode MEX file's Jacobian
        J = _bc.dynamic_jacobian(model, ys, params, model.exo_steady())
    else:
        y_ = np.asarray(ys)
        J = model.dynamic_jac(np.concatenate((y_, y_, y_)), model.exo_steady(), params, ys)
    fm, f0, fp, fu = J[:, :n], J[:, n:2 * n], J[:, 2 * n:3 * n], J[:, 3 * n:]
    order_var, state_var, _ = dr_ordering(model.lead_lag_incidence)
    qz_criterium, qz_zero = _opt.qz_criterium(model, qz_criterium, opts=so), _opt.qz_zero_threshold(model, opts=so)
    extras = {}
    try:
        if aim:
            G, H, eig = aim_solve(model, J, qz_criterium)
        else:
            G, H, eig = solve_linear_re(fm, f0, fp, fu, qz_criterium=qz_criterium, qz_zero_threshold=qz_zero,
                                        lead_lag_incidence=model.lead_lag_incidence, reduction=reduction, extras=extras, jac=J)
    except np.linalg.LinAlgError:
        if reduction is None:
            raise
        raise SolverOptionError(f"the {reduction['kind']} reduction returned a solution at which the remaining equations are singular "
                                "(Dynare goes on here, with a warning of its linear solver): use the default solver (dr=default)") from None
    except BlanchardKahnError as exc:
        if (getattr(exc, "info", None) or (0,))[0] == 8:              # info(2:end) = find(isnan(M_.params))
            exc.info = (8, *((np.flatnonzero(np.isnan(np.asarray(params, float))) + 1).tolist() or [float("nan")]))
        if exc.partial is not None:             # what stochastic_solvers.m has put in dr when it returns the error code
            exc.partial = dict(exc.partial, ys=np.array(ys, float), order_var=order_var, state_var=state_var,
                               params=np.array(params, float))
        raise
    return _solution(model, ys, params, J, G, H, eig, extras.get("gx"), loglinear, order_var, state_var)


def _solution(model, ys, params, J, G, H, eig, gx, loglinear, order_var, state_var):
    """The end of :func:`first_order`: the solution object from what the solver returned (``G`` is changed in place)."""
    # clean numerical noise in columns of non-state variables
    mask = np.ones(model.n_endo, bool)
    mask[state_var] = False
    G[:, mask] = 0.0
    levels = np.array(ys, float)
    if loglinear:
        ys, G, H = loglinearize(levels, G, H, log_mask(model))
    return FirstOrderSolution(names=list(model.endo_names), ys=ys, G=G, H=H, order_var=order_var, state_var=state_var,
                              eigenvalues=eig, jacobian=J, params=np.array(params, float),
                              loglinear=bool(loglinear), steady_state=levels, gx=gx,
                              exo_names=list(model.exo_names), Sigma_e=np.array(model.Sigma_e, float))
