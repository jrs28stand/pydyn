# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
#
# DynareOBC's FirstOrderAroundRSS / FirstOrderAroundMean (T. D. Holden; Extern/nlma/compute_deflected_linear_approximation.m,
# Core/ModelSolution/ModelSolution.m and GetIRFsToShadowShocks.m, GPL-3.0-or-later, after A. Meyer-Gohde's risky linearisation).
# Written for pydyn's data structures; not a translation.
"""First-order approximation around the risky steady state or the ergodic mean (``obc_linearisation = 'rss' | 'mean'``).

From the order-2 or order-3 solution at the deterministic steady state ``ys``:

* the point ``p``: ``rss``: the fixed point of the second-order rule with no shock realised (but agents expecting them),
  ``x = (I - ghx_s)^-1 ghs2_s / 2``, ``p = ys + ghx x + ghs2 / 2``;  ``mean``: the mean of the pruned second-order solution,
  which adds ``(ghuu vec(Sigma) + ghxx vec(V)) / 2`` (``V``: first-order unconditional variance of the states);
* the decision rule ``(y_x, y_u)``: ``(ghx, ghu)`` over an order-2 solution; over an order-3 one the slopes at ``p``,
  ``y_x = ghx + (ghxx (x (x) I) + ghxss) / 2``, ``y_u = ghu + (ghxu (x (x) I) + ghuss) / 2``;
* the equations (both regimes) are linearised at ``p`` (this is what gives M), and the constant of a switched equation
  in the alternative regime is its expected residual at ``p`` to second order (for a linear equation: its value at ``p``).
  The reference-regime equations have no constant: their expected residual at ``p`` is zero to second order.

The news-shock method then runs at first order around ``p`` with these objects (``DeflectedOccbin``).
"""
from __future__ import annotations

import numpy as np

from .obc import OBCError
from .occbin import Occbin

__all__ = ["LINEARISATIONS", "DeflectedOccbin", "deflect", "expected_residual"]

LINEARISATIONS = ("steady_state", "rss", "mean")


def _point(dr, ist, Sigma, mode):
    """(d, x): the approximation point's deviation from the steady state (DR order) and its state part."""
    ghx, ghs2 = dr["ghx"], np.asarray(dr["ghs2"]).ravel()
    ghxs = ghx[ist]
    ns = len(ist)
    c = 0.5 * ghs2
    V = None
    if ns and np.max(np.abs(np.linalg.eigvals(ghxs))) >= 1 - 1e-6:
        raise OBCError(f"obc_linearisation='{mode}' needs a stationary first-order solution: the state transition has a root of modulus "
                       ">= 1 - 1e-6, so the risky steady state and the ergodic mean are not defined", "approximation_point")
    if mode == "mean":
        ghus = dr["ghu"][ist]
        SigS = ghus @ Sigma @ ghus.T
        from scipy.linalg import solve_discrete_lyapunov
        V = solve_discrete_lyapunov(ghxs, SigS) if ns else np.zeros((0, 0))
        c = c + 0.5 * (dr["ghuu"] @ Sigma.ravel() + dr["ghxx"] @ V.ravel())
    x = np.linalg.solve(np.eye(ns) - ghxs, c[ist])
    return ghx @ x + c, x, V


def expected_residual(model, params, ys, d, Ew_lead, A, B, Sigma_w):
    """Second-order expected residual of the dynamic model around ``ys``:
    ``f(ys) + J E[w] + tr(H E[w w']) / 2`` with ``w = (y(-1), y, y(+1), u)`` in deviations, ``E[w] = (d, d, d + Ew_lead, 0)``
    and the first-order covariance ``E[w w'] = A Sigma_w B``  (``B = A'``).  Returns (residual, Jacobian at ys)."""
    n = model.n_endo
    yy, x0 = np.tile(ys, 3), model.exo_steady()
    f = model.dynamic_resid(yy, x0, params, ys)
    J = model.dynamic_jac(yy, x0, params, ys)
    Ew = np.zeros(J.shape[1])
    Ew[:n] = Ew[n:2 * n] = d
    Ew[2 * n:3 * n] = d + Ew_lead
    out = f + J @ Ew
    r, c, v = model.dynamic_sparse_derivs(2, yy, x0, params, ys)
    if len(r):
        W = A @ Sigma_w @ B
        mult = np.where(c[:, 0] == c[:, 1], 0.5, 1.0)             # each symmetric pair appears once
        np.add.at(out, r, mult * v * W[c[:, 0], c[:, 1]])
    return out, J


class DeflectedOccbin(Occbin):
    """An ``Occbin`` object whose reference point is the approximation point ``p``: ``ys`` = p, ``P``, ``Q`` the decision rule
    there, ``regime_matrices`` the Jacobians at p (with the alternative equations' expected residuals as constants).  The
    bind / relax conditions are still given the deterministic steady state for ``steady_state()``.  Only what the news-shock
    classes use is meaningful (not OccBin's own solver)."""

    def regime_matrices(self, regime: tuple):
        if regime not in self._regimes:
            p = self.params.copy()
            for s, on in zip(self.switch, regime):
                p[s] = 1.0 if on else 0.0
            n, m = self.n, self.model
            yy, x0 = np.tile(self.ys, 3), m.exo_steady()
            J = m.dynamic_jac(yy, x0, p, self.ys_det)
            D = np.zeros(n)
            if any(regime):
                base = np.column_stack(self.base.regime_matrices(tuple([False] * self.k)))
                alt = np.column_stack(self.base.regime_matrices(regime))
                scale = np.maximum(np.maximum(np.abs(base).max(axis=1), np.abs(alt).max(axis=1)), 1.0)
                rows = np.abs(alt - base).max(axis=1) > 1e-12 * scale            # the switched equations (at ys)
                E, _ = expected_residual(m, p, self.ys_det, *self._moments)
                D[rows] = E[rows]
            self._regimes[regime] = (J[:, :n], J[:, n:2 * n], J[:, 2 * n:3 * n], J[:, 3 * n:], D)
        return self._regimes[regime]


def deflect(ob: Occbin, dr: dict, Sigma, mode: str) -> tuple:
    """(DeflectedOccbin, first-order rule {order_var, state_var, ghx, ghu}) for ``mode`` in ('rss', 'mean'), from the order-2 or
    order-3 solution ``dr`` of ``ob``'s model at ``ob.ys``.  Raises ``OBCError`` (status 'approximation_point') when the point
    violates a bound, as DynareOBC does."""
    if mode not in ("rss", "mean"):
        raise ValueError(f"unknown obc_linearisation {mode!r}: use {', '.join(map(repr, LINEARISATIONS))}")
    m = ob.model
    Sigma = np.asarray(Sigma, float)
    ov, sv = np.asarray(dr["order_var"]), np.asarray(dr["state_var"])
    pos = {v: i for i, v in enumerate(ov)}
    ist = np.array([pos[v] for v in sv], dtype=int)
    d_dr, x, V = _point(dr, ist, Sigma, mode)
    n, nx, ns = ob.n, ob.n_exo, len(ist)
    y_x, y_u = np.array(dr["ghx"], float), np.array(dr["ghu"], float)
    if "ghxxx" in dr:                                        # order 3 underneath: slopes at the point
        xI = lambda k: np.kron(x[:, None], np.eye(k))        # noqa: E731
        y_x = y_x + 0.5 * (dr["ghxx"] @ xI(ns) + dr["ghxss"])
        y_u = y_u + 0.5 * (dr["ghxu"] @ xI(nx) + dr["ghuss"])
    d = np.empty(n)
    d[ov] = d_dr
    p = ob.ys + d
    # moments of w = (y(-1), y, y(+1), u) used for the expected residuals
    gx, gu, guu = np.empty((n, ns)), np.empty((n, nx)), np.empty((n, nx * nx))
    gx[ov], gu[ov], guu[ov] = dr["ghx"], dr["ghu"], dr["ghuu"]
    Ew_lead = np.zeros(n)
    nw = 3 * n + nx
    if mode == "rss":                                        # states at the point, no shock now, future shocks expected
        A = np.zeros((nw, nx))
        A[2 * n:3 * n] = gu
        Sw = Sigma
        Ew_lead = 0.5 * (guu @ Sigma.ravel())
    else:                                                    # base vector (x(t-2), u(t-1), u(t), u(t+1))
        k = ns + 3 * nx
        lag = np.zeros((n, k))
        lag[:, :ns], lag[:, ns:ns + nx] = gx, gu
        cur = gx @ lag[sv]
        cur[:, ns + nx:ns + 2 * nx] += gu
        lead = gx @ cur[sv]
        lead[:, ns + 2 * nx:] += gu
        u = np.zeros((nx, k))
        u[:, ns + nx:ns + 2 * nx] = np.eye(nx)
        A = np.vstack([lag, cur, lead, u])
        Sw = np.zeros((k, k))
        Sw[:ns, :ns] = V
        for j in range(3):
            a = ns + j * nx
            Sw[a:a + nx, a:a + nx] = Sigma

    out = object.__new__(DeflectedOccbin)
    out.model, out.names, out.k, out.switch, out.params, out.ref = m, ob.names, ob.k, ob.switch, ob.params, ob.ref
    out.n, out.n_exo = n, nx
    out.base, out.ys_det, out.ys = ob, ob.ys, p
    out.P, out.Q = np.zeros((n, n)), np.empty((n, nx))
    out.P[np.ix_(ov, sv)] = y_x
    out.Q[ov] = y_u
    out._regimes = {}
    out._moments = (d, Ew_lead, A, A.T, Sw)
    ys_det = ob.ys
    out._cons = tuple((lambda z, params, ss, ev=ev: ev(z, params, ys_det)) for ev in ob._cons)
    out.linearisation = mode

    what = "risky steady state" if mode == "rss" else "ergodic mean"
    bad = []
    for j, name in enumerate(out.names):
        if bool(np.asarray(out._cons[j](p[None, :], out.params, p)[0]).ravel()[0]):
            bad.append(name)
    if not bad:
        from .obc import constraint_objects
        for co, base_co in zip(_constraints_at_point(out), constraint_objects(ob)):
            if base_co.cls == "complementarity" and not co.g_ss > 0:
                bad.append(co.name)
    if bad:
        raise OBCError(f"obc_linearisation='{mode}': the {what} violates the constraint{'s' if len(bad) > 1 else ''} "
                       f"{', '.join(map(repr, bad))} (the bound already binds at the point of approximation), so there is no "
                       "reference regime to linearise around.  DynareOBC stops here too unless the model has another steady "
                       "state with the constraint flipped, which pydyn does not look for.  Use obc_linearisation='steady_state'.",
                       "approximation_point")
    return out, dict(order_var=dr["order_var"], state_var=dr["state_var"], ghx=y_x, ghu=y_u)


def _constraints_at_point(out: DeflectedOccbin) -> list:
    """``constraint_objects`` of the deflected problem: class, orientation and signs are those at the deterministic steady
    state (a property of the model); the affine residuals are those at the point.  Stored in the object's cache, so every
    later ``constraint_objects(out)`` returns them."""
    from dataclasses import replace
    from .obc import constraint_objects
    ref = np.column_stack(out.regime_matrices(tuple([False] * out.k)))
    cos = []
    for j, co in enumerate(constraint_objects(out.base)):
        if co.cls != "complementarity":
            cos.append(co)
            continue
        e = co.equations[0]
        alt = np.column_stack(out.regime_matrices(tuple(i == j for i in range(out.k))))[e].copy()
        cos.append(replace(co, ref=ref[e].copy(), alt=alt, g_ss=float(co.s_g * alt[-1])))
    out.__dict__.setdefault("_constraint_cache", {})[(1e-6, 0.05)] = cos
    return cos
