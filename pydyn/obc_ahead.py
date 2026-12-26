# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
"""Look-ahead of the particle filter for models with a bound: functions psi_t(x_t) that say how well the variables of period t agree with
observations that arrive later.  Design, sources and measurements: docs/OBC_PARTICLE.md, "Series that begin late or return"."""
from __future__ import annotations

import numpy as np

_LOG2PI = float(np.log(2 * np.pi))


class Ahead:
    """psi for every period.  ``pending`` at t: the series that are missing in period t and observed later; before the first period with
    data (``gap``): those that are missing in that period.  In the linear model without the bound their next values are, given the state
    variables x_t (deviations from their mean), normal with mean C_t x_t and covariance V_t, by a recursion backwards in time.

    psi_t(x) = (1 - eps) N(y; C_t x, V_t) + eps N(y; 0, V_t + C_t P C_t'),  P the unconditional covariance of the states.

    The second part does not depend on x.  It bounds 1/psi, so particles that disagree with the linear forecast are never lost for good.
    ``every``: all later data instead of the next value of the pending series (an experiment: see the guide)."""

    def __init__(self, trans, Y, H, rows, eps, every=False, widen=0.0):
        self.eps, self.active, self.at, self.expect = float(eps), False, {}, {}
        seen = np.isfinite(Y)
        some = np.flatnonzero(seen.any(axis=0))
        if not some.size or not hasattr(trans, "start_model") or not trans.start_model().ist.size:
            return
        self.gap, last = int(some[0]), int(some[-1])
        gap = self.gap
        later = np.zeros(Y.shape, bool)                                           # observed after period t
        later[:, :-1] = np.logical_or.accumulate(seen[:, ::-1], axis=1)[:, ::-1][:, 1:]
        pending = later & ~seen
        pending[:, :gap] = pending[:, gap:gap + 1]
        if every:
            pending = later
        if not pending.any():
            return
        self.active = True
        h, n = trans.start_model(), trans.n
        m, ns = trans.start_mean(), h.ist
        self.rows = (trans.blocks - 1) * n + h.ov[ns]                             # the state variables' totals in the carried state
        self.mean = m[h.ov[ns]]
        r = np.asarray(rows, int) - (trans.blocks - 1) * n
        inv = np.empty(n, int)
        inv[h.ov] = np.arange(n)
        Z, Zu, F, G, Q, self.P = h.ghx[inv[r]], h.ghu[inv[r]], h.ghxs, h.ghus, h.Sigma, trans.P0s
        k = len(ns)
        noise = H + widen * np.diag(np.einsum("ij,jk,ik->i", Zu, Q, Zu))
        ids, C, V, y, const = np.zeros(0, int), np.zeros((0, k)), np.zeros((0, 0)), np.zeros(0), 0.0
        for t in range(last - 1, -2, -1):
            # from the values pending after t + 1 to those after t: the ones that arrive in t + 1 join, the ones of series seen in t leave
            want = pending[:, max(t, 0)] if t >= gap else pending[:, gap]
            R, q = C @ G, len(y)
            self.expect[t + 1] = self._normal(C @ F, V + R @ Q @ R.T, y, const)
            new = np.flatnonzero(seen[:, t + 1] & want) if t + 1 > gap else np.zeros(0, int)
            R = np.vstack([R, Zu[new]])
            Vn = R @ Q @ R.T
            Vn[:q, :q] += V
            Vn[q:, q:] += noise[np.ix_(new, new)]
            C, V, y, ids = np.vstack([C @ F, Z[new]]), Vn, np.concatenate([y, Y[new, t + 1] - m[r[new]]]), np.concatenate([ids, new])
            if not every:
                keep = want[ids]
                C, V, y, ids = C[keep], V[np.ix_(keep, keep)], y[keep], ids[keep]
            elif len(y) > k:                                                      # k numbers carry all that the data say about k states
                Li = np.linalg.inv(np.linalg.cholesky((V + V.T) / 2))
                U, s, Vt = np.linalg.svd(Li @ C, full_matrices=False)
                e = Li @ y
                f = U.T @ e
                const += np.log(np.diag(Li)).sum() - 0.5 * (len(y) - k) * _LOG2PI - 0.5 * (e @ e - f @ f)
                C, V, y, ids = s[:, None] * Vt, np.eye(k), f, np.zeros(k, int)
            self.at[t] = self._normal(C, V, y, const)

    def _normal(self, C, V, y, const):
        if not len(y):
            return None
        Li = np.linalg.inv(np.linalg.cholesky((V + V.T) / 2))
        const = const - 0.5 * len(y) * _LOG2PI
        W = V + C @ self.P @ C.T
        blind = -0.5 * (y @ np.linalg.solve(W, y) + np.linalg.slogdet(W)[1])
        return dict(C=C, V=V, y=y, D=Li @ C, e=Li @ y, const=const + np.log(np.diag(Li)).sum(), blind=blind, flat=const + blind)

    def _value(self, r, X):
        d = r["e"][:, None] - r["D"] @ (X[self.rows] - self.mean[:, None])
        v = r["const"] - 0.5 * (d * d).sum(axis=0)
        return np.logaddexp(np.log1p(-self.eps) + v, np.log(self.eps) + r["flat"]) if self.eps > 0 else v

    def log_psi(self, t, X):
        """log psi_t at the particles ``X`` of period t, or 0 where nothing is pending."""
        r = self.at.get(t)
        return 0.0 if r is None else self._value(r, X)

    def log_expected(self, t, X):
        """log E[psi_t | variables of period t - 1] in the linear model, at the particles ``X`` of period t - 1."""
        r = self.expect.get(t)
        return 0.0 if r is None else self._value(r, X)
