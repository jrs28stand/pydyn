# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
"""Look-ahead of the particle filter for models with a bound: functions psi_t(x_t) that say how well the variables of period t agree with
observations that arrive later.  Design, sources and measurements: docs/OBC_PARTICLE.md, "Series that begin late or have gaps"."""
from __future__ import annotations

import numpy as np

_LOG2PI = float(np.log(2 * np.pi))
#: share of psi that does not depend on the state
SHARE = 0.05


class Ahead:
    """psi for every period.  Pending after period t: the series that are missing in t and observed later; before the first period with
    data (``gap``) all that are observed at some time, provided that one of them begins after that period.  In the linear model without the bound their next values y are, given the
    state variables x_t (deviations from their mean), normal with mean C_t x_t and covariance V_t, by a recursion backwards in time.

    psi_t(x) = (1 - eps) N(y; C_t x, V_t) + eps N(y; 0, V_t + C_t P C_t'),  P the unconditional covariance of the states.

    The second part does not depend on x.  It bounds 1 / psi: where the bound makes the linear forecast wrong, no particle is ruled out
    by it.  In the linear model psi_(t-1) is the expected value of psi_t for both parts, as long as the same series are pending.

    ``at[t]``: dict of period t (from -1, the start), absent where nothing is pending (psi = 1).  ``windows``: ``[(a, b)]``, psi is not 1
    after the periods a - 1 (only if a = 0) to b - 1, and the last pending value arrives in b."""

    def __init__(self, trans, Y, H, rows, eps=SHARE):
        self.eps, self.at, self.windows, self.gap = float(eps), {}, [], 0
        seen = np.isfinite(Y)
        some = np.flatnonzero(seen.any(axis=0))
        if not some.size or not hasattr(trans, "start_model") or not trans.start_model().ist.size:
            return
        self.gap = gap = int(some[0])
        later = np.zeros(Y.shape, bool)                                           # observed after period t
        later[:, :-1] = np.logical_or.accumulate(seen[:, ::-1], axis=1)[:, ::-1][:, 1:]
        pending = later & ~seen
        if not pending.any():
            return
        start = seen.any(axis=1) if pending[:, gap].any() else np.zeros(len(seen), bool)
        pending[:, :gap] = start[:, None]
        h, n = trans.start_model(), trans.n
        m, ns = trans.start_mean(), h.ist
        self.rows = (trans.blocks - 1) * n + h.ov[ns]                             # the state variables' totals in the carried state
        self.mean = m[h.ov[ns]]
        r = np.asarray(rows, int) - (trans.blocks - 1) * n
        inv = np.empty(n, int)
        inv[h.ov] = np.arange(n)
        Z, Zu, F, G, Q, self.P = h.ghx[inv[r]], h.ghu[inv[r]], h.ghxs, h.ghus, h.Sigma, trans.P0s
        ids, C, V, y = np.zeros(0, int), np.zeros((0, len(ns))), np.zeros((0, 0)), np.zeros(0)
        for t in range(int(some[-1]) - 1, -2, -1):
            # from the values pending after t + 1 to those after t: the ones that arrive in t + 1 join, those of series seen in t leave
            want = pending[:, t] if t >= 0 else start
            new = np.flatnonzero(seen[:, t + 1] & want)
            old = want[ids]
            ids, y = np.concatenate([ids[old], new]), np.concatenate([y[old], Y[new, t + 1] - m[r[new]]])
            if not ids.size:
                C, V = np.zeros((0, len(ns))), np.zeros((0, 0))
                continue
            q, R = int(old.sum()), np.vstack([C[old] @ G, Zu[new]])
            Vn = R @ Q @ R.T
            Vn[:q, :q] += V[np.ix_(old, old)]
            Vn[q:, q:] += H[np.ix_(new, new)]
            C, V = np.vstack([C[old] @ F, Z[new]]), (Vn + Vn.T) / 2
            self.at[t] = self._normal(C, V, y)
        t = -1
        while t < Y.shape[1]:
            if t in self.at:
                a = max(t, 0)
                while t in self.at:
                    t += 1
                self.windows.append((a, t))
            t += 1

    def _normal(self, C, V, y):
        Li = np.linalg.inv(np.linalg.cholesky(V))
        W, c = V + C @ self.P @ C.T, -0.5 * len(y) * _LOG2PI
        blind = -0.5 * (y @ np.linalg.solve(W, y) + np.linalg.slogdet(W)[1])
        return dict(C=C, V=V, y=y, D=Li @ C, e=Li @ y, const=c + np.log(np.diag(Li)).sum(), blind=blind, flat=c + blind)

    def log_psi(self, t, X):
        """log psi_t at the particles ``X`` of period t, or 0 where nothing is pending."""
        r = self.at.get(t)
        if r is None:
            return 0.0
        d = r["e"][:, None] - r["D"] @ (X[self.rows] - self.mean[:, None])
        v = r["const"] - 0.5 * (d * d).sum(axis=0)
        return np.logaddexp(np.log1p(-self.eps) + v, np.log(self.eps) + r["flat"]) if self.eps > 0 else v
