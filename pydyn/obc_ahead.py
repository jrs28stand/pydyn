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
    data (``gap``) all that are observed at some time, provided that one of them begins after that period.  In the linear model without
    the bound their next values y are, given the state variables x_t (deviations from their mean) and what the OTHER series show until y
    has arrived, normal with mean C_t x_t (+ a constant, moved to y) and covariance V_t, by a recursion backwards in time.  The other
    series matter: without them a late value is ascribed to any state that could explain it, also to one that they rule out.

    psi_t(x) = (1 - eps) N(y; C_t x, V_t) + eps N(y; 0, V_t + C_t P C_t'),  P the unconditional covariance of the states.

    The second part does not depend on x.  It bounds 1 / psi: where the bound makes the linear forecast wrong, no particle is ruled out
    by it.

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
        self.P = trans.P0s
        model = h.ghx[inv[r]], h.ghu[inv[r]], h.ghxs, h.ghus, h.Sigma
        D = Y - m[r][:, None]
        t = Y.shape[1] - 2
        while t >= gap:                                                           # periods with the same pending series, from the last on
            want = pending[:, t]
            if not want.any():
                t -= 1
                continue
            low = t
            while low > gap and np.array_equal(pending[:, low - 1], want):
                low -= 1
            self._stretch(D, H, seen, want, low, t, model)
            t = low - 1
        if pending[:, gap].any():                                                 # before the first data: these data and what comes later
            Z, Zu, F, G, Q = model
            o = np.flatnonzero(seen[:, gap])
            C, V, y = (self.at[gap][k] for k in "CVy")
            for t in range(gap - 1, -2, -1):
                R, C1 = C @ G, C @ F
                if t == gap - 1:
                    R, C1, y = np.vstack([R, Zu[o]]), np.vstack([C1, Z[o]]), np.concatenate([y, D[o, gap]])
                    V = np.block([[V, np.zeros((len(V), o.size))], [np.zeros((o.size, len(V))), H[np.ix_(o, o)]]])
                C, V = C1, V + R @ Q @ R.T
                self.at[t] = self._normal(C, V, y)
        t = -1
        while t < Y.shape[1]:
            if t in self.at:
                a = max(t, 0)
                while t in self.at:
                    t += 1
                self.windows.append((a, t))
            t += 1

    def _stretch(self, D, H, seen, want, low, high, model):
        """psi for the periods ``low`` to ``high``, after which the series ``want`` are pending."""
        Z, Zu, F, G, Q = model
        n, ns = len(want), F.shape[0]
        arrive = np.array([high + 1 + int(np.argmax(seen[i, high + 1:])) if want[i] else -1 for i in range(n)])
        C, V, y, late = np.zeros((0, ns)), np.zeros((0, 0)), np.zeros(0), np.zeros(0, bool)
        for t in range(arrive.max() - 1, low - 1, -1):
            new = np.flatnonzero((arrive == t + 1) | (seen[:, t + 1] & ~want))
            q, R = len(y), np.vstack([C @ G, Zu[new]])
            Vn = R @ Q @ R.T
            Vn[:q, :q] += V
            Vn[q:, q:] += H[np.ix_(new, new)]
            C, V, y, late = np.vstack([C @ F, Z[new]]), (Vn + Vn.T) / 2, np.concatenate([y, D[new, t + 1]]), np.concatenate([late, want[new]])
            a, b = np.flatnonzero(late), np.flatnonzero(~late)
            if b.size > ns:                                                       # ns numbers carry what the other data say about x_t
                Li = np.linalg.inv(np.linalg.cholesky(V[np.ix_(b, b)]))
                U, s, Vt = np.linalg.svd(Li @ C[b])
                e, K = U.T @ (Li @ y[b]), V[np.ix_(a, b)] @ Li.T @ U
                y = np.concatenate([y[a] - K[:, ns:] @ e[ns:], e[:ns]])           # the rest is known noise, correlated with the pending values
                Va = V[np.ix_(a, a)] - K[:, ns:] @ K[:, ns:].T
                V = np.block([[Va, K[:, :ns]], [K[:, :ns].T, np.eye(ns)]])
                C, late = np.vstack([C[a], s[:, None] * Vt]), np.arange(a.size + ns) < a.size
                a, b = np.flatnonzero(late), np.flatnonzero(~late)
            if t <= high:
                g = np.linalg.solve(V[np.ix_(b, b)], V[np.ix_(b, a)]).T
                self.at[t] = self._normal(C[a] - g @ C[b], V[np.ix_(a, a)] - g @ V[np.ix_(b, a)], y[a] - g @ y[b])

    def _normal(self, C, V, y):
        V = (V + V.T) / 2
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
