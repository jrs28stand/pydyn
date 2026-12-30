# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
"""Particle filter with a regime-by-regime proposal for models with ONE occasionally binding constraint, solved with the
news method at order 1 or 2 (:class:`pydyn.enkf.EngineTransition`).  Design, checks and limits: docs/OBC_PARTICLE.md.

For every particle and each side of the bound (binding this period or not) a constrained Gauss-Newton search finds the
shocks that explain the period's data, with analytic derivatives of the solver's active set.  The linearised problem of a
side is a Gaussian truncated at the bound; its mass estimates p(y_t | particle, side).  Particles are chosen by that
estimate (auxiliary particle filter) and shocks drawn from a Student mixture over the sides plus a share of prior draws.
The weights use the full mixture density and the true transition, so the likelihood estimate is unbiased however poor the
proposal.  With one linear piece per side this is the conditionally optimal proposal of Aruoba, Cuba-Borda, Higa-Flores,
Schorfheide and Villalvazo (IFDP 1272), up to the Student tails and the moment matching of the truncation.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.special import gammaln, log_ndtr

from . import obc_options as _op
from .enkf import DEFAULTS as _EN_DEFAULTS
from .enkf import Draws, _shock_basis, cov_root
from . import obc_kernel as _ok
from .obc_ahead import Ahead
from .obc import OBCError

_LOG2PI = float(np.log(2 * np.pi))
#: rule of :func:`lost_from`: number of periods, limit for the mean of ``shock_size`` over them
_LOST = (10, 3.0)
#: name -> default of the options (``obc_pf_<name>``)
DEFAULTS = dict(particles=1000, filters=1, seed=0, defensive=0.05, blind=0.05, dof=8.0, scale=1.1, iterations=10, burnin=0,
                max_failures=0.05, guided_start=True, initial_scale=1.0, look_ahead=True)


def settings(given: dict) -> dict:
    """Validated options from ``{"obc_pf_" + name: value}``; unknown names and values are errors."""
    out = dict(DEFAULTS)
    for key, v in given.items():
        name = key[len("obc_pf_"):] if key.startswith("obc_pf_") else key
        if name not in DEFAULTS:
            raise ValueError(f"unknown particle filter option {key!r}: use " + ", ".join("obc_pf_" + k for k in DEFAULTS))
        if name in ("particles", "iterations"):
            out[name] = _op.parse_int(v, key, 2 if name == "particles" else 1)
        elif name == "filters":
            out[name] = _op.parse_int(v, key, 1)
        elif name in ("seed", "burnin"):
            out[name] = _op.parse_int(v, key, 0)
        elif name in ("guided_start", "look_ahead"):
            out[name] = _op.parse_flag(v, key)
        elif name == "initial_scale":
            out[name] = _op.parse_float(v, key, 0.0, 1.0)
        elif name in ("defensive", "blind", "max_failures"):
            out[name] = _op.parse_float(v, key, 0.0, 1.0, open_hi=True)
        else:
            out[name] = _op.parse_float(v, key, 1.0 if name == "scale" else 2.0)
    return out


def refuse(est, native, model):
    """Errors for what the filter does not cover (called by the constructor of ``OccbinEstimation``)."""
    who = "obc_filter='particle'"
    if est.obc_method != "news":
        raise ValueError(f"{who} needs obc_method='news'")
    if est.obc_order == 3:
        raise NotImplementedError(f"obc_order=3 is not available with {who}")
    n_c = len(model.occbin_constraints)
    if n_c != 1:
        raise NotImplementedError(f"{who} takes models with one occasionally binding constraint (this one has {n_c}): "
                                  "use obc_filter='enkf'")
    if native.get("obc_cubature", False):
        raise NotImplementedError(f"obc_cubature is not available with {who}: use obc_filter='enkf'")
    if native.get("obc_linearisation", "steady_state") != "steady_state":
        raise NotImplementedError(f"obc_linearisation is not available with {who}: use obc_filter='enkf'")


@dataclass
class ParticleResult:
    log_likelihood: float
    lik: np.ndarray                         # (T,) log density of each period (0 where nothing is observed)
    filtered: np.ndarray                    # (T, dim) filtered means of the carried state
    ess: np.ndarray                         # (T,) effective sample size of the weights after each period
    binding_share: np.ndarray               # (T,) filtered probability that the bound binds
    failed_members: int = 0                 # draws whose solve failed (weight zero), summed over periods
    failed_periods: list = field(default_factory=list)      # [(period, draws)]
    solves: int = 0                         # model solutions, in units of one per particle and period
    unguided: np.ndarray = None             # (T,) weight of the particles for which the search found nothing on either side
    shock_size: np.ndarray = None           # (T,) filtered mean of z'z / k (standardised shocks): 1 on average if all is well
    filters: np.ndarray = None              # log likelihood of each filter (``average_filters``), else None
    route: str = ""                         # which code ran: "compiled" or "Python: <why>" (the search and the solutions, not the loop over the periods)
    lumped: list = field(default_factory=list)              # windows (a, b) whose likelihood is known in total only (``periods=False``)

    def hide(self):
        """NaN for the values by period inside the windows of ``lumped``."""
        for a, b in self.lumped:
            self.lik[a:b + 1] = self.filtered[a:b] = self.binding_share[a:b] = np.nan


# ------------------------------------------------------------------------------------------------ local derivatives
class _Local:
    """Observables, their Jacobian in the standardised shocks ``z`` (u = B z) and the margin to the bound at given particles,
    with the solver's active set held fixed (one-sided derivatives)."""

    def __init__(self, trans, rows, B):
        self.tr, self.eng, h = trans, trans.eng, trans.h
        if trans.n_c != 1:
            raise NotImplementedError("the regime-by-regime particle filter takes models with one constraint")
        if h.order > 2 or h.cubature:
            raise NotImplementedError("the regime-by-regime particle filter takes orders 1 and 2 without cubature")
        self.h, self.B, self.k = h, B, B.shape[1]
        self.regime = trans.eng.regime
        n = trans.n
        self.obs = np.asarray(rows, int) - (trans.blocks - 1) * n                # declaration-order variables
        inv = np.empty(n, int)
        inv[h.ov] = np.arange(n)
        self.obs_dr = inv[self.obs]
        self.G = h._Gall if self.regime else h._Gz
        self.V0o = trans.eng.V0[self.obs]
        self.C = None                                                            # further rows: C times the state variables
        self.gB = h.ghu @ B                                                      # (n, k)
        self.sB = h.ghus @ B                                                     # (ns, k)
        if h.order == 2:
            self.quad = (h.ghuu @ np.kron(B, B)).reshape(n, self.k, self.k)
            self.quad = 0.5 * (self.quad + self.quad.transpose(0, 2, 1))
            ns = len(h.ist)
            self.xu = np.einsum("nae,ek->nak", h.ghxu.reshape(n, ns, h.ob.n_exo), B)
        self._inv = {}
        self.nsolve = 0
        s = h.rb if self.regime else h.news
        self.M = s.R if self.regime else s.Mo
        self.nws = h.nws
        if self.regime:
            nb, N, T = h.nb, h.N, h.T
            self.rowsA = np.concatenate([b * N + np.arange(T) for b in range(nb)])          # rows of the wedge equations
            kk = len(s._cv)
            self.rows_cv = nb * N + N * np.arange(kk)                            # condition variables, current period
            self.Wcv0 = s._Wcv[:kk]                                              # (N k, nws), period-major: period 0

    def extend(self, C, mean):
        """Observables followed by ``C`` times the state variables' deviations from ``mean``."""
        ns = self.h.ov[self.h.ist]
        self.C, self.cmean, self.V0o = C, C @ mean, np.vstack([self.tr.eng.V0[self.obs], C @ self.tr.eng.V0[ns]])
        self.search = _ok.search(self)

    def pick(self, A):
        a = A[self.obs_dr]
        return a if self.C is None else np.concatenate([a, np.tensordot(self.C, A[self.h.ist], axes=1)])

    def offset(self, ix):
        a = self.o_pre[np.ix_(self.obs, ix)]
        return a if self.C is None else np.vstack([a, self.C @ self.o_pre[np.ix_(self.h.ov[self.h.ist], ix)] - self.cmean[:, None]])

    # ---- the particles of one period
    def prepare(self, X):
        h, tr = self.h, self.tr
        y1, y2, _y3, o, prev = tr._unpack(X)
        x1, x2 = y1[h.ist], y2[h.ist]
        N = X.shape[1]
        self.inputs = None                                                        # (of obc_kernel.Search.observe)
        self.y1c, self.o_pre, self.prev, self.x1 = h.ghx @ x1, h.ob.P @ o, prev, x1
        self.vc = h.ghx @ (x1 + x2)
        if h.order == 2:
            self.vc = self.vc + 0.5 * (h.ghxx_s @ (x1[h._iu] * x1[h._ju]) + h.ghs2[:, None])
        self.search = _ok.search(self) if "search" not in self.__dict__ else self.search
        self.L = None
        if self.search is None:
            self._slopes()

    def _slopes(self):
        """d(y1 + y2)/dz at z = 0 (n, k, N) for the particles of ``prepare``."""
        h, x1, N = self.h, self.x1, self.x1.shape[1]
        self.L = np.repeat(self.gB[:, :, None], N, axis=2)
        if h.order == 2:
            self.L = self.L + np.einsum("nak,aN->nkN", self.xu, x1, optimize=True)

    def smooth(self, ix, z, jac=True):
        """(y1 + y2, its derivative (n, k, R)) without the bound."""
        if self.L is None:
            self._slopes()
        v = self.vc[:, ix] + np.einsum("nkr,kr->nr", self.L[:, :, ix], z)
        D = self.L[:, :, ix]
        if self.h.order == 2:
            Qz = np.einsum("nij,jr->nir", self.quad, z)
            v = v + 0.5 * np.einsum("nir,ir->nr", Qz, z)
            D = D + Qz
        return v, D

    def base_obs(self, ix, z):
        """Observables without the bound: (h (p, R), J (R, p, k))."""
        v, D = self.smooth(ix, z)
        return self.pick(v) + self.offset(ix), self.pick(D).transpose(2, 0, 1)

    def _solve(self, ix, v, y1, U):
        """Wedges and flags; a batch that fails is split until the failing particles are found."""
        h = self.h
        R = ix.size
        if self.regime:
            return self._solve_regime(ix, v, y1, U)
        w, fl, ok = np.zeros((self.nws, R)), np.zeros(R, bool), np.ones(R, bool)
        todo = [np.arange(R)]
        self.nsolve += R
        z0 = np.zeros_like(y1)
        while todo:
            j = todo.pop()
            try:
                self.eng.unsettled = np.zeros(0, int)
                w[:, j], f = self.eng.solve(y1[:, j], (v - y1)[:, j] if h.order == 2 else z0[:, j], z0[:, j],
                                            self.o_pre[:, ix[j]], self.prev[:, ix[j]], U[:, j])
                fl[j] = f[:, 0]
                ok[j[self.eng.unsettled]] = False      # as in _solve_regime: no integer programme for the proposal
            except (OBCError, np.linalg.LinAlgError):
                if j.size == 1:
                    ok[j] = False
                else:
                    todo += [j[j.size // 2:], j[:j.size // 2]]
            finally:
                self.eng.unsettled = None
        return w, fl, ok

    def _solve_regime(self, ix, v, y1, U):
        """``Engine._solve_regime`` without its complete search: points that the batched guess-and-verify leaves open count as
        unsolved.  They can still be drawn, and are then solved by the true transition."""
        h, rb, N, T, nb, kk = self.h, self.h.rb, self.h.N, self.h.T, self.h.nb, len(self.h.rb._cv)
        R = ix.size
        self.nsolve += R
        x1 = y1[h.ist]
        a = self.G @ np.vstack([v] + ([x1[h._iu] * x1[h._ju]] if h.order == 2 else []) + [self.o_pre[:, ix]])
        a += h._c0all[:, None]
        A = a[:nb * N].reshape(nb, N, R)
        A[:, 0] += h._aCb @ self.prev[:, ix] + h._aJb @ U
        A += h._a0b[:, None, None]
        Yc = a[nb * N:(nb + kk) * N].reshape(kk, N, R).transpose(2, 1, 0)
        pa = A[:, :T].transpose(2, 0, 1).reshape(R, nb * T)
        W, ok = h._guess_verify_many(pa, Yc)
        ok = np.array(ok, bool)
        w = W.T.copy()
        w[:, ~ok] = 0.0          # no complete search here: slow, seldom successful, and only the proposal depends on it
        fl = (np.abs(w[np.arange(nb) * T]) > 1e-9 * np.maximum(1.0, np.abs(w).max(axis=0))).any(axis=0)
        return w, fl, ok

    def __call__(self, ix, z):
        """At particles ``ix`` with shocks ``z`` (k, R): observables (p, R), Jacobian (R, p, k), binding (R,), margin (R,)
        to the other side in the units of that side, its gradient (R, k), solved (R,)."""
        h, k, R = self.h, self.k, ix.size
        U = self.B @ z
        v, D = self.smooth(ix, z)
        y1 = self.y1c[:, ix] + self.gB @ z
        w, fl, ok = self._solve(ix, v, y1, U)
        obs = self.pick(v) + self.offset(ix) + self.V0o @ w
        J = self.pick(D).transpose(2, 0, 1).copy()
        # derivative of the solver's inputs: the map's columns are (y1 + y2, distinct x1 x1', o_pre)
        n = self.tr.n
        dz = D.reshape(n, k * R)
        G = self.G
        rr = self.rowsA if self.regime else slice(0, self.nws)
        cols = [dz]
        zz = [v]
        if h.order == 2:
            x1 = y1[h.ist]
            sb = self.sB
            dq = (sb[h._iu][:, :, None] * x1[h._ju][:, None, :] + x1[h._iu][:, None, :] * sb[h._ju][:, :, None])
            cols.append(dq.reshape(h._iu.size, k * R))
            zz.append(x1[h._iu] * x1[h._ju])
        dZ, m2 = np.vstack(cols), G.shape[1] - n
        dQ = (G[rr][:, :m2] @ dZ).reshape(-1, k, R)
        if self.regime:
            T = h.T
            dQ[np.arange(h.nb) * T] += (h._aJb @ self.B)[:, :, None]
        else:
            dQ[h._row0] += (h.aJ @ self.B)[:, :, None]
        dw = np.zeros((self.nws, k, R))
        act = w != 0
        some = np.flatnonzero(act.any(axis=0))
        if some.size:
            keys = np.packbits(act[:, some], axis=0).T
            uk, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
            inv = inv.ravel()
            for g in range(uk.shape[0]):
                c = some[inv == g]
                S = np.flatnonzero(act[:, some[first[g]]])
                key = uk[g].tobytes()
                Mi = self._inv.get(key)
                if Mi is None:
                    if len(self._inv) > 3000:
                        self._inv.clear()
                    try:
                        Mi = -np.linalg.inv(self.M[S[:, None], S])
                    except np.linalg.LinAlgError:
                        Mi = np.zeros((S.size, S.size))
                    self._inv[key] = Mi
                dw[S[:, None], :, c[None, :]] = np.einsum("ab,bkr->ark", Mi, dQ[S][:, :, c], optimize=True)
            J[some] += np.einsum("pw,wkr->rpk", self.V0o, dw[:, :, some], optimize=True)
        # margin to the bound in the current period
        if self.regime:
            Z = np.vstack(zz + [self.o_pre[:, ix]])
            cv = G[self.rows_cv] @ Z + h._c0all[self.rows_cv][:, None] + self.Wcv0 @ w
            dcv = (G[self.rows_cv][:, :m2] @ dZ).reshape(-1, k, R) + np.einsum("cw,wkr->ckr", self.Wcv0, dw, optimize=True)
            c, dc = self._condition(cv, fl)
            b = np.einsum("cr,ckr->rk", dc, dcv)
        else:
            r0 = int(h._row0[0])
            Z = np.vstack(zz + [self.o_pre[:, ix]])
            q0 = G[r0] @ Z + h._q0[r0] + h.aC[0] @ self.prev[:, ix] + h.aJ[0] @ U + self.M[r0] @ w
            db = dQ[r0] + np.einsum("w,wkr->kr", self.M[r0], dw)
            c = np.where(fl, w[0], q0)
            b = np.where(fl, dw[0], db).T
        return obs, J, fl, c, b, ok

    def _condition(self, cv, fl):
        """Signed distance (R,) to OccBin's relax (binding columns) or bind condition and its gradient (n_cv, R)."""
        ob, rb = self.h.ob, self.h.rb

        def dist(c):
            zl = np.tile(ob.ys, (c.shape[1], 1))
            zl[:, rb._cv] = c.T + ob.ys[rb._cv]
            ib, eb, ir, er = ob._cons[0](zl, ob.params, ob.ys)
            ib = np.broadcast_to(np.asarray(ib, bool), (c.shape[1],))
            eb = np.abs(np.broadcast_to(np.asarray(eb, float), (c.shape[1],)))
            nb = np.where(ib, -eb, eb)
            if ir is None:
                return np.where(fl, -nb, nb)
            ir = np.broadcast_to(np.asarray(ir, bool), (c.shape[1],))
            er = np.abs(np.broadcast_to(np.asarray(er, float), (c.shape[1],)))
            return np.where(fl, np.where(ir, -er, er), nb)
        d0 = dist(cv)
        g = np.empty_like(cv)
        for i in range(cv.shape[0]):
            e = np.zeros((cv.shape[0], 1))
            e[i] = 1e-6
            g[i] = (dist(cv + e) - dist(cv - e)) / 2e-6
        return d0, g


# ------------------------------------------------------------------------------------------------ the proposal
def _gauss(z, J, r, b, c):
    """Linearised problem at z: precision A, covariance S, gradient g, target mu, margin there and its sd."""
    A = np.einsum("rpi,rpj->rij", J, J) + np.eye(z.shape[0])
    S = np.linalg.inv(A)
    g = z.T - np.einsum("rpi,pr->ri", J, r)
    d = -np.einsum("rij,rj->ri", S, g)
    Sb = np.einsum("rij,rj->ri", S, b)
    s = np.sqrt(np.maximum((Sb * b).sum(axis=1), 1e-300))
    return A, S, g, d, Sb, s, c + (b * d).sum(axis=1)


def _sides(loc, y, Li, iterations, chunk=4000, N=None):
    """For every particle and side: (log evidence (N, 2) up to nothing, mean (N, 2, k), covariance (N, 2, k, k))."""
    k, p = loc.k, y.size
    if loc.search is not None:                                                    # compiled (_ckernels/obc.c), the same steps
        return loc.search(y, Li, iterations)
    logZ = np.full((N, 2), -np.inf)
    mean, cov = np.zeros((N, 2, k)), np.tile(np.eye(k), (N, 2, 1, 1))
    const = np.log(np.diag(Li)).sum() - 0.5 * p * _LOG2PI
    for a in range(0, N, chunk):
        ix = np.arange(a, min(N, a + chunk))
        R = ix.size

        def ev(j, z):
            h, J, fl, c, b, ok = loc(ix[j], z)
            r = Li @ (y[:, None] - h)
            J = np.einsum("pq,rqk->rpk", Li, J, optimize=True)
            phi = 0.5 * (r * r).sum(axis=0) + 0.5 * (z * z).sum(axis=0)
            phi[~(ok & np.isfinite(phi))] = np.inf
            return [phi, r, J, fl, c, b]
        # mode without the bound: no model solutions needed
        z0 = np.zeros((k, R))
        for _ in range(3 if loc.h.order == 2 else 1):
            h, J = loc.base_obs(ix, z0)
            J = np.einsum("pq,rqk->rpk", Li, J, optimize=True)
            r = Li @ (y[:, None] - h)
            z0 = z0 + _gauss(z0, J, r, np.zeros((R, k)), np.zeros(R))[3].T
        E0 = ev(np.arange(R), z0)
        bad = np.flatnonzero(~np.isfinite(E0[0]))                                 # no model solution there: start closer to zero shocks
        for frac in (0.5, 0.25, 0.0):
            if not bad.size:
                break
            zt = z0[:, bad] * frac
            Et = ev(bad, zt)
            fin = np.isfinite(Et[0])
            _put(z0, E0, bad[fin], zt[:, fin], Et, fin)
            bad = bad[~fin]
        best = E0[0].copy()                                                       # smallest objective seen
        for side in (0, 1):
            zc, E = z0.copy(), [np.array(e, copy=True) for e in E0]
            have = (E[3] == bool(side)) & np.isfinite(E[0])
            # start on this side: move across the bound, in the metric of the linearised problem
            todo = np.flatnonzero(~have & np.isfinite(E[0]))
            if todo.size:                                    # no mass there: squared distance to the bound under the prior
                nb = np.sqrt((E[5][todo] ** 2).sum(axis=1))
                dist = np.abs(E[4][todo]) / np.maximum(nb, 1e-300)
                todo = todo[0.5 * dist ** 2 < best[todo] + 20]
            for push in (0.1, 0.5, 2.0, 5.0):
                if not todo.size:
                    break
                _A, S, _g, _d, Sb, s, _c = _gauss(zc[:, todo], E[2][todo], E[1][:, todo], E[5][todo], E[4][todo])
                zt = zc[:, todo] - (Sb * ((E[4][todo] / s + push) / s)[:, None]).T
                bad = ~np.all(np.isfinite(zt), axis=0) | (np.abs(zt).max(axis=0) > 40)
                todo, zt = todo[~bad], zt[:, ~bad]
                if not todo.size:
                    break
                Et = ev(todo, zt)
                fin = np.isfinite(Et[0])
                _put(zc, E, todo[fin], zt[:, fin], Et, fin)
                hit = fin & (Et[3] == bool(side))
                have[todo[hit]] = True
                todo = todo[fin & ~hit]
            # constrained Gauss-Newton on this side
            act = np.flatnonzero(have)
            alpha = np.ones(R)
            conv = np.zeros(R, bool)
            for _ in range(iterations):
                if not act.size:
                    break
                A, S, g, d, Sb, s, cm = _gauss(zc[:, act], E[2][act], E[1][:, act], E[5][act], E[4][act])
                tgt = 0.02 * s
                d = d + Sb * (np.maximum(tgt - cm, 0.0) / (s * s))[:, None]
                len2 = np.einsum("ri,rij,rj->r", d, A, d)
                conv[act[len2 < 0.02]] = True
                go = (len2 >= 0.02) & (alpha[act] > 0.02)
                act, d = act[go], d[go]
                if not act.size:
                    break
                zt = zc[:, act] + (alpha[act][:, None] * d).T
                Et = ev(act, zt)
                acc = (Et[0] < E[0][act]) & (Et[3] == bool(side))
                _put(zc, E, act[acc], zt[:, acc], Et, acc)
                alpha[act] = np.where(acc, np.minimum(1.0, 2 * alpha[act]), alpha[act] * 0.35)
            hv = np.flatnonzero(have)
            if not hv.size:
                continue
            best[hv] = np.minimum(best[hv], E[0][hv])
            A, S, g, d, Sb, s, cm = _gauss(zc[:, hv], E[2][hv], E[1][:, hv], E[5][hv], E[4][hv])
            delta = cm / s
            lPhi = log_ndtr(delta)
            gain = 0.5 * np.einsum("ri,rij,rj->r", g, S, g)
            lz = -E[0][hv] + np.where(conv[hv], gain + lPhi, 0.0) + 0.5 * np.linalg.slogdet(S)[1]
            lam = np.exp(-0.5 * delta ** 2 - 0.5 * _LOG2PI - lPhi)
            mu = zc[:, hv].T + d + Sb * (lam / s)[:, None]
            shr = np.clip(lam * (lam + delta), 0.0, 0.999)
            C = S - (Sb[:, :, None] * Sb[:, None, :]) * (shr / (s * s))[:, None, None]
            un = ~conv[hv]                                                       # not converged: around the best point found
            mu[un] = zc[:, hv[un]].T
            C[un] = S[un]
            fin = np.isfinite(lz) & np.all(np.isfinite(mu), axis=1)
            t = ix[hv[fin]]
            logZ[t, side], mean[t, side], cov[t, side] = lz[fin] + const, mu[fin], C[fin]
    return logZ, mean, cov


def _put(zc, E, j, zt, Et, sel):
    zc[:, j] = zt
    E[0][j], E[1][:, j], E[2][j] = Et[0][sel], Et[1][:, sel], Et[2][sel]
    E[3][j], E[4][j], E[5][j] = Et[3][sel], Et[4][sel], Et[5][sel]


def _logsum(a):
    top = a.max()
    return float(top + np.log(np.exp(a - top).sum())) if np.isfinite(top) else -np.inf


def _systematic(p, u, N):
    c = np.cumsum(p)
    return np.minimum(np.searchsorted(c / c[-1], (u + np.arange(N)) / N, side="right"), p.size - 1)


def _draw(anc, comp, mean, cov, mix, scale, dof, eta, chi):
    """Shocks (k, N) from the mixture of the two sides and the shocks' own law, their log density and that of the mixture."""
    k, N = eta.shape
    C = cov[anc] * scale ** 2
    L = np.linalg.cholesky(C)
    m = mean[anc]
    z = eta.copy()
    q = np.flatnonzero(comp < 2)
    z[:, q] = (m[q, comp[q]] + np.einsum("rij,jr->ri", L[q, comp[q]], eta[:, q] / np.sqrt(chi[q]))).T
    lp = -0.5 * (z * z).sum(axis=0) - 0.5 * k * _LOG2PI
    lq = np.full((N, 3), -np.inf)
    ma = mix[anc]
    with np.errstate(divide="ignore"):
        lma = np.log(ma)
    lq[:, 2] = lma[:, 2] + lp
    for c in (0, 1):
        e = np.linalg.solve(L[:, c], (z.T - m[:, c])[:, :, None])[:, :, 0]
        e2 = (e * e).sum(axis=1)
        ld = np.log(np.diagonal(L[:, c], axis1=1, axis2=2)).sum(axis=1)
        if np.isfinite(dof):
            d = (gammaln(0.5 * (dof + k)) - gammaln(0.5 * dof) - 0.5 * k * np.log(dof * np.pi) - ld
                 - 0.5 * (dof + k) * np.log1p(e2 / dof))
        else:
            d = -0.5 * e2 - ld - 0.5 * k * _LOG2PI
        lq[:, c] = lma[:, c] + d
    mx = lq.max(axis=1)
    lqs = mx + np.log(np.exp(lq - mx[:, None]).sum(axis=1))
    return z, lp, lqs


def _choose(pi, mix, u0, u1):
    """Ancestors and components (0, 1: the sides of the bound, 2: the shocks' own law) of the N draws.  The component has uniforms of its
    own, an evenly spread sequence that starts at ``u1``.  With ``u1`` None one sweep over (particle, component) chooses both, as before
    25 December 2026: particles of equal weight are then all hit at the same place of their interval and take the same component, so that in a
    share ``defensive`` of such periods every draw ignores the data."""
    N = pi.size
    if u1 is None:
        pick = _systematic((pi[:, None] * mix).ravel(), u0, N)
        return pick // 3, pick % 3
    anc = _systematic(pi, u0, N)
    x, m = np.mod(u1 + np.arange(1, N + 1) * _GOLDEN, 1.0), mix[anc]
    comp = (x >= m[:, 0]).astype(np.int64) + (x >= m[:, 0] + m[:, 1])
    none = (comp == 2) & (m[:, 2] == 0)                                           # (defensive = 0: rounding of the sum)
    comp[none] = (m[none, 1] > 0).astype(np.int64)
    return anc, comp


_GOLDEN = 0.6180339887498949


class _StartDraws:
    """The normals of ``EngineTransition.initial`` moved to their distribution given the first observations (see ``_guided_start``)."""

    def __init__(self, draws, S0, S, W):
        self.N, self.draws, self.S0, self.S, self.W = draws.N, draws, S0, S, W

    def initial(self, dim):
        return self.draws.initial(dim) + self.S0.T @ self.W

    def burnin(self, t, n_exo):
        return self.draws.burnin(t, n_exo) + self.S[t].T @ self.W


def _start_rules(trans, r, cov, m):
    """First-order rules of the observables ``r`` (declaration order) in the first period with data, as functions of the variables of the
    period before (DR order, deviations from their mean ``m``) and of the shocks: ``[(c, Zy (p, n), Zu (p, n_exo), effect of the bound)]``.
    The first is the model without the bound; the k-th has the bound binding from this period on for k periods, where the model is linear
    too: the wedges of those periods solve q_S + M_SS w_S = 0 and the others are zero.  Several constraints: each of them alone, and every
    pair for the lengths ``_PAIRS``.  ``effect``: ``(a, Ay, Au)``, the bound's part of the
    rule.  ``cov``: covariance of the state variables (for the products of the states at order 2)."""
    h, n = trans.start_model(), trans.n
    inv = np.empty(n, int)
    inv[h.ov] = np.arange(n)
    ns = h.ist
    Fy = np.zeros((n, n))
    Fy[:, ns] = h.ghx
    c, Zy, Zu = m[inv[r]], Fy[inv[r]], h.ghu[inv[r]]
    out = [(c, Zy, Zu, (np.zeros(r.size), np.zeros_like(Zy), np.zeros_like(Zu)))]
    if not getattr(trans, "n_c", 0):                                              # a model without constraints
        return out
    G, const, row0, aC, aJ = _ok._inputs(h)
    regime = trans.eng.regime
    M, V0 = (h.rb.R if regime else h.news.Mo), trans.eng.V0[r]
    of = np.asarray(h.rb._jb) if regime else np.arange(trans.n_c)                 # the constraint of each block of wedges
    nb = of.size
    T = h.T if regime else h.nws // nb
    wedges = nb * T
    Gy = G[:wedges, :n]
    q0 = const[:wedges] + Gy @ m
    if h.order == 2:
        q0 = q0 + G[:wedges, n:G.shape[1] - n] @ cov[h._iu, h._ju]
    Qy, Qu = Gy @ Fy, Gy @ h.ghu
    q0[row0] += aC[:, h.ov] @ m
    Qy[row0] += aC[:, h.ov]
    Qu[row0] += aJ
    top = min(T, _SPELLS)
    spells = [{c: k} for c in range(trans.n_c) for k in range(1, top + 1)]
    spells += [{a: j, b: k} for a in range(trans.n_c) for b in range(a + 1, trans.n_c) for j in _PAIRS for k in _PAIRS if max(j, k) <= top]
    for spell in spells:
        S = np.concatenate([b * T + np.arange(spell[c]) for b, c in enumerate(of) if c in spell])
        try:
            K = -np.linalg.solve(M[S[:, None], S].T, V0[:, S].T).T                 # effect of the inputs on the observables
        except np.linalg.LinAlgError:
            continue
        e = K @ q0[S], K @ Qy[S], K @ Qu[S]
        if all(np.isfinite(x).all() for x in e):
            out.append((c + e[0], Zy + e[1], Zu + e[2], e))
    return out


#: longest spell at the bound and largest number of spells in the proposal of the start; components with a smaller share are left out
_SPELLS, _STARTS, _SMALL = 60, 8, 0.002
_PAIRS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)


def _start_models(trans, y, r, now, m, Ho, late, eps):
    """The linear models behind the start: ``(data, constant, effect of last period's variables, of the shocks, the bound's part of these
    three, noise, log prior share, M)``, one for each rule of ``_start_rules``.  ``late`` (``obc_ahead.Ahead.at`` of the first period with
    data): values of other series that arrive later join the data, as functions ``M`` of the period's variables (observed ones, states).
    They come with the two parts of psi: a second model for each rule leaves them out."""
    if late is None:
        for c, Zy, Zu, effect in _start_rules(trans, r, now, m):
            yield y, c, Zy, Zu, effect, Ho, 0.0, None
        return
    h, p, q = trans.start_model(), y.size, late["y"].size
    M, noise = np.zeros((p + q, p + h.ist.size)), np.zeros((p + q, p + q))
    M[:p, :p], M[p:, p:] = np.eye(p), late["C"]
    noise[:p, :p], noise[p:, p:] = Ho, late["V"]
    both = np.concatenate([y, late["y"] + late["C"] @ m[h.ist]])
    for c, Zy, Zu, effect in _start_rules(trans, np.concatenate([r, h.ov[h.ist]]), now, m):
        yield both, M @ c, M @ Zy, M @ Zu, tuple(M @ x for x in effect), noise, np.log1p(-eps), M
        if eps > 0:
            yield y, c[:p], Zy[:p], Zu[:p], tuple(x[:p] for x in effect), Ho, np.log(eps) + late["blind"], None


def _guided_start(trans, draws, Y, H, rows, defensive, ahead=None, Qs=None):
    """``(X, log weights, log of their sum)``: particles for the period before the sample, chosen with the first observations in view, or
    None (a burn-in with the bound, nothing observed, no state variables).

    The unconditional distribution of persistent states is many times wider than one period's shocks.  With several observed series hardly
    any draw from it is near the data, and the likelihood of the first period, a mean over those few, comes out far too low.

    ``EngineTransition.initial`` makes a particle from independent standard normals xi: the first-order states one or (order 2) ``burnin``
    periods earlier and the shocks since.  In a linear model of the first period with data, y = c + C xi + noise, noise ~ N(0, V).  So
    p(xi | y) is normal, and p(xi | y) / p(xi) = N(y; c + C xi, V) / N(y; c, C C' + V) by Bayes' rule: only the p predicted observables
    matter, however long xi is.  The model without the bound is one such model.  If the sample starts at the bound it points to the wrong
    states (the data show the rate at the bound, not the one that the rule asks for), so there is one linear model for each length of the
    spell in that period (``_start_rules``).  Their shares are the evidence of each, times a penalty where the solution at the
    model's best point is not the one with that spell.  A share ``defensive`` comes from p(xi) itself, and the weights are p(xi)
    over the density of the whole mixture (at most 1 / share): exact whatever the shares and the quality of the linear models.
    ``Qs``: the shocks' covariance matrix of every period of the sample, if they differ."""
    seen = np.flatnonzero(np.isfinite(Y).any(axis=0))
    if not hasattr(trans, "start_model") or trans.nburn_obc or not seen.size:
        return None
    h, n, N = trans.start_model(), trans.n, draws.N
    if not h.ist.size:
        return None
    gap = int(seen[0])                                                            # periods without data before the first observation
    o = np.flatnonzero(np.isfinite(Y[:, gap]))
    p, y, Ho = o.size, Y[o, gap], H[np.ix_(o, o)]
    root, first, F, G, scale = cov_root(h.Sigma), trans.first_periods(), h.ghxs, h.ghus, trans.initial_scale
    m, a0 = trans.start_mean()[h.ov], np.zeros(n)
    if getattr(trans, "shift", None) is not None:                                 # filter_initial_state
        a0[h.ist] = trans.shift[h.ov[h.ist]]
        if trans.shift2 is not None:
            a0[h.ist] += trans.shift2[h.ov[h.ist]]
    r = rows[o] - (trans.blocks - 1) * n
    gu = h.ghu @ root
    late = None if ahead is None else ahead.at.get(gap)                           # values of other series that arrive later
    # covariance of all variables in the period before the first data, and the part of it that later shocks add (periods without data)
    cov, added = scale ** 2 * (h.ghx @ trans.P0s @ h.ghx.T + gu @ gu.T), np.zeros((n, n))
    Q1, root1, SigS = h.Sigma, root, h.SigS                                       # of the first period with data
    if Qs is not None:
        Q1, root1 = Qs[gap], cov_root(Qs[gap])
        SigS = h.ghus @ Q1 @ h.ghus.T
    for t in range(gap):
        a0 = h.ghx @ a0[h.ist]
        g1 = gu if Qs is None else h.ghu @ cov_root(Qs[t])
        cov, added = (h.ghx @ x[np.ix_(h.ist, h.ist)] @ h.ghx.T + g1 @ g1.T for x in (cov, added))
    now = h.ghxs @ cov[np.ix_(h.ist, h.ist)] @ h.ghxs.T + SigS
    comps, X, U = [], [], []
    for yy, c, Zy, Zu, effect, noise, extra, M in _start_models(trans, y, r, now, m, Ho, late, 0.0 if late is None else ahead.eps):
        V = noise + (Zu @ root1) @ (Zu @ root1).T
        e, S = yy - c - Zy @ a0, Zy @ cov @ Zy.T + V
        g = np.linalg.solve(S, e)
        dy, u = a0 + cov @ (Zy.T @ g), Q1 @ (Zu.T @ g)                            # best point: last period's variables, shocks
        comps.append(dict(e=e, Zy=Zy, V=V + Zy @ added @ Zy.T, ev=-0.5 * (e @ g + np.linalg.slogdet(S)[1]) + extra,
                          bound=effect[0] + effect[1] @ dy + effect[2] @ u, noise=V, M=M))
        prev = np.empty(n)
        prev[h.ov] = m + dy
        X.append(np.concatenate([dy, m, np.zeros(n), prev] if trans.order == 2 else [dy, np.zeros(n), prev]))
        U.append(u)
    # is the bound's effect at the best point the one of this spell?
    if len(comps) > 1:
        kept, trans.max_failed = trans.max_failed, np.inf
        Xn, failed = trans.step(np.array(X).T, np.array(U).T)
        trans.max_failed = kept
        bound = Xn[-2 * n:-n]
    else:
        failed, bound = None, np.zeros((n, 1))
    ev = np.empty(len(comps))
    for i, k in enumerate(comps):
        d = (bound[r, i] if k["M"] is None else k["M"] @ bound[np.concatenate([r, h.ov[h.ist]]), i]) - k["bound"]
        ev[i] = k["ev"] - 0.5 * d @ np.linalg.solve(k["noise"], d) if failed is None or not failed[i] else -np.inf
    if not np.isfinite(ev).any():
        ev[0] = 0.0
    share = np.exp(np.where(np.isfinite(ev), ev, -np.inf) - ev[np.isfinite(ev)].max())
    share /= share.sum()
    keep = np.sort(np.argsort(-share, kind="stable")[:_STARTS])
    keep = keep[share[keep] > _SMALL]
    comps, share = [comps[i] for i in keep], share[keep] / share[keep].sum()
    K = len(comps)
    # C xi of every component, whitened (V = 1), period by period: S0 for the states at the beginning, S[t] for the shocks of period t
    at = np.concatenate([[0], np.cumsum([k["e"].size for k in comps])])
    D, S, e = np.empty((at[-1], n)), [None] * first, [None] * K
    for i, k in enumerate(comps):
        Li = np.linalg.inv(np.linalg.cholesky(k["V"]))
        D[at[i]:at[i + 1]], e[i] = scale * (Li @ k["Zy"]), Li @ k["e"]
    for _ in range(gap):
        D = _back(D, h.ghx, h.ist, n)
    S[first - 1] = D @ gu
    D = D @ h.ghx
    for t in range(first - 2, -1, -1):
        S[t] = D @ (G @ root)
        D = D @ F
    S0 = D @ cov_root(trans.P0s)
    cross = S0 @ S0.T + sum(s @ s.T for s in S)
    fit = S0 @ draws.initial(S0.shape[1])
    for t in range(first):
        fit += S[t] @ draws.burnin(t, gu.shape[1])
    # which particle comes from which component: fixed numbers, the unconditional distribution first
    own = min(max(int(round(defensive * N)), 1), N - 1)
    ends = own + np.concatenate([[0], np.round(np.cumsum(share) * (N - own)).astype(int)])
    ends[-1] = N
    W = np.zeros((at[-1], N))
    half = []                                                                     # log normalising constants of the density ratios
    for i in range(K):
        a, j = slice(at[i], at[i + 1]), slice(ends[i], ends[i + 1])
        lam, E = np.linalg.eigh(cross[a, a])
        lam = np.maximum(lam, 0.0)
        q = 1.0 / np.sqrt(1.0 + lam)
        # z -> m + (I + S'S)^(-1/2) z = z + S'W, with S of low rank
        W[a, j] = (E * (-q / (1.0 + 1.0 / q))) @ (E.T @ fit[a, j]) + ((E / (1.0 + lam)) @ (E.T @ e[i]))[:, None]
        g = E.T @ e[i]
        half.append(0.5 * (np.log1p(lam).sum() + (g * g / (1.0 + lam)).sum()))
    X = trans.initial(_StartDraws(draws, S0, S, W))
    fit += cross @ W                                                              # C xi of the particles drawn
    mix = np.full((K + 1, N), np.log(own / N))
    for i in range(K):
        res = e[i][:, None] - fit[at[i]:at[i + 1]]
        count = ends[i + 1] - ends[i]
        mix[i + 1] = (np.log(count / N) if count else -np.inf) + half[i] - 0.5 * (res * res).sum(axis=0)
    top = mix.max(axis=0)
    lw = -(top + np.log(np.exp(mix - top).sum(axis=0))) - np.log(N)
    top = lw.max()
    total = float(top + np.log(np.exp(lw - top).sum()))
    return X, lw - total, total


def _back(D, ghx, ist, n):
    out = np.zeros((D.shape[0], n))
    out[:, ist] = D @ ghx
    return out


def _period_draws(seed, t, k, N, dof):
    """The random numbers of period ``t``: the same at every parameter vector, so kept for the next evaluation."""
    key = (seed, t, k, N, dof)
    got = _DRAWS.get(key)
    if got is None:
        if len(_DRAWS) * (k + 1) * N * 8 > 64e6:                                  # bytes
            _DRAWS.clear()
        rng = np.random.default_rng(np.random.SeedSequence([seed, 7, t]))
        got = _DRAWS[key] = (rng.random(), rng.standard_normal((k, N)), rng.chisquare(dof, N) / dof if np.isfinite(dof) else np.ones(N),
                             rng.random())
    return got


_DRAWS = {}


def regime_particle_filter(trans, Y, H, Sigma_e, particles=1000, seed=0, *, presample=0, obs_rows=None, defensive=0.05,
                           blind=0.05, dof=8.0, scale=1.1, iterations=10, initial_settings=None, chunk=4000, check=True, guided_start=True,
                           one_sweep=False, look_ahead=True, periods=True, Qs=None):
    """The filter of the module's docstring.  ``Y`` (p, T) in deviations, NaN = missing; ``H`` must be positive definite on
    the observed rows.  ``defensive``: share of draws from the shock distribution; ``blind``: share of ancestors chosen without
    looking at the observation; ``dof``, ``scale``: tails and width of the Student components (``dof=np.inf``: Gaussian).
    ``guided_start``: see ``_guided_start``; ``one_sweep``: see ``_choose`` (with ``guided_start=False, one_sweep=True`` the results are
    those from before 25 December 2026, for comparisons).

    ``look_ahead`` (with ``guided_start``): while a series is missing that returns later, its next value guides the particles
    (``obc_ahead.Ahead``).  The filter then runs on a changed model: the shocks' law times psi_t(x_t) / E[...], the weights divided by the
    same, with the same likelihood at the end of the window (twisted particle filter).  Inside the window its particles know later data.
    What a period's output needs, log p(y_t | y_1..t-1), filtered means, therefore comes from a second run without psi through the window,
    from the same particles; the period in which the window ends gets the rest, so that the sum is the better estimate.  ``periods=False``
    skips the second run where the total does not need it: within a window ``lik``, ``filtered`` and ``binding_share`` are then NaN.

    ``Qs``: the shocks' covariance matrix of every period (heteroskedastic_filter).  The shocks are drawn and weighted with that of their
    period, which also enters the search, the start and the look-ahead; ``Sigma_e`` is then that of the time before the sample."""
    Y = np.atleast_2d(np.asarray(Y, float))
    p, T = Y.shape
    H = np.asarray(H, float)
    rows = np.asarray(trans.obs_rows if obs_rows is None else obs_rows, int)
    N = int(particles)
    root = np.linalg.cholesky(np.asarray(Sigma_e, float)) if np.count_nonzero(np.asarray(Sigma_e) - np.diag(np.diag(Sigma_e))) \
        else np.diag(np.sqrt(np.diag(Sigma_e)))
    B = _shock_basis(root)
    basis = [(0, B)] * T
    if Qs is not None:                                                            # the same number of columns in every period, zeros at the end
        made = {}
        for Q in Qs:
            made.setdefault(id(Q), (len(made), _shock_basis(cov_root(Q))))
        k = max(b.shape[1] for _, b in made.values())
        made = {i: (j, np.hstack([b, np.zeros((b.shape[0], k - b.shape[1]))])) for i, (j, b) in made.items()}
        basis = [made[id(Q)] for Q in Qs]
    k = basis[0][1].shape[1] if T else B.shape[1]
    locs = {}
    s = dict(_EN_DEFAULTS, members=N, draws="random", moment_matching=False, seed=seed, **(initial_settings or {}))
    draws = Draws(s)
    ahead = Ahead(trans, Y, H, rows, Qs=Qs) if look_ahead and guided_start else None

    def begin(psi):
        """(particles, normalised log weights, log of the sum that they had: it belongs to the likelihood of the first period with data)"""
        start = _guided_start(trans, draws, Y, H, rows, defensive, psi, Qs) if guided_start else None
        X, lW, log_start = start or (trans.initial(draws), np.full(N, -np.log(N)), 0.0)
        if psi is not None:
            lW = lW + psi.log_psi(-1, X)
            total = _logsum(lW)
            lW, log_start = lW - total, log_start + total
        return X, lW, log_start

    def result():
        return ParticleResult(0.0, np.zeros(T), np.empty((T, trans.dim)), np.empty(T), np.zeros(T), unguided=np.zeros(T), shock_size=np.zeros(T))

    def run(res, first, last, X, lW, log_start, psi=None):
        """Periods ``first`` to ``last - 1`` from the particles ``X``: the state after them, or None (all weights zero).  With ``psi`` the
        weights contain psi, and only the sum of ``res.lik`` over the window is a likelihood."""
        before = 0.0 if psi is None else psi.log_psi(first - 1, X)                # log psi of the period before
        for t in range(first, last):
            which, B = basis[t]
            o = np.flatnonzero(np.isfinite(Y[:, t]))
            u0, eta, chi, u1 = _period_draws(seed, t, k, N, dof)
            later = None if psi is None or t < psi.gap else psi.at.get(t)          # (before the first data nothing is resampled)
            if not o.size and later is None:
                z = eta
                X, failed = trans.step(X, B @ eta)
                lw = lW - before
            else:
                Li = np.linalg.inv(np.linalg.cholesky(H[np.ix_(o, o)]))
                key = (which, *o) if later is None else (which, "ahead", *o)
                loc = locs.get(key)
                if loc is None:
                    loc = locs[key] = _Local(trans, rows[o], B)
                if later is None:
                    target, whiten = Y[o, t], Li
                else:                                                             # psi's values are further observations of this period
                    loc.extend(later["D"], psi.mean)
                    target, whiten = np.concatenate([Y[o, t], later["e"]]), np.eye(o.size + later["e"].size)
                    whiten[:o.size, :o.size] = Li
                loc.prepare(X)
                logZ, mean, cov = _sides(loc, target, whiten, iterations, chunk, N)
                lev = np.logaddexp(logZ[:, 0], logZ[:, 1])
                none = ~np.isfinite(lev)
                ps = np.exp(logZ - np.where(none, 0.0, lev)[:, None])             # (N, 2)
                ps[none] = 0.0
                mix = np.column_stack([ps * (1 - defensive), np.full(N, defensive)])
                mix[none] = (0.0, 0.0, 1.0)
                W = np.exp(lW)
                res.unguided[t] = W[none].sum()
                a1 = lW - before + lev
                top = a1.max()
                if np.isfinite(top):
                    weight = np.exp(a1 - top)
                    pi = (1 - blind) * weight / weight.sum() + blind * W
                else:
                    pi = W.copy()
                anc, comp = _choose(pi, mix, u0, None if one_sweep else u1)
                got = _ok.draw(anc, comp, mean, cov, mix, scale, dof, eta, chi)
                if got is None:
                    z, lp, lqs = _draw(anc, comp, mean, cov, mix, scale, dof, eta, chi)
                else:
                    z, lp, lqs = got
                X, failed = trans.step(X[:, anc], B @ z)
                e = Li @ (Y[o, t][:, None] - X[rows[o]])
                ly = -0.5 * (e * e).sum(axis=0) - 0.5 * o.size * _LOG2PI + np.log(np.diag(Li)).sum()
                lw = lW[anc] - np.log(pi[anc]) + ly + lp - lqs - np.log(N)
                if np.ndim(before):
                    lw = lw - before[anc]
            if psi is not None:
                before = psi.log_psi(t, X)
                lw = lw + before
            lw[~np.isfinite(lw)] = -np.inf
            if failed is not None and failed.any():
                lw[failed] = -np.inf
                res.failed_members += int(failed.sum())
                res.failed_periods.append((t + 1, int(failed.sum())))
            mx = lw.max()
            if not np.isfinite(mx):
                res.log_likelihood, res.lik[t] = -np.inf, -np.inf
                return None
            tot = mx + np.log(np.exp(lw - mx).sum())
            if psi is not None or o.size or np.any(lw == -np.inf):
                res.lik[t] = tot
            if o.size:
                res.lik[t] += log_start
                log_start = 0.0
            lW = lw - tot
            w = np.exp(lW)
            res.shock_size[t] = float((z * z).sum(axis=0) @ w) / k
            res.filtered[t] = X @ w
            res.ess[t] = 1.0 / (w @ w)
            res.binding_share[t] = float(w @ trans.binding[:, 0])
            if not np.isfinite(X.sum()):
                X = np.where(np.isfinite(X), X, 0.0)
        return X, lW, log_start

    res, t = result(), 0
    windows = ahead.windows if ahead is not None else []
    state = None
    if not windows or windows[0][0] > 0:
        state = begin(None)
        draws._cache.clear()
    trans.max_failed = N
    for a, b in windows + [(T, T)]:
        if t < a:
            state = run(res, t, a, *state)
            if state is None:
                return res
        if a == T:
            break
        led, plain = result(), None
        if periods or a < presample <= b:
            plain = result()
            run(plain, a, b, *(begin(None) if state is None else state))
        state = run(led, a, b + 1, *(begin(ahead) if state is None else state), ahead)
        draws._cache.clear()
        for name in ("lik", "filtered", "ess", "binding_share", "unguided", "shock_size"):
            getattr(res, name)[a:b + 1] = getattr(led, name)[a:b + 1]
        res.failed_members += led.failed_members
        res.failed_periods += led.failed_periods
        if state is None:
            res.log_likelihood = -np.inf
            return res
        total = led.lik[a:b + 1].sum()
        if plain is not None and np.isfinite(plain.lik[a:b]).all():
            for name in ("lik", "filtered", "binding_share"):
                getattr(res, name)[a:b] = getattr(plain, name)[a:b]
            res.lik[b] = total - plain.lik[a:b].sum()
        elif a < presample <= b:                                                  # no particle fits the presample
            res.log_likelihood = res.lik[b] = -np.inf
            return res
        else:                                                                     # (NaN below: the sums need the total)
            res.lik[a:b], res.lik[b] = 0.0, total
            res.lumped.append((a, b))
        t = b + 1
    res.log_likelihood = float(res.lik[presample:].sum())
    res.solves = sum(v.nsolve for v in locs.values()) / (N * max(T, 1)) + 1
    if check:
        _warn(res)
        res.hide()
    return res


def lost_from(res):
    """First period (from 1) of a stretch in which the filter seems to have lost the state, or None: over ``_LOST[0]`` periods the
    standardised shocks it needs are on average more than ``_LOST[1]`` times their variance (docs/OBC_PARTICLE.md)."""
    n, limit = _LOST
    c = np.concatenate([[0.0], np.cumsum(res.shock_size)])
    if c.size <= n:
        return None
    bad = np.flatnonzero((c[n:] - c[:-n]) / n > limit)
    return int(bad[0]) + 1 if bad.size else None


def _warn(res):
    if res.unguided.max(initial=0.0) > 0.5:
        warnings.warn("particle filter: in some periods the search found no solution near the data for more than half of the "
                      "particles, so the likelihood is unreliable at these parameters (see the result's `unguided` and `ess`)",
                      RuntimeWarning, stacklevel=3)
    if lost_from(res) is not None:
        warnings.warn("particle filter: over a stretch of periods the filter needs shocks far larger than the model's. Either the "
                      "parameters fit the data very badly or the filter has lost the state, and then the likelihood is far too low: "
                      "try another obc_pf_seed, more obc_pf_particles or obc_pf_filters = 4 (see the result's `shock_size`)",
                      RuntimeWarning, stacklevel=3)


def filter_seeds(seed, filters):
    """The seeds of the independent filters: the first is ``seed`` itself."""
    return [int(seed) + 1_000_003 * m for m in range(filters)]


def average_filters(results, presample=0):
    """One :class:`ParticleResult` from independent filters of the same data: the MEAN of their likelihoods, which is unbiased like
    each of them.  The density of period t is the ratio of the mean likelihoods up to t and up to t - 1; filtered values are
    weighted by the likelihoods up to t, so a filter that has lost the state no longer counts.  None = a filter without a value."""
    ok = [r for r in results if r is not None]
    M, T = len(results), ok[0].lik.size
    cum = np.cumsum([r.lik for r in ok], axis=1)                                  # (M, T), -inf after a filter has died
    top = cum.max(axis=0)
    W = np.exp(np.where(np.isfinite(top), cum - np.where(np.isfinite(top), top, 0.0), -np.inf))
    total = top + np.log(np.maximum(W.sum(axis=0), 1e-300)) - np.log(M)
    lik = np.diff(total, prepend=0.0) if np.isfinite(total[-1]) else np.full(T, -np.inf)
    W /= np.maximum(W.sum(axis=0), 1e-300)

    def mean(name):
        v = np.array([getattr(r, name) for r in ok])
        return np.einsum("mt,mt...->t...", W, np.where(np.isfinite(v), v, 0.0))
    with np.errstate(divide="ignore"):
        ess = 1.0 / np.sum(W ** 2 / np.array([np.where(r.ess > 0, r.ess, np.inf) for r in ok]), axis=0)
    out = ParticleResult(float(lik[presample:].sum()) if np.isfinite(total[-1]) else -np.inf, lik, mean("filtered"), ess,
                         mean("binding_share"), sum(r.failed_members for r in ok), unguided=mean("unguided"),
                         shock_size=mean("shock_size"), solves=sum(r.solves for r in ok))
    worst = {}
    for r in ok:
        for t, n in r.failed_periods:
            worst[t] = max(worst.get(t, 0), n)
    out.failed_periods = sorted(worst.items())
    out.filters = np.array([-np.inf if r is None else r.log_likelihood for r in results])
    return out


# ------------------------------------------------------------------------------------------------ estimation
def run(est, theta, periods=True):
    """The filter at ``theta`` for ``OccbinEstimation(obc_filter='particle')``: a :class:`ParticleResult` with ``LIK`` (minus
    the log likelihood after the presample), ``lik`` (minus the log density per period), ``transition``, ``occbin``, ``data``.
    ``periods=False``: only ``LIK`` is needed (see ``regime_particle_filter``)."""
    from .enkf_estimation import occbin_problem, shock_path
    from .estimation import EstimationError, _Rejected
    s = est.pf_options
    trans, Y, H, Q, ob = occbin_problem(est, theta)
    seen = np.isfinite(Y).any(axis=1)
    try:
        np.linalg.cholesky(H[np.ix_(seen, seen)])
    except np.linalg.LinAlgError:
        raise EstimationError("obc_filter='particle' needs measurement error on every observed series (a positive definite "
                              "covariance matrix); obc_filter='enkf' does not") from None
    limit, Qs = int(np.floor(s["max_failures"] * s["particles"] + 1e-9)), shock_path(est, Q)
    M, results, failure = s["filters"], [], None
    for seed in filter_seeds(s["seed"], M):
        try:
            r = regime_particle_filter(trans, Y, H, Q, s["particles"], seed, obs_rows=trans.obs_rows_of(est._obs_decl),
                                       presample=int(est.options["presample"]), defensive=s["defensive"], blind=s["blind"],
                                       dof=s["dof"], scale=s["scale"], iterations=s["iterations"], check=False,
                                       guided_start=s["guided_start"], look_ahead=s["look_ahead"], periods=periods, Qs=Qs)
        except OBCError as exc:
            raise _Rejected(f"news solver: {exc}", 320, 0.1) from None
        worst = max(r.failed_periods, key=lambda a: a[1], default=(0, 0))
        if not np.isfinite(r.log_likelihood) or worst[1] > limit:
            failure, r = (worst, worst[1] > limit), None
        results.append(r)
    if all(r is None for r in results):                       # a filter without a value counts as likelihood zero in the mean
        worst, many = failure
        est.last_failure = dict(period=worst[0], primary="solve_failure", advice=f"{worst[1]} draws without a solution")
        raise _Rejected(f"particle filter: period {worst[0]}: {worst[1]} of {s['particles']} draws have no solution "
                        f"(obc_pf_max_failures = {s['max_failures']:g})" if many else
                        "particle filter: the likelihood is zero", 320, 0.1)
    declined = trans.__dict__.get("declined", "")
    route = "Python: " + declined if declined else "compiled"
    if M == 1:
        res = results[0]
    else:
        res = average_filters(results, int(est.options["presample"]))
        res.lumped = sorted({w for r in results if r is not None for w in r.lumped})
    _warn(res)
    res.hide()
    res.LIK, res.lik = -res.log_likelihood, -res.lik
    res.transition, res.occbin, res.data, res.route = trans, ob, Y, route
    return res
