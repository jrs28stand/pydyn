"""DynareOBC's averaged and median impulse responses and its simulated moments, behind the OccBin interface.

Ported from Tom Holden's DynareOBC (``Core/OBCSimulation/FastIRFs.m``, ``SlowIRFs.m``, ``ExpectedReturn.m``,
``Core/Display/DispMoments.m``).  The design, the exact definitions and the checks against DynareOBC are in
docs/OBC_IRFS_MOMENTS.md.

``obc_irf`` (``Occbin.irf_occbin``, or ``options_.occbin.obc_irf`` in a mod file):

``'occbin'`` (default)  Dynare's definition, unchanged (not handled here).
``'fast'``    DynareOBC's default: the expected path after the shock from the mean state, with the news shocks solved
              once (by cubature if ``obc_cubature``).
``'mean'``    DynareOBC's ``SlowIRFs``: the mean over replications of (simulation with the shock - without), same
              future shocks, from the state reached after a burn-in.
``'median'``  DynareOBC's ``MedianIRFs``: the same with the median.
"""
from __future__ import annotations

import functools
import inspect
import warnings

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from . import obc_options as _op
from . import reflapack as _rl
from .obc import OBCError, _wedge_path, solve_active_set_batch, text_only
from .obc_ho import HigherOrderNews

#: values of ``obc_irf``
IRF_METHODS = ("occbin", "fast", "mean", "median")
#: DynareOBC's defaults (SetDefaultOptions.m): Replications, SimulationDrop, IRFPeriods.  Its ShockScale is 1 - eps.
DEFAULT_REPLICATIONS, DEFAULT_DROP, DEFAULT_PERIODS, DEFAULT_AR = 50, 100, 40, 5


# ------------------------------------------------------------------------------------------------------ engine
class _Postponed:
    """The error of a point without a solution, worked out when somebody reads it."""

    def __init__(self, h, a, Y, A):
        self.h, self.given = h, (np.array(a), np.array(Y), np.array(A))

    def error(self):
        try:
            self.h.solve_inputs(*self.given)
        except (OBCError, np.linalg.LinAlgError) as err:
            if isinstance(err, OBCError):
                self.h.annotate_horizon(err)
            return str(err)
        raise AssertionError("a point given up as without a solution has one")            # (cannot happen: HigherOrderRegime.hopeless)


class Engine:
    """Many independent simulations (or expected paths) of the news-shock method side by side, on the precomputed maps of
    ``HigherOrderNews`` / ``HigherOrderRegime`` (orders 1 to 3, LCP or regime formulation, with or without cubature).

    The state of a column is ``(y1, y2, y3, o, prev)``: the pruned components (DR order; ``y3`` includes DynareOBC's
    ``first_sigma_2``), the cumulative effect of past news shocks and last period's total (declaration order, deviations from the deterministic steady state)."""

    def __init__(self, h: HigherOrderNews):
        self.h = h
        self.regime = h.news is None
        self.solver = h.rb if self.regime else h.news
        self.n, self.n_c, self.T, self.N, self.nws = h.n, h.n_c, h.T, h.N, h.nws
        self.nx = h.ob.n_exo
        self.V0 = self.solver._V0
        ns = len(h.ist)
        # DynareOBC's ``Mean_z``: the unconditional mean of the pruned state (zero at order 1; the third-order component
        # and E[x2 x1'], E[x1 x1 x1] are odd in the Gaussian shocks, so zero too) and, from order 2, the
        # unconditional variance of the first-order states, which the fast IRFs add to the shock's outer product.
        self.V = np.zeros((ns, ns))
        self.m2 = np.zeros(self.n)
        self.m2s = np.zeros(ns)
        if h.order >= 2:
            F = h.ghxs
            if ns:
                if np.abs(np.linalg.eigvals(F)).max() >= 1 - 1e-8:
                    raise ValueError("obc_irf / obc_moments at order 2 or 3 need a stationary model: the mean of the pruned "
                                     "state (DynareOBC's starting point) does not exist with a unit root")
                self.V = solve_discrete_lyapunov(F, h.SigS)
                m2s = np.linalg.solve(np.eye(ns) - F, 0.5 * (h.ghxx[h.ist] @ self.V.ravel()) + h.c2[h.ist])
            else:
                m2s = np.zeros(0)
            self.m2s = m2s
            self.m2 = h.ghx @ m2s + 0.5 * (h.ghxx @ self.V.ravel()) + h.c2           # DR order
        self.mean = np.empty(self.n)                                                  # declaration order, deviations
        self.mean[h.ov] = self.m2
        self.reset_counts()

    def reset_counts(self):
        self.counts = dict(solves=0, relevant=0, dropped=0, a=0, b=0, c=0)

    def mean_state(self, R):
        """DynareOBC's initial state (``SimulateModel`` without one): the mean of the pruned state, no past news shocks."""
        y1, y2 = np.zeros((self.n, R)), np.repeat(self.m2[:, None], R, axis=1)
        return y1, y2, np.zeros((self.n, R)), np.zeros((self.n, R)), np.repeat(self.mean[:, None], R, axis=1)

    # ------------------------------------------------------------------------------------------- news shocks
    def solve(self, y1, y2, y3, o_pre, prev, U, moments=None):
        """News shocks of R columns: (wedges (nws, R), binding in the current period (R, n_c)).  ``moments``: the expected
        ``(W = E x1 x1' (ns, ns, R), Z = E x2 x1' (ns, ns, R), T = E x1 x1 x1 (ns, ns, ns, R))``; Z and T are used at
        order 3 only (default: the products of the realised state components).  ``y1[ist]`` is the expectation of x1."""
        h, R = self.h, y1.shape[1]
        n = self.n
        z = np.empty((h._nz, R))
        if h.order == 1:
            z[:n] = y1
        else:
            z[:n] = y1 + y2 if h.order == 2 else y1 + y2 + y3
            x1 = y1[h.ist]
            W, Z, T = moments or (None, None, None)
            p = n
            if h.order == 3:
                ns = x1.shape[0]
                z[p:p + ns] = x1
                p += ns
            i2 = h._iu.size
            z[p:p + i2] = x1[h._iu] * x1[h._ju] if W is None else W[h._iu, h._ju]
            if h.order == 3:
                p += i2
                x2 = y2[h.ist]
                z[p:p + ns * ns] = (x2[:, None, :] * x1[None, :, :] if Z is None else Z).reshape(ns * ns, R)
                p += ns * ns
                a, b, c = h._i3
                z[p:p + a.size] = x1[a] * x1[b] * x1[c] if T is None else T[a, b, c]
        z[-n:] = o_pre
        w = np.zeros((self.nws, R))
        regimes = None
        cub = h.cubature and h.R.shape[1] > 0
        try:
            if self.regime:
                w, regimes = self._solve_regime(z, prev, U, cub)
            else:
                if _rl.regroup():                                  # without the columns of the map that are exactly zero
                    if "_Gz_used" not in h.__dict__:
                        h._Gz_used = np.flatnonzero((h._Gz != 0).any(axis=0))
                        h._Gz_part = np.ascontiguousarray(h._Gz[:, h._Gz_used])
                    Q = h._Gz_part @ z[h._Gz_used]
                    Q += h._q0[:, None]
                else:
                    Q = h._Gz @ z + h._q0[:, None]
                Q[h._row0] += h.aC @ prev + h.aJ @ U
                if cub:
                    for r in range(R):
                        w[:, r] = h.news_shocks(Q[:, r])
                        self._count_cubature()
                else:
                    w = self._solve_lcp(Q)
        except OBCError as err:
            h.annotate_horizon(err)
            raise
        self.counts["solves"] += R
        flags = np.zeros((R, self.n_c), bool)
        if regimes is not None:
            flags = regimes
        elif w.any():
            tol = 1e-9 * np.maximum(1.0, np.abs(w).max(axis=0))
            cons = [j for j, _ in self.solver.cols] if self.regime else range(self.n_c)
            for b, j in enumerate(cons):
                flags[:, j] |= w[b * self.T] > tol
        return w, flags

    #: None, or (while obc_pf's search runs) the columns the active-set solver left open: the integer programme is then skipped
    unsettled = None

    #: None, or (inside ``enkf._Batched.step``) the errors of the columns without a solution by column, instead of raising the first one;
    #: ``failure_limit``: raise when there are more
    failures = None
    failure_limit = np.inf

    def _failure(self, column, err):
        if self.failures is not None:
            self.failures[int(column)] = text_only(err)
            if len(self.failures) <= self.failure_limit:
                return
        try:
            raise err
        finally:
            del err                                               # (its frames hold this one: a cycle otherwise)

    def _solve_lcp(self, Q):
        h, nb = self.h, self.h.news
        w = np.zeros((self.nws, Q.shape[1]))
        need = np.flatnonzero(~np.all(Q >= -1e-8 * np.maximum(1.0, np.abs(Q).max(axis=0)), axis=0))
        if need.size:
            Y, ok = solve_active_set_batch(nb.Mo, Q[:, need], self.nws, scale=nb._mscale, cache=h._fac_cache)
            w[:, need[ok]] = Y[:, ok]
            if self.unsettled is not None:                        # the particle filter's search: mark, don't search further
                self.unsettled = need[~ok]
                return w
            for c in need[~ok]:
                try:
                    w[:, c] = h._solve(Q[:, c])                   # the integer programme, or the error
                except OBCError as err:
                    self._failure(c, err)
        return w

    def _solve_regime(self, z, prev, U, cub):
        h, rb = self.h, self.h.rb
        N, T, nb, k, R = self.N, self.T, h.nb, len(rb._cv), z.shape[1]
        if _rl.regroup() and not cub:                             # without the columns that are exactly zero and the rows of the cubature
            if "_Gall_used" not in h.__dict__:
                h._Gall_used = np.flatnonzero((h._Gall != 0).any(axis=0))
                h._Gall_part = np.ascontiguousarray(h._Gall[:(nb + k) * N, h._Gall_used])
            v = h._Gall_part @ z[h._Gall_used]
            v += h._c0all[:(nb + k) * N, None]
        else:
            v = h._Gall @ z + h._c0all[:, None]
        A = v[:nb * N].reshape(nb, N, R).copy()
        A[:, 0] += h._aCb @ prev + h._aJb @ U
        A += h._a0b[:, None, None]
        Y = v[nb * N:(nb + k) * N].reshape(k, N, R).transpose(2, 1, 0)        # (R, N, k)
        pa = A[:, :T].transpose(2, 0, 1).reshape(R, nb * T)
        regimes = np.zeros((R, self.n_c), bool)
        if cub:
            w = np.zeros((self.nws, R))
            for r in range(R):
                h._last = (v[:, r], prev[:, r], U[:, r])
                w[:, r] = h.news_wedges(pa[r], Y[r], A[:, :, r])[0]
                self._count_cubature()
                if w[:, r].any():
                    tol = 1e-9 * max(1.0, float(np.abs(w[:, r]).max()))
                    for b, (j, _) in enumerate(rb.cols):
                        regimes[r, j] |= bool(w[b * T, r] > tol or w[b * T, r] < -tol)
            return w, regimes
        W, ok = h._guess_verify_many(pa, Y)
        w = W.T.copy()
        if w.any():                                               # the regime of the current period at the solution: a non-zero wedge there
            tol = 1e-9 * np.maximum(1.0, np.abs(w).max(axis=0))
            for b, (j, _) in enumerate(rb.cols):
                regimes[:, j] |= np.abs(w[b * T]) > tol
        beyond = h._beyond
        for r in np.flatnonzero(~ok):
            regimes[r] = False
            if self.failures is not None and beyond is not None and len(self.failures) < self.failure_limit and h.hopeless(pa[r], A[:, :, r], beyond[r]):
                self.failures[int(r)] = _Postponed(h, pa[r], Y[r], A[:, :, r])
                continue
            try:
                zr, wr, _info = h.solve_inputs(pa[r], Y[r], A[:, :, r])
            except OBCError as err:
                self._failure(r, err)
                continue
            w[:, r] = wr
            regimes[r] = zr[0]
        return w, regimes

    def _count_cubature(self):
        h, c = self.h, self.counts
        c["relevant"] += h._relevant_last
        c["dropped"] += h._dropped_last
        for k in "abc":
            c[k] += h._dropped_cls[k]

    def check_drops(self):
        """The whole-run rule of ``HigherOrderNews`` on the cubature points of all the solves since ``reset_counts``."""
        c, h = self.counts, self.h
        if not c["relevant"]:
            return
        n_bc = c["b"] + c["c"]
        lim = h._run_limit(c["relevant"])
        if n_bc > lim:
            raise OBCError(f"{n_bc} of the {c['relevant']} relevant cubature points of this computation had to be dropped "
                           f"(horizon too short: {c['b']}, undecided: {c['c']}), above the limit of {lim:.1f} "
                           f"(obc_cubature_undecided_tolerance = {h.undecided_tolerance:g}); see docs/OBC_CUBATURE_FAILURES.md",
                           "not_converged")
        if c["dropped"]:
            warnings.warn(f"cubature: {c['dropped']} of {c['relevant']} relevant points dropped (proven without a solution: "
                          f"{c['a']}, horizon too short: {c['b']}, undecided: {c['c']})", UserWarning, stacklevel=3)

    # -------------------------------------------------------------------------------------------- simulation
    def step(self, state, U):
        """One period of R simulations: (new state, total (n, R), without the bounds (n, R), binding (R, n_c))."""
        h = self.h
        y1, y2, y3, o, prev = state
        x1, x2 = y1[h.ist], y2[h.ist]
        R = U.shape[1]
        if h.order == 3:
            y3 = self._third(x1, x2, y3[h.ist], U)
        if h.order >= 2:
            quad = h.ghxx_s @ (x1[h._iu] * x1[h._ju])
            quad += h.ghuu @ (U[:, None, :] * U[None, :, :]).reshape(self.nx * self.nx, R)
            quad += 2 * h.ghxu @ (x1[:, None, :] * U[None, :, :]).reshape(x1.shape[0] * self.nx, R)
            y2 = h.ghx @ x2 + 0.5 * (quad + h.ghs2[:, None])
        y1 = h.ghx @ x1 + h.ghu @ U
        o_pre = h.ob.P @ o
        w, flags = self.solve(y1, y2, y3, o_pre, prev, U)
        o = o_pre + self.V0 @ w
        base = np.empty((self.n, R))
        base[h.ov] = y1 + y2 + y3
        total = base + o
        return (y1, y2, y3, o, total), total, base, flags

    def _third(self, x1, x2, x3, U):
        """``HigherOrderNews.step3`` for R columns."""
        h, R = self.h, U.shape[1]

        def kron(a, b):
            return (a[:, None, :] * b[None, :, :]).reshape(a.shape[0] * b.shape[0], R)
        a, b, c = h._i3
        x1x1, uu = kron(x1, x1), kron(U, U)
        return (h.ghx @ x3 + h.ghxx @ kron(x1, x2) + h.ghxu @ kron(x2, U)
                + (h.ghxxx_s @ (x1[a] * x1[b] * x1[c]) + h.ghuuu @ kron(uu, U)) / 6.0
                + 0.5 * (h.ghxxu @ kron(x1x1, U) + h.ghxuu @ kron(x1, uu) + h.ghxss @ x1 + h.ghuss @ U))

    def _expected_third(self, U, y2):
        """(E y3, E x2 x1', E x1 x1 x1) in the period of the shock ``U`` (ADDED to the random one), from the ergodic
        distribution of the state.  ``y2``: the expected second-order component in that period."""
        h, R = self.h, U.shape[1]
        ns, ne, V, S = len(h.ist), self.nx, self.V, h.Sigma

        def kron(a, b):
            return (a[:, None, :] * b[None, :, :]).reshape(a.shape[0] * b.shape[0], R)

        def const(v):
            return np.repeat(np.ravel(v)[:, None], R, axis=1)
        y3 = (h.ghxu @ kron(const(self.m2s), U) + h.ghuuu @ kron(kron(U, U), U) / 6.0
              + 0.5 * (h.ghuuu @ kron(const(S), U) + h.ghxxu @ kron(const(V), U) + h.ghuss @ U))
        a = h.ghus @ U                                                       # E x1
        Z = y2[h.ist][:, None, :] * a[None, :, :]
        Z += np.einsum("iae,er,aj->ijr", h.ghxu[h.ist].reshape(ns, ns, ne), U, V @ h.ghxs.T, optimize=True)
        Z += np.einsum("ief,er,fj->ijr", h.ghuu[h.ist].reshape(ns, ne, ne), U, S @ h.ghus.T, optimize=True)
        T = a[:, None, None, :] * a[None, :, None, :] * a[None, None, :, :]
        T += (a[:, None, None, :] * V[None, :, :, None] + a[None, :, None, :] * V[:, None, :, None]
              + a[None, None, :, :] * V[:, :, None, None])
        return y3, Z, T

    def simulate(self, shocks, state):
        """``shocks`` (periods, R, n_exo) from ``state``: (final state, total, without the bounds (periods, R, n) in
        deviations, binding (periods, R, n_c))."""
        P, R = shocks.shape[0], shocks.shape[1]
        total, base = np.empty((P, R, self.n)), np.empty((P, R, self.n))
        binding = np.zeros((P, R, self.n_c), bool)
        for t in range(P):
            try:
                state, tot, bas, flags = self.step(state, shocks[t].T)
            except OBCError as err:
                err.period = t + 1
                err.args = (f"{err.args[0]} (period {t + 1} of the simulation)",) + tuple(err.args[1:])
                raise
            total[t], base[t], binding[t] = tot.T, bas.T, flags
        return state, total, base, binding

    # ------------------------------------------------------------------------------------------- fast IRFs
    def expected(self, U, periods):
        """DynareOBC's ``ExpectedReturn(Shock)``: for each column of U (n_exo, R), the path of the total deviation without the
        bounds (periods, R, n) from the mean state with the shock in the first period, and the news shocks (nws, R) that
        solve the bounds problem along it."""
        h, n, R = self.h, self.n, U.shape[1]
        y1 = h.ghu @ U
        y2 = np.repeat(self.m2[:, None], R, axis=1)
        y3 = np.zeros((n, R))
        W = Z = T = None
        if h.order >= 2:
            y2 = y2 + 0.5 * (h.ghuu @ (U[:, None, :] * U[None, :, :]).reshape(self.nx * self.nx, R))
            e = h.ghus @ U
            W = self.V[:, :, None] + e[:, None, :] * e[None, :, :]
        if h.order == 3:
            y3, Z, T = self._expected_third(U, y2)
        o_pre = np.zeros((n, R))
        prev = np.repeat(self.mean[:, None], R, axis=1)
        w, flags = self.solve(y1, y2, y3, o_pre, prev, U, moments=(W, Z, T))
        path = np.empty((periods, R, n))
        m1, m2, m3 = y1, y2, y3
        ns = len(h.ist)
        F, SigS = h.ghxs, h.SigS
        for t in range(periods):
            if t > 0:
                if h.order == 3:
                    s1, s3 = m1[h.ist], m3[h.ist]
                    Fs = F @ s1
                    m3 = (h.ghx @ s3 + h.ghxx @ Z.transpose(1, 0, 2).reshape(ns * ns, R)
                          + h.ghxxx @ T.reshape(ns ** 3, R) / 6.0 + h.M1 @ s1)
                    Z = (np.einsum("ab,bcr,dc->adr", F, Z, F, optimize=True)
                         + 0.5 * np.einsum("iab,abcr,jc->ijr", h.ghxx[h.ist].reshape(ns, ns, ns), T, F, optimize=True)
                         + np.einsum("iae,ar,ef,jf->ijr", h.ghxu[h.ist].reshape(ns, ns, self.nx), s1, h.Sigma, h.ghus,
                                     optimize=True)
                         + h.c2[h.ist][:, None, None] * Fs[None, :, :])
                    T = (np.einsum("ia,jb,kc,abcr->ijkr", F, F, F, T, optimize=True)
                         + Fs[:, None, None, :] * SigS[None, :, :, None] + Fs[None, :, None, :] * SigS[:, None, :, None]
                         + Fs[None, None, :, :] * SigS[:, :, None, None])
                if h.order >= 2:
                    m2 = h.ghx @ m2[h.ist] + 0.5 * np.einsum("ij,jr->ir", h.ghxx,
                                                              W.reshape(-1, R), optimize=True) + h.c2[:, None]
                    W = np.einsum("ab,bcr,dc->adr", F, W, F, optimize=True) + SigS[:, :, None]
                m1 = h.ghx @ m1[h.ist]
            tot = np.empty((n, R))
            tot[h.ov] = m1 + m2 + m3
            path[t] = tot.T
        return path, w, flags

    def news_path(self, w, periods):
        """Effect (periods, n) of the news shocks ``w`` on every variable."""
        s = self.solver
        upto = max(periods, self.T) - 1
        return _wedge_path(self.h.ob.P, s._G, s._FE, np.zeros(self.n), w, self.T, upto)[:periods]


# ---------------------------------------------------------------------------------------------------- options
def _shock_root(Sigma):
    """Symmetric square root (MATLAB ``spsqrtm``)."""
    w, V = np.linalg.eigh(Sigma)
    return (V * np.sqrt(np.maximum(w, 0.0))) @ V.T


def draw_shocks(Sigma, size, rng):
    """Draws (size..., n_exo) as DynareOBC: symmetric square root of the covariance of the shocks with positive variance."""
    Sigma = np.asarray(Sigma, float)
    pos = np.flatnonzero(np.diag(Sigma) != 0)
    out = np.zeros(size + (Sigma.shape[0],))
    out[..., pos] = rng.standard_normal(size + (pos.size,)) @ _shock_root(Sigma[np.ix_(pos, pos)])
    return out


def irf_settings(method=None, replications=None, drop=None, shock_scale=None, around_zero=None, seed=None, native=None):
    """Validated IRF settings: explicit arguments, else the mod file's ``options_.occbin.obc_irf*`` (``native``), else the
    defaults."""
    native = native or {}

    def pick(value, key, default):
        return native.get(key, default) if value is None else value
    method = _op.parse_string(pick(method, "obc_irf", "occbin"), "obc_irf", IRF_METHODS)
    return dict(
        method=method,
        replications=_op.parse_int(pick(replications, "obc_irf_replications", DEFAULT_REPLICATIONS), "obc_irf_replications"),
        drop=_op.parse_int(pick(drop, "obc_irf_drop", DEFAULT_DROP), "obc_irf_drop", 0),
        shock_scale=_op.parse_float(pick(shock_scale, "obc_irf_shock_scale", 1.0), "obc_irf_shock_scale", -np.inf, np.inf),
        around_zero=_op.parse_flag(pick(around_zero, "obc_irf_around_zero", False), "obc_irf_around_zero"),
        seed=_op.parse_int(pick(seed, "obc_irf_seed", 0), "obc_irf_seed", 0))


def build_engine(ob, kw):
    """``Engine`` for the ``obc_*`` keywords of ``Occbin.simulate`` in ``kw`` (refusing what the averaged IRFs cannot use)."""
    from .occbin import canonical_obc
    kw = dict(kw)
    sim = {k: p.default for k, p in inspect.signature(type(ob).simulate).parameters.items() if k.startswith("obc_")}
    unknown = set(kw) - set(sim) - {"check_ahead_periods", "maxit"}
    if unknown:
        raise ValueError(f"obc_irf='fast', 'mean' or 'median' does not take {', '.join(sorted(unknown))}: these are options of "
                         "OccBin's own solver")
    sim.update({k: v for k, v in kw.items() if k in sim})
    method, selection = canonical_obc(sim["obc_method"], sim["obc_selection"])
    if method != "news":
        raise ValueError("obc_irf='fast', 'mean' and 'median' are DynareOBC's definitions and need obc_method='news' "
                         f"(got obc_method={sim['obc_method']!r})")
    if selection != "occbin":
        raise ValueError(f"obc_selection={selection!r} is not implemented for obc_irf='fast', 'mean' or 'median'")
    if sim["obc_formulation"] not in ("auto", "lcp", "regime"):
        raise ValueError("obc_irf='fast', 'mean' and 'median' take obc_formulation 'auto', 'lcp' or 'regime' "
                         f"(got {sim['obc_formulation']!r})")
    h = ob._higher_order_solver(sim)
    ob._set_milp_limit(h, _op.parse_time_limit(sim["obc_milp_time_limit"]))
    return Engine(h)


def _irf_arguments(ob, exo_names, shocksigns, scale):
    """[(name, sign)], and the impact shocks (n_exo, len): DynareOBC's ``ShockScale * sqrtm(Sigma_e + 1e-14 I)(:, i)``."""
    m = ob.model
    names = list(m.exo_names if exo_names is None else exo_names)
    cs = _shock_root(np.asarray(m.Sigma_e, float) + 1e-14 * np.eye(ob.n_exo))
    keys, cols = [], []
    for sign in shocksigns:
        for nm in names:
            keys.append((nm, sign))
            cols.append((scale if "pos" in sign else -scale) * cs[:, m._ix[nm]])
    return keys, np.array(cols).T


def averaged_irfs(ob, periods=DEFAULT_PERIODS, exo_names=None, shocksigns=("pos", "neg"), settings=None, shocks=None,
                  **kw):
    """DynareOBC's fast, mean or median IRFs.  Returns {(exo_name, sign): {"piecewise", "linear" (without the bounds):
    (periods, n_endo) deviations from the centre; "offset": (n_endo,) the centre in levels (zeros with
    ``obc_irf_around_zero``)}}.  ``shocks``: the draws (replications, drop + periods, n_exo) of ``mean`` / ``median``."""
    s = settings or irf_settings()
    if s["method"] == "occbin":
        raise ValueError("averaged_irfs: obc_irf must be 'fast', 'mean' or 'median'")
    eng = build_engine(ob, kw)
    h = eng.h
    keys, E = _irf_arguments(ob, exo_names, shocksigns, s["shock_scale"])
    periods = _op.parse_int(periods, "periods")
    K, n = len(keys), ob.n
    out = {}
    if s["method"] == "fast":
        if shocks is not None:
            raise ValueError("obc_irf='fast' draws no shocks: obc_irf_shocks applies to 'mean' and 'median' only")
        path, w, _ = eng.expected(E, periods)
        nobound = path - eng.mean
        base_news = 0.0
        if h.cubature and h.R.shape[1] > 0:            # DynareOBC corrects for the base path with cubature only
            _p, w0, _ = eng.expected(np.zeros((ob.n_exo, 1)), 1)
            base_news = eng.news_path(w0[:, 0], periods)
        offset = h.ob.ys + eng.mean
        for i, key in enumerate(keys):
            out[key] = dict(piecewise=nobound[:, i] + eng.news_path(w[:, i], periods) - base_news, linear=nobound[:, i],
                            offset=offset)
    else:
        drop = s["drop"]
        if shocks is None:
            Rn = s["replications"]
            rng = np.random.default_rng(s["seed"])
            shocks = draw_shocks(ob.model.Sigma_e, (Rn, drop + periods), rng) if Rn > 1 else \
                np.zeros((1, drop + periods, ob.n_exo))          # one replication: no future shocks (DynareOBC)
        else:
            shocks = np.asarray(shocks, float)
            if shocks.ndim != 3 or shocks.shape[1:] != (drop + periods, ob.n_exo):
                raise ValueError(f"obc_irf_shocks must have shape (replications, obc_irf_drop + periods = {drop + periods}, "
                                 f"{ob.n_exo}); got {shocks.shape}")
            Rn = shocks.shape[0]
        S = shocks.transpose(1, 0, 2)                                        # (time, replication, shock)
        state = eng.mean_state(Rn)
        if drop:
            state = eng.simulate(S[:drop], state)[0]
        _, total0, base0, _ = eng.simulate(S[drop:], state)
        hit = np.tile(S[drop:], (1, K, 1))                                    # all shocks side by side
        hit[0] += np.repeat(E.T, Rn, axis=0)
        _, total1, base1, _ = eng.simulate(hit, tuple(np.tile(a, (1, K)) for a in state))
        stat = np.median if s["method"] == "median" else np.mean
        offset = h.ob.ys + stat(total0.reshape(-1, n), axis=0)
        for i, key in enumerate(keys):
            sl = slice(i * Rn, (i + 1) * Rn)
            out[key] = dict(piecewise=stat(total1[:, sl] - total0, axis=1), linear=stat(base1[:, sl] - base0, axis=1),
                            offset=offset)
    eng.check_drops()
    if s["around_zero"]:
        for v in out.values():
            v["offset"] = np.zeros(n)
    return out


# ---------------------------------------------------------------------------------------------------- moments
def simulated_moments(y, drop=DEFAULT_DROP, ar=DEFAULT_AR):
    """DynareOBC's ``DispMoments`` (Dynare 4.5's ``disp_moments``) of a simulation ``y`` (periods, variables) in levels:
    the first ``drop`` periods are discarded; NaNs are ignored in the means.

    ``mean``, ``var`` (covariance matrix, divisor T), ``std``, ``variance``, ``skewness``, ``kurtosis`` (EXCESS
    kurtosis), ``corr``, ``autocorr`` (list of ``ar`` matrices; entry i-1 is corr(y_t, y_{t-i}) with the sample standard
    deviations of the two overlapping subsamples), ``nobs``."""
    y = np.asarray(y, float)
    if y.ndim != 2:
        raise ValueError("simulated_moments: y must be (periods, variables)")
    drop = _op.parse_int(drop, "obc_moments_drop", 0)
    y = y[drop:]
    T, nv = y.shape
    if T < ar + 2:
        raise ValueError(f"obc_moments: {T} periods remain after obc_moments_drop = {drop}; at least {ar + 2} are needed")
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fin = np.where(np.isfinite(y), y, np.nan)
        mean = np.nanmean(fin, axis=0)
        d = y - mean

        def nm(a):
            return np.nanmean(np.where(np.isfinite(a), a, np.nan), axis=0)
        s2 = nm(d * d)
        std = np.sqrt(s2)
        var = nm((d[:, :, None] * d[:, None, :]).reshape(T, nv * nv)).reshape(nv, nv)
        autocorr = []
        for i in range(1, ar + 1):
            a, b = d[ar:], d[ar - i:T - i]
            autocorr.append(a.T @ b / ((T - ar) * np.outer(a.std(axis=0, ddof=1), b.std(axis=0, ddof=1))))
        return dict(mean=mean, var=var, std=std, variance=s2, skewness=nm(d ** 3) / s2 ** 1.5,
                    kurtosis=nm(d ** 4) / (s2 * s2) - 3.0, corr=var / np.outer(std, std), autocorr=autocorr, nobs=T)


def binding_share(regime_history, k, drop=0):
    """Share of the periods after ``drop`` in which each constraint is in its alternative regime (the current period of
    each period's solution), from ``OccbinResult.regime_history``."""
    hist = regime_history[drop:]
    return np.array([np.mean([bool(per[j][0][0]) for per in hist]) for j in range(k)])


def with_moments(simulate):
    """Decorator of ``Occbin.simulate``: the keywords ``obc_moments`` / ``obc_moments_drop`` set ``result.moments``."""
    @functools.wraps(simulate)
    def wrapped(self, shocks, *args, obc_moments=False, obc_moments_drop=DEFAULT_DROP, **kw):
        if not _op.parse_flag(obc_moments, "obc_moments"):
            return simulate(self, shocks, *args, **kw)
        drop = _op.parse_int(obc_moments_drop, "obc_moments_drop", 0)
        S = np.atleast_2d(np.asarray(shocks, float)).shape[0]
        periods = args[0] if args else kw.get("periods", 100)
        if periods > S:
            raise ValueError(f"obc_moments needs shocks in every simulated period: {S} rows of shocks for {periods} periods "
                             "(the periods after the last shock follow a perfect-foresight path, which has no moments)")
        if S - drop < DEFAULT_AR + 2:
            raise ValueError(f"obc_moments: {S} periods of shocks leave too few after obc_moments_drop = {drop}")
        res = simulate(self, shocks, *args, **kw)
        res.moments = simulated_moments(res.piecewise, drop=drop)
        res.moments["binding_share"] = binding_share(res.regime_history, self.k, drop)
        res.moments["drop"] = drop
        return res
    return wrapped
