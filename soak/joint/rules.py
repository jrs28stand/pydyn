"""The joint log posterior of parameters and shocks of a pruned second-order model, with or without one bound, and its gradient.

No filter: given the parameters, the start and the shocks the model is deterministic, so
    log p(x, z | data) = log|d theta / d x| - z'z / 2 - sum((data - model(x, z))^2 / (2 R)) + constant          (flat priors on theta).
x: transformed parameters; z: standard normals (start state, presample shocks, sample shocks).
Gradient: exact for z (kernel.backward); for x one-sided differences of the path at fixed z.  An inexact gradient cannot bias the
sampler: the accept step uses the density itself."""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from pydyn.enkf import sym_root
from pydyn.obc import OBCError
import kernel as K

C = np.ascontiguousarray
BAD = (OBCError, ArithmeticError, ValueError, np.linalg.LinAlgError)


def _pack(gx, gu, Gxx, gxu, guu, gs2, ist, ov, iu, ju, SigS, Sigma, dec):
    """Common part: rules, start distribution."""
    F = gx[ist]
    if np.abs(np.linalg.eigvals(F)).max() >= 1 - 1e-8:
        raise ValueError("unit root")
    V = solve_discrete_lyapunov(F, SigS)
    c2 = 0.5 * (Gxx @ (V[iu, ju]) + guu @ Sigma.ravel() + gs2)
    m2 = np.linalg.solve(np.eye(len(ist)) - F, c2[ist])
    return dict(gx=C(gx), gu=C(gu), Gxx=C(Gxx), gxu=C(gxu), guu=C(guu), gs2=C(gs2), ist=C(ist).astype(np.int64), ov=C(ov).astype(np.int64),
                iu=C(iu).astype(np.int64), ju=C(ju).astype(np.int64), root0=C(sym_root((V + V.T) / 2)), Vv=C(V[iu, ju]), Sigv=C(Sigma.ravel()), m2=C(m2), rootQ=C(np.linalg.cholesky(Sigma)), obs=C(dec).astype(np.int64))


def rules_bound(e, th, order=2, bound=True):
    """From an OccbinEstimation with obc_method='news' (LCP formulation)."""
    from pydyn import enkf_estimation as ee
    try:
        tr, _Y, _H, Q, ob = ee.occbin_problem(e, np.asarray(th, float))
    except ee._Rejected as exc:
        raise ValueError(str(exc)) from None
    h, s = tr.h, tr.h.news
    r = _pack(h.ghx, h.ghu, h.ghxx_s, h.ghxu, h.ghuu, h.ghs2, h.ist, h.ov, h._iu, h._ju, h.SigS, np.asarray(Q), np.asarray(e._obs_decl))
    r.update(bound=bound, Gz=C(h._Gz), q0=C(h._q0), row0=int(np.ravel(h._row0)[0]), aC=C(h.aC[0]), aJ=C(h.aJ[0]), P=C(h.ob.P), V0=C(s._V0), M=C(s.Mo),
             ys=ob.ys[e._obs_decl])
    return r


def rules_smooth(ys, dr, Sigma, dec, order=2):
    """From the decision rules of a model without a bound."""
    ov, sv = np.asarray(dr["order_var"]), np.asarray(dr["state_var"])
    pos = {v: i for i, v in enumerate(ov)}
    ist = np.array([pos[v] for v in sv])
    n, ns, k = len(ov), len(ist), Sigma.shape[0]
    iu, ju = np.triu_indices(ns)
    if order == 2:
        A = dr["ghxx"].reshape(n, ns, ns)
        F = A[:, iu, ju] + A[:, ju, iu]
        F[:, iu == ju] *= 0.5
        gxu, guu, gs2 = dr["ghxu"], dr["ghuu"], dr["ghs2"].ravel()
    else:
        F, gxu, guu, gs2 = np.zeros((n, iu.size)), np.zeros((n, ns * k)), np.zeros((n, k * k)), np.zeros(n)
    gu = dr["ghu"][ist]
    r = _pack(dr["ghx"], dr["ghu"], F, gxu, guu, gs2, ist, ov, iu, ju, gu @ Sigma @ gu.T, Sigma, dec)
    r.update(bound=False, Gz=np.zeros((1, 2 * n + iu.size)), q0=np.zeros(1), row0=0, aC=np.zeros(n), aJ=np.zeros(k), P=np.zeros((n, n)), V0=np.zeros((n, 1)),
             M=np.zeros((1, 1)), ys=ys[dec])
    return r


class Joint:
    """``rules(theta)`` -> dict; ``to_th(x)`` -> (theta, dtheta/dx); data (T, p) levels, NaN = missing; R error variances (p,).

    The unknowns v = (x, start normals, presample normals, sample shocks c).  The sample shocks are *centred*: z_t = c_t * s0 / s(theta) with
    s the shocks' standard deviations and s0 a constant, because informative data fix the shock s z and not z.  (With z itself as the
    unknown the joint density has a useless peak at huge standard deviations and shocks near zero.)  But a shock on which the data say little is
    better left standard normal, or its standard deviation runs to zero (a funnel).  So z_t = c_t (s0 / s)^a with a between 0 and 1 for each
    shock: ``prepare`` sets it to the share of the shock's variance that the data take away.  Presample shocks: a = 0.  ``scale(theta)`` -> s (k,)."""

    def __init__(self, rules, to_th, scale, x0, data, R, ns, k, presample=40, step=1e-6):
        self.rules, self.to_th, self.scale, self.data, self.sd = rules, to_th, scale, np.asarray(data, float), np.sqrt(R)
        self.np, self.seen = len(x0), np.isfinite(self.data)
        self.s0 = np.asarray(scale(to_th(x0)[0]), float)
        self.a, self.logprior = np.ones(k), None
        self.ns, self.k, self.b, self.T, self.h = ns, k, presample, self.data.shape[0], step
        self.m = self.np + ns + presample * k                 # start of the centred shocks
        self.dim = self.m + self.T * k
        self.solves = self.fails = self.grads = 0

    def ratio(self, x):
        return (self.s0 / self.scale(self.to_th(x)[0])) ** self.a

    def shocks(self, v):
        """(start normals, standard normals (b + T, k)) of the unknowns v."""
        z = v[self.np + self.ns:].reshape(-1, self.k).copy()
        z[self.b:] *= self.ratio(v[:self.np])
        return v[self.np:self.np + self.ns], z

    def path(self, v, r=None):
        """(residuals (T, p) in error standard deviations, what the adjoint needs) or None."""
        x = v[:self.np]
        if r is None:
            self.solves += 1
            try:
                with np.errstate(all="ignore"):
                    r = self.rules(self.to_th(x)[0])
            except BAD:
                return None
        z0, z = self.shocks(v)
        U = C(z @ r["rootQ"].T)
        Y, X1, X2, act, bad = K.forward(r["gx"], r["gu"], r["Gxx"], r["gxu"], r["guu"], r["gs2"], r["ist"], r["ov"], r["iu"], r["ju"], r["root0"] @ z0, r["m2"], U, self.b,
                                        r["bound"], r["Gz"], r["q0"], r["row0"], r["aC"], r["aJ"], r["P"], r["V0"], r["M"], r["obs"])
        if bad >= 0:
            return None
        e = np.where(self.seen, (np.where(self.seen, self.data, 0.0) - r["ys"] - Y) / self.sd, 0.0)
        return e, (r, U, X1, act, self.ratio(x))

    def back(self, aux, Yb):
        """d sum(Yb * model observables) / d(start, shocks), flat."""
        r, U, X1, act, q = aux
        Ub, s1 = K.backward(r["gx"], r["gu"], r["Gxx"], r["gxu"], r["guu"], r["ist"], r["ov"], r["iu"], r["ju"], X1, U, self.b, r["bound"], r["Gz"], r["row0"], r["aC"], r["aJ"],
                            r["P"], r["V0"], r["M"], r["obs"], act, C(Yb))
        zb = Ub @ r["rootQ"]
        zb[self.b:] *= q
        return np.concatenate([r["root0"].T @ s1, zb.ravel()])

    def prior(self, v):
        x = v[:self.np]
        z0, z = self.shocks(v)
        th, dth = self.to_th(x)
        lp = self.logprior(th) if self.logprior else 0.0
        return lp + np.log(np.abs(dth)).sum() + self.T * np.log(self.ratio(x)).sum() - 0.5 * (z0 @ z0) - 0.5 * (z ** 2).sum()

    def logp(self, v):
        got = self.path(v)
        if got is None:
            self.fails += 1
            return -np.inf, None
        return self.prior(v) - 0.5 * (got[0] ** 2).sum(), got

    def dx(self, v, e):
        """Derivative of the residuals with respect to x, the other unknowns fixed: (npar, T, p)."""
        J = np.zeros((self.np,) + e.shape)
        for i in range(self.np):
            for h in (self.h, -self.h):
                y = v.copy()
                y[i] += h
                got = self.path(y)
                if got is not None:
                    J[i] = (got[0] - e) / h
                    break
        return J

    def grad(self, v, J=None):
        """(log density, gradient); (-inf, None) where the model has no solution."""
        lp, got = self.logp(v)
        if got is None:
            return lp, None
        self.grads += 1
        e, aux = got
        g = np.empty(self.dim)
        q = np.ones(self.dim - self.np)
        q[self.m - self.np:] = np.tile(aux[4], self.T)
        g[self.np:] = self.back(aux, e / self.sd) - v[self.np:] * q ** 2
        for i in range(self.np):
            y, h = v.copy(), 1e-5
            y[i] += h
            a = self.prior(y)
            y[i] -= 2 * h
            g[i] = (a - self.prior(y)) / (2 * h)
        g[:self.np] -= np.tensordot(self.dx(v, e) if J is None else J, e, axes=2)
        return lp, g

    def curvature(self, v):
        """(log density, gradient, Gauss-Newton curvature)."""
        got = self.path(v)
        if got is None:
            return -np.inf, None, None
        e, aux = got
        m = e.size
        J = np.zeros((m + self.dim - self.np, self.dim))
        D = self.dx(v, e)
        J[:m, :self.np] = D.reshape(self.np, m).T
        for i in range(m):
            t, j = divmod(i, e.shape[1])
            if self.seen[t, j]:
                Yb = np.zeros_like(e)
                Yb[t, j] = -1 / self.sd[j]
                J[i, self.np:] = self.back(aux, Yb)
        f = lambda y: np.concatenate([a.ravel() for a in self.shocks(y)])
        for i in range(self.np):
            y = v.copy()
            y[i] += 1e-6
            J[m:, i] = (f(y) - f(v)) / 1e-6
        q = np.ones(self.dim - self.np)
        q[self.m - self.np:] = np.tile(aux[4], self.T)
        J[m:, self.np:] = np.diag(q)
        lp, g = self.grad(v, D)
        return lp, g, J.T @ J


def climb(P, v, free=True, iterations=60, tol=1e-2, verbose=False):
    """Damped Gauss-Newton ascent of the joint density; ``free=False``: the shocks only, at the given parameters.  (v, log density, curvature)"""
    lam = 1e-2
    ix = np.arange(0 if free else P.np, P.dim)
    lp, g, H = P.curvature(v)
    for it in range(iterations):
        gain = 0.0
        for _ in range(12):
            A = H[np.ix_(ix, ix)]
            s = np.zeros(P.dim)
            s[ix] = np.linalg.solve(A + np.diag(lam * np.diag(A) + 1e-3), g[ix])
            s *= min(1.0, 0.5 / max(np.abs(s[:P.np]).max(), 1e-12))
            l1 = P.logp(v + s)[0]
            if l1 > lp:
                gain, v, lam = l1 - lp, v + s, lam / 5
                break
            lam *= 4
        if verbose:
            print(it, lp, gain, lam, np.round(v[:P.np], 2), flush=True)
        if gain < tol:
            break
        lp, g, H = P.curvature(v)
    return v, lp, H


def prepare(P, x0):
    """Shocks at their peak given the parameters x0; sets the exponents P.a; returns (v, L) with L L' the Gauss-Newton covariance there.
    The joint density itself has no useful peak in all unknowns."""
    v, lp, H = climb(P, np.concatenate([x0, np.zeros(P.dim - P.np)]), free=False)
    var = np.diag(np.linalg.inv(H[P.np:, P.np:]))[P.m - P.np:].reshape(P.T, P.k).mean(axis=0)
    P.a = np.clip(1 - var, 0, 1)
    _, _, H = P.curvature(v)
    H[range(P.np), range(P.np)] += 1.0                       # (a parameter without local information: a step of at most 1)
    return v, metric(H, P.np)


def metric(H, p, S=None):
    """L with L L' = covariance: the shocks' from the curvature H, given the parameters; the parameters' S (default: H's own)."""
    Hz = np.linalg.cholesky(H[p:, p:])
    B = -np.linalg.solve(Hz.T, np.linalg.solve(Hz, H[p:, :p]))         # slope of the shocks on the parameters
    if S is None:
        S = np.linalg.inv(H[:p, :p] + H[:p, p:] @ B)
    L = np.zeros_like(H)
    L[:p, :p] = np.linalg.cholesky((S + S.T) / 2)
    L[p:, :p] = B @ L[:p, :p]
    L[p:, p:] = np.linalg.inv(Hz).T
    return L


class Guided:
    """The same joint density in better coordinates.  Unknowns v = (x, w), w standard normal under a linear approximation of the model given x
    and the data: z_t = k_t - F_t (state) + L_t w_t (kernel.guide), so that parameters and shocks are nearly independent.  The change of
    variables is exact (log det L), whatever the quality of the approximation.  With a bound the linear model has the regimes ``act`` of a
    reference path (``refer``), fixed while sampling."""

    def __init__(self, rules, to_th, npar, data, R, ns, k, presample=40, logprior=None):
        self.rules, self.to_th, self.np, self.data, self.R, self.logprior = rules, to_th, npar, np.asarray(data, float), np.asarray(R, float), logprior
        self.sd, self.seen = np.sqrt(self.R), np.isfinite(self.data)
        self.ns, self.k, self.b, self.T, self.S = ns, k, presample, len(data), presample + len(data)
        self.W, self.D0 = self.seen / self.R, np.where(self.seen, self.data, 0.0)
        self.dim = npar + ns + self.S * k
        self.act = None
        self.solves = self.fails = self.grads = 0

    def refer(self, act, X1, Z):
        """The path the model is linearised around: regimes, first-order states, standard normals."""
        self.act, self.X1r, self.Zr = act.copy(), X1.copy(), Z.copy()

    def path(self, v):
        x = v[:self.np]
        th, dth = self.to_th(x)
        lp = np.log(np.abs(dth)).sum() + (self.logprior(th) if self.logprior else 0.0)
        if not np.isfinite(lp):
            return None
        self.solves += 1
        try:
            with np.errstate(all="ignore"):
                r = self.rules(th)
            lin = K.linearise(r["gx"], r["gu"], r["Gxx"], r["gxu"], r["guu"], r["gs2"], r["rootQ"], r["ist"], r["ov"], r["iu"], r["ju"], self.b, r["bound"], r["Gz"], r["q0"],
                              r["row0"], r["aC"], r["aJ"], r["P"], r["V0"], r["M"], r["obs"], self.act, self.X1r, self.Zr)
            kt, Ft, Lt, ld, Lam, eta = K.guide(*lin, C(self.D0 - r["ys"]), self.W, self.S, self.b)
            R0, ns = r["root0"], self.ns
            Lss = Lam[:ns, :ns]
            C0 = np.linalg.cholesky(np.eye(ns) + R0.T @ Lss @ R0)
        except BAD:
            return None
        L0 = np.linalg.inv(C0).T
        z0 = L0 @ (L0.T @ (R0.T @ (eta[:ns] - Lam[:ns, ns:2 * ns] @ r["m2"]))) + L0 @ v[self.np:self.np + ns]
        wt = v[self.np + ns:].reshape(self.S, self.k)
        Y, X1, X2, act, U, Z, bad = K.forward_guided(r["gx"], r["gu"], r["Gxx"], r["gxu"], r["guu"], r["gs2"], r["ist"], r["ov"], r["iu"], r["ju"], R0 @ z0, r["m2"], r["rootQ"], kt, Ft,
                                                     Lt, wt, self.b, r["bound"], r["Gz"], r["q0"], r["row0"], r["aC"], r["aJ"], r["P"], r["V0"], r["M"], r["obs"])
        if bad >= 0:
            return None
        e = np.where(self.seen, (self.D0 - r["ys"] - Y) / self.sd, 0.0)
        lp += ld - np.log(np.diag(C0)).sum() - 0.5 * (z0 @ z0 + (Z ** 2).sum() + (e ** 2).sum())
        return lp, e, (r, X1, act, U, Z, Ft, Lt, L0, z0)

    def logp(self, v):
        got = self.path(v)
        if got is None or not np.isfinite(got[0]):
            self.fails += 1
            return -np.inf, None
        return got[0], got

    def grad(self, v, h=1e-6):
        lp, got = self.logp(v)
        if got is None:
            return lp, None
        self.grads += 1
        _, e, (r, X1, act, U, Z, Ft, Lt, L0, z0) = got
        g = np.empty(self.dim)
        Wb, s1, _ = K.backward_guided(r["gx"], r["gu"], r["Gxx"], r["gxu"], r["guu"], r["ist"], r["ov"], r["iu"], r["ju"], X1, U, self.b, r["bound"], r["Gz"], r["row0"], r["aC"], r["aJ"],
                                      r["P"], r["V0"], r["M"], r["obs"], act, C(e / self.sd), r["rootQ"], Z, Ft, Lt)
        g[self.np:self.np + self.ns] = L0.T @ (r["root0"].T @ s1 - z0)
        g[self.np + self.ns:] = Wb.ravel()
        for i in range(self.np):
            g[i] = 0.0
            for d in (h, -h):
                y = v.copy()
                y[i] += d
                l = self.logp(y)[0]
                if np.isfinite(l):
                    g[i] = (l - lp) / d
                    break
        return lp, g

    def start(self, x0, rounds=30, verbose=False):
        """Reference path at x0: the shocks' peak, by repeated linearisation (Gauss-Newton; w = 0 is each step's solution)."""
        v = np.zeros(self.dim)
        v[:self.np] = x0
        r = self.rules(self.to_th(x0)[0])
        self.refer(np.zeros((self.S, r["M"].shape[1]), bool), np.zeros((self.S + 1, self.ns)), np.zeros((self.S, self.k)))
        fit = lambda g: -0.5 * ((g[1] ** 2).sum() + (g[2][4] ** 2).sum() + g[2][8] @ g[2][8])
        best = (-np.inf, None)
        for i in range(rounds):
            got = self.path(v)
            if got is None:
                break
            f = fit(got)
            if verbose:
                print("  round", i, "%.4f" % f, "regimes changed", int((got[2][2] != self.act).any(1).sum()))
            new = (got[2][2], got[2][1], got[2][4])
            if f > best[0]:
                done = f - best[0] < 1e-6
                best = (f, new)
            else:
                done = True
            self.refer(*new)
            if done:
                break
        self.refer(*best[1])
        return v, self.logp(v)[0]
