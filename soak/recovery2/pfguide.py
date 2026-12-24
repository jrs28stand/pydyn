"""Is the particle filter's guide right?  For particles of chosen periods of one run: the filter's linearised log evidence
log p(y_t | particle) of both sides against a brute-force value (modes from many starts of a least-squares optimiser on the
exact model, then importance sampling around them), and the modes against the guide's means.
pfguide.py MODEL SEED PERIOD..."""
import sys
from scipy.optimize import least_squares
from fit2 import *
import pydyn.obc_pf as pf

name, seed, periods = sys.argv[1], int(sys.argv[2]), [int(a) for a in sys.argv[3:]]
P = Problem(name, 1, "d", "me1-1")
th, H = P.split(to_x(P.names, P.truth))
tr, Q, rows, ys = problem(P.e, th)
Y = (P.levels - ys).T

kept, state = {}, dict(t=0)
_prep, _sides = pf._Local.prepare, pf._sides


def prepare(self, X):
    state["X"] = X.copy()
    return _prep(self, X)


def sides(loc, y, Li, iterations, chunk=4000, N=None):
    out = _sides(loc, y, Li, iterations, chunk, N)
    state["t"] += 1
    if state["t"] in periods:
        kept[state["t"]] = (state["X"], y.copy(), Li.copy(), out, loc)
    return out


pf._Local.prepare, pf._sides = prepare, sides
pf.regime_particle_filter(tr, Y[:, :max(periods)], H, Q, 1000, seed, obs_rows=rows)
B = pf._shock_basis(np.diag(np.sqrt(np.diag(Q))))
k = B.shape[1]
rng = np.random.default_rng(1)


def resid(x, y, Li, z):
    """(k + p, R) residuals at shocks z (k, R) from particle x, by the exact model."""
    X1, failed = tr.step(np.repeat(x[:, None], z.shape[1], axis=1), B @ z)
    r = np.vstack([Li @ (y[:, None] - X1[rows]), z])
    if failed is not None:
        r[:, failed] = 1e6
    return r, tr.binding[:, 0].copy()


for t in periods:
    X, y, Li, (logZ, mean, cov), loc = kept[t]
    lev = np.logaddexp(logZ[:, 0], logZ[:, 1])
    order = np.argsort(lev)
    ids = np.concatenate([order[-3:], rng.choice(1000, 9, replace=False)])     # the three most favoured and nine others
    const = np.log(np.diag(Li)).sum() - 0.5 * len(y) * np.log(2 * np.pi)
    out = []
    for i in ids:
        f = lambda z: resid(X[:, i], y, Li, z[:, None])[0][:, 0]
        modes = []
        starts = [mean[i, 0], mean[i, 1], np.zeros(k)] + list(rng.standard_normal((12, k)) * 2)
        for z0 in starts:
            s = least_squares(f, z0, x_scale=1.0, max_nfev=60)
            if s.cost < 500 and not any(np.abs(s.x - m[0]).max() < 0.2 for m in modes):
                modes.append((s.x, s.cost, s.jac))
        modes.sort(key=lambda m: m[1])
        modes = [m for m in modes if m[1] < modes[0][1] + 12][:6]
        # importance sampling from a Student mixture around the modes and the shock law
        comps = [(m[0], np.linalg.cholesky(np.linalg.inv(m[2].T @ m[2] + 1e-6 * np.eye(k)) * 1.6 ** 2)) for m in modes]
        comps.append((np.zeros(k), np.eye(k) * 1.2))
        n = 3000
        z = np.hstack([m[:, None] + L @ (rng.standard_normal((k, n)) / np.sqrt(rng.chisquare(5, n) / 5)) for m, L in comps])
        r, bind = resid(X[:, i], y, Li, z)
        from scipy.special import gammaln, logsumexp
        lq = []
        for m, L in comps:
            e = np.linalg.solve(L, z - m[:, None])
            lq.append(gammaln((5 + k) / 2) - gammaln(2.5) - k / 2 * np.log(5 * np.pi) - np.log(np.diag(L)).sum()
                      - (5 + k) / 2 * np.log1p((e * e).sum(axis=0) / 5))
        lq = logsumexp(np.array(lq), axis=0) - np.log(len(comps))
        lw = -0.5 * (r * r).sum(axis=0) - k / 2 * np.log(2 * np.pi) + const - lq
        lp = logsumexp(lw) - np.log(lw.size)
        w = np.exp(lw - logsumexp(lw))
        out.append((lev[i], lp, len(modes), float(w[bind].sum()), float(np.exp(logZ[i, 1] - lev[i])), float(1 / (w @ w)),
                    float(min(np.abs(modes[0][0] - mean[i, s]).max() for s in (0, 1)))))
    a = np.array(out)
    d = a[:, 0] - a[:, 1]
    print("period %d: guide minus brute force of log p(y|particle): mean %.3f sd %.3f min %.3f max %.3f; modes max %d; "
          "bound share brute %.2f guide %.2f; |best mode - nearest guide mean| median %.3f max %.3f; IS ess min %.0f"
          % (t, d.mean(), d.std(), d.min(), d.max(), a[:, 2].max(), a[:, 3].mean(), a[:, 4].mean(), np.median(a[:, 6]),
             a[:, 6].max(), a[:, 5].min()), flush=True)
    print("     lev over all particles: sd %.2f, best minus median %.2f" % (lev[np.isfinite(lev)].std(), lev.max() - np.median(lev)))
