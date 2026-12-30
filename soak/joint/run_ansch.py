"""An and Schorfheide's model at second order without a bound (13 parameters, Dynare's priors), T = 150, 1% measurement error.
run_ansch.py joint DRAWS CHAIN [order]  |  run_ansch.py pf DRAWS CHAIN (needs the joint run: its covariance is the proposal's)
                                   |  run_ansch.py kalman DRAWS CHAIN (order 1, Kalman filter, exact: a check of the joint sampler at order 1)."""
import sys, time
from check import *
from chain2 import chain
OUT = Path(__file__).resolve().parent / "data"
from nuts import ess

FILES["ansch"] = Path(__file__).resolve().parent / "ansch.mod"
UN = {"rhor", "rhog", "rhoz"}


def tx(nm, th): return np.array([np.log(t / (1 - t)) if n in UN else t if n == "gamst" else np.log(t) for n, t in zip(nm, th)])


def tth(nm, x):
    th, d = np.empty(len(nm)), np.empty(len(nm))
    for i, (n, v) in enumerate(zip(nm, np.clip(x, -30, 30))):
        if n in UN: s = 1 / (1 + np.exp(-v)); th[i], d[i] = s, max(s * (1 - s), 1e-300)
        elif n == "gamst": th[i], d[i] = v, 1.0
        else: th[i] = d[i] = np.exp(v)
    return th, d


def setup(order=2, T=150, share=.01, seed=1):
    e2 = enkf_est("ansch", 2)
    th = truth(e2)
    tr, Q, rows, ys = problem(e2, th)
    var = path(tr, rows, Q, 999, 20000)[0].var(1) * share
    Y = path(tr, rows, Q, seed, T)[0].T + ys
    data = Y + np.sqrt(var) * np.random.default_rng([7, seed]).standard_normal(Y.shape)
    e = e2 if order == 2 else enkf_est("ansch", 1)
    nm = list(e.names)
    P = Guided(lambda t: rules_any(e, t, order), lambda x: tth(nm, x), 13, data, var, 4, 3, logprior=e.log_prior)
    return P, e, nm, th, data, var


def rules_any(e, th, order):
    if order == 2:
        return rules_bound(e, th, 2, bound=False)
    from pydyn import enkf_estimation as ee
    try:
        h = ee.occbin_problem(e, th)[0].h
    except ee._Rejected as exc:
        raise ValueError(str(exc)) from None
    dr = dict(order_var=h.ov, state_var=h.sv, ghx=h.ghx, ghu=h.ghu)
    return rules_smooth(h.ob.ys, dr, np.eye(3), np.asarray(e._obs_decl), 1)


def table(nm, th, X):
    t = np.array([tth(nm, a)[0] for a in X])
    for n, r, m, s, lo, hi in zip(nm, th, t.mean(0), t.std(0), *np.quantile(t, [.025, .975], axis=0)): print(f"{n:6s} true {r:.3f} mean {m:.4f} sd {s:.4f} [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    what, N, c = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    order = int(sys.argv[4]) if len(sys.argv) > 4 else 1 if what == "kalman" else 2
    P, e, nm, th, data, var = setup(order)
    log = lambda *a: print(*a, flush=True)
    if what == "joint":
        out, info, tw = chain(P, tx(nm, th), N, 10 + c, log)
        X = out[:, :13]
        np.savez_compressed(OUT / f"ansch_joint{order}_{c}.npz", x=X, info=info, warm_time=tw, a=P.a)
        log("warm-up %.0f s" % tw)
        used = info[-1, 5] - info[0, 5]
    else:
        j = np.load(OUT / f"ansch_joint{order}_0.npz")["x"]
        S = 2.38 ** 2 / 13 * np.cov(j.T)
        rng = np.random.default_rng(c)
        def post(x, i):
            t, d = tth(nm, x)
            lp = e.log_prior(t)
            if not np.isfinite(lp): return -np.inf
            try:
                if what == "kalman":
                    from fit2 import kalman
                    tr, Q, rows, ys = problem(e, t)
                    l = kalman(tr, rows, (data - ys).T, np.diag(var), Q).sum()
                else:
                    tr, Q, rows, ys = problem(e, t)
                    l = regime_particle_filter(tr, (data - ys).T, np.diag(var), Q, particles=1000, seed=int(1e6 * c + i), obs_rows=rows, check=False).log_likelihood
            except (ee._Rejected, *BAD): return -np.inf
            return l + lp + np.log(d).sum() if np.isfinite(l) else -np.inf
        x, L = j.mean(0), np.linalg.cholesky(S)
        lp, X, t0, acc = post(x, 0), [], time.time(), 0
        for i in range(N):
            y = x + L @ rng.standard_normal(13)
            q = post(y, i + 1)
            if np.log(rng.random()) < q - lp: x, lp, acc = y, q, acc + 1
            X.append(x)
            if (i + 1) % 500 == 0: log(i + 1, "acc", acc / (i + 1), "s", time.time() - t0); np.savez_compressed(OUT / f"ansch_{what}_{c}.npz", x=np.array(X), time=time.time() - t0)
        X, used = np.array(X)[N // 10:], (time.time() - t0) * .9
    E = np.array([ess(a) for a in X.T])
    log("ESS", np.round(E), "of", len(X), "in %.0f s; per 1000 s" % used, np.round(1000 * E / used))
    table(nm, th, X)
