"""The study's borrow datasets, filter held fixed, sampled with the samplers of Dynare 7.2 as pydyn has them: run.py K FILTER SAMPLER SEED [N]
FILTER b (piecewise Kalman) or e (ensemble, order 2).  Priors: those of borrow.mod; bflat, eflat: flat inside wide bounds, as in the study.  Data 1% measurement error, known.
SAMPLER rwmh (start at the mode found from the prior mean, its Hessian, tuned scale: Dynare's usual way), rwmh2 (two starts: mode 1 and mode 2 of the
study), dime, slice, tarb, hssmc, imh.  Result: data/{filter}_{k}_{sampler}_{seed}.npz with draws and number of likelihoods."""
import sys, time
from fit2 import *

if __name__ == "__main__":
    k, filt, what, seed = int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
    flat = filt.endswith("flat")
    N = int(sys.argv[5]) if len(sys.argv) > 5 else None
    P = Problem("borrow", k, filt[0], "me1-1")
    P.key = f"samplers|{k}|{filt}"
    e, count = P.e, [0]
    lo, hi = np.array([.05, 1e-4, 1e-4, .3, 1e-4, 1e-5, 1e-4]), np.array([20, .998, .998, 3, 1, 1, 1])

    def loglik(th):
        th = np.asarray(th, float)
        if not ((th > lo) & (th < hi)).all():
            return -np.inf
        count[0] += 1
        l = P(to_x(P.names, th))
        s = -np.inf if l is None else float(np.sum(l))
        if flat and np.isfinite(s):                 # flat priors, as in the study: the samplers add the log prior back (starts still come from it)
            s -= e.log_prior(th)
        return s if np.isfinite(s) else -np.inf
    e.log_likelihood = loglik
    if what == "slice": e.options["prior_trunc"] = 1e-10
    e.lb, e.ub = np.maximum(np.asarray(e.lb, float), lo), np.minimum(np.asarray(e.ub, float), hi)
    t = time.time()
    x0 = np.array([2, .8, .7, 1, .03, .01, .02])
    post = lambda th: e.log_posterior(th)
    if what in ("rwmh", "imh", "tarb"):
        from scipy.optimize import minimize
        f = lambda x: -post(to_th(P.names, x)[0]) if np.isfinite(post(to_th(P.names, x)[0])) else 1e10
        x = to_x(P.names, x0)
        for _ in range(4):
            x = minimize(f, x, method="Nelder-Mead", options=dict(maxfev=1500, xatol=1e-4, fatol=1e-4, adaptive=True)).x
        mode = to_th(P.names, x)[0]
        print("mode", np.round(mode, 4), post(mode), "evaluations", count[0], flush=True)
        C = np.diag((.05 * mode) ** 2)
        rng = np.random.default_rng(seed)
        sc, y, ly = 2.38 ** 2 / 7, mode.copy(), post(mode)       # tuned on its own draws, as bchain.py
        for stage in range(4 if filt[0] == "b" else 3):
            X, acc, M = [], 0, 3000 if filt[0] == "b" else 800
            L = np.linalg.cholesky(C * sc)
            for i in range(M):
                z = y + L @ rng.standard_normal(7); lz = post(z)
                if np.log(rng.random()) < lz - ly: y, ly, acc = z, lz, acc + 1
                X.append(y)
            C = np.cov(np.array(X[M // 5:]).T) + 1e-12 * np.eye(7)
            sc *= .4 if acc / M < .1 else 1.5 if acc / M > .4 else 1
            print("tuning acceptance", acc / M, flush=True)
    pre = count[0]
    if what == "rwmh":
        X, acc, L = [], 0, np.linalg.cholesky(C * sc)
        for i in range(N or 40000):
            z = y + L @ rng.standard_normal(7); lz = post(z)
            if np.log(rng.random()) < lz - ly: y, ly, acc = z, lz, acc + 1
            X.append(y)
        X = np.array(X); print("acceptance", acc / len(X))
    elif what == "dime":
        r = e.sample(method="dime_mcmc", seed=seed, sampler_options=dict(niter=N or 1500, nchain=35, tune=(N or 1500) // 2))
        X = r.chains[r.first:].transpose(1, 0, 2).reshape(-1, 7)
        np.savez_compressed(HERE2.parent / "samplers/data" / f"{filt}_{k}_dime_{seed}_chains.npz", chains=r.chains.astype(np.float32), lp=r.lprobs)
    elif what == "slice":
        r = e.sample(method="slice", replic=N or 1500, nblocks=1, seed=seed, drop=.2, x0=x0[None])
        X = r.draws[0][int(.2 * len(r.draws[0])):]
    elif what in ("tarb", "imh"):
        r = e.sample(method={"tarb": "tailored_random_block_metropolis_hastings", "imh": "independent_metropolis_hastings"}[what], replic=N or (400 if what == "tarb" else 40000),
                     nblocks=1, seed=seed, mode=mode, cov=C, jscale=1.0, drop=.2)
        X = r.draws[0][int(.2 * len(r.draws[0])):]; print("acceptance", r.acceptance_rate)
    elif what == "hssmc":
        r = e.sample(method="hssmc", seed=seed, sampler_options=dict(particles=N or 2000, steps=25))
        X = np.asarray(getattr(r, "draws", getattr(r, "particles", None))); X = X.reshape(-1, 7) if X.shape[-1] == 7 else X.T
    np.savez_compressed(HERE2.parent / "samplers/data" / f"{filt}_{k}_{what}_{seed}.npz", x=X, evals=count[0], pre=pre, time=time.time() - t)
    print(what, X.shape, "evaluations", count[0], "s", time.time() - t)
    for i, n in enumerate(P.names): print(f"{n:7s} true {P.truth[i]:.3f} mean {X[:, i].mean():.4f} [{np.quantile(X[:, i], .025):.4f}, {np.quantile(X[:, i], .975):.4f}]")
