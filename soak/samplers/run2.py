"""All samplers of Dynare 7.2 (except 'online', see online.py) with the filter held fixed: run2.py MODEL K FILTER SAMPLER SEED SIZE
MODEL borrow, nkbase, sw.  FILTER b piecewise Kalman, e ensemble (order 2), d particle (order 2, fixed random numbers).  Data 1% measurement error, known.
Priors: the model file's (all parameters estimated).  Everything runs through pydyn's Estimation.sample.
SAMPLER (SIZE)  rwmh, rwmht (Student proposal), imh, imht (draws); slice, rslice (rotated; draws); tarb (draws); hssmc (particles); dsmh (N); dime (iterations).
rwmh, imh, rslice, tarb get the mode (Nelder-Mead from the prior mean) and a covariance tuned on own draws; these likelihoods are counted ('pre').
A finished run is skipped.  Result: data/{model}_{filter}_{k}_{sampler}_{seed}.npz."""
import resource, sys, time
from fit2 import *
from scipy.optimize import minimize

OUT = HERE2.parent / "samplers/data"
TUNE = dict(b=4000, e=800, d=0)
LONG = dict(rwmh="random_walk_metropolis_hastings", rwmht="random_walk_metropolis_hastings", imh="independent_metropolis_hastings", imht="independent_metropolis_hastings",
            slice="slice", rslice="slice", tarb="tailored_random_block_metropolis_hastings")


def target(name, k, filt):
    """(estimation object whose likelihood is the study's, counter)"""
    P = Problem(name, k, filt, "me1-1")
    P.split = lambda th: (np.asarray(th, float), P.R)          # natural parameters, all of them
    P.collapsed = lambda *a: False
    e, count = P.e, [0]

    def loglik(th):
        count[0] += 1
        l = P(np.asarray(th, float))
        s = -np.inf if l is None else float(np.sum(l))
        return s if np.isfinite(s) and s > -1e12 else -np.inf
    e.log_likelihood = loglik
    return e, count


def tuned(e, n_tune, seed, names):
    """Mode from the prior mean and a covariance from random-walk draws."""
    f = lambda x: (lambda v: -v if np.isfinite(v) else 1e300)(e.log_posterior(to_th(names, x)[0]))
    x = to_x(names, np.clip(e.prior.mean if hasattr(e.prior, "mean") and not callable(e.prior.mean) else e.x0, 1e-4, None))
    for _ in range(3):
        x = minimize(f, x, method="Nelder-Mead", options=dict(maxfev=250 * len(x), xatol=1e-4, fatol=1e-4, adaptive=True)).x
    y = to_th(names, x)[0]
    mode, ly, n = y.copy(), e.log_posterior(y), len(y)
    print("mode", np.round(mode, 4), ly, flush=True)
    C, sc, rng = np.diag((.05 * mode) ** 2), 2.38 ** 2 / n, np.random.default_rng(seed)
    for _ in range(5):
        X, acc, L = [], 0, np.linalg.cholesky(C * sc)
        for _i in range(n_tune):
            z = y + L @ rng.standard_normal(n)
            lz = e.log_posterior(z)
            if np.log(rng.random()) < lz - ly:
                y, ly, acc = z, lz, acc + 1
            X.append(y)
        X = np.array(X)[n_tune // 5:]
        C = .95 * np.cov(X.T) + .05 * np.diag(np.maximum(X.var(0), 1e-12))
        sc *= .3 if acc < .08 * n_tune else .7 if acc < .15 * n_tune else 1.5 if acc > .4 * n_tune else 1
        print("tuning acceptance %.2f" % (acc / n_tune), flush=True)
    return mode, y, C, sc


if __name__ == "__main__":
    name, k, filt, what, seed, N = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
    tag = f"{name}_{filt}_{k}_{what}_{seed}"
    if (OUT / f"{tag}.npz").exists():
        sys.exit()
    resource.setrlimit(resource.RLIMIT_AS, (int(4e9),) * 2)
    e, count = target(name, k, filt)
    names, n, t = list(e.names), len(e.names), time.time()
    tr_ = np.array(design(name)["truth"])
    pre, extra = 0, {}
    if what in LONG:
        kw = dict(method=LONG[what], replic=N, nblocks=1, seed=seed, drop=.2)
        if what == "slice":
            e.options["prior_trunc"] = 1e-10
        else:
            f = OUT / f"tune_{name}_{filt}_{k}.npz"             # shared by the samplers that need it
            if f.exists():
                z = np.load(f)
                mode, y, C, sc, pre = z["mode"], z["y"], z["C"], float(z["sc"]), int(z["evals"])
            else:
                mode, y, C, sc = tuned(e, TUNE[filt], seed, names)
                pre = count[0]
                np.savez(f, mode=mode, y=y, C=C, sc=sc, evals=pre)
            kw.update(mode=mode, cov=C, jscale=np.sqrt(sc) if what.startswith("rwmh") else 1.0)
            if what in ("rwmht", "imht"):
                kw["sampler_options"] = dict(proposal_distribution="rand_multivariate_student", student_degrees_of_freedom=5)
            if what == "rslice":
                e.options["prior_trunc"] = 1e-10
                kw["sampler_options"] = dict(rotated=1, slice_initialize_with_mode=1)
        c0 = count[0]
        r = e.sample(**kw)
        X = np.asarray(r.draws)[0]
        X = X[int(.2 * len(X)):]
        extra["acceptance"] = np.ravel(r.acceptance_rate)
    else:
        c0 = 0
        opts = dict(dime=dict(niter=N, tune=N // 2, nchain=5 * n), hssmc=dict(particles=N), dsmh=dict(N=N))[what]
        r = e.sample(method={"dime": "dime_mcmc"}.get(what, what), seed=seed, sampler_options=opts)
        if what == "dime":
            X = np.asarray(r.chains[r.first:], float)
            extra["chains"] = X.astype(np.float32)
            X = X.transpose(1, 0, 2).reshape(-1, n)
        else:
            X, extra["mdd"] = np.asarray(r.particles), r.log_marginal_density
    np.savez_compressed(OUT / f"{tag}.npz", x=X, evals=count[0] - c0, pre=pre, time=time.time() - t, truth=tr_, names=names, **extra)
    print(tag, X.shape, "evaluations", count[0] - c0, "before", pre, "s %.0f" % (time.time() - t), {a: b for a, b in extra.items() if a != "chains"})
    for i, a in enumerate(names):
        print(f"{a:9s} true {tr_[i]:.4f} mean {X[:, i].mean():.4f} [{np.quantile(X[:, i], .025):.4f}, {np.quantile(X[:, i], .975):.4f}]")
