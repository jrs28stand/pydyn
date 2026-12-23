"""Study 2: maximum likelihood recovery of (phipi, rhos, sigs, sigi) on data simulated from NKM at order 2 with the bound.

fit.py DESIGNS DATASETS METHODS [variant]    e.g.  fit.py low,high 1-5 abcdef
methods: a Kalman filter ignoring the bound (order 1); b piecewise Kalman filter; c particle filter order 1; d particle
filter order 2; e ensemble filter order 2 'gaussian'; f the same 'importance'.
variants: base, truth (start at the truth), seed2 (other particle / ensemble seed), gaps (inflation every period, output
growth every 4th, six empty periods), poly (a second optimiser from the base estimate).
Resumable: one JSON line per fit in fits.jsonl."""
import sys
from common import *
from design import NAMES9, FREE, T, truth, me_cov
from optim import maximise
from study1 import kalman
from scipy.optimize import minimize

#: transformed parameters: log phipi, rhos, log sigs, log sigi; u = (x - x_start)/SCALE
SCALE = np.array([0.07, 0.025, 0.10, 0.08])
LOG = np.array([True, False, True, True])
START = np.array([2.6, 0.72, 0.006, 0.0031])
LOWER = np.array([1.1, 0.30, 0.0008, 0.0004])
UPPER = np.array([6.0, 0.98, 0.04, 0.015])
PF_PARTICLES, EN_MEMBERS = 1000, 400
K = [NAMES9.index(n) for n in FREE]


def to_x(p):
    p = np.asarray(p, float)
    return np.where(LOG, np.log(np.where(LOG, p, 1.0)), p)


def to_p(x):
    return np.where(LOG, np.exp(np.where(LOG, x, 0.0)), x)


class Setup:
    def __init__(self):
        kw = dict(obc_method="news", obc_formulation="lcp")
        self.e = {o: nkm_est(obc_filter="enkf", obc_order=o, **kw) for o in (1, 2)}
        self.pkf = None

    def data(self, design, k, gaps):
        th = truth(design)
        tr, Q, rows, ys = nkm_problem(self.e[2], th)
        Y, B, rng = simulate(tr, rows, Q, 1000 + k, T)
        R = me_cov(design)
        Y = Y + np.sqrt(np.diag(R))[:, None] * rng.standard_normal(Y.shape)
        if gaps:
            Y[0, np.arange(T) % 4 != 3] = np.nan
            Y[:, 60:66] = np.nan
        return Y, B, R, ys

    def likelihood(self, method, design, Y, R, ys, seed):
        """theta (nine parameters) -> log likelihood (-inf where the filter fails)."""
        if method == "b":
            data = (Y + ys[:, None]).T
            e = nkm_est(data=data, obc_filter="piecewise_kalman")
            e._H0 = R.copy()
            return e.log_likelihood
        order = 1 if method in "ac" else 2
        e = self.e[order]

        def ll(th):
            try:
                tr, Q, rows, _ = nkm_problem(e, th)
                if method == "a":
                    return kalman(tr, rows, Y, R, Q)
                if method in "cd":
                    return ll_pf(tr, rows, Y, R, Q, PF_PARTICLES, seed)
                return ll_enkf(tr, rows, Y, R, Q, members=EN_MEMBERS, seed=seed,
                               density="importance" if method == "f" else "gaussian")
            except Exception:                                # solution or filter failure: no likelihood here
                return -np.inf
        return ll


def fit(S, store, design, k, method, variant="base"):
    key = f"{design}|{k}|{method}|{variant}"
    if store.done(key):
        return
    t0, w0 = time.process_time(), time.time()
    Y, B, R, ys = S.data(design, k, variant == "gaps")
    seed = 0 if method in "ef" else 5000 + k
    if variant == "seed2":
        seed += 1 if method in "ef" else 100000
    GUIDE.clear()
    ll = S.likelihood(method, design, Y, R, ys, seed)
    th0 = truth(design)
    x_true = to_x(th0[K])
    x0 = x_true.copy() if variant == "truth" else to_x(START)

    def f(u):
        th = th0.copy()
        th[K] = to_p(x0 + SCALE * u)
        return ll(th)
    lo, hi = (to_x(LOWER) - x0) / SCALE, (to_x(UPPER) - x0) / SCALE
    ll_truth = f((x_true - x0) / SCALE)
    meta = dict(design=design, dataset=k, method=method, variant=variant, binding=float(B.mean()), truth=th0[K].tolist(),
                ll_truth=ll_truth)
    r = maximise(f, np.zeros(4), lo, hi, seed=k)
    if "u" in r:
        x = x0 + SCALE * r["u"]
        meta.update(estimate=to_p(x).tolist(), x=x.tolist(), ll=r["ll"], ll_best=r["ll_best"])
        if "se" in r:
            meta.update(se_x=(SCALE * r["se"]).tolist(), cov_x=(np.outer(SCALE, SCALE) * r["cov"]).tolist())
        meta.update({n: r[n] for n in ("status", "rounds", "fit_rms", "nevals", "search_evals", "failed_evals", "points")})
    else:
        meta.update(status=r["status"], nevals=r["nevals"])
    if GUIDE:                                  # the particle filters: every point the optimiser tried
        meta.update(unguided_max=max(g for g, _ in GUIDE), evals_over_half_unguided=sum(g > 0.5 for g, _ in GUIDE),
                    ess_share_min=min(e for _, e in GUIDE))
    store.add(key, seconds=time.process_time() - t0, wall=time.time() - w0, **meta)
    print(key, meta.get("status"), "ll-truth %.2f" % (meta.get("ll", np.nan) - ll_truth),
          np.round(meta.get("estimate", []), 5).tolist(), "evals", meta.get("nevals"), "s %.0f" % (time.process_time() - t0),
          flush=True)


def datasets(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main(designs, ks, methods, variant="base"):
    S, store = Setup(), Store(HERE / "fits.jsonl")
    for k in datasets(ks):
        for design in designs.split(","):
            for method in methods:
                fit(S, store, design, k, method, variant)


if __name__ == "__main__":
    main(*sys.argv[1:])
