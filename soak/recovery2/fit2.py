"""Maximum likelihood on the simulated datasets of the three models.

fit2.py MODELS DATASETS METHODS [CASES] [variant]     e.g.  fit2.py borrow,nkbase 1-3 abe me1-1,me5-1,me1-est
methods  a Kalman filter, bound ignored (order 1)   b piecewise Kalman filter   c particle filter order 1
         d particle filter order 2                  e ensemble filter order 2, gaussian
cases    me{data}-{told}: measurement error in the data (0, 1, 5 % of each observable's variance) and what the filter is
         told (0, 1, 5, tiny = 0.1 %, est = its standard deviations are estimated).  c and d cannot be told 0.
variants base; truth (start at the truth); polish, truth-polish (c, d: gradient search from the default start or the truth, then
         Nelder-Mead rounds: the check that d does not just stay at e's estimate); from-e (start at the e estimate of the same dataset and case, and use its
         outer-product matrix as the curvature: the cheap route for c and d); seed2 (other filter seed).
One JSON line per fit in data/fits.jsonl; likelihoods cached in cache/."""
import fcntl
import json
import sys
from models import *
from optim2 import Cache, hessian, maximise, polish, scores

PARTICLES, MEMBERS = 1000, 400
CACHE = HERE2 / "cache"


def datasets(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def kalman(tr, rows, Y, R, Q):
    """Per-period log densities of the unconstrained first-order model of the news transition (as study1.kalman)."""
    h = tr.h
    od = np.argsort(h.ov)[np.asarray(rows) - (tr.blocks - 1) * tr.n]
    F, G, Z, Zu, P = h.ghxs, h.ghus, h.ghx[od], h.ghu[od], tr.P0s
    a, out = np.zeros(F.shape[0]), []
    for y in Y.T:
        S = Z @ P @ Z.T + Zu @ Q @ Zu.T + R
        C = F @ P @ Z.T + G @ Q @ Zu.T
        v = y - Z @ a
        K = np.linalg.solve(S, C.T).T
        out.append(-.5 * (v @ np.linalg.solve(S, v) + np.linalg.slogdet(2 * np.pi * S)[1]))
        a, P = F @ a + K @ v, F @ P @ F.T + G @ Q @ G.T - K @ C.T
    return np.array(out)


FILTERS = dict(borrow=1, nkbase=2, sw=2)   # independent particle filters averaged (c, d); 4 before the filter was corrected
COLLAPSE = 50.0          # log points below the ensemble filter at which a particle likelihood counts as a collapse

class Problem:
    """One model, dataset, method and case: x (transformed free parameters) -> per-period log densities."""

    def __init__(self, name, k, method, case, seed2=False, particles=PARTICLES):
        data_me, told = case[2:].split("-")
        self.name, self.method, self.particles = name, method, particles
        d = design(name)
        var = np.array(d["var"])
        self.levels, _ = observed(name, k, float(data_me) / 100)
        self.estimate_me = told == "est"
        self.R = None if self.estimate_me else np.diag((0.001 if told == "tiny" else float(told) / 100) * var)
        if method in "cd" and told == "0":
            raise ValueError("the particle filter needs measurement error")
        self.seed = (0 if method == "e" else 5000 + k) + (100000 if seed2 else 0)
        if method == "b":
            self.e = est(name, data=self.levels, obc_filter="piecewise_kalman")
        else:
            self.e = enkf_est(name, 1 if method in "ac" else 2)
        all_names, th0 = d["names"], np.array(d["truth"])
        self.free = [i for i, n in enumerate(all_names) if n not in FIXED[name] and not (method == "a" and n in FIXED_A[name])]
        self.full = th0
        self.names = [all_names[i] for i in self.free]
        self.truth = th0[self.free]
        if self.estimate_me:
            p = len(var)
            self.names += ["me " + v for v in d["obs"]]
            share = float(data_me) / 100 or 0.001
            self.truth = np.concatenate([self.truth, np.sqrt(share * var)])
        self.var, self.name = var, name
        self.key, self.unchecked, self.gap = f"{name}|{k}|{method}|{case}", 0, 0.0

    def split(self, x):
        th, dth = to_th(self.names, x)
        full = self.full.copy()
        full[self.free] = th[:len(self.free)]
        R = np.diag(th[len(self.free):] ** 2) if self.estimate_me else self.R
        return full, R

    def collapsed(self, x, tr, Y, R, Q, rows, ll):
        """A particle log likelihood more than COLLAPSE below the ensemble filter's at the same parameters and order is a
        collapse of the particle filter IF filters with two other seeds do better by more than half of that: then it is written to
        data/collapses.jsonl and not given to the optimiser.  If they agree, the ensemble filter is the one that is off (borrow at
        order 1: its Gaussian density misses quarters that the model hardly explains), and the gap becomes the new yardstick."""
        try:
            ref = float(en.enkf_filter(tr, Y, R, Q, en.settings(dict(members=MEMBERS, seed=0), ""), obs_rows=rows).log_likelihood)
        except (KeyboardInterrupt, MemoryError):
            raise
        except Exception:
            self.unchecked += 1                               # no ensemble likelihood there: cannot be checked
            return False
        if ll >= ref - self.gap - COLLAPSE:
            return False
        others = []
        for j in (1, 2):
            try:
                others.append(regime_particle_filter(tr, Y, R, Q, self.particles, self.seed + 500000 + j, obs_rows=rows).log_likelihood)
            except (KeyboardInterrupt, MemoryError):
                raise
            except Exception:
                pass
        if others and max(others) <= ll + COLLAPSE / 2:
            self.gap = ref - ll
            return False
        with open(DATA / "collapses.jsonl", "a") as f:
            f.write(json.dumps(dict(key=self.key, x=np.asarray(x, float).tolist(), particle=ll, ensemble=ref)) + "\n")
        return True

    def particle(self, x, tr, Y, R, Q, rows):
        """Per-period log of the MEAN likelihood of FILTERS[name] independent particle filters (fixed seeds): period t is
        log mean_j L_j(1..t) - log mean_j L_j(1..t-1), so each filter counts by its likelihood so far and the periods add up
        to the log mean likelihood.  A filter that fails (5% rule, or an error) has likelihood zero; None if all fail."""
        m = FILTERS[self.name]
        cum = []
        for j in range(m):
            try:
                r = regime_particle_filter(tr, Y, R, Q, self.particles, self.seed + 1000000 * j, obs_rows=rows)
                if max((n for _, n in r.failed_periods), default=0) > 0.05 * self.particles:
                    continue
                l = np.asarray(r.lik, float)
                if np.isfinite(l).all():
                    cum.append(np.cumsum(l))
            except (KeyboardInterrupt, MemoryError):
                raise
            except Exception:
                pass
        if not cum:
            return None
        cum = np.array(cum)
        top = cum.max(axis=0)
        total = top + np.log(np.exp(cum - top).sum(axis=0)) - np.log(m)
        if self.collapsed(x, tr, Y, R, Q, rows, float(total[-1])):
            return None
        return np.diff(total, prepend=0.0)

    def __call__(self, x):
        th, R = self.split(x)
        try:
            if self.method == "b":
                self.e._H0 = R.copy()
                l = self.e.log_likelihood_contributions(th)
                return None if l is None or len(l) != T else l
            tr, Q, rows, ys = problem(self.e, th)
            Y = (self.levels - ys).T
            if self.method == "a":
                return kalman(tr, rows, Y, R, Q)
            if self.method == "e":
                r = en.enkf_filter(tr, Y, R, Q, en.settings(dict(members=MEMBERS, seed=self.seed), ""), obs_rows=rows)
                return -np.asarray(r.lik, float)
            return self.particle(x, tr, Y, R, Q, rows)
        except KeyboardInterrupt:
            raise
        except MemoryError:                                  # b, nkbase told no measurement error: one point asked for 6 GB
            if self.method != "b":
                raise
            return None
        except Exception:                                    # solution or filter failure: no likelihood here
            return None


def start(P, k, variant):
    x_true = to_x(P.names, P.truth)
    if variant.startswith("truth"):
        return x_true
    d = np.random.default_rng([11, k]).standard_normal(len(x_true))
    step = np.array([0.4 if n in UNIT else 0.25 for n in P.names])
    if P.estimate_me:
        n = len(P.free)
        x_true[n:] = to_x(P.names[n:], np.sqrt(0.02 * P.var))
        step[n:] = 0.0
    return x_true + step * d


def fit(store, name, k, method, case, variant="base"):
    key = f"{name}|{k}|{method}|{case}|{variant}"
    if store.done(key):
        return
    src_key = f"{name}|{k}|e|{case if not case.endswith('-0') else case[:-1] + 'tiny'}|base"
    if variant.startswith("from-e") and src_key not in store.rows:
        print(key, "WAITS for", src_key, flush=True)            # the other worker has it: queue.sh passes over the list again
        return
    P = Problem(name, k, method, case, seed2=variant == "seed2")
    P.key = key
    CACHE.mkdir(exist_ok=True)
    ev = Cache(P, CACHE / (key.replace("|", "_") + ".jsonl"))
    n = len(P.names)
    log = lambda s: print(key, s, flush=True)
    B0, h = None, np.full(n, 1e-7)
    if variant.startswith("from-e") and "opg_x" not in store.rows[src_key]:
        src_variant, variant_used = None, "polish" if method in "cd" else "base"    # no e fit (the filter has no likelihood)
    else:
        variant_used = variant
    if variant_used.startswith("from-e"):
        src = store.rows[src_key]
        x0, B0 = np.array(src["x"]), np.array(src["opg_x"])
        se = np.sqrt(np.diag(np.linalg.pinv(B0, hermitian=True)))
        h = np.clip(0.5 * se, 1e-3, 0.2)                     # wide differences: the particle likelihood is rough
    else:
        x0 = start(P, k, variant_used)
        for shrink in range(5):                              # back towards the truth until there is a likelihood
            if ev(x0) is not None:
                break
            x0 = (x0 + to_x(P.names, P.truth)) / 2
        if method in "cd":
            h = np.full(n, 0.02)
    wall = time.time()
    r = maximise(ev, x0, h=h, B0=B0, tol=0.01 if method in "abe" else 0.2, log=log)
    if "x" in r and (method == "b" or variant_used in ("polish", "truth-polish")):   # jumps: the gradient search stalls, so go on without it
        r.update(gradient_ll=r["ll"])
        # the particle filters of the larger models cost 9 s and more per likelihood: 40 evaluations per parameter and round, one
        # round from the truth, two from the default start (on datasets 1 and 2 nothing was gained after 600 evaluations)
        cap = dict(rounds=1 if variant_used == "truth-polish" else 2, maxfev=40) if method in "cd" and name != "borrow" else {}
        r["x"], r["ll"], r["l"], r["polish_gain"] = polish(ev, r["x"], log=log, **cap)
    elif "x" in r and variant_used == "from-e-polish":             # methods c, d: one Nelder-Mead round, same draws
        r.update(gradient_ll=r["ll"])
        r["x"], r["ll"], r["l"], r["polish_gain"] = polish(ev, r["x"], width=0.1, rounds=1, maxfev=40, log=log)
    rec = dict(start_used=variant_used, polish_gain=r.get("polish_gain"), gradient_ll=r.get("gradient_ll"), pydyn=PYDYN, model=name, dataset=k, method=method, case=case, variant=variant, names=P.names, truth=P.truth.tolist(),
               binding=float(dataset(name, k)[1].mean()), status=r["status"])
    lt = ev(to_x(P.names, P.truth))
    rec["ll_truth"] = None if lt is None else float(lt.sum())
    if "x" in r:
        x = r["x"]
        th, dth = to_th(P.names, x)
        search = dict(evals=ev.n, seconds=ev.seconds, iterations=r["iterations"])
        S = scores(ev, x, r["l"], h, central=True)
        G = S @ S.T
        rec.update(estimate=th.tolist(), x=x.tolist(), ll=r["ll"], opg_x=G.tolist(), score=S.sum(axis=1).tolist(),
                   search=search, se_opg=np.where(np.diag(G) > 1e-10 * np.diag(G).max(), dth * np.sqrt(np.abs(np.diag(np.linalg.pinv(G, hermitian=True)))), np.inf).tolist())
        if method in "abe":
            H = hessian(ev, x, np.clip(0.3 * np.array(rec["se_opg"]) / np.maximum(dth, 1e-12), 2e-3, 0.05))
            # a parameter on which the likelihood does not depend at the optimum gives a zero row: no curvature-based errors
            w = None if H is None else np.linalg.eigvalsh(H)
            negdef = w is not None and bool(w.max() < -1e-13 * abs(w.min()))
            if negdef:
                V = np.linalg.inv(-H)
                rec.update(se_hess=(dth * np.sqrt(np.diag(V))).tolist(),
                           se_sandwich=(dth * np.sqrt(np.diag(V @ G @ V))).tolist())
            rec["hessian_negdef"] = None if H is None else negdef
    if method in "cd":
        f = DATA / "collapses.jsonl"
        lines = f.read_text().splitlines() if f.exists() else []
        rec.update(collapses=len({str(c["x"]) for c in map(json.loads, lines) if c["key"] == key}), unchecked=P.unchecked)
    store.add(key, **rec, evals=ev.n, failed_evals=ev.fail, seconds=ev.seconds, wall=time.time() - wall)
    log("%s ll-truth %s evals %d s %.0f" % (r["status"], None if lt is None or "ll" not in r else round(r["ll"] - lt.sum(), 2),
                                            ev.n, ev.seconds))


def main(names, ks, methods, cases="me1-1", variant="base"):
    """Every job takes a lock first, so several workers can be given the same or overlapping lists."""
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))   # two of these run side by side on 8 GB
    CACHE.mkdir(exist_ok=True)
    for k in datasets(ks):
        for name in names.split(","):
            for case in cases.split(","):
                for method in methods:
                    with open(CACHE / f"lock_{name}_{k}_{method}_{case}_{variant}", "w") as lock:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue                          # another worker has it
                        fit(Store(DATA / "fits.jsonl"), name, k, method, case, variant)     # re-read: done meanwhile?


if __name__ == "__main__":
    main(*sys.argv[1:])
