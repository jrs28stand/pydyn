"""Study 1: the ensemble filter's two densities ('gaussian', 'importance') against an arbiter, on simulated data.

Arbiter: nk_occ.mod the exact likelihood on a grid (one state); NKM and bf the particle filter (4000 particles, two seeds);
the linear cell also the Kalman filter.  Resumable: one JSON line per likelihood in study1.jsonl.

study1.py [group ...]   groups: zero linear nk nkm bf regime members never (default: all)"""
import sys
from common import *

store = Store(HERE / "study1.jsonl")
SEEDS = range(3)                    # the first cells run have seeds 0-4
PF_REF = 4000
ESS = []                            # effective sample size (share of members) of every period of the last importance run


def _importance_with_ess(trans, X, y, rows, H, rootQ, fixed, chunk=5000):
    """enkf._importance_logpdf, the same arithmetic, which also records the effective sample size of its weights."""
    U, lq = en._guided(trans, X, y, rows, H, rootQ, None, 0.1, 1.2, 4, chunk, fixed=fixed)
    Xn, failed = trans.step(X, U)
    L = np.linalg.cholesky(H)
    e = np.linalg.solve(L, y[:, None] - Xn[rows])
    lw = -0.5 * ((e * e).sum(axis=0) + y.size * en._LOG2PI) - np.log(np.diag(L)).sum() + lq
    if failed is not None:
        lw[failed] = -np.inf
    mx = lw.max()
    if not np.isfinite(mx):
        raise en.EnKFError("the importance-sampling density is zero", "density")
    w = np.exp(lw - mx)
    ESS.append(float(w.sum() ** 2 / (w * w).sum() / w.size))
    return float(mx + np.log(w.mean()))


en._importance_logpdf = _importance_with_ess


def grid_exact(tr, rows, Y, R, rho, sig, G=3001, L=10):
    """Exact log likelihood of nk_occ.mod: the observables are a function of a_t, an AR(1)."""
    sda = sig / np.sqrt(1 - rho ** 2)
    a = np.linspace(-L, L, G) * sda
    da = a[1] - a[0]
    u = (a / sig)[None]
    X, f = tr.step(np.zeros((tr.dim, G)), u)
    assert f is None or not f.any()
    g = X[rows]
    p = np.exp(-.5 * (a / sda) ** 2) / sda / np.sqrt(2 * np.pi)
    K = np.exp(-.5 * ((a[:, None] - rho * a[None]) / sig) ** 2) / sig / np.sqrt(2 * np.pi) * da
    ll = 0.0
    for y in Y.T:
        pr, o = K @ p, np.isfinite(y)
        if o.any():
            v = np.diag(R)[o]
            l = -.5 * ((y[o, None] - g[o]) ** 2 / v[:, None]).sum(0) - .5 * np.log(2 * np.pi * v).sum()
            lp = l + np.log(pr + 1e-300)
            mx = lp.max()
            q = np.exp(lp - mx)
            z = q.sum() * da
            ll += mx + np.log(z)
            p = q / z
        else:
            p = pr
    return float(ll)


def noisy(Y, share, rng):
    R = np.diag(share * Y.var(axis=1))
    return Y + np.sqrt(np.diag(R))[:, None] * rng.standard_normal(Y.shape), R


def one(cell, i, method, N, s, f, meta):
    GUIDE.clear()
    t = time.process_time()
    try:
        v, err = f(), ""
    except Exception as exc:                       # recorded: failures are part of the result
        v, err = None, f"{type(exc).__name__}: {exc}"
    store.add(f"{cell}|{i}|{method}|{N}|{s}", cell=cell, theta=i, method=method, members=N, seed=s, ll=v, error=err,
              seconds=time.process_time() - t,
              **(dict(unguided=GUIDE[-1][0], ess_share=GUIDE[-1][1]) if GUIDE else {}), **meta)


def run_cell(cell, probs, meta, members=(400,), seeds=SEEDS, ref="pf", ref_seeds=(71, 72), ref_particles=PF_REF):
    """``probs``: list of (tr, rows, Y, R, Q, extra) for the parameter vectors, the first being the truth."""
    for i, (tr, rows, Y, R, Q, extra) in enumerate(probs):
        jobs = []
        if ref == "pf":
            jobs += [("ref", 0, s, lambda s=s: ll_pf(tr, rows, Y, R, Q, ref_particles, s)) for s in ref_seeds]
        elif ref == "grid":
            jobs += [("ref", 0, 0, lambda: grid_exact(tr, rows, Y, R, *extra))]
        elif ref == "given":
            jobs += [("ref", 0, 0, lambda: extra)]
        for N in members:
            for s in seeds:
                for dens in ("gaussian", "importance"):
                    jobs.append((dens, N, s, lambda N=N, s=s, d=dens: ll_enkf(tr, rows, Y, R, Q, members=N, seed=s, density=d)))
        for method, N, s, f in jobs:
            key = f"{cell}|{i}|{method}|{N}|{s}"
            if store.done(key):
                continue
            one(cell, i, method, N, s, f, meta)
        if ref == "pf":                          # the two arbiter runs disagree: two more, the report takes the median
            a, b = (store.rows[f"{cell}|{i}|ref|0|{s}"]["ll"] for s in ref_seeds)
            z = [store.rows.get(f"{cell}|0|ref|0|{s}", {}).get("ll") for s in ref_seeds]
            if None not in (a, b, *z) and abs((a - z[0]) - (b - z[1])) > 1.0:
                for s in (73, 74):
                    for j in (0, i):
                        if not store.done(f"{cell}|{j}|ref|0|{s}"):
                            t_, r_, Y_, R_, Q_, _ = probs[j]
                            one(cell, j, "ref", 0, s, lambda: ll_pf(t_, r_, Y_, R_, Q_, ref_particles, s), meta)
    if not store.done(f"{cell}|ess"):
        tr, rows, Y, R, Q, _ = probs[0]
        ESS.clear()
        try:
            ll_enkf(tr, rows, Y, R, Q, members=400, seed=0, density="importance")
        except Exception:
            pass
        if ESS:
            store.add(f"{cell}|ess", cell=cell, theta=0, method="ess", members=400, seed=0, ll=None, seconds=0.0,
                      ess_min=min(ESS), ess_median=float(np.median(ESS)), **meta)
    print("done", cell, meta, flush=True)


# ------------------------------------------------------------------------------------------ nk_occ
def nk_cells(order, dataset, share, sig=0.006, members=(400,), tag="nk"):
    cell = f"{tag}|o{order}|d{dataset}|me{share}|sig{sig}"
    m = model(REF / "dynareobc_octave/nk_occ.mod")
    P, names = np.array(Occbin(m).params, float), list(m.param_names)

    def make(**ch):
        p = P.copy()
        base = dict(sig=sig)
        base.update(ch)
        for k, v in base.items():
            p[names.index(k)] = v
        tr = en.EngineTransition(build_engine(Occbin(m, p), dict(obc_method="news", obc_order=order)))
        return tr, tr.obs_rows_of([m._ie[v] for v in ("c", "pi")]), p[names.index("rho")], p[names.index("sig")]
    tr, rows, _, _ = make()
    Y, B, rng = simulate(tr, rows, np.eye(1), 500 + dataset, 150)
    Y, R = noisy(Y, share, rng)
    probs = []
    for ch in ({}, dict(rho=.82), dict(rho=.78), dict(sig=1.05 * sig), dict(phi=1.56), dict(kappa=.104), dict(phiy=.27)):
        t_, r_, rho, s = make(**ch)
        probs.append((t_, r_, Y, R, np.eye(1), (rho, s)))
    run_cell(cell, probs, dict(model="nk", order=order, dataset=dataset, me=share, binding=float(B.mean())),
             members=members, ref="grid")


# ------------------------------------------------------------------------------------------ NKM
def nkm_problem_set(order, freq, dataset, share, form="lcp"):
    """Data and the seven parameter vectors of an NKM cell."""
    e = nkm_est(obc_filter="enkf", obc_method="news", obc_order=order, obc_formulation=form)
    th = nkm_truth()
    th[7] *= dict(rare=1.0, freq=2.2)[freq]
    tr, Q, rows, ys = nkm_problem(e, th)
    band = dict(rare=(0.02, 0.10), freq=(0.17, 0.35))[freq]          # datasets are chosen by their share of bound periods
    found, seed = 0, 200
    while True:
        seed += 1
        Y, B, rng = simulate(tr, rows, Q, seed, 120)
        if band[0] <= B.mean() <= band[1]:
            if found == dataset:
                break
            found += 1
    Y, R = noisy(Y, share, rng)
    gen = np.random.default_rng(11)
    ths = [th] + [th * np.exp(.04 * gen.standard_normal(9)) for _ in range(6)]
    probs = []
    for q in ths:
        t_, Q_, r_, _ = nkm_problem(e, q)
        probs.append((t_, r_, Y, R, Q_, None))
    return dict(probs=probs, thetas=ths, binding=float(B.mean()), bound=B, data_seed=seed)


def nkm_cells(order, freq, dataset, share, form="lcp", members=(400,), tag="nkm"):
    cell = f"{tag}|o{order}|{freq}|d{dataset}|me{share}|{form}"
    C = nkm_problem_set(order, freq, dataset, share, form)
    run_cell(cell, C["probs"], dict(model="nkm", order=order, freq=freq, dataset=dataset, me=share, form=form,
                                    binding=C["binding"], data_seed=C["data_seed"]), members=members)


# ------------------------------------------------------------------------------------------ bf
def bf_cells(order, dataset, share):
    cell = f"bf|o{order}|d{dataset}|me{share}"
    m = model(BF, extra_args=("output=second",))
    d = loadmat(REF / "occest_bf_data.mat", squeeze_me=True)
    data = np.column_stack([d["q"], d["r"]])
    e = OccbinEstimation(m, data={v: data[:, j] for j, v in enumerate(m.varobs)}, nobs=100, first_obs=1,
                         posterior_sampling_method="random_walk_metropolis_hastings", posterior_sampler_options=(),
                         estimate_initial_states_endogenous_prior=False, obc_filter="enkf", obc_method="news", obc_order=order)

    def problem(q):
        tr, _Y, _H, Q, ob = ee.occbin_problem(e, q)
        return tr, tr.obs_rows_of(e._obs_decl), Q
    th = np.array(e.x0, float)
    tr, rows, Q = problem(th)
    Y, B, rng = simulate(tr, rows, Q, 300 + dataset, 100)
    Y, R = noisy(Y, share, rng)
    gen = np.random.default_rng(11)
    probs = []
    for q in [th] + [th * np.exp(.04 * gen.standard_normal(th.size)) for _ in range(6)]:
        t_, r_, Q_ = problem(q)
        probs.append((t_, r_, Y, R, Q_, None))
    # bf is by far the slowest (the importance density takes 20 s); its arbiter noise is small (0.04 to 0.15 with 4000
    # particles), so cells not yet begun use 2000 particles and two seeds of the ensemble filter
    begun = store.done(f"{cell}|0|ref|0|71")
    run_cell(cell, probs, dict(model="bf", order=order, dataset=dataset, me=share, binding=float(B.mean())),
             seeds=range(3) if begun else range(2), ref_particles=PF_REF if begun else 2000)


# ------------------------------------------------------------------------------------------ bound never binds / linear
def never_cells(order, dataset, share):
    """NKM with small risk-premium and technology shocks, so that the bound never binds.  At order 1 the model is then linear
    and the Kalman filter is exact."""
    cell = f"never|o{order}|d{dataset}|me{share}"
    e = nkm_est(obc_filter="enkf", obc_method="news", obc_order=order, obc_formulation="lcp")
    th = nkm_truth()
    th[6] *= 0.3
    th[7] *= 0.2
    tr, Q, rows, ys = nkm_problem(e, th)
    Y, B, rng = simulate(tr, rows, Q, 400 + dataset, 120)
    assert not B.any()
    Y, R = noisy(Y, share, rng)
    gen = np.random.default_rng(11)
    probs = []
    for q in [th] + [th * np.exp(.04 * gen.standard_normal(9)) for _ in range(6)]:
        t_, Q_, r_, _ = nkm_problem(e, q)
        extra = kalman(t_, r_, Y, R, Q_) if order == 1 else None
        probs.append((t_, r_, Y, R, Q_, extra))
    run_cell(cell, probs, dict(model="never", order=order, dataset=dataset, me=share, binding=0.0),
             ref="given" if order == 1 else "pf")


def kalman(tr, rows, Y, R, Q):
    """Exact Kalman filter of the unconstrained first-order model of the news transition ``tr``."""
    h = tr.h
    od = np.argsort(h.ov)[np.asarray(rows) - (tr.blocks - 1) * tr.n]
    F, G, Z, Zu, P = h.ghxs, h.ghus, h.ghx[od], h.ghu[od], tr.P0s
    a, ll = np.zeros(F.shape[0]), 0.0
    for y in Y.T:
        o = np.flatnonzero(np.isfinite(y))
        S = Z @ P @ Z.T + Zu @ Q @ Zu.T + R
        C = F @ P @ Z.T + G @ Q @ Zu.T
        Pn = F @ P @ F.T + G @ Q @ G.T
        v = y - Z @ a
        a, P = F @ a, Pn
        if o.size:
            So = S[np.ix_(o, o)]
            K = np.linalg.solve(So, C[:, o].T).T
            ll -= .5 * (v[o] @ np.linalg.solve(So, v[o]) + np.linalg.slogdet(2 * np.pi * So)[1])
            a, P = a + K @ v[o], P - K @ C[:, o].T
    return float(ll)


def linear_cells(dataset, share):
    """A linear model outright (no constraint code at all): the unconstrained first-order rule of NKM in
    ``enkf.LinearTransition``, against the Kalman filter."""
    cell = f"linear|d{dataset}|me{share}"
    from scipy.linalg import solve_discrete_lyapunov
    e = nkm_est(obc_filter="enkf", obc_method="news", obc_order=1, obc_formulation="lcp")

    def make(q):
        tr, Q, rows, _ = nkm_problem(e, q)
        h = tr.h
        F = np.zeros((tr.n, tr.n))
        F[:, h.ist] = h.ghx
        P0 = solve_discrete_lyapunov(F, h.ghu @ Q @ h.ghu.T)
        od = np.argsort(h.ov)[np.asarray(rows) - (tr.blocks - 1) * tr.n]
        return en.LinearTransition(F, h.ghu, (P0 + P0.T) / 2, od), od, Q
    th = nkm_truth()
    tr, rows, Q = make(th)
    Y, _, rng = simulate_linear(tr, rows, Q, 600 + dataset, 120)
    Y, R = noisy(Y, share, rng)
    gen = np.random.default_rng(11)
    probs = []
    for q in [th] + [th * np.exp(.04 * gen.standard_normal(9)) for _ in range(6)]:
        t_, r_, Q_ = make(q)
        probs.append((t_, r_, Y, R, Q_, kalman_full(t_, r_, Y, R, Q_)))
    run_cell(cell, probs, dict(model="linear", order=1, dataset=dataset, me=share, binding=0.0), ref="given")


def simulate_linear(tr, rows, Q, seed, T, burn=100):
    rng = np.random.default_rng(seed)
    L, x, Y = en.sym_root(Q), np.zeros(tr.dim), []
    for t in range(burn + T):
        x = tr.T @ x + tr.R @ (L @ rng.standard_normal(L.shape[0]))
        if t >= burn:
            Y.append(x[rows])
    return np.array(Y).T, None, rng


def kalman_full(tr, rows, Y, R, Q):
    F, G = tr.T, tr.R
    a, P, ll = np.zeros(tr.dim), tr._root0 @ tr._root0, 0.0
    for y in Y.T:
        a, P = F @ a, F @ P @ F.T + G @ Q @ G.T
        o = np.flatnonzero(np.isfinite(y))
        if o.size:
            r = rows[o]
            S = P[np.ix_(r, r)] + R[np.ix_(o, o)]
            v = y[o] - a[r]
            K = np.linalg.solve(S, P[r]).T
            ll -= .5 * (v @ np.linalg.solve(S, v) + np.linalg.slogdet(2 * np.pi * S)[1])
            a, P = a + K @ v, P - K @ P[r]
    return float(ll)


def zero_me():
    """No measurement error on one series (inflation): what each density does."""
    if store.done("zero|0|gaussian|400|0"):
        return
    e = nkm_est(obc_filter="enkf", obc_method="news", obc_order=2, obc_formulation="lcp")
    tr, Q, rows, ys = nkm_problem(e, nkm_truth())
    Y, B, rng = simulate(tr, rows, Q, 5, 120)
    R = np.diag(.01 * Y.var(axis=1))
    R[2, 2] = 0.0
    Y = Y + np.sqrt(np.diag(R))[:, None] * rng.standard_normal(Y.shape)
    for dens in ("gaussian", "importance"):
        try:
            v, err = ll_enkf(tr, rows, Y, R, Q, density=dens), ""
        except Exception as exc:
            v, err = None, f"{type(exc).__name__}: {exc}"
        store.add(f"zero|0|{dens}|400|0", cell="zero", method=dens, ll=v, error=err, model="zero")
        print(dens, v, err, flush=True)


def main(groups):
    if "zero" in groups:
        zero_me()
    if "linear" in groups:
        for d in range(3):
            for share in (0.01, 0.05):
                linear_cells(d, share)
    for d in range(3):                                    # one dataset of every model before the next
        for share in (0.01, 0.05):
            for order in (1, 2):
                if "never" in groups and share == 0.01:
                    never_cells(order, d, share)
                if "nk" in groups:
                    nk_cells(order, d, share)
                if "nkm" in groups:
                    for freq in ("rare", "freq"):
                        nkm_cells(order, freq, d, share)
                if "bf" in groups:
                    bf_cells(order, d, share)
            if d == 0 and share == 0.01:
                if "regime" in groups:
                    nkm_cells(2, "freq", 0, 0.01, form="regime", tag="regime")
                if "members" in groups:
                    nkm_cells(2, "freq", 0, 0.01, members=(200, 400, 1000), tag="members")
    if "never" in groups:                                 # a second never-binding case on the small model
        for d in range(3):
            for order in (1, 2):
                nk_cells(order, d, 0.01, sig=0.001, tag="nknever")


if __name__ == "__main__":
    main(sys.argv[1:] or ["zero", "linear", "nk", "nkm", "bf", "regime", "members", "never"])
