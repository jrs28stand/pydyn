"""Why is `importance` worse than `gaussian` on bf dataset 1?  bf order 1, measurement error 1%, parameter vectors 0, 2, 5.

The ensemble's update does not depend on the density used for the likelihood, so the two sources of error in `importance`
separate: (i) the sampler (one draw per member, four search steps), found by replacing it at every period with the average
of many independent, longer searches over the same members; (ii) what is left, the ensemble itself (its members after
Gaussian updates are not draws from the true filtering distribution).  Per period, against the particle filter (4,000).
Resumable: bf_check.jsonl (one line per vector and method)."""
import sys

from common import *
from study1 import noisy

K, store = 12, Store(HERE / "bf_check.jsonl")
m = model(BF, extra_args=("output=second",))
d = loadmat(REF / "occest_bf_data.mat", squeeze_me=True)
data = np.column_stack([d["q"], d["r"]])
e = OccbinEstimation(m, data={v: data[:, j] for j, v in enumerate(m.varobs)}, nobs=100, first_obs=1,
                     posterior_sampling_method="random_walk_metropolis_hastings", posterior_sampler_options=(),
                     estimate_initial_states_endogenous_prior=False, obc_filter="enkf", obc_method="news", obc_order=1)


def problem(q):
    tr, _Y, _H, Q, ob = ee.occbin_problem(e, q)
    return tr, tr.obs_rows_of(e._obs_decl), Q


th = np.array(e.x0, float)
tr, rows, Q = problem(th)
Y, B, rng = simulate(tr, rows, Q, 301, 100)
Y, R = noisy(Y, 0.01, rng)
gen = np.random.default_rng(11)
thetas = [th] + [th * np.exp(.04 * gen.standard_normal(th.size)) for _ in range(6)]
names = list(e.names)
own = en._importance_logpdf
ESS = []


def precise(trans, X, y, rows_, H, rootQ, fixed, chunk=5000, K=K):
    """The mean of K independent importance estimates (8 search steps, a quarter of the draws from the shock law)."""
    rg = np.random.default_rng(len(ESS) + 100)
    L = np.linalg.cholesky(H)
    W = []
    for _ in range(K):
        U, lq = en._guided(trans, X, y, rows_, H, rootQ, rg, 0.25, 1.3, 8, chunk)
        Xn, failed = trans.step(X, U)
        v = np.linalg.solve(L, y[:, None] - Xn[rows_])
        lw = -0.5 * ((v * v).sum(axis=0) + y.size * en._LOG2PI) - np.log(np.diag(L)).sum() + lq
        if failed is not None:
            lw[failed] = -np.inf
        W.append(lw)
    lw = np.concatenate(W)
    mx = lw.max()
    w = np.exp(lw - mx)
    per = w.reshape(K, -1).mean(axis=1)
    ESS.append((float(w.sum() ** 2 / (w * w).sum() / w.size), float(per.std(ddof=1) / per.mean() / np.sqrt(K))))
    return float(mx + np.log(w.mean()))


print("parameters", names, "\n" + "\n".join(f"vector {i}: / truth {np.round(thetas[i] / th, 3).tolist()}" for i in (2, 5)))
for i in (0, 2, 5):
    tr, rows, Q = problem(thetas[i])
    for method in ("particle", "gaussian", "importance", "precise"):
        key = f"{i}|{method}"
        if store.done(key):
            continue
        ESS.clear()
        t = time.process_time()
        if method == "particle":
            r = regime_particle_filter(tr, Y, R, Q, 4000, 71, obs_rows=rows)
            extra = dict(binding=r.binding_share.tolist(), state_mean=r.filtered[:, rows].tolist())
        else:
            en._importance_logpdf = precise if method == "precise" else own
            r = en.enkf_filter(tr, Y, R, Q, en.settings(dict(members=400, seed=0,
                                density="gaussian" if method == "gaussian" else "importance"), ""), obs_rows=rows)
            en._importance_logpdf = own
            extra = dict(state_mean=r.filtered[:, rows].tolist(), mc=ESS[:])
        lik = np.asarray(r.lik, float)
        lik = lik if method == "particle" else -lik
        store.add(key, theta=i, method=method, ll=float(r.log_likelihood), lik=lik.tolist(),
                  seconds=time.process_time() - t, **extra)
        print(key, round(float(r.log_likelihood), 2), "s %.0f" % (time.process_time() - t), flush=True)
