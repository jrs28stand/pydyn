"""A short Bayesian check: particle marginal Metropolis-Hastings with filter (d) on one dataset (fresh particle draws at each
proposal, so the chain targets the exact posterior), flat prior on the four parameters within fit.py's bounds.
mcmc.py DESIGN DATASET DRAWS.  Resumable: one CSV line per draw in mcmc_<design>_<dataset>.csv."""
import sys
from common import *
from design import truth
from fit import Setup, to_x, to_p, K, LOWER, UPPER, LOG

PARTICLES = 300


def main(design, k, draws):
    k, draws = int(k), int(draws)
    S = Setup()
    r = Store(HERE / "fits.jsonl").rows[f"{design}|{k}|d|base"]
    Y, B, R, ys = S.data(design, k, False)
    th0 = truth(design)
    C = np.linalg.cholesky(np.array(r["cov_x"]) * 2.38 ** 2 / 4)

    def post(x, seed):
        p = to_p(x)
        if np.any(p < LOWER) or np.any(p > UPPER):
            return -np.inf
        th = th0.copy()
        th[K] = p
        try:
            tr, Q, rows, _ = nkm_problem(S.e[2], th)
            return ll_pf(tr, rows, Y, R, Q, PARTICLES, seed) + float(x[LOG].sum())    # flat in the natural parameters
        except Exception:
            return -np.inf

    path = HERE / f"mcmc_{design}_{k}.csv"
    done = []
    if path.exists():
        done = [l.split(",") for l in path.read_text().splitlines()[1:]]
        done = [l for l in done if len(l) == 8]
        path.write_text("\n".join(["draw,phipi,rhos,sigs,sigi,logpost,accept,seconds"] + [",".join(l) for l in done]) + "\n")
    else:
        path.write_text("draw,phipi,rhos,sigs,sigi,logpost,accept,seconds\n")
    if done:
        x, lp = to_x(np.array(done[-1][1:5], float)), float(done[-1][5])
    else:
        x = np.array(r["x"])
        lp = post(x, 1)
    for i in range(len(done), draws):
        rng = np.random.default_rng([k, 77, i])
        t = time.process_time()
        y = x + C @ rng.standard_normal(4)
        lq = post(y, 10_000 + i)
        acc = int(np.log(rng.random()) < lq - lp)
        if acc:
            x, lp = y, lq
        with open(path, "a") as f:
            f.write(f"{i}," + ",".join(f"{v:.10g}" for v in to_p(x)) + f",{lp:.6f},{acc},{time.process_time() - t:.3f}\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
