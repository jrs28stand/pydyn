"""Method b on borrow with a proposal tuned on its own draws (mcmc.py takes the curvature of the e fit): start at the best b fit, three
tuning rounds of 5,000 draws, then 40,000.  bchain.py K"""
import json, sys
from fit2 import *
k = int(sys.argv[1])
P = Problem("borrow", k, "b", "me1-1"); n = len(P.names)
F = [r for r in map(json.loads, open("data/fits.jsonl")) if r["model"] == "borrow" and r["dataset"] == k and r["case"] == "me1-1"]
b = max((r for r in F if r["method"] == "b" and r.get("ll") is not None), key=lambda r: r["ll"])
e = next(r for r in F if r["method"] == "e" and r["variant"] == "base")
C = np.linalg.pinv(np.array(e["opg_x"]), hermitian=True); scale = 2.38 ** 2 / n


def post(x):
    l = P(x)
    if l is None:
        return -np.inf
    _, d = to_th(P.names, x)
    return float(np.sum(l) + np.log(np.abs(d)).sum())


def ess(z):
    z = z - z.mean(); m = len(z); f = np.fft.rfft(z, 2 * m); a = np.fft.irfft(f * f.conj())[:m]; a /= a[0]
    t = 1.0
    for j in range(1, m - 1, 2):
        if a[j] + a[j + 1] < 0:
            break
        t += 2 * (a[j] + a[j + 1])
    return m / t


rng = np.random.default_rng([29, k]); x = np.array(b["x"]); lp = post(x)
for stage, N in (("tune", 5000), ("tune", 5000), ("tune", 5000), ("run", 40000)):
    w, V = np.linalg.eigh((C + C.T) / 2 * scale); L = V * np.sqrt(np.clip(w, 0, 0.25))
    X, acc = np.empty((N, n)), 0
    for i in range(N):
        y = x + L @ rng.standard_normal(n); q = post(y)
        if np.log(rng.random()) < q - lp:
            x, lp, acc = y, q, acc + 1
        X[i] = x
    print(k, stage, "acceptance %.3f" % (acc / N), "best lp %.1f" % lp, flush=True)
    if stage == "tune":
        C = np.cov(X[N // 5:].T) + 1e-10 * np.eye(n); scale *= 0.5 if acc / N < 0.1 else 1.5 if acc / N > 0.4 else 1.0
th = np.array([to_th(P.names, z)[0] for z in X]); lo, hi = np.quantile(th, [.025, .975], axis=0)
E = [ess(X[:, j]) for j in range(n)]
print(k, "ess min %.0f median %.0f" % (min(E), np.median(E)), "median |mean/truth-1| %.1f%%" % (100 * np.median(abs(th.mean(0) / P.truth - 1))), "cover %.2f" % np.mean((lo < P.truth) & (P.truth < hi)), dict(zip(P.names, (th.mean(0) / P.truth - 1).round(2))), flush=True)
