"""QPs that start infeasible (Ain x >= bin, no equalities): general rows, one-sided box rows, and a mix."""
import numpy as np
from scipy.io import savemat
r = np.random.default_rng(5)
out = {}
k = 0
while k < 45:
    n = int(r.integers(2, 6)); m = int(r.integers(1, 7))
    M = np.round(r.standard_normal((n, n)), 2)
    H = M @ M.T + np.eye(n)
    H = (H + H.T) / 2
    q = np.round(r.standard_normal(n), 2)
    kind = k % 3
    if kind == 0:
        Ain = np.round(r.standard_normal((m, n)), 2)
    elif kind == 1:                                   # one-sided box rows (+e_j with a lower bound, -e_j with an upper bound)
        rows = []
        for j in range(n):
            e = np.zeros(n); e[j] = r.choice([-1.0, 1.0]); rows.append(e)
        Ain = np.array(rows)
    else:
        Ain = np.vstack([np.round(r.standard_normal((2, n)), 2), np.eye(n)[:1], -np.eye(n)[-1:]])
    bin_ = np.round(r.standard_normal(Ain.shape[0]) * 2 + 1, 2)
    x0 = np.round(r.standard_normal(n), 2)
    if np.all(Ain @ x0 - bin_ >= -1e-6):
        continue
    k += 1
    out[f"H{k}"] = H; out[f"q{k}"] = q.reshape(-1, 1); out[f"A{k}"] = Ain; out[f"b{k}"] = bin_.reshape(-1, 1); out[f"x0{k}"] = x0.reshape(-1, 1)
out["ncases"] = k
savemat("cases.mat", out)
