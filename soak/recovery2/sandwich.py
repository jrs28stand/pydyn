"""Can the intervals of the misspecified filters be repaired?  Per fit (main case), local quadratic regression of the per-period log
densities on points around the estimate (jumps are smoothed over): H = Hessian, scores s_t.  Standard errors in transformed units:
  hess H^-1;  opg (sum s s')^-1;  sand H^-1 G H^-1, G = sum s s';  hac: G with Newey-West weights (8 lags).
sandwich.py MODEL METHODS -> data/sandwich.jsonl"""
import json, subprocess, sys
from fit2 import *
name, methods = sys.argv[1], sys.argv[2]
subprocess.run([sys.executable, "pick.py", "me1-1", "/tmp/pk.jsonl"], check=True, stdout=subprocess.DEVNULL)
out = open(__import__("os").environ.get("SAND_OUT", DATA / "sandwich.jsonl"), "a")
for r in map(json.loads, open("/tmp/pk.jsonl")):
    if r["model"] != name or r["method"] not in methods:
        continue
    P = Problem(name, r["dataset"], r["method"], "me1-1")
    x, n = np.array(r["x"]), len(r["x"])
    G0 = np.array(r["opg_x"]); w, V = np.linalg.eigh((G0 + G0.T) / 2)
    L = V / np.sqrt(np.maximum(w, 1 / 0.25))                         # one standard error at most 0.5 in transformed units
    m = 1 + n + n * (n + 1) // 2; N = 4 * m
    rng = np.random.default_rng([31, r["dataset"]]); iu = np.triu_indices(n)
    Z, Y = [], []
    for z in rng.standard_normal((2 * N, n)) :
        z = z * min(1.0, 2.5 * np.sqrt(n) / np.linalg.norm(z)) * 1.0
        l = P(x + L @ z)
        if l is not None and np.sum(l) > r["ll"] - 60 - 3 * n:
            Z.append(z); Y.append(l)
        if len(Z) == N:
            break
    if len(Z) < 1.5 * m:
        out.write(json.dumps(dict(model=name, method=r["method"], dataset=r["dataset"], failed=len(Z))) + "\n"); out.flush(); continue
    Z, Y = np.array(Z), np.array(Y)
    X = np.column_stack([np.ones(len(Z)), Z, Z[:, iu[0]] * Z[:, iu[1]]])
    c = np.linalg.lstsq(X, Y, rcond=None)[0]
    S = c[1:1 + n]; q = c[1 + n:].sum(axis=1)
    H = np.zeros((n, n)); H[iu] = q; H = -(H + H.T)                       # minus second derivative of the sum
    S = S - S.mean(axis=1, keepdims=True)
    G = S @ S.T; K = G.copy()
    for j in range(1, 9):
        g = S[:, j:] @ S[:, :-j].T; K += (1 - j / 9) * (g + g.T)
    ev = np.linalg.eigvalsh(H); ok = ev.min() > 0
    rec = dict(model=name, method=r["method"], dataset=r["dataset"], names=r["names"], negdef=bool(ok), eig=ev.min(),
               err=(x - to_x(P.names, P.truth)).tolist(), used=len(Z), fit=float(1 - np.var(Y.sum(1) - X @ c.sum(1)) / np.var(Y.sum(1))))
    w2, V2 = np.linalg.eigh(H); w2 = np.maximum(w2, float(__import__("os").environ.get("FLOOR", 0.05)))                  # flat or upward directions: at most 4.5 opg s.e.
    Hi = V2 / w2 @ V2.T
    for lab, C in (("hess", Hi), ("opg", np.linalg.pinv(G)), ("sand", Hi @ G @ Hi), ("hac", Hi @ K @ Hi)):
        rec[lab] = np.sqrt(np.maximum(np.diag(L @ C @ L.T), 0)).tolist()
    rec["opg0"] = (np.array(r["se_opg"]) / np.array([to_th(P.names, x)[1]]).ravel()).tolist()
    out.write(json.dumps(rec) + "\n"); out.flush()
