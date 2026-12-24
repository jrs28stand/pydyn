"""Random-walk Metropolis on one dataset (order-2 bound model; flat priors on the natural parameters inside their bounds):
mcmc.py MODEL K METHOD DRAWS [CASE]   METHOD b, e (fixed draws) or d (pseudo-marginal: new filter seeds at every proposal).
The proposal is 2.38^2/n times the inverse outer product of scores of the e fit (method d: of the d fit) in data/fits.jsonl.  The chain is appended
to data/mcmc_{model}_{k}_{method}_{case}.jsonl and a rerun carries on from its last line."""
import sys
from fit2 import *

name, k, method, N = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
case = sys.argv[5] if len(sys.argv) > 5 else "me1-1"
rows = {}
for line in open(DATA / "fits.jsonl"):
    r = json.loads(line.replace("-Infinity", "null"))
    rows[r["key"]] = r
e = rows.get(f"{name}|{k}|d|{case}|from-e-polish") if method == "d" else None     # the particle posterior is narrower
e = e or rows[f"{name}|{k}|e|{case}|base"]
P = Problem(name, k, method, case)
P.key = f"mcmc|{name}|{k}|{method}|{case}"
n = len(P.names)
assert e["names"] == P.names, "the e fit estimated another set of parameters"
C = 2.38 ** 2 / n * np.linalg.pinv(np.array(e["opg_x"]), hermitian=True)
w, V = np.linalg.eigh((C + C.T) / 2)
L = V * np.sqrt(np.clip(w, 0, 0.25))                       # weak directions: steps of at most 0.5 in transformed units
base = P.seed


def post(x, i):
    if method == "d":
        P.seed = base + 97 * (i + 1)
    l = P(x)
    if l is None:
        return -np.inf
    _, dth = to_th(P.names, x)
    return float(np.sum(l) + np.log(np.abs(dth)).sum())


path = DATA / f"mcmc_{name}_{k}_{method}_{case}.jsonl"
done = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
if done:
    x, lp, start_at = np.array(done[-1]["x"]), done[-1]["lp"], done[-1]["i"] + 1
else:
    x, start_at = np.array(e["x"]), 0
    lp = post(x, -1)
t = time.time()
with open(path, "a") as f:
    for i in range(start_at, N):
        rng = np.random.default_rng([23, k, i])
        y = x + L @ rng.standard_normal(n)
        q = post(y, i)
        a = bool(np.log(rng.random()) < q - lp)
        if a:
            x, lp = y, q
        f.write(json.dumps(dict(i=i, x=x.tolist(), lp=lp, a=a)) + "\n")
        f.flush()
acc = [json.loads(s)["a"] for s in path.read_text().splitlines()]
print(f"{P.key}: {len(acc)} draws, acceptance {np.mean(acc):.2f}, {(time.time() - t) / max(N - start_at, 1):.3f} s per new draw, "
      f"collapses checked against the ensemble filter, unchecked {P.unchecked}")
