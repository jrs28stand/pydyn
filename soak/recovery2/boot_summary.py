"""Coverage and accuracy with the simulation-based correction of boot.py (transformed units), next to the sandwich.py standard errors."""
import json, sys
import numpy as np
from models import to_th
name = sys.argv[1] if len(sys.argv) > 1 else "borrow"
R = sorted((r for r in map(json.loads, open("data/boot.jsonl")) if r["model"] == name), key=lambda r: r["dataset"])
S = {r["dataset"]: r for r in map(json.loads, open("data/sandwich.jsonl")) if r["model"] == name and r["method"] == "b" and "err" in r}
N = R[0]["names"]; E = np.array([r["err"] for r in R]); sd = E.std(0, ddof=1); n = E.shape
D = [np.array(r["boot"]) - np.array(r["x"]) for r in R]
bias = np.array([d.mean(0) for d in D]); med = np.array([np.median(d, 0) for d in D]); bs = np.array([d.std(0, ddof=1) for d in D])
q = np.array([np.quantile(d, [.025, .975], axis=0) for d in D])


def show(lab, cov, width, err=None):
    extra = "" if err is None else "  mean |error| %.3f  rmse %.3f" % (np.abs(err).mean(), np.sqrt((err ** 2).mean()))
    print("%-46s cover %.2f (by dataset s.e. %.2f)  half-width/(1.96 true sd) %.2f%s" % (lab, cov.mean(), cov.mean(1).std(ddof=1) / len(cov) ** .5, np.median(np.median(width, 0) / (1.96 * sd)), extra))


for k in ("opg0", "hess", "sand", "hac"):
    s = np.array([S[r["dataset"]][k] for r in R], float); show(k, np.abs(E) < 1.96 * s, 1.96 * s, E if k == "opg0" else None)
show("simulated s.e., no bias correction", np.abs(E) < 1.96 * bs, 1.96 * bs)
show("bias corrected (mean), simulated s.e.", np.abs(E - bias) < 1.96 * bs, 1.96 * bs, E - bias)
show("bias corrected (median), simulated s.e.", np.abs(E - med) < 1.96 * bs, 1.96 * bs, E - med)
show("basic interval (quantiles)", (E > q[:, 0]) & (E < q[:, 1]), (q[:, 1] - q[:, 0]) / 2)
h = np.array([S[r["dataset"]]["hac"] for r in R], float); show("bias corrected (mean), hac s.e.", np.abs(E - bias) < 1.96 * h, 1.96 * h, E - bias)
print("\n%-8s true bias  simulated bias (mean over datasets)  true sd  simulated s.e.  |error| before / after" % "")
for i, x in enumerate(N):
    print("%-8s %8.3f %12.3f %27.3f %12.3f %16.3f / %.3f" % (x, E[:, i].mean(), bias[:, i].mean(), sd[i], np.median(bs[:, i]), np.abs(E[:, i]).mean(), np.abs(E[:, i] - bias[:, i]).mean()))
