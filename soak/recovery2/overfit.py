"""Does a particle estimate beat the truth only on the draws it was fitted on?  Log likelihood at the truth, at the e
estimate and at the d estimate with filter seeds NOT used in the fit: overfit.py MODEL KEY_OF_D_FIT GROUPS"""
import sys
from fit2 import *

name, key, G = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = {}
for l in open(DATA / "fits.jsonl"):
    r = json.loads(l.replace("-Infinity", "null"))
    rows[r["key"]] = r
d, e = rows[key], rows[f"{name}|1|e|me1-1|base"]
P = Problem(name, 1, "d", "me1-1")
P.key = "overfit"
pts = dict(truth=to_x(P.names, P.truth), e=np.array(e["x"]), d=np.array(d["x"]))
base = P.seed
out = {k: [] for k in pts}
for g in range(G):
    P.seed = base + 7000 + 13 * g
    for k, x in pts.items():
        v = P(x)
        out[k].append(None if v is None else float(np.sum(v)))
P.seed = base
v = {k: (None if (l := P(x)) is None else float(np.sum(l))) for k, x in pts.items()}
rec = dict(key=key, filters=FILTERS[name], fitted_draws=v, other_draws=out, pydyn=PYDYN)
print(json.dumps(rec))
open(DATA / "overfit.jsonl", "a").write(json.dumps(rec) + "\n")
