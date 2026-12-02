"""Survey: for every NKM (nkm_est) part-D task, the parameters that moved, the steady-state / risky-mean policy rate against the bound,
and the outcome recorded in soak/results_dec/D.jsonl."""
import json, sys, warnings
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from nkm_o2_common import *
R = {}
for l in open(ROOT / "soak/results_dec/D.jsonl"):
    r = json.loads(l); R[r["i"]] = r
from pydyn.obc_ho import HigherOrderNews
rows = []
for i, r in sorted(R.items()):
    if r["model"] != "nkm_est": continue
    m, params, S, info = draw(i)
    pn = list(m._ip)
    p = lambda n: params[m._ip[n]]
    out = dict(i=i, cfg=r["cfg"], pscale=r["pscale"], sscale=r["sscale"], res=r.get("err", "ok" if r.get("ok") else "?"),
               inomlb=p("inomlb"), beta=p("beta"), gbar=p("gbar"), pibar=p("pibar"), sbar=p("sbar"))
    rows.append(out)
import pickle; pickle.dump(rows, open("/tmp/nkm_survey.pkl", "wb"))
import collections
for k in ("ok", "horizon", "Steady"):
    sel = [x for x in rows if (k in x["res"] or (k == "ok" and x["res"] == "ok")) and x["pscale"] > 0]
    if not sel: continue
    print(k, len(sel))
    for key in ("inomlb", "beta", "gbar", "pibar", "sbar"):
        v = np.array([x[key] for x in sel]); print("  ", key, "min %.5f med %.5f max %.5f" % (v.min(), np.median(v), v.max()))
