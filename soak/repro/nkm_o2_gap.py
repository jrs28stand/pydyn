"""For every NKM order-2 (no cubature) task of the December part D: the notional-rate gap inomnot - inomlb at the deterministic steady
state, at the order-2 risky mean (fixed point of the expected path), and at the end of the expected path of horizon N, against the outcome."""
import json, sys, warnings
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from nkm_o2_common import *
from pydyn.obc_ho import HigherOrderNews
R = {}
for l in open(ROOT / "soak/results_dec/D.jsonl"):
    r = json.loads(l); R[r["i"]] = r

def gaps(h, m, params):
    ob = h.ob
    v = {n: k for k, n in enumerate(m.endo_names)} if hasattr(m, "endo_names") else None
    return v

def analyse(i, order=2, horizon=40):
    m, params, S, info = draw(i)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            h = HigherOrderNews(m, params=params, order=order, horizon=horizon, check_ahead=horizon)
        except Exception as e:
            return dict(i=i, err=type(e).__name__, name=info["name"])
    ob = h.ob
    names = list(m.endo_names)
    k = names.index("inomnot")
    lb = params[m._ip["inomlb"]]
    ys = ob.ys[k]
    # risky mean: fixed point of m2 = ghx_s m2s + c2 (pruned, zero state); total deviation at order 2 is m2 only
    n = h.n
    ist = h.ist
    G = h.ghx[ist][:, :]            # states x states (ghx rows of state variables)
    c2 = h.c2 if order == 2 else np.zeros(n)
    I = np.eye(len(ist))
    # m2 (DR order) = ghx m2s + c2 ; m2s = m2[ist]  ->  m2s = G m2s + c2[ist]
    try:
        m2s = np.linalg.solve(I - G, c2[ist])
    except np.linalg.LinAlgError:
        m2s = np.full(len(ist), np.nan)
    m2 = h.ghx @ m2s + c2
    tot = np.empty(n); tot[h.ov] = m2
    risky = ys + tot[k]
    # end of expected path (zero state, no shocks today) for horizon N
    ep = h.expected_path(np.zeros(n), np.zeros(n), np.zeros(n))
    endp = ys + ep[-1][k]
    return dict(i=i, ss=ys, lb=lb, gap_ss=ys - lb, gap_risky=risky - lb, gap_end=endp - lb, shift=risky - ys, name=info["name"])

if __name__ == "__main__":
    rows = []
    for i, r in sorted(R.items()):
        if r["model"] != "nkm_est" or r["cfg"] != "order2": continue
        a = analyse(i)
        a["pscale"] = r["pscale"]; a["res"] = r.get("err", "ok" if r.get("ok") else "?").replace("expected:", "")
        rows.append(a)
    import pickle; pickle.dump(rows, open("/tmp/nkm_gap.pkl", "wb"))
    print("res, pscale | n | gap_ss min/med/max | shift med | gap_risky min/med/max | gap_end min/med")
    import collections
    g = collections.defaultdict(list)
    for a in rows: g[(a["res"], a["pscale"])].append(a)
    for key, v in sorted(g.items()):
        f = lambda k: np.array([x.get(k, np.nan) for x in v])
        q = lambda k: "%.5f/%.5f/%.5f" % (np.nanmin(f(k)), np.nanmedian(f(k)), np.nanmax(f(k)))
        print(key, len(v), "ss", q("gap_ss"), "shift %.2e" % np.nanmedian(f("shift")), "risky", q("gap_risky"), "end", q("gap_end"))
