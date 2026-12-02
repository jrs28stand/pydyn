"""Long cubature run in resumable chunks; one JSON line per chunk with per-period relevant / failed counts by class.
python3 soak/cubrule/long_run.py MODEL SCALE_MULT TOTAL CHUNK OUT.jsonl [--lcp] [--level 11] [--limit 0.0]
Chunks are continued from the last level of the previous chunk (``init``; the lagged news wedges are not carried over: an approximation of one continuous run).
Shocks: ho_study.shocks (seed 4, scale CFG[model] * SCALE_MULT), the same matrix whatever the chunking."""
import sys, json, time, warnings, os
sys.path.insert(0, "soak/hoapprox"); sys.path.insert(0, "soak"); sys.path.insert(0, "soak/approx")
warnings.simplefilter("ignore")
import numpy as np, ho_study as hs
from pydyn.obc_ho import HigherOrderNews
from pydyn.obc_regime_ho import HigherOrderRegime
a = [x for x in sys.argv[1:] if not x.startswith("--")]
name, mult, total, chunk, out = a[0], float(a[1]), int(a[2]), int(a[3]), a[4]
lcp = "--lcp" in sys.argv
opt = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
level, limit = opt("--level", 11), opt("--limit", 0.0)
m = hs.load(name); sc, hz = hs.CFG.get(name, (1.0, 40))
S = hs.shocks(name, m, total, scale=sc * mult)
done, init = 0, None
if os.path.exists(out):
    for ln in open(out):
        r = json.loads(ln); done = r["t1"]; init = np.array(r["last_level"])
kw = dict(order=2, horizon=hz, check_ahead=hz, cubature=True, qmc_level=level, regions="all", cubature_failure_tolerance=0.99,
          cubature_undecided_tolerance=0.99, cubature_milp_time_limit=limit)
h = HigherOrderNews(m, obc_formulation="lcp", **kw) if lcp else HigherOrderRegime(m, **kw)
while done < total:
    t1 = min(total, done + chunk)
    t0 = time.perf_counter(); r = h.simulate(S[done:t1], init=init); dt = time.perf_counter() - t0
    init = r["with_bound"][-1]
    rec = dict(model=name, lcp=lcp, level=level, limit=limit, mult=mult, t0=done, t1=t1, sec=round(dt, 2),
               rel=r["relevant"].tolist(), a=r["dropped_a"].tolist(), b=r["dropped_b"].tolist(), c=r["dropped_c"].tolist(),
               binds=int((np.abs(r["wedges"]).max(axis=1) > 1e-10).sum()), last_level=init.tolist())
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    done = t1
    print(name, mult, done, round(dt / (t1 - rec["t0"]) * 1e3, 1), "ms/period", flush=True)
