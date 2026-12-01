"""Effect on the simulated path of skipping the integer search (cubature_milp_time_limit=0) against the old default 0.1 s.
python3 soak/cubrule/skip_effect.py MODEL LEVEL T [--lcp]"""
import sys, json, warnings, time
sys.path.insert(0, "soak/hoapprox"); sys.path.insert(0, "soak"); sys.path.insert(0, "soak/approx")
warnings.simplefilter("ignore")
import numpy as np, ho_study as hs
from pydyn.obc_ho import HigherOrderNews
from pydyn.obc_regime_ho import HigherOrderRegime
name, lv, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); lcp = "--lcp" in sys.argv
m = hs.load(name); S = hs.shocks(name, m, T); hz = hs.CFG.get(name, (1, 40))[1]
res = {}
for lim in (0.0, 0.1):
    kw = dict(order=2, horizon=hz, check_ahead=hz, cubature=True, qmc_level=lv, regions="all", cubature_failure_tolerance=0.99, cubature_undecided_tolerance=0.99, cubature_milp_time_limit=lim)
    h = HigherOrderNews(m, obc_formulation="lcp", **kw) if lcp else HigherOrderRegime(m, **kw)
    t = time.perf_counter(); res[lim] = h.simulate(S); res[lim]["ms"] = 1e3 * (time.perf_counter() - t) / T
a, b = res[0.0], res[0.1]
nocub = (HigherOrderNews(m, obc_formulation="lcp", order=2, horizon=hz, check_ahead=hz) if lcp else HigherOrderRegime(m, order=2, horizon=hz, check_ahead=hz)).simulate(S)
print(json.dumps(dict(model=name, lcp=lcp, level=lv, T=T, ms_skip=round(a["ms"], 1), ms_01=round(b["ms"], 1), dropped_skip=int(a["dropped"].sum()), dropped_01=int(b["dropped"].sum()),
      by_class_skip=[int(a["dropped_" + k].sum()) for k in "abc"], by_class_01=[int(b["dropped_" + k].sum()) for k in "abc"],
      max_path_diff=float(np.abs(a["with_bound"] - b["with_bound"]).max()), cubature_effect=float(np.abs(b["with_bound"] - nocub["with_bound"]).max()))), flush=True)
