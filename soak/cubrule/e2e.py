import sys, warnings, time
sys.path.insert(0, "soak/hoapprox"); sys.path.insert(0, "soak"); sys.path.insert(0, "soak/approx")
import numpy as np, ho_study as hs
from pydyn.obc_regime_ho import HigherOrderRegime
from pydyn.obc_ho import CubatureFailure
name, T = sys.argv[1], int(sys.argv[2]); kw = eval(sys.argv[3]) if len(sys.argv) > 3 else {}
m = hs.load(name); S = hs.shocks(name, m, 5000); hz = hs.CFG[name][1]
h = HigherOrderRegime(m, order=2, horizon=hz, check_ahead=hz, cubature=True, qmc_level=11, **kw)
t = time.perf_counter()
try:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); r = h.simulate(S[:T])
    print("completed", T, "periods", round(time.perf_counter() - t, 1), "s;", [str(x.message)[:600] for x in w if "cubature" in str(x.message)])
except CubatureFailure as e:
    print("raised scope", e.scope, "period", e.period, "partial periods", len(e.partial["with_bound"]), round(time.perf_counter() - t, 1), "s\n", str(e)[:700])
