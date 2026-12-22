"""How often does the regime solver's integer programme find a solution at order-1 / order-2 simulation, and how long
does a successful one take?  Every call of scipy's milp made by pydyn.obc is recorded (one JSON line per call).

    python3 soak/milp_study/run.py MODEL ORDER FORMULATION SECONDS_BUDGET   -> appends soak/milp_study/results.jsonl
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "approx"))
import lib  # noqa: E402
import pydyn  # noqa: E402
import pydyn.obc as obc  # noqa: E402
from pydyn.occbin import Occbin  # noqa: E402

name, order, form, budget = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4])
OUT = HERE / "results.jsonl"
CTX = {}
_milp = obc.milp


def milp(*a, **k):
    t0 = time.perf_counter()
    res = _milp(*a, **k)
    dt = time.perf_counter() - t0
    caller = sys._getframe(1).f_code.co_name
    rec = dict(CTX, caller=caller, s=round(dt, 4), status=int(res.status), success=bool(res.success),
               x=res.x is not None, nodes=int(getattr(res, "mip_node_count", -1) or 0), nvar=int(len(a[0])))
    if caller == "solve_news" and res.success:                      # solve_news: optimal with alpha = 0 means "nothing"
        n_s = (len(a[0]) - 1) // 2
        rec["success"] = bool(res.x[n_s] > 1e-9)
    with OUT.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return res


obc.milp = milp
# base shock-scale factors of the soak test (part C)
BASE = {"bf": 0.5, "borrcon_d": 0.1, "borrcon": 0.1, "sw": 0.2}
if name.startswith(("zlbm", "zlb2m", "nkocc")) and "_" in name:
    import models  # noqa: E402  (soak/approx)
    import gen     # noqa: E402
    fam, d = models.SPEC[name]
    m = gen.build(name, gen.FAMILIES[fam](d))
else:
    m = lib.load_model(name)
sd = np.sqrt(np.maximum(np.diag(np.array(m.Sigma_e, float)), 0.0))
t_start, i, done, fails, n_sim = time.time(), 0, 0, {}, 0
SEG = 200
while time.time() - t_start < budget:
    rng = np.random.default_rng([2212, sum(map(ord, name)), order, i])
    i += 1
    pscale = float(rng.choice([0.0, 0.0, 0.02, 0.1, 0.3]))
    params = lib.perturb_params(m, rng, pscale)
    sscale = float(np.exp(rng.uniform(np.log(0.5), np.log(5.0)))) * BASE.get(name, 1.0)
    h = int(rng.choice([40, 40, 40, 60, 80]))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ob = Occbin(m, params)
    except Exception:
        continue
    for seg in range(5):
        if time.time() - t_start > budget:
            break
        S = rng.standard_normal((SEG, m.n_exo)) * sd * sscale
        CTX.update(model=name, order=order, form=form, i=i - 1, seg=seg, h=h, sscale=round(sscale, 3), pscale=pscale)
        kw = dict(obc_method="news", obc_horizon=h, obc_formulation=form)
        if order == 2:
            kw["obc_order"] = 2
        try:
            with lib.alarm(100), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ob.simulate(S, periods=SEG, **kw)
            done += SEG
        except lib.Alarm:
            fails["timeout"] = fails.get("timeout", 0) + 1
        except Exception as e:                                    # noqa: BLE001
            k = f"{type(e).__name__}:{getattr(e, 'status', '')}"
            fails[k] = fails.get(k, 0) + 1
            done += max(0, (getattr(e, "period", 1) or 1) - 1)
        n_sim += 1
with (HERE / "runs.jsonl").open("a") as f:
    f.write(json.dumps(dict(model=name, order=order, form=form, segments=n_sim, periods_done=done, fails=fails,
                            seconds=round(time.time() - t_start))) + "\n")
print(name, order, form, n_sim, done, fails)
