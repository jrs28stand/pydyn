"""The cell of study 1 where the particle-filter reference disagrees with itself: NKM order 1, frequent binding, dataset 0,
measurement error 1%, parameter vector 4.  Default setting over 10 seeds, the usual remedies, and the remedy of guide.py.
Resumable: guide_theta4.jsonl."""
import time

from common import *
from guide import load
from study1 import nkm_problem_set

C = nkm_problem_set(1, "freq", 0, 0.01)
tr, rows, Y, R, Q, _ = C["probs"][4]
store = Store(HERE / "guide_theta4.jsonl")
plain, fixed = load(False, "pf_plain"), load(True, "pf_fixed")
runs = [("default", plain, 1000, {}, 10), ("start pulled back", fixed, 1000, {}, 10), ("start pulled back", fixed, 4000, {}, 3),
        ("default", plain, 4000, {}, 4), ("blind 0.3", plain, 1000, dict(blind=0.3), 5),
        ("defensive 0.5", plain, 1000, dict(defensive=0.5), 5), ("40 steps", plain, 1000, dict(iterations=40), 5),
        ("fat guide (dof 3, scale 2)", plain, 1000, dict(dof=3.0, scale=2.0), 5), ("16000", plain, 16000, {}, 2)]
for label, mod, N, kw, S in runs:
    for s in range(S):
        key = f"{label}|{N}|{s}"
        if store.done(key):
            continue
        mod.UNGUIDED.clear()
        t = time.process_time()
        r = mod.regime_particle_filter(tr, Y, R, Q, N, 100 + s, obs_rows=rows, **kw)
        worst = max(mod.UNGUIDED, key=lambda a: a[1])
        store.add(key, setting=label, particles=N, seed=100 + s, ll=r.log_likelihood, seconds=time.process_time() - t,
                  ess_min=float(r.ess.min() / N), ess_min_period=int(r.ess.argmin() + 1), unguided_worst=worst[1],
                  unguided_period=worst[0], periods_over_half_unguided=sum(a[1] > 0.5 for a in mod.UNGUIDED),
                  failed=r.failed_members, lik19=float(r.lik[18]))
    v = [store.rows[f"{label}|{N}|{s}"] for s in range(S)]
    l = np.array([x["ll"] for x in v])
    print(f"{label:28s} N {N:5d} x{S:2d}: mean {l.mean():8.2f} sd {l.std(ddof=1):5.2f} range {np.ptp(l):5.2f} | ess min/N "
          f"{min(x['ess_min'] for x in v):.4f} | unguided weight worst {max(x['unguided_worst'] for x in v):.2f} | "
          f"s {np.mean([x['seconds'] for x in v]):.1f}", flush=True)
