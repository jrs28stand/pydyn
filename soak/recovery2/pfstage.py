"""First-stage effective sample size of the particle filter: ancestors are chosen with weights proportional to the
linearised p(y_t | particle), which the filter's `ess` (second-stage weights) does not report.  pfstage.py MODEL ME%..."""
import sys
from fit2 import *
import pydyn.obc_pf as pf

kept = []
_sides = pf._sides


def sides(*a, **kw):
    out = _sides(*a, **kw)
    lev = np.logaddexp(out[0][:, 0], out[0][:, 1])
    lev = lev[np.isfinite(lev)]
    w = np.exp(lev - lev.max())
    w /= w.sum()
    kept.append((1 / (w @ w), lev.std()))
    return out


pf._sides = sides
name = sys.argv[1]
for share in sys.argv[2:]:
    kept.clear()
    P = Problem(name, 1, "d", f"me{share}-{share}")
    l = P(to_x(P.names, P.truth))
    a = np.array(kept)
    print(f"{name} ME {share}%: first-stage ESS of 1000: median {np.median(a[:, 0]):.0f}, 10th percentile {np.percentile(a[:, 0], 10):.0f}, "
          f"periods under 100: {int((a[:, 0] < 100).sum())} of {len(a)}; sd over particles of log p(y|particle): median {np.median(a[:, 1]):.2f}", flush=True)
