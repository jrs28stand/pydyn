"""The two cubature failures with a clearly positive steady-state gap (tasks 415, 1315): horizon sweep with cubature, and order-1 cubature on the same draw."""
import sys, warnings, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from nkm_o2_common import *
from pydyn.obc_ho import HigherOrderNews, CubatureFailure
for i in map(int, sys.argv[1:] or [415, 1315]):
    m, params, S, info = draw(i)
    print(f"--- task {i} pscale {info['pscale']} sscale {info['sscale']:.2f} periods {info['periods']}")
    for lab, kw in [("o2 cub h40", dict(order=2)), ("o2 cub h80", dict(order=2, horizon=80, check_ahead=80)), ("o2 cub h160", dict(order=2, horizon=160, check_ahead=160)),
                    ("o2 cub h320", dict(order=2, horizon=320, check_ahead=320)), ("o1 cub h40", dict(order=1)), ("o2 nocub h40", dict(order=2, cubature=False))]:
        kw.setdefault("cubature", True)
        t = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                HigherOrderNews(m, params=params, **kw).simulate(S)
            res = "ok"
        except CubatureFailure as e:
            res = f"CubatureFailure {e.status} period {getattr(e,'period',None)} counts {e.counts} of {e.n_relevant}"
        except Exception as e:
            res = f"{type(e).__name__}:{getattr(e,'status','')}"
        print(f"   {lab:14s} {res} ({time.time()-t:.1f}s)", flush=True)
