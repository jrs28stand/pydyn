"""Sweep for chosen December part-D NKM tasks: horizon / check_ahead / formulation / order / plain OccBin on the same draw.
usage: nkm_o2_sweep.py TASK [TASK...]   (task indices of soak/results_dec/D.jsonl, model nkm_est)"""
import sys, time, warnings
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from nkm_o2_common import *
from pydyn.obc_ho import HigherOrderNews
from pydyn.obc import OBCError

def run(m, params, S, **kw):
    t = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            h = HigherOrderNews(m, params=params, **kw)
            r = h.simulate(S)
        return "ok nbind=%d" % int((r["wedges"].max(axis=1) > 1e-10).sum()), time.time() - t
    except Exception as e:
        return "%s:%s" % (type(e).__name__, getattr(e, "status", str(e)[:60])), time.time() - t

def plain(m, params, S):
    from pydyn.occbin import Occbin
    ob = Occbin(m, params)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ob.simulate(S, periods=len(S) + 60)
        return "ok"
    except Exception as e:
        return "%s:%s" % (type(e).__name__, str(e)[:70])

for i in map(int, sys.argv[1:]):
    m, params, S, info = draw(i)
    print(f"--- task {i}: pscale {info['pscale']} sscale {info['sscale']:.3f} periods {info['periods']}  inomlb {params[m._ip['inomlb']]:.5f}")
    for lab, kw in [("o2 auto h40 (default)", dict(order=2)), ("o2 auto h80", dict(order=2, horizon=80, check_ahead=80)),
                    ("o2 auto h160", dict(order=2, horizon=160, check_ahead=160)), ("o2 auto h320", dict(order=2, horizon=320, check_ahead=320)),
                    ("o2 auto h160 ca320", dict(order=2, horizon=160, check_ahead=320)),
                    ("o2 lcp h40", dict(order=2, obc_formulation="lcp")), ("o2 lcp h160", dict(order=2, obc_formulation="lcp", horizon=160, check_ahead=160)),
                    ("o1 regime h40", dict(order=1, obc_formulation="regime")), ("o1 lcp h40", dict(order=1, obc_formulation="lcp")),
                    ("o1 regime h160", dict(order=1, obc_formulation="regime", horizon=160, check_ahead=160))]:
        res, dt = run(m, params, S, **kw)
        print(f"   {lab:24s} {res}  ({dt:.1f}s)")
    print("   plain OccBin             ", plain(m, params, S))
