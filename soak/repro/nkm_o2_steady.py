"""The part-D NKM tasks that raised SteadyStateError: message, and the draw's parameters (gbar, beta, pibar, sbar, thetap, alpha, h, delta...)."""
import json, sys, warnings
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from nkm_o2_common import *
from pydyn.occbin import Occbin
R = [json.loads(l) for l in open(ROOT / "soak/results_dec/D.jsonl")]
bad = [r for r in R if r["model"] == "nkm_est" and "SteadyState" in r.get("err", "")]
print(len(bad), "SteadyStateError tasks; cfgs", {r["cfg"] for r in bad})
for r in bad:
    m, params, S, info = draw(r["i"])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Occbin(m, params)
        msg = "NO ERROR"
    except Exception as e:
        msg = f"{type(e).__name__}: {str(e)[:110]}"
    p = lambda n: params[m._ip[n]]
    g, b, pb, sb = p("gbar"), p("beta"), p("pibar"), p("sbar")
    print(r["i"], r["cfg"], "gbar %.4f beta %.4f h %.3f gbar/beta+delta-1(rk) %.4f" % (g, b, p("h"), g / b + p("delta") - 1), "|", msg)
