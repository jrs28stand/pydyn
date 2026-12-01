"""Same as nkm_o2_gap.py for the cubature tasks of the NKM part D (cfg cub_default): steady-state gap and risky-mean gap against the outcome."""
import json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import nkm_o2_gap as G
rows = []
for i, r in sorted(G.R.items()):
    if r["model"] != "nkm_est" or r["cfg"] != "cub_default" or r["pscale"] == 0: continue
    a = G.analyse(i); a["res"] = r.get("err", "ok").replace("expected:", ""); a["fail"] = r.get("fail"); rows.append(a)
f = [a for a in rows if "horizon" in a["res"]]
print("cubature horizon_too_short:", len(f), "gap_ss<0:", sum(a["gap_ss"] < 0 for a in f), " gap_risky<0:", sum(a["gap_risky"] < 0 for a in f))
for a in sorted(f, key=lambda a: -a["gap_ss"])[:6]:
    print(" ", a["i"], "gap_ss %.1fbp risky %.1fbp" % (a["gap_ss"] * 1e4, a["gap_risky"] * 1e4), a["fail"])
ok = [a for a in rows if a["res"] == "ok"]
print("ok:", len(ok), "min gap_ss %.1fbp min gap_risky %.1fbp" % (min(a["gap_ss"] for a in ok) * 1e4, min(a["gap_risky"] for a in ok) * 1e4))
