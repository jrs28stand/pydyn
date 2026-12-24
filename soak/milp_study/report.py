"""Table of soak/milp_study/results.jsonl: per order / model, integer programmes run, how many returned a point (success:
proven optimal; incumbent: a point at the time limit), and the times of those that did."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

rows = [json.loads(x) for x in (Path(__file__).resolve().parent / "results.jsonl").read_text().splitlines()]
G = defaultdict(list)
for r in rows:
    G[(r["order"], r["model"], r["caller"])].append(r)
print("order model caller | calls | optimal (time s: median 99% max) | incumbent only | proven infeasible / nothing | cut at limit, none")
for k in sorted(G):
    v = G[k]
    ok = np.array([r["s"] for r in v if r["success"]])
    inc = [r["s"] for r in v if not r["success"] and r["status"] == 1 and r["x"] and r["caller"] != "solve_news"]
    cut = [r["s"] for r in v if not r["success"] and r["status"] == 1 and r not in ()]
    no = sum(1 for r in v if not r["success"] and r["status"] != 1)
    t = f"{len(ok)} ({np.median(ok):.3f} {np.quantile(ok, .99):.3f} {ok.max():.3f})" if len(ok) else "0"
    print(*k, "|", len(v), "|", t, "|", len(inc), "|", no, "|", len(cut) - len(inc))
ok = np.array([r["s"] for r in rows if r["success"]])
print("all successful:", len(ok), "quantiles 50/90/99/99.9/max", np.round(np.quantile(ok, [.5, .9, .99, .999, 1]), 3) if len(ok) else None)
print("successes slower than 1, 2, 5, 10 s:", [int((ok > t).sum()) for t in (1, 2, 5, 10)])
