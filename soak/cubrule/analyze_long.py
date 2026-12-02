"""Summaries of the LONG_*.jsonl runs. python3 soak/cubrule/analyze_long.py [files]"""
import sys, json, glob
import numpy as np
files = sys.argv[1:] or sorted(glob.glob("soak/cubrule/results/LONG_*.jsonl"))
LIMS = (0.005, 0.01, 0.02, 0.03)
for f in files:
    rows = [json.loads(l) for l in open(f)]
    if not rows:
        continue
    cat = lambda k: np.concatenate([np.array(r[k]) for r in rows])
    rel, a, b, c = cat("rel"), cat("a"), cat("b"), cat("c")
    bc = b + c; T = rel.size; act = rel > 0
    sh = bc[act] / rel[act]
    cr, cb = np.cumsum(rel), np.cumsum(bc); run = cb / np.maximum(cr, 1)
    final = run[-1]
    out_of_band = np.flatnonzero(np.abs(run - final) > 0.001)         # +-0.1 percentage points
    settle = int(out_of_band[-1]) + 2 if out_of_band.size else 1       # periods after which it stays within the band
    first_band = int(np.flatnonzero(np.abs(run - final) <= 0.001)[0]) + 1 if (np.abs(run - final) <= 0.001).any() else None
    sec = sum(r["sec"] for r in rows)
    d = dict(file=f.split("/")[-1], periods=T, active=int(act.sum()), rel_total=int(rel.sum()), rel_median=int(np.median(rel[act])) if act.any() else 0,
             binds=sum(r["binds"] for r in rows), ms_per_period=round(1e3 * sec / T, 1),
             share_a=round(a.sum() / rel.sum(), 5), share_b=round(b.sum() / rel.sum(), 5), share_c=round(c.sum() / rel.sum(), 5), share_bc=round(final, 5),
             periods_with_bc=int((bc > 0).sum()), periods_with_a=int((a > 0).sum()),
             per_period=dict(median=round(float(np.median(sh)), 5), p95=round(float(np.percentile(sh, 95)), 5), p99=round(float(np.percentile(sh, 99)), 5), max=round(float(sh.max()), 5)),
             raise_at={f"{100*l:g}%": int((bc > np.maximum(l * rel, 3)).sum()) for l in LIMS},
             raise_at_nofloor={f"{100*l:g}%": int((bc > l * rel).sum()) for l in LIMS},
             settle_period=settle, settle_rel_points=int(cr[settle - 1]), first_in_band=first_band,
             running_share_at={str(k): round(float(run[k - 1]), 5) for k in (50, 100, 250, 500, 1000, 2000, 5000) if k <= T},
             min_run_share_after_1000_rel=None)
    d.pop('min_run_share_after_1000_rel')
    d['max_running_share_once_cum_relevant_at_least'] = {str(N): (round(float(run[np.flatnonzero(cr >= N)[0]:].max()), 5) if (cr >= N).any() else None) for N in (1000, 3000, 10000, 20000, 50000, 100000)}
    d['periods_to_reach_cum_relevant'] = {str(N): (int(np.flatnonzero(cr >= N)[0]) + 1 if (cr >= N).any() else None) for N in (3000, 10000, 20000, 50000)}
    big = np.flatnonzero(cr >= 20000)
    if big.size:
        d["running_share_range_after_20000_rel"] = [round(float(run[big[0]:].min()), 5), round(float(run[big[0]:].max()), 5)]
    print(json.dumps(d))
