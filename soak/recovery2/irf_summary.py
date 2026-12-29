"""Impulse response errors by method: median over shocks and variables within a dataset, then across datasets.  Only fits picked by
pick.py count.  irf_summary.py [CASE] [KMAX]"""
import collections, csv, json, os, subprocess, sys
import numpy as np
case = sys.argv[1] if len(sys.argv) > 1 else "me1-1"
subprocess.run([sys.executable, "pick.py", case, "/tmp/pick.jsonl"], check=True, stdout=subprocess.DEVNULL)
K = {(r["model"], str(r["dataset"]), r["method"], r["case"], r["variant"]) for r in map(json.loads, open("/tmp/pick.jsonl"))}
f = "data/irf.csv" if case == "me1-1" else f"data/irf_{case}.csv"
E, Z = collections.defaultdict(list), collections.defaultdict(list)
for r in csv.DictReader(open(f)):
    if r["size"] == "own" and r["path_error"] != "nan" and (r["model"], r["dataset"], r["method"], r["case"], r["variant"]) in K:
        E[r["model"], r["state"], r["method"], int(r["dataset"])].append(float(r["path_error"]) * 100)
        Z[r["model"], r["state"], r["method"], int(r["dataset"]), r["shock"]].append(float(r["path_error"]) * 100)
C = collections.Counter()
seen = set()
for l in open(f.replace(".csv", "_failed.jsonl")) if os.path.exists(f.replace(".csv", "_failed.jsonl")) else []:
    r = json.loads(l); k = tuple(r["key"].split("|"))
    if (*k, r["state"]) not in seen and k in {(a, b, c, d, e) for a, b, c, d, e in K}:
        seen.add((*k, r["state"])); C[k[0], k[2], r["state"]] += 1
print("no solution:", dict(C))
N = collections.Counter((k[0], k[2]) for k in K); print("estimates:", dict(sorted(N.items())))
for mod, ms in (("borrow", "abecd"), ("nkbase", "bed"), ("nkbase", "abed"), ("sw", "abe")):
    for s in ("normal", "other"):
        ms_ = [m for m in ms if any(k[0] == mod and k[2] == m for k in E)]
        ds = [k for k in range(1, 21) if all(E.get((mod, s, m, k)) for m in ms_)]
        if len(ds) < 3: print(mod, s, ms_, "datasets", ds); continue
        M = {m: np.array([np.median(E[mod, s, m, k]) for k in ds]) for m in ms_}
        print(mod, s, len(ds), "datasets; mean", {m: round(float(M[m].mean())) for m in ms_}, "median", {m: round(float(np.median(M[m]))) for m in ms_})
        print("   ", "; ".join("%s-%s %.1f (%.1f) %d/%d" % (a, b, (M[a] - M[b]).mean(), (M[a] - M[b]).std(ddof=1) / len(ds) ** .5, (M[a] > M[b]).sum(), len(ds))
              for a, b in ("ae", "be", "ed", "ad", "bd", "ab", "cd") if a in ms_ and b in ms_))
        for z in sorted({k[4] for k in Z if k[0] == mod}):
            print("      %-8s" % z, {m: round(float(np.median([v for k in ds for v in Z[mod, s, m, k, z]]))) for m in ms_})
