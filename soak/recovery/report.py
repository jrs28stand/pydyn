"""Tables of both studies from study1.jsonl and fits.jsonl; writes study1.csv, study1_cells.csv and fits.csv.
report.py [1|2]"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FREE = ("phipi", "rhos", "sigs", "sigi")
LOG = (True, False, True, True)


def rows(name):
    f, out = HERE / name, {}
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
                out[r["key"]] = r
            except json.JSONDecodeError:
                pass
    return list(out.values())


def write(name, header, data):
    with open(HERE / name, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(data)


def rms(a):
    a = np.asarray(a, float)
    return float(np.sqrt(np.mean(a ** 2))) if a.size else float("nan")


# ------------------------------------------------------------------------------------------------------ study 1
def cells():
    by = {}
    for r in rows("study1.jsonl"):
        if r["cell"] != "zero":
            by.setdefault(r["cell"], []).append(r)
    out = []
    for cell, v in by.items():
        ref = {}
        for r in v:
            if r["method"] == "ref" and r["ll"] is not None:
                ref.setdefault(r["theta"], {})[r["seed"]] = r["ll"]
        if len(ref) < 7 or not any(r["method"] == "ess" for r in v):
            continue
        refm = np.array([np.mean(list(ref[i].values())) for i in range(7)])
        # a parameter vector whose reference seeds disagree by more than 1 log point is not a reference: left out
        keep = np.array([np.ptp(list(ref[i].values())) <= 1.0 for i in range(7)])
        seeds = [s for s in (71, 72) if s in ref[0]]
        noise = float("nan")
        if len(seeds) == 2:                                   # half the gap between the two seeds: sd of their mean
            d = np.array([[ref[i][s] - ref[0][s] for i in range(1, 7)] for s in seeds])
            noise = rms(((d[0] - d[1]) / 2)[keep[1:]])
        for m in ("gaussian", "importance"):
            for N in sorted({r["members"] for r in v if r["method"] == m}):
                got = [r for r in v if r["method"] == m and r["members"] == N]
                L = np.full((7, 5), np.nan)
                for r in got:
                    if r["ll"] is not None:
                        L[r["theta"], r["seed"]] = r["ll"]
                if len(got) < 14:
                    continue
                level = L[0] - refm[0]
                def errors(r, which):
                    d = ((L - L[0]) - (r - r[0])[:, None])[1:][which[1:]]
                    return d[np.isfinite(d)]
                diff = errors(refm, keep)
                diff_all = errors(refm, np.ones(7, bool))
                m0 = v[0]
                ess = next((r for r in v if r["method"] == "ess"), {}) if m == "importance" else {}
                out.append(dict(cell=cell, ess_min=ess.get("ess_min", ""), ess_median=ess.get("ess_median", ""), model=m0["model"], order=m0["order"], freq=m0.get("freq", ""), dataset=m0["dataset"],
                                me=m0["me"], binding=round(m0["binding"], 3), density=m, members=N,
                                level_error=float(np.nanmean(level)), level_seed_sd=float(np.nanstd(level, ddof=1)),
                                diff_rms=rms(diff), diff_max=float(np.abs(diff).max()) if diff.size else float("nan"),
                                left_out=int((~keep).sum()), diff_rms_all=rms(diff_all), diff_max_all=float(np.abs(diff_all).max()),
                                diff_seed_sd=float(np.nanmean(np.nanstd(((L - L[0]) - 0)[1:], axis=1, ddof=1))),
                                arbiter_noise=noise, seconds=float(np.mean([r["seconds"] for r in got])),
                                failures=sum(r["ll"] is None for r in got)))
    return out


def study1():
    raw = rows("study1.jsonl")
    keys = ("cell", "theta", "method", "members", "seed", "ll", "seconds", "error", "ess_min", "ess_median")
    write("study1.csv", keys, [[r.get(k, "") for k in keys] for r in raw])
    out = cells()
    if not out:
        return
    write("study1_cells.csv", list(out[0]), [[o[k] for k in out[0]] for o in out])
    print("group                          n  density    N    level err: mean [min, max]   seed sd | diff rms  max | "
          "seed sd diff | arbiter | s/lik | fails")
    groups = {}
    for o in out:
        tag = o["cell"].split("|")[0]
        key = (tag, o["order"], o["freq"], o["me"] if tag != "members" else 0, o["density"], o["members"])
        groups.setdefault(key, []).append(o)
    for key, g in sorted(groups.items(), key=lambda a: tuple(map(str, a[0]))):
        lev = [o["level_error"] for o in g]
        print(f"{key[0]:8s} o{key[1]} {key[2]:4s} me{key[3]:<5} {len(g):2d} {key[4]:10s} {key[5]:4d} "
              f"{np.mean(lev):8.2f} [{min(lev):8.2f},{max(lev):8.2f}] {np.mean([o['level_seed_sd'] for o in g]):6.2f} | "
              f"{rms([o['diff_rms'] for o in g]):6.2f} {max(o['diff_max'] for o in g):6.2f} (left out {sum(o['left_out'] for o in g)}; "
              f"all {rms([o['diff_rms_all'] for o in g]):.2f}/{max(o['diff_max_all'] for o in g):.2f}) | "
              f"{np.mean([o['diff_seed_sd'] for o in g]):5.2f} | {np.nanmean([o['arbiter_noise'] for o in g]) if any(np.isfinite(o['arbiter_noise']) for o in g) else 0:5.2f} | "
              f"{np.mean([o['seconds'] for o in g]):5.2f} | ess {np.mean([o['ess_median'] for o in g if o['ess_median'] != ''] or [np.nan]):.2f}/{min([o['ess_min'] for o in g if o['ess_min'] != ''] or [np.nan]):.3f} | {sum(o['failures'] for o in g)}  bind {np.mean([o['binding'] for o in g]):.2f}")
    print("zero:", [(r["method"], r["ll"], r["error"][:60]) for r in raw if r["cell"] == "zero"])


# ------------------------------------------------------------------------------------------------------ study 2
def to_x(p):
    return np.array([np.log(v) if l else v for v, l in zip(p, LOG)])


def study2():
    fits = rows("fits.jsonl")
    if not fits:
        return
    head = ["design", "dataset", "method", "variant", "binding", "status"] + [f"est_{n}" for n in FREE] + \
        [f"true_{n}" for n in FREE] + [f"se_x_{n}" for n in FREE] + ["ll", "ll_truth", "nevals", "failed_evals", "seconds"]
    nan4 = [""] * 4
    write("fits.csv", head, [[r["design"], r["dataset"], r["method"], r["variant"], round(r["binding"], 3), r["status"]]
                             + r.get("estimate", nan4) + r["truth"] + r.get("se_x", nan4)
                             + [r.get("ll", ""), r["ll_truth"], r.get("nevals", ""), r.get("failed_evals", ""), round(r["seconds"], 1)]
                             for r in sorted(fits, key=lambda r: (r["variant"], r["design"], r["method"], r["dataset"]))])
    base = {(r["design"], r["method"], r["dataset"]): r for r in fits if r["variant"] == "base"}
    for variant, only in (("base", "abcdef"), ("base", "abef"), ("gaps", "df")):
        for design in ("low", "high"):
            meths = sorted({r["method"] for r in fits if r["design"] == design and r["variant"] == variant} & set(only))
            if not meths:
                continue
            ks = {m: {r["dataset"] for r in fits if (r["design"], r["method"], r["variant"]) == (design, m, variant)} for m in meths}
            common = sorted(set.intersection(*ks.values()))
            sel = {m: [r for r in fits if (r["design"], r["method"], r["variant"]) == (design, m, variant)
                       and r["dataset"] in common] for m in meths}
            b = [r["binding"] for r in sel[meths[0]]]
            print(f"\n== {variant}, {design}: {len(common)} common datasets; binding mean {np.mean(b):.3f} "
                  f"[{min(b):.3f}, {max(b):.3f}], {sum(x == 0 for x in b)} with none")
            print("m  ok/n   " + "".join(f"{n:>34s}" for n in FREE))
            print("          " + "".join(f"{'bias (mc se)     rmse   cover':>34s}" for _ in FREE))
            for m in meths:
                v = [r for r in sel[m] if "estimate" in r]
                E = np.array([r["estimate"] for r in v])
                Tr = np.array([r["truth"] for r in v])
                line = f"{m}  {sum(r['status'] == 'ok' for r in sel[m]):2d}/{len(sel[m]):<3d} "
                for i in range(4):
                    d = E[:, i] - Tr[:, i]
                    cov = [abs(r["x"][i] - to_x(r["truth"])[i]) <= 1.96 * r["se_x"][i] for r in v if "se_x" in r and r["status"] == "ok"]
                    mc = d.std(ddof=1) / np.sqrt(d.size) if d.size > 1 else np.nan
                    rel = 100 / Tr[0, i]
                    line += f"  {rel * d.mean():6.1f}% ({rel * mc:4.1f}) {rel * rms(d):5.1f}% {sum(cov):2d}/{len(cov):<2d}"
                print(line + f"  s {np.median([r['seconds'] for r in sel[m]]):.0f} evals {np.median([r['nevals'] for r in v]):.0f}"
                      f" below truth {sum(r['ll'] < r['ll_truth'] - 0.5 for r in v)}")
            for m in meths:                             # fits that did not end at an interior maximum, left out
                out = [r for r in sel[m] if r["status"] != "ok"]
                if out:
                    D = np.array([(np.array(r["estimate"]) - r["truth"]) / r["truth"] for r in sel[m] if r["status"] == "ok"]) * 100
                    print(f"{m} without {[(r['dataset'], r['status']) for r in out]}: " + "  ".join(
                        f"{FREE[j]} {D[:, j].mean():6.1f}% ({D[:, j].std(ddof=1) / np.sqrt(len(D)):.1f}) rmse {rms(D[:, j]):.1f}%" for j in range(4)))
            print("mean reported se (relative)  " + str({m: np.round(np.mean([np.array(r['se_x']) / np.where(LOG, 1, np.array(r['truth']))
                                                                             for r in sel[m] if 'se_x' in r], axis=0), 3).tolist() for m in meths}))
            for a, b_ in (("b", "a"), ("c", "b"), ("d", "c"), ("e", "d"), ("f", "d"), ("f", "e")):
                if a in sel and b_ in sel:
                    A = {r["dataset"]: r for r in sel[a] if "x" in r}
                    B = {r["dataset"]: r for r in sel[b_] if "x" in r}
                    k = sorted(set(A) & set(B))
                    D = np.array([np.array(A[i]["estimate"]) - np.array(B[i]["estimate"]) for i in k]) / np.array(A[k[0]]["truth"]) * 100
                    print(f"paired {a}-{b_}: " + "  ".join(f"{FREE[j]} {D[:, j].mean():6.2f}% ({D[:, j].std(ddof=1) / np.sqrt(len(k)):.2f}) "
                                                           f"rms {rms(D[:, j]):.2f}" for j in range(4)))
    g = [r for r in fits if "unguided_max" in r]
    if g:
        print(f"\nparticle fits: {len(g)}; largest weight without a guide over all points tried {max(r['unguided_max'] for r in g):.3f}; "
              f"points above one half {sum(r['evals_over_half_unguided'] for r in g)}; smallest effective share {min(r['ess_share_min'] for r in g):.4f}")
    old = {r["key"]: r for r in rows("fits_before_fix.jsonl")}
    pairs = [(r, old[r["key"]]) for r in fits if r["key"] in old and "x" in r and "x" in old[r["key"]] and "se_x" in r]
    if pairs:
        gap = np.array([np.abs(np.array(a["x"]) - np.array(b["x"])) / np.array(a["se_x"]) for a, b in pairs])
        print(f"refits against the fits before the search was corrected: {len(pairs)}; |change| in standard errors median "
              f"{np.median(gap):.3f} max {gap.max():.2f}")
    for variant in ("truth", "seed2"):
        v = [r for r in fits if r["variant"] == variant and "x" in r]
        for m in sorted({r["method"] for r in v}):
            gap, dll = [], []
            for r in v:
                o = base.get((r["design"], m, r["dataset"]))
                if r["method"] != m or o is None or "se_x" not in o:
                    continue
                gap.append(np.abs(np.array(r["x"]) - np.array(o["x"])) / np.array(o["se_x"]))
                dll.append(r["ll"] - o["ll"])
            if gap:
                print(f"{variant} {m}: {len(gap)} fits; |difference from base| in standard errors: median {np.median(gap):.3f} "
                      f"max {np.max(gap):.2f}; log-likelihood difference max {np.max(np.abs(dll)):.2f}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2"]
    if "1" in which:
        study1()
    if "2" in which:
        study2()
