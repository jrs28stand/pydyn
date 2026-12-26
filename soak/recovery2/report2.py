"""Tables of the full run from data/fits.jsonl, data/irf.csv (irf2.py) and data/mcmc_*.jsonl.  Reads only; runs in seconds.

    python report2.py          -> data/report2.txt and data/report_{params,summary,irf,mcmc}.csv

Case "none" is the filter told no measurement error (a, b) or a tiny one, 0.1% (e); the run names them -0 and -tiny.
b is the best of its three starts (default, truth, e estimate); the starts table says how often the truth start mattered.
Every table is over the datasets that all its methods have; what is left out is counted in the first table."""
import csv
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
D = H / "data"
UNIT = {"RHO", "RHOM", "h", "thetap", "thetaw", "chi", "gammmaR", "rhod", "rhophi", "chabb", "cprobw", "cprobp", "cindw",
        "cindp", "czcap", "crr", "crhoa", "crhob", "crhog", "crhoqs"}
ABOVE1 = {"gammmaPI", "crpi"}
MODELS = ("borrow", "nkbase", "sw")
out = []


def say(s=""):
    out.append(s)


def label(case):
    d, t = case.split("-")
    return f"{d}-none" if t in ("0", "tiny") else case


def read():
    rows = {}
    for line in (D / "fits.jsonl").read_text().splitlines():
        try:
            r = json.loads(line.replace("-Infinity", "null").replace("Infinity", "null").replace("NaN", "null"))
        except json.JSONDecodeError:
            continue                                           # a line cut short by a restart
        rows[r["key"]] = r
    return rows


def jobs():
    """{(model, case, method): set of datasets asked for} from the job list (b's and d's starts count once)."""
    want = defaultdict(set)
    path = H / "jobs_full.txt"
    if path.exists():
        for line in path.read_text().split("\n"):
            w = line.split()
            if len(w) >= 3 and w[0] != "mcmc":
                m, k, meth = w[:3]
                want[m, label(w[3] if len(w) > 3 else "me1-1"), meth].add(int(k))
    return want


def has(r):
    return r is not None and r.get("estimate") is not None and r.get("ll") is not None


def collect(rows):
    """{(model, case, method): {dataset: record}}: the record that counts for each method."""
    got = defaultdict(dict)
    for r in rows.values():
        v = r["variant"]
        if "single" in r["key"]:
            continue                                           # a pilot record with one particle filter (nkbase)
        m, c, meth, k = r["model"], label(r["case"]), r["method"], r["dataset"]
        if meth == "c" and v not in ("from-e-polish", "polish") or meth == "d" and v != "from-e-polish" or meth in "ae" and v != "base":
            continue
        old = got[m, c, meth].get(k)
        if meth in "bc" and has(old) and (not has(r) or old["ll"] >= r["ll"]):
            continue
        got[m, c, meth][k] = r
    return got


def vectors(r, se="se_opg"):
    t, e = np.array(r["truth"], float), np.array(r["estimate"], float)
    s = r.get(se)
    s = np.full(len(t), np.nan) if s is None else np.array([np.nan if x is None else x for x in s], float)
    return r["names"], t, e, s


def at_bound(r):
    bad = []
    for n, t, e in zip(r["names"], r["truth"], r["estimate"]):
        if n in UNIT and (e < 0.01 or e > 0.99) or n in ABOVE1 and e < 1.01 or n not in UNIT | ABOVE1 and not 0.05 < e / t < 20:
            bad.append(n)
    return bad


def methods_of(got, m, c):
    return [x for x in "abecd" if got.get((m, c, x))]


def common(got, m, c, meths):
    sets = [{k for k, r in got[m, c, x].items() if has(r)} for x in meths]
    return sorted(set.intersection(*sets)) if sets else []


def counts(got, want, rows):
    say("1. WHAT IS IN AND WHAT IS LEFT OUT (jobs asked for, finished, without an estimate, iteration limit, a parameter at a")
    say("   bound, particle collapses and unchecked values, median CPU and wall seconds of the record used)")
    say(f"{'model':7s}{'case':10s}{'m':2s}{'asked':>6s}{'done':>6s}{'no est':>7s}{'limit':>6s}{'bound':>6s}{'coll':>5s}{'unchk':>6s}{'cpu s':>8s}{'wall s':>8s}")
    keys = sorted(set(want) | set(got), key=lambda k: (MODELS.index(k[0]), k[1], "abecd".index(k[2])))
    why = Counter()
    for m, c, x in keys:
        recs = got.get((m, c, x), {})
        if not recs:
            continue
        ok = [r for r in recs.values() if has(r)]
        for r in recs.values():
            if not has(r):
                why[f"{m} {c} {x}: {r.get('status')}"] += 1
        med = lambda f: np.median([r.get(f, np.nan) for r in ok]) if ok else np.nan
        say(f"{m:7s}{c:10s}{x:2s}{len(want.get((m, c, x), ())):6d}{len(recs):6d}{len(recs) - len(ok):7d}"
            f"{sum(r.get('status') == 'iteration limit' for r in ok):6d}{sum(bool(at_bound(r)) for r in ok):6d}"
            f"{sum(r.get('collapses') or 0 for r in recs.values()):5d}{sum(r.get('unchecked') or 0 for r in recs.values()):6d}"
            f"{med('seconds'):8.0f}{med('wall'):8.0f}")
    asked = sum(len(v) for v in want.values())
    say(f"Not yet run: {asked - sum(len(set(got.get(k, ())) & v) for k, v in want.items())} of {asked} model-case-method-dataset cells.")
    for w, n in sorted(why.items()):
        say(f"  no estimate: {w} ({n})")
    used = {r["key"] for v in got.values() for r in v.values()}
    lost = Counter(f"{r['model']} {label(r['case'])} {r['method']} start {r['variant']}: {r.get('status')}"
                   for r in rows.values() if not has(r) and r["key"] not in used)
    for w, n in sorted(lost.items()):
        say(f"  a start without an estimate (another may stand in): {w} ({n})")
    fb = Counter(f"{r['model']} {r['method']} {r['case']}" for r in rows.values() if r.get("start_used") not in (None, r["variant"]))
    for w, n in sorted(fb.items()):
        say(f"  started elsewhere because the e fit has no likelihood: {w} ({n})")
    say()


def tables(got):
    params, summary = [], []
    say("2. ACCURACY.  Per parameter: relative bias (mean of estimate/truth - 1), its Monte Carlo s.e., relative rmse, coverage")
    say("   of estimate +- 1.96 s.e.; the line is the MEDIAN over parameters of |bias|, its s.e., rmse and the MEAN coverage.")
    say("   cov: outer-product s.e. (all methods); cov-s: sandwich s.e. (a, b, e, where the Hessian is negative definite).")
    for m in MODELS:
        for c in sorted({k[1] for k in got if k[0] == m}):
            allm = methods_of(got, m, c)
            panels = [allm]
            if set("cd") & set(allm) and set(allm) - set("cd"):
                panels.append([x for x in allm if x not in "cd"])
            for meths in panels:
                ks = common(got, m, c, meths)
                if not ks:
                    say(f"\n{m} {c} [{''.join(meths)}]: no dataset has all of them yet")
                    continue
                say(f"\n{m} {c} [{''.join(meths)}], {len(ks)} datasets: {','.join(map(str, ks))}")
                say("   m  |bias|%   mcse%   rmse%    cov  cov-s   (s.e. missing)")
                for x in meths:
                    recs = [got[m, c, x][k] for k in ks]
                    names = recs[0]["names"]
                    R, C, CS = [], [], []
                    for r in recs:
                        _, t, e, s = vectors(r)
                        _, _, _, sw = vectors(r, "se_sandwich")
                        R.append(e / t - 1)
                        C.append(np.where(np.isfinite(s), np.abs(e - t) <= 1.96 * s, np.nan))
                        CS.append(np.where(np.isfinite(sw), np.abs(e - t) <= 1.96 * sw, np.nan))
                    R, C, CS = np.array(R), np.array(C, float), np.array(CS, float)
                    n = len(ks)
                    bias, mcse = R.mean(0), R.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.full(R.shape[1], np.nan)
                    rmse = np.sqrt((R ** 2).mean(0))
                    mean = lambda a: np.nan if not np.isfinite(a).any() else np.nanmean(a)
                    own = np.array([not nm.startswith("me ") for nm in names])     # measurement error sizes are listed, not summed
                    line = (100 * np.median(np.abs(bias[own])), 100 * np.median(mcse[own]), 100 * np.median(rmse[own]),
                            mean(C[:, own]), mean(CS[:, own]), int((~np.isfinite(C[:, own])).sum()))
                    say(f"   {x}  {line[0]:7.1f} {line[1]:7.1f} {line[2]:7.1f} {line[3]:6.2f} {line[4]:6.2f}   {line[5]}")
                    panel = "".join(meths)
                    summary.append([m, c, panel, x, n, *line])
                    for i, nm in enumerate(names):
                        params.append([m, c, panel, x, n, nm, recs[0]["truth"][i], bias[i], mcse[i], rmse[i], mean(C[:, i]), mean(CS[:, i])])
                if len(meths) > 1 and len(ks) > 1:
                    say("   paired: difference in mean |estimate/truth - 1| over parameters, % points (first minus second; negative")
                    say("   = first is closer), with its Monte Carlo s.e.")
                    err = {x: np.array([np.mean([abs(e / t - 1) for nm, t, e in zip(got[m, c, x][k]["names"], got[m, c, x][k]["truth"],
                           got[m, c, x][k]["estimate"]) if not nm.startswith("me ")]) for k in ks]) for x in meths}
                    for i, x in enumerate(meths):
                        for y in meths[i + 1:]:
                            d = 100 * (err[x] - err[y])
                            say(f"     {x}-{y}: {d.mean():7.1f} ({d.std(ddof=1) / np.sqrt(len(d)):.1f})")
    say()
    write("report_params.csv", "model case panel method datasets parameter truth rel_bias mcse rel_rmse cover_opg cover_sandwich", params)
    write("report_summary.csv", "model case panel method datasets med_abs_bias_pct med_mcse_pct med_rmse_pct cover_opg cover_sandwich se_missing", summary)


def side_by_side(got):
    say("3. MEASUREMENT ERROR CASES SIDE BY SIDE: median |estimate/truth - 1| in %, over parameters and the datasets that have")
    say("   the method in EVERY case shown in that row (number in brackets).")
    for m in MODELS:
        cases = sorted({k[1] for k in got if k[0] == m})
        if len(cases) < 2:
            continue
        say(f"\n{m:8s}" + "".join(f"{c:>11s}" for c in cases))
        for x in "abe":
            have = [c for c in cases if got.get((m, c, x))]
            sets = [{k for k, r in got[m, c, x].items() if has(r)} for c in have]
            ks = set.intersection(*sets) if sets else set()
            line = f"{x} ({len(ks):2d})  "
            for c in cases:
                v = [abs(e / t - 1) for k in ks if c in have for nm, t, e in zip(got[m, c, x][k]["names"], got[m, c, x][k]["truth"],
                     got[m, c, x][k]["estimate"]) if not nm.startswith("me ")]
                line += f"{100 * np.median(v):11.1f}" if v else f"{'-':>11s}"
            say(line)
    say()


def starts(rows):
    say("4. STARTING POINTS.  b: how many datasets have all three starts, and on how many the truth start beats the other two")
    say("   by more than 1 log point.  d: log likelihood minus that of the e-start fit, and the largest |difference of")
    say("   estimates| in e-start s.e.")
    by = defaultdict(dict)
    for r in rows.values():
        if r["method"] in "bd" and "single" not in r["key"] and has(r):
            by[r["method"], r["model"], label(r["case"]), r["dataset"]][r["variant"]] = r
    b = defaultdict(lambda: [0, 0])
    for (meth, m, c, k), v in by.items():
        if meth == "b" and {"base", "truth", "from-e"} <= set(v):
            b[m, c][0] += 1
            b[m, c][1] += v["truth"]["ll"] > max(v["base"]["ll"], v["from-e"]["ll"]) + 1
    for (m, c), (n, w) in sorted(b.items()):
        say(f"  b {m:7s}{c:10s} {w} of {n}")
    for (meth, m, c, k), v in sorted(by.items()):
        if meth not in "cd" or "from-e-polish" not in v:
            continue
        ref = v["from-e-polish"]
        _, _, e0, se = vectors(ref)
        for name in ("polish", "truth-polish"):
            if name in v:
                _, _, e, _ = vectors(v[name])
                z = np.abs(e - e0) / se
                say(f"  {meth} {m:7s}{c:8s} ds{k:3d} {name:13s} ll {v[name]['ll'] - ref['ll']:+8.2f}   max |diff|/s.e. {np.nanmax(z):6.1f}  median {np.nanmedian(z):5.2f}")
    say()


def irf(got):
    path = D / "irf.csv"
    say("5. IMPULSE RESPONSES: median whole-path error relative to the true response (%), shocks of one true s.d., median over")
    say("   datasets and variables.  other = at the bound (nkbase, sw); for borrow, whose limit binds normally, the slack regime.")
    if not path.exists():
        say("   not computed yet (python irf2.py)")
        return
    cells = defaultdict(list)
    have = set()
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["size"] != "fixed":
                continue
            k, c, x = int(r["dataset"]), label(r["case"]), r["method"]
            rec = got.get((r["model"], c, x), {}).get(k)
            if rec is None or rec["variant"] != r["variant"]:
                continue
            have.add((r["model"], c, x, k))
            if r["path_error"] not in ("", "nan"):
                cells[r["model"], c, x, k, r["state"], r["shock"]].append(float(r["path_error"]))
    table = []
    for m in MODELS:
        shocks = sorted({key[5] for key in cells if key[0] == m})
        for c in sorted({key[1] for key in cells if key[0] == m}):
            meths = [x for x in methods_of(got, m, c) if any(h[:3] == (m, c, x) for h in have)]
            sets = [{h[3] for h in have if h[:3] == (m, c, x)} for x in meths]
            ks = sorted(set.intersection(*sets)) if sets else []
            if not ks:
                continue
            missing = sum(1 for x in meths for k, r in got[m, c, x].items() if has(r) and (m, c, x, k) not in have)
            say(f"\n{m} {c}, {len(ks)} datasets" + (f"  ({missing} fits have no responses: not yet computed or no solution)" if missing else ""))
            say(f"   {'state':7s}{'m':2s}" + "".join(f"{s:>9s}" for s in shocks))
            for state in ("normal", "other"):
                for x in meths:
                    line = f"   {state:7s}{x:2s}"
                    for s in shocks:
                        v = [e for k in ks for e in cells.get((m, c, x, k, state, s), [])]
                        line += f"{100 * np.median(v):9.0f}" if v else f"{'-':>9s}"
                        if v:
                            table.append([m, c, x, state, s, len(ks), float(np.median(v))])
                    say(line)
    write("report_irf.csv", "model case method state shock datasets median_path_error", table)


def ess(v):
    """Effective draws by Geyer's initial positive sequence."""
    n = len(v)
    v = v - v.mean()
    if n < 10 or not v.any():
        return 0.0
    f = np.fft.rfft(v, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= ac[0]
    tau = -1.0
    for i in range(0, n - 1, 2):
        g = ac[i] + ac[i + 1]
        if g <= 0:
            break
        tau += 2 * g
    return n / max(tau, 1.0)


def mcmc(rows):
    say("\n6. MCMC (first fifth of each chain dropped).  Posterior mean/truth - 1, share of 95% intervals holding the truth,")
    say("   smallest and median effective draws over parameters.  A chain below a few hundred effective draws is not usable.")
    table = []
    for path in sorted(glob.glob(str(D / "mcmc_*_me*.jsonl"))):
        name, k, meth, case = Path(path).stem.split("_")[1:]
        fit = rows.get(f"{name}|{k}|e|{case}|base")
        lines = []
        for s in Path(path).read_text().splitlines():
            try:
                lines.append(json.loads(s))
            except json.JSONDecodeError:
                pass
        if fit is None or len(lines) < 50:
            say(f"  {name} {k} {meth} {case}: {len(lines)} draws, too few")
            continue
        kept = lines[len(lines) // 5:]
        X = np.array([l["x"] for l in kept])
        nat = X.copy()
        for i, nm in enumerate(fit["names"]):
            if nm in UNIT:
                nat[:, i] = 0.999 / (1 + np.exp(-X[:, i]))
            elif nm in ABOVE1:
                nat[:, i] = 1 + np.exp(X[:, i])
            else:
                nat[:, i] = np.exp(X[:, i])
        t = np.array(fit["truth"])
        lo, hi = np.percentile(nat, [2.5, 97.5], axis=0)
        n = np.array([ess(nat[:, i]) for i in range(len(t))])
        say(f"  borrow ds{k} {meth} {case}: {len(lines):6d} draws, acceptance {np.mean([l['a'] for l in lines]):.2f}, median |mean/truth-1| "
            f"{100 * np.median(np.abs(nat.mean(0) / t - 1)):5.1f}%, cover {np.mean((lo <= t) & (t <= hi)):.2f}, ess min {n.min():.0f} median {np.median(n):.0f}")
        for i, nm in enumerate(fit["names"]):
            table.append([name, k, meth, case, nm, t[i], nat[:, i].mean(), nat[:, i].std(), lo[i], hi[i], n[i], len(lines)])
    write("report_mcmc.csv", "model dataset method case parameter truth mean sd q025 q975 ess draws", table)


def write(name, head, table):
    with open(D / name, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head.split())
        w.writerows([[f"{v:.6g}" if isinstance(v, float) else v for v in row] for row in table])


if __name__ == "__main__":
    rows = read()
    got = collect(rows)
    want = jobs()
    counts(got, want, rows)
    tables(got)
    side_by_side(got)
    starts(rows)
    irf(got)
    mcmc(rows)
    (D / "report2.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))
