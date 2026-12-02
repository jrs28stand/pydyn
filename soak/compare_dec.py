"""Summaries for docs/OBC_SOAK.md 'Re-run, December 2026': python3 soak/compare_dec.py  (reads results_dec, compares with results of the first soak)."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent


def rows(p):
    f = R / p
    return [json.loads(l) for l in open(f)] if f.exists() else []


def vectors(rec):
    if "pts" in rec:
        yield from rec["pts"]
    elif "r" in rec:
        yield rec["r"]


def pair_stats(recs, nmax=None):
    out = defaultdict(lambda: dict(n=0, fin=0, only_news=0, only_occ=0, d=[]))
    for rec in recs:
        if nmax is not None and rec["i"] >= nmax:
            continue
        for r in vectors(rec):
            o, n = r.get("occbin"), r.get("news")
            if not o or not n:
                continue
            s = out[rec["case"]]
            s["n"] += 1
            fo, fn = isinstance(o[0], float) and o[1] == 0, isinstance(n[0], float) and n[1] == 0
            if fo and fn:
                s["fin"] += 1
                s["d"].append(abs(o[0] - n[0]))
            elif fo:
                s["only_occ"] += 1
            elif fn:
                s["only_news"] += 1
    return out


def fmt_pairs(ps):
    lines = ["| model | vector pairs | both finite | differ >1e-8 | >0.12 | >0.4 | max | news fails, occbin finite | occbin fails, news finite |", "|---|---|---|---|---|---|---|---|---|"]
    for case in sorted(ps):
        s = ps[case]
        d = np.array(s["d"]) if s["d"] else np.zeros(1)
        lines.append(f"| {case} | {s['n']} | {s['fin']} | {(d>1e-8).sum()} | {(d>0.12).sum()} | {(d>0.4).sum()} | {d.max():.3g} | {s['only_occ']} | {s['only_news']} |")
    return "\n".join(lines)


def main():
    new = rows("results_dec/A.jsonl")
    n_new = max([r["i"] for r in new], default=-1) + 1
    old = rows("results/A.jsonl")
    print(f"Part A: {n_new} tasks in the re-run; first soak restricted to the same {n_new} task indices\n")
    print("Re-run:\n" + fmt_pairs(pair_stats(new)) + "\n")
    print("First soak, same tasks:\n" + fmt_pairs(pair_stats(old, n_new)) + "\n")
    # per-task changes of the news value between first soak and re-run (same index = same vector)
    oldd = {r["i"]: r for r in old}
    chg = Counter()
    for r in new:
        o = oldd.get(r["i"])
        if not o or "r" not in r or "r" not in o:
            continue
        a, b = r["r"].get("news"), o["r"].get("news")
        if a and b and isinstance(a[0], float) and isinstance(b[0], float) and a[1] == 0 and b[1] == 0:
            chg[f"{r['case']}:{'same' if abs(a[0]-b[0])<1e-8 else 'changed'}"] += 1
        elif a and b:
            chg[f"{r['case']}:status {b[1]}->{a[1]}" if a[1] != b[1] else f"{r['case']}:same-status"] += 1
    print("news value, same vectors (single-vector tasks), first soak vs re-run:", dict(chg))


if __name__ == "__main__":
    main()


def part_d():
    import statistics
    D = rows("results_dec/D.jsonl")
    g = defaultdict(list)
    for r in D:
        g[(r["model"], r["cfg"])].append(r)
    print("\nPart D, runs:", len(D))
    print("| model | config | class | runs | completed | timeouts | raised: scope/status (counts a/b/c at the raise) | runs with drops | dropped (b+c) share of relevant, pooled | worst run share | worst period share | median s/period |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (mo, cf), rs in sorted(g.items()):
        ok = [r for r in rs if r.get("ok")]
        rais = Counter()
        cnt = Counter()
        firstp = []
        for r in rs:
            if r.get("fail"):
                f = r["fail"]
                rais[f"{f['scope']}/{f['status']}"] += 1
                for k, v in f["counts"].items():
                    cnt[k] += v
                firstp.append(f["period"])
        rel = sum(r["relevant"] for r in ok)
        bc = sum(r["db"] + r["dc"] for r in ok)
        da = sum(r["da"] for r in ok)
        wd = [r for r in ok if r["db"] + r["dc"] > 0]
        tm = [r["t_sim"] / r["periods"] for r in rs if "t_sim" in r and r["periods"]]
        cls = Counter(r.get("cls", "?") for r in rs).most_common(1)[0][0]
        other = Counter(r.get("err", "") for r in rs if r.get("err") and not r.get("fail"))
        rtxt = ", ".join(f"{k} x{v}" for k, v in rais.items()) + (f" (a={cnt['a']}, b={cnt['b']}, c={cnt['c']}; first periods {sorted(set(firstp))[:6]})" if rais else "")
        if other:
            rtxt += " other: " + str(dict(other))
        print(f"| {mo} | {cf} | {cls} | {len(rs)} | {len(ok)} | {sum(1 for r in rs if r.get('timeout'))} | {rtxt or '-'} | {len(wd)} | {bc/max(rel,1):.4f} ({bc}/{rel}) | {max([r['share_bc'] for r in ok], default=0):.4f} | {max([r['max_period_share'] for r in ok], default=0):.4f} | {statistics.median(tm) if tm else 0:.3f} |")


def part_b():
    B = rows("results_dec/B.jsonl")
    mc = [r for r in B if r["kind"] == "mcmc"]
    mo = [r for r in B if r["kind"] == "mode"]
    chains = Counter(r["chain"] for r in mc)
    print("\nPart B: mcmc segments", len(mc), "chains", dict(chains), "mode searches", len(mo))
    print("modes:", [(round(r["lp"], 2), round(r.get("occbin_at_mode", float('nan')), 2) if isinstance(r.get("occbin_at_mode"), float) else r.get("occbin_at_mode")) for r in mo])
    st = json.load(open(R / "state_dec/B.json"))
    print({k: v for k, v in st["counts"].items()}, st["kinds"], "chain state", {k: v for k, v in st.get("chain", {}).items() if k in ("na", "replay", "visits", "k")})


if __name__ == "__main__":
    part_d()
    part_b()
