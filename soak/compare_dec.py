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
