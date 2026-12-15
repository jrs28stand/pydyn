# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Tier-2 timing of the extra cases (SW 2007, the fs2000 analytic_derivation pair): the same protocol and the same engine code as
``bench/tier2.py`` (fresh process per case and engine, cold call, then warm repeats in the same process, Octave re-timed here,
single-threaded BLAS/OpenMP, load-average check), for cases that are not entries of Dynare's test manifest.

    python3 bench/tier2_extra.py run    --out DIR [--engines octave pydyn pydyn-octave] [--only SUBSTR ...] [--smoke]
    python3 bench/tier2_extra.py report --out DIR

or all in one command, once the machine is idle: ``bench/run_tier2_extra.sh`` (run, then report).

Cases (``CASES``): ``sw2007`` (Dynare's tests/estimation/pct/SW_2007_fmincon_parallel.mod with ``-DParallel=false``, the same argument
for pydyn and Octave), ``sw2007_parallel`` (``-DParallel=true``, pydyn only, ``parallel_workers=2``: Octave's optim ``fmincon`` does not
know UseParallel, so a run of Octave would be the serial one), ``fs2000_ad_on`` / ``fs2000_ad_off`` (bench/cases/tier2_extra: the same
fs2000 posterior-mode search, with and without ``analytic_derivation``).  ``--smoke`` runs each case once, cold only (no warm repeats), to show
that it works; its numbers are not timings and are written under DIR/smoke only if ``--out`` says so.
Results: DIR/<engine>/<case>.json (resumable: an existing json is skipped).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tier2 as T  # noqa: E402

HERE = Path(__file__).resolve().parent
ALL = ["octave", "pydyn", "pydyn-octave"]
CASES = [
    dict(id="sw2007", title="Smets-Wouters 2007, fmincon (-DParallel=false)", src=T.SRC / "tests/estimation/pct",
         mod="SW_2007_fmincon_parallel.mod", args=["-DParallel=false"], engines=ALL),
    dict(id="sw2007_parallel", title="Smets-Wouters 2007, fmincon with UseParallel (-DParallel=true), pydyn only",
         src=T.SRC / "tests/estimation/pct", mod="SW_2007_fmincon_parallel.mod", args=["-DParallel=true"],
         pydyn_kw={"parallel_workers": 2}, engines=["pydyn", "pydyn-octave"]),
    dict(id="fs2000_ad_on", title="fs2000 posterior mode, csminwel, with analytic_derivation", src=HERE / "cases/tier2_extra",
         mod="fs2000_ad_on.mod", args=[], engines=ALL),
    dict(id="fs2000_ad_off", title="fs2000 posterior mode, csminwel, without analytic_derivation", src=HERE / "cases/tier2_extra",
         mod="fs2000_ad_off.mod", args=[], engines=ALL),
]


def _scratch(case):
    """tests/<case id>/ holds the case's folder (the layout tier2._run_octave / _run_pydyn expect), plus Dynare's tests/utils."""
    d = Path(tempfile.mkdtemp(prefix="t2x_", dir="/var/tmp"))
    dest = d / "tests" / case["id"]
    shutil.copytree(case["src"], dest)
    (d / "tests" / "utils").mkdir(exist_ok=True)
    return d, f"{case['id']}/{case['mod']}"


def run(a):
    out = Path(a.out)
    if a.smoke:
        T.WARM_SHORT = T.WARM_LONG = 0
    load1 = os.getloadavg()[0]
    if load1 > a.max_load and not a.smoke:
        raise SystemExit(f"load average {load1:.2f} > {a.max_load}: the protocol needs an idle machine (nothing was started)")
    (out).mkdir(parents=True, exist_ok=True)
    (out / "cases.json").write_text(json.dumps([{k: str(v) for k, v in c.items()} for c in CASES], indent=1))
    for c in CASES:
        if a.only and not any(o in c["id"] for o in a.only):
            continue
        for eng in a.engines:
            if eng not in c["engines"]:
                continue
            dest = out / eng / (c["id"] + ".json")
            if dest.exists():
                continue
            if os.getloadavg()[0] > a.max_load and not a.smoke:
                print(f"{time.strftime('%H:%M:%S')} waiting: load {os.getloadavg()[0]:.2f} > {a.max_load}", flush=True)
                while os.getloadavg()[0] > a.max_load:
                    time.sleep(30)
            dest.parent.mkdir(parents=True, exist_ok=True)
            scratch, mod = _scratch(c)
            entry = {"dynare_args": c["args"], "pydyn_kw": c.get("pydyn_kw"), "test": [mod]}
            load1 = os.getloadavg()[0]
            try:
                if eng == "octave":
                    res = T._run_octave(entry, mod, scratch, a.timeout)
                else:
                    res = T._run_pydyn(entry, mod, scratch, a.timeout, octave_mode=(eng == "pydyn-octave"))
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
            res.update(id=c["id"], engine=eng, loadavg_before=load1, loadavg_after=os.getloadavg()[0], smoke=bool(a.smoke),
                       finished=time.strftime("%Y-%m-%d %H:%M:%S"))
            dest.write_text(json.dumps(res, indent=1))
            cold = res.get("cold", {}).get("call_s")
            print(f"{time.strftime('%H:%M:%S')} {eng:12s} {res['status']:7s} {c['id']}  cold call {cold if cold is None else round(cold, 2)}"
                  f"  warm n={len(res['warm'])}  wall {res['process_wall_s']:.1f}  load {load1:.2f}->{res['loadavg_after']:.2f}", flush=True)
            if res["status"] != "ok":
                print("   ", (res.get("log") or "")[-600:].replace("\n", "\n    "), flush=True)
    print("DONE", flush=True)


def report(a):
    out = Path(a.out)
    rows = []
    for c in CASES:
        r = {}
        for eng in ALL:
            p = out / eng / (c["id"] + ".json")
            r[eng] = json.loads(p.read_text()) if p.exists() else None
        rows.append((c, r))
    L = ["# Tier-2 timing, extra cases: pydyn vs Dynare 7.2 / Octave 8.4", "",
         "Seconds. Same protocol as `tier2.py`. `x` = Octave / pydyn (above 1: pydyn faster); the pydyn columns are its default path "
         "(`pydyn`) and Octave mode with Dynare's bugs reproduced (`pydyn-octave`).", "",
         "| case | Octave cold | pydyn cold | x | pydyn-octave cold | x | Octave warm | pydyn warm | x | pydyn-octave warm | x |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, r in rows:
        def v(e, kind):
            return T._cell(r[e], kind)
        def x(o, p):
            return "" if not (o and p) else f"{o / p:.2f}"
        oc, pc, qc = v("octave", "cold"), v("pydyn", "cold"), v("pydyn-octave", "cold")
        ow, pw, qw = v("octave", "warm"), v("pydyn", "warm"), v("pydyn-octave", "warm")
        L.append(f"| {c['title']} | {T._f(oc)} | {T._f(pc)} | {x(oc, pc)} | {T._f(qc)} | {x(oc, qc)} | {T._f(ow)} | {T._f(pw)} | "
                 f"{x(ow, pw)} | {T._f(qw)} | {x(ow, qw)} |")
    byid = {c["id"]: r for c, r in rows}
    for e in ("pydyn", "pydyn-octave"):
        s, p = T._cell(byid["sw2007"][e], "cold"), T._cell(byid["sw2007_parallel"][e], "cold")
        if s and p:
            L.append(f"\nUseParallel (`{e}`, 2 workers), cold: serial {s:.1f} s, parallel {p:.1f} s, speed-up {s / p:.2f}x.")
    for e in ALL:
        on, off = T._cell(byid["fs2000_ad_on"][e], "cold"), T._cell(byid["fs2000_ad_off"][e], "cold")
        if on and off:
            L.append(f"\nanalytic_derivation (`{e}`), cold: with {on:.1f} s, without {off:.1f} s, ratio without/with {off / on:.2f}.")
    bad = [(c["id"], e, (r[e] or {}).get("status"), (r[e] or {}).get("warm_error") or (r[e] or {}).get("log", "")[-200:])
           for c, r in rows for e in ALL if r[e] and (r[e].get("status") != "ok" or r[e].get("warm_error"))]
    if bad:
        L += ["", "Runs with a problem:", ""] + [f"- `{i}` {e}: {s}; {m}" for i, e, s, m in bad]
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--engines", nargs="+", default=ALL, choices=ALL)
    r.add_argument("--only", nargs="*")
    r.add_argument("--timeout", type=int, default=3600)
    r.add_argument("--max-load", type=float, default=0.6)
    r.add_argument("--smoke", action="store_true", help="cold call only, no idle-machine requirement: shows that a case works")
    r.set_defaults(func=run)
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    p.set_defaults(func=report)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
