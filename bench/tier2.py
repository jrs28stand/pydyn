# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Tier-2 timing of pydyn against Dynare 7.2 / Octave 8.4 (protocol: claude/capabilities-and-profiling.md, "Timing in two tiers").

    python3 bench/tier2.py select --out DIR [--max-files 40]      # writes DIR/selection.json (curated files, all verdict match)
    python3 bench/tier2.py run    --out DIR [--engines octave pydyn] [--only SUBSTR ...]   # resumable
    python3 bench/tier2.py report --out DIR                         # writes DIR/report.md

Conditions (the protocol): single-threaded BLAS/OpenMP for both engines, an otherwise idle machine (the runner refuses to start
while the load average is above --max-load), Octave re-timed here (not taken from the reference store).

Per file and engine, one fresh process:
  * cold: the first ``dynare`` call of the process, plus the whole process wall time (start, imports/paths, the call);
  * warm: the same call repeated in the same process, 5 times if the cold call took at most 60 s, else 2 (a budget rule:
    the long estimation files would otherwise take hours each); the report gives the median.
Each call is split into the preprocessor and the rest ("compute"):
  * Octave: ``DynareInfo.time.preprocessor`` and ``.compute`` returned by ``dynare.m`` (the call total is measured around it);
  * pydyn: the time spent in ``pydyn.preprocessor.run_preprocessor`` during the call, and the rest of the call.
The two engines run the same Dynare preprocessor binary, but with different output options (pydyn asks for JSON), so the
preprocessor time is measured per engine rather than assumed equal.

pydyn runs on its default user path: numpy/OpenBLAS arithmetic (not Octave mode) and Dynare's bugs corrected (the default), with
a fresh, empty compiled-model cache for the cold run (``PYDYN_CACHE_DIR`` per file).  Files of a multi-file test entry get their
predecessors' outputs from the Octave reference store (``<ref>/_files``), the same for both engines; the selection takes only the
first file of each entry, so this is a safeguard.

Results: DIR/<engine>/<test id>.json; a file whose json exists is skipped (delete it to re-run).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))
from accept_manifest import load_manifest  # noqa: E402
from accept_octave import prepare_scratch, relid  # noqa: E402

SRC = Path(os.environ.get("DYNARE_SRC", "/home/claude/dl/src72"))
REF = Path(os.environ.get("PYDYN_ACCEPT_REF", "/home/claude/accept_ref"))
BASELINE = Path(os.environ.get("PYDYN_TIER2_VERDICTS", "/home/claude/sweep_wb/_verdicts.json"))
PREPROCESSOR = os.environ.get("DYNARE_PREPROCESSOR", str(SRC / "build-octave/preprocessor/src/dynare-preprocessor"))
THREADS = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "JULIA_NUM_THREADS")}
WARM_SHORT, WARM_LONG, WARM_THRESHOLD = 5, 2, 60.0

# Areas for the curated subset: test-folder prefixes -> area name (first match wins).
AREAS = [
    ("estimation/", "estimation"), ("optimizers/", "estimation"), ("fs2000/", "estimation"), ("dsge-var/", "estimation"),
    ("parallel/", "estimation"), ("prior_posterior_function/", "estimation"),
    ("kalman", "kalman / smoother"), ("observation_trends", "kalman / smoother"), ("filter_step_ahead", "kalman / smoother"),
    ("smoother2histval", "kalman / smoother"), ("measurement_errors", "kalman / smoother"),
    ("particle/", "nonlinear estimation"),
    ("deterministic_simulations/", "perfect foresight"), ("solve_algo", "perfect foresight"), ("lmmcp/", "perfect foresight"),
    ("block_bytecode/", "block / bytecode"),
    ("ep/", "extended path"), ("occbin/", "occbin"),
    ("stochastic_simulations/", "stochastic simulation"), ("moments/", "moments"), ("conditional_variance_decomposition/", "moments"),
    ("decision_rules/", "decision rules"), ("k_order", "decision rules"), ("second_order", "decision rules"),
    ("optimal_policy/", "optimal policy"), ("discretionary_policy/", "optimal policy"),
    ("identification/", "identification"), ("gsa/", "sensitivity"),
    ("forecast", "forecasting"), ("conditional_forecasts/", "forecasting"),
    ("shock_decomposition/", "shock decomposition"),
    ("pac/", "VAR / PAC models"), ("var-expectations/", "VAR / PAC models"), ("trend-component", "VAR / PAC models"),
    ("model-inversion/", "model inversion"),
    ("steady_state/", "steady state"), ("steady_state_operator/", "steady state"),
]


def area_of(tid):
    for prefix, name in AREAS:
        if tid.startswith(prefix):
            return name
    return "other"


def _entries():
    """test id -> (manifest entry, .mod path relative to tests/)."""
    out = {}
    for e in load_manifest(SRC):
        for m in e["test"]:
            if m.endswith(".mod"):
                out[relid(m)] = (e, m)
    return out


# ------------------------------------------------------------------------------------------------------------------ select
def select(a):
    verdicts = {x["file"]: x["verdict"] for x in json.loads(BASELINE.read_text())}
    entries = _entries()
    cand = []
    for tid, v in verdicts.items():
        if v != "match" or tid not in entries:
            continue
        e, m = entries[tid]
        if [t for t in e["test"] if t.endswith(".mod")][0] != m:
            continue        # only the first file of a test entry: later files need their predecessors' outputs in the folder
        rj = REF / (tid + ".json")
        pj = BASELINE.parent / (tid + ".json")
        if not rj.exists() or not pj.exists():
            continue
        r, p = json.loads(rj.read_text()), json.loads(pj.read_text())
        if r.get("status") != "ok" or p.get("status") != "ok":
            continue
        cand.append(dict(id=tid, area=area_of(tid), octave_ref_elapsed=r.get("elapsed"), pydyn_sweep_first_s=p.get("first_s")))
    # Octave's stored elapsed was taken two at a time on a shared machine, including Octave's start-up: used only to rank.
    cand = [c for c in cand if (c["octave_ref_elapsed"] or 0) > 2 and (c["octave_ref_elapsed"] or 0) <= a.max_ref_elapsed]
    by_area = {}
    for c in sorted(cand, key=lambda c: -c["octave_ref_elapsed"]):
        by_area.setdefault(c["area"], []).append(c)
    chosen, folders = [], set()
    # round-robin over areas, the slowest file first, at most one file per folder, until --max-files
    while len(chosen) < a.max_files and any(by_area.values()):
        for area in sorted(by_area):
            lst = by_area[area]
            while lst and str(Path(lst[0]["id"]).parent) in folders:
                lst.pop(0)
            if lst and len(chosen) < a.max_files and sum(c["area"] == area for c in chosen) < a.per_area:
                c = lst.pop(0)
                chosen.append(c)
                folders.add(str(Path(c["id"]).parent))
            elif lst and sum(c["area"] == area for c in chosen) >= a.per_area:
                lst.clear()
    chosen.sort(key=lambda c: (c["area"], c["id"]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps({"baseline": str(BASELINE), "rule": vars(a) | {"func": None}, "files": chosen}, indent=1, default=str))
    est = sum(c["octave_ref_elapsed"] for c in chosen)
    print(f"{len(chosen)} files in {len(set(c['area'] for c in chosen))} areas; sum of stored Octave elapsed {est / 60:.0f} min")
    for c in chosen:
        print(f"  {c['area']:22s} {c['id']:70s} octave(ref) {c['octave_ref_elapsed']:7.1f}  pydyn(sweep) {c['pydyn_sweep_first_s']}")


# ------------------------------------------------------------------------------------------------------------------ run
OCTAVE_FN = r"""function t2run(modname, args, outfile)
% Tier-2 timing: cold call, then warm repeats in the same process.  Variables are local to this function, so dynare.m's
% workspace handling cannot touch them.
fid = fopen(outfile, 'w');
t0 = tic;
info = dynare(modname, args{:});
tc = toc(t0);
fprintf(fid, 'cold %.6f %.6f %.6f\n', tc, info.time.preprocessor, info.time.compute);
if tc <= @THR@, nw = @SHORT@; else, nw = @LONG@; end
for i = 1:nw
  try
    t0 = tic;
    info = dynare(modname, args{:});
    tw = toc(t0);
    fprintf(fid, 'warm %.6f %.6f %.6f\n', tw, info.time.preprocessor, info.time.compute);
  catch e
    fprintf(fid, 'warmfail %s\n', strrep(e.message, char(10), ' '));
    break
  end
end
fclose(fid);
end
"""

OCTAVE_MAIN = r"""warning('off', 'Octave:shadowed-function');
addpath('%(src)s/matlab');
addpath('%(src)s/tests/utils');
addpath('%(stubs)s');
addpath('%(fn_dir)s');
for p__ = {'control','datatypes','io','optim','statistics'}, try, pkg('load', p__{1}); catch, end, end
more off
cd('%(cwd)s');
try
  t2run('%(mod)s', {'console', 'nograph'%(args)s}, '%(timing)s');
catch exception
  fprintf('T2_ERROR: %%s\n', strrep(exception.message, char(10), ' | '));
end
exit(0);
"""

PYDYN_WORKER = r'''
import json, os, sys, time, warnings
t_import = time.time()
import pydyn
import pydyn.preprocessor as pp
import_s = time.time() - t_import
mod, outfile, thr, nshort, nlong = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
kw = {"replicate_dynare_bugs": True} if os.environ.get("T2_REPLICATE") == "1" else {}
kw.update(json.loads(os.environ.get("T2_KW", "{}")))                  # extra keyword arguments of pydyn.dynare (bench/tier2_extra.py)
cmdargs = json.loads(os.environ.get("T2_ARGS", "[]"))                  # command-line options of dynare, e.g. -DParallel=false
_orig = pp.run_preprocessor
acc = [0.0]
def _timed(*a, **k):
    t = time.time()
    try:
        return _orig(*a, **k)
    finally:
        acc[0] += time.time() - t
pp.run_preprocessor = _timed
def call():
    acc[0] = 0.0
    t = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(mod, *cmdargs, **kw)
    tot = time.time() - t
    return {"call_s": tot, "pre_s": acc[0], "compute_s": tot - acc[0]}
res = {"import_s": import_s, "cold": call(), "warm": []}
n = nshort if res["cold"]["call_s"] <= thr else nlong
for i in range(n):
    try:
        res["warm"].append(call())
    except Exception as e:  # noqa: BLE001
        res["warm_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        break
json.dump(res, open(outfile, "w"))
'''


def _octave_stubs(work):
    """Graphics stubs (as the reference runs used), so 'nograph' leftovers cannot open windows or fail."""
    ref_stubs = REF / "_stubs"
    if ref_stubs.is_dir():
        return ref_stubs
    raise SystemExit(f"no graphics stubs at {ref_stubs}: run tools/accept_octave.py once to create them")


def _prepare(entry, mod, scratch):
    prepare_scratch(entry, SRC, scratch)
    # predecessors' outputs, from the Octave reference store (same for both engines)
    for prev in entry["test"]:
        if prev == mod:
            break
        art = REF / "_files" / relid(prev)
        if art.is_dir():
            dest = scratch / "tests" / Path(prev).parent
            for f in art.rglob("*"):
                if f.is_file():
                    t = dest / f.relative_to(art)
                    t.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(f, t)


def _run_octave(entry, mod, scratch, timeout):
    cwd = (scratch / "tests" / Path(mod).parent).resolve()
    fn_dir = scratch / "_t2fn"
    fn_dir.mkdir()
    (fn_dir / "t2run.m").write_text(OCTAVE_FN.replace("@THR@", f"{WARM_THRESHOLD:g}").replace("@SHORT@", str(WARM_SHORT)).replace("@LONG@", str(WARM_LONG)))
    timing = scratch / "t2_timing.txt"
    args = "".join(f", '{x}'" for x in entry.get("dynare_args", []))
    script = scratch / "t2_main.m"
    script.write_text(OCTAVE_MAIN % dict(src=SRC, stubs=_octave_stubs(scratch), fn_dir=fn_dir, cwd=cwd, mod=Path(mod).name,
                                         args=args, timing=timing))
    env = {**os.environ, **THREADS, "GLIBC_TUNABLES": "glibc.rtld.execstack=2", "source_root": str(SRC),
           "DYNARE_BUILD_DIR": str(SRC / "build-octave"), **entry.get("env", {})}
    t = time.time()
    try:
        r = subprocess.run(["octave", "--no-gui", "--no-init-file", "--quiet", str(script)], capture_output=True, text=True,
                           timeout=timeout, env=env, cwd=str(cwd), start_new_session=True)
        log = r.stdout[-3000:] + r.stderr[-2000:]
        status = "ok"
    except subprocess.TimeoutExpired:
        status, log = "timeout", "timeout"
    wall = time.time() - t
    res = {"status": status, "process_wall_s": wall, "warm": []}
    if timing.exists():
        for ln in timing.read_text().splitlines():
            parts = ln.split()
            if parts[0] in ("cold", "warm"):
                d = {"call_s": float(parts[1]), "pre_s": float(parts[2]), "compute_s": float(parts[3])}
                if parts[0] == "cold":
                    res["cold"] = d
                else:
                    res["warm"].append(d)
            elif parts[0] == "warmfail":
                res["warm_error"] = ln[9:300]
    if "cold" not in res:
        res["status"] = "error" if status == "ok" else status
        res["log"] = log[-1500:]
    elif "T2_ERROR" in log:
        res["note"] = [ln for ln in log.splitlines() if ln.startswith("T2_ERROR")][:1]
    return res


def _run_pydyn(entry, mod, scratch, timeout, octave_mode=False):
    path = (scratch / "tests" / mod).resolve()
    worker = scratch / "t2_pydyn_worker.py"
    worker.write_text(PYDYN_WORKER)
    outfile = scratch / "t2_pydyn.json"
    cache = scratch / "_pydyn_cache"
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYDYN_")}
    env.update(THREADS, PYDYN_CACHE_DIR=str(cache), DYNARE_PREPROCESSOR=PREPROCESSOR, PYTHONPATH=str(ROOT))
    if entry.get("dynare_args"):
        env["T2_ARGS"] = json.dumps(list(entry["dynare_args"]))
    if entry.get("pydyn_kw"):
        env["T2_KW"] = json.dumps(entry["pydyn_kw"])
    if octave_mode:      # the mode behind the acceptance verdicts: Octave 8.4's arithmetic, Dynare's bugs reproduced
        env.update(PYDYN_OCTAVE_EXACT="1", T2_REPLICATE="1")
    t = time.time()
    try:
        r = subprocess.run([sys.executable, str(worker), str(path), str(outfile), str(WARM_THRESHOLD), str(WARM_SHORT), str(WARM_LONG)],
                           capture_output=True, text=True, timeout=timeout, env=env, cwd=str(path.parent), start_new_session=True)
        status, log = ("ok" if r.returncode == 0 else "error"), (r.stdout[-1500:] + r.stderr[-2500:])
    except subprocess.TimeoutExpired:
        status, log = "timeout", "timeout"
    wall = time.time() - t
    res = {"status": status, "process_wall_s": wall, "warm": []}
    if outfile.exists():
        res.update(json.loads(outfile.read_text()))
        res["status"] = "ok"
    else:
        res["log"] = log
    return res


def run(a):
    out = Path(a.out)
    sel = json.loads((out / "selection.json").read_text())["files"]
    entries = _entries()
    load1 = os.getloadavg()[0]
    if load1 > a.max_load:
        raise SystemExit(f"load average {load1:.2f} > {a.max_load}: the protocol needs an idle machine")
    for c in sel:
        tid = c["id"]
        if a.only and not any(o in tid for o in a.only):
            continue
        entry, mod = entries[tid]
        for eng in a.engines:
            dest = out / eng / (tid + ".json")
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            scratch = Path(tempfile.mkdtemp(prefix="t2_", dir="/var/tmp"))
            try:
                _prepare(entry, mod, scratch)
                if eng == "octave":
                    res = _run_octave(entry, mod, scratch, a.timeout)
                else:
                    res = _run_pydyn(entry, mod, scratch, a.timeout, octave_mode=(eng == "pydyn-octave"))
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
            res.update(id=tid, engine=eng, loadavg_before=load1, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
            dest.write_text(json.dumps(res, indent=1))
            cold = res.get("cold", {}).get("call_s")
            print(f"{time.strftime('%H:%M:%S')} {eng:6s} {res['status']:7s} {tid}  cold call {cold if cold is None else round(cold, 2)}"
                  f"  warm n={len(res['warm'])}  wall {res['process_wall_s']:.1f}", flush=True)
            load1 = os.getloadavg()[0]
    print("DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------------ report
def _med(xs):
    return statistics.median(xs) if xs else None


def _f(x):
    return "" if x is None else (f"{x:.2f}" if x < 100 else f"{x:.0f}")


def _cell(res, kind):
    if not res or res.get("status") != "ok" or "cold" not in res:
        return None
    if kind == "cold":
        return res["cold"]["call_s"]
    if kind == "warm":
        return _med([w["call_s"] for w in res["warm"]])
    return _med([w["compute_s"] for w in res["warm"]])


def report(a):
    out = Path(a.out)
    sel = json.loads((out / "selection.json").read_text())["files"]
    numpy_v = {}
    if a.numpy_verdicts and Path(a.numpy_verdicts).exists():
        numpy_v = {x["file"]: x["verdict"] for x in json.loads(Path(a.numpy_verdicts).read_text())}
    engines = [e for e in ("pydyn", "pydyn-octave") if (out / e).is_dir()]
    rows = []
    for c in sel:
        r = {}
        for eng in ("octave", *engines):
            p = out / eng / (c["id"] + ".json")
            r[eng] = json.loads(p.read_text()) if p.exists() else None
        rows.append((c, r))
    lines = ["# Tier-2 timing: pydyn vs Dynare 7.2 / Octave 8.4", "",
             "Single-threaded BLAS/OpenMP, idle machine, both engines timed here. Seconds. `cold` = first `dynare` call in a fresh",
             "process; `warm` = median of the repeats in the same process (5 if the cold call took at most 60 s, else 2); `excl. pre` =",
             "the warm call minus that engine's preprocessor time. `x` = Octave / pydyn (above 1: pydyn faster). Every file has the",
             "acceptance verdict `match` in pydyn's Octave mode (Octave 8.4's arithmetic, Dynare's bugs reproduced).", ""]
    titles = {"pydyn": "pydyn's default path (numpy/OpenBLAS arithmetic, Dynare's bugs corrected): what users run",
              "pydyn-octave": "pydyn in Octave mode with Dynare's bugs reproduced: the path the `match` verdicts were obtained on"}
    summary = []
    for eng in engines:
        lines += [f"## {titles[eng]}", ""]
        extra = eng == "pydyn" and numpy_v
        lines += ["| area | file | Octave cold | pydyn cold | x | Octave warm | pydyn warm | x | Octave warm excl. pre | pydyn warm excl. pre | x |"
                  + (" verdict on this path |" if extra else ""),
                  "|---|---|---|---|---|---|---|---|---|---|---|" + ("---|" if extra else "")]
        ratios = {"cold": [], "warm": [], "warm excl. pre": []}
        for c, r in rows:
            cells = []
            for kind, key in (("cold", "cold"), ("warm", "warm"), ("warm_ex", "warm excl. pre")):
                ov, pv = _cell(r["octave"], kind), _cell(r[eng], kind)
                x = ov / pv if ov and pv else None
                if x:
                    ratios[key].append(x)
                cells += [_f(ov), _f(pv), "" if x is None else f"{x:.2f}"]
            lines.append(f"| {c['area']} | `{c['id']}` | " + " | ".join(cells) + " |" + (f" {numpy_v.get(c['id'], '')} |" if extra else ""))
        lines += ["", "Geometric means of x over the files with both numbers:", ""]
        for kind, xs in ratios.items():
            if xs:
                gm = statistics.geometric_mean(xs)
                lines.append(f"- {kind}: **{gm:.1f}x** over {len(xs)} files (pydyn faster on {sum(x > 1 for x in xs)}; "
                             f"range {min(xs):.2f}x to {max(xs):.0f}x)")
                summary.append((eng, kind, gm, len(xs)))
        lines.append("")
    fails = [(c["id"], eng, (r[eng] or {}).get("status"), (r[eng] or {}).get("warm_error") or (r[eng] or {}).get("log", "")[-200:])
             for c, r in rows for eng in ("octave", *engines) if r[eng] and (r[eng].get("status") != "ok" or r[eng].get("warm_error"))]
    if fails:
        lines += ["Runs with a problem (a failed warm repeat leaves the cold time standing):", ""]
        lines += [f"- `{i}` {e}: {s}; {m}" for i, e, s, m in fails]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--out", required=True)
    s.add_argument("--max-files", type=int, default=40)
    s.add_argument("--per-area", type=int, default=3)
    s.add_argument("--max-ref-elapsed", type=float, default=300.0)
    s.set_defaults(func=select)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--engines", nargs="+", default=["octave", "pydyn"], choices=["octave", "pydyn", "pydyn-octave"])
    r.add_argument("--only", nargs="*")
    r.add_argument("--timeout", type=int, default=3600)
    r.add_argument("--max-load", type=float, default=0.6)
    r.set_defaults(func=run)
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    p.add_argument("--numpy-verdicts", help="_verdicts.json of an acceptance run on the default path (accept_pydyn --numpy-path)")
    p.set_defaults(func=report)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
