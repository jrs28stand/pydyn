#!/usr/bin/env python3
"""pydyn side of the simpsa (mode_compute=10) verification of optimizers/fs2000_10 (see docs/WRONGS_NOTES.md, third round).

    python simpsa_drive.py optimizers/fs2000_10 --mode record|replay|eval [--octave-log DIR] [--out DIR]

record : natural pydyn run, every objective call (x, f) of simpsa logged.
replay : simpsa gets as objective a table lookup of Octave's recorded values (call i -> value i); x of every call is compared bit
         for bit with Octave's.
eval   : pydyn's objective at every x Octave visited (the objective of the file's estimation, no optimiser).
"""
import argparse, os, shutil, sys, tempfile, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa
os.environ.setdefault("DYNARE_PREPROCESSOR", str(SRC / "build-octave/preprocessor/src/dynare-preprocessor"))
sys.path.insert(0, str(ROOT))


class _Stop(Exception):
    pass


def read_octave_log_flat(path):
    d = np.fromfile(path, dtype="<f8"); recs, i = [], 0
    while i < d.size:
        n = int(d[i]); recs.append((d[i + 1:i + 1 + n].copy(), float(d[i + 1 + n]))); i += n + 2
    return None, None, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test")
    ap.add_argument("--mode", default="record", choices=["record", "replay", "eval"])
    ap.add_argument("--octave-log", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default="", help="eval: comma-separated call indices (0-based within simpsa) to evaluate, others skipped")
    ap.add_argument("--trace-kalman", action="store_true", help="eval: print rcond, det and F of every period of the filter (Python path)")
    a = ap.parse_args()
    name = Path(a.test).name
    octdir = Path(a.octave_log or OUT / name)
    outdir = Path(a.out or OUT / name); outdir.mkdir(parents=True, exist_ok=True)
    import os as _os; _os.environ.setdefault("PYDYN_OCTAVE_EXACT", "1")  # comparisons with Octave run in Octave mode (pydyn's default is off)
    import pydyn.simpsa as ps
    _, _, allrecs = read_octave_log_flat(octdir / "log.bin")
    calls = allrecs[1:]      # call 0 = Octave's evaluation before the optimiser; simpsa's calls follow, then the Hessian and the rest (not read)
    rec = dict(x=[], f=[])
    info = dict(first_mismatch=None, nmismatch=0)
    pos = [0]
    orig = ps.simpsa

    def sp(fun, x0, lb, ub, options, rng, **kw):
        def f(x):
            xx = np.array(x, float).ravel()
            if a.mode == "replay":
                i = pos[0]; pos[0] += 1
                if i >= len(calls):
                    raise RuntimeError(f"replay: call {i} beyond Octave's {len(calls)}")
                xo, fo = calls[i]
                if not np.array_equal(xx, xo):
                    info["nmismatch"] += 1
                    if info["first_mismatch"] is None:
                        info["first_mismatch"] = i
                rec["x"].append(xx); rec["f"].append(fo)
                return fo
            v = fun(x)
            rec["x"].append(xx); rec["f"].append(float(np.asarray(v).ravel()[0]))
            return v
        if a.mode == "eval":
            sel = [int(q) for q in a.only.split(",")] if a.only else range(len(calls))
            if a.trace_kalman:
                import pydyn.kalman as pk
                o_fe = pk._forecast_error_inverse

                def fe(F, tol, rescale):
                    r = o_fe(F, tol, rescale)
                    print("F", repr(F.ravel().tolist()), "rescale", rescale, "->", None if r is None else (float(r[0]), np.isfinite(r[0])))
                    return r
                pk._forecast_error_inverse = fe
            rec["x"] = [calls[q][0] for q in sel]; rec["f"] = [float(np.asarray(fun(calls[q][0])).ravel()[0]) for q in sel]
            print("eval", sel, rec["f"], [calls[q][1] for q in sel])
            raise _Stop()
        return orig(f, x0, lb, ub, options, rng, **kw)
    ps.simpsa = sp
    scratch = Path(tempfile.mkdtemp(prefix="chkpy_", dir="/var/tmp"))
    final = np.array([])
    try:
        mod = prepare_scratch(a.test, scratch)
        import pydyn
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = pydyn.dynare(str(mod), replicate_dynare_bugs=bool(os.environ.get("PYDYN_ACCEPT_REPLICATE_BUGS")))
                oo = res.oo_
                final = np.asarray(oo.posterior.optimization.mode if hasattr(oo, "posterior") else oo["posterior"]["optimization"]["mode"], float).ravel()
            except _Stop:
                pass
            except Exception as e:                      # replay: the rest of the run is evaluated at the replayed end point
                print('after the optimiser:', type(e).__name__, str(e)[:100])
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    np.savez(outdir / f"{name}_{a.mode}.npz", x=np.array(rec["x"]), f=np.array(rec["f"]), final=final)
    print("calls", len(rec["f"]), "final", repr(final), info)

main()
