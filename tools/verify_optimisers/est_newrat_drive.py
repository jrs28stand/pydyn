#!/usr/bin/env python3
"""The first newrat run of an estimation file (Dynare's default ``mode_compute=5``) against Octave's recording of the objective calls.

    python est_newrat_drive.py <test> <octave-log-dir> --mode eval|natural|replay|noisy [--ncalls N] [--skip 1]

The recording (octave_record.py with CHK_LIK=1 in the environment) holds x and the objective of every call of dsge_likelihood in order,
and in ``log.bin.lik`` the per-period contributions (x, n, lik) of the calls that asked for them (newrat's outer product gradient).
eval: pydyn's objective (value and contributions) at Octave's x of each call, bitwise.  natural: pydyn's own run, first call whose x
differs from Octave's.  replay: pydyn's newrat is given Octave's values (and contributions) in call order.  noisy: pydyn's objective times
(1 + noise u(x)).
"""
import argparse, hashlib, os, shutil, sys, tempfile, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa
os.environ.setdefault("DYNARE_PREPROCESSOR", str(SRC / "build-octave/preprocessor/src/dynare-preprocessor"))
sys.path.insert(0, str(ROOT))


def read_log(d):
    raw = np.fromfile(d / "log.bin", dtype="<f8"); i = 0; recs = []
    while i < raw.size:
        n = int(raw[i])
        if n < 0:
            i += 3; continue
        recs.append((raw[i + 1:i + 1 + n].copy(), float(raw[i + 1 + n]))); i += n + 2
    L = {}
    lf = d / "log.bin.lik"
    if lf.exists():
        lr = np.fromfile(lf, dtype="<f8"); i = 0; j = 0
        while i < lr.size:
            n = int(lr[i]); xl = lr[i + 1:i + 1 + n]; m = int(lr[i + 1 + n]); lik = lr[i + 2 + n:i + 2 + n + m].copy(); i += 2 + n + m
            while j < len(recs) and not np.array_equal(recs[j][0], xl):
                j += 1
            if j < len(recs):
                L[j] = lik; j += 1
    return recs, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test"); ap.add_argument("octdir"); ap.add_argument("--mode", default="natural", choices=["eval", "natural", "replay", "noisy"])
    ap.add_argument("--noise", type=float, default=3e-15); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replicate", action="store_true")
    ap.add_argument("--skip", type=int, default=1)
    ap.add_argument("--ncalls", type=int, default=100000, help="calls of the first newrat run (upper bound; the run stops by itself)")
    a = ap.parse_args()
    recs, L = read_log(Path(a.octdir))
    grp = recs[a.skip:a.skip + a.ncalls]
    import os as _os; _os.environ.setdefault("PYDYN_OCTAVE_EXACT", "1")  # comparisons with Octave run in Octave mode (pydyn's default is off)
    import pydyn.newrat as pn
    o_nr = pn.newrat
    st = dict(k=0, first=None, calls=0, mism=0, bad_lik=0)

    def nr(fcn, x0, *args, **kw):
        st["k"] += 1
        if st["k"] != 1:
            return o_nr(fcn, x0, *args, **kw)
        pos = [0]

        def log(x):
            j = pos[0]; pos[0] += 1; st["calls"] += 1
            if j < len(grp) and not np.array_equal(np.asarray(x, float).ravel(), grp[j][0]):
                st["mism"] += 1
                if st["first"] is None:
                    st["first"] = j
                    print("first x mismatch at call", j, "max rel", float(np.max(np.abs(np.asarray(x, float).ravel() - grp[j][0]) / np.maximum(np.abs(grp[j][0]), 1e-300))))
                    print("   pydyn x", np.asarray(x, float).ravel().tolist(), "\n   octave x", grp[j][0].tolist(), "f", grp[j][1])
            return j
        if a.mode == "eval":
            fp, fo, nl, lmax = [], [], 0, 0.0
            for j, (x, f) in enumerate(grp):
                r = fcn(x); fp.append(float(r[0])); fo.append(f)
                if j + a.skip in L and r[3] is not None:
                    nl += 1; lmax = max(lmax, float(np.max(np.abs(np.asarray(r[3]) - L[j + a.skip]))))
            fp, fo = np.array(fp), np.array(fo)
            fin = np.isfinite(fp) & np.isfinite(fo)
            print("calls", len(grp), "bitwise equal", int((fp == fo).sum()), "finite both", int(fin.sum()),
                  "max rel diff", float(np.max(np.abs(fp[fin] - fo[fin]) / np.abs(fo[fin]))),
                  "max |diff| in ulps", float(np.max(np.abs(fp[fin] - fo[fin]) / np.spacing(np.abs(fo[fin])))),
                  "contributions compared", nl, "max |diff|", lmax)
            return o_nr(fcn, x0, *args, **{**kw, "nit": 0})
        if a.mode == "noisy":
            def u_(x):
                h = int.from_bytes(hashlib.sha256(np.asarray(x, float).tobytes() + bytes([a.seed])).digest()[:4], "little")
                return np.random.default_rng([a.seed, h]).uniform(-1, 1)

            def f1(x):
                r = fcn(x)
                return (r[0] * (1 + a.noise * u_(x)),) + tuple(r[1:])
            out = o_nr(f1, x0, *args, **kw)
        elif a.mode == "natural":
            def f1(x):
                log(x); return fcn(x)
            out = o_nr(f1, x0, *args, **kw)
        else:
            def f1(x):
                j = log(x)
                if j >= len(grp):
                    raise RuntimeError("more calls than Octave")
                r = fcn(x)
                if not np.isfinite(grp[j][1]) or r[1]:          # outside the bounds / failed: the penalty is a function of x alone
                    return r
                if (j + a.skip) in L:
                    return grp[j][1], 0, 0.0, L[j + a.skip]
                st["bad_lik"] += 1
                return grp[j][1], 0, 0.0, r[3]
            out = o_nr(f1, x0, *args, **kw)
        print("newrat run: calls", st["calls"], "x mismatches", st["mism"], "first", st["first"], "no-lik calls", st["bad_lik"],
              "iterations", out.get("iterations"), "fcount", out.get("fcount"), "\n   end", np.asarray(out["x"]).tolist(), "f", out.get("f"))
        return out
    pn.newrat = nr
    scratch = Path(tempfile.mkdtemp(prefix="chkest_", dir="/var/tmp"))
    try:
        mod = prepare_scratch(a.test, scratch)
        import pydyn
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                pydyn.dynare(str(mod), replicate_dynare_bugs=a.replicate)
            except Exception as e:  # noqa
                print("run stopped:", type(e).__name__, str(e)[:100])
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


main()
