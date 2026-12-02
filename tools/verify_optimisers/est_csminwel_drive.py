#!/usr/bin/env python3
"""The first csminwel run of an estimation file (mode_compute=4) against Octave's recording of the objective calls.

    python est_csminwel_drive.py <test> <octave-log-dir> --mode eval|natural|replay [--replicate]

The Octave recording (octave_record.py) holds x and the objective of every call of dsge_likelihood in order; the first csminwel run
of the file is its first ``funcCount`` calls.  eval: pydyn's objective at Octave's x of each call (bitwise comparison).  natural: pydyn's
own run; the x of every call against Octave's (first mismatch).  replay: pydyn's csminwel gets Octave's objective values in call order
(x of every call checked against Octave's).
"""
import argparse, os, shutil, sys, tempfile, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa
os.environ.setdefault("DYNARE_PREPROCESSOR", str(SRC / "build-octave/preprocessor/src/dynare-preprocessor"))
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test"); ap.add_argument("octdir"); ap.add_argument("--mode", default="eval", choices=["eval", "natural", "replay", "noisy"])
    ap.add_argument("--noise", type=float, default=3e-15, help="noisy: relative amplitude of the uniform noise added to the objective")
    ap.add_argument("--noise-g", type=float, default=1e-12, help="noisy, analytic score: noise relative to max|g|")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replicate", action="store_true")
    ap.add_argument("--skip", type=int, default=1, help="Octave calls before csminwel starts (the call of initial_estimation_checks)")
    ap.add_argument("--ncalls", type=int, default=None, help="calls of the first csminwel run (default: funcCount of end.txt)")
    a = ap.parse_args()
    d = Path(a.octdir)
    raw = np.fromfile(d / "log.bin", dtype="<f8"); i = 0; recs = []
    while i < raw.size:
        n = int(raw[i])
        if n < 0:
            i += 3; continue
        recs.append((raw[i + 1:i + 1 + n].copy(), float(raw[i + 1 + n]))); i += n + 2
    nc = a.ncalls
    if nc is None:
        for ln in (d / "end.txt").read_text().split("\n"):
            if ln.startswith("funcCount"):
                nc = int(ln.split()[1])
    grp = recs[a.skip:a.skip + nc]
    G = {}                                       # call index (within grp) -> Octave's score, where analytic_derivation logged one
    gf = d / "log.bin.grad"
    if gf.exists():
        gr = np.fromfile(gf, dtype="<f8"); i = 0; j = a.skip       # the call of initial_estimation_checks has no score
        while i < gr.size:
            n = int(gr[i]); xg, gg = gr[i + 1:i + 1 + n], gr[i + 1 + n:i + 1 + 2 * n]; i += 1 + 2 * n
            while j < len(recs) and not np.array_equal(recs[j][0], xg):
                j += 1
            if j < len(recs):
                G[j - a.skip] = gg.copy(); j += 1
    import os as _os; _os.environ.setdefault("PYDYN_OCTAVE_EXACT", "1")  # comparisons with Octave run in Octave mode (pydyn's default is off)
    import pydyn.estimation as pe
    o_cw = pe.csminwel
    st = dict(k=0, first=None, calls=0, mism=0, out=None)

    def cw(fcn, x0, **kw):
        st["k"] += 1
        if st["k"] != 1:
            return o_cw(fcn, x0, **kw)
        if a.mode == "eval":
            fp = []
            for x, f in grp:
                r = (kw.get("analytic") or fcn)(x)
                fp.append(float(r[0]))
            fp, fo = np.array(fp), np.array([f for _, f in grp])
            fin = np.isfinite(fp) & np.isfinite(fo)
            print("calls", len(grp), "bitwise equal", int((fp == fo).sum()), "finite both", int(fin.sum()),
                  "max rel diff", float(np.max(np.abs(fp[fin] - fo[fin]) / np.abs(fo[fin]))),
                  "max |diff| in ulps of |f|", float(np.max(np.abs(fp[fin] - fo[fin]) / (np.spacing(np.abs(fo[fin]))))),
                  "non-finite (pydyn, octave)", int((~np.isfinite(fp)).sum()), int((~np.isfinite(fo)).sum()))
            bad = np.flatnonzero(fin & (fp != fo))
            print("first unequal call", int(bad[0]) if bad.size else None)
            return o_cw(fcn, x0, **{**kw, "nit": 0})
        pos = [0]

        def log(x):
            j = pos[0]; pos[0] += 1; st["calls"] += 1
            if j < len(grp) and not np.array_equal(np.asarray(x, float).ravel(), grp[j][0]):
                st["mism"] += 1
                if st["first"] is None:
                    print("   pydyn x", np.asarray(x, float).ravel().tolist(), "\n   octave x", grp[j][0].tolist(), "f", grp[j][1], "prev f", grp[j - 1][1] if j else None)
                    st["first"] = j
                    print("first x mismatch at call", j, "max rel", float(np.max(np.abs(np.asarray(x, float).ravel() - grp[j][0]) / np.maximum(np.abs(grp[j][0]), 1e-300))))
            return j
        if a.mode == "noisy":
            import hashlib

            def u_(x, tag, n=None):
                h = int.from_bytes(hashlib.sha256(np.asarray(x, float).tobytes() + bytes([a.seed, tag])).digest()[:4], "little")
                return np.random.default_rng([a.seed, h]).uniform(-1, 1, n)

            def f1(x):
                r = fcn(x)
                return (r[0] * (1 + a.noise * u_(x, 0)),) + tuple(r[1:])
            kw2 = dict(kw)
            if kw.get("analytic") is not None:                       # noise in the score too (relative to max|g|)
                an0 = kw["analytic"]

                def an_n(x):
                    f_, c_, p_, g_ = an0(x)
                    g_ = np.asarray(g_, float)
                    return f_ * (1 + a.noise * u_(x, 0)), c_, p_, g_ + a.noise_g * np.max(np.abs(g_)) * u_(x, 1, g_.size)
                kw2["analytic"] = an_n
            out = o_cw(f1, x0, **kw2)
            print("noisy seed", a.seed, "end", np.asarray(out["x"]).tolist(), "calls", out.get("fcount"))
            return out
        if a.mode == "natural":
            def f1(x):
                log(x); return fcn(x)
            kw2 = dict(kw)
            if kw.get("analytic") is not None:
                an0 = kw["analytic"]
                kw2["analytic"] = lambda x: (log(x), an0(x))[1]
            out = o_cw(f1, x0, **kw2)
        else:
            def f1(x):
                j = log(x)
                if j >= len(grp):
                    raise RuntimeError("more calls than Octave")
                if not np.isfinite(grp[j][1]):              # outside the bounds: the penalty is a function of x alone, pydyn's own
                    return fcn(x)
                return grp[j][1], 0, 0.0

            def an1(x):
                j = log(x)
                if j >= len(grp):
                    raise RuntimeError("more calls than Octave")
                if not np.isfinite(grp[j][1]):
                    return kw["analytic"](x)
                if j not in G:
                    raise RuntimeError(f"call {j}: pydyn asks for the score, Octave's record has none")
                return grp[j][1], 0, 0.0, G[j]
            kw2 = dict(kw)
            if kw.get("analytic") is not None:
                kw2["analytic"] = an1
            if os.environ.get('CSM_VERBOSE'):
                kw2['verbose'] = True
            out = o_cw(f1, x0, **kw2)
        st["out"] = out
        print("csminwel run: calls", st["calls"], "of Octave's", len(grp), "x mismatches", st["mism"], "first", st["first"], "end", np.asarray(out["x"]).tolist())
        return out
    pe.csminwel = cw
    sys.path.insert(0, str(Path(__file__).resolve().parent))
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
    print("Octave first run: last x", grp[-1][0].tolist(), "f", grp[-1][1])


main()
