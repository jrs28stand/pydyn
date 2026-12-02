#!/usr/bin/env python3
"""The same four checks for an ``osr`` test file (optimal_policy/OSR/...): optimisers fminunc (opt_algo=3) and csminwel (default).

    python osr_drive.py optimal_policy/OSR/osr_obj_corr_algo_3 --mode record|replay|eval

Needs the Octave recording of the file (``octave_record.py``): one group of ``osr.objective`` calls per optimiser run (the
``dynare_minimize_objective`` copy writes a marker at each start).  The optimiser runs of pydyn are matched to the groups in order.
record: pydyn's own objective; replay: the optimisers get Octave's values in call order (x compared bit for bit);
eval: pydyn's objective at every x of Octave's groups.  Output: <out>/<name>_<mode>.pkl
"""
import argparse, os, pickle, shutil, sys, tempfile, warnings
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa
os.environ.setdefault("DYNARE_PREPROCESSOR", str(SRC / "build-octave/preprocessor/src/dynare-preprocessor"))
sys.path.insert(0, str(ROOT))


def octave_groups(path):
    d = np.fromfile(path, dtype="<f8"); i = 0; groups = [[]]
    while i < d.size:
        n = int(d[i])
        if n < 0:
            groups.append([]); i += 3; continue
        groups[-1].append((d[i + 1:i + 1 + n].copy(), float(d[i + 1 + n]))); i += n + 2
    return groups[1:]                                   # drop the calls before the first optimiser


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test"); ap.add_argument("--mode", default="record", choices=["record", "replay", "eval", "noisy"])
    ap.add_argument("--noise", type=float, default=0.0, help="noisy: relative amplitude of uniform noise on the objective")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    name = Path(a.test).name
    d = OUT / name
    groups = octave_groups(d / "log.bin")
    import os as _os; _os.environ.setdefault("PYDYN_OCTAVE_EXACT", "1")  # comparisons with Octave run in Octave mode (pydyn's default is off)
    import pydyn.estimation as pe
    import pydyn.fminunc as pf
    runs = []                                           # per optimiser run: dict(x=[], f=[], end=, kind=)
    state = {"k": 0}
    o_cw, o_fu = pe.csminwel, pf.fminunc

    def begin(kind):
        r = dict(kind=kind, x=[], f=[], mismatch=0, first_mismatch=None, ncalls=0)
        runs.append(r)
        k = state["k"]; state["k"] += 1
        return r, groups[k] if k < len(groups) else []

    def make(fun, r, grp, replay, ret):
        pos = [0]

        def g(x):
            xx = np.array(x, float).ravel()
            if replay:
                i = pos[0]; pos[0] += 1
                xo, fo = grp[i]
                if not np.array_equal(xx, xo):
                    r["mismatch"] += 1
                    if r["first_mismatch"] is None:
                        r["first_mismatch"] = i
                r["x"].append(xx.copy()); r["f"].append(fo)
                return ret(fo)
            v = fun(x)
            if a.mode == "noisy":
                import hashlib
                u = np.random.default_rng([a.seed, int.from_bytes(hashlib.sha256(xx.tobytes()).digest()[:4], 'little')]).uniform(-1, 1)
                v = (v[0] * (1 + a.noise * u),) + tuple(v[1:]) if isinstance(v, tuple) else v * (1 + a.noise * u)
            r["x"].append(xx.copy()); r["f"].append(float(v[0] if isinstance(v, tuple) else v))
            return v
        return g

    def cw(fcn, x0, **kw):
        r, grp = begin("csminwel")
        if a.mode == "eval":
            r["x"] = [c[0] for c in grp]; r["f"] = [float(fcn(c[0])[0]) for c in grp]
            return o_cw(lambda x: (0.0, 0, 0.0), x0, **kw)       # nothing else needed
        out = o_cw(make(fcn, r, grp, a.mode == "replay", lambda fo: (fo, 0, 0.0)), x0, **kw)
        r["end"] = np.asarray(out["x"], float); r["info"] = dict(iterations=out["iterations"], fcount=out["fcount"])
        return out

    def fu(fun, x0, **kw):
        r, grp = begin("fminunc")
        if a.mode == "eval":
            r["x"] = [c[0] for c in grp]; r["f"] = [float(fun(c[0])) for c in grp]
            return np.asarray(x0, float), 0.0, 1, dict(iterations=0, funcCount=0)
        out = o_fu(make(fun, r, grp, a.mode == "replay", lambda fo: fo), x0, trace=lambda *t: r.setdefault('trace', []).append(tuple(np.array(v, float).copy() for v in t)), **kw)
        r["end"] = np.asarray(out[0], float); r["info"] = out[3]
        return out

    pe.csminwel, pf.fminunc = cw, fu
    scratch = Path(tempfile.mkdtemp(prefix="chkosr_", dir="/var/tmp"))
    try:
        mod = prepare_scratch(a.test, scratch)
        import pydyn
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = pydyn.dynare(str(mod))
            except Exception as e:  # noqa
                print("run stopped:", type(e).__name__, str(e)[:100])
                res = None
        final = None if res is None else res.oo_["osr"]["optim_params"]
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    pickle.dump(dict(runs=runs, final=final), open(d / f"{name}_{a.mode}{'_%g_%d' % (a.noise, a.seed) if a.mode == 'noisy' else ''}.pkl", "wb"))
    for r in runs:
        print(r["kind"], "calls", len(r["f"]), "mismatches", r["mismatch"], "first", r["first_mismatch"])
    print("final", final)


main()
