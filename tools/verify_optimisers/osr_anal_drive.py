#!/usr/bin/env python3
"""csminwel with the analytic gradient of an ``osr`` file (opt_algo=4, analytic_derivation): replay and evaluation.

    python osr_anal_drive.py <test> [--replicate] --group K

Needs the Octave recording of the file (``octave_record.py``, which writes log.bin and log.bin.grad: x, loss and gradient of every call
of osr.objective).  Group K (1-based, after the calls before the first optimiser) is the K-th optimiser run; the gradient file holds
the last len(group) entries for an analytic run.  Replay: pydyn's csminwel gets Octave's loss and gradient in call order; the x of
every call is compared with Octave's.  Eval: pydyn's loss and gradient at Octave's x of every call.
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
    ap.add_argument("test"); ap.add_argument("--group", type=int, default=2); ap.add_argument("--replicate", action="store_true")
    ap.add_argument("--noise-f", type=float, default=5e-15); ap.add_argument("--noise-g", type=float, default=1e-12); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="replay", choices=["replay", "eval", "natural", "noisy"])
    a = ap.parse_args()
    name = Path(a.test).name
    d = OUT / name
    raw = np.fromfile(d / "log.bin", dtype="<f8"); i = 0; groups = [[]]
    while i < raw.size:
        n = int(raw[i])
        if n < 0:
            groups.append([]); i += 3; continue
        groups[-1].append((raw[i + 1:i + 1 + n].copy(), float(raw[i + 1 + n]))); i += n + 2
    grp = groups[a.group]
    gr = np.fromfile(d / "log.bin.grad", dtype="<f8"); i = 0; G = []
    while i < gr.size:
        n = int(gr[i]); G.append((gr[i + 1:i + 1 + n].copy(), gr[i + 1 + n:i + 1 + 2 * n].copy())); i += 1 + 2 * n
    G = G[len(G) - len(grp):]
    assert all(np.array_equal(g[0], c[0]) for g, c in zip(G, grp)), "gradient file does not line up with the group"
    import os as _os; _os.environ.setdefault("PYDYN_OCTAVE_EXACT", "1")  # comparisons with Octave run in Octave mode (pydyn's default is off)
    import pydyn.estimation as pe
    o_cw = pe.csminwel
    state = dict(k=0, mism=0, first=None, n=0, out=None, ev=None)

    def cw(fcn, x0, **kw):
        state["k"] += 1
        k = state["k"]
        if a.mode == "eval":
            if k != a.group:
                return o_cw(fcn, x0, **kw)
            an = kw["analytic"]
            state["ev"] = [(x, f, *[np.asarray(v, float) if j == 3 else v for j, v in enumerate(an(x))][2:4:1]) for x, f in grp]
            state["ev"] = [(x, f, r[0], np.asarray(r[3], float)) for (x, f), r in ((c, an(c[0])) for c in grp)]
            return o_cw(fcn, x0, **{**kw, "nit": 0})
        g_k = groups[k] if k < len(groups) else []
        pos = [0]
        if a.mode == "noisy":                        # pydyn's objective with noise of the measured size (hash of x and seed: deterministic)
            import hashlib

            def u_(x, tag, n=None):
                h = int.from_bytes(hashlib.sha256(np.asarray(x, float).tobytes() + bytes([a.seed, tag])).digest()[:4], "little")
                return np.random.default_rng([a.seed, h]).uniform(-1, 1, n)
            kw2 = dict(kw)
            if kw.get("analytic") is not None:
                an0 = kw["analytic"]

                def an_n(x):
                    f_, c_, p_, g_ = an0(x)
                    g_ = np.asarray(g_, float)
                    return f_ * (1 + a.noise_f * u_(x, 0)), c_, p_, g_ + a.noise_g * np.max(np.abs(g_)) * u_(x, 1, g_.size)
                kw2["analytic"] = an_n
                f_n = lambda x: (lambda r: (r[0] * (1 + a.noise_f * u_(x, 0)), r[1], r[2]))(fcn(x))
            else:
                f_n = lambda x: (lambda r: (r[0] * (1 + a.noise_f * u_(x, 0)), r[1], r[2]))(fcn(x))
            out = o_cw(f_n, x0, **kw2)
            state[("end", k)] = np.asarray(out["x"], float)
            return out
        if a.mode == "natural":                      # pydyn's own objective; the x of every call against Octave's of the same call
            seen = []
            def log_(x):
                j = len(seen); seen.append(np.array(x, float).ravel())
                if j < len(g_k) and state["first"] is None and not np.array_equal(seen[-1], g_k[j][0]):
                    state["first"] = (k, j)
                    print("first x mismatch: run", k, "call", j, "max rel", np.max(np.abs(seen[-1] - g_k[j][0]) / np.abs(g_k[j][0])))
            kw2 = dict(kw)
            if kw.get("analytic") is not None:
                an0 = kw["analytic"]
                kw2["analytic"] = lambda x: (log_(x), an0(x))[1]
                f0_ = lambda x: (log_(x), fcn(x))[1]
            else:
                f0_ = lambda x: (log_(x), fcn(x))[1]
            out = o_cw(f0_, x0, **kw2)
            print("run", k, "calls", len(seen), "of Octave's", len(g_k), "end", out["x"].tolist())
            return out

        def rep(x):                                   # Octave's loss (and gradient) of call j, in call order
            j = pos[0]; pos[0] += 1
            if k == a.group:
                state["n"] += 1
            xo, fo = g_k[j]
            if not np.array_equal(np.asarray(x, float).ravel(), xo):
                state["mism"] += 1
                if state["first"] is None:
                    state["first"] = (k, j); print('first mismatch', k, j, np.asarray(x, float).ravel().tolist(), xo.tolist(), 'prev f', g_k[j-1][1])
            return fo, 0, 0.0, (G[j][1] if k == a.group else None)
        if kw.get("analytic") is not None:
            out = o_cw(lambda x: rep(x)[:3], x0, **{**kw, "analytic": rep})
        else:
            out = o_cw(lambda x: rep(x)[:3], x0, **kw)
        state[("end", k)] = np.asarray(out["x"], float)
        state["out"] = out if k == a.group else state["out"]
        return out
    pe.csminwel = cw
    scratch = Path(tempfile.mkdtemp(prefix="chkosr_", dir="/var/tmp"))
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
    if a.mode == "natural":
        return
    if a.mode == "noisy":
        print("noisy seed", a.seed, "ends", {k[1]: v.tolist() for k, v in state.items() if isinstance(k, tuple)})
        return
    if a.mode == "replay":
        o = state["out"]
        print("csminwel run ends:", {k: v.tolist() for k, v in state.items() if isinstance(k, tuple)})
        print("replay: calls", state["n"], "of", len(grp), "x mismatches", state["mism"], "first", state["first"])
        if o is not None:
            print("end", repr(np.asarray(o["x"])), "iterations", o["iterations"], "fcount", o["fcount"])
        print("Octave group end (last x)", repr(grp[-1][0]))
    else:
        ev = state["ev"]
        fo = np.array([e[1] for e in ev]); fp = np.array([e[2] for e in ev])
        print("loss rel diff max", np.max(np.abs(fp - fo) / np.abs(fo)), "bitwise equal", int((fp == fo).sum()), "of", len(ev))
        gd = [np.max(np.abs(e[3] - G[j][1])) / max(1e-300, np.max(np.abs(G[j][1]))) for j, e in enumerate(ev)]
        print("gradient max rel (to max|g|) diff: max", max(gd), "median", float(np.median(gd)))

main()
