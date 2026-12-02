#!/usr/bin/env python3
"""Run a Dynare test file through pydyn with the optimiser hooked.

    python pydyn_drive.py optimizers/fs2000_9 --mode record|replay|noisy [--octave-log DIR] [--out DIR]

record : run as the acceptance does, log (x, fval) of every objective call of the optimiser, the random state at its start and
         the next 5000 draws, and the optimiser's end point.
replay : the optimiser (pydyn's port, same random stream) gets as objective a function returning the recorded Octave values in
         call order (it checks that x equals the recorded x bit for bit and counts mismatches); the real objective is used again
         afterwards (Hessian etc.).
Results: <out>/<name>_<mode>.npz
"""
import argparse, hashlib, os, shutil, sys, tempfile, warnings
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa
os.environ.setdefault("DYNARE_PREPROCESSOR", str(SRC / "build-octave/preprocessor/src/dynare-preprocessor"))
sys.path.insert(0, str(ROOT))


class _Stop(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test")
    ap.add_argument("--mode", default="record", choices=["record", "replay", "eval", "noisy", "probe", "probe2"])
    ap.add_argument("--octave-log", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--noise", type=float, default=0.0, help="noisy: relative amplitude of the uniform noise added to the objective")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--points", default="pts.bin", help="probe: file of points (octave_record --eval-points format) in the Octave folder")
    a = ap.parse_args()
    name = Path(a.test).name
    octdir = Path(a.octave_log or OUT / name)
    outdir = Path(a.out or OUT / name); outdir.mkdir(parents=True, exist_ok=True)
    import os as _os; _os.environ.setdefault("PYDYN_OCTAVE_EXACT", "1")  # comparisons with Octave run in Octave mode (pydyn's default is off)
    import pydyn.cmaes as pc
    import pydyn.simulated_annealing as ps
    import pydyn.fminunc as pf

    rec = dict(x=[], f=[], state=None)
    orig = None
    if a.mode in ("replay", "eval"):
        _, calls, _ = read_octave_log(octdir / "log.bin")
    pos = [0]
    info = dict(first_mismatch=None, nmismatch=0, ncalls=0)

    def hook_fun(fun):
        if a.mode == "record":
            def f(x):
                v = fun(x)
                rec["x"].append(np.array(x, float).ravel().copy()); rec["f"].append(float(v))
                return v
            return f
        if a.mode == "noisy":
            def h(x):
                v = fun(x)
                xx = np.array(x, float).ravel()
                if np.isfinite(v) and a.noise:
                    u = np.random.default_rng([a.seed, int.from_bytes(hashlib.sha256(xx.tobytes()).digest()[:4], 'little')]).uniform(-1, 1)
                    v = v * (1.0 + a.noise * u)
                rec["x"].append(xx.copy()); rec["f"].append(float(v))
                return v
            return h
        if a.mode == "eval":
            def e(x):
                return fun(x)
            return e
        def g(x):
            i = pos[0]; pos[0] += 1
            info["ncalls"] += 1
            if i >= len(calls):
                raise RuntimeError(f"replay: pydyn asked for call {i}, Octave made only {len(calls)}")
            xo, fo = calls[i]
            xx = np.array(x, float).ravel()
            if not np.array_equal(xx, xo):
                info["nmismatch"] += 1
                if info["first_mismatch"] is None:
                    info["first_mismatch"] = (i, float(np.max(np.abs(xx - xo) / np.maximum(np.abs(xo), 1e-300))))
            rec["x"].append(xx.copy()); rec["f"].append(fo)
            return fo
        return g

    def dump_state(rng, kind):
        if rec["state"] is None:
            ur, ar = rng.get_state()
            import copy
            r2 = copy.deepcopy(rng)
            rec["state"] = dict(rand_state=np.asarray(ur), randn_state=np.asarray(ar),
                                u=np.asarray(r2.rand(5000)).ravel(), z=np.asarray(r2.randn(5000)).ravel())

    o_cm, o_sa = pc.cmaes_minimize, ps.simulated_annealing

    def cm(fun, start, bounds, optim, rng, silent=True, trace=None):
        dump_state(rng, "cmaes")
        if a.mode == "eval":                           # objective of pydyn at every point of Octave's path (incl. its start)
            xs_ = [c[0] for c in calls]
            rec["x"] = list(xs_); rec["f"] = [float(fun(x_)) for x_ in xs_]
            rec["end"] = np.asarray(read_end(octdir / "end.txt")[0]); rec["info"] = {}
            raise _Stop()
        res = o_cm(hook_fun(fun), start, bounds, optim, rng, silent, trace)
        rec["end"] = np.asarray(res[0], float).ravel(); rec["info"] = res[3]
        return res

    def sa(fcn, x, optim, lb, ub, rng):
        dump_state(rng, "sa")
        if a.mode == "probe2":                     # pydyn's solution at the points of <octave-log>/pts2.bin
            d_ = np.fromfile(octdir / "pts2.bin", dtype="<f8"); n_, k_ = int(d_[0]), int(d_[1])
            P_ = d_[2:].reshape(k_, n_)
            est = [c.cell_contents for c in fcn.__closure__ if hasattr(c.cell_contents, "objective")][0]
            from pydyn.perturbation import solve_linear_re
            res_ = []
            for p_ in P_:
                ys, G, H, params = est.solve(p_)
                m = est.model; n = m.n_endo
                J = m.dynamic_jac(np.tile(ys, 3), m.exo_steady(), params, ys)
                _, _, eig = solve_linear_re(J[:, :n], J[:, n:2*n], J[:, 2*n:3*n], J[:, 3*n:], qz_criterium=est.options["qz_criterium"],
                                            qz_zero_threshold=est.options["qz_zero_threshold"])
                res_.append(dict(ys=ys, eig=eig, G=G, H=H, f=est.objective(p_)))
            import pickle
            pickle.dump(res_, open(outdir / f"{name}_probe2.pkl", "wb"))
            raise _Stop()
        if a.mode == "probe":                      # pydyn's (fval, code, penalty) at the points listed in <octave-log>/pts.bin
            d_ = np.fromfile(octdir / a.points, dtype="<f8"); n_, k_ = int(d_[0]), int(d_[1])
            P_ = d_[2:].reshape(k_, n_)
            est = [c.cell_contents for c in fcn.__closure__ if hasattr(c.cell_contents, "objective")][0]
            out_ = np.array([[*est.objective(p_)] for p_ in P_], float)
            np.save(outdir / f"{name}_probe_{Path(a.points).stem}.npy", out_)
            raise _Stop()
        if a.mode == "eval":
            rec["x"] = [c[0] for c in calls]; rec["f"] = [float(fcn(x_)) for x_ in rec["x"]]
            rec["end"] = np.asarray(read_end(octdir / "end.txt")[0]); rec["info"] = {}
            raise _Stop()
        res = o_sa(hook_fun(fcn), x, optim, lb, ub, rng)
        rec["end"] = np.asarray(res[0], float).ravel(); rec["info"] = dict(n_total=res[4], n_acc=res[3], n_oob=res[5], flag=res[2])
        return res
    pc.cmaes_minimize, ps.simulated_annealing = cm, sa

    scratch = Path(tempfile.mkdtemp(prefix="chkpy_", dir="/var/tmp"))
    try:
        mod = prepare_scratch(a.test, scratch)
        import pydyn
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = pydyn.dynare(str(mod))
            except _Stop:
                res = None
        final = None
        try:
            if res is None:
                raise ValueError("eval mode stops the run")
            final = np.asarray(res.oo_.posterior.optimization.mode if hasattr(res.oo_, "posterior") else res.oo_["posterior"]["optimization"]["mode"], float).ravel()
        except Exception as e:  # noqa
            print("final mode not read:", e)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    st = rec["state"]
    tag = a.mode + (f"_{a.noise:g}_{a.seed}" if a.mode == "noisy" else "")
    np.savez(outdir / f"{name}_{tag}.npz", x=np.array(rec["x"]), f=np.array(rec["f"]), end=rec["end"],
             final=np.array([]) if final is None else final, **st)
    print("calls", len(rec["f"]), "end", repr(rec["end"]), "info", rec.get("info"), "replay", info)

main()
