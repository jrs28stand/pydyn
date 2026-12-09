# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Per-evaluation cost of the estimation likelihood, by stage.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 bench/estimation_eval.py CASE [--octave] [--n 200] [--json OUT]

CASE: fs2000 | dsge_base | gali (Gali 2015 chapter 6, tests/estimation/system_prior_restriction; the MCMC and posterior_function parts are removed) -- the
largest model with an estimation in Dynare's tests that pydyn runs (Smets-Wouters 2007 of estimation/pct does not run: unused parameters stay NaN).  The case's .mod file is run once
(its own estimation, to reach a mode and to fill the caches); the thetas of the first, the last and a few intermediate
likelihood calls are recorded, then ``Estimation._minus_loglik`` is timed warm at each (``--n`` calls per point), with the time
split by stage: covariances, steady state, dynamic Jacobian, first-order solution, Lyapunov initialisation, filter, observed-data
construction; the rest is glue.  Stage times are inclusive of their callees and are measured with wrappers, so the sum of the
stages plus glue is the total (the wrappers add about 1 us per call).  The set of recorded thetas is also dumped as ``--json``
together with the minus log likelihoods (bit patterns), so two trees can be compared exactly.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES = {"fs2000": "estimation/fs2000.mod", "dsge_base": "estimation/hssmc/dsge_base_hssmc.mod",
         "gali": "estimation/system_prior_restriction/Gali_2015.mod"}
TESTS = Path(os.environ.get("PYDYN_DYNARE_TESTS", "/home/claude/dl/src72/tests"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=sorted(CASES))
    ap.add_argument("--octave", action="store_true")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--reps", type=int, default=6, help="the --n calls are split into this many interleaved blocks; the fastest is reported")
    ap.add_argument("--json")
    ap.add_argument("--profile", action="store_true", help="cProfile the timed calls of the 'mode(last)' point and print the top")
    a = ap.parse_args()
    os.environ.setdefault("PYDYN_CACHE_DIR", "/var/tmp/eev_cache")
    if a.octave:                       # Octave mode for the whole process (the timed calls run after the dynare call returns)
        os.environ["PYDYN_OCTAVE_EXACT"] = "1"
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import pydyn
    from pydyn import estimation, kalman, steady
    warnings.simplefilter("ignore")
    src = TESTS / CASES[a.case]
    scratch = Path(tempfile.mkdtemp(prefix="eev_", dir="/var/tmp"))
    try:
        rel = src.parent.relative_to(TESTS)
        work = scratch / "tests" / rel
        work.mkdir(parents=True)
        for f in src.parent.iterdir():
            if f.is_file():
                shutil.copy(f, work / f.name)
        if a.case == "dsge_base":                    # @#include ../../particle/dsge_base.inc
            shutil.copytree(TESTS / "particle", scratch / "tests" / "particle", ignore=shutil.ignore_patterns("*.mat"))
        mod = work / src.name
        txt = mod.read_text()
        if a.case == "gali":
            first = txt.index("estimation(datafile")                 # keep up to the first estimation command
            txt = txt[:txt.index("\n", first) + 1].replace("mh_replic=2001", "mh_replic=0")
            mod.write_text(txt)
        E = estimation.Estimation
        rec = {"obj": None, "thetas": []}
        orig = E._minus_loglik

        def spy(self, theta, *args, **kw):
            rec["obj"] = self
            rec["thetas"].append(np.array(theta, float))
            return orig(self, theta, *args, **kw)

        E._minus_loglik = spy
        init0 = E.__init__

        def init_spy(self, *args, **kw):
            init0(self, *args, **kw)
            rec["last_init"] = self
        E.__init__ = init_spy
        os.chdir(work)
        kw = {"replicate_dynare_bugs": True, "octave_exact": True} if a.octave else {}
        t0 = time.time()
        if a.case != "sw" and "mh_replic" not in txt and a.case == "dsge_base":
            pass
        pydyn.dynare(str(mod), **kw)
        print(f"{a.case}: file run {time.time() - t0:.1f}s, {len(rec['thetas'])} likelihood calls")
        E._minus_loglik = orig
        E.__init__ = init0
        obj = rec["obj"] or rec["last_init"]
        th = rec["thetas"] or [np.array(obj.x0, float)]
        pts = {"first": th[0], "mode(last)": th[-1], "mid": th[len(th) // 2]}
        stages = {}

        def wrap(owner, name, label):
            f = getattr(owner, name)

            def w(*args, **k):
                t = time.perf_counter()
                try:
                    return f(*args, **k)
                finally:
                    stages[label] = stages.get(label, 0.0) + time.perf_counter() - t
            setattr(owner, name, w)
            return (owner, name, f)

        undo = []
        undo.append(wrap(E, "covariances", "covariances"))
        undo.append(wrap(E, "_observed", "observed"))
        undo.append(wrap(E, "_solve_from_steady_state", "solve_total"))
        undo.append(wrap(estimation, "steady_state", "steady_state"))
        undo.append(wrap(estimation, "solve_first_order_octave", "first_order"))
        undo.append(wrap(estimation, "solve_linear_re", "first_order"))
        undo.append(wrap(kalman, "lyapunov_solver", "lyapunov"))
        undo.append(wrap(kalman, "compute_Pinf_Pstar", "lyapunov"))      # the diffuse initialisation
        for nm in ("kalman_filter", "univariate_kalman_filter", "kalman_filter_fast", "kalman_filter_d",
                   "univariate_kalman_filter_d"):
            if hasattr(kalman, nm):
                undo.append(wrap(kalman, nm, "filter"))
        out = {}
        for name, theta in pts.items():
            # every call at a slightly different theta (relative noise 1e-6, fixed seed) so that no cache of the
            # estimation (steady state, solution) can hit, as along an optimiser's path
            rng = np.random.default_rng(1)
            thetas = [theta * (1.0 + 1e-6 * rng.standard_normal(theta.shape)) for _ in range(a.n)]
            for tt in thetas[:5]:
                try:
                    obj._minus_loglik(tt)
                except estimation._Rejected:
                    pass
            stages.clear()
            vals = []
            if a.profile and name == "mode(last)":
                import cProfile
                import pstats
                pr = cProfile.Profile()
                pr.enable()
                for tt in thetas:
                    try:
                        obj._minus_loglik(tt)
                    except estimation._Rejected:
                        pass
                pr.disable()
                st = pstats.Stats(pr)
                st.sort_stats("tottime").print_stats(28)
                if os.environ.get("EEV_CALLEES"):
                    st.print_callees(os.environ["EEV_CALLEES"])
                stages.clear()
            best = None
            nb = max(1, a.reps)
            for blk in range(nb):                 # blocks of calls; the fastest block is reported (the machine is shared)
                stages.clear()
                vals = []
                t = time.perf_counter()
                for tt in thetas[blk::nb]:
                    try:
                        vals.append(obj._minus_loglik(tt))
                    except estimation._Rejected:
                        vals.append(float("nan"))
                tot = time.perf_counter() - t
                cnt = len(thetas[blk::nb])
                cand = (tot / cnt, dict(stages), cnt, vals)
                if best is None or cand[0] < best[0]:
                    best = cand
            tot_us = 1e6 * best[0]
            per = {k: 1e6 * v / best[2] for k, v in best[1].items()}
            vals = best[3]
            known = per.get("covariances", 0) + per.get("steady_state", 0) + per.get("solve_total", 0) \
                + per.get("lyapunov", 0) + per.get("filter", 0) + per.get("observed", 0)
            per["glue"] = tot_us - known
            per["total"] = tot_us
            fixed = []
            for tt in thetas[:20]:                 # the same thetas in every run: the values to compare bit for bit
                try:
                    fixed.append(float(obj._minus_loglik(tt)).hex())
                except estimation._Rejected as exc:
                    fixed.append("rejected:" + str(exc)[:60])
            out[name] = {"us": per, "lik_bits": fixed}
            print(f"  {name:10s} total {tot_us:9.1f} us | " + " ".join(f"{k} {v:.1f}" for k, v in per.items()
                                                                     if k != "total"))
        if a.json:
            json.dump({"case": a.case, "octave": a.octave, "points": out,
                       "thetas": {k: v.tolist() for k, v in pts.items()}}, open(a.json, "w"))
    finally:
        os.chdir("/")
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
