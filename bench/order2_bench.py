# This file is part of pydyn (GPL-3.0-or-later).
"""Order-2 solvers compared: pydyn's two algorithms (the C++ k-order library, Dynare's MATLAB path) -- speed, and distance from Dynare's results.

    python bench/order2_bench.py [--dirs tests/data/second_order /home/claude/so2_refs/big] [--only case ...] [--repeat 5]

For every ``<case>.mod`` of the folders (``@@OPTS@@`` placeholder, see tools/second_order_refs.py) with its references
``ref_<case>_qz.mat`` (Dynare 7.2 / Octave 8.4, default path: dyn_second_order_solver.m) and ``ref_<case>_ko.mat`` (k_order_solver) it
prints, for each algorithm, the best wall-clock time of the solver call (first-order solution included; the k-order library's result
cache is cleared) and the distance of the second-order rules (ghxx, ghxu, ghuu, ghs2) from the references, at Dynare's steady state and
parameters (so that the steady-state solver does not enter): of pydyn's first-order solution (ghx, ghu), of the two pydyn algorithms
from Dynare's default path, and of Dynare's k_order_solver output from its default path and of pydyn's library from Dynare's
k_order_solver output.  The distance is  max|x - ref| / eps(max|ref|)  over the four fields ("ulps of the largest element"), and the share of the elements that
equal the reference bit for bit."""
import argparse
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pydyn  # noqa: E402
from pydyn import korder  # noqa: E402
from pydyn.perturbation import first_order  # noqa: E402
from pydyn.second_order import second_order  # noqa: E402

FIELDS = ("ghxx", "ghxu", "ghuu", "ghs2")


def distance(dr, ref, fields=FIELDS):
    worst, same, total = 0.0, 0, 0
    for k in fields:
        a = np.asarray(dr[k], float).ravel()
        b = np.asarray(ref[k], float).ravel()
        worst = max(worst, float(np.max(np.abs(a - b)) / np.spacing(max(np.max(np.abs(b)), 1e-300))))
        same += int(np.sum(a == b))
        total += a.size
    return worst, same / total


def best(fn, repeat):
    t = []
    for _ in range(repeat):
        korder._CACHE.clear()
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return min(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="*", default=[str(Path(__file__).resolve().parent.parent / "tests" / "data" / "second_order")])
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--repeat", type=int, default=5)
    a = ap.parse_args()
    print(f"{'case':8s} {'n':>4s} {'nspred':>6s} | {'t korder':>9s} {'t dynare':>9s} {'ratio':>6s} | distance from Dynare's default path (ref qz), ulps of the largest element and bitwise share: "
          f"{'first order':>17s} {'korder':>18s} {'dynare':>18s} {'dynare, ref 1st':>18s} | {'Dynare ko':>18s} {'korder':>18s} (from Dynare's k_order_solver)")
    for d in a.dirs:
        d = Path(d)
        for mod in sorted(d.glob("*.mod")):
            if a.only and mod.stem not in a.only:
                continue
            ref_qz, ref_ko = loadmat(d / f"ref_{mod.stem}_qz.mat"), loadmat(d / f"ref_{mod.stem}_ko.mat")
            with tempfile.TemporaryDirectory() as t:
                for f in d.glob(f"{mod.stem}_*.m"):
                    shutil.copy(f, t)
                (Path(t) / mod.name).write_text(mod.read_text().replace("@@OPTS@@", ""))
                m = pydyn.Model(pydyn.run_preprocessor(Path(t) / mod.name))
            ys, params = np.asarray(ref_qz["ys"], float).ravel(), np.asarray(ref_qz["params"], float).ravel()   # Dynare's steady state
            sol = first_order(m, ys=ys, params=params)
            t_ko = best(lambda: korder.k_order(m, order=2, ys=ys, params=params), a.repeat)
            t_dy = best(lambda: second_order(m, ys=ys, params=params), a.repeat)
            ko, dy = korder.k_order(m, order=2, ys=ys, params=params), second_order(m, ys=ys, params=params)
            # the same, started from Dynare's own first-order rules (its ghx, ghu): what remains is the second-order step
            dyf = second_order(m, sol=SimpleNamespace(ys=ys, params=params, order_var=sol.order_var, state_var=sol.state_var,
                                                      ghx=np.asarray(ref_qz["ghx"], float), ghu=np.asarray(ref_qz["ghu"], float),
                                                      eigenvalues=None))
            cells = []
            for dr, ref, fl in ((sol.as_dr(), ref_qz, ("ghx", "ghu")), (ko, ref_qz, FIELDS), (dy, ref_qz, FIELDS),
                                (dyf, ref_qz, FIELDS), (ref_ko, ref_qz, FIELDS), (ko, ref_ko, FIELDS)):
                u, sh = distance(dr, ref, fl)
                cells.append(f"{u:10.0f} ulp {100 * sh:5.1f}%")
            print(f"{mod.stem:8s} {m.n_endo:4d} {sol.ghx.shape[1]:6d} | {t_ko:9.4f} {t_dy:9.4f} {t_dy / t_ko:6.2f} | " + " ".join(f"{c:>18s}" for c in cells), flush=True)


if __name__ == "__main__":
    main()
