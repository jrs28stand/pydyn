"""The estimation paths that must not change when estimate_initial_states_endogenous_prior is not used (tests/test_initial_states.py,
test_gate_...): objective at three points, a slice chain, a random-walk chain and a smoother, on fs2000 (Octave's data).  Run with
PYTHONPATH set to the code to be measured; ``python gate.py out.npz`` writes the numbers (made with the code before the port: git
8e74c5a)."""
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def compute():
    import pydyn
    from pydyn import estimation, smoother
    tmp = Path(tempfile.mkdtemp())
    for f in ("fs2000.inc", "fsdat_simul.m"):
        shutil.copy(HERE / f, tmp / f)
    (tmp / "g.mod").write_text('@#include "fs2000.inc"\nestimation(order=1,datafile=fsdat_simul,nobs=192,mh_replic=0,mode_compute=0);\n')
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(tmp / "g.mod"))
        e = estimation.Estimation(m, datafile=str(tmp / "fsdat_simul"), posterior_sampling_method="slice")
        x0 = np.array(e.x0, float)
        pts = [x0, x0 * np.array([1.05, 0.9, 1.0, 0.99, 1.1, 0.95, 1.2, 1.01, 0.8]), x0 * 1.01]
        out["logpost"] = np.array([e.log_posterior(x) for x in pts])
        out["loglik"] = np.array([e.log_likelihood(x) for x in pts])
        mc = e.sample(replic=6, nblocks=1, method="slice", rng="octave", seed=3)
        out["slice_draws"], out["slice_lp"] = np.array(mc.draws), np.array(mc.log_posterior)
        e2 = estimation.Estimation(m, datafile=str(tmp / "fsdat_simul"))
        mc2 = e2.sample(replic=12, nblocks=1, mode=x0, cov=np.diag(np.maximum(np.abs(x0), 1e-3) * 1e-4), seed=5)
        out["rw_draws"], out["rw_lp"] = np.array(mc2.draws), np.array(mc2.log_posterior)
        sm = smoother.smooth(m, estimation=e2, theta=x0, filtered_vars=True, smoothed_state_uncertainty=True)
        out["smoothed"] = np.array([np.asarray(sm.SmoothedVariables[v], float) for v in sm.endo_names])
        out["init_state"] = np.asarray(sm.init_state, float)
        out["v0"] = np.asarray(sm.Init_State_uncertainty, float)
    return out


def compute_both():
    from pydyn import reflapack
    out = {}
    prev = reflapack.exact()
    for tag, on in (("octave_", True), ("numpy_", False)):
        if on and not reflapack.available():
            continue
        reflapack.set_exact(on)
        out.update({tag + k: v for k, v in compute().items()})
    reflapack.set_exact(prev)
    return out


if __name__ == "__main__":
    np.savez_compressed(sys.argv[1], **compute_both())
