"""mode_compute=5 with conditional_likelihood: dsge_conditional_likelihood_1.m returns no per-period contributions (DLIK = []), so
newrat takes its BFGS branch and dynare_estimation_1.m computes the Hessian numerically, also with optim=('Hessian',0).  Numbers:
Dynare 7.2 under Octave 8.4."""
import shutil
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "jfix2_newrat"
pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.mark.parametrize("name", ["a", "b"])
def test_matches_dynare(tmp_path, name):
    for f in ("d.m", f"{name}.mod"):
        shutil.copy(DATA / f, tmp_path)
    res = pydyn.dynare(str(tmp_path / f"{name}.mod"), quiet=True, octave_exact=True, replicate_dynare_bugs=True)
    got = res.oo_["posterior"]["optimization"]
    ref = np.load(DATA / "octave.npz")
    np.testing.assert_allclose(np.ravel(got["mode"]), ref[name + "/mode"], rtol=1e-8)
    np.testing.assert_allclose(np.asarray(got["Variance"], float), ref[name + "/Variance"], rtol=1e-6)
