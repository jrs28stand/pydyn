"""The smoother branches of dynare_estimation_1.m after the posterior sampler, against Dynare 7.2 / Octave 8.4 runs of the three
``tests/data/smoother_branch/*.mod`` (fs2000 from a mode file, eight draws, one chain; ``octave_*.mat`` hold what the files' last lines save):

* ``nosm``: MCMC without ``smoother``: the classical smoother runs at the posterior mean (``options_.frequentist_smoother``) and
  ``oo_.dr`` is solved there;
* ``bsm``: MCMC with ``smoother``: the Bayesian smoother ran, no classical one, ``oo_.dr`` keeps no ``ys``;
* ``nomode_bsm``: ``mode_compute=0`` without a mode file: the function returns after the smoother at the initial values (no MCMC).
"""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn

D = Path(__file__).parent / "data"


def _run(tmp_path, name):
    for f in (D / "smoother_branch" / f"{name}.mod", D / "mh_files" / "mode_in.mat", D / "ad" / "fsdat_simul.m"):
        shutil.copy(f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(tmp_path / f"{name}.mod"), replicate_dynare_bugs=True, octave_exact=True)


@pytest.mark.parametrize("name", ["nosm", "bsm", "nomode_bsm"])
def test_smoother_branch_equals_octaves(tmp_path, name):
    ref = loadmat(D / "smoother_branch" / f"octave_{name}.mat")
    r = _run(tmp_path, name)
    oo = r.oo_
    assert ("SmoothedVariables" in oo) == bool(ref["has_sm"].item())
    assert ("SmoothedShocks" in oo) == bool(ref["has_shock"].item())
    assert ("posterior_mean" in oo) == bool(ref["has_pm"].item())
    assert ("ys" in oo["dr"]) == bool(ref["has_dr_ys"].item())
    sv = oo["SmoothedVariables"]
    assert ("Mean" in sv) == bool(ref["bayes"].item())
    a = sv["Mean"]["gy_obs"] if "Mean" in sv else sv["gy_obs"]
    assert np.allclose(np.ravel(a), ref["sm"].ravel(), rtol=0, atol=1e-12)
    assert np.array_equal(np.ravel(oo["steady_state"]), ref["ss"].ravel())
    assert np.array_equal(np.ravel(r.M_["params"]), ref["par"].ravel())
