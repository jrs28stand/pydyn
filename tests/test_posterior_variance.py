# This file is part of pydyn, distributed under the GNU General Public License, version 3 or later (see LICENSE).
"""oo_.posterior.metropolis.Variance: around the mean of all kept draws by default, Dynare's recursion (tested against Octave in
tests/data/review/estimation/raftery) with replicate_dynare_bugs."""
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn.dynare_bugs import DynareBugWarning

CASE = Path(__file__).parent / "data" / "review" / "estimation" / "raftery"


@pytest.mark.skipif(not os.environ.get("DYNARE_PREPROCESSOR"), reason="DYNARE_PREPROCESSOR not set")
@pytest.mark.parametrize("replicate", [False, True])
def test_variance_of_all_kept_draws(tmp_path, replicate):
    for f in CASE.iterdir():
        shutil.copy(f, tmp_path)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(tmp_path / "raftery.mod", replicate_dynare_bugs=replicate)
    assert any(issubclass(x.category, DynareBugWarning) and "GetPosteriorMeanVariance" in str(x.message) for x in w)
    kept = []
    for c in (1, 2):
        files = sorted((tmp_path / "raftery" / "metropolis").glob(f"raftery_mh*_blck{c}.mat"), key=lambda p: int(p.name.split("_mh")[1].split("_")[0]))
        assert len(files) == 2
        x = np.vstack([loadmat(f)["x2"] for f in files])
        kept.append(x[len(x) // 2:])
    x = np.vstack(kept)
    met = r.oo_["posterior"]["metropolis"]
    np.testing.assert_allclose(np.ravel(met["mean"]), x.mean(axis=0), rtol=1e-13)
    right = np.cov(x.T, bias=True)
    got = np.asarray(met["Variance"], float)
    if replicate:
        assert np.all(np.diag(got) < np.diag(right) * (1 - 1e-6))
    else:
        np.testing.assert_allclose(got, right, rtol=1e-12)
