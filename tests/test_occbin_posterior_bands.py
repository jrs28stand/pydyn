"""The posterior bands of an OccBin model's smoother (filter_covariance, filter_step_ahead, smoothed_state_uncertainty, the
binding regimes), against Dynare 7.2 under Octave 8.4 (tests/data/occbin_posterior_bands).  With smoothed_state_uncertainty
the initial state of every draw is drawn at random: the same numbers as Dynare's."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "occbin_posterior_bands"
pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.mark.parametrize("case", ["p1", "p2", "p3"])
def test_matches_dynare(tmp_path, case):
    for f in ("simdata.mat", case + ".mod"):
        shutil.copy(DATA / f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(str(tmp_path / (case + ".mod")), quiet=True, octave_exact=True, replicate_dynare_bugs=True)
    ref = np.load(DATA / "octave.npz")
    keys = [k for k in ref.files if k.startswith(case + "/")]
    assert keys
    for key in keys:
        value = res.oo_
        for part in key.split("/")[1].split("."):
            value = value[part]
        np.testing.assert_allclose(np.squeeze(np.asarray(value, float)), np.squeeze(ref[key]), rtol=1e-6, atol=1e-9, err_msg=key)
