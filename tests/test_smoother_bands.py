"""The posterior distributions of ``filter_covariance`` and ``smoothed_state_uncertainty`` against Dynare 7.2 under Octave 8.4
(tests/data/smoother_bands: a short Metropolis-Hastings run, 30 sub-draws)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "smoother_bands"
pytestmark = pytest.mark.filterwarnings("ignore")


def test_bands_match_dynare(tmp_path):
    for f in ("simdata.mat", "b.mod"):
        shutil.copy(DATA / f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(str(tmp_path / "b.mod"), quiet=True, octave_exact=True, replicate_dynare_bugs=True)
    ref = np.load(DATA / "octave.npz")
    assert len(ref.files) == 18
    for key in ref.files:
        value = res.oo_
        for part in key.split("."):
            value = value[part]
        np.testing.assert_allclose(np.squeeze(np.asarray(value)), ref[key], rtol=1e-12, atol=1e-15, err_msg=key)
