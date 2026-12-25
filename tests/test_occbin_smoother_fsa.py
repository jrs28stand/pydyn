"""The OccBin smoother with ``filter_step_ahead``, ``filter_covariance``, ``smoother_redux`` and ``heteroskedastic_filter``, and the
diffuse filter (d2 to d6), and the
piecewise Kalman filter likelihood with ``heteroskedastic_filter``, against Dynare 7.2 under Octave 8.4
(tests/data/occbin_smoother_fsa: a zero lower bound that binds in many periods)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "occbin_smoother_fsa"
pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.mark.parametrize("case", ["fsa", "v2", "v4d", "het1", "e3", "d2", "d3", "d4", "d6"])
def test_matches_dynare(tmp_path, case):
    for f in ("simdata.mat", "simlp.mat", "simlp3.mat", "simnan.mat", case + ".mod"):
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
        np.testing.assert_allclose(np.squeeze(np.asarray(value, float)), np.squeeze(ref[key]), rtol=1e-6, atol=1e-10, err_msg=key)
