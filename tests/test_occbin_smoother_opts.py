"""The OccBin smoother with ``heteroskedastic_filter``, ``observation_trends`` and ``filtered_vars`` against Dynare 7.2 under
Octave 8.4 (tests/data/occbin_smoother_opts: a zero lower bound that binds in many periods)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "occbin_smoother_opts"
pytestmark = pytest.mark.filterwarnings("ignore")


def test_matches_dynare(tmp_path):
    for f in ("simdata.mat", "both.mod"):
        shutil.copy(DATA / f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(str(tmp_path / "both.mod"), quiet=True, octave_exact=True, replicate_dynare_bugs=True)
    ref = np.load(DATA / "octave.npz")
    assert "FilteredVariablesKStepAhead" in ref.files and "SmoothedVariables.y" in ref.files
    for key in ref.files:
        value = res.oo_
        for part in key.split("."):
            value = value[part]
        np.testing.assert_allclose(np.squeeze(np.asarray(value)), ref[key], rtol=1e-7, atol=1e-10, err_msg=key)
