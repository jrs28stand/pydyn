"""``dsge_var`` with ``prefilter`` and with ``mode_compute=5`` against Dynare 7.2 under Octave 8.4 (tests/data/dsge_var_opts)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "dsge_var_opts"
pytestmark = pytest.mark.filterwarnings("ignore")


def test_prefilter_and_newrat_match_dynare(tmp_path):
    for f in ("simdata.mat", "v.mod"):
        shutil.copy(DATA / f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(str(tmp_path / "v.mod"), quiet=True, octave_exact=True, replicate_dynare_bugs=True)
    ref = np.load(DATA / "octave.npz")
    for key in ref.files:
        value = res.oo_
        for part in key.split("."):
            value = value[part]
        np.testing.assert_allclose(np.squeeze(np.asarray(value)), np.squeeze(ref[key]), rtol=1e-7, atol=1e-10, err_msg=key)
