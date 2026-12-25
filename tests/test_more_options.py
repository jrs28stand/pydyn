"""Options that used to be refused, against Dynare 7.2 under Octave 8.4 (tests/data/more_options/<case>: the .mod file, its data and
selected fields of Octave's oo_)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "more_options"
pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.mark.parametrize("case", sorted(p.name for p in DATA.iterdir()))
def test_matches_dynare(case, tmp_path):
    for f in (DATA / case).iterdir():
        if f.suffix != ".npz":
            shutil.copy(f, tmp_path)
    mod = next((DATA / case).glob("*.mod")).name
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(str(tmp_path / mod), quiet=True, octave_exact=True, replicate_dynare_bugs=True)
    ref = np.load(DATA / case / "octave.npz")
    assert ref.files
    for key in ref.files:
        value = res.oo_
        for part in key.split("."):
            value = value[part]
        np.testing.assert_allclose(np.squeeze(np.asarray(value, float)), ref[key], rtol=1e-7, atol=1e-9, err_msg=key)
