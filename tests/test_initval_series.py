# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``oo_.initval_series`` with a data file (initval_file, perfect_foresight_setup(datafile=)), and ``oo_.time``, against
Dynare 7.2 under Octave 8.4 (tests/data/initval_series)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "initval_series"


@pytest.mark.parametrize("name", ["a", "c"])
def test_series_from_a_datafile(name, tmp_path):
    for f in (f"{name}.mod", "dat.m", "dat.csv"):
        shutil.copy(DATA / f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(tmp_path / f"{name}.mod")
    want = loadmat(DATA / f"{name}.mat")
    for k in ("z2", "z3"):
        np.testing.assert_allclose(np.asarray(res.oo_[k], float), want[k], rtol=1e-10, equal_nan=True)
    assert float(res.oo_["time"]) > 0


def test_empty_without_a_file(tmp_path):
    (tmp_path / "m.mod").write_text("var y; model; y = 1; end;\nverbatim;\noo_.z = isempty(oo_.initval_series);\nend;\n")
    assert bool(pydyn.dynare(tmp_path / "m.mod").oo_["z"])
