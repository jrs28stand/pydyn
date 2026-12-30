# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``with_epilogue`` of shock_decomposition, initial_condition_decomposition and realtime_shock_decomposition against Dynare 7.2
under Octave 8.4 (tests/data/epilogue_decomp: two epilogue variables, one with two lags, one non-linear in other endogenous
variables)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "epilogue_decomp" / "a"
pytestmark = pytest.mark.filterwarnings("ignore")


def run(tmp_path, text=None, **kw):
    for f in DATA.iterdir():
        if f.suffix in (".csv", ".mod"):
            shutil.copy(f, tmp_path)
    if text is not None:
        (tmp_path / "a.mod").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(tmp_path / "a.mod", **kw)


def test_against_dynare(tmp_path):
    res = run(tmp_path, octave_exact=True, replicate_dynare_bugs=True)
    ref = loadmat(DATA / "octave.mat", squeeze_me=False, struct_as_record=False)["oo_"][0, 0]

    def same(got, want, name):
        np.testing.assert_array_equal(np.asarray(got, float), want, err_msg=name)

    for f in ("shock_decomposition", "initval_decomposition"):
        same(res.oo_[f], getattr(ref, f), f)
    for f in ("realtime_shock_decomposition", "conditional_shock_decomposition", "realtime_forecast_shock_decomposition",
              "realtime_conditional_shock_decomposition"):
        s = getattr(ref, f)[0, 0]
        assert set(s._fieldnames) == set(res.oo_[f])
        for k in s._fieldnames:
            same(res.oo_[f][k], getattr(s, k), f"{f}.{k}")
    same(res.oo_["shock_decomposition_info"]["epilogue_steady_state"],
         ref.shock_decomposition_info[0, 0].epilogue_steady_state, "epilogue_steady_state")


def test_plot_of_an_epilogue_variable(tmp_path):
    text = (DATA / "a.mod").read_text()
    text = text[:text.index("initial_condition_decomposition")].replace(
        "(with_epilogue, nograph) y r;", "(with_epilogue) y;\nplot_shock_decomposition z;")
    res = run(tmp_path, text=text, nograph=False)
    assert res.oo_["shock_decomposition"].shape[0] == 6            # four variables and two epilogue variables
    assert (tmp_path / "a" / "graphs" / "a_shock_decomposition_z_calibration.eps").exists()
