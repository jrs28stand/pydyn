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


def test_forecast_type_with_epilogue(tmp_path):
    """The epilogue variables of a forecast: those of the decomposition that options_.shock_decomp.forecast_periods continues."""
    text = (DATA / "a.mod").read_text()
    head, call = text[:text.index("shock_decomposition(")], text[text.index("shock_decomposition("):].split(";")[0]
    a = run(tmp_path, head + "options_.shock_decomp.forecast_periods=6;\n" + call + ";\n")
    b = run(tmp_path, head + "smoother2histval;\nforecast(periods=6, nograph);\n" + call.replace("with_epilogue", "with_epilogue, forecast_type=unconditional") + ";\n")
    x, y = np.asarray(a.oo_["shock_decomposition"]), np.asarray(b.oo_["forecast_shock_decomposition"]["unconditional"])
    assert x.shape == y.shape and x.shape[0] == 6
    np.testing.assert_allclose(x, y, atol=1e-12)


def test_figures_after_a_command_with_nograph(tmp_path):
    """stoch_simul(nograph) sets options_.nograph for good; Dynare's decompositions are drawn all the same."""
    text = (DATA / "a.mod").read_text()
    text = text[:text.index("initial_condition_decomposition")].replace("(with_epilogue, nograph) y r;", "(with_epilogue) y;")
    i = text.index("shock_decomposition(")
    run(tmp_path, text=text[:i] + "stoch_simul(order=1, irf=0, noprint, nograph);\n" + text[i:], nograph=False)
    assert list((tmp_path / "a" / "graphs").glob("*shock_decomposition*"))
