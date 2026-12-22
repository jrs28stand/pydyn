# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""What MATLAB lines of a .mod file read in ``options_`` after each command, against Dynare 7.2 under Octave 8.4.

``tests/data/options_state/ost.mod`` copies fields of options_ into variables at the start, after stoch_simul, histval_file,
calib_smoother, a second stoch_simul and an estimation; ``octave.mat`` holds the same variables from Octave
(``dynare ost nograph``, then ``save``)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn.matlab import DatesV
from pydyn.results import option_value

DATA = Path(__file__).parent / "data"
REF = loadmat(DATA / "options_state" / "octave.mat")
#: plot_shock_decomp.nodisplay copies options_.console_mode, which is true where Octave has no display (as here)
NAMES = sorted(k for k in REF if k[0] != "_" and k != "s0_disp")


@pytest.fixture(scope="module")
def variables(tmp_path_factory):
    d = tmp_path_factory.mktemp("options_state")
    for f in (DATA / "options_state" / "ost.mod", DATA / "options_state" / "hv.mat", DATA / "ad" / "fsdat_simul.m"):
        shutil.copy(f, d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(d / "ost.mod")).vars


@pytest.mark.parametrize("name", NAMES)
def test_options_after_each_command_are_dynares(variables, name):
    ref, v = REF[name], variables.get(name)
    if ref.dtype.kind == "U":
        assert isinstance(v, str) and v == (str(ref[0]) if ref.size else "")
        return
    v = np.atleast_2d(np.asarray(v, float))
    if ref.size == 0:
        assert v.size == 0
    else:
        assert v.shape == ref.shape
        np.testing.assert_allclose(v, ref.astype(float), rtol=1e-14)


def test_the_shock_decomposition_figures_are_shown_by_default(variables):
    assert not variables.get("s0_disp")


def test_option_values_have_the_shapes_of_the_driver():
    assert option_value([4, 8], "convergence.geweke.taper_steps").shape == (2, 1)            # option_vec_int: [4;8]
    assert option_value([0, 1], "convergence.geweke.geweke_interval").shape == (1, 2)        # option_vec_value: [0 1]
    assert option_value("''MaxIter'',3") == "'MaxIter',3"
    d = option_value("dates('1950Q3')")
    assert isinstance(d, DatesV) and d.strings() == ["1950Q3"]


def test_histval_file_options_do_not_reach_a_later_estimation(variables):
    """Dynare's driver puts them in options_histvalf; written into options_ they would be the datafile and first_obs of estimation."""
    assert np.isnan(float(variables.get("s2_first_obs")))
