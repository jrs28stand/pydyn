# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Pass rf4: the ``shock_paths`` block with ``perfect_foresight_with_expectation_errors_setup``.  The functions the preprocessor
writes for the blocks are run (the JSON of Dynare 7.2 is invalid and drops the lead and lag offsets of the expressions).
reference/ramst_shock_paths_pfwee.mod is Dynare's own test of the feature (its ``assert`` lines check oo_.exo_simul); it
also needs ``learnt_in(2019Y).x(+1)`` and ``learnt_in(2018Y).x(-8)``, which only the generated functions keep."""
import shutil
from pathlib import Path

import numpy as np

import pydyn

REF = Path(__file__).resolve().parent.parent / "reference"


def test_shock_paths_pfwee(tmp_path):
    shutil.copy(REF / "ramst_shock_paths_pfwee.mod", tmp_path / "ramst_shock_paths_pfwee.mod")
    r = pydyn.dynare(tmp_path / "ramst_shock_paths_pfwee.mod")
    x = np.asarray(r.oo_["exo_simul"], float).ravel()
    np.testing.assert_allclose(x[2], 1.2 + 0.01 + 0.03, rtol=0, atol=1e-15)
    np.testing.assert_allclose(x[3:9], 1.02, rtol=0, atol=1e-15)
    np.testing.assert_allclose(x[9], 1.02 + 0.04, rtol=0, atol=1e-15)
    np.testing.assert_allclose(x[10], 1.2 + 0.01, rtol=0, atol=1e-15)
    np.testing.assert_allclose(x[11:202], 1.02, rtol=0, atol=1e-15)
