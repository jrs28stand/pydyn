"""evaluate_steady_state.m trusts dynare_solve.m's errorflag: with solve_algo=0 Octave's fsolve stops with errorcode 1 at a residual
of 1.8e-4 on this RBC model (the methods audit's probe, tools/audit/probe_steady_solve_algo.py), dynare_solve reports no error,
and Dynare 7.2 under Octave 8.4 accepts the point: oo_.steady_state = [2.3066468331425942; 28.333103428535829].  pydyn used to
reject it on a residual check of its own."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "steady_fsolve"


@pytest.mark.octave_exact
def test_solve_algo_0_point_is_accepted_as_in_dynare(tmp_path):
    shutil.copy(DATA / "ssa0.mod", tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pydyn.dynare(tmp_path / "ssa0.mod")
    assert np.ravel(r.oo_["steady_state"]).tolist() == [2.3066468331425942, 28.333103428535829]
