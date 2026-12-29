"""extended_path_mc with one column of initial conditions per replication (refused before; Dynare 7.2 starts every replication from the
first one), and steady with solve_randomize_initial_guess = false from a guess with non-finite residuals (dynare_solve goes on into
the solver).  Numbers: Dynare 7.2 under Octave 8.4."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "jfix2_mc"
pytestmark = pytest.mark.filterwarnings("ignore")


def _run(tmp_path, name):
    shutil.copy(DATA / name, tmp_path)
    return pydyn.dynare(str(tmp_path / name), quiet=True, octave_exact=True, replicate_dynare_bugs=True)


def test_extended_path_mc_initial_columns(tmp_path):
    res = _run(tmp_path, "mc.mod")
    ref = np.load(DATA / "octave.npz")
    for field in ("data", "innovations", "info"):
        np.testing.assert_allclose(np.squeeze(res.vars["S"][field]), ref[field], rtol=1e-9, atol=1e-12, err_msg=field)
    assert any("first column" in w for w in res.warnings)


@pytest.mark.parametrize("algo", [2, 4])
def test_steady_goes_on_without_random_guesses(tmp_path, algo):
    res = _run(tmp_path, f"steady{algo}.mod")
    np.testing.assert_allclose(np.ravel(res.oo_["steady_state"]), [2.0, np.log(2.0)], rtol=1e-12)
