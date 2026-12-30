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


@pytest.mark.parametrize("algo", [2, 4])
def test_steady_goes_on_without_random_guesses(tmp_path, algo):
    res = _run(tmp_path, f"steady{algo}.mod")
    np.testing.assert_allclose(np.ravel(res.oo_["steady_state"]), [2.0, np.log(2.0)], rtol=1e-12)


def test_extended_path_mc_each_replication_from_its_column(tmp_path):
    """extended-path-mc-initial-column: by default replication i starts from column i.  Same shocks: it is replication i of a call
    whose columns are all column i."""
    text = (DATA / "mc.mod").read_text()
    extra = "".join(f"S{i} = extended_path_mc(repmat(init(:,{i}), 1, 3), 5, 3, [], options_, M_, oo_);\n" for i in (1, 2, 3))
    (tmp_path / "m.mod").write_text(text + extra)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = pydyn.dynare(str(tmp_path / "m.mod"), quiet=True)
    assert sum("extended-path-mc-initial-column" in str(x.message) for x in w) == 1
    data = np.asarray(res.vars["S"]["data"])
    for i in range(3):
        np.testing.assert_allclose(data[:, :, i], np.asarray(res.vars[f"S{i + 1}"]["data"])[:, :, i], rtol=1e-10, atol=1e-12)
    assert np.abs(data[:, 0, 1] - data[:, 0, 0]).max() > 0.4
