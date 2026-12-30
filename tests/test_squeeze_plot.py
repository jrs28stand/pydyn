"""plot_shock_decomposition after squeeze_shock_decomposition, against Dynare 7.2 under Octave 8.4
(tests/data/squeeze_plot)."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "squeeze_plot" / "s"
pytestmark = pytest.mark.filterwarnings("ignore")


def run(tmp_path, text=None, **kw):
    for f in DATA.iterdir():
        if f.suffix in (".csv", ".mod"):
            shutil.copy(f, tmp_path)
    if text is not None:
        (tmp_path / "s.mod").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(tmp_path / "s.mod"), octave_exact=True, replicate_dynare_bugs=True, **kw)


def test_recomputes_a_removed_variable(tmp_path):
    """``plot_shock_decomposition;`` with no list asks for all variables, two of which were squeezed out: Dynare computes
    the decompositions again."""
    r = run(tmp_path)
    o = loadmat(DATA / "octave.mat", squeeze_me=True, struct_as_record=False)["oo_"]
    np.testing.assert_array_equal(r.oo_["shock_decomposition"], o.shock_decomposition)
    assert "i_var" not in r.oo_["shock_decomposition_info"]


def test_figures_of_kept_variables(tmp_path):
    pytest.importorskip("matplotlib")
    text = (DATA / "s.mod").read_text()
    head = text.split("options_.nograph")[0]
    r = run(tmp_path, head + "calib_smoother(datafile='dat.csv');\nshock_decomposition(nograph) y r pi;\n"
            "squeeze_shock_decomposition y pi;\nplot_shock_decomposition y pi;\n", nograph=False)
    assert r.oo_["shock_decomposition"].shape == (2, 4, 30)
    got = sorted(p.name for p in (tmp_path / "s" / "graphs").glob("*shock_decomposition*.eps"))
    assert got == ["s_shock_decomposition_pi_calibration.eps", "s_shock_decomposition_y_calibration.eps"]
