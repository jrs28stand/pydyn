"""occbin.plot_irfs and occbin.plot_regimes write their LaTeX loaders in <dname>/latex (CheckPath('latex', M_.dname)); the
figures they include stay in <dname>/graphs."""
import shutil
import warnings
from pathlib import Path

import pytest

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "occbin_plots"


def test_loaders_in_latex(tmp_path):
    pytest.importorskip("matplotlib")
    shutil.copy(DATA / "simdata.mat", tmp_path)
    (tmp_path / "pl.mod").write_text("options_.TeX=1;\n" + (DATA / "pl.mod").read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(str(tmp_path / "pl.mod"), quiet=True)
    for stem, graph in (("pl_occbin_irfs", "{pl/graphs/pl_irf_occbin_"), ("pl_occbin_regimes", "{pl/graphs/pl_occbin_regimes}")):
        assert graph in (tmp_path / "pl" / "latex" / f"{stem}.tex").read_text()
        assert not (tmp_path / "pl" / "graphs" / f"{stem}.tex").exists()
