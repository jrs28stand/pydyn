"""plot_shock_decomp.expand and .init_cond_decomp, set by a MATLAB line, are read by plot_shock_decomposition.m
(Octave: expand stops with "'z' undefined"; init_cond_decomp relabels the plotted decomposition as the initial-condition
one and needs initial_condition_decomposition's parameter set)."""
import shutil
from pathlib import Path

import pytest

import pydyn
from pydyn.results import ResultsError

DATA = Path(__file__).parent / "data" / "jfix2_sd"
MOD = """var y x; varexo e u; parameters a b; a=0.5; b=0.8;
model(linear);
y = a*y(+1) + x;
x = b*x(-1) + e + u;
end;
shocks; var e; stderr 0.1; var u; stderr 0.05; end;
varobs y;
calib_smoother(datafile='d.m');
shock_decomposition(nograph) y;
"""


def run(tmp_path, tail, **kw):
    shutil.copy(DATA / "d.m", tmp_path)
    (tmp_path / "m.mod").write_text(MOD + tail)
    return pydyn.dynare(str(tmp_path / "m.mod"), **kw)


def figures(tmp_path):
    return sorted(p.name for p in (tmp_path / "m" / "graphs").glob("*decomposition*"))


def test_init_cond_decomp_relabels(tmp_path):
    pytest.importorskip("matplotlib")
    run(tmp_path, "initial_condition_decomposition y;\noptions_.plot_shock_decomp.init_cond_decomp=1;\n"
                  "plot_shock_decomposition y;\n", nograph=False)
    assert "m_initval_decomposition_y_calibration.eps" in figures(tmp_path)
    assert not [f for f in figures(tmp_path) if "_shock_decomposition_" in f]


@pytest.mark.parametrize("nograph", [True, False])
def test_init_cond_decomp_without_the_decomposition(tmp_path, nograph):
    with pytest.raises(ResultsError, match="initial_condition_decomposition, which has not been run"):
        run(tmp_path, "options_.plot_shock_decomp.init_cond_decomp=1;\nplot_shock_decomposition y;\n", nograph=nograph)


@pytest.mark.parametrize("nograph", [True, False])
def test_expand_stops(tmp_path, nograph):
    with pytest.raises(ResultsError, match="'z' undefined"):
        run(tmp_path, "options_.plot_shock_decomp.expand=1;\nplot_shock_decomposition y;\n", nograph=nograph)


def test_zero_changes_nothing(tmp_path):
    pytest.importorskip("matplotlib")
    run(tmp_path, "options_.plot_shock_decomp.expand=0;\noptions_.plot_shock_decomp.init_cond_decomp=0;\n"
                  "plot_shock_decomposition y;\n", nograph=False)
    assert figures(tmp_path) == ["m_shock_decomposition_y_calibration.eps"]
