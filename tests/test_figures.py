"""Figures of pydyn.dynare(nograph=False) against the drawing calls of Dynare 7.2 under Octave (reference/fig/r_fig.m
records them with stub graphics functions): figure names, panels, plotted arrays, titles and the file stems; styles are not
compared.  Also checks that the files are written (matplotlib, Agg)."""
import os
import shutil
import warnings
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import figcompare  # noqa: E402

import pydyn  # noqa: E402

pytestmark = pytest.mark.usefixtures("dynare_density_grid")            # references with densities (tests/conftest.py)

REF = Path(__file__).resolve().parent.parent / "reference" / "fig"
OO = Path(__file__).resolve().parent.parent / "reference" / "oo"
needs_pp = pytest.mark.skipif(not os.environ.get("DYNARE_PREPROCESSOR"), reason="DYNARE_PREPROCESSOR not set")

#: case -> tolerance.  mode_compute=4 (fig_est1) finds the mode only to about 1e-7, which moves the mode-check grid.
CASES = {"fig_irf1": 1e-8, "fig_irf2": 1e-8, "fig_irf3": 1e-8, "fig_fc1": 1e-8, "fig_cf1": 1e-8, "fig_sd1": 1e-8,
         "fig_est1": 1e-6, "fig_mh1": 1e-8, "fig_mh2": 1e-8, "fig_conv1": 1e-8, "fig_occ1": 1e-8, "fig_rpl1": 1e-8, "fig_sd2": 1e-8, "fig_sdf1": 1e-8,
         "fig_rec1": 1e-6, "fig_rec2": 1e-6, "fig_sg1": 1e-9, "fig_sg2": 1e-9, "fig_sg3": 1e-9}


def _run(case, tmp_path, **kw):
    shutil.copy(REF / f"{case}.mod", tmp_path)
    shutil.copy(OO / "fsdat_simul.m", tmp_path)
    for aux in REF.glob(f"{case}_*.mat"):
        if not aux.name.endswith("_fig.mat"):
            shutil.copy(aux, tmp_path)
    return pydyn.dynare(tmp_path / f"{case}.mod", nograph=False, **kw)


@needs_pp
@pytest.mark.parametrize("case", sorted(CASES))
def test_figures_match_dynare(case, tmp_path):
    with warnings.catch_warnings():         # fig_est1's forecast reaches forecast-hpd-bands-trend: compare with Dynare's bands
        warnings.simplefilter("ignore", pydyn.DynareBugWarning)
        res = _run(case, tmp_path, replicate_dynare_bugs=case in ("fig_est1", "fig_rec1", "fig_sd2", "fig_sdf1", "fig_sg1", "fig_sg2", "fig_sg3"))
    # fig_est1: mode_check.m's grid is union(z1, z2) with z1 ending at the mode; one ulp decides whether the two copies of the
    # mode are one point or two (21 or 22 points), which the last bit of the mode decides: copies one ulp apart are merged
    assert figcompare.diff(res, REF / f"{case}_fig.mat", CASES[case], merge_ulp_grid=case == "fig_est1") == []

    if case.startswith("fig_sg"):               # the limits and ticks set by hand, and the spreadsheets
        for k, (theirs, mine) in enumerate(zip(figcompare.limits(REF / f"{case}_fig.mat"), figcompare.my_limits(res), strict=True), 1):
            for key, v in theirs.items():
                assert mine[key] == pytest.approx(v, rel=1e-9, abs=1e-9), (k, key)
        _same_sheets(tmp_path, figcompare.sheets(REF / f"{case}_fig.mat"))


def _same_sheets(folder, written):
    if not written:
        return
    book = pytest.importorskip("openpyxl")
    for file, sheet, rows in written:
        ws = book.load_workbook(folder / f"{file}.xlsx")[sheet]
        got = [list(r) for r in ws.iter_rows(values_only=True)]
        assert len(got) == len(rows)
        for i, (a, b) in enumerate(zip(got, rows)):
            a += [None] * (len(b) - len(a))
            for x, y in zip(a, b):
                y = None if y == "" or y != y else y
                assert x == y if isinstance(y, str) or y is None else x == pytest.approx(y, rel=1e-9, abs=1e-12), (sheet, i)


def _groups(tmp_path, statement, **kw):
    """fig_sg2's realtime decomposition (samples ending in 2003Q4 ...) with one more plot statement."""
    for f in REF.glob("fig_sg2_data.mat"):
        shutil.copy(f, tmp_path)
    text = (REF / "fig_sg2.mod").read_text().split("plot_shock_decomposition(")[0]
    (tmp_path / "g.mod").write_text(text + statement)
    return pydyn.dynare(tmp_path / "g.mod", quiet=False, **kw)


@needs_pp
def test_shock_groups_and_detail_options(tmp_path, capsys):
    """Without Dynare's reference: a sample of one January (Dynare stops at the ticks), interactive, unknown groups, nograph."""
    res = _groups(tmp_path, "plot_shock_decomposition(realtime=2, vintage=16, detail_plot, interactive, use_shock_groups=whole) y;\n"
                  "shock_decomposition(datafile=fig_sg2_data, parameter_set=calibration, nograph) y;\n"
                  "plot_shock_decomposition(detail_plot, plot_init_date=2002Q3, plot_end_date=2002Q4) y;\n", nograph=False)
    assert "interactive" in capsys.readouterr().out
    first, second = res.gfx.figures
    assert [c[1][0] for c in first.calls if c[0] == "title"] == ["supply", "demand", "policy", "Initial values"]
    ticks = [[c[1][0].tolist() for c in f.calls if c[0] == "set_xticks"][0] for f in (first, second)]
    assert ticks[0] == [2004.0] and ticks[1] == [2002.5]
    res = _groups(tmp_path, "plot_shock_decomposition(realtime=1, use_shock_groups=whole) y;\n")
    assert not res.gfx.figures
    with pytest.raises(pydyn.results.ResultsError, match="use_shock_groups=no: .* \\(there are: default, whole\\)"):
        _groups(tmp_path, "plot_shock_decomposition(realtime=1, use_shock_groups=no) y;\n", nograph=False)


@needs_pp
def test_group_colours(tmp_path):
    """The colours of a palette and the pins go to the groups by their names; without them Dynare's indices 1, 2, ..."""
    def colours(res):
        fills = [c for c in res.gfx.figures[-1].calls if c[0] == "fill"][-4:]
        return [c[1][2] for c in fills][::-1]
    plot = "plot_shock_decomposition(realtime=1, use_shock_groups=whole) y;\n"
    assert colours(_groups(tmp_path, plot, nograph=False)) == [1, 2, 3, 4]
    got = colours(_groups(tmp_path, "options_.palette_pins.demand='#ff0000';\n" + plot, nograph=False))
    assert tuple(got[1]) == (1.0, 0.0, 0.0)
    got = colours(_groups(tmp_path, "options_.palette='okabe_ito';\n" + plot, nograph=False))
    assert len({tuple(c) for c in got}) == 4


@needs_pp
def test_files_written(tmp_path):
    pytest.importorskip("matplotlib")
    res = _run("fig_est1", tmp_path)
    g = tmp_path / "fig_est1" / "graphs"
    for stem in ("fig_est1_Priors1", "fig_est1_CheckPlots1", "fig_est1_SmoothedShocks1", "forcst1"):
        assert (g / f"{stem}.eps").stat().st_size > 1000, stem
    assert (g / "fig_est1_check_plot_data.mat").is_file()
    assert res.gfx.written


@needs_pp
def test_nograph_default_draws_nothing(tmp_path):
    shutil.copy(REF / "fig_irf1.mod", tmp_path)
    res = pydyn.dynare(tmp_path / "fig_irf1.mod")
    assert not res.gfx.figures
    assert not list((tmp_path / "fig_irf1").glob("graphs/*"))


@needs_pp
def test_graph_format_pdf_and_none(tmp_path):
    pytest.importorskip("matplotlib")
    shutil.copy(REF / "fig_fc1.mod", tmp_path)
    txt = (tmp_path / "fig_fc1.mod").read_text().replace("forecast(periods=8);", "forecast(periods=8);")
    (tmp_path / "fig_fc1.mod").write_text(txt.replace("stoch_simul(", "options_.graph_format='pdf';\nstoch_simul(", 1))
    pydyn.dynare(tmp_path / "fig_fc1.mod", nograph=False)
    assert (tmp_path / "fig_fc1" / "graphs" / "forcst1.pdf").is_file()
    assert not (tmp_path / "fig_fc1" / "graphs" / "forcst1.eps").exists()


@needs_pp
def test_recursive_forecast_figure_file_and_nograph(tmp_path):
    """``<fname>_RecursiveForecasts_<k>`` is written under the LAST run's M_.dname (fig_rec1_108), eps by default; with the default
    nograph nothing is drawn, and a file pydyn did not write is never overwritten."""
    pytest.importorskip("matplotlib")
    res = _run("fig_rec1", tmp_path, replicate_dynare_bugs=True)
    f = tmp_path / "fig_rec1_108" / "graphs" / "fig_rec1_RecursiveForecasts_1.eps"
    assert f.stat().st_size > 1000
    assert (tmp_path / "fig_rec1_100" / "graphs" / "fig_rec1_Priors1.eps").is_file()     # a sub-run's figures: its own dname
    names = [fg.name for fg in res.gfx.figures]
    assert names.count("Out of sample forecasts (1)") == 1
    # a second tree: nograph (the default) draws no figure at all
    t2 = tmp_path / "ng"
    t2.mkdir()
    shutil.copy(REF / "fig_rec1.mod", t2)
    shutil.copy(OO / "fsdat_simul.m", t2)
    r2 = pydyn.dynare(t2 / "fig_rec1.mod", replicate_dynare_bugs=True)
    assert not r2.gfx.figures
    assert not list(t2.glob("fig_rec1_*/graphs/*"))
    # a file of the user's with the name of a figure is left alone
    t3 = tmp_path / "foreign"
    (t3 / "fig_rec1_108" / "graphs").mkdir(parents=True)
    shutil.copy(REF / "fig_rec1.mod", t3)
    shutil.copy(OO / "fsdat_simul.m", t3)
    mine = t3 / "fig_rec1_108" / "graphs" / "fig_rec1_RecursiveForecasts_1.eps"
    mine.write_text("user's file")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pydyn.dynare(t3 / "fig_rec1.mod", nograph=False, replicate_dynare_bugs=True)
    assert mine.read_text() == "user's file"
