"""type=aoa of the decomposition figures and spreadsheets: the first year shown, and the type in the spreadsheets' names.  Dynare's first
years and totals come from Octave (model of tests/data/q2a/r0.mod, options_.initial_date=dates('2000Qq'))."""
import numpy as np
import pytest

from test_list57_figures import run

BUG, NAMES = "aoa-decomposition-first-year-dropped", "decomposition-spreadsheet-names"
# (first year in Dynare, y, yy, Gyy: the totals of its first two years)
OCTAVE = {1: (2001, (0.001754903411, 0.004702118665), (0.0448219008, -0.04216310227), (1.63381044, -1.940680817)),
          2: (2002, (-0.02138050945, -0.03368656983), (-0.04511031753, -0.1123211833), (-1.770920311, 1.489922249)),
          3: (2002, (-0.01821019101, -0.04394613838), (-0.01813536113, -0.1000151229), (-1.282404649, 4.514923147)),
          4: (2002, (-0.007274520481, -0.03939059373), (0.02004589539, -0.07427917552), (-0.4192857071, -4.70545561))}
Q2A = "options_.plot_shock_decomp.q2a=struct('qname','y','name','yy','plot',%d);\n"


def books(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    out = {}
    for path in (tmp_path / "m" / "Output").glob("*.xlsx"):
        book = openpyxl.load_workbook(path)
        for sheet in book:
            rows = [r for r in sheet.iter_rows(min_row=2, values_only=True) if isinstance(r[0], (int, float))]
            out[path.stem, sheet.title] = {r[0]: r[-2] for r in rows}
    return out


@pytest.mark.parametrize("quarter", [1, 2, 3, 4])
@pytest.mark.parametrize("rep", [False, True])
def test_first_year(tmp_path, quarter, rep):
    body = (f"options_.initial_date=dates('2000Q{quarter}');\n"
            "plot_shock_decomposition(type=aoa, write_xls, fig_name=own) y;\n"
            + "".join(Q2A % p + f"plot_shock_decomposition(type=aoa, write_xls, fig_name=p{p}) y;\n" for p in (2, 1, 0)))
    _, ids, other = run(tmp_path, body, rep=rep, realtime=False)
    got = books(tmp_path)
    pre = "m_shock_decomposition_" + ("" if rep else "aoa_")
    year, *totals = OCTAVE[quarter]
    begin = (2000, 2000 + (quarter > 1), year)                       # annual in the model, sums, growth
    sheets = {("own", "y"): 0, ("p2", "yy"): 1, ("p0", "yy"): 1, ("p1", "Gyy"): 2, ("p0", "Gyy"): 2}
    for (own, sheet), k in sheets.items():
        value, first = totals[k], begin[k]
        x = got[pre + own, sheet]
        years = list(x)
        assert years == list(range(year if rep else first, years[-1] + 1)), (own, sheet)
        assert all(v is not None and np.isfinite(v) for v in x.values())
        np.testing.assert_allclose([x[year], x[year + 1]], value, rtol=1e-7)
    assert ids.count(BUG) == 1 and ids.count(NAMES) == 1


def test_values_of_the_first_year(tmp_path):
    res, _, _ = run(tmp_path, "options_.initial_date=dates('2000Q1');\nplot_shock_decomposition(type=aoa, write_xls) y;\n" + Q2A % 2
                    + "plot_shock_decomposition(type=aoa, write_xls) y;\n", realtime=False)
    z = np.asarray(res.oo_["shock_decomposition"], float)[0, -1]
    got = books(tmp_path)
    np.testing.assert_allclose(got["m_shock_decomposition_aoa", "y"][2000], z[3], rtol=1e-12)
    np.testing.assert_allclose(got["m_shock_decomposition_aoa", "yy"][2000], z[:4].sum(), rtol=1e-12)


@pytest.mark.parametrize("body", [Q2A % 1 + "plot_shock_decomposition(type=aoa) y;\n", "plot_shock_decomposition(type=aoa, plot_init_date=2003Q1) y;\n",
                                  "plot_shock_decomposition(type=aoa, plot_init_date=2000Q1) y;\n"])
def test_nothing_changes_for_growth_rates_and_given_dates(tmp_path, body):
    """(plot_init_date=2000Q1 is how one gets the first year in Dynare.)"""
    pics = []
    for rep in (False, True):
        (tmp_path / str(rep)).mkdir()
        res, ids, _ = run(tmp_path / str(rep), "options_.initial_date=dates('2000Q1');\n" + body, rep=rep, realtime=False, nograph=False)
        assert BUG not in ids
        fig = [f for f in res.gfx.figures if "decomposition" in f.name.lower()][-1]
        pics.append([np.asarray(c[1][1], float).tolist() for c in fig.calls if c[0] == "plot"])
    assert pics[0] == pics[1]


@pytest.mark.parametrize("detail", ["", ", detail_plot"])
def test_figures_of_level_and_growth(tmp_path, detail):
    """q2a.plot=0: the level from 2000, the growth rate from 2001, also with the panels of detail_plot; also a difference."""
    res, ids, _ = run(tmp_path, "options_.initial_date=dates('2000Q1');\n" + Q2A % 0 + f"plot_shock_decomposition(type=aoa{detail}) y;\n",
                      realtime=False, nograph=False)
    level, growth = [f for f in res.gfx.figures if "decomposition" in f.name.lower()][-2:]
    x = [np.ravel([c for c in f.calls if c[0] == "plot"][0][1][0]) for f in (level, growth)]
    assert x[0][0] == 2000 and x[1][0] == 2001 and x[0][-1] == x[1][-1] and ids.count(BUG) == 1


def test_a_sample_of_one_full_year(tmp_path):
    """Dynare has nothing to plot (and stops in its warning); pydyn shows the year's level and says that there is no growth rate."""
    body = "options_.initial_date=dates('2000Q1');\n" + Q2A % 0 + "plot_shock_decomposition(type=aoa, write_xls%s) y;\n"
    _, _, other = run(tmp_path, body % ", plot_end_date=2000Q4", realtime=False)
    got = books(tmp_path)
    assert list(got["m_shock_decomposition_aoa", "yy"]) == [2000] and not got.get(("m_shock_decomposition_aoa", "Gyy"))
    assert any("Gyy has no value" in t for t in other)


def test_realtime_figures_start_in_their_first_year(tmp_path):
    for rep in (False, True):
        (tmp_path / str(rep)).mkdir()
        _, ids, _ = run(tmp_path / str(rep), "options_.initial_date=dates('2000Q1');\n" + Q2A % 2
                        + "plot_shock_decomposition(type=aoa, realtime=1, write_xls) y;\n", rep=rep)
        assert BUG not in ids
    a, b = [next(iter(books(tmp_path / str(rep)).values())) for rep in (False, True)]
    assert a == b and list(a)[0] == 2000


@pytest.mark.parametrize("rep", [False, True])
def test_types_have_files_of_their_own(tmp_path, rep):
    body = "options_.initial_date=dates('2000Q1');\n" + "".join(f"plot_shock_decomposition(write_xls{t}) y;\n" for t in
                                                             (", type=aoa", ", type=yoy, fig_name=mine", ", type=qoq", ""))
    _, ids, _ = run(tmp_path, body, rep=rep, realtime=False)
    names = {k[0] for k in books(tmp_path)}
    assert names == ({"m_shock_decomposition", "m_shock_decomposition_mine"} if rep else
                     {"m_shock_decomposition" + t for t in ("", "_aoa", "_yoy_mine", "_qoq")})
    assert ids.count(NAMES) == 1


def test_no_warning_without_a_type_or_without_output(tmp_path):
    _, ids, _ = run(tmp_path, "options_.initial_date=dates('2000Q1');\nplot_shock_decomposition(write_xls) y;\n" + Q2A % 2
                    + "plot_shock_decomposition(type=aoa) y;\n", realtime=False)
    assert ids == []


def test_initial_condition_decomposition(tmp_path):
    _, ids, _ = run(tmp_path, "options_.initial_date=dates('2000Q2');\ninitial_condition_decomposition(type=aoa, write_xls) y;\n", realtime=False)
    (key, x), = books(tmp_path).items()
    assert key[0].startswith("m_initval_decomposition_aoa") and list(x)[0] == 2000 and BUG in ids and NAMES in ids
