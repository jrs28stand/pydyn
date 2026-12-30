"""The annual figures, plot dates and the initial-condition decomposition: Dynare 7.2's bugs, corrected and reproduced."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

DATA = Path(__file__).resolve().parent / "data" / "q2a"
Q = "options_.initial_date=dates('2000Q1');\noptions_.plot_shock_decomp.q2a.qname='y';\n"
NAME = "options_.plot_shock_decomp.q2a.name='yy';\n"


def run(tmp_path, body, rep=False, realtime=True, nograph=True):
    """The model of tests/data/q2a followed by ``body``; returns the run, the bug ids and the other warnings."""
    base = (DATA / ("r1.mod" if realtime else "r0.mod")).read_text()
    text = base[:base.index("options_.initial_date")].replace("\nshock_decomposition(", "\nshock_decomposition(nograph, ") + body
    shutil.copy(DATA / "q.mat", tmp_path)
    (tmp_path / "m.mod").write_text(text)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, replicate_dynare_bugs=rep, nograph=nograph)
    ids = [str(x.message).rsplit("#dynare-bug-", 1)[1].rstrip(".") for x in w if issubclass(x.category, pydyn.DynareBugWarning)]
    return res, ids, [str(x.message) for x in w if not issubclass(x.category, pydyn.DynareBugWarning)]


@pytest.mark.parametrize("body, realtime, bug, stops", [
    (Q + "plot_shock_decomposition(type=aoa, realtime=1) y;\n", True, "q2a-without-name-stops", "gtxt"),
    (Q + NAME + "options_.plot_shock_decomp.q2a.aux.y='p';\noptions_.plot_shock_decomp.q2a.aux.type=1;\n"
     "options_.plot_shock_decomp.q2a.aux.islog=0;\noptions_.plot_shock_decomp.q2a.aux.GYTREND0=0;\n"
     "options_.plot_shock_decomp.q2a.type=7;\nplot_shock_decomposition(type=aoa) y;\n", False,
     "q2a-aux-without-realtime-stops", "without realtime"),
    (Q + NAME + "squeeze_shock_decomposition y;\n", False, "q2a-entry-without-aux-stops", "no field aux"),
])
def test_dynare_stops_and_pydyn_runs(tmp_path, body, realtime, bug, stops):
    _, ids, _ = run(tmp_path, body, realtime=realtime)
    assert ids == [bug]
    with pytest.raises(pydyn.results.ResultsError, match=stops):
        run(tmp_path, body, rep=True, realtime=realtime)


def test_auxiliary_variable_without_realtime(tmp_path):
    """q2a type 7, the product of y and p summed over the year (both have a steady state of zero): the product of the quarterly decompositions,
    with what the sum of the products misses shared equally, and the growth rate of these levels."""
    from pydyn import q2a
    from pydyn.matlab import Struct
    res, _, _ = run(tmp_path, "options_.initial_date=dates('2000Q1');\n", realtime=False)
    aux = Struct()
    aux.update(y="p", type=np.array([[1.0]]), islog=np.array([[0.0]]), GYTREND0=np.array([[0.0]]))
    entry = Struct()
    entry.update(qname="y", name="yy", type=np.array([[7.0]]), plot=np.array([[0.0]]), aux=aux)
    res.options_["plot_shock_decomp"]["q2a"] = entry
    res.set_options("plot_shock_decomp.type", "aoa")
    rows = [str(s) for s in res.M_["endo_names"].items]
    ss = np.ravel(res.oo_["steady_state"]).astype(float)
    assert ss[rows.index("y")] == 0 and ss[rows.index("p")] == 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        level, growth = q2a.plot_data(res, [rows.index("y") + 1], rows, ss, crop=False)["z"]
    zz = np.asarray(res.oo_["shock_decomposition"], float)
    product = zz[rows.index("y")] * zz[rows.index("p")]                      # (shocks, initial values, total) x quarters
    years = product[:, :product.shape[1] // 4 * 4].reshape(product.shape[0], -1, 4).sum(axis=2)
    years[:-1] += (years[-1] - years[:-1].sum(axis=0)) / (len(years) - 1)
    n = level.shape[1]
    assert n >= 5 and np.abs(level).min(axis=1).max() > 0 and np.isfinite(level).all()
    np.testing.assert_allclose(level, years[:, -n:], rtol=1e-9)
    np.testing.assert_allclose(growth[-1, 1:], years[-1, -n + 1:] / years[-1, -n:-1] - 1, rtol=1e-8)


@pytest.mark.parametrize("dates, stops, note, drawn", [
    ("plot_init_date=1990Q1", "not in the sample", "start at the first period", True),
    ("plot_init_date=2050Q1", "not in the sample", "nothing to plot", False),
    ("plot_end_date=2050Q1", "after the last observation", "end at the last period", True),
])
def test_plot_dates_outside_the_sample(tmp_path, dates, stops, note, drawn):
    body = f"options_.initial_date=dates('2000Q1');\nplot_shock_decomposition({dates}) y;\n"
    res, ids, other = run(tmp_path, body, realtime=False, nograph=False)
    assert ids == ["plot-dates-outside-sample-stop"] and any(note in m for m in other)
    assert bool(list(tmp_path.glob("m/graphs/*shock_decomposition_y*"))) == drawn
    with pytest.raises(pydyn.results.ResultsError, match=stops):
        run(tmp_path, body, rep=True, realtime=False, nograph=False)


@pytest.mark.parametrize("rep", [False, True])
def test_initial_condition_decomposition_label_and_file(tmp_path, rep):
    """The statement takes no options and resets write_xls, so the Excel file is asked for on the run's results."""
    openpyxl = pytest.importorskip("openpyxl")
    body = "options_.parameter_set='calibration';\ninitial_condition_decomposition y;\n"
    res, ids, _ = run(tmp_path, body, rep=rep, realtime=False, nograph=False)
    assert ids == ["initval-decomposition-label"]
    res.set_options("plot_shock_decomp.write_xls", np.bool_(True))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res.model._dynare_bug_seen = set()
        res.fig_shock_decomposition(np.array([1.0]), init_cond=True)
    assert sum("initval-decomposition-file-names" in str(x.message) for x in w) == 1
    books = sorted(p.name for p in (tmp_path / "m" / "Output").glob("*.xlsx"))
    assert books == ["m_shock_decomposition.xlsx" if rep else "m_initval_decomposition.xlsx"]
    head = [c.value for c in next(openpyxl.load_workbook(tmp_path / "m" / "Output" / books[0])["y"].iter_rows())]
    assert head[-3] == ("Initial values" if rep else "All shocks")


@pytest.mark.parametrize("option, first", [("options_.initial_date=dates('2000Q1');\n", 2000.0), ("", 1.0)])
def test_the_axis_starts_at_the_date_of_the_option(tmp_path, option, first):
    """plot_shock_decomposition.m: options_.initial_date, else 1Y, 2Y, ... (the sample of q.mat carries no dates)."""
    openpyxl = pytest.importorskip("openpyxl")
    run(tmp_path, option + "plot_shock_decomposition(write_xls) y;\n", realtime=False)
    rows = list(openpyxl.load_workbook(next((tmp_path / "m" / "Output").glob("*.xlsx")))["y"].iter_rows(values_only=True))
    x = [r[0] for r in rows if isinstance(r[0], (int, float))]
    assert x[0] == first and x[1] - x[0] == (0.25 if option else 1)


def test_quarterly_growth_without_a_date(tmp_path):
    """Without options_.initial_date Dynare takes the sample to start in 1Q1 (pydyn stopped)."""
    openpyxl = pytest.importorskip("openpyxl")
    run(tmp_path, "plot_shock_decomposition(write_xls, type=qoq) y;\n", realtime=False)
    rows = list(openpyxl.load_workbook(next((tmp_path / "m" / "Output").glob("*.xlsx")))["y"].iter_rows(values_only=True))
    assert [r[0] for r in rows if isinstance(r[0], (int, float))][:2] == [1.0, 1.25]


def _dated(tmp_path, dates, body, rep=False, realtime=False, option=""):
    """The axis and the ids of a run whose data carry ``dates`` (a function of the row)."""
    import re
    from scipy.io import loadmat
    openpyxl = pytest.importorskip("openpyxl")
    q = {k: np.ravel(v) for k, v in loadmat(DATA / "q.mat").items() if k[0] != "_"}
    lines = ["," + ",".join(q)] + [",".join([dates(i)] + [repr(float(v[i])) for v in q.values()]) for i in range(len(q["y"]))]
    (tmp_path / "qd.csv").write_text("\n".join(lines) + "\n")
    base = (DATA / ("r1.mod" if realtime else "r0.mod")).read_text()
    text = re.sub(r"datafile=q\b", "datafile='qd.csv'" + option, base[:base.index("options_.initial_date")])
    (tmp_path / "m.mod").write_text(text.replace("\nshock_decomposition(", "\nshock_decomposition(nograph, ") + body)
    for old in (tmp_path / "m" / "Output").glob("*.xlsx"):               # the two modes name the file differently
        old.unlink()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pydyn.dynare(str(tmp_path / "m.mod"), quiet=True, replicate_dynare_bugs=rep, nograph=True)
    rows = list(openpyxl.load_workbook(next((tmp_path / "m" / "Output").glob("*.xlsx")))["y"].iter_rows(values_only=True))
    ids = [str(x.message).rsplit("#dynare-bug-", 1)[1].rstrip(".") for x in w if issubclass(x.category, pydyn.DynareBugWarning)]
    axis = [r for r in rows if isinstance(r[0], (int, float))]
    return [r[0] for r in axis], ids.count("plot-decomposition-forgets-dates"), np.array([r[1:] for r in axis], float)


def _q3(i):
    return f"{1990 + (i + 2) // 4}Q{(i + 2) % 4 + 1}"                       # from 1990Q3


@pytest.mark.parametrize("body, option, new, old", [
    ("write_xls", "", 1990.5, 1), ("write_xls", ", first_obs=5", 1991.5, 1), ("write_xls, type=qoq", "", 1990.5, 1),
    ("write_xls, type=yoy", "", 1991.25, 1.75), ("write_xls, plot_init_date=1995Q1", "", 1995, None)])
def test_dates_of_the_data(tmp_path, body, option, new, old):
    axis, n, _ = _dated(tmp_path, _q3, f"plot_shock_decomposition({body}) y;\n", option=option)
    assert axis[0] == new and axis[1] - axis[0] == 0.25 and n == 1
    if old is None:
        with pytest.raises(pydyn.results.ResultsError, match="frequency"):
            _dated(tmp_path, _q3, f"plot_shock_decomposition({body}) y;\n", rep=True, option=option)
    else:
        axis, n, _ = _dated(tmp_path, _q3, f"plot_shock_decomposition({body}) y;\n", rep=True, option=option)
        assert axis[0] == old and n == 1


def test_annual_averages_of_a_sample_from_a_third_quarter(tmp_path):
    """The years are those of the calendar: the figures with options_.initial_date set to the date of the data."""
    body = "plot_shock_decomposition(write_xls, type=aoa) y;\n"
    axis, n, z = _dated(tmp_path, _q3, body)
    told = _dated(tmp_path, _q3, "options_.initial_date=dates('1990Q3');\n" + body)
    dynare = _dated(tmp_path, _q3, body, rep=True)
    assert n == 1 and axis == told[0] and np.array_equal(z, told[2], equal_nan=True) and told[1] == 0
    assert axis[0] == 1990 and dynare[0][0] < 10 and not np.array_equal(z[1], dynare[2][1])


@pytest.mark.parametrize("dates, body, first", [
    (lambda i: f"{1990 + i // 52}W{i % 52 + 1}", "write_xls", 1), (_q3, "write_xls, plot_init_date=5Y", 5), (_q3, "write_xls, type=qoq, plot_init_date=5Q1", 5),
    (lambda i: f"{1990 + i // 12}M{i % 12 + 1}", "write_xls, type=qoq", 1)])
def test_dynares_numbering_stays(tmp_path, dates, body, first):
    """Weekly data, plot dates written in the numbering, and a type with data that are not quarterly."""
    axis, n, _ = _dated(tmp_path, dates, f"plot_shock_decomposition({body}) y;\n")
    assert axis[0] == first and n == 0


def test_realtime_vintage_carries_its_date(tmp_path):
    axis, n, _ = _dated(tmp_path, _q3, "plot_shock_decomposition(write_xls, realtime=1) y;\n", realtime=True)
    assert axis[0] == 1990.5 and n == 1


def test_steadystate_labels_the_axis_in_levels(tmp_path):
    """graph_decomp.m with ``steadystate``: the labels are deviation plus steady state (r: 0.02 + ...)."""
    pytest.importorskip("matplotlib")
    res, _, _ = run(tmp_path, "plot_shock_decomposition(steadystate) r;\nplot_shock_decomposition r;\n", realtime=False, nograph=False)
    level, plain = [f for f in res.gfx.figures if "decomposition" in f.name.lower()][-2:]
    ss = [c[1][0] for c in level.calls if c[0] == "level_labels"]
    names = list(res.model.endo_names)
    assert ss == [float(np.ravel(res.oo_["steady_state"])[names.index("r")])] and not any(c[0] == "level_labels" for c in plain.calls)
    ax = res.gfx._render(level).axes[0]
    ax.figure.canvas.draw()
    for at, text in zip(ax.get_yticks(), [t.get_text() for t in ax.get_yticklabels()]):
        assert abs(float(text) - (at + ss[0])) < 1e-6 * max(1, abs(ss[0]))
    import matplotlib.pyplot as plt
    plt.close(ax.figure)
