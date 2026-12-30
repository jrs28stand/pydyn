"""The report builder (pydyn.reporting): the .tex files are those of Dynare 7.2 under Octave (tests/data/reporting, written by
Octave from cases.mod and examples/reporting/collard_2001_reporting.mod; dates and times are masked), the errors have Dynare's
messages, Dynare's bugs are corrected unless replicate_dynare_bugs is set, and a .mod file cannot write or run outside its folder."""
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import reporting as R
from pydyn.reporting import mod as RM

DATA = Path(__file__).parent / "data" / "reporting"
LATEX = shutil.which("pdflatex") is not None


def mask(b):
    return re.sub(rb"\d\d-[A-Z][a-z]{2}-\d{4} \d\d:\d\d:\d\d", b"DATE", b)


def same(made, ref, pattern="*.tex"):
    want = sorted(p.relative_to(ref) for p in ref.rglob(pattern))
    assert want
    assert sorted(p.relative_to(made) for p in made.rglob(pattern)) == want
    for p in want:
        assert mask((made / p).read_bytes()).decode() == (ref / p).read_text(), p


def run_mod(tmp_path, text, name="t", replicate=False):
    (tmp_path / f"{name}.mod").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(tmp_path / f"{name}.mod"), nograph=True, replicate_dynare_bugs=replicate)


MODEL = "var y; varexo e;\nmodel; y = 0.5*y(-1) + e; end;\nshocks; var e; stderr 1; end;\n"


def test_every_element_and_option_as_octave(tmp_path, capsys):
    run_mod(tmp_path, (DATA / "cases.mod").read_text(), "cases", replicate=True)
    for case in ("c1", "c1b", "c2", "c3", "c4"):
        same(tmp_path / case, DATA / "cases_ref" / case)
    for f in ("first.csv", "named.csv"):
        assert (tmp_path / f).read_bytes() == (DATA / "cases_ref" / f).read_bytes()
    out = capsys.readouterr().out
    assert [ln for ln in out.splitlines() if ln.startswith("CASE")] == (DATA / "cases_ref" / "errors.txt").read_text().splitlines()


@pytest.mark.skipif(not LATEX, reason="no pdflatex")
def test_dynare_example_collard(tmp_path):
    run_mod(tmp_path, (DATA / "collard.mod").read_text(), "collard", replicate=True)
    made = tmp_path / "tex"
    made.mkdir()
    shutil.copy(tmp_path / "report.tex", made)
    shutil.copytree(tmp_path / "tmpRepDir", made / "tmpRepDir")
    same(made, DATA / "collard_ref")
    assert (tmp_path / "report.pdf").stat().st_size > 10000


def data_tables(tmp_path, replicate=True):
    r = R.Report(directory=str(tmp_path), showOutput=False, replicate_dynare_bugs=replicate)
    r.addPage(title="Data").addSection()
    r.addTable(title="Title of a data table")
    r.addData(data=[["x_y", 1.25, np.nan], ["b", -0.00000001, 2.675]], column_names=["Name", "", "Var_2"])
    r.addVspace().addSection()
    r.addTable(showVlines=True, precision=3)
    r.addData(data=np.array([[1.0005, -2.5], [1e-7, np.inf]]), tableAlignRight=True, tableRowIndent=2, tableRowColor="gray",
              tableNaNSymb="n.a.", zeroTol=1e-3)
    r.addTable()
    r.addData(data=[[np.nan, "z"]], tablePrecision=0, tableNaNSymb="n.a.")
    return r


def test_python_api_writes_the_same_files(tmp_path):
    data_tables(tmp_path).write()
    same(tmp_path, DATA / "cases_ref" / "c4")


def test_python_graph_table_and_dates(tmp_path):
    t = np.arange(1.0, 15.0)
    q = R.dseries(np.column_stack([np.round(1000 * np.sin(t)) / 300, np.round(1000 * np.cos(t / 2)) / 700, t / 7 - 1]),
                  "2001Q2", ["out_gap", "infl_rate", "trend"])
    q.data[2, 0], q.data[4, 1] = np.nan, 0
    assert q.tex == ["out\\_gap", "infl\\_rate", "trend"]
    r = R.Report(directory=tmp_path, showOutput=False, replicate_dynare_bugs=True)
    r.addPage(title="Tables").addSection()
    r.addTable(data=q, title=["Quarterly", "two lines"], titleFormat=[r"\bfseries", r"\small"], showHlines=True,
               vlineAfterEndOfPeriod=True, precision=3)
    r.addTable(data=q, seriesToUse=["trend"], range=R.date_range("2001Q2", "2002Q3"), vlineAfter=["2001Q4", "2002Q2"],
               tableName="named.tex", tableDirName="tabs")
    r.write()
    ref = DATA / "cases_ref" / "c3"
    for f in ("tmpRepDir/table_pg1_sec1_row1_col1.tex", "tabs/named.tex"):
        assert mask((tmp_path / f).read_bytes()).decode() == (ref / f).read_text()


def test_constructor_errors_and_unknown_options():
    with pytest.raises(Exception, match="@report_graph.report_graph: colour is not a recognized option"):
        R.Report(showOutput=False).addPage().addSection().addGraph(colour="red")
    with pytest.raises(Exception, match="@report_series.report_series: width is not a recognized option"):
        R.Report(showOutput=False).addPage().addSection().addGraph(showGrid=True).addSeries(width=1)
    with pytest.raises(Exception, match="showDate must be either true or false"):
        R.Report(showDate=1)


# ------------------------------------------------------------------------------------------ Dynare's bugs, both modes
def one(tmp_path, replicate=False, **section):
    r = R.Report(directory=str(tmp_path), showOutput=False, replicate_dynare_bugs=replicate)
    r.addPage(title="p").addSection(**section)
    return r


def series(name, values=(1.0, 2.0, 3.0)):
    return R.dseries(np.array(values), "2001Q1", name)


def read(tmp_path, rel="tmpRepDir/report_pg1.tex"):
    return (tmp_path / rel).read_text()


def bugs(fn):
    """``fn()`` and the ids of the DynareBugWarnings it gave."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", pydyn.DynareBugWarning)
        out = fn()
    return out, [re.search(r"#dynare-bug-([\w-]+)", str(x.message)).group(1) for x in w
                 if issubclass(x.category, pydyn.DynareBugWarning)]


@pytest.mark.parametrize("rep", [False, True])
def test_vspace_ends_section(tmp_path, rep):
    def build(d, last=False):
        r = one(d, rep, cols=2)
        for n in ("a", "b"):
            r.addGraph(data=series(n))
        r.addVspace()
        if not last:
            r.addGraph(data=series("c"))
        r.write()
        return read(d)
    tex, ids = bugs(lambda: build(tmp_path / "a"))
    assert ids == ["report-vspace-ends-section"]
    assert ("graph_pg1_sec1_row2_col1" in tex) is not rep               # Dynare drops the third graph
    assert bugs(lambda: build(tmp_path / "b", last=True))[1] == []     # nothing to drop: nothing differs


@pytest.mark.parametrize("rep", [False, True])
def test_data_table_title(tmp_path, rep):
    _, ids = bugs(lambda: data_tables(tmp_path, rep).write())
    assert ids == ["report-data-table-title-dropped"]
    assert ("Title of a data table" in read(tmp_path, "tmpRepDir/table_pg1_sec1_row1_col1.tex")) is not rep


@pytest.mark.parametrize("rep", [False, True])
def test_graph_without_options(tmp_path, rep):
    def build():
        r = one(tmp_path, rep)
        r.addGraph().addSeries(data=series("a"))
        r.write()
    if rep:
        with pytest.raises(Exception, match="without any option"):
            bugs(build)
    else:
        assert bugs(build)[1] == ["report-graph-without-options"]


@pytest.mark.parametrize("rep", [False, True])
def test_fan_chart_renames(tmp_path, rep):
    def build():
        a, b = series("a"), series("b", (1, 3, 5))
        r = one(tmp_path, rep)
        r.addGraph(data=a).addSeries(data=b, graphFanShadeColor="red")
        r.write()
        return b.names
    names, ids = bugs(build)
    assert names == (["2"] if rep else ["b"]) and ids == ["report-fan-chart-renames-series"]


@pytest.mark.parametrize("rep", [False, True])
def test_writecsv_name(tmp_path, monkeypatch, rep):
    def build():
        r = one(tmp_path, rep)
        r.addGraph(data=series("a"), writeCSV=True)
        r.write()
    monkeypatch.chdir(tmp_path)
    assert bugs(build)[1] == ["report-writecsv-file-name"]
    if rep:
        assert (tmp_path / "dynare_series.csv").read_text().splitlines()[1] == "2001Q1,               1"
    else:
        assert (tmp_path / "tmpRepDir" / "graph_pg1_sec1_row1_col1.csv").is_file()
        assert not (tmp_path / "dynare_series.csv").exists()


@pytest.mark.skipif(not LATEX, reason="no pdflatex")
@pytest.mark.parametrize("rep", [False, True])
def test_compile_errors(tmp_path, capsys, rep):
    r = R.Report(directory=str(tmp_path), header=r"\nosuchcommand", replicate_dynare_bugs=rep)
    r.addPage().addSection().addVspace()
    if rep:
        assert bugs(r.compile)[1] == ["report-compile-errors-ignored"]      # Octave's Dynare also says it is done
        assert "compiled report is located" in capsys.readouterr().out
    else:
        with pytest.raises(Exception, match="There was an error in compiling report.pdf"):
            bugs(r.compile)
    assert not (tmp_path / "report.pdf").exists()


@pytest.mark.skipif(not LATEX, reason="no pdflatex")
@pytest.mark.parametrize("rep", [False, True])
def test_latex_page_path(tmp_path, monkeypatch, rep):
    monkeypatch.chdir(tmp_path)
    page = R.Report(directory="sub", showOutput=False, replicate_dynare_bugs=rep)
    page.addPage(latex=r"Raw \LaTeX{} page", pageDirName="raw")
    if rep:
        with pytest.raises(Exception, match="error in compiling"):
            bugs(page.compile)
    else:
        assert bugs(page.compile)[1] == ["report-latex-page-path"]
        assert (tmp_path / "sub" / "report.pdf").is_file()
    here = R.Report(showOutput=False)                                      # directory '.': nothing differs
    here.addPage(latex="x", pageDirName="raw")
    assert bugs(here.compile)[1] == []


def test_no_compiler_keeps_the_tex(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name, *a, **k: None)
    r = R.Report(directory=str(tmp_path), showOutput=False)
    r.addPage().addSection().addVspace()
    with pytest.raises(Exception, match="Could not find a tex compiler.*report.tex"):
        r.compile()
    assert (tmp_path / "report.tex").is_file()


# ------------------------------------------------------------------------------------------ safety from a .mod file
@pytest.mark.parametrize("line, message", [
    ("r = report('directory', '/tmp/elsewhere'); r.write();", "not a plain relative path"),
    ("r = report('directory', '../up'); r.write();", "not a plain relative path"),
    ("r = report('fileName', '../../x'); r.write();", "not a plain relative path"),
    ("r = report(); r.addPage(); r.addSection(); r.addGraph('data', dseries([1;2], dates('$2001Q1'), 'a'), 'graphName', "
     "'../../g.tex'); r.write();", "not a plain relative path"),
    ("r = report(); r.compile('compiler', '/bin/sh');", "the compiler must be"),
])
def test_mod_file_stays_in_its_folder(tmp_path, line, message):
    with pytest.raises(Exception, match=message):
        run_mod(tmp_path, MODEL + line + "\n")


def test_mod_file_does_not_overwrite_a_users_file(tmp_path):
    (tmp_path / "report.tex").write_text("mine")
    with pytest.raises(Exception, match="was not written by pydyn"):
        run_mod(tmp_path, MODEL + "r = report(); r.write();\n")
    assert (tmp_path / "report.tex").read_text() == "mine"


def test_function_file_with_handle_semantics(tmp_path):
    (tmp_path / "addit.m").write_text("function addit(r)\nr.addPage('title', 'from a function');\nend\n")
    run_mod(tmp_path, MODEL + "r = report('showOutput', false);\naddit(r);\nr.write;\n")
    assert "from a function" in read(tmp_path)


# ------------------------------------------------------------------------------------------ create_sur_report, dseries
SUR = {"m1": dict(neqs=2.0, dof=10.0, pname=["a_1", "b"], beta=[1.0, 2.0], tstat=[3.0, 4.0], stderr=[5.0, 6.0], R2=0.5,
                  adjR2=0.4, s2=1.0, dw=2.0)}


@pytest.mark.parametrize("rep", [False, True])
def test_create_sur_report(tmp_path, rep):
    def build():
        r = R.Report(directory=str(tmp_path), showOutput=False)
        R.create_sur_report(SUR, r, compile=False, replicate_dynare_bugs=rep)
    if rep:
        with pytest.raises(Exception, match="column_names is not a recognized option to the Report_Table constructor"):
            bugs(build)
        return
    assert bugs(build)[1] == ["report-sur-column-names"]
    table = read(tmp_path, "tmpRepDir/table_pg1_sec2_row1_col1.tex")
    assert "Estimates & t-statistic" in table and r"a\_1 & 1.00000 & 3.00000 & 5.00000" in table


def test_dseries_tex_names_and_empty_concatenation(tmp_path):
    res = run_mod(tmp_path, MODEL + """a = dseries();
a = [a dseries([1;2], dates('$2001Q1'), 'x_1')];
b = [a dseries([3;4], dates('$2001Q1'), 'y', 'Y^*')];
b.tex_rename_('x_1', '$\\chi$');
c = b.tex_rename('y', 'why');
t1 = b.tex{1}; t2 = b.tex{2}; t3 = c.tex{2};
d = b{'x_1'} - b{'y'}; t4 = d.tex{1};
""")
    v = res.I.base.vars
    assert [v["t1"], v["t2"], v["t3"], v["t4"]] == [r"$\chi$", "Y^*", "why", r"$\chi$"]


def test_create_sur_report_from_a_mod_file(tmp_path):
    text = """var y; varexo res_y; parameters c_y; c_y = 0.5;
model(linear);
[name='eq_y']
y = c_y*y(-1) + res_y;
end;
rng(1);
x = dseries([0.3; 0.5; 0.1; 0.7; 0.2; 0.9; 0.4; 0.8], dates('$2000Q1'), 'y');
sur(x);
create_sur_report();
"""
    with pytest.raises(Exception, match="column_names is not a recognized option"):
        run_mod(tmp_path, text, replicate=True)
    run_mod(tmp_path, text)
    assert (tmp_path / "tmpRepDir" / "report_pg1.tex").is_file()


def test_chained_calls_run_once(tmp_path):
    res = run_mod(tmp_path, MODEL + "r = report('showOutput', false);\nr.addPage().addSection();\nr = r.addPage();\n"
                                    "n = r.addPage().numPages();\n")
    assert res.I.base.vars["n"] == 3
