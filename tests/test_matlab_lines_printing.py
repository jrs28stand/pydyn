"""MATLAB lines of a .mod file run by pydyn.dynare(): printing (disp, fprintf, printf, warning), nanmean and its
siblings, get_irf / irf / get_mean and the other accessors.  Expected texts and numbers: Octave 8.4 with Dynare 7.2
(tests/data/matlab_lines: the files that Octave ran and what it printed)."""
import json
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.io

import pydyn
from pydyn.mldisp import disp_numeric

DATA = Path(__file__).parent / "data" / "matlab_lines"


def run(tmp_path, body, name="m.mod", **kw):
    shutil.copy(DATA / "base.inc", tmp_path)
    p = tmp_path / name
    p.write_text('@#include "base.inc"\n' + body)
    return pydyn.dynare(p, **kw)


def run_data(tmp_path, name):
    for f in ("base.inc", name):
        shutil.copy(DATA / f, tmp_path)
    return pydyn.dynare(tmp_path / name, octave_exact=True, replicate_dynare_bugs=True)      # (Octave runs: Dynare's bugs too)


def test_disp_formats_as_octave():
    for c in json.loads((DATA / "disp.json").read_text()):
        a = np.array([[float(v) for v in row] for row in c["a"]])
        assert disp_numeric(a > 0 if c["logical"] else a, long=c["long"]) == c["out"], c


def test_printing_nanmean_and_statistics_as_octave(tmp_path, capfd):
    run_data(tmp_path, "printing.mod")
    out, err = capfd.readouterr()
    want = (DATA / "printing.stdout").read_text()
    assert out[out.index("@@START"):] == want
    assert err == (DATA / "printing.stderr").read_text()


def test_accessors_and_irf_as_octave(tmp_path, capfd):
    run_data(tmp_path, "accessors.mod")
    got = capfd.readouterr().out.strip().splitlines()
    want = (DATA / "accessors.stdout").read_text().strip().splitlines()
    got = got[got.index(want[0]):] if want[0] in got else got
    assert len(got) == len(want)
    for g, w in zip(got, want):
        num = r"-?\d+\.?\d*(?:e[-+]\d+)?"
        assert re.sub(num, "#", g) == re.sub(num, "#", w)
        np.testing.assert_allclose([float(x) for x in re.findall(num, g)], [float(x) for x in re.findall(num, w)],
                                   rtol=1e-13)


def test_printing_order_and_handles(tmp_path, capfd):
    run(tmp_path, "disp('a');\nstoch_simul(order=1,irf=2,nograph,noprint) y;\n"
                  "for i=1:200, if i<3, fprintf('%d;', i); end; end;\nfeval('disp', 'b');\nwarning off\nwarning('no');\n"
                  "disp \"c\\td\"\n")
    out, err = capfd.readouterr()
    assert out.startswith("a\n1;2;b\n") and err == ""


@pytest.mark.parametrize("line, message", [
    ("s.a = 1; disp(s);", "disp of a struct"),
    ("disp({1, 2});", "cell array"),
    ("x = 1; display(x);", "display is not supported"),
    ("format bank", "format bank"),
    ("warning('error');", "switching warnings off and on"),
    ("fprintf(7, 'x');", "invalid stream number"),
    ("v = nanmax([1 2], [2 1]);", "element number 2 undefined"),
    ("v = get_irf('e');", "No IRFs detected"),
    ("v = get_shock_stderr_by_name('zz');", "Can't find shock zz"),
    ("v = get_mean('y');", "get_mean"),
])
def test_refusals(tmp_path, line, message):
    with pytest.raises(pydyn.results.ResultsError, match=message):
        run(tmp_path, line + "\n")


def test_get_update_and_skew(tmp_path):
    r = run(tmp_path, "oo_.UpdatedVariables.y = [1;2]; oo_.UpdatedVariables.c = [3;4];\nA = get_update('c','y');\n"
                      "k = get_shock_skew_by_name('e','u','e');\n")
    assert np.array_equal(r.vars["A"], [[3, 1], [4, 2]]) and float(np.asarray(r.vars["k"]).ravel()[0]) == 0


def test_loading_a_model_prints_nothing(tmp_path, capfd):
    shutil.copy(DATA / "base.inc", tmp_path)
    p = tmp_path / "m.mod"
    p.write_text('@#include "base.inc"\ndisp(\'quiet\');\n')
    pydyn.Model(pydyn.run_preprocessor(p))
    assert "quiet" not in capfd.readouterr().out


def test_statements_with_no_semicolon_show_their_value(tmp_path, capsys):
    """shows.stdout: Dynare 7.2 under Octave on shows.mod."""
    for f in ("shows.mod", "base.inc"):
        shutil.copy(DATA / f, tmp_path / f)
    pydyn.dynare(tmp_path / "shows.mod")
    assert capsys.readouterr().out == (DATA / "shows.stdout").read_text()


@pytest.mark.parametrize("line", ["s = M_.endo_names", "x = 0:0.5:2"])
def test_a_value_that_is_not_shown_is_said_once(tmp_path, capsys, line):
    shutil.copy(DATA / "base.inc", tmp_path / "base.inc")
    (tmp_path / "w.mod").write_text(f'@#include "base.inc"\n{line}\n{line}\n')
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        pydyn.dynare(tmp_path / "w.mod")
    assert len([w for w in seen if "is not shown" in str(w.message)]) == 1
    assert capsys.readouterr().out == ""


def test_a_printing_steady_state_file_is_said_once(tmp_path, capsys):
    (tmp_path / "f.mod").write_text("var y; varexo e; model; y = 0.5*y(-1) + e + 1; end;\n"
                                    "shocks; var e; stderr 1; end;\nsteady;\nsteady;\n")
    (tmp_path / "f_steadystate.m").write_text("function [ys,params,check] = f_steadystate(ys,exo,M_,options_)\n"
                                              "params = M_.params;\ncheck = 0;\nys(1) = 2\n")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        pydyn.dynare(tmp_path / "f.mod")
    assert len([w for w in seen if "does not show the output of steady-state files" in str(w.message)]) == 1
    assert "ys" not in capsys.readouterr().out


def _same(x, y, path):
    if isinstance(x, np.ndarray) and x.dtype.names:
        assert x.dtype.names == y.dtype.names and x.shape == y.shape, path
        for i in np.ndindex(x.shape):
            for name in x.dtype.names:
                if f"{path}.{name}" != "oo_.time":                                 # wall-clock seconds
                    _same(x[i][name], y[i][name], f"{path}.{name}")
    elif isinstance(x, np.ndarray) and x.dtype == object:
        assert x.shape == y.shape, path
        for i in np.ndindex(x.shape):
            _same(x[i], y[i], f"{path}{list(i)}")
    else:
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape and x.dtype == y.dtype, path
        np.testing.assert_array_equal(x, y, err_msg=path)


def test_printing_leaves_the_saved_results_unchanged(tmp_path, capsys):
    saved = []
    for name in ("saved_quiet", "saved_prints"):
        (tmp_path / name).mkdir()
        shutil.copy(DATA / f"{name}.mod", tmp_path / name / "m.mod")
        pydyn.dynare(tmp_path / name / "m.mod", quiet=name == "saved_quiet")
        printed = capsys.readouterr().out
        assert bool(printed) == (name == "saved_prints")
        saved.append(scipy.io.loadmat(tmp_path / name / "m" / "Output" / "m_results.mat"))
    a, b = saved
    assert set(a) == set(b) and {"M_", "oo_", "options_"} <= set(a)
    for k in a:
        if not k.startswith("__"):
            _same(a[k], b[k], k)


def test_printing_to_an_opened_file_goes_to_the_file(tmp_path, capfd):
    """fprintf, fdisp and skipline with the number of a file opened by fopen; a number that is not open is an error."""
    import pydyn
    head = ("var y; varexo e; parameters r; r=0.9; model; y=r*y(-1)+e; end;\ninitval; y=0; end;\nsteady;\n")
    f = tmp_path / "ff.mod"
    f.write_text(head + "fh = fopen('o.txt', 'w');\nfprintf(fh, '%d-', [1 2]);\nskipline(1, fh);\nfdisp(fh, 'text');\n"
                 "n = fprintf(fh, 'abc');\nfprintf('screen %d\\n', n);\nfclose(fh);\n")
    pydyn.dynare(str(f))
    assert (tmp_path / "o.txt").read_text() == "1-2-\ntext\nabc"
    out = capfd.readouterr().out
    assert "screen 3\n" in out and "1-2-" not in out
    g = tmp_path / "fg.mod"
    g.write_text(head + "fprintf(7, 'x');\n")
    with pytest.raises(Exception, match="invalid stream number = 7"):
        pydyn.dynare(str(g))
