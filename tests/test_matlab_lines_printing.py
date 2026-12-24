"""MATLAB lines of a .mod file run by pydyn.dynare(): printing (disp, fprintf, printf, warning), nanmean and its
siblings, get_irf / irf / get_mean and the other accessors.  Expected texts and numbers: Octave 8.4 with Dynare 7.2
(tests/data/matlab_lines: the files that Octave ran and what it printed)."""
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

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
    return pydyn.dynare(tmp_path / name, octave_exact=True)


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
