"""dseries: chain, backcast, insert, baxter_king_filter, the one-sided HP filters, weekly and daily growth, tags and
spreadsheets, against Dynare 7.2 (tests/data/dseries_rest/reference.m runs cases.m and the file cases under Octave)."""
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import dseries as D
from pydyn import matlab as M

DATA = Path(__file__).resolve().parent / "data" / "dseries_rest"


def _ref(a):
    if a.dtype == object:
        return [("" if x.size == 0 else str(x[0]) if x.dtype.kind == "U" else float(x.ravel()[0])) for x in a.ravel(order="F")]
    return str(a[0]) if a.dtype.kind == "U" else a.astype(float)


def _value(v):
    if hasattr(v, "items"):
        return ["" if not isinstance(x, str) and np.size(x) == 0 else x if isinstance(x, str) else float(np.ravel(x)[0])
                for x in v.items]
    return v if isinstance(v, str) else np.atleast_2d(np.asarray(v, float))


def _same(name, want, got, rtol=0.0):
    if isinstance(want, np.ndarray):
        assert want.shape == got.shape, name
        np.testing.assert_allclose(got, want, rtol=rtol, atol=1e-15 if rtol else 0, err_msg=name)
    else:
        assert want == got, name


def test_cases_match_dynare():
    w = M.run((DATA / "cases.m").read_text())
    r = loadmat(DATA / "cases.mat")
    names = [k for k in r if not k.startswith("__")]
    assert len(names) > 50
    for k in names:
        _same(k, _ref(r[k]), _value(w[k]), rtol=1e-13 if k.startswith("bk") else 0.0)      # bk: the BLAS product


HEAD = "a = dseries([1 2;3 4;5 6;7 8], dates('2000Q1'), {'a';'b'}); b = dseries([1;2;3], dates('2005Q1'), 'c');\n"


@pytest.mark.parametrize("stmt, msg", [
    ("r = chain(a, b);", "same number of variables"),
    ("r = chain(a{'a'}, b);", "must not preceed"),
    ("a.tag('u'); a.tag('u', 'a');", "'c' undefined"),
    ("a.tag('zz', 'a', 1);", "Tag name zz is unknown"),
    ("r = chain(a, dseries([1 NaN; 2 3], dates('2000Q4'), {'c';'d'}));", "NaN to logical"),
    ("r = backcast(a, a);", "does not preceed"),
    ("r = insert(a, a, 1);", "already exist"),
    ("r = insert(a, b, 7);", "out of bound"),
    ("r = baxter_king_filter(a, 1);", "greater than 2"),
    ("r = baxter_king_filter(a, 6, 32, 5);", "too short"),
    ("r = onesidedhpcycle(a, -1);", "Lambda"),
    ("r = onesidedhptrend(a, 100, 'hpfilter');", "too many inputs"),
    ("r = qdiff(dseries(ones(10,1), dates('2019W1')));", "cannot compute"),
    ("r = dgrowth(a);", "cannot compute"),
])
def test_errors_as_dynare(stmt, msg):
    with pytest.raises(M.MatlabError, match=msg):
        M.run(HEAD + stmt)


@pytest.mark.parametrize("stmt, msg", [
    ("r = insert(a, b, 3);", "after the last one"),
    ("a.tag('u'); c = dseries([1;2], dates('2000Q1'), 'c'); c.tag('u'); c.tag('u','c',1); r = [a, c];", "both have the tag"),
    ("a.tag('v'); a.tag('u'); c = dseries([1;2], dates('2000Q1'), 'c'); c.tag('v'); c.tag('u'); a.c = c;", "mixes the values"),
])
def test_refused(stmt, msg):
    with pytest.raises(M.Unsupported, match=msg):
        M.run(HEAD + stmt)


def test_backcast_first_value_is_dynares_and_keyed(monkeypatch):
    script = ("a = dseries([1 10; 2 20], dates('2000Q3'), {'a';'b'});\n"
              "p = dseries([1 1; 2 4; 4 8], dates('2000Q1'), {'c';'d'}); r = backcast(a, p); d = r.data;")
    assert np.array_equal(M.run(script)["d"], [[0.25, 0.125], [0.5, 0.5], [1, 10], [2, 20]])
    monkeypatch.setattr(D, "AS_DYNARE", set())
    assert np.array_equal(M.run(script)["d"], [[0.25, 1.25], [0.5, 5], [1, 10], [2, 20]])


MOD = """var y; varexo e; parameters r; r = 0.5;
model; y = r*y(-1) + e; end;
o = dseries('tables.xlsx'); xls_data = o.data; xls_names = o.name; xls_tex = o.tex; xls_init = o.init.char;
o = dseries('tables.xlsx', dates('2000M3')); xls_forced = o.init.char;
o = dseries('nodates.xlsx'); nod_data = o.data; nod_names = o.name; nod_init = o.init.char;
options_.xls_sheet = 'second'; options_.xls_range = 'a1:b3';
o = dseries('tables.xlsx'); sheet_data = o.data; sheet_names = o.name;
s = dseries('tagged.mat'); g = s.tags.u; s.save('again'); t = dseries('again.mat'); g2 = t.tags.u; d = t.data;
save('out.mat', 'xls_data', 'xls_names', 'xls_tex', 'xls_init', 'xls_forced', 'nod_data', 'nod_names', 'nod_init', ...
     'sheet_data', 'sheet_names', 'g', 'g2', 'd');
"""


def test_octave_text_file_is_refused_with_the_reason(tmp_path):
    (tmp_path / "t.mat").write_text("# Created by Octave 8.4.0\n# name: INIT__\n# type: sq_string\n")
    (tmp_path / "m.mod").write_text("var y; varexo e; parameters r; r=0.5; model; y=r*y(-1)+e; end; o = dseries('t.mat');")
    with pytest.raises(pydyn.ResultsError, match="Octave's text format"):
        pydyn.dynare(str(tmp_path / "m.mod"), quiet=True)


def test_spreadsheets_and_saved_tags(tmp_path):
    pytest.importorskip("openpyxl")
    for f in ("tables.xlsx", "nodates.xlsx", "tagged.mat"):
        shutil.copy(DATA / f, tmp_path / f)
    (tmp_path / "m.mod").write_text(MOD)
    pydyn.dynare(str(tmp_path / "m.mod"), quiet=True)
    out, r = loadmat(tmp_path / "out.mat"), loadmat(DATA / "files.mat")

    def cells(a):
        return ["" if x.size == 0 else str(x[0]) if x.dtype.kind == "U" else float(x.ravel()[0]) for x in a.ravel()]
    for k in [k for k in r if not k.startswith("__")]:
        if r[k].dtype == object:
            assert cells(out[k]) == cells(r[k]), k
        elif r[k].dtype.kind == "U":
            assert str(out[k][0]) == str(r[k][0]), k
        else:
            np.testing.assert_array_equal(out[k], r[k], err_msg=k)
    saved = loadmat(DATA / "tagged.mat")
    assert cells(out["g"]) == cells(out["g2"]) == cells(saved["TAGS__"][0, 0]["u"]) == ["", "B", 5.0]
    np.testing.assert_array_equal(out["d"], saved["DATA__"])
