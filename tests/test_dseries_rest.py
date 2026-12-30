"""dseries: chain, backcast, insert, baxter_king_filter, the one-sided HP filters, weekly and daily growth, tags and
spreadsheets, against Dynare 7.2 (tests/data/dseries_rest/reference.m runs cases.m and the file cases under Octave)."""
import shutil
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import dseries as D
from pydyn import dynare_bugs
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


def test_cases_match_dynare(monkeypatch):
    # replicate_dynare_bugs: the reference holds Dynare's backcast of two variables
    monkeypatch.setattr(D, "HOST", SimpleNamespace(model=SimpleNamespace(_replicate_dynare_bugs=True)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", dynare_bugs.DynareBugWarning)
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
    ("r = insert(a, dseries([1;2;3], dates('2000Q1'), 'c'), 7);", "out of bound"),
    ("r = baxter_king_filter(a, 1);", "greater than 2"),
    ("r = baxter_king_filter(a, 6, 32, 5);", "too short"),
    ("r = onesidedhpcycle(a, -1);", "Lambda"),
    ("r = qdiff(dseries(ones(10,1), dates('2019W1')));", "cannot compute"),
    ("r = dgrowth(a);", "cannot compute"),
])
def test_errors_as_dynare(stmt, msg):
    with pytest.raises(M.MatlabError, match=msg):
        M.run(HEAD + stmt)


@pytest.fixture
def mode(monkeypatch):
    """Run a script in the default or the replicate mode and say which of Dynare's bugs warned."""
    def run(script, replicate):
        monkeypatch.setattr(D, "HOST", SimpleNamespace(model=SimpleNamespace(_replicate_dynare_bugs=replicate)))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with dynare_bugs.run_scope():
                out = M.run(HEAD + script)
        return out, [str(x.message).rsplit("#dynare-bug-", 1)[1].rstrip(".") for x in w
                     if issubclass(x.category, dynare_bugs.DynareBugWarning)]
    return run


def test_backcast_first_value(mode):
    script = ("a = dseries([1 10; 2 20], dates('2000Q3'), {'a';'b'});\n"
              "p = dseries([1 1; 2 4; 4 8], dates('2000Q1'), {'c';'d'}); r = backcast(a, p); d = r.data;")
    for replicate, want in ((False, [[0.25, 1.25], [0.5, 5]]), (True, [[0.25, 0.125], [0.5, 0.5]])):
        out, ids = mode(script, replicate)
        assert np.array_equal(out["d"], want + [[1, 10], [2, 20]]) and ids == ["dseries-backcast-first-variable"]
    assert mode(script.replace("[1 10; 2 20]", "[1 1; 2 20]"), False)[1] == []


def _values(out, name):
    cell = out[name]
    return [None if np.size(v) == 0 else float(np.ravel(v)[0]) for v in getattr(cell, "items", cell)]


def test_hcat_tags(mode):
    script = ("a.tag('u'); a.tag('u','a',1); c = dseries([1;2], dates('2000Q1'), 'c'); c.tag('u'); c.tag('u','c',3);\n"
              "r = [c, a]; g = r.tags.u;")
    out, ids = mode(script, False)
    assert _values(out, "g") == [3, 1, None] and ids == ["dseries-horzcat-tags"]
    out, ids = mode(script, True)
    assert _values(out, "g") == [3, 3] and ids == ["dseries-horzcat-tags"]           # c's values twice: as Octave
    assert mode("c = dseries([1;2], dates('2000Q1'), 'c'); c.tag('u'); r = [a, c]; g = r.tags.u;",
                False)[1] == []


def test_merge_tags(mode):
    script = ("a.tag('v'); a.tag('u'); a.tag('v','a',1); a.tag('u','a',2);\n"
              "c = dseries([1;2], dates('2000Q1'), 'c'); c.tag('v'); c.tag('u'); c.tag('v','c',3); c.tag('u','c',4);\n"
              "a.c = c; g = a.tags.v; h = a.tags.u;")
    out, ids = mode(script, False)
    assert _values(out, "g") == [1, None, 3] and _values(out, "h") == [2, None, 4] and ids == ["dseries-merge-tags"]
    out, ids = mode(script, True)
    assert _values(out, "g") == [2, None, 4] and _values(out, "h") == [1, None, 3] and ids == ["dseries-merge-tags"]
    stops = ("x = dseries([1;2], dates('2000Q1'), 'x'); x.tag('z'); y = dseries([1;2], dates('2000Q1'), 'y');\n"
             "y.tag('a'); y.tag('z'); y.tag('z','y',2); x.y = y; g = x.tags.z;")
    assert _values(mode(stops, False)[0], "g") == [None, 2]
    with pytest.raises(M.MatlabError, match="out of bound"):                          # Octave: otagnames(2)
        mode(stops, True)


def test_series_without_a_common_date(mode):
    """2000Q1-2000Q4 and 2005Q1-2005Q3: Dynare 7.2 stops in align_.m, except in [a, b] and merge (run under Octave)."""
    for stmt in ("insert(a, b, 1)", "insert(a, b, 3)", "a + b", "a - b", "a*b", "b/a"):
        for replicate in (False, True):
            with pytest.raises(M.MatlabError, match="at least one common date! The first covers 200.Q1 to 200.Q[34], the second 200.Q1 to 200.Q[34]") as e:
                mode(f"r = {stmt};", replicate)
            assert ("Use [a, b]" in str(e.value)) == ("insert" in stmt)
    for replicate in (False, True):
        for script in ("r = [a, b]; d = r.data;", "a.c = b; d = a.data;"):
            assert mode(script, replicate)[0]["d"].shape == (23, 3)
    # one date in common is enough, on either side
    for start, rows in (("2000Q4", 6), ("1999Q3", 6)):
        assert mode(f"b = dseries([1;2;3], dates('{start}'), 'c'); r = insert(a, b, 1); d = r.data;", True)[0]["d"].shape == (rows, 3)


def test_insert_after_the_last_variable(mode):
    for replicate in (False, True):                                      # Dynare runs or stops by the operation history
        out, ids = mode("b = dseries([1;2;3], dates('2000Q3'), 'c'); r = insert(a, b, 3); d = r.data; n = r.name;", replicate)
        assert list(out["n"].items) == ["a", "b", "c"] and ids == []
        assert np.array_equal(out["d"][:4], [[1, 2, np.nan], [3, 4, np.nan], [5, 6, 1], [7, 8, 2]],
                              equal_nan=True)


def test_onesided_hp_trend_with_the_hpfilter_option(mode):
    script = ("t = onesidedhptrend(a, 100, 'hpfilter'); c = onesidedhpcycle(a, 100, 'hpfilter'); d = t.data + c.data;\n"
              "x = a.data;")
    out, ids = mode(script, False)
    np.testing.assert_allclose(out["d"], out["x"], rtol=1e-12)
    assert ids == ["dseries-onesided-hp-parameter-stops", "dseries-onesided-hp-start"]
    with pytest.raises(M.MatlabError, match="too many inputs"):
        mode(script, True)
    assert mode("t = onesidedhptrend(a, 100);", True)[1] == []                        # the parameter alone is fine
    for replicate in (False, True):
        with pytest.raises(M.MatlabError, match="Unknown option"):
            mode("t = onesidedhptrend(a, 100, 'x');", replicate)


def test_onesided_hp_start(mode):
    y = "y = dseries([1;3;4;8;9;14], dates('2000Q1'), 'y'); c = onesidedhpcycle(y, 100, 'hpfilter'); d = c.data;"
    right, ids = mode(y, False)
    assert ids == ["dseries-onesided-hp-start"]
    dynare, ids = mode(y, True)
    assert ids == ["dseries-onesided-hp-start"]
    series = np.array([[1.0], [3], [4], [8], [9], [14]])
    h = D._hptrend_data(D.DSeries(series, ["y"], D.Date.parse("2000Q1"), ["y"]), 100.0, "t")
    np.testing.assert_allclose(dynare["d"], series - D._one_sided(series, 100.0, h[:2]), rtol=1e-12)
    start = np.vstack([h[0], 2 * h[0] - h[1]])
    np.testing.assert_allclose(right["d"], series - D._one_sided(series, 100.0, start), rtol=1e-12)
    assert 0 < np.abs(right["d"] - dynare["d"]).max() < 1e-2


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


def test_hptrend_of_a_long_series_needs_no_square_matrix():
    """The band solver (Octave's ``D \\\\ y``, bit for bit): 200,000 periods, where the full matrix would take 300 GB (found by JDyn)."""
    y = np.cumsum(np.ones((200000, 1)), axis=0)
    h = D._hptrend_data(D.DSeries(y, ["y"], D.Date.parse("2000Q1"), ["y"]), 1600.0, "t")
    assert np.allclose(h, y, rtol=1e-9)
