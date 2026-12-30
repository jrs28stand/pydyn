"""``plot_shock_decomposition`` with ``type``, the realtime decompositions and ``options_.plot_shock_decomp.q2a`` (the annual
squeeze of a quarterly decomposition), against Dynare 7.2 under Octave 8.4.

tests/data/q2a: ``r0.mod`` (shock_decomposition) and ``r1.mod`` to ``r3.mod`` (realtime_shock_decomposition with forecast 4, 0
and 8); the matching ``*pr.m`` scripts are what Octave ran after them, calling ``plot_shock_decomposition(..., get_decomp_only)``
for each configuration, and octave.npz holds what it returned.  A configuration that is not in octave.npz is one at which
Dynare stops."""
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import q2a
from pydyn.matlab import Struct, farr

DATA = Path(__file__).resolve().parent / "data" / "q2a"
pytestmark = pytest.mark.filterwarnings("ignore")


def _struct(d):
    s = Struct()
    for k, v in d.items():
        s[k] = _struct(v) if isinstance(v, dict) else v if isinstance(v, str) else np.atleast_2d(np.asarray(v, float))
    return s


def _aux(t, islog, growth):
    return dict(y="p", type=t, islog=islog, GYTREND0=growth)


# the list Q of the probe scripts (0: no q2a)
Q = [None, dict(name="y"), dict(name="y", type=2, plot=0), dict(name="y", type=3, plot=2), dict(name="y", type=4),
     dict(name="y", type=5, plot=0, aux=_aux(1, 0, .002)), dict(name="y", type=6, plot=0, aux=_aux(1, 1, 0)),
     dict(name="y", type=7, plot=0, aux=_aux(2, 0, .001)), dict(name="y", type=8, plot=0, aux=_aux([1, 2], 0, .001)),
     dict(name="y", islog=1, GYTREND0=.005, cumfix=0, plot=0), dict(name="y", islog=2, plot=0),
     dict(gname="zz", tex_gname="z", name="y", plot=0)]


def _run(tmp_path, text, name):
    shutil.copy(DATA / "q.mat", tmp_path)
    (tmp_path / f"{name}.mod").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(str(tmp_path / f"{name}.mod"), quiet=True, octave_exact=True, replicate_dynare_bugs=True)


@pytest.mark.parametrize("case", ["r0", "r1", "r2", "r3"])
def test_annual_squeeze_matches_dynare(tmp_path, monkeypatch, case):
    r = _run(tmp_path, (DATA / f"{case}.mod").read_text().replace(f"{case}pr;\n", ""), case)
    ref = np.load(DATA / "octave.npz")
    rows = [str(s) for s in r.M_["endo_names"].items]
    dr = r.oo_["dr"]
    ss = np.asarray(farr(dr["ys"] if hasattr(dr, "keys") else r.oo_["steady_state"]), float).ravel()
    compared = 0
    for probe in (DATA / f"{case}pr.m").read_text().split("o=options_;")[1:]:
        tag = re.search(r"P\.(\w+)=z", probe).group(1)
        opts = {k: int(v) for k, v in re.findall(r"o\.plot_shock_decomp\.(realtime|vintage|flip|diff)=(\d+)", probe)}
        k = int(re.search(r"if (\d+)>0", probe).group(1))
        for key in ("realtime", "vintage", "flip", "diff"):
            r.set_options("plot_shock_decomp." + key, np.float64(opts.get(key, 0)))
        r.set_options("plot_shock_decomp.type", "aoa")
        monkeypatch.setattr(q2a, "q2a_of", lambda run, k=k: None if not k else [_struct(dict(Q[k], qname="y"))])
        try:
            out = q2a.plot_data(r, [rows.index("y") + 1], rows, ss, crop=False)
        except pydyn.results.ResultsError as exc:
            # q2a type 4: Dynare returns complex numbers for a series that changes sign; pydyn stops
            assert f"{case}/{tag}" not in ref.files or "complex" in str(exc), (tag, exc)
            continue
        if k == 4 and f"{case}/{tag}" not in ref.files:      # complex numbers in Dynare, which the reference file does not hold
            if tag == "c4" and case == "r0":
                # the real parts, as Dynare 7.2 returns them (annual dates 2 and 3, the four shocks' rows)
                np.testing.assert_allclose(out["z"][0, -1, 1:3], [-0.54964302, 1.72532544], atol=1e-7)
            continue
        assert f"{case}/{tag}" in ref.files, f"{tag}: Dynare stops here"
        z = ref[f"{case}/{tag}"]
        z = z[:, :, None] if z.ndim == 2 else z
        assert out["z"].shape == z.shape, tag
        np.testing.assert_allclose(out["z"], z, rtol=0, atol=1e-10 * max(1.0, np.nanmax(np.abs(z), initial=0)), err_msg=tag)
        np.testing.assert_allclose(out["ss"], ref[f"{case}/{tag}_ss"].ravel(), rtol=0, atol=1e-12, err_msg=tag)
        compared += 1
    assert compared >= 8


Q2A = """options_.initial_date=dates('2000Q1');
options_.plot_shock_decomp.q2a.qname='y';
options_.plot_shock_decomp.q2a.name='yy';
options_.plot_shock_decomp.q2a.aux=0;
"""


def _mod(extra, statements):
    base = (DATA / "r1.mod").read_text()
    head = base[:base.index("options_.initial_date")]
    return head + extra + statements


def test_statements_draw_the_annual_figures(tmp_path):
    pytest.importorskip("openpyxl")
    r = _run(tmp_path, _mod(Q2A, "plot_shock_decomposition(type=aoa, realtime=1) y;\n"
                                 "plot_shock_decomposition(type=aoa, realtime=2, vintage=28, write_xls) y;\n"
                                 "squeeze_shock_decomposition y;\n"), "a")
    books = list((tmp_path / "a" / "Output").glob("*.xlsx"))
    assert [b.name for b in books] == ["a_shock_decomposition_4-step_ahead_conditional_forecast_(given_2006Q4).xlsx"]
    import openpyxl
    sheet = openpyxl.load_workbook(books[0])["Gyy"]
    assert [row[0] for row in sheet.iter_rows(min_row=2, values_only=True)] == [2006, 2007]
    assert np.asarray(farr(r.oo_["shock_decomposition_info"]["i_var"])).size == 1


@pytest.mark.parametrize("extra, statement, match", [
    (Q2A.replace("options_.plot_shock_decomp.q2a.name='yy';\n", ""), "plot_shock_decomposition(type=aoa, realtime=1) y;\n",
     "q2a.name"),
    (Q2A, "plot_shock_decomposition(type=aoa, realtime=1) p;\n", "no entry"),
    ("options_.plot_shock_decomp.q2a.qname='y';\noptions_.plot_shock_decomp.q2a.name='yy';\n",
     "plot_shock_decomposition(type=aoa, realtime=1) y;\n", "initial_date"),
    (Q2A, "plot_shock_decomposition(type=qoq, realtime=3, vintage=28, plot_init_date=2001Q1) y;\n", "plot_init_date"),
])
def test_where_dynare_stops(tmp_path, extra, statement, match):
    text = _mod(extra, statement)
    if match == "plot_init_date":
        text = text.replace("options_.plot_shock_decomp", "// ")
    with pytest.raises(pydyn.results.ResultsError, match=match):
        r = _run(tmp_path, text, "e")
        if match == "plot_init_date":                                  # the dates are checked when something is drawn
            r.set_options("nograph", np.bool_(False))
            r.fig_shock_decomposition(np.array([1.0]))
