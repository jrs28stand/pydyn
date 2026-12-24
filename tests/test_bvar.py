# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Bayesian VARs a la Sims (bvar_density, bvar_forecast, bvar_irf) against Dynare 7.2 under Octave 8.4.

Cases (tests/data/bvar): b_opt (every prior option, presample, nobs, conf_sig), b_csv (noconstant, SquareRoot, .csv), b_pre (prefilter, flat prior,
RMSE), b_one (one period), b_uni (one variable), b_mat (the functions in MATLAB lines, bvar.toolbox), b_exp (explosive draws), b_xls (loglinear, .xlsx with
sheet and range).  ``python tests/test_bvar.py FOLDER`` rebuilds expected.npz from Dynare runs: FOLDER/<case>/oo.mat (oo_), files/ (what the run
wrote) and gsa_fig.mat (the saved figures)."""
import contextlib
import io
import json
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gsa_compare import flat, reference_figures, run_figures, sample  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "bvar"
CASES = ("b_opt", "b_csv", "b_pre", "b_one", "b_uni", "b_mat", "b_exp", "b_xls")
pytestmark = pytest.mark.filterwarnings("ignore")


def collect(oo_mat, folder):
    """``{name: (shape, some values)}`` of oo_.bvar and of the simulations.mat files."""
    out = {}
    b = loadmat(oo_mat)["oo_"]["bvar"][0, 0]
    for k, v in flat(b, "bvar").items():
        out[k] = sample(v)
    for f in sorted(Path(folder).rglob("simulations.mat")):
        d = loadmat(f)
        for k in d:
            if k[0] != "_":
                out[f"{f.parent.name}|{k}"] = sample(d[k])
    return out


def run(name, tmp_path, text=None, **kw):
    import pydyn
    for f in DATA.iterdir():
        if f.suffix in (".m", ".csv", ".xlsx"):
            shutil.copy(f, tmp_path)
    mod = tmp_path / f"{name}.mod"
    mod.write_text(text if text is not None else (DATA / f"{name}.mod").read_text())
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(mod, **{"nograph": False, **kw})
    res.printed = out.getvalue()
    return res


@pytest.fixture(autouse=True)
def no_drawing(monkeypatch):
    from pydyn.gfx import Gfx
    monkeypatch.setattr(Gfx, "saveas", lambda self, stem, formats=None: setattr(self._cur, "saved", str(stem)) or [])


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("name", CASES)
def test_against_dynare(name, exact, tmp_path):
    from pydyn import reflapack
    from pydyn.matio import savemat
    from pydyn.results import _to_mat_file
    d = np.load(DATA / "expected.npz")
    res = run(name, tmp_path, octave_exact=exact, replicate_dynare_bugs=exact)
    savemat(str(tmp_path / "oo.mat"), {"oo_": _to_mat_file(res.oo_, "oo_")}, long_field_names=True)
    got = collect(tmp_path / "oo.mat", tmp_path / name)
    want = {k[len(name) + 1:-6]: (d[k], d[k[:-5] + "values"]) for k in d.files if k.startswith(name + "|") and k.endswith("|shape")}
    assert set(got) == set(want) and len(want) > 10
    for k, (shape, v) in want.items():
        assert np.array_equal(got[k][0], shape), (k, got[k][0], shape)
        if exact and reflapack.available():
            np.testing.assert_array_equal(got[k][1], v, err_msg=k)
        else:
            np.testing.assert_allclose(got[k][1], v, rtol=1e-8, atol=1e-10, err_msg=k)
    figures = run_figures(res.gfx)
    for f, (titles, numbers, _) in json.loads(bytes(d["figures"]))[name].items():
        assert figures[f][0] == titles
        for a, b in zip(figures[f][1], numbers):
            np.testing.assert_allclose(a, b, rtol=1e-9)


HEAD = "var aa bb cc;\nvarobs aa bb cc;\n"


@pytest.mark.parametrize("lines, message", [
    ("bvar_forecast(datafile=bv3,first_obs=8) 2;", 'you must specify "forecast" option'),
    ("bvar_density(datafile=bv3) 1;", "dataset(nan,_): subscripts must be either integers 1 to (2^63)-1 or logicals"),
    ("bvar_density(datafile=bv3,first_obs=2) 2;", "first_obs+presample should be > nlags"),
    ("bvar_density(datafile=bv3,first_obs=5,bvar_prior_train=4) 1;", "first_obs+presample-train should be > nlags"),
    ("bvar_density(datafile=bv3,first_obs=5,nobs=80) 1;", "Inconsistent number of observations."),
    ("bvar_density(datafile=bv3,first_obs=5,bvar_prior_omega=0,bvar_prior_lambda=0,bvar_prior_mu=0,bvar_prior_flat) 1;",
     "product: nonconformant arguments (op1 is 4x4, op2 is 4x3)"),
    ("bvar_density(datafile=bv3,first_obs=8,bvar_prior_flat,bvar_prior_omega=0) 1;", "Too few degrees of freedom"),
    ("bvar_forecast(datafile=bv3,first_obs=8,bvar_prior_train=5,forecast=2,bvar_replic=2) 1;", "sims_no_shock_sort(_,_,0): subscripts must be"),
    ("bvar_density(datafile=bv3,first_obs=9) 1;\nbvar_irf(1,'triangular');", "Unknown identification option"),
    ("bvar_density(datafile=nofile,first_obs=9) 1;", "Can't find datafile: nofile.{m,mat,xls,xlsx,csv}")])
def test_errors(lines, message, tmp_path):
    import pydyn
    with pytest.raises(pydyn.results.ResultsError) as e:
        run("b_err", tmp_path, HEAD + lines, nograph=True)
    assert message in str(e.value)


def test_one_dummy_block(tmp_path, monkeypatch):
    import pydyn
    from pydyn import results_bvar
    text = "var aa;\nvarobs aa;\nbvar_density(datafile=bv3,first_obs=5,bvar_prior_omega=0,bvar_prior_train=3) 1;\n"
    with pytest.raises(pydyn.results.ResultsError, match="dimy"):
        run("b_dim", tmp_path, text)
    monkeypatch.setattr(results_bvar, "AS_DYNARE", set())
    (tmp_path / "x").mkdir()
    res = run("b_dim", tmp_path / "x", text)
    assert np.isfinite(float(res.oo_["bvar"]["log_marginal_data_density"]))


def test_corrected_behaviours(tmp_path, monkeypatch):
    """The default mode with an empty AS_DYNARE; replicate_dynare_bugs keeps Dynare's behaviour."""
    from pydyn import results_bvar
    monkeypatch.setattr(results_bvar, "AS_DYNARE", set())
    dirs = [tmp_path / k for k in ("exp", "rep", "one", "pre", "first")]
    for d in dirs:
        d.mkdir()
    a, b = run("b_exp", dirs[0]), run("b_exp", dirs[1], replicate_dynare_bugs=True)
    assert "explosive (12.5 percent)" in a.printed and "explosive (0.125 percent)" in b.printed
    sims = loadmat(dirs[0] / "b_exp" / "bvar_forecast" / "simulations.mat")["sims_no_shock"]
    old = loadmat(dirs[1] / "b_exp" / "bvar_forecast" / "simulations.mat")["sims_no_shock"]
    assert sims.shape[2] == 80 and old.shape[2] == 81
    irfs = loadmat(dirs[0] / "b_exp" / "bvar_irf" / "simulations.mat")["sampled_irfs"][..., 0]
    assert irfs[1, 0, 0] == 0 and irfs[0, 1, 0] != 0                     # shock 2 leaves variable 1 alone on impact
    mean = a.oo_["bvar"]["irf"]["Mean"]
    assert float(np.ravel(mean["aa"]["bb"])[0]) == 0 and float(np.ravel(mean["bb"]["aa"])[0]) != 0      # <variable>.<shock>
    assert np.size(run("b_one", dirs[2]).oo_["bvar"]["forecast"]["with_shocks"]["Mean"]["aa"]) == 1
    assert float(run("b_pre", dirs[3]).oo_["bvar"]["forecast"]["rmse"]["aa"]) < 1                          # 4.27 against the series in levels
    run("b_fst", dirs[4], HEAD + "bvar_density(datafile=bv3,presample=6) 1;\n")


def test_python_calls(tmp_path):
    """The commands as methods of the session."""
    res = run("b_uni", tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        res.bvar_forecast(2, forecast=3, bvar_replic=20)
        res.bvar_irf(1, "SquareRoot")
        res.bvar_density(1)
    assert np.shape(res.oo_["bvar"]["forecast"]["no_shock"]["Mean"]["aa"]) == (3, 1)


def test_toolbox_outputs(tmp_path):
    v = run("b_mat", tmp_path).I.base.vars
    assert float(v["ny"]) == 3 and float(v["nx"]) == 1 and np.shape(v["f"]["initval"]) == (2, 3) and np.shape(v["f"]["realized_val"]) == (13, 3)
    assert float(v["p"]["df"]) > float(v["q"]["df"]) and np.shape(v["p"]["PhiHat"]) == (7, 3) and np.shape(v["f"]["xdata"]) == (3, 1)


def test_arguments_in_the_source():
    from pydyn.preprocessor import bvar_arguments
    text = ("// bvar_density 9;\nbvar_density(datafile = d, nobs=[3:4], bvar_prior_flat)\n 8;\nverbatim;\nbvar_density 7;\nend;\n"
            "bvar_forecast 2; bvar_irf ( 3 , 'SquareRoot' ) ;\nx = 'bvar_irf(1,''a'');';")
    assert bvar_arguments(text) == [["bvar_density", 8], ["bvar_forecast", 2], ["bvar_irf", 3, "SquareRoot"]]


def test_sqrtm_is_octaves():
    from pydyn import reflapack
    if not reflapack.available():
        pytest.skip("reference LAPACK not available")
    got = reflapack.sqrtm([[2, .3, .1], [.3, 1, .2], [.1, .2, 3]]).ravel(order="F")
    assert list(got) == [1.4084482489687868, 0.12422727432577678, 0.029001970456226045, 0.12422727432577681, 0.98962303838393439,
                         0.072206829409239753, 0.029001970456225989, 0.072206829409239587, 1.7303020139548819]          # Octave 8.4


if __name__ == "__main__":
    arrays, figs = {}, {}
    for c in CASES:
        for k, (shape, v) in collect(Path(sys.argv[1]) / c / "oo.mat", Path(sys.argv[1]) / c / "files").items():
            arrays[f"{c}|{k}|shape"], arrays[f"{c}|{k}|values"] = shape, v
        figs[c] = reference_figures(Path(sys.argv[1]) / c / "gsa_fig.mat")
    np.savez_compressed(DATA / "expected.npz", figures=np.frombuffer(json.dumps(figs).encode(), np.uint8), **arrays)
