# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""The sensitivity toolbox against Dynare 7.2 under Octave 8.4 (tests/data/gsa): every file under gsa/ and every figure of the cases.

The cases: g_lhs, g_calrel (ilptau=0), g_cal (calibration blocks, load_stab), g_scr2 (threshold mapping, scrambled Sobol points), g_scr3t
(Morris screening), g_ide (identification=1, load_ident_files), g_width (neighborhood_width), g_mcm, g_mct (pprior=0 at a mode file),
g_rmsep (RMSE filtering, load_rmse), g_two (two data sets, kalman_algo=2), g_ll (loglinear), g_opt (missing data, prefilter), g_trd (observation
trends), g_ml (no priors), g_gluep (GLUE file, gsa.run from MATLAB lines), g_loadt (load_stab with redform), g_post (posterior sample),
g_pri (prior command, estimation, gsa.run and gsa.smirnov_test with the calibration blocks)."""
import contextlib
import gzip
import io
import json
import shutil
import warnings

import numpy as np
import pytest

import pydyn
from pydyn import reflapack, replay, results_gsa

from gsa_compare import DATA, mat_files, run_figures

pytestmark = pytest.mark.filterwarnings("ignore")
CASES = ("g_lhs g_calrel g_cal g_scr2 g_scr3t g_ide g_width g_mcm g_rmsep g_two g_ll g_opt g_trd g_ml g_gluep g_loadt g_mct g_post g_pri").split()


def run(name, tmp_path, text=None, **kw):
    for f in DATA.iterdir():
        if f.suffix in (".inc", ".m"):
            shutil.copy(f, tmp_path)
    mod = tmp_path / f"{name}.mod"
    mod.write_text(text if text is not None else (DATA / f"{name}.mod").read_text())
    kw.setdefault("nograph", False)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pydyn.dynare(mod, **kw)
    res.printed = out.getvalue()
    return res


@pytest.fixture(scope="module")
def expected():
    d = np.load(DATA / "expected.npz")
    return {k: d[k] for k in d.files}


@pytest.fixture(autouse=True)
def no_drawing(monkeypatch):
    """The figures are recorded, not drawn."""
    from pydyn.gfx import Gfx

    def saveas(self, stem, formats=None):
        if self.enabled and self._cur is not None:
            self._cur.saved = str(stem)
        return []
    monkeypatch.setattr(Gfx, "saveas", saveas)


@pytest.mark.parametrize("name", CASES)
def test_against_dynare(name, tmp_path, expected):
    recorded = DATA / f"{name}_replay.txt.gz"
    replayed = contextlib.nullcontext()
    if recorded.exists():
        (tmp_path / "replay.txt").write_bytes(gzip.decompress(recorded.read_bytes()))
        replayed = replay.using(tmp_path / "replay.txt")
    with replayed:
        res = run(name, tmp_path, octave_exact=True, replicate_dynare_bugs=True)
    got = mat_files(tmp_path)
    want = {k[len(name) + 1:-6]: (expected[k], expected[k[:-5] + "values"]) for k in expected if k.startswith(name + "|") and k.endswith("|shape")}
    assert want
    exact = reflapack.available()
    for k, (shape, v) in want.items():
        if k.endswith(".time"):
            continue
        assert k in got, k
        s, w = got[k]
        assert (0 in s and 0 in shape) or np.array_equal(s, shape), (k, s, shape)
        if exact and not k.startswith(f"{name}/identification"):
            np.testing.assert_array_equal(w, v, err_msg=k)
        else:
            np.testing.assert_allclose(w, v, rtol=1e-6, atol=1e-7 * (1 + np.nanmax(np.abs(v), initial=0)), err_msg=k)
    figures = run_figures(res.gfx)
    for f, (titles, numbers, order) in json.loads(bytes(expected["figures"]))[name].items():
        assert f in figures, f
        my_titles, mine, sub = figures[f]
        order = order if sub else range(len(titles))
        assert my_titles == [titles[i] for i in order], f
        for i, panel in zip(order, mine):
            assert len(panel) == len(numbers[i]), f
            if panel:
                np.testing.assert_allclose(panel, numbers[i], rtol=1e-7, atol=1e-7, err_msg=f)


@pytest.mark.parametrize("name, message", [
    ("g_load", "anamendo_tex(1): out of bound 0"), ("g_scr3", "anamendo_tex(1,_): out of bound 0"),
    ("g_wid2", "unable to find file g_wid2/gsa/screen/g_wid2_prior"), ("g_lik", "'r2_MC' undefined"),
    ("g_rmse", "Stochastic singularity detected")])
def test_dynare_stops(name, message, tmp_path):
    with pytest.raises(pydyn.results.ResultsError) as e:
        run(name, tmp_path, nograph=True, replicate_dynare_bugs=True)
    assert message in str(e.value)


def test_singular_model_stops_in_both_modes(tmp_path):
    with pytest.raises(pydyn.results.ResultsError, match="Stochastic singularity detected"):
        run("g_rmse", tmp_path, nograph=True)


def test_corrected_behaviours(tmp_path):
    """The default mode runs where Dynare stops, and gets the fit at the mode right; replicate_dynare_bugs keeps Dynare's behaviour."""
    for name in ("g_lik", "g_scr3", "g_wid2", "g_load"):
        d = tmp_path / name
        d.mkdir()
        run(name, d)
    d = tmp_path / "ml"
    d.mkdir()
    run("g_mcm", d)
    got = mat_files(d)
    at, lo = got["g_mcm/gsa/g_mcm_mc.mat|rmse_mode"][1], got["g_mcm/gsa/g_mcm_mc.mat|rmse_MC"][1]
    assert at.max() < 1.05 and at.min() > 0.3 and lo.min() > 0.3               # Dynare's numbers at the mode: 1.51, 1.01, 1.18


@pytest.mark.parametrize("name", ["g_dif", "g_red", "g_het"])
def test_other_filters(name, tmp_path):
    """diffuse_filter, smoother_redux and heteroskedastic_filter (the smoothers themselves have their own tests)."""
    res = run(name, tmp_path, nograph=True)
    d = mat_files(tmp_path)
    r2 = d[f"{name}/gsa/{name}_prior.mat|r2_MC"][1]
    assert np.isfinite(r2).all() and (r2 < 1).all()
    assert "RMSE" in res.printed


SHORT = '@#include "gnk.inc"\n'


@pytest.mark.parametrize("lines, message", [
    ("sensitivity(nodisplay,Nsam=20,redform=1,namendo=(y),namexo=(ea));", "SS"),
    ("sensitivity(nodisplay,Nsam=20,rmse=1);", "Sensitivity anaysis error"),
    ("sensitivity(nodisplay,Nsam=20,datafile=gnk_data,nobs=[40:42],rmse=1);", "recursive"),
    ("sensitivity(nodisplay,Nsam=20,ppost=1,stab=0,datafile=gnk_data,rmse=1);", "posterior sample"),
    ("sensitivity(nodisplay,Nsam=20,pprior=0);", "unable to find file"),
    ("options_gsa.namendo_tex={'y'};\ngsa.run(M_,oo_,options_,bayestopt_,estim_params_,options_gsa);", "namendo_tex"),
])
def test_errors(lines, message, tmp_path):
    with pytest.raises(Exception) as e:
        run("g_err", tmp_path, SHORT + lines, nograph=True)
    assert message in str(e.value), str(e.value)


def test_unknown_field(tmp_path):
    res = run("g_fld", tmp_path, SHORT + "options_gsa.Nsam=20; options_gsa.nosuchfield=2;\n"
              "gsa.run(M_,oo_,options_,bayestopt_,estim_params_,options_gsa);", nograph=True)
    assert any("nosuchfield has no effect" in w for w in res.warnings)


def test_nothing_of_the_session_changes(tmp_path):
    """gsa.run works on copies: M_, oo_ and options_ keep their values."""
    res = run("g_ses", tmp_path, SHORT + "oo_.mine=3; p0=M_.params;\nsensitivity(nodisplay,Nsam=20,datafile=gnk_data,nobs=50,prior_range=0,rmse=1);\n"
              "same=isequal(p0,M_.params); a=options_.prior_mc; order=options_.order; mc=options_.mode_compute;", nograph=True)
    v = res.I.base.vars
    assert bool(np.ravel(v["same"])[0]) and float(np.ravel(v["order"])[0]) == 2 and float(np.ravel(v["mc"])[0]) != 0


def test_figures_are_written(tmp_path, monkeypatch):
    """The files with matplotlib: every recorded figure in the formats asked for, the legend with a colour per series."""
    pytest.importorskip("matplotlib")
    monkeypatch.undo()
    text = (DATA / "g_calrel.mod").read_text().replace("nodisplay", "nodisplay,graph_format=(pdf)")
    run("g_calrel", tmp_path, text)
    made = {p.name for p in (tmp_path / "g_calrel" / "gsa").glob("*.pdf")}
    assert len(made) == 3 and "g_calrel_prior_irf_restrictions.pdf" in made


def test_nograph_draws_nothing(tmp_path):
    """nograph, of the command or of the run: no figure, no file, no call kept (Dynare draws the screening figures and those of
    threshold_redform in spite of it)."""
    for k, (lines, kw) in enumerate([
            ("sensitivity(nodisplay,morris=1,morris_nliv=8,morris_ntra=5,namendo=(y,r),namexo=(ea,er),namlagendo=(r));", {"nograph": True}),
            ("sensitivity(nograph,morris=1,morris_nliv=8,morris_ntra=5,namendo=(y,r),namexo=(ea,er),namlagendo=(r));", {}),
            ("sensitivity(nograph,Nsam=60,redform=1,namendo=(y),namexo=(ea),threshold_redform=[0.05 inf]);", {}),
            ("sensitivity(nograph,identification=1,morris_nliv=4,morris_ntra=6,ar=1);", {})]):
        (tmp_path / str(k)).mkdir()
        res = run("g_err", tmp_path / str(k), SHORT + lines, **kw)
        assert res.gfx.figures == [] and res.gfx.written == [], lines
        assert not list((tmp_path / str(k)).rglob("*.eps"))


def test_first_obs_without_data(tmp_path):
    """Without datafile and without an estimation, Dynare reads no data: first_obs runs (checked under Octave: the sample of
    prior.mat is the same), and the options of the likelihood are said to have no effect."""
    got = {}
    for k, extra in (("a", ""), ("b", ",first_obs=4,presample=2,kalman_algo=2")):
        (tmp_path / k).mkdir()
        res = run("g_err", tmp_path / k, SHORT + f"sensitivity(nodisplay,Nsam=10{extra});", nograph=True)
        got[k] = mat_files(tmp_path / k)["g_err/gsa/g_err_prior.mat|lpmat"][1]
    np.testing.assert_array_equal(got["a"], got["b"])
    assert any("presample, kalman_algo: no effect here" in w or "first_obs, presample, kalman_algo: no effect here" in w
               for w in res.warnings), res.warnings


def test_missing_mode_file_stops(tmp_path):
    """check_mode_file.m stops in dynare_estimation_init (Octave: "load: unable to find file nofile") though no mode is used."""
    with pytest.raises(pydyn.results.ResultsError, match="nofile"):
        run("g_err", tmp_path, SHORT + "sensitivity(nodisplay,Nsam=10,mode_file=nofile);", nograph=True)


@pytest.mark.parametrize("options, said", [
    ("Nsam=10,pfilt_rmse=0.2,istart_rmse=3", "pfilt_rmse, istart_rmse: no effect here (read only with rmse=1)"),
    ("Nsam=10,namendo=(y),morris_ntra=3,ar=2", "namendo: no effect here (read only with redform=1)"),
    ("Nsam=10,namendo=(y),morris_ntra=3,ar=2", "morris_ntra: no effect here (read only with morris=1)"),
    ("Nsam=10,namendo=(y),morris_ntra=3,ar=2", "ar: no effect here (read only with identification=1)"),
    ("morris=1,morris_nliv=4,morris_ntra=3,Nsam=10,load_rmse=1", "load_rmse: no effect here (morris=1 resets it)"),
    ("identification=1,morris_nliv=4,morris_ntra=3,pprior=0,pvalue_ks=0.5",
     "pprior, pvalue_ks: no effect here (identification=1 runs the Morris screening (morris=1), which resets it)"),
])
def test_unused_options_are_said(options, said, tmp_path):
    res = run("g_err", tmp_path, SHORT + f"sensitivity(nodisplay,{options});", nograph=True)
    assert "sensitivity: " + said in res.warnings, res.warnings


def test_used_options_are_not_said(tmp_path):
    res = run("g_err", tmp_path, SHORT + "sensitivity(nodisplay,Nsam=20,prior_range=0,datafile=gnk_data,nobs=40,rmse=1,pfilt_rmse=0.2,"
              "kalman_algo=2,presample=2,load_stab=0,lik_only=0);", nograph=True)
    assert not any("no effect" in w for w in res.warnings), res.warnings
