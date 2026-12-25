"""The bugs ruled on 25 December in the sensitivity analysis (group A) and the Bayesian VARs (group D): both branches, the corrected one
against an independent value."""
import contextlib
import io
import shutil
import warnings

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import dynare_bugs as DB
from test_bvar import DATA as BVAR_DATA, run as run_bvar
from test_gsa import DATA, mat_files, run as run_gsa


def reached(tmp_path, runner, name, text=None, replicate=False, **kw):
    """The run, with ``.bugs``: the ids its DynareBugWarnings name."""
    tmp_path.mkdir(exist_ok=True)
    for f in (DATA if runner is run_gsa else BVAR_DATA).iterdir():
        if f.suffix in (".inc", ".m", ".csv", ".xlsx"):
            shutil.copy(f, tmp_path)
    mod = tmp_path / f"{name}.mod"
    mod.write_text(text if text is not None else ((DATA if runner is run_gsa else BVAR_DATA) / f"{name}.mod").read_text())
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = pydyn.dynare(mod, **{"nograph": False, "replicate_dynare_bugs": replicate, **kw})
    res.printed = out.getvalue()
    res.bugs = {b.id for b in DB.BUGS.values() for x in w
                if issubclass(x.category, pydyn.DynareBugWarning) and f"#{b.anchor}." in str(x.message)}
    return res


@pytest.fixture(autouse=True)
def no_drawing(monkeypatch):
    from pydyn.gfx import Gfx

    def saveas(self, stem, formats=None):
        if self.enabled and self._cur is not None:
            self._cur.saved = str(stem)
        return []
    monkeypatch.setattr(Gfx, "saveas", saveas)


def titles(res, stem):
    return [c[1][0] for f in res.gfx.figures if f.saved and str(f.saved).endswith(stem) for c in f.calls if c[0] == "title"]


def test_loglinear_r2_and_single_series(tmp_path):
    """g_ll: one observed series (k, in logs), loglinear."""
    a = reached(tmp_path / "cor", run_gsa, "g_ll")
    b = reached(tmp_path / "dyn", run_gsa, "g_ll", replicate=True)
    for r in (a, b):
        assert {"gsa-loglinear-r2-levels", "gsa-single-series-first-parameter"} <= r.bugs, r.bugs
    # R2 by hand: the updated series of an observed variable are the data, its mean is the log of the steady state of the draw
    # g_ll_data.m: k = 2*exp(x), and loglinear takes the logarithm of the data
    text = (tmp_path / "cor" / "g_ll_data.m").read_text()
    data = np.log(2) + np.array(text[text.index("[") + 1:text.index("]")].split(), float)
    for folder, right in (("cor", True), ("dyn", False)):
        m = loadmat(tmp_path / folder / "g_ll" / "gsa" / "g_ll_prior.mat")
        get = m.__getitem__
        al, de = get("lpmat").T[:2]                       # estimated parameters after the shock's: al, del, rho
        kss = ((1 / 0.96 - 1 + de) / al) ** (1 / (al - 1))
        mean_square = np.array([np.mean((data[1:] - np.log(k)) ** 2) for k in kss])   # from istart_rmse = 2
        by_hand = 1 - np.ravel(get("rmse_MC")) ** 2 / mean_square
        assert np.allclose(np.ravel(get("r2_MC")), by_hand, rtol=1e-6) is right, (np.ravel(get("r2_MC"))[:3], by_hand[:3])
    # the trade-off figure: the parameters that the run prints as affecting a series, not the first one of the list
    shown = a.printed.split("ONE single observed series:")[1].split("\n\n")[0].split()
    assert shown == ["al"]
    assert titles(a, "g_ll_rmse_prior_k_1") == shown and titles(b, "g_ll_rmse_prior_k_1") == ["SE_e"]


def test_screening_tex_names(tmp_path):
    labels = {}
    for rep in (False, True):
        r = reached(tmp_path / str(rep), run_gsa, "g_scr3t", replicate=rep)
        assert "gsa-screening-tex-names" in r.bugs
        labels[rep] = [c[1][2] for f in r.gfx.figures if f.saved and "redform_screen" in str(f.saved) for c in f.calls if c[0] == "text"]
    # the screened parameters are the estimated ones after the five shock parameters, in their order
    assert labels[False][:4] == ["$ {\\beta} $", "$ {\\kappa} $", "$ phipi $", "$ rhoa $"]
    assert labels[True][0].startswith("$ \\sigma_")


def test_second_command_uses_its_own_data(tmp_path):
    first = "sensitivity(nodisplay,Nsam=30,datafile=gnk_data,nobs=60,rmse=1,prior_range=0);\n"
    # the same seed before the second command, so that it draws the same parameters with and without a first one
    second = "set_dynare_seed('default');\nsensitivity(nodisplay,Nsam=30,datafile=gnk_data,nobs=40,first_obs=11,rmse=1,prior_range=0);\n"
    head = '@#include "gnk.inc"\n'
    got = {}
    for name, text, rep in (("alone", head + second, False), ("both", head + first + second, False), ("dyn", head + first + second, True)):
        r = reached(tmp_path / name, run_gsa, "g_d", text, replicate=rep, nograph=True)
        assert ("gsa-first-likelihood-data" in r.bugs) is (name != "alone")
        got[name] = mat_files(tmp_path / name)["g_d/gsa/g_d_prior.mat|logpo2"][1]
    np.testing.assert_allclose(got["both"], got["alone"], rtol=1e-12)
    assert np.all(np.abs(got["dyn"] - got["alone"]) > 1)


@pytest.mark.parametrize("name, bug", [("g_load", "gsa-reduced-form-needs-tex"), ("g_lik", "gsa-likelihood-only-stops"),
                                       ("g_wid2", "gsa-screening-prior-file"), ("g_scr3", "gsa-reduced-form-needs-tex")])
def test_gsa_stops(name, bug, tmp_path):
    assert bug in reached(tmp_path / "cor", run_gsa, name, nograph=True).bugs
    with pytest.raises(pydyn.results.ResultsError):
        reached(tmp_path / "dyn", run_gsa, name, nograph=True, replicate=True)


# ------------------------------------------------------------------ Bayesian VARs
@pytest.mark.parametrize("by_shock", [True, False])
def test_bvar_irfs_are_the_powers_of_the_companion_matrix(by_shock):
    from pydyn import bvar as B
    from pydyn.octave_rng import OctaveRandom
    data = np.cumsum(np.random.default_rng(3).standard_normal((60, 3)) * 0.2, axis=0) * 0.5
    post = B.posterior(data, 3, 50, 2, B.Prior(3, 0.5, 5, 2, 1, 0, 0), 0, True, False)[0]
    sims = B.irf_draws(post, 3, 2, 6, 4, OctaveRandom(5), "Cholesky", by_shock=by_shock)[0]
    S, L, Phi, _ = B._Draws(post, 3, 2, 4, OctaveRandom(5)).all()
    for d in range(4):
        F = np.zeros((6, 6))
        F[:3] = Phi[d, :6].T
        F[3:, :3] = np.eye(3)
        for t in range(6):
            right = (np.linalg.matrix_power(F, t)[:3, :3] @ L[d]).T          # (shock, variable)
            if by_shock:
                np.testing.assert_allclose(sims[d, :, :, t], right, rtol=1e-10, atol=1e-14)
            elif t:
                assert np.abs(sims[d, :, :, t] - right).max() > 1e-3


def test_bvar_bugs_are_reached(tmp_path):
    want = {"b_exp": {"bvar-irf-impact-not-transposed", "bvar-irf-fields-swapped", "bvar-one-draw-too-many", "bvar-explosive-share-percent"},
            "b_one": {"bvar-one-period-forecast", "bvar-one-draw-too-many"}, "b_pre": {"bvar-prefilter-realized-values"}}
    for name, ids in want.items():
        for rep in (False, True):
            r = reached(tmp_path / f"{name}{rep}", run_bvar, name, replicate=rep, nograph=True)
            assert ids <= r.bugs, (name, r.bugs)
    # one period: the mean over the draws that the run saved
    r = reached(tmp_path / "one", run_bvar, "b_one", nograph=True)
    sims = loadmat(tmp_path / "one" / "b_one" / "bvar_forecast" / "simulations.mat")["sims_with_shocks"]
    first = next(iter(r.oo_["bvar"]["forecast"]["with_shocks"]["Mean"].values()))
    assert float(np.ravel(first)[0]) == pytest.approx(sims[0, 0].mean(), rel=1e-12)


def test_bvar_without_first_obs_starts_at_the_first_observation(tmp_path):
    text = "var aa bb cc;\nvarobs aa bb cc;\nbvar_density(datafile=bv3,presample=6{}) 1;\n"
    a = reached(tmp_path / "cor", run_bvar, "b_fst", text.format(""))
    b = reached(tmp_path / "one", run_bvar, "b_fst", text.format(",first_obs=1"))
    assert "bvar-first-obs-needed" in a.bugs and "bvar-first-obs-needed" not in b.bugs
    np.testing.assert_array_equal(np.ravel(a.oo_["bvar"]["log_marginal_data_density"]), np.ravel(b.oo_["bvar"]["log_marginal_data_density"]))
    with pytest.raises(pydyn.results.ResultsError, match="dataset"):
        reached(tmp_path / "dyn", run_bvar, "b_fst", text.format(""), replicate=True)
