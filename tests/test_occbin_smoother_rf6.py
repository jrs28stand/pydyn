# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Pass rf6: ``calib_smoother`` of a model with occbin_constraints runs the OccBin smoother (Dynare 7.2 under Octave 8.4,
``occbin.DSGE_smoother``) instead of being refused.  reference/rf6/dynrbc.mod (Dynare's occbin/model_irrcap_twoconstraints/dynrbc.mod,
two constraints; the first iteration of its ``@#for`` simulates 169 periods and smooths them, the second simulates 40 shocks drawn with
``randn('seed',1)``, Octave's old generator) and reference/rf6/dynrbc_octave.mat (what Octave gave)."""
import shutil
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import pydyn
from pydyn.preprocessor import shocks_surprise_flags

REF = Path(__file__).resolve().parent.parent / "reference" / "rf6"


def test_surprise_overwrite_flags_come_from_the_macro_expanded_source():
    src = "shocks(surprise,overwrite);\nvar e;\nperiods 1;\nvalues 1;\nend;\nshocks(surprise);\nend;\nshocks(overwrite);\nend;\n" \
          "// shocks(surprise,overwrite);\nshocks (surprise , overwrite) ;\nend;\n"
    assert shocks_surprise_flags(src) == [True, False, True]


def test_dynrbc_runs_the_occbin_smoother_and_matches_octave(tmp_path):
    for f in ("dynrbc.mod", "dynrbc_common.inc"):
        shutil.copy(REF / f, tmp_path / f)
    r = pydyn.dynare(tmp_path / "dynrbc.mod")
    ref = loadmat(REF / "dynrbc_octave.mat", squeeze_me=True)
    oo = r.oo_
    occ = oo["occbin"]

    def a(x):
        return np.atleast_1d(np.asarray(x, float)).reshape(np.shape(np.squeeze(x)))
    # the last shocks(surprise,overwrite) block replaced the first: 40 shocks, not 169 merged ones
    assert np.size(occ["simul"]["shocks_sequence"]) == 40
    np.testing.assert_allclose(a(occ["simul"]["shocks_sequence"]), ref["shocks_sequence"], rtol=0, atol=0)
    np.testing.assert_allclose(occ["simul"]["piecewise"], ref["simul_piecewise"], rtol=1e-9, atol=1e-11)
    sm, lin = occ["smoother"], occ["linear_smoother"]
    assert float(sm["error_flag"]) == ref["error_flag"] and float(sm["warning_flag"]) == ref["warning_flag"] == 320
    np.testing.assert_allclose(np.ravel(sm["SmoothedShocks"]["erra"]), ref["smoother_erra"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.ravel(sm["SmoothedVariables"]["c"]), ref["smoother_c"], rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(np.ravel(sm["SmoothedVariables"]["k"]), ref["smoother_k"], rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(np.asarray(sm["T0"])[:, :, -1], ref["smoother_T0_last"], rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(np.asarray(sm["aK"])[0], ref["smoother_aK"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.ravel(lin["SmoothedShocks"]["erra"]), ref["linear_erra"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.ravel(lin["SmoothedVariables"]["c"]), ref["linear_c"], rtol=1e-9, atol=1e-11)
    assert bool(oo["Smoother"]["occbin"])


def _nkm(tmp_path, mod):
    for f in ("NKM_common.inc", "NKM_mh_mode_saved.mat", "dataobsfile.mat", mod):
        shutil.copy(REF / f, tmp_path / f)
    return pydyn.dynare(tmp_path / mod)


def _bind(rh):
    return np.array([int(np.any(np.asarray(e["regime"]))) for e in rh.elems])


def test_estimation_with_a_mode_file_runs_the_piecewise_kalman_smoother(tmp_path):
    """NKM_non_restrict_state_space: estimation(mode_file, mode_compute=0, smoother) of a model with an occbin constraint; the data file is
    a MATLAB v7.3 (HDF5) file, which scipy cannot read."""
    ref = loadmat(REF / "nkm_octave.mat", squeeze_me=True)
    oo = _nkm(tmp_path, "NKM_non_restrict_state_space.mod").oo_
    for k in ("epsg", "epsi", "epss"):
        np.testing.assert_allclose(np.ravel(oo["SmoothedShocks"][k]), ref[f"nr_shock_{k}"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(np.ravel(oo["SmoothedVariables"]["inom"]), ref["nr_inom"], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(np.ravel(oo["UpdatedVariables"]["inom"]), ref["nr_upd_inom"], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(np.ravel(oo["occbin"]["linear_smoother"]["SmoothedShocks"]["epsg"]), ref["nr_lin_epsg"], rtol=1e-6, atol=1e-8)
    sm = oo["occbin"]["smoother"]
    assert float(sm["warning_flag"]) == ref["nr_warn"]
    assert len(sm["regime_history"].elems) == ref["nr_rh_len"] and len(sm["realtime_regime_history"].elems) == ref["nr_rt_len"]
    np.testing.assert_array_equal(_bind(sm["regime_history"]), ref["nr_rh_bind"])


def test_inversion_filter_smoother_after_the_piecewise_one(tmp_path):
    """NKM_0_std_shocks: a second estimation with likelihood and smoother inversion filters; its smoothed shocks replace the first's, the
    updated variables are NaN, and only oo_.occbin.smoother.regime_history is replaced (120 entries against the 121 of the real-time one)."""
    ref = loadmat(REF / "nkm_octave.mat", squeeze_me=True)
    oo = _nkm(tmp_path, "NKM_0_std_shocks.mod").oo_
    for k in ("epsg", "epsi", "epss"):
        np.testing.assert_allclose(np.ravel(oo["SmoothedShocks"][k]), ref[f"std_shock_{k}"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(np.ravel(oo["SmoothedVariables"]["inom"]), ref["std_inom"], rtol=1e-9, atol=1e-10)
    assert np.all(np.isnan(np.ravel(oo["UpdatedVariables"]["inom"])))
    sm = oo["occbin"]["smoother"]
    assert len(sm["regime_history"].elems) == ref["std_rh_len"] == 120 and len(sm["realtime_regime_history"].elems) == ref["std_rt_len"] == 121
    np.testing.assert_array_equal(_bind(sm["regime_history"]), ref["std_rh_bind"])
    assert "Init_State_Vector" not in oo["Smoother"]


def test_mat73_reader_matches_octave():
    from pydyn.mat73 import read_mat73, loadmat_any
    d = read_mat73(REF / "dataobsfile.mat")
    ln = [np.array(x.split(), float) for x in (REF / "dataobsfile_octave.txt").read_text().splitlines()]
    for a, k in zip(ln, ("inom", "inom0", "pi", "yg")):
        assert d[k].shape == (120, 1)
        np.testing.assert_array_equal(d[k].ravel(), a)                      # bit for bit, as Octave's load gives them
    assert set(loadmat_any(REF / "dataobsfile.mat", squeeze_me=True)) == {"inom", "inom0", "pi", "yg"}
    assert loadmat_any(REF / "NKM_mh_mode_saved.mat")["xparam1"].shape[0] == 9      # a v5 file still goes through scipy


def test_calib_smoother_with_inversion_filter_and_smoother_redux_matches_octave(tmp_path):
    """NKM_calib_smoother (evaluate_smoother.m): the linear smoother under smoother_redux has alphahat0 zero for the static variables and
    a dense full-state period-0 uncertainty; the inversion filter does not replace regime_history (it keeps the first call's 111
    entries) and sets error_flag."""
    ref = loadmat(REF / "nkm_calib_octave.mat", squeeze_me=True)
    for f in ("NKM_common.inc", "NKM_mh_mode_saved.mat", "dataobsfile.mat", "NKM_calib_smoother.mod"):
        shutil.copy(REF / f, tmp_path / f)
    oo = pydyn.dynare(tmp_path / "NKM_calib_smoother.mod").oo_
    lin = oo["occbin"]["linear_smoother"]
    np.testing.assert_allclose(np.ravel(lin["alphahat0"]), ref["lin_alphahat0"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.asarray(lin["state_uncertainty0"]), ref["lin_V0"], rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(np.ravel(oo["SmoothedVariables"]["inom"]), ref["sm_inom"], rtol=1e-9, atol=1e-10)
    sm = oo["occbin"]["smoother"]
    assert len(sm["regime_history"].elems) == ref["rh_len"] == 111
    assert float(sm["error_flag"]) == ref["err"]
