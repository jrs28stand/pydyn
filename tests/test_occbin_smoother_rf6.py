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
    np.testing.assert_allclose(np.asarray(sm["aK"]), ref["smoother_aK"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.ravel(lin["SmoothedShocks"]["erra"]), ref["linear_erra"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.ravel(lin["SmoothedVariables"]["c"]), ref["linear_c"], rtol=1e-9, atol=1e-11)
    assert bool(oo["Smoother"]["occbin"])
