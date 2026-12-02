# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Pass rf7, item 3: ``model_inversion`` of a model with leads (a perfect-foresight problem with controlled paths for each
informational period).  reference/rf7/nk2: Dynare's model-inversion/nk-2 (simulate.mod, invert.mod) and the series
``invert.mod`` saves under Dynare 7.2 / Octave 8.4 (``endogenousvariables.mat``, ``exogenousvariables.mat``)."""
import shutil
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import pydyn

REF = Path(__file__).resolve().parent.parent / "reference" / "rf7" / "nk2"


def _data(path):
    m = loadmat(path, squeeze_me=True, struct_as_record=False)
    d = [v for k, v in m.items() if not k.startswith("__")]
    return d


def test_nk2_inversion_matches_octave(tmp_path):
    for f in ("simulate.mod", "invert.mod"):
        shutil.copy(REF / f, tmp_path)
    pydyn.dynare(tmp_path / "simulate.mod")
    pydyn.dynare(tmp_path / "invert.mod")
    for name in ("endogenousvariables", "exogenousvariables"):
        ours = loadmat(tmp_path / f"{name}.mat", squeeze_me=True, struct_as_record=False)
        ref = loadmat(REF / f"{name}.mat", squeeze_me=True, struct_as_record=False)
        keys = [k for k in ref if not k.startswith("__")]
        assert set(keys) <= set(ours)
        for k in keys:
            a, b = ref[k], ours[k]
            if isinstance(a, np.ndarray) and a.dtype.kind == "f":
                np.testing.assert_allclose(b, a, rtol=1e-9, atol=1e-10, err_msg=f"{name}.{k}")
            elif isinstance(a, np.ndarray) and a.dtype.kind in "OU":
                assert [str(x) for x in np.ravel(b)] == [str(x) for x in np.ravel(a)], f"{name}.{k}"
