"""Dynare rejects a parameter vector after the steady-state computation only when that computation made a parameter NaN
(``evaluate_steady_state_file.m``, info 24). A parameter that is NaN from the start and unused (Smets-Wouters 2007's ``ccs`` and
``cinvs``) is no error; pydyn used to reject any NaN or Inf parameter."""
import shutil
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import pydyn
from pydyn.estimation import steady_state_introduced_nan

REF = Path(__file__).resolve().parent.parent / "reference" / "oo"
M = SimpleNamespace(_ip={})


def test_introduced_nan_rule():
    nan = np.nan
    assert not steady_state_introduced_nan(M, [1.0, nan], [1.0, nan])           # NaN from the start, unchanged
    assert not steady_state_introduced_nan(M, [1.0, nan, 2.0], [1.5, nan, 2.0])  # updated, the old NaN stays NaN
    assert not steady_state_introduced_nan(M, [1.0, nan], [1.0, 3.0])            # a NaN filled in
    assert steady_state_introduced_nan(M, [1.0, 2.0], [1.0, nan])                # a new NaN
    assert not steady_state_introduced_nan(M, [1.0, 2.0], [1.0, 2.0 + 1e-13])    # below Dynare's 1e-12: not an update
    m = SimpleNamespace(_ip={"dsge_prior_weight": 1})
    assert not steady_state_introduced_nan(m, [1.0, np.inf], [1.5, np.inf])       # dsge_var=Inf


def _run(tmp_path, extra):
    d = tmp_path / ("nan" if extra else "base")
    d.mkdir()
    for f in ("est_birf2_mode.mat", "fsdat_simul.m"):
        shutil.copy(REF / f, d / f)
    text = (REF / "est_birf2.mod").read_text()
    if extra:
        text = text.replace("parameters ", "parameters unused_nan ", 1)     # declared, never given a value: NaN
    (d / "est_birf2.mod").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pydyn.dynare(d / "est_birf2.mod")


def test_estimation_with_an_unused_nan_parameter(tmp_path):
    a, b = _run(tmp_path, False), _run(tmp_path, True)
    assert np.isnan(np.asarray(b.M_["params"], float)).any()
    for k in ("LaplaceApproximation", "ModifiedHarmonicMean"):
        assert a.oo_["MarginalDensity"][k] == b.oo_["MarginalDensity"][k]
