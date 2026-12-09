"""InterpretedCodeWarning: a steady-state file or helper that runs through the MATLAB interpreter (not translated) says so once,
with the reason and the Python route (README, "Steady states in Python"); translated code and Python replacements stay silent."""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn
from pydyn import matlab

SRC = Path("/home/claude/dl/src72")
pytestmark = pytest.mark.skipif(not SRC.is_dir(), reason="Dynare sources not available")


def test_steady_state_file_reading_options_warns(tmp_path):
    d = tmp_path / "op"
    d.mkdir()
    for f in ("nk_ramsey_steady_file.mod", "nk_ramsey_steady_file_steadystate.m"):
        shutil.copy(SRC / "examples/optimal_policy" / f, d / f)
    with pytest.warns(pydyn.InterpretedCodeWarning, match=r"nk_ramsey_steady_file_steadystate\.m.*options_.*steady_state_fn"):
        pydyn.dynare(d / "nk_ramsey_steady_file.mod")


def test_helper_calling_csolve_warns():
    f = next(SRC.glob("tests/optimal_policy/Ramsey/find_c.m"))
    h = matlab.MatlabFunction(f)
    h._prepare()
    assert h.mode == "interpreted" and "csolve" in h.why_interpreted
    with pytest.warns(pydyn.InterpretedCodeWarning, match=r"find_c\.m.*csolve.*functions=\{'find_c': fn\}"):
        matlab._warn_interpreted(h.path, h.why_interpreted, h._python_route())


@pytest.mark.parametrize("rel", ["tests/steady_state/fs2000_ssfile_aux.m",
                                 "tests/conditional_variance_decomposition/example3_steady_state_helper.m"])
def test_translated_helpers_are_silent(rel):
    with warnings.catch_warnings():
        warnings.simplefilter("error", pydyn.InterpretedCodeWarning)
        h = matlab.MatlabFunction(SRC / rel)
        h._prepare()
    assert h.mode == "compiled"


def _example3(tmp_path):
    d = tmp_path / "e3"
    d.mkdir(parents=True)
    for f in ("example3.mod", "example3_steady_state_helper.m"):
        shutil.copy(SRC / "tests/conditional_variance_decomposition" / f, d / f)
    return d / "example3.mod"


def test_block_with_helper_warns_and_python_route_is_silent(tmp_path):
    mod = _example3(tmp_path)
    with pytest.warns(pydyn.InterpretedCodeWarning, match="steady_state_model block is evaluated line by line"):
        r1 = pydyn.dynare(mod)
    ys1 = np.asarray(r1.oo_["steady_state"], float).ravel()

    from scipy.optimize import brentq

    def helper(alpha, beta, delta, psi, theta):           # the same equation in labour h as the .m helper
        ky = ((1 / beta - (1 - delta)) / alpha) ** (1 / (alpha - 1))
        f = lambda h: 1 - (((ky * h) ** (alpha - 1)) * h ** (1 - alpha)
                           - ((1 - alpha) * ky ** alpha) / (theta * h ** psi) / (ky * h) + (1 - delta))
        return brentq(f, 1e-6, 10.0, xtol=1e-14)

    with warnings.catch_warnings():
        warnings.simplefilter("error", pydyn.InterpretedCodeWarning)
        r2 = pydyn.dynare(_example3(tmp_path / "b"), functions={"example3_steady_state_helper": helper})
    ys2 = np.asarray(r2.oo_["steady_state"], float).ravel()
    np.testing.assert_allclose(ys2, ys1, rtol=1e-8)
