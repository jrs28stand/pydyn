# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Pass rf4: ``pruned_SS.pruned_state_space_system`` (orders 1 to 3) and the mex-file ``local_state_space_iteration_3`` against
Dynare 7.2 run under Octave 8.4 (reference/pss_sch.mod -> reference/pss_sch.mat, Schorfheide (2000) model)."""
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn

REF = Path(__file__).resolve().parent.parent / "reference"
pytestmark = pytest.mark.usefixtures("dynare_order3_autocovariances")   # Dynare's order-3 Var_yi (tests/conftest.py)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("pss")
    shutil.copy(REF / "pss_sch.mod", d / "pss_sch.mod")
    return pydyn.dynare(d / "pss_sch.mod")


@pytest.fixture(scope="module")
def ref():
    return loadmat(REF / "pss_sch.mat", squeeze_me=True, struct_as_record=False)


def _arr(x):
    return np.asarray(x, float)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_pruned_state_space_system(run, ref, order):
    r = getattr(ref["pss%d" % order], "__dict__")
    got = run.I.base.vars.get("pss%d" % order)
    assert got is not None
    for k in ("A", "B", "C", "D", "c", "d", "Varinov", "Var_y", "Var_yi", "Corr_y", "Corr_yi", "E_y", "indx", "indy"):
        a, b = _arr(got[k]), _arr(r[k])
        np.testing.assert_allclose(np.squeeze(a), np.squeeze(b), rtol=1e-8, atol=1e-10, err_msg=f"order {order} {k}")


def test_local_state_space_iteration_3(run, ref):
    for k in ("lsi3", "lat3"):
        got = _arr(run.I.base.vars.get(k))
        np.testing.assert_allclose(got, _arr(ref[k]).reshape(got.shape), rtol=1e-12, atol=1e-13)
