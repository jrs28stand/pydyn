"""Dynare's unit-test file burnside_3_order_PertParamsDerivs.mod: set_prior and
identification.get_perturbation_params_derivs called from the MATLAB lines of a
.mod file.  The file asserts its own tolerances against Dynare's symbolic
(analytic_derivation_mode=-1 ...) derivatives, so running it to the end is the
test."""
import os
import shutil

import pytest

import pydyn

SRC = "/home/claude/dl/src72/tests/analytic_derivatives"
NAME = "burnside_3_order_PertParamsDerivs"


@pytest.mark.skipif(not os.path.exists(os.path.join(SRC, NAME + ".mod")), reason="no Dynare source")
def test_burnside_unit_test(tmp_path):
    shutil.copy(os.path.join(SRC, NAME + ".mod"), tmp_path)
    pydyn.dynare(str(tmp_path / (NAME + ".mod")))
