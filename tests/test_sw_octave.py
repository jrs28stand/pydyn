"""Smets-Wouters (Dynare's tests/estimation/pct/SW_2007_fmincon_parallel.mod, ``-DParallel=false``: fmincon, mode_compute=1) and
fs2000's calib_smoother in Octave mode against Dynare 7.2 under Octave 8.4, bit for bit (15 Dec 2026).

SW: 58 iterations of Octave's sqp, the mode, the Hessian-based variance, the log posterior, the Laplace approximation, the decision
rules and the smoother at the mode.  The causes of the former differences (mode 5.8e-4 off): __qp__.cc forms ``pz`` as
``(-rHinv * Zt) * g`` (pydyn had ``-(rHinv * (Zt * g))``), the stationary smoother ran on numpy's BLAS in declaration order
(now Dynare's statements with Octave's operators in decision-rule order, the smoother's Lyapunov equation too), dr.gx took its
mixed rows from ghx (Dynare: the QZ block), and dr.eigval mapped the huge QZ eigenvalues to Inf.  The references are Octave's
numbers (tests/data/sw_octave/*.npz, from accept_save.m / save of oo_).
"""
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import pydyn

pytestmark = pytest.mark.octave_exact
DATA = Path(__file__).resolve().parent / "data" / "sw_octave"


def _fields(oo, ref, prefixes):
    for k in ref.files:
        if k.split(".")[0] in prefixes:
            fld, name = k.split(".", 1)
            yield k, np.asarray(oo[fld][name], float).reshape(ref[k].shape), ref[k]


def test_fs2000_calib_smoother_is_octaves(tmp_path):
    for f in ("fs2000_calib_smoother.mod", "fs2000.inc", "fsdat_simul.m"):
        shutil.copy(DATA / f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        oo = pydyn.dynare(tmp_path / "fs2000_calib_smoother.mod").oo_
    ref = np.load(DATA / "fs2000_calib_smoother_octave.npz")
    n = 0
    for k, got, want in _fields(oo, ref, ("SmoothedVariables", "UpdatedVariables", "FilteredVariables", "SmoothedShocks")):
        assert np.array_equal(got, want), k
        n += 1
    assert n == 47
    su = np.asarray(oo["Smoother"]["State_uncertainty"], float)
    assert np.array_equal(su[..., 0], ref["State_uncertainty_first"]) and np.array_equal(su[..., -1], ref["State_uncertainty_last"])


def test_smets_wouters_fmincon_is_octaves(tmp_path):
    for f in ("SW_2007_fmincon_parallel.mod", "usmodel_data.mat"):
        shutil.copy(DATA / f, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        oo = pydyn.dynare(tmp_path / "SW_2007_fmincon_parallel.mod", "-DParallel=false").oo_
    ref = np.load(DATA / "sw_octave.npz")
    o = oo["posterior"]["optimization"]
    assert np.array_equal(np.ravel(o["mode"]), np.ravel(ref["mode"]))
    assert np.array_equal(np.asarray(o["Variance"], float), ref["Variance"])
    assert float(np.ravel(o["log_density"])[0]) == float(ref["log_density"]) == -1484.2789089663956
    assert float(np.ravel(oo["MarginalDensity"]["LaplaceApproximation"])[0]) == float(ref["laplace"])
    assert np.array_equal(np.asarray(oo["dr"]["ghx"], float), ref["ghx"]) and np.array_equal(np.asarray(oo["dr"]["gx"], float), ref["gx"])
    n = 0
    for k, got, want in _fields(oo, ref, ("SmoothedVariables", "SmoothedShocks", "UpdatedVariables")):
        assert np.array_equal(got, want), k
        n += 1
    assert n == 87
