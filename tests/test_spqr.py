"""Octave's sparse ``A \\ b`` for rectangular and singular sparse matrices (``dmsolve``: SuiteSparseQR + UMFPACK) and the R of a
sparse ``qr``, against Octave 8.4 runs (tests/data/spqr/octave: the scripts that made the fixtures), bit for bit."""
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from pydyn import reflapack

FX = np.load(Path(__file__).parent / "data" / "spqr" / "fixtures.npz")

pytestmark = pytest.mark.skipif(not reflapack.spqr_available(), reason="libspqr / libcholmod / libcxsparse not available")


def mat(k):
    return sparse.csc_matrix((FX[k + "_d"], FX[k + "_ix"], FX[k + "_ip"]), shape=tuple(FX[k + "_shape"]))


@pytest.mark.parametrize("i", range(int(FX["n_rnd"])))
def test_dmsolve_is_octaves_backslash_bit_for_bit(i):
    A, b, x = mat(f"rnd{i}"), FX[f"rnd{i}_b"], FX[f"rnd{i}_x"]
    assert np.array_equal(reflapack.sparse_dmsolve(A, b), x)


@pytest.mark.parametrize("i", range(int(FX["n_rnd"])))
def test_sparse_mldivide_routes_rectangular_and_singular_systems(i):
    A, b, x = mat(f"rnd{i}"), FX[f"rnd{i}_b"], FX[f"rnd{i}_x"]
    if A.shape[0] != A.shape[1] or i >= 16:          # the rectangular ones and the singular squares (16 to 22)
        assert np.array_equal(reflapack.sparse_mldivide(A, b), x)


@pytest.mark.parametrize("i", range(int(FX["n_qr"])))
def test_sparse_qr_r_is_octaves(i):
    assert np.array_equal(reflapack.sparse_qr_r(mat(f"qr{i}")), FX[f"qr{i}_r"])


@pytest.mark.parametrize("i", range(int(FX["n_ram"])))
def test_ramsey_multipliers_are_octaves(i):
    """The 11 x 10 sparse tall system of ramsey_ex_aux's dyn_ramsey_static (``mult = -A\\y``): 2 ulp off with LAPACK's gelsy."""
    from pydyn.optimal_policy import _mldivide
    A, y, m = mat(f"ram{i}"), FX[f"ram{i}_y"], FX[f"ram{i}_mult"]
    assert np.array_equal(reflapack.sparse_mldivide(-A, y), m)
    if reflapack.exact():
        assert np.array_equal(_mldivide(-A.toarray(), y), m)


def test_nonfinite_input_gives_nan():
    A = sparse.csc_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    assert np.all(np.isnan(reflapack.sparse_dmsolve(A, np.array([np.nan, 1.0, 2.0]))))
