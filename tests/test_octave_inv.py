"""Octave 8.4's ``inv`` on matrices with NaN / Inf entries and on singular ones (``Matrix::inverse``: type probe, ``dtrtri``,
Cholesky, ``dgetrf`` / ``dgetri``, an Inf matrix where rcond is 0, the warning ``matrix singular to machine precision``), bit for bit.
The 204 cases (33 hand-made ones, random ones with NaN / Inf in triangular, symmetric and full matrices, finite near-singular ones)
and Octave's results and ``lastwarn`` are in ``tests/data/octave_inv`` (scripts: ``inv_cases*.m``)."""
import warnings
from pathlib import Path

import numpy as np
import pytest

from pydyn import matlab as M
from pydyn import reflapack

FX = np.load(Path(__file__).parent / "data" / "octave_inv" / "fixtures.npz")

pytestmark = pytest.mark.skipif(not reflapack.available(), reason="reference LAPACK not available")


def _same(y, X):
    return y.shape == X.shape and np.array_equal(np.isnan(y), np.isnan(X)) and np.array_equal(y[~np.isnan(y)], X[~np.isnan(X)])


def test_inv_results_and_warnings_equal_octaves():
    bad = []
    with reflapack.octave_exact():
        for k in range(int(FX["n"])):
            A, X, W = FX[f"A{k}"], FX[f"X{k}"], str(FX[f"W{k}"])
            with warnings.catch_warnings(record=True) as ws, np.errstate(all="ignore"):
                warnings.simplefilter("always")
                y = reflapack.inv(A)
            w = str(ws[0].message) if ws else ""
            if not (_same(np.atleast_2d(y), X) and w == W):
                bad.append((k, w, W))
    assert not bad


def test_inv_builtin_of_a_mod_file_uses_it_in_octave_mode():
    with reflapack.octave_exact(), warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        v = M.run("r = inv ([1 Inf; 2 3]);", {})["r"]
    assert np.all(np.isinf(np.asarray(v))) and any("singular" in str(w.message) for w in ws)
