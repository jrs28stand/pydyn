"""Simulated moments in Octave mode: bit-identical to disp_moments.m under Octave 8.4 (mean.m, var.m/std.m, ``y'*y`` through dsyrk,
``.^3``/``.^4``, the autocorrelation quotient).  The reference (tests/data/sim_moments_octave/ref.m, run once with octave-cli) is
stored as ref.txt; the HP, one-sided HP and band-pass filters, the measurement-error draw and the variance decomposition's
shock inversion are not part of this comparison (see README, "Two arithmetic modes")."""
from pathlib import Path

import numpy as np
import pytest

from pydyn import moments, reflapack

D = Path(__file__).resolve().parent / "data" / "sim_moments_octave"
pytestmark = pytest.mark.skipif(not reflapack.available(), reason="reference BLAS/LAPACK not available")


def _mine():
    y = np.loadtxt(D / "y.csv", delimiter=",")
    r = moments.simulated_moments(y, drop=0, nodecomposition=True)
    return [r.mean, r.std, r.variance, r.skewness, r.kurtosis, r.var.T.ravel(), r.corr.T.ravel()] + [a.T.ravel() for a in r.autocorr]


def test_simulated_moments_bit_identical_to_octave_in_octave_mode():
    ref = [np.array(l.split(), float) for l in (D / "ref.txt").read_text().splitlines()]
    with reflapack.octave_exact(True):
        mine = _mine()
    assert len(mine) == len(ref) - 1
    for k, (a, b) in enumerate(zip(mine, ref)):
        assert np.array_equal(np.asarray(a).ravel(), b), k


def test_simulated_moments_default_path_agrees_to_rounding():
    ref = [np.array(l.split(), float) for l in (D / "ref.txt").read_text().splitlines()]
    with reflapack.octave_exact(False):
        mine = _mine()
    for a, b in zip(mine, ref):
        assert np.allclose(np.asarray(a).ravel(), b, rtol=1e-11, atol=0)


def test_var_of_centred_series_matches_octave():
    """The variance decomposition's ``var(y)./s2*100`` (last line of ref.txt)."""
    ref = np.array((D / "ref.txt").read_text().splitlines()[-1].split(), float)
    y = np.loadtxt(D / "y.csv", delimiter=",")
    with reflapack.octave_exact(True):
        yc = y - moments._oct_mean(y)
        s2 = moments._oct_mean(yc * yc)
        assert np.array_equal(moments._oct_var(yc) / s2 * 100, ref)


def test_simulated_moments_bit_identical_to_octave_on_more_shapes():
    """11 series of other shapes and scales (1 to 12 columns, 37 to 2000 rows, scales 1e-8 to 1e6, a constant column, skewed draws):
    the expressions of disp_moments.m (``y.^3``, ``y.^4``, ``s2.^1.5``, ``y'*y``) run in Octave 8.4 (``shapes_ref.m``) against pydyn."""
    fx = np.load(D / "shapes.npz")
    with reflapack.octave_exact(True):
        for q in range(int(fx["n"])):
            r = moments.simulated_moments(fx[f"Y{q}"], drop=0, nodecomposition=True)
            mine = [r.mean, r.std, r.variance, r.skewness, r.kurtosis, r.var, r.corr] + list(r.autocorr)
            for k, a in enumerate(mine):
                b = fx[f"R{q}_{k}"]
                assert np.array_equal(np.nan_to_num(np.ravel(a), nan=-777.0), np.nan_to_num(np.ravel(b), nan=-777.0)), (q, k)
