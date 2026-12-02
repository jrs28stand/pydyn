# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Pass rf7, item 6: ``oo_.dr.g_i`` (the folded k-order tensors), ``tic`` with an output, and the global random stream after a
nonlinear-filter estimation.  reference/rf7/ksim/rf7_ksim.mod run by Dynare 7.2 / Octave 8.4 (``res.mat``): the likelihood at the
initial values (initial_estimation_checks) draws the ``nonlinear_filter_initialization=2`` simulation's ``randn(2, 5000)`` from the
global stream, and ``non_linear_dsge_likelihood`` restores the generator state after the filter, so a later ``randn`` continues at
draw 10001."""
import shutil
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import pydyn
from pydyn import pruned_ss

REF = Path(__file__).resolve().parent.parent / "reference" / "rf7" / "ksim"


def test_stream_and_g_i_match_octave(tmp_path):
    for f in ("rf7_ksim.mod", "first_spec_common.inc"):
        shutil.copy(REF / f, tmp_path)
    pydyn.dynare(tmp_path / "rf7_ksim.mod")
    ours = loadmat(tmp_path / "res.mat")
    ref = loadmat(REF / "res.mat")
    np.testing.assert_allclose(ours["xdraw"], ref["xdraw"], rtol=1e-12, atol=0)
    for k in ("g0", "g1", "g2", "ghxx", "ghxu", "ghuu"):
        np.testing.assert_allclose(ours[k], ref[k], rtol=1e-8, atol=1e-10, err_msg=k)


def test_folded_columns_and_horner():
    # order 2, n = 3: folded columns (1,1),(1,2),(1,3),(2,2),(2,3),(3,3) -> unfolded index (i,j) = i*3 + j
    c = pruned_ss._folded_columns(3, 2)
    assert c.tolist() == [0, 1, 2, 1, 3, 4, 2, 4, 5]
    rng = np.random.default_rng(1)
    ny, nv = 4, 3
    g = [rng.standard_normal((ny, nv ** d)) for d in range(4)]
    for d in (2, 3):                                   # symmetric unfolded tensors
        f = rng.standard_normal((ny, len(set(pruned_ss._folded_columns(nv, d)))))
        g[d] = f[:, pruned_ss._folded_columns(nv, d)]
    z = rng.standard_normal((nv, 5))
    out = pruned_ss._horner(g, z, ny, nv, 3)
    ref = g[0].reshape(ny, 1) + g[1] @ z
    ref = ref + np.array([[g[2][i] @ np.kron(z[:, n], z[:, n]) for n in range(5)] for i in range(ny)])
    ref = ref + np.array([[g[3][i] @ np.kron(np.kron(z[:, n], z[:, n]), z[:, n]) for n in range(5)] for i in range(ny)])
    np.testing.assert_allclose(out, ref, rtol=1e-12)
