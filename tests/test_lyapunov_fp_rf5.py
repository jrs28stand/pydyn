# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Pass rf5: ``lyapunov=fixed_point`` (``lyapunov_symm.m`` with method 3 and its persistent warm start) against Dynare 7.2 run
under Octave 8.4.  reference/lyap/lyap_fp_calls.mat holds the 12 fixed-point calls Dynare makes in the ``lyapunov=fixed_point``
estimation of tests/kalman/lyapunov/fs2000_lyap.mod (a copy of lyapunov_symm.m logged each call's matrices, start matrix, result
and iteration count; the last call exhausts its 300 iterations and Dynare switches to the Schur method for the rest of the run)."""
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import pydyn
from pydyn import kalman

REF = Path(__file__).resolve().parent.parent / "reference"
CALLS = loadmat(REF / "lyap" / "lyap_fp_calls.mat")
ITS = [int(CALLS[f"its{i:02d}"].ravel()[0]) for i in range(1, 13)]


class _Owner:
    pass


def test_octave_call_sequence_replayed(capsys):
    """Each call starts from the matrix the previous call left, runs as many iterations as Octave's and ends on the same matrix;
    the first call has 2000 iterations at most (X = b), the later ones 300; the 12th does not converge and switches to Schur."""
    owner = _Owner()
    for i in range(1, 13):
        a, b = CALLS[f"a{i:02d}"], CALLS[f"b{i:02d}"]
        x = kalman.lyapunov_symm_fp(owner, a, b, 1e-10, 1 - 1e-6, 1e-15)
        st = owner._lyap_fp
        assert st["last"][0] == ITS[i - 1], f"call {i}"
        assert st["last"][1] == (2000 if i == 1 else 300)
        np.testing.assert_allclose(st["X"], CALLS[f"xres{i:02d}"], rtol=1e-12, atol=1e-18, err_msg=f"call {i}")
        if i > 1:
            np.testing.assert_allclose(CALLS[f"x0_{i:02d}"], CALLS[f"xres{i - 1:02d}"], rtol=0, atol=0)   # Octave's own persistence
        if i < 12:
            np.testing.assert_allclose(x, CALLS[f"xres{i:02d}"], rtol=1e-12, atol=1e-18)
    assert "switching method from 3 to 0" in capsys.readouterr().out
    assert owner._lyap_fp["method"] == 0
    # from now on every method-3 call is the Schur solution (Dynare's method1 = 0)
    a, b = CALLS["a05"], CALLS["b05"]
    x = kalman.lyapunov_symm_fp(owner, a, b, 1e-10, 1 - 1e-6, 1e-15)
    np.testing.assert_allclose(x, kalman.lyapunov_symm(a, b, 1 - 1e-6, 1e-15), rtol=1e-14)
    assert "switching" not in capsys.readouterr().out


def test_state_resets_with_size_and_per_owner():
    """A matrix of another size restarts from X = b with 2000 iterations; another run (owner) starts clean."""
    o1, o2 = _Owner(), _Owner()
    a, b = CALLS["a01"], CALLS["b01"]
    kalman.lyapunov_symm_fp(o1, a, b)
    kalman.lyapunov_symm_fp(o1, a, b)
    assert o1._lyap_fp["last"][1] == 300
    a2, b2 = 0.5 * np.eye(3), np.eye(3)
    kalman.lyapunov_symm_fp(o1, a2, b2)
    assert o1._lyap_fp["last"][1] == 2000
    kalman.lyapunov_symm_fp(o2, a, b)
    assert o2._lyap_fp["last"] == (ITS[0], 2000, o2._lyap_fp["last"][2])


def test_estimation_matches_octave_iteration_counts(tmp_path):
    """The whole estimation statement (mode_compute=4 on fs2000, 192 observations) makes Dynare's 12 fixed-point calls: the same
    iteration counts, the same failure of the 12th and the switch to Schur."""
    shutil.copy(REF / "lyap" / "lyap_fp.mod", tmp_path / "lyap_fp.mod")
    shutil.copy(REF / "oo" / "fsdat_simul.m", tmp_path / "fsdat_simul.m")
    log = []
    orig = kalman.lyapunov_symm_fp

    def spy(owner, a, b, *args, **kw):
        live = owner.__dict__.get("_lyap_fp", {"method": 3})["method"] == 3
        r = orig(owner, a, b, *args, **kw)
        if live:
            log.append(owner._lyap_fp["last"][0])
        return r

    kalman.lyapunov_symm_fp = spy
    try:
        pydyn.dynare(tmp_path / "lyap_fp.mod")
    finally:
        kalman.lyapunov_symm_fp = orig
    assert log == ITS
