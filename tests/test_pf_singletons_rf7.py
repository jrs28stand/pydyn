# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Pass rf7, item 4: the stacked perfect-foresight system is solved with the row singletons eliminated first, as UMFPACK
(behind Octave's ``\\``) does.  Dynare's rbc_det_stack_solve_algo_7_exo_lag/_exo_lead (reference/rf7/rbc) compare their
solution to rbc_det's to 1e-30: with SuperLU alone the auxiliary variables Dynare adds for ``EfficiencyInnovation(-2)`` /
``(+2)`` changed the rounding (1.4e-14)."""
import importlib
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.io import loadmat

import pydyn

pf = importlib.import_module("pydyn.perfect_foresight")
REF = Path(__file__).resolve().parent.parent / "reference" / "rf7" / "rbc"


def test_solve_peeled_matches_splu_on_a_chain_with_a_core():
    rng = np.random.default_rng(3)
    n, k = 40, 12
    A = sparse.lil_matrix((n, n))
    for i in range(k):                       # a recursive chain: row i has x_i and x_{i-1}
        A[i, i] = 1.0 + rng.random()
        if i:
            A[i, i - 1] = rng.random()
    core = rng.random((n - k, n - k)) + 3 * np.eye(n - k)
    A[k:, k:] = core
    A[k:, :k] = rng.random((n - k, k)) * (rng.random((n - k, k)) > 0.7)       # the core reads the chain, not the other way
    A = A.tocsc()
    b = rng.random(n)
    np.testing.assert_allclose(pf._solve_peeled(A, b), np.linalg.solve(A.toarray(), b), rtol=1e-12, atol=1e-13)


def test_solve_peeled_without_singletons_is_splu():
    rng = np.random.default_rng(4)
    A = sparse.csc_matrix(rng.random((6, 6)) + 3 * np.eye(6))
    b = rng.random(6)
    np.testing.assert_array_equal(pf._solve_peeled(A, b), pf.splu(A, permc_spec=pf.LU_ORDERING).solve(b))


@pytest.mark.parametrize("name", ["rbc_det_stack_solve_algo_7_exo_lag", "rbc_det_stack_solve_algo_7_exo_lead"])
def test_exo_lag_and_lead_formulations_agree_with_rbc_det_exactly(tmp_path, name):
    for f in ("rbc_det.mod", f"{name}.mod"):
        shutil.copy(REF / f, tmp_path)
    pydyn.dynare(tmp_path / "rbc_det.mod")
    pydyn.dynare(tmp_path / f"{name}.mod")          # the file itself errors when its first check (1e-30) fails
