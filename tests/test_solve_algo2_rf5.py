# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""Pass rf5: ``solve_algo=2`` (dynare_solve.m: the Dulmage-Mendelsohn blocks solved one after the other with solve1.m, Newton with the
line search of lnsrch1.m, then the whole system if the residuals are still above tolf).  Reference: Dynare 7.2's own
``dynare_solve`` under Octave 8.4 on a 5-equation system with a 1 + 2 + 1 + 1 block structure (reference/solve_algo2/run.m, blk.m;
three starting points, the third with maxit=3 so that it fails), for solve_algo 2 and 4.  The iterates agree to the last digit."""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from pydyn import steady

REF = loadmat(Path(__file__).resolve().parent.parent / "reference" / "solve_algo2" / "solve2_ref.mat")
CASES = [[1, 1, 1, 1, 1], [3, -1, 2, .5, 1.5], [.3, .2, .1, .2, 5]]
MAXIT = [50, 50, 3]


def blk(x):
    r, J = np.zeros(5), np.zeros((5, 5))
    r[0] = x[0] ** 3 - 8
    r[1] = x[1] + 0.5 * x[2] ** 2 - x[0] - 1
    r[2] = np.exp(0.3 * x[1]) - x[2] - 0.2 * x[0]
    r[3] = x[3] - 0.5 * np.sin(x[0]) - 0.1
    r[4] = x[4] ** 2 + x[3] * x[4] - x[1] - 3
    J[0, 0] = 3 * x[0] ** 2
    J[1] = [-1, 1, x[2], 0, 0]
    J[2] = [-0.2, 0.3 * np.exp(0.3 * x[1]), -1, 0, 0]
    J[3] = [-0.5 * np.cos(x[0]), 0, 0, 1, 0]
    J[4] = [0, -1, 0, x[4], 2 * x[4] + x[3]]
    return r, J


@pytest.mark.parametrize("algo", [2, 4])
@pytest.mark.parametrize("case", [0, 1, 2])
def test_dynare_solve_against_octave(algo, case):
    x, err, _ = steady.dynare_solve(blk, np.array(CASES[case], float), 1e-10, 1e-10, MAXIT[case], solve_algo=algo, randomize=False)
    np.testing.assert_allclose(x, REF[f"a{algo}_c{case + 1}_x"].ravel(), rtol=1e-14, atol=1e-15)
    assert err == bool(REF[f"a{algo}_c{case + 1}_ef"])


def test_algo2_is_ported():
    assert 2 in steady.PORTED_SOLVE_ALGOS
