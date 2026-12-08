"""Octave 8.4 operations found as first divergences of optimiser paths (AGENT_REPORT.md), against values Octave computed.

tests/data/octave_exact_paths.npz (dumped from instrumented Dynare 7.2 runs under Octave 8.4):
* hh, hhA, hh_solution: mr_hessian's hh_mat \\ A at algoH1's second newrat Hessian (symmetric, rcond 5e-23): Octave solves by LU
  after the Cholesky condition estimate is negligible;
* mj_E, mj_D, mj_eigval: mjdgges at fs2000_ML_loglinear's newrat call 180: eigenvalues alpha/beta divided component by component;
* pp_*: compute_Pinf_Pstar on fs2000ns_corr_ME's expanded system (correlated measurement errors, kalman_algo=4)."""
import math
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.octave_exact
DATA = Path(__file__).resolve().parent / "data" / "octave_exact_paths.npz"


@pytest.fixture(scope="module")
def ref():
    return np.load(DATA)


def test_near_singular_symmetric_solve_falls_back_to_lu(ref):
    from pydyn import reflapack as rl
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = rl.mldivide(ref["hh"], ref["hhA"])
    np.testing.assert_array_equal(x, ref["hh_solution"])


def test_mjdgges_eigenvalues(ref):
    from pydyn import reflapack as rl
    _, _, _, sdim, ev, info = rl.mjdgges(ref["mj_E"], ref["mj_D"], 1 + 1e-6, 1e-6)
    np.testing.assert_array_equal(ev.real, ref["mj_eigval"].real)
    np.testing.assert_array_equal(ev.imag, ref["mj_eigval"].imag)


def test_compute_Pinf_Pstar_expanded_system(ref):
    from pydyn.kalman import compute_Pinf_Pstar_octave
    mf = np.flatnonzero(np.any(ref["pp_Z"] != 0, axis=0))
    Pstar, Pinf = compute_Pinf_Pstar_octave(mf, ref["pp_T"], ref["pp_R"], ref["pp_Q"], 1 + 1e-6)
    np.testing.assert_array_equal(Pstar, ref["pp_Pstar"])
    np.testing.assert_array_equal(Pinf, ref["pp_Pinf"])


def test_vector_norm_squares_by_multiplication():
    from pydyn.refblas import norm2
    rng = np.random.default_rng(0)
    for _ in range(200):
        v = rng.uniform(-1, 1, 5) * 10.0 ** rng.uniform(-5, 5, 5)
        t = np.abs(v)
        scl, s = 0.0, 1.0                       # oct-norm.cc's norm_accumulator_2 with pow2(x) = x*x
        for a in t:
            if scl == a:
                s += 1
            elif scl < a:
                r = scl / a
                s = s * (r * r) + 1
                scl = a
            elif a != 0:
                r = a / scl
                s += r * r
        assert norm2(v) == scl * math.sqrt(s)


def test_indexed_sum_of_squares():
    from pydyn.refblas import sum_sq_indexed
    x = 0.1 + 0.2
    assert sum_sq_indexed(np.array([x])) == x ** 2                    # a scalar: pow(x, 2)
    assert sum_sq_indexed(np.array([x, x])) == x * x + x * x          # an array: x.*x, summed in order


def test_data_file_log_is_the_c_library_one(tmp_path):
    from pydyn.estimation import read_m_data
    # values of fsdat_simul_logged.m whose log numpy's vectorised log gives 1 ulp away from the C library's
    vals = [1.0139707, 1.0190728, 1.0083272, 1.0143019, 0.9817693, 1.0073805, 0.99212952, 1.0041658]
    assert any(np.log(np.array(vals)) != [math.log(v) for v in vals])
    (tmp_path / "d.m").write_text("y = [\n" + "\n".join(repr(v) for v in vals) + "\n];\ny = log(y);\n")
    got = read_m_data(tmp_path / "d.m")["y"]
    np.testing.assert_array_equal(got, [math.log(v) for v in vals])


def test_num2str_of_osr_tolf():
    from pydyn.results_est import _num2str_value
    assert _num2str_value(1e-20) == 1e-20
    assert _num2str_value(1.23456789e-7) == 1.2346e-07              # num2str keeps max(floor(log10(x)) + 5, 5) digits
