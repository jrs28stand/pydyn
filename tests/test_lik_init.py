"""lik_init = 4 (the Riccati equation's solution) and 5 (the old diffuse filter on the unit-root states): dsge_likelihood.m and
DsgeSmoother.m, and initial_estimation_checks.m evaluating the likelihood.  The reference values are Dynare 7.2's under Octave 8.4
(dsge_likelihood at xparam1 of tests/kalman/lik_init/*.mod)."""
import shutil
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as sl

import pydyn
from pydyn import kalman

DATA = Path(__file__).resolve().parent / "data" / "lik_init"

# fval of dsge_likelihood (minus the log likelihood) at the initial values, Octave 8.4
OCTAVE = {"fs2000_lik_init_1": 373.277621765451, "fs2000_lik_init_2": 379.213021983938, "fs2000_lik_init_4": 373.277619467239,
          "fs2000_lik_init_5": 373.277621765451, "fs2000_ns_lik_init_3": 390.652221157129, "fs2000_ns_lik_init_5": 390.627375737978}


@pytest.mark.parametrize("name", sorted(OCTAVE))
def test_initial_estimation_checks_evaluate_the_likelihood_with_each_lik_init(tmp_path, name):
    """initial_estimation_checks.m evaluates the likelihood at the initial values (oo_.likelihood_at_initial_parameters with
    debug): with lik_init=4 the Riccati solution's start (373.2776194..., not lik_init=1's 373.2776217...), with lik_init=5 on the
    unit-root model the old diffuse filter on the unit-root states only."""
    for f in DATA.iterdir():
        shutil.copy(f, tmp_path / f.name)
    r = pydyn.dynare(str(tmp_path / f"{name}.mod"), replicate_dynare_bugs=True)
    np.testing.assert_allclose(float(np.ravel(r.oo_["likelihood_at_initial_parameters"])[0]), OCTAVE[name], rtol=1e-13)


def test_kalman_steady_state_solves_the_filters_riccati_equation():
    rng = np.random.default_rng(3)
    n, p = 6, 3
    T = rng.standard_normal((n, n))
    T *= 0.8 / max(abs(np.linalg.eigvals(T)))
    G = rng.standard_normal((n, 4))
    QQ = G @ G.T
    z = np.array([0, 2, 5])
    H = np.diag([0.1, 0.2, 0.3])
    P = kalman.kalman_steady_state(T, QQ, z, H)
    Z = np.zeros((p, n))
    Z[np.arange(p), z] = 1
    F = Z @ P @ Z.T + H
    np.testing.assert_allclose(P, T @ P @ T.T + QQ - T @ P @ Z.T @ np.linalg.solve(F, Z @ P @ T.T), atol=1e-12)
    np.testing.assert_allclose(P, sl.solve_discrete_are(T.T, Z.T, QQ, H), atol=1e-10)
    # the three-argument call of the mex file: no measurement error
    P0 = kalman.kalman_steady_state(T, QQ, z, np.zeros((p, p)))
    assert np.all(np.isfinite(P0))


def test_kalman_steady_state_reports_the_mex_files_message():
    """Where SLICOT stops, the mex file's message is the error (dsge_likelihood.m then displays it and uses lik_init=1)."""
    T = np.array([[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(kalman.KalmanSteadyStateError):
        kalman.kalman_steady_state(T, np.zeros((2, 2)), np.array([0]), np.zeros((1, 1)))


def test_lik_init_5_covariance_is_diffuse_only_for_the_unit_root_states():
    T = np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.2, 0.3]])
    R = np.eye(3)
    Q = np.eye(3) * 0.1
    P = kalman.unit_root_initial_covariance(T, R, Q, 1e5, lambda Tt, Rt, Qt: kalman.lyapunov_symm(Tt, Rt @ Qt @ Rt.T, 1 + 1e-6, 1e-8))
    # the unit root state (the first) keeps Harvey_scale_factor on its diagonal, the stable block its Lyapunov solution
    assert P.shape == (3, 3) and P[0, 0] == 1e5 and P[0, 1] == 0
    Ps = sl.solve_discrete_lyapunov(T[1:, 1:], Q[1:, 1:])
    np.testing.assert_allclose(P[1:, 1:], Ps, rtol=1e-10)


@pytest.mark.parametrize("k,ref", [(4, [0.30569370727144823, 0.3076816567900224, 0.34106752037627264, 0.336979043378242]),
                                   (5, [0.3967603632304758, 0.39482310446304647, 0.3421728153700546, 0.3369989960517212])])
def test_smoother_starts_from_the_riccati_solution_and_the_unit_root_covariance(tmp_path, k, ref):
    """DsgeSmoother.m lik_init=4 / 5 (fs2000, mode_compute=0): smoothed y at periods 1, 2, 101, 192, Octave 8.4's values."""
    for f in DATA.iterdir():
        shutil.copy(f, tmp_path / f.name)
    r = pydyn.dynare(str(tmp_path / f"smoother_{k}.mod"))
    np.testing.assert_allclose(np.ravel(r.oo_["SmoothedVariables"]["y"])[[0, 1, 100, 191]], ref, rtol=1e-12)


def test_lik_init_5_corrected_covariance_is_the_smoothers(tmp_path):
    """lik-init-5-pstar-nunit: the likelihood uses DsgeSmoother.m's Harvey_scale_factor*eye(np) (np x np, Harvey diagonal on every
    state that is not stable); replicate_dynare_bugs reproduces Dynare's eye(nunit) (value of Octave) and warns."""
    import warnings
    for f in DATA.iterdir():
        shutil.copy(f, tmp_path / f.name)
    got = {}
    for rep in (True, False):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r = pydyn.dynare(str(tmp_path / "fs2000_ns_lik_init_5.mod"), replicate_dynare_bugs=rep)
        got[rep] = float(np.ravel(r.oo_["likelihood_at_initial_parameters"])[0])
        msgs = [str(m.message) for m in w if issubclass(m.category, pydyn.DynareBugWarning) and "lik_init=5" in str(m.message)]
        assert len(msgs) == 1 and ("REPRODUCING" in msgs[0]) == rep
    np.testing.assert_allclose(got[True], OCTAVE["fs2000_ns_lik_init_5"], rtol=1e-13)
    assert got[False] != got[True]
    # the unit helper: the same matrix in the smoother's form is n x n
    T = np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.2, 0.3]])
    P = kalman.unit_root_initial_covariance(T, np.eye(3), np.eye(3) * 0.1, 1e5,
                                            lambda Tt, Rt, Qt: kalman.lyapunov_symm(Tt, Rt @ Qt @ Rt.T, 1 + 1e-6, 1e-8), smoother=True)
    assert P.shape == (3, 3)
