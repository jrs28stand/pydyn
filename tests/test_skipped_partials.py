"""First divergences from Octave found on the 'skipped' acceptance partials (docs/reports/2026-12-08-skipped-partials.md), against
values Octave 8.4 / Dynare 7.2 computed (tests/data/skipped_partials.mat, written by
tools/verify_optimisers/octave/gen_skipped_partials_fixture.m), plus the logic changes of that round."""
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

DATA = Path(__file__).resolve().parent / "data" / "skipped_partials.mat"


@pytest.fixture(scope="module")
def ref():
    return loadmat(DATA)


def _owner():
    class O:
        pass
    return O()


@pytest.mark.octave_exact
@pytest.mark.parametrize("k", range(1, 7))
def test_lyapunov_solver_algorithms(ref, k):
    """lyapunov_solver.m: doubling (disclyap_fast MEX), square root (dlyapchol, SLICOT SB03OD), fixed point (lyapunov_symm
    method 3 from a fresh persistent state): bit for bit."""
    from pydyn import kalman, reflapack as rl
    T, R, Q = ref[f"lyT{k}"], ref[f"lyR{k}"], ref[f"lyQ{k}"]
    o = dict(qz_criterium=1 - 1e-6, lyapunov_complex_threshold=1e-15, lyapunov_fixed_point_tol=1e-10,
             lyapunov_doubling_tol=1e-16)
    np.testing.assert_array_equal(kalman.lyapunov_solver(_owner(), T, R, Q, dict(o, lyapunov_db=True)), ref[f"lyDB{k}"])
    if rl.sb03od_discrete(np.eye(1) * 0.5, np.ones((1, 1))) is not None:
        np.testing.assert_array_equal(kalman.lyapunov_solver(_owner(), T, R, Q, dict(o, lyapunov_srs=True)), ref[f"lySRS{k}"])
    np.testing.assert_array_equal(kalman.lyapunov_solver(_owner(), T, R, Q, dict(o, lyapunov_fp=True)), ref[f"lyFP{k}"])


@pytest.mark.octave_exact
def test_univariate_diffuse_filter_and_zflag_filter(ref):
    """univariate_kalman_filter_d.m, then kalman_filter.m with Zflag=1 (K*Z*P summed over the states in their order; the
    observed states are not in increasing order here)."""
    from pydyn import kalman, reflapack as rl
    T, R, Q, Z, Y = ref["ukd_T"], ref["ukd_R"], ref["ukd_Q"], ref["ukd_Z"], ref["ukd_Y"]
    QQ = rl.mtimes(rl.mtimes(R, Q), R.T)
    dLIK, dlik, a, P = kalman.univariate_kalman_filter_d(Y, np.zeros(T.shape[0]), ref["ukd_Pinf"], ref["ukd_Pstar"], T, QQ,
                                                         np.zeros(Z.shape[0]), Z, lik_matrix=True)
    assert dLIK == float(ref["ukd_dLIK"].item())
    np.testing.assert_array_equal(np.atleast_2d(dlik), np.atleast_2d(ref["ukd_dlik"]))     # the m-file returns llik
    np.testing.assert_array_equal(a, ref["ukd_a"].ravel())
    np.testing.assert_array_equal(P, ref["ukd_P"])
    s = int(ref["kfz_start"].item())
    z = np.array([np.flatnonzero(r)[0] for r in Z])
    LIK, lik = kalman.kalman_filter(Y[:, s:], a, P, T, QQ, np.zeros((Z.shape[0], Z.shape[0])), z, diffuse_periods=s, return_lik=True,
                                    zflag=True)
    assert LIK == float(ref["kfz_LIK"].item())


@pytest.mark.octave_exact
def test_discretionary_policy_engine(ref):
    from pydyn.optimal_policy import discretionary_policy_engine
    H, G, info, _ = discretionary_policy_engine(ref["dp_Alag"], ref["dp_A0"], ref["dp_Alead"], ref["dp_B"], ref["dp_W"],
                                                np.array([1]), float(ref["dp_beta"].item()), 3000, math.sqrt(2.0 ** -52),
                                                1 + 1e-6, ref["dp_Hold"])
    assert info == 0
    np.testing.assert_array_equal(H, ref["dp_H"])
    np.testing.assert_array_equal(G, ref["dp_G"])


@pytest.mark.octave_exact
def test_var_sample_moments_products(ref):
    from pydyn import reflapack as rl
    X, Y = ref["vm_X"], ref["vm_Y"]
    np.testing.assert_array_equal(rl.mtimes(Y, Y, ta=True, same=True), ref["vm_YY"])
    np.testing.assert_array_equal(rl.mtimes(Y, X, ta=True), ref["vm_YX"])
    np.testing.assert_array_equal(rl.mtimes(X, X, ta=True, same=True), ref["vm_XX"])


def test_negative_forecast_error_determinant_gives_complex_likelihood():
    """kalman_filter.m: log(det(F)) of a negative determinant is complex, so dsge_likelihood rejects with info 46 (not 45)."""
    from pydyn import kalman
    T = np.array([[0.5, 0.0], [0.0, 0.3]])
    P = np.array([[1.0, 2.0], [2.0, 1.0]])              # F = P(Z,Z): det -3
    Y = np.zeros((2, 3))
    LIK, lik = kalman.kalman_filter(Y, np.zeros(2), P, T, np.eye(2) * 0.1, np.zeros((2, 2)), np.array([0, 1]),
                                    return_lik=True)
    assert np.iscomplexobj(LIK) and np.imag(LIK) != 0 and np.isfinite(np.real(LIK))


def test_eval_expr_uses_the_c_library_in_octave_mode():
    """Parameter expressions are evaluated on Python floats with the C library's exp/log in Octave mode (numpy's vectorised exp
    differs in the last bit for some arguments)."""
    from pydyn import reflapack as rl
    from pydyn.model import Model
    if not rl.available():
        pytest.skip("reference BLAS/LAPACK not available")

    class M:
        functions = {}
        workspace = {}
        params = np.array([0.0])
        _LEADING_ZERO = Model._LEADING_ZERO
        eval_expr = Model.eval_expr

        def _param_translator(self):
            return lambda s: s
    m = M()
    rng = np.random.default_rng(3)
    xs = rng.uniform(-5, 5, 2000)
    bad = [x for x in xs if float(np.exp(np.array([x]))[0]) != math.exp(x)]
    assert bad, "numpy's exp agrees with the C library everywhere here: nothing to test"
    x = float(bad[0])
    assert m.eval_expr(f"exp({x!r})", libm=True) == math.exp(x)


def test_persistent_state_kept_restores_discretionary_and_fixed_point_state():
    from pydyn.estimation import _persistent_state_kept
    o = _owner()
    o._dp_Hold = np.eye(2)
    with _persistent_state_kept(o):
        o._dp_Hold = np.zeros((2, 2))
        o._lyap_fp = {"X": np.ones(1), "method": 3}
    np.testing.assert_array_equal(o._dp_Hold, np.eye(2))
    assert not hasattr(o, "_lyap_fp")
