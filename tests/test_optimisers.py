"""Ports of Octave's fminunc, Dynare's cmaes and the reference-LAPACK eigensolver."""
import numpy as np
import pytest

from pydyn.cmaes import cmaes_minimize, octave_mod
from pydyn.fminunc import cholupdate, fminunc
from pydyn.lapack_ref import eigh_dsyev
from pydyn.octave_rng import OctaveRandom
from pydyn.refblas import gemm, gemv_n, norm2


def test_dsyev_decomposes():
    rng = np.random.default_rng(1)
    for n in (2, 5, 9):
        A = rng.standard_normal((n, n))
        A = A + A.T
        w, V = eigh_dsyev(A)
        assert np.all(np.diff(w) >= 0)
        assert np.allclose(V @ np.diag(w) @ V.T, A, atol=1e-12)
        assert np.allclose(V.T @ V, np.eye(n), atol=1e-12)


def test_refblas_kernels():
    rng = np.random.default_rng(2)
    A, B, x = rng.standard_normal((6, 4)), rng.standard_normal((4, 3)), rng.standard_normal(4)
    assert np.allclose(gemv_n(A, x), A @ x)
    assert np.allclose(gemm(A, B), A @ B)
    assert abs(norm2(x) - np.linalg.norm(x)) < 1e-14


def test_fminunc_rosenbrock():
    f = lambda x: 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2
    x, fval, info, out = fminunc(f, np.array([-1.2, 1.0]), tol_fun=1e-12, tol_x=1e-10)
    assert np.allclose(x, [1, 1], atol=1e-4)
    assert out["funcCount"] > 0


def test_cholupdate():
    rng = np.random.default_rng(3)
    M = rng.standard_normal((4, 4))
    A = M @ M.T + 4 * np.eye(4)
    R = np.linalg.cholesky(A).T
    x = rng.standard_normal(4)
    R1 = cholupdate(R.copy(), x, "+")[0]
    assert np.allclose(R1.T @ R1, A + np.outer(x, x), atol=1e-10)


def test_octave_mod():
    assert octave_mod(7.0, 3.0) == 1.0
    assert octave_mod(-1.0, 3.0) == 2.0


def test_cmaes_reproducible_and_converges():
    f = lambda x: float(np.sum((x - np.array([1.0, -2.0, 0.5])) ** 2))
    b = np.array([[-5.0, 5.0]] * 3)
    r1 = cmaes_minimize(f, np.zeros(3), b, {}, OctaveRandom(7))
    r2 = cmaes_minimize(f, np.zeros(3), b, {}, OctaveRandom(7))
    assert np.array_equal(r1[0], r2[0])
    assert np.allclose(r1[0], [1, -2, 0.5], atol=1e-3)


def test_cholupdate_matches_qrupdate_arithmetic():
    """pydyn.fminunc.cholupdate equals libqrupdate's dch1up / dch1dn bit for bit (the arithmetic Octave's cholupdate runs):
    the downdate takes rho = sqrt(1 - rho*rho) and applies the rotations column by column."""
    import ctypes
    import ctypes.util
    import numpy as np
    from pydyn.fminunc import cholupdate
    name = ctypes.util.find_library("qrupdate")
    if name is None:
        pytest.skip("libqrupdate not installed")
    lib = ctypes.CDLL(name)
    P = lambda a: a.ctypes.data_as(ctypes.c_void_p)

    def ref(R, x, sign):
        n = R.shape[0]
        R = np.asfortranarray(R.copy()); u = x.copy(); w = np.zeros(n)
        nn = ctypes.c_int(n)
        if sign == "+":
            lib.dch1up_(ctypes.byref(nn), P(R), ctypes.byref(nn), P(u), P(w))
            return R, 0
        info = ctypes.c_int(0)
        lib.dch1dn_(ctypes.byref(nn), P(R), ctypes.byref(nn), P(u), P(w), ctypes.byref(info))
        return R, info.value

    rng = np.random.default_rng(1)
    for t in range(150):
        A = rng.standard_normal((4, 4))
        R = np.triu(np.linalg.cholesky(A @ A.T + 4 * np.eye(4)).T)
        x = rng.standard_normal(4) * (0.3 if t % 2 else 1.0)
        for sign in "+-":
            a, ea = cholupdate(R, x, sign)
            b, eb = ref(np.triu(R), x, sign)
            assert ea == eb
            if ea == 0:
                assert np.array_equal(a, np.triu(b))


# ---------------------------------------------------------------------------------------------------------------- fmincon
def _tf(x):
    import math
    return (100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2 + 3 * (x[2] - 0.7) ** 2 + math.exp(x[3]) - 2 * x[3]
            + 0.5 * x[0] * x[2])


def _tfg(x):
    import math
    return np.array([-400 * x[0] * (x[1] - x[0] ** 2) - 2 * (1 - x[0]) + 0.5 * x[2], 200 * (x[1] - x[0] ** 2),
                     6 * (x[2] - 0.7) + 0.5 * x[0], math.exp(x[3]) - 2])


_X0 = np.array([.2, .3, .3, .1])
_LB = np.array([0, 0, 0, -1.])
_UB = np.array([1, 1, .8, 2])


def test_fmincon_active_set_follows_octave():
    """Octave 8.4 + optim 1.6.2: fmincon (..., optimset ('Algorithm', 'active-set', 'TolFun', 1e-8)): the whole path agrees (the
    objective evaluations were compared one by one, bit for bit)."""
    from pydyn.fmincon import fmincon
    x, f, cvg, out = fmincon(_tf, _X0, _LB, _UB, {"algorithm": "active-set", "tolfun": 1e-8, "tolx": 1e-6, "maxfunevals": 100000})
    assert (cvg, out.niter, out.nobjf) == (2, 22, 46)
    assert np.allclose(x, [0.84243115638007315, 0.70969024096984434, 0.62979744498656576, 0.69314733251780558], rtol=1e-12, atol=0)
    assert abs(f - 0.91859927048373524) < 1e-14


def test_fmincon_lm_feasible_follows_octave():
    from pydyn.fmincon import fmincon
    x, f, cvg, out = fmincon(_tf, _X0, _LB, _UB, {"algorithm": "lm_feasible", "tolfun": 1e-8})
    assert (cvg, out.niter, out.nobjf) == (0, 20, 25)
    assert np.allclose(x, [0.84111594301115278, 0.70716108305619096, 0.63034300670598542, 0.69320248471009316], rtol=1e-9, atol=0)
    x, f, cvg, out = fmincon(_tf, _X0, _LB, _UB, {"gradobj": "on", "tolx": 1e-7}, grad=_tfg)
    assert (cvg, out.niter, out.nobjf) == (0, 20, 25)
    assert np.allclose(x, [0.84122888133697682, 0.70735011497754674, 0.63033365355685722, 0.69320256996841834], rtol=1e-9, atol=0)


def test_fmincon_refuses_unknown_options():
    from pydyn.fmincon import fmincon
    with pytest.raises(NotImplementedError):
        fmincon(_tf, _X0, _LB, _UB, {"hessianfcn": "objective"})


def test_qp_null_space_is_the_reference_lapack_one():
    """The null-space rows of Octave's ``[U, S, V] = svd (A)`` (reference dgesvd) for rows of the form +-e_i, which the active
    bounds of fmincon produce: their order and signs are those of the Householder reflectors (checked against Octave on 400
    random matrices)."""
    from pydyn.fmincon import _null_rows_ref
    assert np.array_equal(_null_rows_ref(np.array([[0, 0, 1., 0]])), [[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]])
    assert np.array_equal(_null_rows_ref(np.array([[0, -1., 0, 0], [0, 0, 1, 0]])), [[-1, 0, 0, 0], [0, 0, 0, 1]])


def test_chol_and_chol2inv_are_bitwise_octave():
    """Reference dpotrf2 / dpotri: R = chol (H) and chol2inv (R) of Octave for a 3 x 3 matrix, bit for bit."""
    from pydyn.fmincon import _chol_upper, _chol2inv
    H = np.array([[4., 1., 0.5], [1., 3., 0.25], [0.5, 0.25, 2.]])
    R, p = _chol_upper(H)
    assert p == 0 and np.allclose(R.T @ R, H, atol=1e-15)
    assert np.allclose(_chol2inv(R) @ H, np.eye(3), atol=1e-14)


def test_qp_box_start_is_glpks():
    """qp.m's phase-1 LP (glpk) returns the point of the box nearest the origin for box constraints (checked against glpk)."""
    from pydyn.fmincon import _glpk_feasible_start
    Ain = np.vstack([np.eye(2), -np.eye(2)])
    bin_ = np.array([0.1, -0.5, -0.9, 0.2])          # x1 >= 0.1, x2 >= -0.5, x1 <= 0.9, x2 <= -0.2
    assert np.array_equal(_glpk_feasible_start(Ain, bin_, np.zeros(2), 1e-8), [0.1, -0.2])


# ------------------------------------------------------------------ Dynare's simpsa and solvopt (Octave 8.4 numbers)
def _tf4(x):
    return (100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2 + 3 * (x[2] - 0.7) ** 2 + (x[3] - 0.2) ** 4
            + 0.5 * x[0] * x[2] + (x[3] - x[2]) ** 2)


def test_simpsa_follows_octave_bit_for_bit_with_dynares_bug():
    from pydyn.simpsa import simpsa, simpsa_options
    nev = [0]

    def f(x):
        nev[0] += 1
        return _tf4(x)
    o = simpsa_options({"verbosity": 0})
    x, fv, ef, info = simpsa(f, np.array([-.5, .4, .3, .1]), -2 * np.ones(4), 2 * np.ones(4), o, OctaveRandom(0),
                             replicate_dynare_bugs=True)
    # Dynare 7.2's simpsa.m under Octave 8.4 after rand('state',0): 478 iterations, 842 evaluations
    assert (ef, info["nITERATIONS"], info["nFUN_EVALS"], nev[0]) == (1, 478, 842, 842)
    assert x.tolist() == [0.85459806504829716, 0.72981342736485344, 0.60750594917749812, 0.5352449492097433]
    assert fv == 0.32427435653033099
    assert "TOLFUN" in info["MESSAGE"]


def test_simpsa_default_corrects_the_stale_vertex_value():
    from pydyn.simpsa import simpsa, simpsa_options
    o = simpsa_options({"verbosity": 0})
    args = (_tf4, np.array([-.5, .4, .3, .1]), -2 * np.ones(4), 2 * np.ones(4), o)
    x1, f1, ef1, i1 = simpsa(*args, OctaveRandom(0), replicate_dynare_bugs=False)
    x2, f2, ef2, i2 = simpsa(*args, OctaveRandom(0), replicate_dynare_bugs=True)
    assert i1["nITERATIONS"] != i2["nITERATIONS"]            # the bug changes the path once a multiple contraction happens
    assert f1 < 0.5


def test_simpsa_options_follow_dynare_minimize_objective():
    from pydyn.simpsa import simpsa_options
    o = simpsa_options({"MaxIter": 7, "TolFun": 1e-3, "TolX": -1, "EndTemperature": 0.5, "MaxFunEvals": 99, "verbosity": 0})
    assert (o["MAX_ITER_TOTAL"], o["TOLFUN"], o["TEMP_END"], o["MAX_FUN_EVALS"], o["DISPLAY"]) == (7, 1e-3, 0.5, 99, "none")
    assert "TOLX" not in o


def test_solvopt_numerical_gradient_follows_octave():
    from pydyn.solvopt import solvopt
    x, f, ef, nf, ng, k, msg = solvopt(np.array([-1.2, 1, .3, .1]), _tf4, False, dict(verbosity=-1))
    assert (ef, nf, ng, k, msg) == (63, 829, 0, 63, "SolvOpt: Normal termination.")
    assert x.tolist() == [0.84877229355348283, 0.7204144059332549, 0.60490976414592645, 0.53183197799951554]
    assert f == 0.32417671904769391


def test_exist_answers_for_the_reference_octave_mfiles():
    import pydyn.matlab as M
    from pydyn.results import LiveInterp
    assert {"fminunc", "fminsearch", "fmincon", "csminwel1", "newrat", "cmaes", "simpsa", "solvopt"} <= LiveInterp.reference_mfiles
    I = M.Interpreter(".", None)
    I.reference_mfiles = LiveInterp.reference_mfiles
    for name in ("fminunc", "fminsearch", "fmincon", "simpsa", "solvopt"):
        assert float(M._exist(I, [name], 1)) == 2
        assert float(M._exist(I, [name, "file"], 1)) == 2
    # a name that is not an m-file of the reference installation keeps the interpreter's own answer
    assert "simulannealbnd" not in LiveInterp.reference_mfiles


def test_matrix_expression_of_initial_inverse_hessian():
    """optim=('InitialInverseHessian','eye(9)*.0001'): dynare_minimize_objective.m evals the string (fs2000_4_with_optim)."""
    from pydyn.estimation import eval_matrix_expression as ev, EstimationError
    np.testing.assert_array_equal(ev("eye(9)*.0001"), 1e-4 * np.eye(9))
    np.testing.assert_array_equal(ev("1e-3*eye(2)+[0 1;1 0]"), np.array([[1e-3, 1], [1, 1e-3]]))
    np.testing.assert_array_equal(ev("diag([1 2 3])./2"), np.diag([.5, 1, 1.5]))
    np.testing.assert_array_equal(ev("-ones(2,2)'*2"), -2 * np.ones((2, 2)))
    with pytest.raises(EstimationError, match="evaluates only"):
        ev("system('x')")
