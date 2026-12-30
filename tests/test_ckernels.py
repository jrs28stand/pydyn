"""The compiled kernels (pydyn/_ckernels) against the pure-Python code they replace: bit for bit."""
import numpy as np
import pytest
from scipy import linalg

import importlib

from pydyn import _ckernel, kalman, smoother

sim = importlib.import_module("pydyn.simulate")      # the module (pydyn.simulate is also the function)

pytestmark = pytest.mark.skipif(_ckernel.lib() is None, reason="no C compiler: compiled kernels unavailable")


@pytest.fixture(autouse=True)
def _exact_order(monkeypatch):
    """the kernels that take the sums in the order of the Python code (test_regroup_kalman.py tests the others)"""
    monkeypatch.setenv("PYDYN_REGROUP", "0")


def _python(fun, *args, **kw):
    lib = _ckernel._lib
    _ckernel._lib = None
    try:
        return fun(*args, **kw)
    finally:
        _ckernel._lib = lib


def _stable(rng, n):
    A = rng.normal(size=(n, n))
    return A * (0.9 / max(abs(np.linalg.eigvals(A))))


def test_kalman_filter_matches_python():
    rng = np.random.default_rng(1)
    for trial in range(200):
        n = int(rng.integers(2, 12)); pp = int(rng.integers(1, min(n, 6) + 1)); smpl = int(rng.integers(1, 120))
        T = _stable(rng, n); Rm = rng.normal(size=(n, max(pp, 2))); QQ = Rm @ Rm.T
        z = np.sort(rng.choice(n, pp, replace=False))
        H = np.diag(rng.uniform(0, 0.1, pp)) if trial % 3 else np.zeros((pp, pp))
        P = np.eye(n) * rng.uniform(0.5, 3) if trial % 7 else np.zeros((n, n))     # singular F at t=0 if H=0
        a = 0.1 * rng.normal(size=n); Y = rng.normal(size=(pp, smpl))
        kw = dict(presample=int(rng.integers(0, 3)), return_lik=True, riccati_tol=[1e-6, 1e-12, 0.0][trial % 3])
        L1, l1 = _python(kalman.kalman_filter, Y, a, P, T, QQ, H, z, **kw)
        L2, l2 = kalman.kalman_filter(Y, a, P, T, QQ, H, z, **kw)
        np.testing.assert_array_equal(l2, l1)
        assert L2 == L1 or (np.isnan(L1) and np.isnan(L2))


@pytest.mark.parametrize("missing", [False, True])
def test_smoother_matches_python(missing):
    rng = np.random.default_rng(2 + missing)
    for trial in range(60):
        mm = int(rng.integers(2, 9)); pp = int(rng.integers(1, min(mm, 4) + 1)); smpl = int(rng.integers(3, 80))
        ne = int(rng.integers(1, 4))                  # fewer shocks than observables: singular cases too
        T = _stable(rng, mm)
        Z = np.zeros((pp, mm)); Z[np.arange(pp), rng.choice(mm, pp, replace=False)] = 1
        R = rng.normal(size=(mm, ne)); Q = np.diag(rng.uniform(0.5, 2, ne))
        H = np.diag(rng.uniform(0, 0.1, pp)) if trial % 2 else np.zeros((pp, pp))
        Y = rng.normal(size=(pp, smpl))
        if missing:
            Y[rng.random(Y.shape) < 0.2] = np.nan
        di = [np.where(~np.isnan(Y[:, t]))[0] for t in range(smpl)]
        Pst = linalg.solve_discrete_lyapunov(T, R @ Q @ R.T)
        args = (T, Z, R, Q, H, None, Pst, Y, di, int(rng.integers(1, 4)), 1e-10, 1e-6, bool(trial % 2), trial % 4 < 2, True)
        o1 = _python(smoother._smoother_multivariate, *args)
        o2 = smoother._smoother_multivariate(*args)
        if isinstance(o1, int):
            assert o1 == o2
            continue
        for k, x in o1.items():
            if x is None:
                assert o2[k] is None
            else:
                np.testing.assert_array_equal(o2[k], x, err_msg=k)


def test_batched_simulation_matches_loop():
    """simulate_batch over R paths equals R calls of simulate; irf (batched) equals the per-replication loop."""
    rng = np.random.default_rng(3)
    n, nx, nu = 7, 3, 2
    for order in (1, 2, 3):
        dr = dict(order=order, ys=rng.normal(size=n), order_var=rng.permutation(n), state_var=np.sort(rng.choice(n, nx, replace=False)),
                  ghx=0.3 * rng.normal(size=(n, nx)), ghu=rng.normal(size=(n, nu)), ghxx=0.1 * rng.normal(size=(n, nx * nx)),
                  ghxu=0.1 * rng.normal(size=(n, nx * nu)), ghuu=0.1 * rng.normal(size=(n, nu * nu)), ghs2=rng.normal(size=(n, 1)),
                  ghxxx=0.01 * rng.normal(size=(n, nx ** 3)), ghxxu=0.01 * rng.normal(size=(n, nx * nx * nu)),
                  ghxuu=0.01 * rng.normal(size=(n, nx * nu * nu)), ghuuu=0.01 * rng.normal(size=(n, nu ** 3)),
                  ghxss=0.1 * rng.normal(size=(n, nx)), ghuss=0.1 * rng.normal(size=(n, nu)))
        for pruning in (False, True):
            sh = 0.05 * rng.normal(size=(4, 30, nu))
            yb = sim.simulate_batch(dr, sh, order=order, pruning=pruning)
            for r in range(4):
                np.testing.assert_allclose(yb[r], sim.simulate(dr, sh[r], order=order, pruning=pruning), rtol=1e-13, atol=1e-14)
                y = sim.simulate(dr, sh[r], order=order, pruning=pruning)
                # reference: the explicit np.kron recursion at order 2 without pruning
                if order == 2 and not pruning:
                    ys, ov, sv = dr["ys"], dr["order_var"], dr["state_var"]
                    x = np.zeros(nx); ref = np.empty((30, n))
                    for t in range(30):
                        u = sh[r, t]
                        ref[t, ov] = (ys[ov] + 0.5 * dr["ghs2"].ravel() + dr["ghx"] @ x + dr["ghu"] @ u
                                      + 0.5 * dr["ghxx"] @ np.kron(x, x) + 0.5 * dr["ghuu"] @ np.kron(u, u) + dr["ghxu"] @ np.kron(x, u))
                        x = ref[t, sv] - ys[sv]
                    np.testing.assert_allclose(y, ref, rtol=1e-12, atol=1e-13)


def test_missing_observations_kalman_filter_matches_python():
    rng = np.random.default_rng(4)
    for trial in range(150):
        n = int(rng.integers(2, 10)); pp = int(rng.integers(1, min(n, 5) + 1)); smpl = int(rng.integers(2, 100))
        T = _stable(rng, n); Rm = rng.normal(size=(n, pp + 1)); QQ = Rm @ Rm.T
        z = np.sort(rng.choice(n, pp, replace=False))
        H = np.diag(rng.uniform(0, 0.1, pp)) if trial % 3 else np.zeros((pp, pp))
        P = np.eye(n) * rng.uniform(0.5, 3); a = 0.1 * rng.normal(size=n); Y = rng.normal(size=(pp, smpl))
        nan = rng.random((smpl, pp)) < 0.25
        nan[int(rng.integers(0, smpl)):] = False
        di = [np.flatnonzero(~nan[t]) for t in range(smpl)]
        rows = np.flatnonzero(nan.any(axis=1))
        nmm = int(rows[-1]) + 1 if len(rows) else 0
        kw = dict(data_index=di, no_more_missing=nmm, return_lik=True, riccati_tol=[1e-6, 1e-12, 0.0][trial % 3])
        L1, l1 = _python(kalman.kalman_filter, Y, a, P, T, QQ, H, z, **kw)
        L2, l2 = kalman.kalman_filter(Y, a, P, T, QQ, H, z, **kw)
        np.testing.assert_array_equal(l2, l1)
        assert L2 == L1 or (np.isnan(L1) and np.isnan(L2))


@pytest.mark.parametrize("layout", ["C", "F", "slice"])
def test_simulation_kernel_matches_python(layout, monkeypatch):
    """Orders 1 and 2 (with and without pruning), one or several paths, decision rules stored in C order, Fortran
    order or as non-contiguous views (those run the Python code): the kernel multiplies by the same views numpy does,
    bit for bit."""
    monkeypatch.setenv("PYDYN_REGROUP", "0")          # the regrouped orders 2 and 3: tests/test_simulate_regroup.py
    rng = np.random.default_rng(5)

    def store(a):
        if layout == "F":
            return np.asfortranarray(a)
        if layout == "slice":
            big = np.zeros((a.shape[0], 2 * a.shape[1] + 1))
            big[:, ::2][:, :a.shape[1]] = a
            return big[:, ::2][:, :a.shape[1]]
        return np.ascontiguousarray(a)
    for trial in range(40):
        n = int(rng.integers(1, 8)); nx = int(rng.integers(0, n + 1)); ne = int(rng.integers(1, 4))
        R = int(rng.integers(1, 4)); T = int(rng.integers(2, 50))
        dr = dict(order=2, ys=rng.normal(size=n), order_var=rng.permutation(n), state_var=np.sort(rng.choice(n, nx, replace=False)),
                  ghx=store(0.4 * rng.normal(size=(n, nx))), ghu=store(rng.normal(size=(n, ne))),
                  ghxx=store(0.05 * rng.normal(size=(n, nx * nx))), ghxu=store(0.05 * rng.normal(size=(n, nx * ne))),
                  ghuu=store(0.05 * rng.normal(size=(n, ne * ne))), ghs2=rng.normal(size=(n, 1)))
        sh = 0.3 * rng.normal(size=(R, T, ne)); y0 = dr["ys"] + 0.1 * rng.normal(size=(R, n))
        for order in (1, 2):
            for pruning in (False, True):
                a = sim.simulate_batch(dr, sh, order=order, pruning=pruning, y0=y0)
                b = _python(sim.simulate_batch, dr, sh, order=order, pruning=pruning, y0=y0)
                np.testing.assert_array_equal(a, b)


def test_baxter_king_filter_matches_python():
    from pydyn import moments
    rng = np.random.default_rng(6)
    for nv in (1, 2, 5):
        y = rng.normal(size=(300, nv)).cumsum(axis=0)
        np.testing.assert_array_equal(moments.baxter_king_filter(y), _python(moments.baxter_king_filter, y))
    y = rng.normal(size=200)
    np.testing.assert_array_equal(moments.baxter_king_filter(y, 4, 20, 8), _python(moments.baxter_king_filter, y, 4, 20, 8))


def test_posterior_moments_batch_matches_per_series():
    import warnings
    from pydyn import posterior as P
    rng = np.random.default_rng(7)
    for trial in range(120):
        n = int(rng.integers(1, 500)); T = int(rng.integers(1, 12))
        X = rng.normal(size=(n, T)) * rng.uniform(0.1, 1e3) + rng.normal() * 1e2
        if trial % 10 == 0:
            X[:, 0] = 3.0
        if trial % 13 == 0 and n > 3:
            X[rng.integers(0, n), -1] = np.nan
        sig = [0.9, 0.8, 0.95][trial % 3]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            B = P.posterior_moments_batch(X, sig)
            for t in range(T):
                o = P.posterior_moments(X[:, t], sig)
                for k in ("mean", "median", "variance"):
                    np.testing.assert_array_equal(B[k][t], o[k])
                np.testing.assert_array_equal(B["hpd"][t], o["hpd"])
                np.testing.assert_array_equal(B["deciles"][t], o["deciles"])


@pytest.mark.parametrize("octave", [False, True])
def test_conditional_likelihood_matches_python(octave):
    from pydyn import estimation, reflapack as rl
    if octave and not rl.available():
        pytest.skip("no reference BLAS/LAPACK")
    rng = np.random.default_rng(8)
    E = estimation.Estimation.__new__(estimation.Estimation)
    E._groups = {"cn": [], "cx": []}
    E.missing = False
    E.options = {"heteroskedastic_filter": False}

    def run(*args):
        try:
            return E._conditional_minus_loglik(*args, return_lik=True)
        except estimation._Rejected as exc:
            return str(exc)
    for trial in range(200):
        n = int(rng.integers(2, 10)); pp = int(rng.integers(1, min(n, 4) + 1)); smpl = int(rng.integers(1, 150))
        T = _stable(rng, n); R = rng.normal(size=(n, pp)); z = np.sort(rng.choice(n, pp, replace=False))
        A = rng.normal(size=(pp, pp)); Q = A @ A.T + 0.1 * np.eye(pp)
        args = (T, R, Q, np.zeros((pp, pp)), z, rng.normal(size=(pp, smpl)), int(rng.integers(0, 4)))
        with rl.octave_exact(octave):
            r1, r0 = run(*args), _python(run, *args)
        if isinstance(r0, str):
            assert r1 == r0
        else:
            assert r1[0] == r0[0]
            np.testing.assert_array_equal(r1[1], r0[1])


@pytest.mark.parametrize("steady_tail", [False, True])
def test_heteroskedastic_kalman_filter_matches_python(steady_tail):
    """A (n, n, smpl + 1) covariance path: Dynare never switches to the steady-state gain; with ``steady_tail`` the
    switch is allowed once the path stays constant. Kernel and Python agree bit for bit either way."""
    rng = np.random.default_rng(9 + steady_tail)
    switched = 0
    for trial in range(80):
        n = int(rng.integers(2, 9)); pp = int(rng.integers(1, min(n, 4) + 1)); smpl = int(rng.integers(2, 150))
        T = _stable(rng, n); Rm = rng.normal(size=(n, pp + 1)); base = Rm @ Rm.T
        QQ = np.repeat(base[:, :, None], smpl + 1, axis=2)
        for t in rng.choice(smpl + 1, size=int(rng.integers(0, 4)), replace=False):
            QQ[:, :, t] *= rng.uniform(0.2, 3.0)                 # a few periods with other variances
        z = np.sort(rng.choice(n, pp, replace=False)); H = np.diag(rng.uniform(0.01, 0.1, pp))
        P = np.eye(n); a = np.zeros(n); Y = rng.normal(size=(pp, smpl))
        di = None
        if trial % 3 == 0:
            nan = rng.random((smpl, pp)) < 0.2
            nan[smpl // 2:] = False
            di = [np.flatnonzero(~nan[t]) for t in range(smpl)]
        kw = dict(return_lik=True, steady_tail=steady_tail, data_index=di,
                  no_more_missing=0 if di is None else smpl // 2)
        L1, l1 = _python(kalman.kalman_filter, Y, a, P, T, QQ, H, z, **kw)
        L2, l2 = kalman.kalman_filter(Y, a, P, T, QQ, H, z, **kw)
        np.testing.assert_array_equal(l2, l1)
        assert L2 == L1
        if steady_tail:
            L0 = kalman.kalman_filter(Y, a, P, T, QQ, H, z, return_lik=False, data_index=di,
                                      no_more_missing=kw["no_more_missing"])
            switched += L0 != L2
            assert abs(L0 - L2) < 1e-4 * max(1.0, abs(L0))       # the steady-state approximation only
    assert not steady_tail or switched > 0


def test_lyap_backsub_numpy_matches_python():
    """kalman._lyap_backsub on numpy's arithmetic: the kernel equals the Python function bit for bit, for Schur factors of
    several layouts (Fortran order as scipy returns them, C order, views of larger matrices), real and complex blocks."""
    rng = np.random.default_rng(7)
    n_kernel = 0
    for trial in range(300):
        n = int(rng.integers(1, 22))
        A = rng.normal(size=(n, n))
        A *= rng.uniform(0.3, 0.99) / max(abs(np.linalg.eigvals(A)))
        T, U = linalg.schur(A, output="real")
        if trial % 5 == 0:                                     # triangular: real blocks only
            T = np.triu(T)
        nk = 0 if trial % 3 else int(rng.integers(0, n))
        Bm = rng.normal(size=(n, n))
        Bm = Bm + Bm.T
        layout = trial % 4
        ST = [T, np.ascontiguousarray(T), np.pad(T, 2, constant_values=0.5)[2:-2, 2:-2], T.copy(order="F")][layout]
        Bs = [Bm, np.asfortranarray(Bm), np.ascontiguousarray(Bm), Bm][layout]
        for exact_zero in (False, True):
            ref = _python(kalman._lyap_backsub, ST, Bs, nk, exact_zero, 1e-15)
            got = _ckernel.lyap_backsub_np(ST, Bs, nk, exact_zero, 1e-15)
            assert got is not None
            n_kernel += 1
            assert ref.tobytes() == got.tobytes(), (trial, n, nk, layout)
    assert n_kernel == 600


def test_lyap_backsub_numpy_singular_falls_back():
    T = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert _ckernel.lyap_backsub_np(T, np.eye(2), 0, True, 1e-15) is None       # I - T t22 is singular


def test_log_vec_matches_python():
    from pydyn import reflapack
    rng = np.random.default_rng(3)
    x = np.concatenate([np.exp(rng.normal(0, 30, 5000)), [0.0, -0.0, -1.0, np.nan, np.inf, 5e-324, 1.0]])
    got = reflapack.log(x)
    ref = _python(reflapack.log, x)
    assert got.tobytes() == ref.tobytes()
    assert reflapack.log(x[:5006].reshape(-1, 2)).shape == (2503, 2)


def test_mt_init_by_array_matches_python():
    from pydyn import octave_rng
    rng = np.random.default_rng(5)
    for t in range(200):
        key = [int(x) for x in rng.integers(0, 2 ** 32, size=int(rng.integers(1, 700 if t % 40 == 0 else 9)))]
        if t < 5:
            key = [t]
        got = octave_rng.init_by_array(key)
        ref = _python(octave_rng.init_by_array, key)
        assert got.dtype == ref.dtype == np.uint32 and got.tobytes() == ref.tobytes()


def test_np_solve_matches_numpy():
    rng = np.random.default_rng(11)
    for t in range(300):
        n = int(rng.integers(1, 30))
        k = int(rng.integers(1, 9))
        A = rng.normal(size=(n, n))
        B = rng.normal(size=(n, k)) if t % 2 else rng.normal(size=n)
        if t % 4 == 0:
            A = np.asfortranarray(A)
        if t % 5 == 0:
            A = A.T
        if t % 7 == 0 and B.ndim == 2:
            B = np.asfortranarray(B)
        got = _ckernel.np_solve(A, B)
        ref = np.linalg.solve(A, B)
        assert got is not None and got.tobytes() == ref.tobytes() and got.shape == ref.shape
        assert got.strides == ref.strides, (got.strides, ref.strides)
    assert _ckernel.np_solve(np.zeros((3, 3)), np.ones(3)) is None


def test_schur_sorted_matches_scipy():
    """kalman._schur_sorted (dgees called directly, workspace size cached) against scipy.linalg.schur, bit for bit."""
    rng = np.random.default_rng(2)
    for t in range(300):
        n = int(rng.integers(2, 25))
        A = rng.normal(size=(n, n))
        if t % 3 == 0:
            A = np.asfortranarray(A)
        A *= rng.uniform(0.2, 1.3) / max(abs(np.linalg.eigvals(A)))
        thr = float(rng.uniform(0.5, 1.2))
        T1, U1, k1 = linalg.schur(A, output="real", sort=lambda re, im: np.hypot(re, im) > thr)
        T2, U2, k2 = kalman._schur_sorted(A, thr)
        assert k1 == k2 and T1.tobytes() == T2.tobytes() and U1.tobytes() == U2.tobytes()
        assert T1.strides == T2.strides and U1.strides == U2.strides
    A = np.eye(3)
    A[1, 1] = np.nan                                  # non-finite: scipy's own error
    with pytest.raises(ValueError):
        kalman._schur_sorted(A, 1.0)


def test_block_diag2_matches_scipy():
    rng = np.random.default_rng(1)
    for t in range(100):
        a = rng.normal(size=(int(rng.integers(1, 6)), int(rng.integers(1, 6))))
        b = rng.normal(size=(int(rng.integers(1, 6)), int(rng.integers(1, 6))))
        if t % 3 == 0:
            a = np.asfortranarray(a)
        r1, r2 = linalg.block_diag(a, b), kalman._block_diag2(a, b)
        assert r1.tobytes() == r2.tobytes() and r1.strides == r2.strides and r1.dtype == r2.dtype


def test_index_set_helpers_match_numpy():
    rng = np.random.default_rng(0)
    for t in range(300):
        npf = int(rng.integers(1, 20))
        idx = rng.choice(npf, size=int(rng.integers(0, npf + 1)), replace=False)
        assert np.array_equal(np.setdiff1d(np.arange(npf), idx), kalman._not_in(npf, idx))
        assert kalman._not_in(npf, idx).dtype == np.setdiff1d(np.arange(npf), idx).dtype
        mf = rng.choice(npf, size=int(rng.integers(1, npf + 1)), replace=False)
        order = rng.permutation(npf)
        assert np.array_equal(np.isin(order, mf), kalman._isin_range(order, mf, npf))
    assert kalman._not_in(4, []).tolist() == [0, 1, 2, 3]


def test_kalman_kernel_refuses_arrays_of_another_size():
    """An augmented state (a, P) with un-augmented T and QQ was read out of bounds."""
    import numpy as np
    import pytest
    from pydyn import _ckernel
    if _ckernel.lib() is None:
        pytest.skip("no compiled kernels")
    n, pp, T = 3, 2, 5
    ok = dict(Y=np.ones((pp, T)), a=np.zeros(n), P=np.eye(n), T=0.5 * np.eye(n), QQ=np.eye(n), H=np.eye(pp), z=np.array([0, 1]),
              kalman_tol=1e-10, riccati_tol=1e-6)
    assert _ckernel.kalman_filter(**ok)[0] == 0
    for bad in (dict(a=np.zeros(5), P=np.eye(5)), dict(QQ=np.eye(5)), dict(z=np.array([0, 3])), dict(QQ=np.zeros((n, n, T)))):
        with pytest.raises(ValueError, match="kalman_filter"):
            _ckernel.kalman_filter(**{**ok, **bad})


# ---------------------------------------------------------------------------------------------- Octave mode
needs_reference = pytest.mark.skipif(not __import__("pydyn.reflapack", fromlist=["x"]).available(), reason="no reference BLAS/LAPACK")


def _same_bits(a, b):
    """Equal shapes, NaN at the same places, the same bits elsewhere (the sign of a zero included)."""
    if a is None or b is None:
        return a is b
    a, b = np.asarray(a, float), np.asarray(b, float)
    nan = np.isnan(a)
    return a.shape == b.shape and np.array_equal(nan, np.isnan(b)) and a[~nan].tobytes() == b[~nan].tobytes()


def test_inv_det_rcond_dispatch_matches_python():
    """octave_la.inv_det_rcond through the kernel: the values, None and the memory layout of the Python code, singular and triangular
    matrices and orders above KMAX included."""
    from pydyn import octave_la as ola
    rng = np.random.default_rng(20)
    with np.errstate(all="ignore"):
        for i in range(1400):
            n = int(rng.integers(1, 9)) if i % 100 else [1, 33, 40, 32][(i // 100) % 4]
            M = rng.normal(size=(n, n)) * 10.0 ** rng.integers(-6, 6)
            kind = i % 7
            if kind == 0:
                M = M @ M.T
                M = (M + M.T) / 2
            elif kind == 1:
                M = M + M.T
            elif kind == 2:
                M = np.diag(np.diag(M))
            elif kind == 3:
                M = np.triu(M)
            elif kind == 4:
                M = np.tril(M)
            elif kind == 5 and n:
                M[:, 0] = M[:, -1]
            elif n:
                M[0] = 0
            if kind == 0 and i % 2 and n > 2:                          # block diagonal: zeros of either sign in the inverse
                k = n // 2
                M[:k, k:] = 0; M[k:, :k] = 0
            for want_inv in (True, False):
                for shared in (True, False):
                    a, b = ola.inv_det_rcond(M, want_inv, shared), ola._inv_det_rcond_py(M, want_inv, shared)
                    assert all(_same_bits(x, y) for x, y in zip(a, b)), (i, n, kind, a, b)
                    if a[2] is not None:
                        assert a[2].flags.c_contiguous == b[2].flags.c_contiguous


@needs_reference
def test_mtimes_kernel_matches_reference_blas():
    from pydyn import reflapack as rl
    rng = np.random.default_rng(21)

    def layout(M, k):
        if k == 1:
            return np.asfortranarray(M)
        if k == 2:
            big = np.zeros((2 * M.shape[0], 3 * M.shape[1]))
            big[::2, ::3] = M
            return big[::2, ::3]
        if k == 3:
            return np.ascontiguousarray(M[::-1, ::-1])[::-1, ::-1]
        M = np.ascontiguousarray(M).copy()
        M.flags.writeable = k == 0
        return M
    with rl.octave_exact(), np.errstate(all="ignore"):
        for i in range(4000):
            m, n, p = (int(x) for x in (rng.integers(0, 9, 3) if i % 20 else rng.integers(1, 50, 3)))
            A, B = rng.normal(size=(m, n)), rng.normal(size=(n, p))
            for M in (A, B):
                if i % 3 == 0:
                    M[rng.random(M.shape) < 0.3] = 0
                if i % 7 == 0:
                    M[rng.random(M.shape) < 0.05] = rng.choice([np.inf, -np.inf, np.nan, -0.0])
            ta, tb = bool(i & 1), bool(i & 2)
            A, B = layout(A.T if ta else A, int(rng.integers(5))), layout(B.T if tb else B, int(rng.integers(5)))
            x, y = rl.mtimes(A, B, ta=ta, tb=tb), _python(rl.mtimes, A, B, ta=ta, tb=tb)
            assert _same_bits(x, y), (m, n, p, ta, tb)
            assert (x.flags.f_contiguous, x.flags.c_contiguous) == (y.flags.f_contiguous, y.flags.c_contiguous)


@needs_reference
def test_kalman_filter_octave_mode_matches_python():
    """Octave mode, observed states in any order, with and without zflag (the covariance update sums over the states in their order)."""
    from pydyn import reflapack as rl
    rng = np.random.default_rng(22)
    with rl.octave_exact():
        for trial in range(150):
            n = int(rng.integers(1, 14)); pp = int(rng.integers(1, min(n, 6) + 1)); smpl = int(rng.integers(1, 60))
            T = _stable(rng, n); Rm = rng.normal(size=(n, pp + 1)); QQ = Rm @ Rm.T
            z = rng.choice(n, pp, replace=False)
            H = np.diag(rng.uniform(0, 0.1, pp)) if trial % 3 else np.zeros((pp, pp))
            P = np.eye(n) * rng.uniform(0.5, 3) if trial % 7 else np.zeros((n, n)); a = 0.1 * rng.normal(size=n)
            Y = rng.normal(size=(pp, smpl))
            kw = dict(return_lik=True, riccati_tol=[1e-6, 1e-12, 0.0][trial % 3], zflag=bool(trial % 4))
            if trial % 2:
                nan = rng.random((smpl, pp)) < 0.25
                nan[int(rng.integers(0, smpl)):] = False
                rows = np.flatnonzero(nan.any(axis=1))
                kw.update(data_index=[np.flatnonzero(~nan[t]) for t in range(smpl)],
                          no_more_missing=int(rows[-1]) + 1 if len(rows) else 0)
            L1, l1 = _python(kalman.kalman_filter, Y, a, P, T, QQ, H, z, **kw)
            L2, l2 = kalman.kalman_filter(Y, a, P, T, QQ, H, z, **kw)
            assert _same_bits(l1, l2) and _same_bits(L1, L2)


@needs_reference
def test_stationary_smoother_octave_mode_matches_python():
    from pydyn import reflapack as rl
    rng = np.random.default_rng(23)
    codes = set()
    with rl.octave_exact(), np.errstate(all="ignore"):
        for trial in range(150):
            mm = int(rng.integers(1, 14)); pp = int(rng.integers(1, min(mm, 5) + 1)); smpl = int(rng.integers(1, 50))
            ne = int(rng.integers(1, 5))
            T = _stable(rng, mm)
            if trial % 3 == 0:
                T[:, rng.integers(0, mm)] = 0
            Z = np.zeros((pp, mm)); Z[np.arange(pp), rng.choice(mm, pp, replace=False)] = 1
            R = rng.normal(size=(mm, ne)); Q = np.diag(rng.uniform(0.5, 2, ne))
            H = np.diag(rng.uniform(0, 0.1, pp)) if trial % 4 else np.zeros((pp, pp))
            Y = rng.normal(size=(pp, smpl))
            if trial % 2:
                Y[rng.random(Y.shape) < 0.2] = np.nan
            if trial % 50 == 49:
                Y[0, 0] = np.inf
            di = [np.where(~np.isnan(Y[:, t]))[0] for t in range(smpl)]
            P = np.zeros((mm, mm)) if trial % 7 == 0 else linalg.solve_discrete_lyapunov(T, R @ Q @ R.T)
            args = (T, Z, R, Q, H, P, Y, di, int(rng.integers(1, 4)), 1e-10, bool(trial % 2), trial % 4 < 2,
                    rng.normal(size=mm) if trial % 3 == 0 else None, None)
            o1 = smoother._smoother_stationary_exact(*args, _python=True)
            o2 = smoother._smoother_stationary_exact(*args)
            codes.add(o1 if isinstance(o1, int) else 0)
            if isinstance(o1, int):
                assert o1 == o2
            else:
                assert all(_same_bits(o1[k], o2[k]) for k in o1), trial
    assert codes == {0, 422}


@needs_reference
def test_first_order_simulation_octave_mode_matches_python():
    from pydyn import reflapack as rl
    rng = np.random.default_rng(24)
    with rl.octave_exact():
        for i in range(60):
            n = int(rng.integers(1, 8)); nx = int(rng.integers(1, n + 1)); ne = int(rng.integers(1, 4))
            dr = dict(order=1, ys=rng.normal(size=n), order_var=rng.permutation(n), state_var=rng.choice(n, nx, replace=False),
                      ghx=0.4 * rng.normal(size=(n, nx)), ghu=rng.normal(size=(n, ne)))
            sh = rng.normal(size=(int(rng.integers(1, 3)), int(rng.integers(1, 40)), ne)); y0 = rng.normal(size=n) if i % 2 else None
            assert _same_bits(sim.simulate_batch(dr, sh, y0=y0), _python(sim.simulate_batch, dr, sh, y0=y0))


@needs_reference
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_full_analytic_hessian_filter_octave_mode_matches_python():
    from pydyn import analytic_derivation_octave as ado, analytic_hessian as ah, reflapack as rl
    rng = np.random.default_rng(25)
    used = 0
    with rl.octave_exact():
        for i in range(40):
            mm = int(rng.integers(1, 7)); pp = int(rng.integers(1, min(3, mm) + 1)); k = int(rng.integers(1, 5))
            smpl = int(rng.integers(1, 30)); nc, nv = k * (k + 1) // 2, mm * (mm + 1) // 2
            T = _stable(rng, mm); R = rng.normal(size=(mm, pp + 1)); QQ = R @ R.T
            H = np.diag(rng.uniform(0.1, 1, pp)) if i % 2 else np.zeros((pp, pp))

            def g(*s):
                return 0.1 * rng.normal(size=s)

            def sy(n, *r):
                x = g(n, n, *r)
                return x + np.swapaxes(x, 0, 1)
            D = dict(k=k, DT=g(mm, mm, k), DYss=g(mm, k), DOm=sy(mm, k), DH=sy(pp, k), DP=sy(mm, k), D2T=g(mm * mm, nc),
                     D2Yss=g(mm, k, k), D2Om=g(nv, nc), D2H=g(pp, pp, k, k), D2P=g(nv, nc))
            args = (rng.normal(size=(pp, smpl)), rng.normal(size=mm), 2 * np.eye(mm), T, QQ, H, rng.choice(mm, pp, replace=False),
                    D, 1e-10, [1e-6, 1e-1][i % 2], int(rng.integers(0, 6)), False, bool(i % 3))
            a, b = _python(ah.multivariate_filter_full, *args), ah.multivariate_filter_full(*args)
            assert a[0] == b[0] and _same_bits(a[1], b[1]) and _same_bits(a[2], b[2]), i
            a, b = _python(ado.multivariate_filter, *args), ado.multivariate_filter(*args)       # the score only
            assert a[0] == b[0] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]), i
            used += _ckernel.ad_filter(*args[:11], lambda: args[-1], True) is not None
    assert used > 30


@needs_reference
def test_stacked_products_match_python():
    from pydyn import analytic_derivation_octave as ado, reflapack as rl
    rng = np.random.default_rng(26)
    with rl.octave_exact():
        for i in range(2000):
            q, m, n, p = int(rng.integers(1, 5)), *(int(x) for x in rng.integers(1, 9, 3))
            if i % 40 == 0:
                n = 0
            if i % 41 == 0:
                n, p = 20, 30
            A = rng.normal(size=[(m, n), (q, m, n), (1, m, n)][i % 3]); B = rng.normal(size=[(n, p), (q, n, p)][i % 2])
            A[rng.random(A.shape) < 0.2] = 0
            if i % 5 == 1:
                B = np.swapaxes(np.swapaxes(B, -1, -2).copy(), -1, -2)
            if i % 5 == 2:
                A = np.repeat(A, 2, axis=-1)[..., ::2]
            if i % 5 == 3:
                B = np.repeat(B, 2, axis=-2)[..., ::2, :]
            x, y = ado._sq(A, B), _python(ado._sq, A, B)
            assert _same_bits(x, y), (i, A.shape, B.shape)


@pytest.mark.parametrize("octave", [False, True])
def test_univariate_filter_matches_python(octave):
    """Both arithmetic modes; missing observations, negative and tiny variances, general Z, layouts of the inputs, a covariance path."""
    from pydyn import reflapack as rl
    if octave and not rl.available():
        pytest.skip("no reference BLAS/LAPACK")
    rng = np.random.default_rng(27 + octave)
    used = nans = 0
    with rl.octave_exact(octave), np.errstate(all="ignore"):
        for trial in range(300):
            n = int(rng.integers(1, 14)); pp = int(rng.integers(1, min(n, 6) + 1)); smpl = int(rng.integers(1, 70))
            T = _stable(rng, n); Rm = rng.normal(size=(n, int(rng.integers(1, pp + 2)))); QQ = Rm @ Rm.T
            Z = np.zeros((pp, n)); Z[np.arange(pp), rng.choice(n, pp, replace=False)] = 1
            if trial % 4 == 0:
                Z = rng.normal(size=(pp, n))
            Hd = rng.uniform(0, 0.1, pp) if trial % 3 else np.zeros(pp)
            if trial % 11 == 0:
                Hd = Hd - 0.5
            P = np.eye(n) * rng.uniform(0.5, 3) if trial % 7 else np.zeros((n, n))
            order = [lambda x: x, np.asfortranarray][trial % 2]
            T, QQ, P = order(T), [np.asfortranarray, lambda x: x][(trial // 2) % 2](QQ), order(P)
            kw = dict(return_lik=True, riccati_tol=[1e-6, 1e-12, 1e-2][trial % 3], presample=int(rng.integers(0, 3)),
                      lik_matrix=trial % 2 == 0)
            if trial % 3 == 1:
                nan = rng.random((smpl, pp)) < 0.25
                nan[int(rng.integers(0, smpl)):] = False
                rows = np.flatnonzero(nan.any(axis=1))
                kw.update(data_index=[np.flatnonzero(~nan[t]) for t in range(smpl)],
                          no_more_missing=int(rows[-1]) + 1 if len(rows) else 0)
            if trial % 9 == 0:
                QQ = QQ[:, :, None] * rng.uniform(0.5, 2, smpl + 1)
            args = (rng.normal(size=(pp, smpl)), 0.1 * rng.normal(size=n), P, T, QQ, Hd, Z)
            L1, l1 = _python(kalman.univariate_kalman_filter, *args, **kw)
            L2, l2 = kalman.univariate_kalman_filter(*args, **kw)
            assert _same_bits(l1, l2) and _same_bits(L1, L2), trial
            nans += bool(np.isnan(L1))
            used += _ckernel.univariate_filter(*args, 1e-10, 1e-6, None, 0, octave, kalman.LOG2PI) is not None
    assert used == 300 and nans > 5


@pytest.mark.parametrize("octave", [False, True])
def test_kalman_filter_singular_period_matches_python(octave):
    """A forecast-error variance that becomes singular in the course of the sample: Inf, and the densities up to that period."""
    from pydyn import reflapack as rl
    if octave and not rl.available():
        pytest.skip("no reference BLAS/LAPACK")
    rng = np.random.default_rng(29)
    singular = rescaled = 0
    with rl.octave_exact(octave), np.errstate(all="ignore"):
        for trial in range(80):
            n = int(rng.integers(2, 8)); pp = int(rng.integers(1, min(n, 4) + 1)); smpl = int(rng.integers(5, 40))
            T = 0.5 * np.eye(n) if trial % 4 else _stable(rng, n)
            QQ = np.zeros((n, n)) if trial % 2 else np.diag(10.0 ** rng.uniform(-14, 2, n))
            P = np.diag(10.0 ** rng.uniform(-5, 4, n))
            z = np.sort(rng.choice(n, pp, replace=False)); Y = rng.normal(size=(pp, smpl))
            args = (Y, np.zeros(n), P, T, QQ, np.diag(10.0 ** rng.uniform(-12, 1, pp)) * (trial % 3 > 0), z)
            kw = dict(return_lik=True, riccati_tol=0.0, kalman_tol=1e-6)
            L1, l1 = _python(kalman.kalman_filter, *args, **kw)
            L2, l2 = kalman.kalman_filter(*args, **kw)
            assert _same_bits(l1, l2) and _same_bits(L1, L2), trial
            singular += bool(np.isinf(L1))
            rescaled += _ckernel.kalman_filter(*args, 1e-6, 0.0, octave=octave)[0] == 3 and not np.isinf(L1)
    assert singular > 5 and rescaled > 5


@needs_reference
def test_mldivide_and_rcond_kernel_match_python():
    import warnings
    from pydyn import reflapack as rl
    rng = np.random.default_rng(28)

    def run(f, *a, **k):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            x = f(*a, **k)
        return x, [str(m.message) for m in w if m.category is rl.OctaveSingularWarning]
    warned = 0
    with rl.octave_exact(), np.errstate(all="ignore"):
        for i in range(1500):
            n = int(rng.integers(2, 9)) if i % 50 else int(rng.integers(20, 90))
            A = rng.normal(size=(n, n)) * 10.0 ** rng.integers(-3, 4)
            kind = i % 10
            if kind == 1:
                A = A @ A.T; A = (A + A.T) / 2
            elif kind == 2:
                A = np.triu(A)
            elif kind == 3:
                A = np.tril(A)
            elif kind == 4:
                A[:, 0] = A[:, 1]
            elif kind == 5:
                A[:, 0] = A[:, 1] * (1 + 1e-15); A[0, 0] *= 1 + 1e-15
            elif kind == 6:
                B_ = A[:, :1]; A = B_ @ B_.T + 1e-14 * np.eye(n) * np.abs(A).max() ** 2; A = (A + A.T) / 2
            elif kind == 7:
                A = np.diag(np.diag(A)); A[0, 0] *= 1e-20
            elif kind == 8:
                A = A + A.T
            elif kind == 9:
                A[rng.integers(n), rng.integers(n)] = rng.choice([np.nan, 0.0])
            A = [np.ascontiguousarray, np.asfortranarray, lambda M: np.repeat(M, 2, axis=1)[:, ::2]][i % 3](A)
            if kind == 9 and np.isnan(A).any() and i % 4 < 2:
                continue                                     # dgelsd of a matrix with NaN: nothing to compare
            B = rng.normal(size=(n, int(rng.integers(1, 5)))) if i % 2 else rng.normal(size=n)
            typ = "upper" if kind == 2 and i % 4 == 0 else None
            for trans in (False, True):
                (x, w1), (y, w2) = run(rl.mldivide, A, B, trans=trans, typ=typ), run(_python, rl.mldivide, A, B, trans=trans, typ=typ)
                assert _same_bits(x, y) and w1 == w2, (i, kind, trans, w1, w2)
                assert (x.flags.c_contiguous, x.flags.f_contiguous) == (y.flags.c_contiguous, y.flags.f_contiguous)
                warned += len(w1)
            assert _same_bits(rl.rcond(A, typ), _python(rl.rcond, A, typ)), (i, kind)
    assert warned > 100


@needs_reference
def test_sylvester_doubling_octave_mode_matches_python():
    from pydyn import optimal_policy as op, reflapack as rl
    rng = np.random.default_rng(30)
    with rl.octave_exact(), np.errstate(all="ignore"):
        for i in range(200):
            n, m = (int(x) for x in rng.integers(1, 9, 2))
            g, h = rng.normal(size=(n, n)), rng.normal(size=(m, m))
            r = [0.9, 0.99, 1.3][i % 3]                                 # the last one diverges to Inf and NaN
            g, h = g * r / max(abs(np.linalg.eigvals(g))), h * r / max(abs(np.linalg.eigvals(h)))
            d = rng.normal(size=(n, m))
            g0, h0 = g.copy(), h.T.copy().T
            a, b = op._sylvester_doubling(d, g0, h0, 1e-8, 60), _python(op._sylvester_doubling, d, g, h, 1e-8, 60)
            assert _same_bits(a, b) and np.array_equal(g, g0) and np.array_equal(h, h0), i


@needs_reference
def test_initial_state_smoother_octave_mode_matches_python():
    """init_states: r_1 and N_1 of the smoother's recursions by the kernel, against the smoother's Python code (alphahat0 and V0
    determine them only through products: compared through those)."""
    from pydyn import init_states, reflapack as rl
    rng = np.random.default_rng(31)
    mt = rl.mtimes
    with rl.octave_exact():
        for trial in range(60):
            mm = int(rng.integers(1, 9)); pp = int(rng.integers(1, min(mm, 4) + 1)); smpl = int(rng.integers(1, 40)); ne = pp + 1
            T = _stable(rng, mm); Z = np.zeros((pp, mm)); Z[np.arange(pp), rng.choice(mm, pp, replace=False)] = 1
            R = rng.normal(size=(mm, ne)); Q = np.diag(rng.uniform(0.5, 2, ne)); H = np.diag(rng.uniform(0, 0.1, pp))
            Y = rng.normal(size=(pp, smpl)); Y[rng.random(Y.shape) < 0.2] = np.nan
            di = [np.where(~np.isnan(Y[:, t]))[0] for t in range(smpl)]
            P = linalg.solve_discrete_lyapunov(T, R @ Q @ R.T); a = rng.normal(size=mm)
            QQ = mt(mt(R, Q), np.ascontiguousarray(R.T))
            r, N = init_states.InitStates._forward_backward_compiled(T, Z, QQ, H, Y, di, 1e-10, a, P, mt(Q, R.T))
            o = smoother._smoother_stationary_exact(T, Z, R, Q, H, P, Y, di, 1, 1e-10, True, False, a, None, _python=True)
            assert _same_bits(0.0 + mt(P, mt(T, r, ta=True).ravel()).ravel(), o["alphahat0"])
            assert _same_bits(P - mt(mt(P, mt(mt(T, N, ta=True), T)), P), o["V0"])


def _outcome(f):
    """What a call gives, for a comparison bit for bit: arrays with shape, type, layout and bytes; errors with message, info and partial."""
    from pydyn.perturbation import BlanchardKahnError
    flat = []

    def add(v):
        if isinstance(v, (tuple, list)):
            for x in v:
                add(x)
        elif isinstance(v, np.ndarray):
            flat.append((v.shape, v.dtype.str, v.strides if min(v.shape, default=0) > 1 else None, v.tobytes()))
        else:
            flat.append(repr(v))
    try:
        add(f())
    except BlanchardKahnError as e:
        add(["Blanchard-Kahn", str(e), getattr(e, "info", None)] + sorted((e.partial or {}).items()))
    except (np.linalg.LinAlgError, ValueError) as e:
        add([type(e).__name__, str(e)])
    return flat


def test_first_order_solution_matches_python():
    """perturbation._solve_compiled against _solve_reduced: solutions, eigenvalues, gx and every failure, bit for bit."""
    from collections import Counter
    from pydyn import perturbation as pt
    rng = np.random.default_rng(21)
    seen = Counter()
    for t in range(2500):
        n = int(rng.integers(1, 8) if t % 3 else rng.integers(1, 45))
        k = int(rng.integers(0, 5))
        lag, lead = (rng.random(n) < rng.uniform(0, 1) * (rng.random() > .15) for _ in range(2))
        if t % 11 == 0:                                                     # no static variable
            lag = lag | ~lead
        f0 = rng.normal(size=(n, n)) + (3 + n ** .5) * np.eye(n) * rng.integers(0, 2)
        fm = rng.normal(size=(n, n)) * lag * rng.choice([.1, .4, 1., 3.])
        fp = rng.normal(size=(n, n)) * lead * rng.choice([.1, .4, 1., 3.])
        fu = rng.normal(size=(n, k))
        if t % 4 == 0:                                                      # many zeros
            m = rng.random((n, n)) < .6
            fm, fp, f0 = fm * m, fp * m, f0 * (m | np.eye(n, dtype=bool))
        if t % 31 == 0 and n > 1:                                           # a variable that appears nowhere, an empty equation
            f0[:, 0] = fm[:, 0] = 0
        if t % 37 == 0 and n > 1:
            f0[0] = fm[0] = fp[0] = 0
        if t % 41 == 0:
            f0[0, 0] = np.nan if t % 2 else np.inf
        if t % 7 == 0:                                                      # views of the whole Jacobian, as in the callers
            J = np.hstack([fm, f0, fp, fu])
            J = np.asfortranarray(J) if t % 2 else J
            fm, f0, fp, fu = J[:, :n], J[:, n:2 * n], J[:, 2 * n:3 * n], J[:, 3 * n:]
        qz = 1.0 + 1e-6 if t % 5 else 0.999999
        zt = None if t % 9 else 1e-2
        flags = (lag, lead) if t % 2 else (None, None)
        res = []
        missing = object()

        def compiled(ex=None):
            ex = {}
            r = pt._solve_compiled(fm, f0, fp, fu, *flags, qz, zt, ex)
            return missing if r is None else (r, ex["gx"])

        def python():
            ex = {}
            lg, ld = flags if flags[0] is not None else (np.any(fm != 0, axis=0), np.any(fp != 0, axis=0))
            return pt._solve_reduced(fm, f0, fp, fu, lg, ld, qz, zt, extras=ex), ex["gx"]
        with np.errstate(all="ignore"):
            res = [_outcome(compiled), _outcome(lambda: _python(python))]
        what = res[1][2].strip("(").split(",")[0] if res[1][0] == "'Blanchard-Kahn'" else res[1][0] if isinstance(res[1][0], str) else "solved"
        if res[0] == [repr(missing)]:
            seen["Python " + what] += 1
            assert what != "solved"
            continue
        seen[what] += 1
        assert res[0] == res[1], (t, n, k, what)
    assert all(seen[w] > 0 for w in ("solved", "3", "4", "5", "7", "Python 8", "Python 10")), seen


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_lyapunov_equation_matches_python():
    """kalman.lyapunov_symm and moments.lyapunov_symm: Schur step, unit roots left out, back substitution, layouts; bit for bit."""
    from pydyn import moments
    rng = np.random.default_rng(23)
    roots = 0
    for t in range(500):
        n = int(rng.integers(1, 30) if t % 3 else rng.integers(1, 5))
        a = _stable(rng, n)
        if t % 4 == 0:                                                       # zero columns, as a transition matrix has them
            a[:, rng.random(n) < .4] = 0
        if t % 5 == 0:                                                       # unit roots, as many as there are variables now and then
            k = int(rng.integers(1, n + 1))
            a = np.block([[np.eye(k), rng.normal(size=(k, n - k))], [np.zeros((n - k, k)), a[k:, k:]]])
        b = rng.normal(size=(n, n))
        b = b @ b.T
        if t % 7 == 0:
            a, b = np.asfortranarray(a), np.asfortranarray(b)
        if t % 11 == 0:
            big = np.zeros((2 * n, 2 * n))
            big[::2, :n] = a
            a = big[::2, :n]
        if t % 13 < 3:                                                       # b a page of a 3-d array (the derivatives of the covariance)
            page = np.zeros((n, n, 4), order="F" if t % 13 == 2 else "C") if t % 13 else np.zeros((3 * n, 2 * n))
            page = page[:, :, 1] if t % 13 else page[::3, ::2]
            page[:] = b
            b = page
        qz = 1 - 1e-6 if t % 2 else 1 + 1e-6

        def run(f):
            kalman._SCHUR_CACHE.clear()
            return f(a, b, qz)
        for f in (kalman.lyapunov_symm, moments.lyapunov_symm):
            x, y = _outcome(lambda: run(f)), _outcome(lambda: _python(run, f))
            assert x == y, (t, n, f)
        roots += kalman._schur_unit_first(a, 2 - qz)[2] > 0
    assert roots > 20
    u = np.diag([1.0, .5, .2])                                               # a unit root that stays in: a singular system
    kalman._SCHUR_CACHE.clear()
    assert _outcome(lambda: kalman.lyapunov_symm(u, np.eye(3))) == _outcome(lambda: _python(kalman.lyapunov_symm, u, np.eye(3)))
    # the decompositions kept do not change with what the callers do to theirs
    a = _stable(rng, 6)
    U, T, _ = kalman._schur_unit_first(a, 1.0)
    keep = U.tobytes(), T.tobytes()
    U[:] = T[:] = 0
    U, T, _ = kalman._schur_unit_first(a, 1.0)
    assert (U.tobytes(), T.tobytes()) == keep


def test_kalman_densities_match_python():
    """The sums of the densities (pydyn_kalman_lik) against kalman_filter's Python lines: presample, steady-state gain, missing data."""
    rng = np.random.default_rng(29)
    keep = _ckernel.kalman_lik
    for t in range(120):
        n, pp, T_ = int(rng.integers(2, 9)), int(rng.integers(1, 5)), int(rng.integers(1, 80))
        pp = min(pp, n)
        T, R = _stable(rng, n), rng.normal(size=(n, n))
        QQ = R @ R.T
        z = rng.permutation(n)[:pp]
        H = np.diag(rng.uniform(.1, 1, pp)) if t % 2 else np.zeros((pp, pp))
        Y = rng.normal(size=(pp, T_)) * 3
        P = kalman.lyapunov_symm(T, QQ)
        kw = dict(presample=int(rng.integers(0, T_ + 2)) if t % 3 == 0 else 0, return_lik=True)
        if t % 4 == 0:
            idx = [np.flatnonzero(rng.random(pp) < .8) for _ in range(T_)]
            kw.update(data_index=idx, no_more_missing=T_)
        got = kalman.kalman_filter(Y, np.zeros(n), P, T, QQ, H, z, **kw)
        _ckernel.kalman_lik = lambda *a: None
        try:
            ref = kalman.kalman_filter(Y, np.zeros(n), P, T, QQ, H, z, **kw)
        finally:
            _ckernel.kalman_lik = keep
        assert float(got[0]).hex() == float(ref[0]).hex() and got[1].tobytes() == ref[1].tobytes()
        assert type(got[0]) is type(ref[0])


def test_impulse_response_loop_matches_python():
    from pydyn.perturbation import FirstOrderSolution
    rng = np.random.default_rng(31)
    for t in range(200):
        n, k = int(rng.integers(1, 40)), int(rng.integers(1, 5))
        G, H = _stable(rng, n), rng.normal(size=(n, k))
        if t % 2:
            G = G * (rng.random(n) < .5)
        if t % 5 == 0:
            G = np.asfortranarray(G)
        s = FirstOrderSolution(*([None] * 7))
        s.G, s.H = G, H
        shock, periods = rng.normal(size=k), int(rng.integers(0, 50))
        assert _outcome(lambda: s.irf(shock, periods)) == _outcome(lambda: _python(s.irf, shock, periods))


def test_quick_condition_estimate_matches_careful_bounds():
    """octave_la.c: solves whose growth bound is known in advance give what the Python code gives, well and badly scaled."""
    from pydyn import octave_la as ola
    rng = np.random.default_rng(37)
    for t in range(600):
        n = int(rng.integers(2, 12))
        A = rng.normal(size=(n, n))
        F = A @ A.T + rng.choice([0, 1e-12, 1e-3, 1]) * np.eye(n) if t % 3 else A
        s = 10.0 ** rng.uniform(-9, 9, n) if t % 4 == 0 else np.ones(n) * 10.0 ** rng.uniform(-6, 6)
        F = F * np.outer(s, s)
        F = (F + F.T) / 2 if t % 3 else F
        assert _outcome(lambda: ola.inv_det_rcond(F, True, True)) == _outcome(lambda: ola._inv_det_rcond_py(F, True, True)), (t, n)


def test_products_follow_numpy_for_every_layout():
    """np_matmul of kalman.c against numpy's matmul: rows, columns, slices, pages of 3-d arrays (numpy copies operands without contiguous rows
    or columns before it calls the BLAS), vectors with a stride, dimensions of one."""
    import ctypes
    L = _ckernel.lib()
    rng = np.random.default_rng(41)

    def layout(A, kind):
        m, n = A.shape
        if kind == 0:
            return A
        if kind == 1:
            return np.asfortranarray(A)
        big, at = {2: ((m, n, 3), np.s_[:, :, 1]), 3: ((2, m, n), np.s_[1]), 4: ((2 * m, 3 * n), np.s_[::2, ::3]),
                   5: ((m + 2, n + 3), np.s_[1:m + 1, 2:n + 2])}[kind % 4 + 2]
        B = np.zeros(big, order="F" if kind > 5 else "C")
        B[at] = A
        return B[at]
    for t in range(6000):
        m, n, p = (int(rng.integers(1, 5) if rng.random() < .6 else rng.integers(1, 40)) for _ in range(3))
        A, B = layout(rng.normal(size=(m, n)), int(rng.integers(0, 10))), layout(rng.normal(size=(n, p)), int(rng.integers(0, 10)))
        if t % 9 == 0:
            A[rng.integers(m)] = 0
        C = np.empty((m, p))
        L.pydyn_c_matmul(m, n, p, A.ctypes.data, A.strides[0] // 8, A.strides[1] // 8, B.ctypes.data, B.strides[0] // 8, B.strides[1] // 8,
                         C.ctypes.data)
        ref = A @ B
        assert C.tobytes() == np.ascontiguousarray(ref).tobytes(), (m, n, p, A.strides, B.strides)
    assert ctypes.sizeof(ctypes.c_void_p) == 8


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("which", ["score", "hessian"])
def test_analytic_derivatives_default_mode_match_python(which):
    """The filters with analytic derivatives in numpy's arithmetic (_ckernels/analytic_derivation.c) against the Python code, whose products
    go to one BLAS routine or another by the layout of the operands: one parameter, one observable, one state included; the steady-state
    gain inside and outside the presample; singular variances."""
    from pydyn import analytic_derivation as ad, analytic_hessian as ah
    full = which == "hessian"
    f = ah.multivariate_filter_full if full else ad.multivariate_filter
    rng = np.random.default_rng(43)
    used = 0
    for i in range(150 if full else 400):
        mm = int(rng.integers(1, 9) if i % 5 else rng.integers(9, 30))
        pp = 1 if i % 4 == 0 else int(rng.integers(1, min(8, mm) + 1))
        k = 1 if i % 7 == 0 else int(rng.integers(1, 6))
        smpl, nc, nv = int(rng.integers(1, 40)), k * (k + 1) // 2, mm * (mm + 1) // 2
        T = _stable(rng, mm) * (rng.random(mm) < .7 if i % 3 == 0 else 1)
        R = rng.normal(size=(mm, pp + 1))
        QQ = R @ R.T
        H = np.diag(rng.uniform(0.1, 1, pp)) if i % 2 else np.zeros((pp, pp))

        def g(*s):
            return 0.1 * rng.normal(size=s)

        def sy(n):                                                           # symmetric pages, some of them zero, in the layout of the callers
            x = g(n, n, k) * (rng.random(k) < .8)
            x = x + np.swapaxes(x, 0, 1)
            return x if full else np.ascontiguousarray(np.moveaxis(x, 2, 0))
        if full:
            D = dict(k=k, DT=g(mm, mm, k), DYss=g(mm, k), DOm=sy(mm), DH=sy(pp), DP=sy(mm), D2T=g(mm * mm, nc), D2Yss=g(mm, k, k),
                     D2Om=g(nv, nc), D2H=g(pp, pp, k, k), D2P=g(nv, nc))
        else:
            D = dict(k=k, mm=mm, DT=g(k, mm, mm), DYss=g(k, mm), DOm=sy(mm), DH=sy(pp), DP=sy(mm))
        P = kalman.lyapunov_symm(T, QQ) if i % 2 else 2 * np.eye(mm)
        Y = rng.normal(size=(pp, smpl))
        if i % 29 == 0:                                                      # singular from the start
            P = np.zeros((mm, mm))
            H = np.zeros((pp, pp))
        args = (np.asfortranarray(Y) if i % 2 else Y, rng.normal(size=mm), P, T, QQ, H, rng.choice(mm, pp, replace=False), D, 1e-10,
                [1e-6, 1e-1, 3.0][i % 3], int(rng.integers(0, 12)), False, bool(i % 2))
        keep = {q: np.array(x) for q, x in D.items()}
        a, b = _outcome(lambda: _python(f, *args)), _outcome(lambda: f(*args))
        assert a == b, (i, mm, pp, k, smpl)
        assert all(np.array_equal(keep[q], D[q]) for q in keep)
        used += _ckernel.ad_filter_np(*args[:11], lambda: args[-1], full) is not None
    assert used > 0.9 * (150 if full else 400)
