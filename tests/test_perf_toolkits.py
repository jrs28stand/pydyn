"""The faster paths of the toolkits (default mode) against the code they replace: identification's collinearity checks, the parameter derivatives of the
pruned moments, the Sylvester equation of the first-order derivatives."""
import itertools
import warnings

import numpy as np
import pytest

from pydyn import identification as ident
from pydyn import params_derivs, pruned_moments, pruned_octave
from pydyn import reflapack as rl


def _jacobian(rng, t):
    p, q = int(rng.integers(1, 12)), int(rng.integers(0, 20)) * (t % 2)
    m = int(rng.integers(max(p + q - 2, 1), 3 * (p + q) + 3))
    X = rng.normal(size=(m, p + q)) * 10.0 ** rng.integers(-3, 4, p + q)
    if t % 5 == 0 and p > 2:
        X[:, 0] = X[:, 1] * 2
    if t % 7 == 0 and p > 3:
        X[:, 2] = X[:, 3] + 1e-9 * rng.normal(size=m) * np.abs(X[:, 3]).max()
    if t % 11 == 0 and q > 2 and p > 1:
        X[:, 1] = X[:, p:] @ rng.normal(size=q)
    if t % 13 == 0 and q > 2:
        X[:, -1] = X[:, -2]
    return X, p, q


def test_checks():
    rng = np.random.default_rng(0)
    for t in range(250):
        X, p, q = _jacobian(rng, t)
        flag = 2 if q else 1
        new = ident.checks(X, flag, None, None, p)
        with rl.ungrouped():
            old = ident.checks(X, flag, None, None, p)
        for k in old:
            a, b = np.asarray(new[k], float), np.asarray(old[k], float)
            if k in ("Mco", "Pco"):
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-13)
            else:
                np.testing.assert_array_equal(a, b, err_msg=k)


def test_checks_uses_the_quick_way(monkeypatch):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 40))
    monkeypatch.setattr(ident, "cosn_many", lambda Hs: pytest.fail("a least-squares problem for each cosine"))
    ident.checks(X, 2, None, None, 10)
    ident.checks(X[:, :10], 1, None, None, 10)


def test_bruteforce_picks_the_same_groups():
    rng = np.random.default_rng(1)
    for t in range(0, 250):
        X, p, _ = _jacobian(rng, t)
        X = X[:, :min(p, 6)]
        if X.shape[1] < 3:
            continue
        new = ident.bruteforce(X, 2, 1e-6)
        with rl.ungrouped():
            old = ident.bruteforce(X, 2, 1e-6)
        np.testing.assert_array_equal(new[1], old[1])
        for a, b in zip(new[0].ravel(), old[0].ravel()):
            np.testing.assert_array_equal(a, b)


def _rules(rng, x, u, y, extra, npar, order, ns):
    n = x + extra

    def draw(*s):
        return .3 * rng.normal(size=s)

    def symmetric(v, kind):
        dims = tuple({"x": x, "u": u}[k] for k in kind)
        T = v.reshape((n,) + dims)
        perms = [p for p in itertools.permutations(range(len(kind))) if all(kind[i] == kind[j] for i, j in enumerate(p))]
        return sum(T.transpose((0,) + tuple(i + 1 for i in p)) for p in perms).reshape(n, -1) / len(perms)
    states = np.arange(extra, n)
    dr = {"ys": draw(n), "order_var": rng.permutation(n), "ghx": draw(n, x)}
    dr["ghx"][states] *= .9 / np.abs(np.linalg.eigvals(dr["ghx"][states])).max()
    d = {"dghx": draw(n, x, npar)}
    for k, kind in {"ghu": "u", "ghxx": "xx", "ghxu": "xu", "ghuu": "uu", "ghxxx": "xxx", "ghxxu": "xxu", "ghxuu": "xuu", "ghuuu": "uuu",
                    "ghxss": "x", "ghuss": "u"}.items():
        m = np.prod([{"x": x, "u": u}[c] for c in kind])
        dr[k] = symmetric(draw(n, m), kind)
        d["d" + k] = np.stack([symmetric(draw(n, m), kind) for _ in range(npar)], axis=-1)
    dr["ghs2"], d["dghs2"] = draw(n, 1), draw(n, 1, npar)
    a = draw(u, u)
    d["dSigma_e"] = np.zeros((u, u, npar))
    for j in range(ns):
        b = draw(u, u)
        d["dSigma_e"][:, :, j] = b + b.T
    d.update(dYss=draw(n, npar), n_shock_params=ns)
    return dr, a @ a.T, states, rng.choice(n, y, replace=False), d


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("size", [(1, 1, 1, 1, 2, 1), (3, 2, 2, 2, 4, 2), (5, 3, 4, 4, 6, 3), (3, 1, 2, 0, 2, 0)])
def test_derivatives_of_the_pruned_moments(order, size, monkeypatch):
    monkeypatch.setattr(pruned_octave, "_SMALL", {})
    x, u, y, extra, npar, ns = size
    dr, S, states, obs, d = _rules(np.random.default_rng(order), x, u, y, extra, npar, order, ns)
    o = dict(qz_criterium=1 + 1e-6, lyapunov_complex_threshold=1e-15, lyapunov_doubling_tol=1e-16, schur_vec_tol=1e-11)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="this run reaches")
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        new = pruned_octave.pruned_system(dr, S, states, obs, order, 2, o, derivs=d)
        matrices = pruned_octave.pruned_system(dr, S, states, obs, order, 2, o, derivs=d, system="only")
        with rl.ungrouped():
            old = pruned_octave.pruned_system(dr, S, states, obs, order, 2, o, derivs=d, system=True)      # the big equation
    for k in ("A", "B", "C", "D", "Varinov", "dA", "dB", "dC", "dD", "dVarinov"):
        np.testing.assert_allclose(matrices[k], old[k], rtol=0, atol=1e-12 * max(np.abs(old[k]).max(), 1e-3), err_msg=k)
    for k in ("E_y", "Var_y", "Var_yi", "dE_y", "dVar_y", "dVar_yi"):
        a, b = np.asarray(new[k]), np.asarray(old[k])
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * np.abs(b).max(), err_msg=k)


def test_derivatives_refuse_unit_roots():
    dr, S, states, obs, d = _rules(np.random.default_rng(5), 3, 2, 2, 1, 2, 2, 1)
    dr["ghx"][states] = np.diag([1.0, .5, .2])
    o = dict(qz_criterium=1 + 1e-6, lyapunov_complex_threshold=1e-15, lyapunov_doubling_tol=1e-16, schur_vec_tol=1e-11)
    with pytest.raises(NotImplementedError, match="unit roots"):
        pruned_moments.derivatives(dr, S, states, obs, 2, 1, o, d)


def test_sylvester():
    rng = np.random.default_rng(2)
    n, s = 12, 7
    A, B, S, R = 3 * np.eye(n) + .1 * rng.normal(size=(n, n)), .1 * rng.normal(size=(n, n)), rng.normal(size=(s, s)), rng.normal(size=(4, n, s))
    S *= .95 / np.abs(np.linalg.eigvals(S)).max()
    R[2] = 0.0
    X = params_derivs._sylvester(A, B, S, R)
    K = np.kron(np.eye(s), A) + np.kron(S.T, B)
    np.testing.assert_allclose(X.transpose(0, 2, 1).reshape(4, -1).T, np.linalg.solve(K, R.transpose(0, 2, 1).reshape(4, -1).T), atol=1e-13)
    assert not X[2].any()


@pytest.mark.parametrize("all_moves", [False, True])
@pytest.mark.parametrize("limit", [10, 400])
def test_spectrum(all_moves, limit, monkeypatch):
    monkeypatch.setattr(ident, "_SCHUR_ALL", limit)
    rng = np.random.default_rng(4)
    nx, ni, ny, p, nsc = 20, 9, 3, 6, 2
    A = rng.normal(size=(nx, nx))
    A *= .9 / np.abs(np.linalg.eigvals(A)).max()
    q = rng.normal(size=(ni, ni))
    pr = dict(A=A, B=rng.normal(size=(nx, ni)), C=rng.normal(size=(ny, nx)), D=rng.normal(size=(ny, ni)), Varinov=q @ q.T)
    for k in list(pr):
        pr["d" + k] = rng.normal(size=pr[k].shape + (p,))
    pr["dVarinov"] = pr["dVarinov"] + pr["dVarinov"].swapaxes(0, 1)
    new, old = ident._SpectrumStack(p, 26), ident._SpectrumStack(p, 26)
    a = ident._spectrum_gram(pr, nsc, 50, all_moves, new)
    with rl.ungrouped():
        b = ident._spectrum_gram(pr, nsc, 50, all_moves, old)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-11 * np.abs(b).max())
    (K, rows), (L, rows2) = new.result(), old.result()
    assert rows == rows2
    np.testing.assert_allclose(K.T @ K, L.T @ L, rtol=0, atol=1e-11 * np.abs(b).max())
