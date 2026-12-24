"""pydyn.stacked_lu: the LU of the Newton steps of stacked problems against numpy's dense solution, SuperLU and the paths it replaces."""
import importlib

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import splu

from pydyn import _ckernel, reflapack, stacked_lu
from pydyn.stacked_lu import StackedLU, carry, solve_marked
from pydyn.steady import _rcond_sparse

pf = importlib.import_module("pydyn.perfect_foresight")
needs = pytest.mark.skipif(_ckernel.lib() is None, reason="compiled kernels not available")


def _stacked(rng, n, T, dens=0.25, scale=False):
    """Block tridiagonal: some exogenous processes, definitions, an anticipating part; the same pattern in every period."""
    P = [rng.random((n, n)) < dens / k for k in (2, 1, 2)]
    P[1] |= np.eye(n, dtype=bool)
    k = n // 4
    for q in range(3):
        P[q][:k] = False                                    # x_i(t) = rho x_i(t-1) + shock
    P[0][np.arange(k), np.arange(k)] = True
    P[1][np.arange(k), np.arange(k)] = True
    r, c = [], []
    for q in range(3):
        i, j = np.nonzero(P[q])
        for t in range(T):
            if 0 <= t + q - 1 < T:
                r.append(t * n + i)
                c.append((t + q - 1) * n + j)
    r, c = np.concatenate(r), np.concatenate(c)

    def values():
        v = rng.standard_normal(len(r)) + 3.0 * (r == c) * rng.choice([-1, 1], len(r))
        if scale:
            v = v * 10.0 ** (np.random.RandomState(1).uniform(-6, 6, n * T)[r])
        return sparse.csc_matrix((v, (r, c)), shape=(n * T, n * T))
    return values


@needs
@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("tree", [False, True])
def test_random_systems(scale, tree):
    rng = np.random.RandomState(3)
    for trial in range(40):
        n, T = int(rng.randint(1, 14)), int(rng.randint(12, 40))
        values = _stacked(rng, n, T, dens=rng.uniform(0.05, 0.8), scale=scale)
        lu = StackedLU(n, tree=tree)
        for step in range(3):                               # the first factorisation, then its repetitions
            A = values()
            b = rng.standard_normal(n * T)
            x = lu.solve(A, b)
            M = A.toarray()
            c = np.linalg.cond(M / np.abs(M).max(axis=1)[:, None])
            if c > 1e10:
                continue
            assert x is not None
            r = np.abs(b - A @ x) / (abs(A) @ np.abs(x) + np.abs(b))
            assert r.max() < 1e-12 * max(1, n * T / 100)     # componentwise backward error
            y = np.linalg.solve(M / np.abs(M).max(axis=1)[:, None], b / np.abs(M).max(axis=1))
            assert np.abs(x - y).max() <= 1e-14 * c * np.abs(y).max()
            assert np.array_equal(lu.more(b), x)


@needs
def test_near_steps_as_accurate_as_superlu():
    """Newton steps of one problem: values that move a little; the errors against a solution refined in extended precision."""
    rng = np.random.RandomState(5)
    new, old = [], []
    for trial in range(15):
        n, T = 12, 60
        A = _stacked(rng, n, T)()
        lu = StackedLU(n)
        for step in range(4):
            A = sparse.csc_matrix((A.data * (1 + 0.05 * rng.standard_normal(A.nnz)), A.indices, A.indptr), shape=A.shape)
            b = rng.standard_normal(n * T)
            f = splu(A)
            x, y = lu.solve(A, b), f.solve(b)
            C = A.tocoo()
            z = y.astype(np.longdouble)
            for _ in range(6):
                r = b.astype(np.longdouble)
                np.subtract.at(r, C.row, C.data * z[C.col])
                z = z + f.solve(r.astype(float))
            new.append(float(np.abs(x - z).max() / np.abs(z).max()))
            old.append(float(np.abs(y - z).max() / np.abs(z).max()))
    assert np.median(new) <= 3 * np.median(old)
    assert max(new) <= 10 * max(old)


@needs
def test_singletons_do_not_touch_the_rest():
    """Auxiliary variables that an equation determines alone leave the other unknowns' solution as it is, bit for bit."""
    rng = np.random.RandomState(8)
    n, T = 6, 20
    A = _stacked(rng, n, T)()
    b = rng.standard_normal(n * T)
    x = StackedLU(n).solve(A, b)
    m = n + 1                                                # one more variable per period, last: z(t) = 0, and z in the first equation
    B = sparse.lil_matrix((m * T, m * T))
    idx = (np.arange(T)[:, None] * m + np.arange(n)[None, :]).ravel()
    B[np.ix_(idx, idx)] = A.toarray()
    for t in range(T):
        B[t * m + n, t * m + n] = 1.0
        B[t * m + 5, t * m + n] = 0.7
    c = np.zeros(m * T)
    c[idx] = b
    y = StackedLU(m).solve(B.tocsc(), c)
    assert np.array_equal(y[idx], x) and not y[n::m].any()


@needs
def test_singular_nonfinite_and_other_sizes():
    rng = np.random.RandomState(2)
    n, T = 5, 20
    A = _stacked(rng, n, T)()
    b = rng.standard_normal(n * T)
    lu = StackedLU(n)
    assert lu.solve(A, b) is not None
    Z = A.tolil()
    Z[37, :] = 0.0                                           # an empty row
    assert lu.solve(Z.tocsc(), b) is None
    E = A.copy()
    E.data = np.where(E.indices == 37, 0.0, E.data)          # the same pattern, a row of zeros
    assert lu.solve(E, b) is None
    D = A.tolil()
    D[38, :] = D[37, :]                                      # two equal rows: singular to machine precision
    assert lu.solve(D.tocsc(), b) is None
    N = A.copy()
    N.data[7] = np.nan
    assert lu.solve(N, b) is None and lu.solve(A, np.where(np.arange(n * T) == 3, np.inf, b)) is None
    assert lu.solve(A[:4 * n, :4 * n].tocsc(), b[:4 * n]) is None     # too few periods
    assert np.array_equal(lu.solve(A, b), StackedLU(n).solve(A, b))   # and nothing is left behind
    K = A[:15 * n, :15 * n].tocsc()                          # endogenous_terminal_period: fewer periods
    x = lu.solve(K, b[:15 * n])
    assert np.abs(K @ x - b[:15 * n]).max() < 1e-10


@needs
def test_pivots_are_chosen_again():
    """A pivot of the last factorisation that has become small: factorised anew, not divided by."""
    n, T = 2, 20
    lu = StackedLU(n)
    b = np.ones(n * T)
    for eps in (1.0, 1e-3, 1e-12, 0.0, 1.0):
        M = sparse.block_diag([sparse.csc_matrix([[eps, 1.0], [1.0, 2.0]])] * T, format="csc")
        M = sparse.csc_matrix((M.data, M.indices, M.indptr), shape=M.shape)
        if eps == 0.0:
            M = sparse.csc_matrix((np.tile([0.0, 1.0, 1.0, 2.0], T), np.arange(n * T).reshape(T, 2).repeat(2, axis=0).ravel(),
                                   np.arange(n * T + 1) * 2), shape=M.shape)
        x = lu.solve(M, b)
        assert np.abs(M @ x - b).max() < 1e-14


@needs
def test_switches(monkeypatch):
    rng = np.random.RandomState(4)
    A = _stacked(rng, 4, 20)()
    b = rng.standard_normal(80)
    lu = StackedLU(4)
    lu.mark(A)
    x = solve_marked(A, b)
    assert np.array_equal(pf._lu_solve(A, b), x)
    assert solve_marked(carry(A.copy(), A), b) is not None and solve_marked(A.copy(), b) is None
    old = splu(A).solve(b)
    monkeypatch.setenv("PYDYN_REGROUP", "0")
    assert solve_marked(A, b) is None
    assert np.array_equal(pf._lu_solve(A, b), pf._lu_solve(A.copy(), b))
    assert np.abs(x - old).max() < 1e-12 * np.abs(old).max()
    monkeypatch.delenv("PYDYN_REGROUP")
    if reflapack.available():
        with reflapack.octave_exact():
            assert solve_marked(A, b) is None
    monkeypatch.setattr(stacked_lu, "MAX_FILL", 0)           # too much fill: this system still, then SuperLU
    lu, A, b = StackedLU(9), _stacked(rng, 9, 20, 0.5)(), rng.standard_normal(180)
    assert lu.solve(A, b) is not None and lu.solve(A, b) is None


@needs
def test_condition_estimate():
    """The estimate answers only far from the limit, and then as the exact number does."""
    rng = np.random.RandomState(6)
    asked = 0
    for trial in range(60):
        A = _stacked(rng, 8, 20)()
        A.data *= 10.0 ** rng.uniform(-rng.uniform(0, 6), 0, A.nnz)
        c = 1.0 / np.linalg.cond(A.toarray(), 1)
        r = _rcond_sparse(A, 1e-8)
        assert (r < 1e-8) == (c < 1e-8)
        asked += r != _rcond_sparse(A)
        assert r > 0.99 * c
    assert asked > 10


@needs
def test_least_squares_step():
    rng = np.random.RandomState(9)
    n, T = 6, 30
    H = sparse.vstack([_stacked(rng, n, T)(), sparse.diags(rng.random(n * T))]).tocsc()
    r = rng.standard_normal(2 * n * T)
    d = pf._least_squares(H, r, None, StackedLU(n))
    e = np.linalg.lstsq(H.toarray(), r, rcond=None)[0]
    assert np.abs(d - e).max() < 1e-11 * np.abs(e).max()


RBC = """
var c k z y lz n;
varexo e;
parameters al be de rho sig;
al = 0.36; be = 0.99; de = 0.025; rho = 0.9; sig = 2;
model;
c^(-sig) = be*c(+1)^(-sig)*(al*exp(z(+1))*k^(al-1)*n(+1)^(1-al) + 1 - de);
c + k = y + (1-de)*k(-1);
y = exp(z)*k(-1)^al*n^(1-al);
z = rho*z(-1) + e;
lz = z(-1);
c^sig*n^2 = (1-al)*y/n + 0*lz;
end;
initval;
c = 1; k = 10; z = 0; y = 1.5; lz = 0; n = 0.8;
end;
steady;
shocks; var e; periods 1 2 30; values 0.1 -0.05 0.02; end;
perfect_foresight_setup(periods=60);
perfect_foresight_solver(OPT);
"""


@needs
@pytest.mark.parametrize("opt", ["stack_solve_algo=0", "stack_solve_algo=7", "stack_solve_algo=7, solve_algo=9", "stack_solve_algo=7, solve_algo=1",
                                 "stack_solve_algo=7, solve_algo=2", "stack_solve_algo=7, solve_algo=3", "endogenous_terminal_period"])
def test_perfect_foresight_paths(tmp_path, monkeypatch, opt):
    """Whole runs with and without the regrouped paths."""
    import pydyn
    (tmp_path / "m.mod").write_text(RBC.replace("OPT", opt))
    out = {}
    calls = []
    real = StackedLU.solve
    monkeypatch.setattr(StackedLU, "solve", lambda self, *a, **k: (lambda x: (calls.append(x is not None), x)[1])(real(self, *a, **k)))
    for on in "01":
        monkeypatch.setenv("PYDYN_REGROUP", on)
        r = pydyn.dynare(str(tmp_path / "m.mod"))
        assert r.oo_["deterministic_simulation"]["status"]
        out[on] = np.asarray(r.oo_["endo_simul"], float)
        assert (on == "1") == any(calls)
    assert np.abs(out["0"] - out["1"]).max() < 1e-10 * np.abs(out["0"]).max()


@needs
def test_a_block_evaluates_its_own_periods(tmp_path):
    """``_Stacked.part`` gives the rows and columns of the whole evaluation."""
    import pydyn
    (tmp_path / "m.mod").write_text(RBC.split("initval")[0])
    m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "m.mod"))
    n, T = m.n_endo, 15
    rng = np.random.RandomState(1)
    P = pf._Stacked(m, m.params, np.ones(n))
    Y, X = rng.uniform(0.7, 1.3, (T, n)), rng.normal(0, 0.1, (T, 1))
    y0, yT = rng.uniform(0.7, 1.3, n), rng.uniform(0.7, 1.3, n)
    r, A = P(Y, y0, yT, X)
    r0, D = r, A.toarray()
    for trial in range(300):
        k = [1, int(rng.randint(2, 12)), n * T][trial % 3]
        j1 = np.sort(rng.permutation(n * T)[:k])
        near = np.unique(np.clip(j1 + rng.randint(-n, n + 1, k), 0, n * T - 1))
        if len(near) != k:
            continue
        g = P.part(j1, near, Y, y0, yT, X)
        if g is None:
            assert k < n * T
            continue
        z = Y.reshape(-1)[near]
        f, J = g(z)
        assert np.abs(f - r0[j1]).max() < 1e-13
        J = J.toarray() if sparse.issparse(J) else J
        assert np.abs(J - D[np.ix_(j1, near)]).max() < 1e-13 * np.abs(D).max()


@needs
def test_line_search_on_a_block_is_the_whole_evaluation(tmp_path, monkeypatch):
    """solve_algo=2: solve1 on a block with its own periods against solve1 with the whole system, block by block (the step limit included)."""
    import pydyn
    from pydyn import steady
    (tmp_path / "m.mod").write_text(RBC.replace("OPT", "stack_solve_algo=7, solve_algo=2"))
    real, seen = steady._own_periods, []

    def both(part, tolf, tolx, maxit, factor, line_search=False):
        f = real(part, tolf, tolx, maxit, factor, line_search)

        def g(j1, j2, x):
            r = f(j1, j2, x)
            if r is not None:
                assert line_search
                y, err, _ = steady._solve1(part.__self__, x, tolf, tolx, maxit, j1, j2)
                assert err == r[1] and np.abs(y - r[0]).max() <= 1e-10 * np.abs(y).max()
                seen.append(len(j1))
            return r
        return g
    monkeypatch.setattr(steady, "_own_periods", both)
    pydyn.dynare(str(tmp_path / "m.mod"))
    assert len(seen) > 30 and max(seen) > 60


@needs
def test_dmperm_loops(monkeypatch):
    from pydyn import steady
    rng = np.random.RandomState(0)
    for k in range(600):
        m, n = rng.randint(1, 30, 2) if k % 3 else [rng.randint(1, 40)] * 2
        S = rng.random((m, n)) < rng.uniform(0.02, 0.4)
        if k % 2:
            S[np.arange(min(m, n)), rng.permutation(min(m, n))] = True
        monkeypatch.setattr(steady, "CS_COMPILED", 10 ** 9)
        a = steady._dmperm(S)
        monkeypatch.setattr(steady, "CS_COMPILED", 0)
        assert all(np.array_equal(x, y) for x, y in zip(a, steady._dmperm(S)))
