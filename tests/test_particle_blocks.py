"""The law of motion at orders 2, 3 and above in blocks of particles (pydyn/_pfold.py, _ckernels/pfold.c) against Dynare's Fortran routines
(PYDYN_REGROUP=0) and against the formula in long double."""
import copy
import math

import numpy as np
import pytest

from pydyn import _ckernel as ck
from pydyn import _pfold, korder, reflapack
from pydyn import nonlinear_filters as nf
from pydyn.random_streams import NumpyRandomStream

pytestmark = pytest.mark.skipif(ck.lib() is None or not korder.have_mex("local_state_space_iteration_3"),
                                reason="compiled kernels or the k-order library unavailable")


def _symmetric(rng, m, n, d, scale):
    """A random m x n**d tensor, symmetric in its last d indices."""
    from itertools import permutations
    G = rng.normal(size=(m,) + (n,) * d)
    return scale * sum(G.transpose(0, *[1 + k for k in p]) for p in permutations(range(d))).reshape(m, -1) / math.factorial(d)


def model(rng, m, n, q, p, zeros=False, scale=0.05):
    ss, g2 = rng.normal(size=m), 0.01 * rng.normal(size=m)
    mf0, mf1 = (np.sort(rng.choice(m, k, replace=False)) for k in (n, p))
    xxu = _symmetric(rng, m * q, n, 2, scale).reshape(m, q, n * n).transpose(0, 2, 1).reshape(m, -1)
    xuu = _symmetric(rng, m * n, q, 2, scale).reshape(m, -1)
    g = dict(ghx=0.4 * rng.normal(size=(m, n)), ghu=rng.normal(size=(m, q)), ghxx=_symmetric(rng, m, n, 2, scale),
             ghuu=_symmetric(rng, m, q, 2, scale), ghxu=scale * rng.normal(size=(m, n * q)), ghxxx=_symmetric(rng, m, n, 3, scale),
             ghuuu=_symmetric(rng, m, q, 3, scale), ghxxu=xxu, ghxuu=xuu, ghxss=scale * rng.normal(size=(m, n)),
             ghuss=scale * rng.normal(size=(m, q)))
    if zeros:                                            # variables that enter linearly, and one tensor without any entry
        x, u = rng.random(n) < 0.4, rng.random(q) < 0.4
        one = dict(x=x, u=u)
        for k in ("ghxx", "ghuu", "ghxu", "ghxxx", "ghuuu", "ghxxu", "ghxuu"):
            out = np.zeros(1, bool)
            for c in k[2:]:
                out = np.logical_or.outer(out, one[c]).ravel()
            g[k] = np.where(out, 0.0, g[k])
        g[["ghxx", "ghxu", "ghuuu", "ghxxu"][int(rng.integers(4))]][:] = 0.0
    return nf.ReducedForm(**g, ghs2=g2, steadystate=ss, constant=ss + 0.5 * g2, state_variables_steady_state=ss[mf0], mf0=mf0, mf1=mf1,
                          Q=0.1 * np.eye(q), H=0.3 * np.eye(p), StateVectorMean=(ss + 0.5 * g2)[mf0], StateVectorVariance=0.05 * np.eye(n), order=3)


def dims(rng):
    n, q = int(rng.integers(1, 8)), int(rng.integers(1, 5))
    m = int(rng.integers(n, n + 5))
    return m, n, q, int(rng.integers(1, m + 1))


def exact3(rf, X, X_, E):
    """The formula of the header of ``thread_eval_3`` in long double, unfolded."""
    L = lambda a: np.asarray(a, np.longdouble)                                                                       # noqa: E731
    kr = lambda a, b: (a[:, None] * b[None]).reshape(-1, a.shape[1])                                                  # noqa: E731
    g = {k: L(getattr(rf, k)) for k in ("ghx", "ghu", "ghxx", "ghuu", "ghxu", "ghxxx", "ghuuu", "ghxxu", "ghxuu", "ghxss", "ghuss")}
    ss, s2, ssv, u, half, six = L(rf.steadystate)[:, None], L(rf.ghs2)[:, None], L(rf.state_variables_steady_state)[:, None], L(E), L(0.5), L(6)
    n = len(ssv)
    x1 = L(X) - ssv if X_ is None else L(X_[:n]) - ssv
    quad = half * (g["ghxx"] @ kr(x1, x1) + g["ghuu"] @ kr(u, u)) + g["ghxu"] @ kr(x1, u) + half * s2
    cub = (g["ghxxx"] @ kr(kr(x1, x1), x1) + g["ghuuu"] @ kr(kr(u, u), u)) / six + half * (
        g["ghxxu"] @ kr(kr(x1, x1), u) + g["ghxuu"] @ kr(kr(x1, u), u) + g["ghxss"] @ x1 + g["ghuss"] @ u)
    d1 = g["ghx"] @ x1 + g["ghu"] @ u
    if X_ is None:
        return ss + d1 + quad + cub, None
    x2, x3 = L(X_[n:2 * n]) - ssv, L(X_[2 * n:]) - ssv
    d2 = g["ghx"] @ x2 + quad
    d3 = g["ghx"] @ x3 + g["ghxx"] @ kr(x1, x2) + g["ghxu"] @ kr(x2, u) + cub
    return ss + d1 + d2 + d3, np.concatenate([ss + d1, ss + d2, ss + d3])


def both(monkeypatch, *args):
    out = []
    for flag in ("0", "1"):
        monkeypatch.setenv("PYDYN_REGROUP", flag)
        out.append(nf.iterate_law_of_motion(*args))
    return out


def size(rf, X, E):
    """Bound of the sum of the absolute values of the terms, per variable (the unit of the rounding errors)."""
    x = np.abs(X).max() + np.abs(rf.state_variables_steady_state).max()
    u = np.abs(E).max()
    g = lambda *k: sum(np.abs(getattr(rf, a)).sum(axis=1).max() for a in k)                                          # noqa: E731
    v = max(x, u, 1.0)
    return 1 + np.abs(rf.steadystate).max() + v ** 3 * g("ghx", "ghu", "ghxx", "ghuu", "ghxu", "ghxxx", "ghuuu", "ghxxu", "ghxuu", "ghxss", "ghuss")


@pytest.mark.parametrize("pruning", [False, True])
def test_order_3(monkeypatch, pruning):
    rng = np.random.default_rng(1)
    worst = [0.0, 0.0]
    used = []
    call = _pfold.Rule.__call__
    monkeypatch.setattr(_pfold.Rule, "__call__", lambda self, *a: used.append(1) or call(self, *a))
    for k in range(150):
        m, n, q, p = dims(rng)
        rf = model(rng, m, n, q, p, zeros=k % 2 == 1)
        N = int([1, 2, 63, 64, 65, 200][k % 6])
        lay = lambda a: np.asarray(a, order="CF"[int(rng.integers(2))])                                               # noqa: E731
        ssv = rf.state_variables_steady_state[:, None]
        X = lay(ssv + 0.5 * rng.normal(size=(n, N)))
        X_ = lay(np.tile(ssv, (3, 1)) + 0.5 * rng.normal(size=(3 * n, N))) if pruning else None
        E = lay(0.5 * rng.normal(size=(q, N)) if k % 5 else np.zeros((q, N)))
        old, new = both(monkeypatch, X, E, rf, pruning, X_)
        ref = exact3(rf, X, X_, E)
        s = size(rf, X if X_ is None else X_, E)
        for j in range(2 if pruning else 1):
            assert new[j].shape == old[j].shape
            for i, y in enumerate((old[j], new[j])):
                worst[i] = max(worst[i], float(np.max(np.abs(y - ref[j])) / s))
            assert np.max(np.abs(new[j] - old[j])) < 1e-15 * s
        assert pruning or new[1] is None
    assert len(used) == 150
    assert worst[1] <= worst[0]                          # not less accurate than what it replaces


@pytest.mark.parametrize("pruning", [False, True])
def test_order_2(monkeypatch, pruning):
    rng = np.random.default_rng(2)
    monkeypatch.setattr(_pfold, "_ORDER2_MIN", 0)
    worst = [0.0, 0.0]
    L = lambda a: np.asarray(a, np.longdouble)                                                                       # noqa: E731
    kr = lambda a, b: (a[:, None] * b[None]).reshape(-1, a.shape[1])                                                  # noqa: E731
    for k in range(100):
        m, n, q, p = dims(rng)
        rf = model(rng, m, n, q, p, zeros=k % 2 == 1)
        rf.order = 2
        N = int([1, 2, 63, 64, 65, 200][k % 6])
        lay = lambda a: np.asarray(a, order="CF"[int(rng.integers(2))])                                               # noqa: E731
        ssv = rf.state_variables_steady_state[:, None]
        X = lay(ssv + 0.5 * rng.normal(size=(n, N)))
        X_ = lay(ssv + 0.5 * rng.normal(size=(n, N))) if pruning else None
        E = lay(0.5 * rng.normal(size=(q, N)) if k % 5 else np.zeros((q, N)))
        assert _pfold.iterate_2(rf, X, E, X_) is not None
        old, new = both(monkeypatch, X, E, rf, pruning, X_)
        x, u = L(X) - ssv, L(E)
        x1 = x if X_ is None else L(X_) - ssv
        ref = [L(rf.constant)[:, None] + L(rf.ghx) @ x + L(rf.ghu) @ u + (L(rf.ghxx) @ kr(x1, x1) + L(rf.ghuu) @ kr(u, u)) / 2
               + L(rf.ghxu) @ kr(x1, u), L(rf.steadystate)[:, None] + L(rf.ghx) @ x1 + L(rf.ghu) @ u]
        s = size(rf, X, E)
        for j in range(2 if pruning else 1):
            for i, y in enumerate((old[j], new[j])):
                worst[i] = max(worst[i], float(np.max(np.abs(y - ref[j])) / s))
        assert pruning or new[1] is None
    assert worst[1] <= 1.5 * worst[0] and worst[1] < 1e-15


@pytest.mark.parametrize("order", [2, 3, 4, 5])
def test_order_k(order):
    """``mex_k`` against Dynare's Horner scheme on random symmetric tensors."""
    from pydyn.pruned_ss import _horner
    rng = np.random.default_rng(order)
    for k in range(12):
        n, q = int(rng.integers(1, 4)), int(rng.integers(1, 3))
        m, N, nv = 5, int(rng.integers(1, 150)), n + q
        g = [rng.normal(size=(m, 1))] + [_symmetric(rng, m, nv, d, 0.3) for d in range(1, order + 1)]
        if k % 3 == 2:
            g[order][:] = 0.0
        ys, rows = rng.normal(size=m), np.array([0, 2, 4])
        X, E = rng.normal(size=(n, N)), rng.normal(size=(q, N)) * (k % 4 > 0)
        y = _pfold.mex_k(X, E, g, ys, rows)
        ref = _horner(g, np.vstack([X, E]), m, nv, order)[rows] + ys[rows][:, None]
        assert np.max(np.abs(y - ref)) < 1e-12 * max(1.0, np.max(np.abs(ref)))


def test_order_k_filters_use_the_folded_tensors(monkeypatch):
    """``iterate_k`` (tensors of the decision rule) and ``mex_k`` (the unfolded ones) are the same rule, with and without shocks."""
    from pydyn.pruned_ss import _folded_columns
    rng = np.random.default_rng(7)
    n, q, N, order = 3, 2, 100, 4
    nv, m = n + q, 6
    fold = [rng.normal(size=(m, 1))] + [0.2 * rng.normal(size=(m, math.comb(nv + d - 1, d))) for d in range(1, order + 1)]
    udr = [fold[0]] + [fold[d][:, _folded_columns(nv, d)] for d in range(1, order + 1)]
    rf = model(rng, 4, n, q, 1)
    rows, ov = np.array([1, 3, 4, 5]), rng.permutation(m)
    ys = rng.normal(size=m)
    rf.use_k_order_solver, rf.order, rf.k_options = True, order, {"order": 4.0}
    rf.k_dr = {f"g_{d}": np.asfortranarray(G) for d, G in enumerate(fold)}
    rf.k_dr.update(ys=ys.reshape(-1, 1), order_var=ov[:, None] + 1.0, restrict_var_list=rows[:, None] + 1.0)
    X, E = rng.normal(size=(n, N)), rng.normal(size=(q, N))
    for e in (E, 0 * E):
        a = nf.iterate_law_of_motion(X, e, rf)[0]
        b = _pfold.mex_k(X - rf.state_variables_steady_state[:, None], e, udr, ys[ov], rows)
        assert np.max(np.abs(a - b)) < 1e-13 * np.max(np.abs(b))


@pytest.mark.parametrize("pruning", [False, True])
def test_not_finite_is_left_to_the_fortran_routine(monkeypatch, pruning):
    rng = np.random.default_rng(3)
    rf = model(rng, 5, 3, 2, 2, zeros=True)
    for bad in (np.nan, np.inf, 1e200):
        X = rng.normal(size=(3, 90))
        X_ = rng.normal(size=(9, 90))
        E = rng.normal(size=(2, 90))
        (X_ if pruning else X)[1, 70] = bad
        old, new = both(monkeypatch, X, E, rf, pruning, X_)
        assert np.array_equal(old[0], new[0], equal_nan=True) and not np.isfinite(new[0]).all()
    rf.ghxuu = np.where(np.arange(rf.ghxuu.size).reshape(rf.ghxuu.shape) == 0, np.nan, rf.ghxuu)      # (another array: the rule is made anew)
    X[1, 70] = X_[1, 70] = 0.0
    old, new = both(monkeypatch, X, E, rf, pruning, X_)
    assert np.array_equal(old[0], new[0], equal_nan=True)


def test_kept_rules(monkeypatch):
    """The tables follow the arrays of the reduced form, and a copy of it has its own."""
    rng = np.random.default_rng(4)
    rf = model(rng, 5, 3, 2, 2)
    X, E = rng.normal(size=(3, 70)), rng.normal(size=(2, 70))
    a = nf.iterate_law_of_motion(X, E, rf)[0]
    other = copy.deepcopy(rf)
    rf.ghx = 2 * rf.ghx
    b = nf.iterate_law_of_motion(X, E, rf)[0]
    assert np.array_equal(nf.iterate_law_of_motion(X, E, other)[0], a) and not np.allclose(a, b)
    old = both(monkeypatch, X, E, rf)[0][0]
    assert np.allclose(b, old, rtol=1e-13, atol=1e-13)


def test_octave_mode_keeps_the_fortran_routine(monkeypatch):
    if not reflapack.available():
        pytest.skip("Octave mode unavailable")
    monkeypatch.setattr(_pfold.Rule, "__call__", lambda *a: pytest.fail("used in Octave mode"))
    rng = np.random.default_rng(5)
    rf = model(rng, 5, 3, 2, 2)
    with reflapack.octave_exact():
        nf.iterate_law_of_motion(rng.normal(size=(3, 9)), rng.normal(size=(2, 9)), rf)


FILTERS = [("sis", {}), ("sis", dict(pruning=True)), ("sis", dict(resampling="none")), ("sis", dict(resampling_method="stratified")),
           ("apf", {}), ("apf", dict(pruning=True)), ("apf", dict(pruning=True, resampling="generic")), ("gf", {}),
           ("gf", dict(distribution_approximation="montecarlo")), ("nlkf", {}), ("cpf", {}), ("cpf", dict(cpf_weights="murrayjonesparslow")),
           ("cpf", dict(proposal_approximation="montecarlo")), ("gmf", {})]


@pytest.mark.parametrize("name,kw", FILTERS, ids=[f + "".join("-" + str(v) for v in k.values()) for f, k in FILTERS])
def test_filters_same_draws_same_likelihood(monkeypatch, name, kw):
    rng = np.random.default_rng(6)
    monkeypatch.setattr(_pfold, "_ORDER2_MIN", 0)
    for k in range(4):
        rf = model(rng, 6, 3, 2, 2, zeros=k == 1, scale=0.02)
        rf.ghx *= 0.5
        rf.order = 3 if k < 3 else 2
        Y = rf.steadystate[rf.mf1][:, None] + 0.4 * rng.normal(size=(2, 15))
        if k == 2:
            Y[0, 3], Y[:, 7] = np.nan, np.nan
        opts = nf.ParticleOptions(filter_algorithm=name, number_of_particles=300, **kw)
        out = []
        for flag in ("0", "1"):
            monkeypatch.setenv("PYDYN_REGROUP", flag)
            out.append(nf.FILTERS[name](copy.deepcopy(rf), Y, 1, opts, NumpyRandomStream(1))[1])
        assert np.isfinite(out[0]).all()
        assert np.max(np.abs(out[0] - out[1])) < 1e-9


@pytest.mark.parametrize("kind", ["unscented", "cubature", "montecarlo"])
def test_conditional_proposal(monkeypatch, kind):
    """The proposal of the conditional particle filter in C against the Python lines, also with small measurement errors."""
    from pydyn import nonlinear_filters_corrected as nlc
    rng = np.random.default_rng(8)
    used = []
    f = _pfold.propose
    monkeypatch.setattr(_pfold, "propose", lambda *a: used.append(f(*a)) or used[-1])
    for k in range(40):
        m, n, q, p = dims(rng)
        rf = model(rng, m, n, q, p, zeros=k % 2 == 1)
        N = int(rng.integers(1, 40))
        B = rng.normal(size=(p, p))
        Hi = B @ B.T * 0.1 + 0.1 * np.eye(p) if k % 4 else 1e-4 * np.eye(p)
        L = np.linalg.cholesky(Hi)
        if kind == "montecarlo":
            K = 12
            nodes, w = np.asfortranarray(rng.normal(size=(q, K, N))), np.full(K, 1 / K)
            wc = w
        else:
            nodes, w, wc = nlc._nodes(kind, q, nf.ParticleOptions(), None, 0, "proposal")
        M = rf.state_variables_steady_state[:, None] + 0.3 * rng.normal(size=(n, N))
        y = rng.normal(size=m)[:p]
        out = []
        for flag in ("0", "1"):
            monkeypatch.setenv("PYDYN_REGROUP", flag)
            out.append(nlc._propose(rf, M, 0.3 * np.eye(q), nodes, w, wc, y, (np.arange(p), Hi, L, 0.0)))
        if not out[0][3].all():
            continue
        cond = 1e-14 * (1 + np.abs(M).max()) ** 3 * (1e4 if k % 4 else 1e8)
        for a, b in zip(*out):
            assert np.max(np.abs(a - np.asarray(b, float))) < cond * (1 + np.max(np.abs(a)))
    assert sum(u is not None for u in used) >= 25
    X = np.full((4, 10), np.nan)
    assert f(X, np.arange(2), np.ones((2, 5)), np.ones(5) / 5, np.ones(5) / 5, np.zeros(2), np.eye(2)) is None


def test_order_4_model(tmp_path, monkeypatch):
    """A likelihood at order 4: the blocks (folded tensors) against local_state_space_iteration_k, also where a state is not finite."""
    import shutil
    import warnings
    from pathlib import Path

    import pydyn
    from pydyn.nonlinear_estimation import NonlinearEstimation
    src = Path(__file__).resolve().parent.parent / "reference" / "higher_order"
    shutil.copy(src / "first_spec_common.inc", tmp_path)
    text = (src / "ho_particle.mod").read_text()
    (tmp_path / "p.mod").write_text(text[:text.index("\noptions_.debug") + 1] + "stoch_simul(order=4, periods=0, irf=0, noprint);\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "p.mod"))
        data = np.tile([0.99, 0.0], (12, 1)) + 0.01 * np.random.default_rng(0).normal(size=(12, 2))
        est = NonlinearEstimation(m, data, order=4, filter_algorithm="sis", number_of_particles=100)
    out, udr = [], []
    for flag in ("0", "1"):
        monkeypatch.setenv("PYDYN_REGROUP", flag)
        LIK, lik, rf = est.run_filter(est.x0)
        out.append(lik)
        udr.append(rf.k_udr)
    assert np.max(np.abs(out[0] - out[1])) < 1e-9 * max(1.0, np.max(np.abs(out[0])))
    assert udr[0] is not None and udr[1] is None                       # not unfolded where nobody reads it
    X = np.tile(rf.state_variables_steady_state[:, None], (1, 8))
    X[0, 3] = np.nan
    old, new = both(monkeypatch, X, np.zeros((rf.Q.shape[0], 8)), rf)
    assert np.array_equal(old[0], new[0], equal_nan=True) and np.isnan(new[0]).any()
