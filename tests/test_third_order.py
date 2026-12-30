"""pydyn.third_order (the k-order solutions of the default mode by matrix products) against Dynare's k-order library."""
import itertools
import pathlib

import numpy as np
import pytest

import pydyn
from pydyn import korder, third_order
from pydyn import reflapack as rl

MODEL = """
var y c k z g r;
varexo e u;
parameters al be de rho rhog sig phi;
al = 0.33; be = 0.99; de = 0.025; rho = 0.95; rhog = 0.8; sig = 2; phi = 0.4;
model;
  c^(-sig) = be*c(+1)^(-sig)*r(+1);
  r = al*exp(z)*k(-1)^(al-1) + 1 - de;
  y = exp(z)*k(-1)^al;
  k = y - c - 0.2*steady_state(y)*exp(g) + (1-de)*k(-1) - phi/2*(k/k(-1)-1)^2*k(-1);
  z = rho*z(-1) + e + 0.3*u;
  g = rhog*g(-1) + u;
end;
steady_state_model;
  z = 0; g = 0; r = 1/be; k = ((1/be-1+de)/al)^(1/(al-1)); y = k^al; c = 0.8*y - de*k;
end;
shocks; var e; stderr 0.01; var u; stderr 0.02; var e, u = 0.00005; end;
stoch_simul(order=3, nograph, noprint, irf=0);
"""


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    f = pathlib.Path(tmp_path_factory.mktemp("k3")) / "k3.mod"
    f.write_text(MODEL)
    return pydyn.Model(pydyn.run_preprocessor(str(f)))


def both(model, monkeypatch, **kw):
    korder._CACHE.clear()
    calls, solve = [], third_order.solve
    monkeypatch.setattr(third_order, "solve", lambda *a: calls.append(solve(*a)) or calls[-1])
    new = korder.k_order(model, **kw)
    assert len(calls) == 1 and calls[0] is not None                      # the library was not asked
    korder._CACHE.clear()
    with rl.ungrouped():
        old = korder.k_order(model, **kw)
    assert len(calls) == 1
    return new, old


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("pruning", [False, True])
def test_same_solution(model, monkeypatch, order, pruning):
    new, old = both(model, monkeypatch, order=order, pruning=pruning)
    assert set(new) == set(old)
    for k in old:
        if isinstance(old[k], np.ndarray):
            assert new[k].shape == old[k].shape and new[k].flags.f_contiguous == old[k].flags.f_contiguous, k
            np.testing.assert_allclose(new[k], old[k], rtol=0, atol=1e-10 * np.abs(old[k]).max(), err_msg=k)
        else:
            assert new[k] == old[k]


def test_symmetric(model):
    r = korder.k_order(model, order=3)
    ns = r["ghx"].shape[1]
    X = r["ghxxx"].reshape(-1, ns, ns, ns)
    np.testing.assert_array_equal(X, X.transpose(0, 3, 1, 2))
    np.testing.assert_array_equal(X, X.transpose(0, 2, 1, 3))


def test_tensors_are_exact_multiples(model):
    """What burnside_3_order_PertParamsDerivs.mod asks for with isequal."""
    r = korder.k_order(model, order=3)
    ns, nu = r["ghx"].shape[1], r["ghu"].shape[1]
    np.testing.assert_array_equal(r["g_0"], 1 / 2 * r["ghs2"])
    np.testing.assert_array_equal(r["g_1"], np.hstack([r["ghx"], r["ghu"]]) + 3 / 6 * np.hstack([r["ghxss"], r["ghuss"]]))
    at = [i for i, c in enumerate(itertools.combinations_with_replacement(range(ns + nu), 3)) if max(c) < ns]
    full = [np.ravel_multi_index(c, (ns,) * 3) for c in itertools.combinations_with_replacement(range(ns), 3)]
    np.testing.assert_array_equal(r["g_3"][:, at], 1 / 6 * r["ghxxx"][:, full])


def test_errors_are_the_library_s(model):
    p = np.array(model.params)
    p[model.param_names.index("rho")] = 1.2                              # an explosive exogenous process
    from pydyn.steady import steady_state
    ys, p = steady_state(model, p)
    with pytest.raises(korder.KOrderError) as new:
        korder.k_order(model, order=3, ys=ys, params=p)
    with rl.ungrouped(), pytest.raises(korder.KOrderError) as old:
        korder.k_order(model, order=3, ys=ys, params=p)
    assert str(new.value) == str(old.value)


@pytest.mark.parametrize("compiled", [True, False])
def test_contraction(compiled, monkeypatch):
    if not compiled:
        monkeypatch.setattr(third_order._ckernel, "lib", lambda: None)
    rng = np.random.default_rng(0)
    n, nz = 4, 6
    for k in (2, 3):
        full = np.zeros((n,) + (nz,) * k)
        rows, cols, vals = [], [], []
        for r in range(n):
            for c in {tuple(sorted(rng.integers(0, nz, k))) for _ in range(5)}:
                v = rng.normal()
                rows.append(r), cols.append(c), vals.append(v)
                for p in set(itertools.permutations(c)):
                    full[(r, *p)] = v
        z = [rng.normal(size=(nz, m)) * (rng.random((nz, m)) < .7) for m in (2, 3, 1)[:k]]
        want = np.einsum("nabc,ai,bj,ck->nijk" if k == 3 else "nab,ai,bj->nij", full, *z)
        got = third_order._Contraction(rows, np.array(cols), n, nz)(np.array(vals), *z)
        np.testing.assert_allclose(got, want, atol=1e-13)
    empty = third_order._Contraction(np.zeros(0, int), np.zeros((0, 2), int), n, nz)
    assert empty(np.zeros(0), np.ones((nz, 2)), np.ones((nz, 3))).shape == (n, 2, 3)
