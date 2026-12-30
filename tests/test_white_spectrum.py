"""The spectrum of the pruned solution at order 3 (identification's criterion).  Dynare's takes the innovations of the state space as
uncorrelated with the lagged state, which they are not at order 3; ``identification._WHITE_SPECTRUM`` (off: not ruled on) uses the state space
with white innovations.  Its spectrum has to integrate to the variance and to have the autocovariances as Fourier coefficients."""
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pydyn import identification as ident
from pydyn.pruned_octave import pruned_system
from test_bug_pruned_order3_autocovariances import rules
from test_identification_order import DATA, run
from test_perf_toolkits import _rules

OPTIONS = dict(qz_criterium=1 + 1e-6, lyapunov_complex_threshold=1e-15, lyapunov_doubling_tol=1e-16, schur_vec_tol=1e-11)


def density(r, n):
    """The spectral density at ``2*pi*k/n``, ``k = 0..n-1``."""
    z = np.exp(2j * np.pi * np.arange(n) / n)
    T = r["D"] + r["C"] @ np.linalg.solve(z[:, None, None] * np.eye(len(r["A"])) - r["A"], r["B"])
    return T @ r["Varinov"] @ T.conj().swapaxes(1, 2) / (2 * np.pi)


def coefficients(f, lags):
    """``int f(w) exp(i w k) dw``, ``k = 0..lags``: the autocovariances ``Cov(y_t, y_{t-k})``."""
    n = len(f)
    return [np.real(np.tensordot(np.exp(2j * np.pi * k * np.arange(n) / n), f, 1)) * 2 * np.pi / n for k in range(lags + 1)]


def solve(dr, S, states, obs, order, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pruned_system(dr, S, states, obs, order, 4, OPTIONS, system=True, **kw)


@pytest.mark.parametrize("x", [2, 5])
def test_integrates_to_the_autocovariances(x):
    dr, S, states, obs, _ = _rules(np.random.default_rng(1), x, 2, 2, 2, 2, 3, 1)
    r = solve(dr, S, states, obs, 3, white=True)
    for a, b in zip(coefficients(density(r, 1024), 4), [r["Var_y"]] + r["Var_yi"]):
        assert_allclose(a, b, rtol=0, atol=1e-12 * np.abs(r["Var_y"]).max())
    dynare = solve(dr, S, states, obs, 3)
    assert np.abs(coefficients(density(dynare, 1024), 0)[0] / dynare["Var_y"] - 1).max() > 1e-2


def test_order_2_is_dynares():
    dr, S, states, obs, _ = _rules(np.random.default_rng(1), 3, 2, 2, 2, 2, 2, 1)
    r = solve(dr, S, states, obs, 2, white=True)
    d = solve(dr, S, states, obs, 2)
    assert all(np.array_equal(r[k], d[k]) for k in ("A", "B", "C", "D", "Varinov"))
    assert_allclose(coefficients(density(d, 1024), 0)[0], d["Var_y"], rtol=1e-12)


def test_polynomial_of_a_gaussian_autoregression():
    """``y = 1 + x + x^2/2 + x^3/6`` with ``x = 0.9 x(-1) + e``: the autocovariances are known without a state space."""
    g = {k: np.zeros((2, 1)) for k in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2", "ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss")}
    a = 0.9
    g["ghx"][:], g["ghu"][:] = a, 1
    for k, v in (("ghxx", a * a), ("ghxu", a), ("ghuu", 1), ("ghxxx", a**3), ("ghxxu", a * a), ("ghxuu", a), ("ghuuu", 1)):
        g[k][1] = v
    r = solve(dict(g, ys=np.zeros(2), order_var=np.arange(2)), np.array([[0.04]]), [0], [1], 3, white=True)
    s2 = 0.04 / (1 - a * a)
    exact = [(1 + s2 / 2) ** 2 * q + q ** 2 / 2 + q ** 3 / 6 for q in (s2 * a ** k for k in range(5))]
    assert_allclose(np.ravel(coefficients(density(r, 2048), 4)), exact, rtol=1e-12)


@pytest.mark.parametrize("nx", [2, 4])                                  # 4: the moments come from pruned_moments, the matrices from here
def test_derivatives(nx):
    S, dS = np.array([[0.5, 0.1], [0.1, 0.4]]), np.array([[0.3, 0.05], [0.05, 0.0]])
    if nx == 2:
        g, dg = rules(1), rules(2)
    else:
        dr, S, states, obs, d = _rules(np.random.default_rng(3), 4, 2, 2, 0, 1, 3, 0)
        g = {k: np.asarray(dr[k], float).reshape(len(dr["ys"]), -1) for k in dr if k.startswith("gh")}
        dg = {k: np.asarray(d["d" + k], float).reshape(len(g[k]), -1, d["dghx"].shape[-1])[:, :, 0] for k in g}
        dS = 0.3 * S
    n = len(g["ghx"])
    base = dict(ys=np.zeros(n), order_var=np.arange(n))
    indx, indy = ([0, 1], [0, 2]) if nx == 2 else (states, obs)
    derivs = {"d" + k: np.stack([np.zeros_like(v), dg[k]], axis=-1) for k, v in g.items()}
    derivs.update(dSigma_e=np.stack([dS, 0 * dS], axis=-1), dYss=np.zeros((n, 2)), n_shock_params=1)
    r = solve(dict(g, **base), S, indx, indy, 3, derivs=derivs, white=True)
    only = pruned_system(dict(g, **base), S, indx, indy, 3, 0, OPTIONS, derivs=derivs, system="only", white=True)
    assert all(np.array_equal(r[k], only[k]) for k in only)
    h = 1e-6
    for p in range(2):
        up, down = (solve(dict({k: v + s * h * p * dg[k] for k, v in g.items()}, **base), S + s * h * (1 - p) * dS, indx, indy, 3, white=True)
                    for s in (1, -1))
        for k in ("A", "B", "C", "D", "Varinov"):
            assert_allclose(r["d" + k][..., p], (up[k] - down[k]) / (2 * h), rtol=0, atol=1e-7 * max(1, np.abs(r["d" + k]).max()), err_msg=k)


def test_identification_with_the_switch(tmp_path, monkeypatch):
    """An and Schorfheide's model: the analytic criterion against numerical derivatives; Dynare's stays where its bugs are reproduced."""
    dirs = [tmp_path / k for k in "abcd"]
    for d in dirs:
        d.mkdir()
    dynare = run(dirs[0], "id3")
    replicated = run(dirs[1], "id3", replicate_dynare_bugs=True)
    monkeypatch.setattr(ident, "_WHITE_SPECTRUM", True)
    white = run(dirs[2], "id3")
    text = (DATA / "id3.mod").read_text().replace("grid_nbr=10", "grid_nbr=10, analytic_derivation_mode=-1")
    numerical = run(dirs[3], "id3", text)
    k = "dSPECTRUM_NO_MEAN"
    scale = np.sqrt(np.outer(*2 * (np.maximum(np.diag(white[k]), 1e-12 * white[k].max()),)))
    assert np.max(np.abs(white[k] - numerical[k]) / scale) < 1e-5
    assert np.max(np.abs(white[k] - dynare[k]) / scale) > 1e-2
    assert_allclose(run(tmp_path, "id3", replicate_dynare_bugs=True)[k], replicated[k], rtol=0, atol=0)
    assert_allclose(white["dMOMENTS"], dynare["dMOMENTS"], rtol=1e-12)


ZERO = """var x y z; varexo e w; parameters rho m; rho = 0.8; m = 0;
model; x = rho*x(-1) + e; y = x(-1) + m*x(-1)*e^2 + w; z = 0.5*z(+1) + x; end;
steady_state_model; x = 0; y = 0; z = 0; end;
shocks; var e; stderr 0.5; var w; stderr 0.3; end;
varobs x y;
estimated_params; rho, 0.8, normal_pdf, 0.8, 0.05; m, 0, normal_pdf, 0, 0.2; stderr e, 0.5, inv_gamma_pdf, 0.5, 2; stderr w, 0.3, inv_gamma_pdf, 0.3, 2; end;
steady;
identification(order=3, parameter_set=calibration, grid_nbr=50);
"""


@pytest.mark.parametrize("white, rank", [(False, 3), (True, 4)])
def test_the_rank_can_change(tmp_path, monkeypatch, white, rank):
    """``m`` moves the mean response to ``x(-1)`` by ``m*var(e)``.  Dynare's spectrum does not see it at ``m = 0`` ("m is not identified!"),
    its moments criterion does (rank 4)."""
    monkeypatch.setattr(ident, "_WHITE_SPECTRUM", white)
    assert list(run(tmp_path, "zero", ZERO)["ranks"][:2]) == [4, rank]
