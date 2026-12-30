"""pruned-order3-autocovariances: pruned_state_space_system.m at order 3 leaves the covariance of later xf(-1)*u*u terms with today's
shocks out of the autocovariances.  The corrected values are checked against the exact autocovariances of a polynomial in a Gaussian
AR(1), the reproduced ones against Octave."""
import itertools
import warnings

import numpy as np
import pytest

import pydyn
from pydyn.pruned_octave import pruned_system

ID = "pruned-order3-autocovariances"
MOD = """var x y z;
varexo e;
parameters rho;
rho = 0.9;
model;
x = rho*x(-1) + e;
y = {y};
z = 0.5*z(+1) + y;
end;
steady_state_model;
x = 0;
y = {ys};
z = 2*y;
end;
shocks;
var e; stderr 0.2;
end;
stoch_simul(order=3, pruning, irf=0, ar=3) x y z;
"""
# oo_.autocorr{1..3}(2, 2) of Octave 8.4, Dynare 7.2
OCTAVE_Y = [0.8889013544636675, 0.7913451783936326, 0.7054272632371933]


def exact_autocorrelations():
    """y = 1 + x + x^2/2 + x^3/6 with x Gaussian AR(1) (variance s2, r = rho^k s2): cov = (1+s2/2)^2 r + r^2/2 + r^3/6."""
    s2 = 0.04 / (1 - 0.9 ** 2)
    g = [(1 + s2 / 2) ** 2 * r + r ** 2 / 2 + r ** 3 / 6 for r in (s2 * 0.9 ** k for k in range(4))]
    return [v / g[0] for v in g[1:]]


def run(tmp_path, replicate, y="exp(x)", ys="1", extra=""):
    f = tmp_path / "m.mod"
    f.write_text(MOD.format(y=y, ys=ys).replace("ar=3", "ar=3" + extra))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = pydyn.dynare(str(f), replicate_dynare_bugs=replicate)
    return r, [x for x in w if issubclass(x.category, pydyn.DynareBugWarning) and ID in str(x.message)]


def autocorr_y(r):
    return [float(np.asarray(a)[1, 1]) for a in r.oo_["autocorr"].items]


@pytest.mark.parametrize("regroup", ["1", "0"])
def test_corrected_is_the_exact_autocorrelation(tmp_path, monkeypatch, regroup):
    monkeypatch.setenv("PYDYN_REGROUP", regroup)                 # both implementations
    r, w = run(tmp_path, False)
    np.testing.assert_allclose(autocorr_y(r), exact_autocorrelations(), rtol=1e-12)
    assert len(w) == 1


@pytest.mark.octave_exact
def test_reproduced_is_octave_and_corrected_in_octave_mode(tmp_path):
    r, w = run(tmp_path, True)
    np.testing.assert_allclose(autocorr_y(r), OCTAVE_Y, rtol=2e-15)       # last bits: as before this correction
    assert len(w) == 1
    r, w = run(tmp_path, False)
    np.testing.assert_allclose(autocorr_y(r), exact_autocorrelations(), rtol=1e-12)
    assert len(w) == 1


def test_no_warning_where_the_term_is_zero_or_no_lag_is_asked_for(tmp_path):
    r, w = run(tmp_path, False, y="1 + x", ys="1")                # linear: nothing is left out
    assert not w
    np.testing.assert_allclose(autocorr_y(r), [0.9, 0.81, 0.729], rtol=1e-12)
    f = tmp_path / "m.mod"
    f.write_text(MOD.format(y="exp(x)", ys="1").replace("ar=3", "ar=0"))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pydyn.dynare(str(f))
    assert not [x for x in w if ID in str(x.message)]


# ------------------------------------------------------------------------------- derivatives (GMM Jacobian, identification)
def rules(seed, nx=2, nu=2):
    """Random symmetric decision rules of ``nx`` states and one other variable."""
    r = np.random.default_rng(seed)
    n = nx + 1

    def tensor(dims, scale=0.1):
        t = scale * r.normal(size=(n,) + dims)
        out = np.zeros_like(t)
        perms = [p for p in itertools.permutations(range(len(dims)))
                 if all(dims[i] == dims[j] and kind[i] == kind[j] for i, j in enumerate(p))]
        for p in perms:
            out += t.transpose((0,) + tuple(i + 1 for i in p))
        return (out / len(perms)).reshape(n, -1)
    g = {}
    for name, kind in (("ghx", "x"), ("ghu", "u"), ("ghxx", "xx"), ("ghxu", "xu"), ("ghuu", "uu"), ("ghxxx", "xxx"),
                       ("ghxxu", "xxu"), ("ghxuu", "xuu"), ("ghuuu", "uuu"), ("ghxss", "x"), ("ghuss", "u")):
        g[name] = tensor(tuple(nx if k == "x" else nu for k in kind))
    g["ghs2"] = 0.1 * r.normal(size=(n, 1))
    g["ghx"][:nx] = np.array([[0.7, 0.1], [0.0, 0.5]])[:nx, :nx]
    return g


def system(g, Sigma, derivs=None, replicate=False):
    o = dict(qz_criterium=1 - 1e-6, lyapunov_complex_threshold=1e-15, lyapunov_doubling_tol=1e-16, schur_vec_tol=1e-11)
    dr = dict(g, ys=np.zeros(3), order_var=np.arange(3))
    return pruned_system(dr, Sigma, [0, 1], [0, 2], 3, 3, o, derivs=derivs, replicate_dynare_bugs=replicate)


def test_derivatives_are_those_of_the_corrected_autocovariances():
    g, dg = rules(1), rules(2)
    Sigma = np.array([[0.5, 0.1], [0.1, 0.4]])
    dSigma = np.array([[0.3, 0.05], [0.05, 0.0]])
    # parameter 0 moves the shock covariance, parameter 1 the decision rules
    derivs = {"d" + k: np.stack([np.zeros_like(v), dg[k]], axis=-1) for k, v in g.items()}
    derivs.update(dSigma_e=np.stack([dSigma, np.zeros((2, 2))], axis=-1), dYss=np.zeros((3, 2)), n_shock_params=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = system(g, Sigma, derivs)
        h = 1e-6
        for p, (rule_step, sig_step) in enumerate(((0, dSigma), (1, 0 * dSigma))):
            up, down = (system({k: v + s * h * rule_step * dg[k] for k, v in g.items()}, Sigma + s * h * sig_step) for s in (1, -1))
            for lag in range(3):
                fd = (up["Var_yi"][lag] - down["Var_yi"][lag]) / (2 * h)
                np.testing.assert_allclose(got["dVar_yi"][lag][:, :, p], fd, rtol=1e-6, atol=1e-8)
        dynare = system(g, Sigma, derivs, replicate=True)
    assert max(np.abs(a - b).max() for a, b in zip(dynare["Var_yi"], got["Var_yi"])) > 1e-5
    np.testing.assert_allclose(dynare["Var_y"], got["Var_y"], rtol=1e-13)                  # summed in another order
