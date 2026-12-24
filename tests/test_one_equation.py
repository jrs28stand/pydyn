# This file is part of pydyn. GPL-3.0-or-later (see LICENSE).
"""pydyn._one_equation: an equation evaluated alone gives the bits it gives among the others, and so do the paths of a backward model."""
import numpy as np
import pytest

import pydyn
from pydyn import _one_equation, reflapack
from pydyn.octave_rng import OctaveRandom
from pydyn.perfect_foresight import _solve_period

pytestmark = pytest.mark.filterwarnings("ignore")

MOD = """var a b c d e f;
varexo u v w;
parameters p q r s;
p = 0.7; q = 0.3; r = 1.4; s = 0.25;
model;
  a = p*a(-1) + q*b(-1)/r + u;
  b = q*b(-1) - (p*q/r)*a(-1) + v + 0.1*a;
  c = exp(0.1*a) - c(-1)*(p*q/r) + w;
  d*(1 + s*a^2) = 1 + d(-1)/(r + p) - b;
  e = d*e(-1)*s + c - 2*a/r;
  f = f(-1) + (a - b)/(3*r) + s*(e - d);
end;
initval; d = 1; c = 1; end;
"""


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("one")
    (d / "one.mod").write_text(MOD)
    return pydyn.Model(pydyn.run_preprocessor(d / "one.mod"))


def test_equations_alone(model):
    of = _one_equation.of(model)
    assert _one_equation.of(model) is of
    rng = np.random.default_rng(0)
    n = model.n_endo
    made = set()
    for _ in range(200):
        yy, x = rng.normal(size=3 * n) * 10.0 ** rng.integers(-3, 4), rng.normal(size=model.n_exo)
        r, J = model.dynamic_resid(yy, x), model.dynamic_jac(yy, x)
        for i, j in zip(model.jac_rows.tolist(), model.jac_cols.tolist()):
            fs = of.pair(i, j)
            if fs is None:
                continue
            made.add(i)
            a = [v.tolist() for v in (yy, x, model.params)]
            assert np.float64(fs[0](*a, None)).tobytes() == r[i].tobytes()
            assert np.float64(fs[1](*a, None)).tobytes() == J[i, j].tobytes()
    assert {0, 1, 4, 5} <= made and 2 not in made            # the one with exp keeps the full evaluation
    assert of.pair(0, n + 1) is None                         # no such derivative


@pytest.mark.parametrize("mode", [False, True], ids=["default", "octave"])
@pytest.mark.parametrize("r", [1.4, 0.0])
def test_paths_are_the_same(model, monkeypatch, mode, r):
    if mode and not reflapack.available():
        pytest.skip("no reference BLAS/LAPACK")
    k = model.param_names.index("r")
    old = model.params[k]
    model.params[k] = r                                      # r = 0: divisions by zero
    rng = np.random.default_rng(1)
    n, T = model.n_endo, 25
    o = {"dynatol.f": 1e-5, "dynatol.x": 1e-5, "simul.maxit": 50, "solve_algo": 4, "_rng": OctaveRandom(1)}
    X = rng.normal(size=(T, model.n_exo)) * 0.3
    nan = np.full(n, np.nan)

    def path():
        o["_rng"] = OctaveRandom(1)
        y, out = np.array([0.1, 0, 1, 1, 0.2, 0]), []
        for t in range(T):
            y, ok = _solve_period(model, y, y, nan, X[t], model.params, None, o)
            out.append((y.tobytes(), ok))
        return out
    try:
        with reflapack.octave_exact(mode):
            calls = []
            real = _one_equation.OneEquation.pair
            monkeypatch.setattr(_one_equation.OneEquation, "pair", lambda s, i, j: calls.append(1) or real(s, i, j))
            a = path()
            monkeypatch.setattr(_one_equation, "of", lambda m: None)
            b = path()
    finally:
        model.params[k] = old
    assert a == b
    assert r == 0.0 or (len(calls) > T and all(ok for _, ok in a))
