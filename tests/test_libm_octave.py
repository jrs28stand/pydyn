"""Elementary functions and operators against Octave 8.4, bit for bit (tests/data/libm/octave_elementary.npz: Octave's values on
600 random arguments; normcdf/normpdf from the statistics package 1.6.3 that Octave loads for Dynare's model files, called with
scalars as the model files call them).  numpy's own float64 loops (exp, log, tan, atan, tanh, asin, cbrt, power on arrays ...)
differ from the C library's in the last bit for 0.1% to 25% of the arguments; every path below must use the C library."""
from pathlib import Path

import numpy as np
import pytest

from pydyn import expr, matlab as M

R = np.load(Path(__file__).resolve().parent / "data" / "libm" / "octave_elementary.npz")
X, XP, XU = R["x"], R["xp"], R["xu"]
ARG = {"asin": XU, "acos": XU, "atanh": XU, "log": XP, "log10": XP, "log2": XP, "acosh": XP + 1, "gamma": XP, "gammaln": XP}
MODEL_FUNCS = ["sin", "cos", "tan", "atan", "sinh", "cosh", "tanh", "exp", "asinh", "erf", "erfc", "asin", "acos", "atanh", "log",
               "log10", "log2", "acosh"]


@pytest.mark.parametrize("name", MODEL_FUNCS)
def test_model_namespaces(name):
    a, ref = ARG.get(name, X), R[name]
    assert np.array_equal([expr.FAST_NAMESPACE[name](v) for v in a.tolist()], ref)
    assert np.array_equal([expr.NAMESPACE[name](np.float64(v)) for v in a.tolist()], ref)          # the fallback evaluation
    assert np.array_equal(np.asarray(expr.VNAMESPACE[name](a.copy()), float), ref)                  # many periods at once


@pytest.mark.parametrize("name", MODEL_FUNCS + ["gamma", "gammaln"])
def test_interpreter(name):
    a, ref = ARG.get(name, X), R[name]
    assert np.array_equal(np.asarray(M.BUILTINS[name](None, [a.reshape(-1, 1)], 1), float).ravel(), ref)
    assert np.array_equal([float(M.BUILTINS[name](None, [np.float64(v)], 1)) for v in a.tolist()], ref)


@pytest.mark.parametrize("ns", ["FAST_NAMESPACE", "NAMESPACE"])
def test_normcdf_normpdf(ns):
    N = getattr(expr, ns)
    cv = np.float64 if ns == "NAMESPACE" else float
    for key, fn, args in (("s_a", "normpdf", ()), ("s_b", "normpdf", (0.3, 1.7)), ("s_c", "normcdf", ()), ("s_d", "normcdf", (0.3, 1.7))):
        assert np.array_equal([N[fn](cv(v), *args) for v in X.tolist()], R[key]), (fn, args)


def test_powers():
    """Octave: x.^2, x.^3, x.^-1 of an array are x.*x, x.*x.*x, 1./x; a scalar power and other exponents are pow."""
    for e, key in ((2.0, "p_P2"), (3.0, "p_P3"), (-1.0, "p_Pm1")):
        assert np.array_equal(np.asarray(M.power(X.reshape(-1, 1), np.float64(e))).ravel(), R[key])
    assert np.array_equal(np.asarray(M.power(XP.reshape(-1, 1), X.reshape(-1, 1))).ravel(), R["pow"])
    assert np.array_equal(np.asarray(XP.copy().view(expr.VArr) ** X, float), R["pow"])


@pytest.mark.octave_exact
def test_interpreter_linear_algebra():
    A, B, C = R["la_A"], R["la_B"], R["la_C"]
    assert np.array_equal(M.mtimes(A, B), R["la_X1"])
    assert np.array_equal(M.mldivide(A, B), R["la_X2"])
    assert np.array_equal(M.mrdivide(C, A), R["la_X3"])
