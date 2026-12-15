"""The compiled array path of the C-library elementary functions (pydyn/_ckernels/libm_vec.c) against the element-by-element
Python loop it replaces: same bits, same quiet fallback to numpy where ``math`` raises, same errors/warnings in the batch path."""
import math
import warnings

import numpy as np
import pytest
from scipy import special

from pydyn import _ckernel, expr

NAMES = list(_ckernel.LIBM_NAMES)
NPF = {"exp": np.exp, "log": np.log, "log10": np.log10, "log2": np.log2, "cbrt": np.cbrt, "sin": np.sin, "cos": np.cos,
       "tan": np.tan, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
       "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh, "erf": special.erf, "erfc": special.erfc}

needs_kernel = pytest.mark.skipif(_ckernel.lib() is None, reason="compiled kernels not available")


def reference(name, x):
    """The pre-kernel implementation of ``expr._ieee`` on an array."""
    mf, npf = getattr(math, name), NPF[name]
    out = np.empty(x.shape)
    o = out.reshape(-1)
    for i, v in enumerate(x.ravel().tolist()):
        try:
            o[i] = mf(v)
        except (ValueError, OverflowError):
            with np.errstate(all="ignore"):
                o[i] = npf(np.float64(v))
    return out


def sample(rng):
    edge = [0.0, -0.0, 5e-324, -5e-324, 2.2e-308, 1e-300, 1.0, -1.0, 0.5, -0.5, 2.0, 1e-8, 700.0, 709.7, 709.79, 710.0, 745.0, -745.0,
            -746.0, 1e308, -1e308, np.inf, -np.inf, np.nan, 1.0 + 2.0 ** -52, 1.0 - 2.0 ** -53, 3.0, 1e5, -1e5, 1e22]
    return np.concatenate([np.array(edge), rng.standard_normal(3000) * 3, rng.standard_normal(500) * 400,
                           rng.uniform(-1.5, 1.5, 1500), np.exp(rng.uniform(-40, 40, 800))])


@needs_kernel
@pytest.mark.parametrize("name", NAMES)
def test_array_path_matches_scalar_loop(name):
    x = sample(np.random.default_rng(7))
    f = expr.NAMESPACE[name]
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # the quiet fallback must stay quiet
        got = f(x)
    assert got.tobytes() == reference(name, x).tobytes()
    assert got.shape == x.shape and type(got) is np.ndarray


@needs_kernel
@pytest.mark.parametrize("name", ["exp", "log", "tan", "atanh", "erf"])
def test_layouts_and_dtypes(name):
    f = expr.NAMESPACE[name]
    rng = np.random.default_rng(1)
    a = rng.standard_normal((6, 7))
    for x in (a, a.T, a[::2, ::-1], np.asfortranarray(a), a[0], a[2:3, 1:2], np.array(0.3), np.array([np.nan]), np.zeros((0, 3))):
        got = f(x)
        assert got.shape == x.shape
        assert got.tobytes() == (reference(name, x) if x.size else np.empty(x.shape)).tobytes()
    xi = np.arange(5)
    assert np.array_equal(f(xi), NPF[name](xi), equal_nan=True)
    xc = np.array([0.5 + 1j, 2.0 + 0j])
    assert np.array_equal(f(xc), NPF[name](xc), equal_nan=True)
    x32 = a.astype(np.float32)
    assert f(x32).dtype == NPF[name](x32).dtype


@needs_kernel
@pytest.mark.parametrize("name", NAMES)
def test_batch_path(name):
    """VNAMESPACE (math's functions on every element): same bits as the loop; an element ``math`` raises on raises the same error."""
    v = expr.VNAMESPACE[name]
    mf = getattr(math, name)
    x = np.random.default_rng(3).uniform(*((1.1, 1.9) if name == "acosh" else (0.1, 0.9)), 500)
    assert np.asarray(v(x)).tobytes() == np.array([mf(t) for t in x.tolist()]).tobytes()
    assert isinstance(v(x), expr.VArr)
    for bad in (np.inf, -1.0, 0.0, 800.0, 1.0, -np.inf, 1e308):
        y = np.append(x, bad)
        try:
            ref = np.array([mf(t) for t in y.tolist()])
        except (ValueError, OverflowError) as e:
            with pytest.raises(type(e)) as ei:
                v(y)
            assert str(ei.value) == str(e)
        else:
            assert np.asarray(v(y)).tobytes() == ref.tobytes()
