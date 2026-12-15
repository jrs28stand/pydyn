"""The compiled array path of the C-library elementary functions (pydyn/_ckernels/libm_vec.c) against the element-by-element
Python loop it replaces: same bits, same quiet fallback to numpy where ``math`` raises, same errors/warnings in the batch path."""
import math
import warnings

import numpy as np
import pytest
from scipy import special

from pydyn import _ckernel, expr

NAMES = [n for n in _ckernel.LIBM_NAMES if n not in ('log1p', 'expm1')]
NPF = {"exp": np.exp, "log": np.log, "log10": np.log10, "log2": np.log2, "cbrt": np.cbrt, "sin": np.sin, "cos": np.cos,
       "tan": np.tan, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
       "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh, "erf": special.erf, "erfc": special.erfc, "log1p": np.log1p, "expm1": np.expm1}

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


# ------------------------------------------------------------------------------------------ matlab._libm, estimation._libm_elem, _vpow

def random_bits(seed, n=60000):
    rng = np.random.default_rng(seed)
    return np.concatenate([sample(rng), rng.integers(0, 2 ** 64, size=n, dtype=np.uint64).view(np.float64)])


def run(f, *a):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = f(*a)
    return r, [(x.category, str(x.message)) for x in w]


def old_matlab_libm(npf, mf):
    def f(x):
        out = np.empty(x.shape)
        flat, o = x.reshape(-1), out.reshape(-1)
        for i, v in enumerate(flat.tolist()):
            try:
                o[i] = mf(v)
            except (ValueError, OverflowError):
                o[i] = npf(np.float64(v))
        return out
    return f


@needs_kernel
@pytest.mark.parametrize("name", NAMES + ["log1p", "expm1"])
def test_matlab_libm(name):
    from pydyn import matlab
    npf, mf = NPF[name], getattr(math, name)
    new, old = matlab._libm(npf, mf), old_matlab_libm(npf, mf)
    for x in (random_bits(11), random_bits(12)[::3].reshape(-1, 1)[:, ::-1], np.array(0.25), np.array([[0.5, -1.0, 0.0]])):
        x = np.asarray(x, float)
        (a, wa), (b, wb) = run(new, x), run(old, x)
        assert a.shape == b.shape and a.tobytes() == b.tobytes()
        assert wa == wb                               # the same warnings, in the same order
    assert new(np.arange(4)).dtype == npf(np.arange(4)).dtype
    assert run(new, np.float64(0.7 if name in ("asin", "acos", "atanh") else 1.3))[0] == mf(0.7 if name in ("asin", "acos", "atanh") else 1.3)


def old_libm_elem(x, npf, mf):
    x = np.asarray(x)
    with np.errstate(all="ignore"):
        out = npf(x)
    of = out.reshape(-1)
    for i, v in enumerate(x.reshape(-1).tolist()):
        try:
            of[i] = mf(v)
        except (ValueError, OverflowError):
            pass
    return out


@needs_kernel
@pytest.mark.parametrize("name", ["log", "exp", "log10"])
def test_estimation_libm_elem(name, monkeypatch):
    from pydyn import estimation, reflapack
    monkeypatch.setattr(reflapack, "exact", lambda: True)
    npf, mf = NPF[name], getattr(math, name)
    x = random_bits(21)
    for xx in (x, x[:6000].reshape(60, 100), x[:6000].reshape(60, 100).T, x[:3000].reshape(30, 100)[:, ::2], np.array(2.5), x[:5]):
        (a, wa), (b, wb) = run(estimation._libm_elem, xx, npf, mf), run(old_libm_elem, xx, npf, mf)
        assert a.shape == b.shape and a.tobytes() == b.tobytes()
        assert wa == wb


@needs_kernel
def test_vpow():
    from pydyn.expr import VArr, _vpow
    rng = np.random.default_rng(5)
    bits = lambda n: rng.integers(0, 2 ** 64, size=n, dtype=np.uint64).view(np.float64)
    edge = np.array([0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, 3.0, -3.0, 1e-300, 1e300, 5e-324, np.inf, -np.inf, np.nan, 10.0, 0.1, 1e10,
                     -1e10, 2.5, -2.5, 1074.0, 1023.0, 1024.0, -1075.0])
    base = np.concatenate([edge.repeat(len(edge)), rng.standard_normal(3000) * 3, np.abs(rng.standard_normal(3000)) * 1e3])
    expo = np.concatenate([np.tile(edge, len(edge)), rng.standard_normal(3000) * 10, rng.standard_normal(3000) * 300])

    def old(b, e):
        if isinstance(e, np.ndarray):
            return np.fromiter(map(math.pow, b.ravel().tolist(), e.ravel().tolist()), float, b.size).reshape(b.shape)
        return np.fromiter(map(math.pow, b.ravel().tolist(), [float(e)] * b.size), float, b.size).reshape(b.shape)

    def both(b, e):
        try:
            r = old(b, e)
        except (ValueError, OverflowError) as exc:
            with pytest.raises(type(exc)) as ei:
                _vpow(b, e)
            assert str(ei.value) == str(exc)
            return
        got = _vpow(b, e)
        assert isinstance(got, VArr) and got.shape == r.shape and np.asarray(got).tobytes() == r.tobytes()

    # chunks without a raising pair must match bit for bit; every raising chunk must raise the same error
    for b, e in ((rng.uniform(0.1, 5, 4000), rng.uniform(-30, 30, 4000)), (bits(4000).clip(1e-300, 1e300), np.nan_to_num(bits(4000), nan=0.5)),
                 (np.abs(base[:5000]) + 1e-3, expo[:5000] / 300), (rng.uniform(0.1, 5, 4000), 2.5), (rng.uniform(0.1, 5, (40, 50)), 3.0)):
        both(b, e)
    for k in range(0, len(base) - 1, 7):               # one pair at a time among benign ones: all edge pairs, raising or not
        b = np.append(rng.uniform(0.5, 2, 20), base[k]); e = np.append(rng.uniform(-2, 2, 20), expo[k])
        both(b, e)
        both(b, float(expo[k]))
