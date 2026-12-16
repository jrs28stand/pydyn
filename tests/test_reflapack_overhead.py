"""The faster call layer of pydyn.reflapack returns what the plain code returned."""
import numpy as np
import pytest

from pydyn import reflapack as rl


def _old_norm1(A):
    A = np.abs(np.asarray(A, float))
    if A.size == 0:
        return 0.0
    s = np.cumsum(A, axis=0)[-1]
    an = 0.0
    for v in s:
        if not np.isfinite(v):
            return float(v)
        an = max(an, float(v))
    return an


def test_norm1_equals_loop():
    rng = np.random.default_rng(0)
    for shape in ((1, 1), (3, 3), (6, 4), (2, 9)):
        A = rng.standard_normal(shape) * 10.0 ** rng.integers(-5, 5)
        assert np.float64(rl.norm1(A)).tobytes() == np.float64(_old_norm1(A)).tobytes()
    for bad in (np.inf, -np.inf, np.nan):
        A = rng.standard_normal((4, 4))
        A[2, 1] = bad
        assert np.float64(rl.norm1(A)).tobytes() == np.float64(_old_norm1(A)).tobytes() or (np.isnan(rl.norm1(A)) and np.isnan(_old_norm1(A)))
    assert rl.norm1(np.zeros((0, 0))) == 0.0


@pytest.mark.skipif(not rl.available(), reason="reference libraries not available")
def test_ptr_is_the_data_address():
    a = np.zeros((4, 5))
    for x in (a, np.asfortranarray(a), a[::2], a.T, a[:, ::2], np.zeros(0), np.zeros(3, np.int32), np.array(1.0)):
        assert rl._ptr(x).value == (x.__array_interface__["data"][0] or None)
    ro = np.zeros(3)
    ro.flags.writeable = False
    assert rl._ptr(ro).value == ro.__array_interface__["data"][0]


@pytest.mark.skipif(not rl.available(), reason="reference libraries not available")
def test_qz_and_qr_cached_paths_repeatable():
    rng = np.random.default_rng(1)
    E, D = rng.standard_normal((6, 6)), rng.standard_normal((6, 6))
    r1 = rl.mjdgges(E, D, 1.000001)
    r2 = rl.mjdgges(E, D, 1.000001)                    # second call: the cached selection callback
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(r1, r2))
    A = rng.standard_normal((6, 3))
    q1, q2 = rl.qr_q(A), rl.qr_q(A)
    assert q1.tobytes() == q2.tobytes()
