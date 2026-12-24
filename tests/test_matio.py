"""pydyn.matio.savemat writes the bytes scipy.io.savemat writes (the header's time apart)."""
import io

import numpy as np
import pytest
import scipy.io

from pydyn import matio


def _data():
    rng = np.random.default_rng(0)
    d = {}
    for dt in (np.float64, np.float32, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64):
        for shp in ((), (0,), (1,), (3,), (5,), (1, 1), (2, 2), (3, 1), (1, 7), (0, 3), (2, 3, 4), (2, 0, 2), (2, 2, 2, 2)):
            d[f"v_{np.dtype(dt).name}_{'x'.join(map(str, shp)) or 's'}"] = (rng.standard_normal(shp) * 100).astype(dt)
    d["bool"] = np.array([True, False])
    d["cplx"] = np.array([1 + 2j, 3.0])
    d["fortran"] = np.asfortranarray(rng.random((4, 5)))
    d["strided"] = rng.random((6, 6))[::2, ::3]
    d["bigendian"] = rng.random(3).astype(">f8")
    d["s"] = {"x": rng.random(4), "y": {"z": np.arange(3.0), "w": "hello"},
              "c": np.array([np.arange(3.0), "a", np.zeros((2, 2))], dtype=object).reshape(-1, 1)}
    d["str"] = "text"
    d["empty"] = {}
    # dicts as structs: nesting, empty values, a one-letter name (its names element is a small one), names scipy skips
    d["t"] = {"a": {"b": {}}, "abc": 1.5, "n": np.zeros((0, 0)), "flag": True, "k": np.float32(2)}
    d["one"] = {"a": 1}
    d["skipped"] = {"keep": 1.0, "_hidden": 2.0, "1st": 3.0}
    d["long"] = {"a_name_of_thirty_one_characters": 0.0}
    return d


@pytest.mark.parametrize("oned_as", ["row", "column"])
@pytest.mark.parametrize("long_names", [False, True])
def test_same_bytes_as_scipy(oned_as, long_names):
    a, b = io.BytesIO(), io.BytesIO()
    scipy.io.savemat(a, _data(), do_compression=False, oned_as=oned_as, long_field_names=long_names)
    matio.savemat(b, _data(), do_compression=False, oned_as=oned_as, long_field_names=long_names)
    A, B = a.getvalue(), b.getvalue()
    assert len(A) == len(B) and A[:60] == B[:60] and A[128:] == B[128:]


def test_compressed_and_loadable(tmp_path):
    p = tmp_path / "x.mat"
    matio.savemat(str(p), {"a": np.arange(6.0).reshape(2, 3)}, do_compression=True, oned_as="column")
    assert np.array_equal(scipy.io.loadmat(str(p))["a"], np.arange(6.0).reshape(2, 3))
