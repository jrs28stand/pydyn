"""The comparison of options_ with what it was (pydyn.results._Snapshot), against flattening it anew."""
import random

from pydyn import results as R
from pydyn.matlab import Struct


def _random_struct(rng, depth=0):
    s = Struct()
    for i in range(rng.randint(0, 6)):
        s[f"f{i}"] = _random_struct(rng, depth + 1) if depth < 3 and rng.random() < 0.3 else object()
    return s


def _structs(s):
    yield s
    for v in s.values():
        if isinstance(v, Struct):
            yield from _structs(v)


def _same(a, b):
    return list(a) == list(b) and all(a[k] is b[k] for k in a)


def test_snapshot_against_flatten():
    rng = random.Random(1)
    patched = 0
    for _ in range(4000):
        s = _random_struct(rng)
        flat, snap = R.flatten(s), R._Snapshot(s)
        assert snap.diff(s) == [] and snap.unchanged(R._copy_tree(s))
        t = R._copy_tree(s) if rng.random() < 0.5 else s
        for _ in range(rng.randint(1, 3)):
            d = rng.choice(list(_structs(t)))
            what = rng.choice(["set", "set", "set", "delete", "new", "reorder", "struct", "leaf"])
            keys = list(d)
            if what == "new" or not keys:
                d[f"n{rng.randint(0, 3)}"] = object()
                continue
            k = rng.choice(keys)
            if what == "set":
                d[k] = d[k] if isinstance(d[k], Struct) else object()
            elif what == "delete":
                del d[k]
            elif what == "reorder":
                d[k] = d.pop(k)
            elif what == "struct":
                d[k] = _random_struct(rng, 2)
            else:
                d[k] = object()
        now, got = R.flatten(t), snap.diff(t)
        if got is None:
            continue
        new = dict(flat)
        new.update(got)
        patched += bool(got)
        assert _same(new, now)
        assert bool(got) == (not _same(flat, now))
        assert snap.diff(t, adopt=True) is not None and snap.diff(t) == []
    assert patched > 500


def test_live_options_follow_writes():
    """The smoother's live options are kept between pulls until one of them is written."""
    import numpy as np
    class Bare(R.Results):
        options_ = None                       # (a property of the interpreter's global in Results)
    res = Bare.__new__(Bare)
    res.options_ = R.default_options()
    first = res._live_options()
    assert res._live_options() == first
    res.options_["kalman_algo"] = np.float64(3)
    assert res._live_options()["kalman_algo"] == 3.0
    res.options_ = R._copy_tree(res.options_)
    res.options_["skewed_kalman"]["prune_tol"] = np.float64(0.5)
    assert res._live_options()["skewed_kalman"]["prune_tol"] == 0.5
    res.options_["filter_step_ahead"] = np.array([1.0, 2.0])
    res._live_options()
    res.options_["filter_step_ahead"][0] = 4.0
    assert res._live_options()["filter_step_ahead"] == res.opt("filter_step_ahead")
