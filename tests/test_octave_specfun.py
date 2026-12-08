"""pydyn.octave_specfun against Octave 8.4 / statistics 1.6.3 (tests/data/octave_specfun.npz, written by
tools/verify_optimisers/octave/gen_octave_specfun_fixture.m: one scalar call per element), bit for bit; erfcinv and gamma also
against liboctave's own functions when Octave's library is installed."""
import ctypes
import math
from pathlib import Path

import numpy as np
import pytest

from pydyn import octave_specfun as sf

DATA = Path(__file__).resolve().parent / "data" / "octave_specfun.npz"


@pytest.fixture(scope="module")
def ref():
    return np.load(DATA)


def _eq(a, b):
    return a == b or (math.isnan(a) and math.isnan(b))


@pytest.mark.parametrize("tail,col", [("lower", 0), ("upper", 1)])
def test_gammainc(ref, tail, col):
    bad = [(x, a) for (x, a), r in zip(ref["gi_in"], ref["gi_out"][:, col]) if not _eq(sf.gammainc(x, a, tail), r)]
    assert not bad, bad[:3]


@pytest.mark.parametrize("name,col,f", [
    ("gammaincinv", 0, lambda q: sf.gammaincinv(q[0], q[1])),
    ("gaminv", 1, lambda q: sf.gaminv(q[0], q[1], q[2])),
    ("betainv", 2, lambda q: sf.betainv(q[0], q[3], q[4])),
    ("norminv", 3, lambda q: sf.norminv(q[0], q[2], q[1])),
    ("wblinv", 4, lambda q: sf.wblinv(q[0], q[2], q[3])),
    ("betacdf", 5, lambda q: sf.betacdf(q[0], q[3], q[4])),
    ("betapdf", 6, lambda q: sf.betapdf(q[0], q[3], q[4])),
])
def test_inverse_cdfs(ref, name, col, f):
    bad = [q.tolist() for q, r in zip(ref["q_in"], ref["q_out"][:, col]) if not _eq(f(q), r)]
    assert not bad, (name, bad[:3])


def _liboctave():
    for p in ("/usr/lib/x86_64-linux-gnu/octave/8.4.0/liboctave.so.10",):
        if Path(p).exists():
            return ctypes.CDLL(p)
    return None


def test_erfcinv_and_gamma_against_liboctave():
    L = _liboctave()
    if L is None:
        pytest.skip("liboctave 8.4 not installed")
    f, g = L._ZN6octave4math7erfcinvEd, L._ZN6octave4math5gammaEd
    for h in (f, g):
        h.restype, h.argtypes = ctypes.c_double, [ctypes.c_double]
    rng = np.random.default_rng(5)
    xs = np.concatenate([rng.uniform(0, 2, 20000), 10 ** rng.uniform(-300, 0, 2000), 2 - 10 ** rng.uniform(-16, 0, 2000),
                         [0.0, 2.0, 0.0485, 1.9515, 1.0]])
    assert all(_eq(sf.erfcinv(x), f(x)) for x in xs)
    gs = np.concatenate([rng.uniform(0.01, 170, 5000), rng.uniform(-10, 0.01, 500)])
    assert all(_eq(sf.gamma(x), g(x)) for x in gs)


@pytest.mark.octave_exact
def test_prior_bounds_use_octave_quantiles_in_octave_mode():
    """prior_bounds.m with prior_trunc: Octave's quantiles in Octave mode (the e_a bound of fs2000 is 1999.9956546684411 in
    Octave; scipy's 1999.995654668444)."""
    from pydyn.priors import Prior
    import inspect
    assert "_bounds_octave" in dict(inspect.getmembers(Prior))
    s, nu = 0.00079999652377852931, 2.0
    assert 1.0 / math.sqrt(sf.gaminv(1e-10, nu / 2.0, 2.0 / s)) == 1999.9956546684411
    assert sf.betainv(1e-10, 2.5, 3.5) == 3.8512385973595831e-05
    assert sf.norminv(1e-10, 0.0085, 0.003) == -0.010584022698485247


def test_jdyn_quantile_fixture_672():
    """An independent Octave 8.4 / statistics 1.6.3 fixture: 7 functions x 672 cases, exact doubles (tests/data/
    octave_quantiles_672.csv, from JDyn commit ebd5bcb, generator tools/verify_optimisers/octave/octave_quantiles_672_gen.m).
    The last column is gammainc(p*a*3, a) as the generator computes it ((p*a)*3: its header says 3*p*a, which rounds
    differently in 48 rows)."""
    import csv
    from pathlib import Path
    path = Path(__file__).resolve().parent / "data" / "octave_quantiles_672.csv"
    rows = [r for r in csv.reader(ln for ln in open(path) if not ln.startswith("#"))][1:]
    assert len(rows) == 672
    for r in rows:
        p, a, b = (float(v) for v in r[:3])
        ref = [float(v) for v in r[3:10]]
        got = [sf.betainv(p, a, b), sf.gaminv(p, a, b), sf.norminv(p, a, b), sf.wblinv(p, a, b), sf.gammaincinv(p, a),
               sf.betainc(p, a, b), sf.gammainc(p * a * 3, a)]
        for g, e in zip(got, ref):
            assert g == e or (math.isnan(g) and math.isnan(e)), (r[:3], got, ref)
