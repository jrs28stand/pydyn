"""Octave's old RANLIB generators (rand/randn 'seed'), bit for bit against Octave 8.4
(reference/rf6/old_generators_octave.m wrote old_generators_octave.txt)."""
from pathlib import Path

import numpy as np
import pytest

from pydyn import matlab as M
from pydyn.octave_rng import OldRanlib

REF = Path(__file__).resolve().parent.parent / "reference" / "rf6" / "old_generators_octave.txt"


def _lines():
    return [ln.split() for ln in REF.read_text().splitlines()]


def test_streams_match_octave_for_several_seeds():
    n = 0
    for p in _lines():
        if p[0] in "NU":
            s, v = float(p[1]), np.array(p[2:], float)
            r = OldRanlib()
            r.setcgn(2 if p[0] == "N" else 1)
            r.seed_from_double(s)
            g = r.normals(len(v)) if p[0] == "N" else r.uniforms(len(v))
            np.testing.assert_array_equal(g, v)
            n += 1
        elif p[0] == "L":      # 20000 normals: reaches the wedge and tail branches of snorm
            r = OldRanlib()
            r.setcgn(2)
            r.seed_from_double(3)
            x = r.normals(20000)
            assert x.sum() == float(p[1]) and x[-1] == float(p[2]) and np.abs(x).max() == float(p[3])
    assert n == 16


def test_interpreter_seed_and_state_switching():
    ln = {p[0]: np.array(p[1:], float) for p in _lines() if p[0] in "IJ"}
    o = M.run("randn('seed',5); a=randn(3,1); randn('state',2); b=randn(3,1); rand('state',1); c=rand(2,1);"
              "randn('seed',5); a2=randn(3,1);"
              "randn('state',1); d=randn(2,1); rand('seed',9); e=rand(2,1); f=randn(2,1);")
    np.testing.assert_array_equal(np.concatenate([o[k].ravel() for k in ("a", "b", "c", "a2")]), ln["I"])
    np.testing.assert_array_equal(np.concatenate([o[k].ravel() for k in ("d", "e", "f")]), ln["J"])


def test_seed_query_and_dynare_style_use():
    o = M.run("rand('seed',1); a=rand('seed'); rand(1,3); b=rand('seed'); randn('seed',2); randn(5,1); c=randn('seed');"
              "rand('state',3); q=rand(1,2); rand('seed',4); x=rand(1,3); rand('state',3); y=rand(1,2);")
    assert o["a"] == 1.0000000000000002 and o["b"] == 7.0718072271135638e+20 and o["c"] == 1.54933622584889e+131
    np.testing.assert_allclose(o["x"].ravel(), [0.12851665914058685, 0.58453190326690674, 0.27052631974220276], rtol=0, atol=0)
    np.testing.assert_array_equal(o["q"], o["y"])           # 'state' switches back to the Mersenne Twister
    # the dynrbc idiom: randn('seed', 1); 40 shocks scaled
    o = M.run("randn('seed',1); e = randn(40,1)*0.02;")
    r = OldRanlib()
    r.setcgn(2)
    r.seed_from_double(1)
    np.testing.assert_array_equal(o["e"].ravel(), r.normals(40) * 0.02)


def test_refusals_and_errors():
    with pytest.raises(M.Unsupported):
        M.run("rand('seed','reset');")                      # clock
    with pytest.raises(M.Unsupported):
        M.run("randn('seed',1); x = rand(2,1);")           # the uniform generator was never seeded (clock)
    with pytest.raises(M.Unsupported):
        M.run("x = rand('seed');")
    with pytest.raises(M.MatlabError, match="seed must be a real scalar"):
        M.run("rand('seed',[1 2]);")
