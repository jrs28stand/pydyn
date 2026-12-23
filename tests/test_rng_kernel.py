# This file is part of pydyn, distributed under the GNU General Public License, version 3 or later (see LICENSE).
"""The compiled normal and uniform generators give the numbers of the Python code and use the same words."""
import numpy as np
import pytest

from pydyn import _ckernel
from pydyn.octave_rng import MTStream


@pytest.mark.skipif(_ckernel.lib() is None, reason="no compiled kernels")
def test_same_numbers(monkeypatch):
    rng = np.random.default_rng(0)
    for seed in range(6):
        a, b = MTStream(seed), MTStream(seed)
        monkeypatch.setattr(b, "_compiled", lambda name, k: None)
        if seed > 2:                                # small blocks: the words run out in the middle of a draw
            a._BLOCK = b._BLOCK = 64
        for k in [int(v) for v in rng.choice([1, 3, 5, 20, 31, 700, 9000], 400 if seed < 3 else 150)] + [200000]:
            f = "normals" if rng.random() < 0.7 else "uniforms"
            assert getattr(a, f)(k).tobytes() == getattr(b, f)(k).tobytes()
        assert np.array_equal(a.get_state(), b.get_state())
