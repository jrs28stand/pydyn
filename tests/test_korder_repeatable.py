# This file is part of pydyn, distributed under the GNU General Public License, version 3 or later (see LICENSE).
"""The k-order library gives the same bits in every process (Dynare's thread pool orders its jobs by address: see korder/build.sh)."""
import os
import subprocess
import sys

import pytest

import pydyn

MOD = """var c k a; varexo e; parameters bet g al de rh; bet=0.99; g=2; al=0.36; de=0.025; rh=0.9;
model; c^(-g)=bet*c(+1)^(-g)*(al*exp(a(+1))*k^(al-1)+1-de); k=exp(a)*k(-1)^al+(1-de)*k(-1)-c; a=rh*a(-1)+e; end;
steady_state_model; a=0; k=((1/bet-1+de)/al)^(1/(al-1)); c=k^al-de*k; end;
shocks; var e; stderr 0.01; end;
stoch_simul(order=3, irf=0, noprint, nograph);
"""
CODE = """import sys, contextlib, io, hashlib, numpy as np, pydyn
with contextlib.redirect_stdout(io.StringIO()):
    dr = pydyn.dynare(sys.argv[1]).oo_["dr"]
print(hashlib.md5(b"".join(np.asarray(dr[k], float).tobytes() for k in ("g_0", "g_1", "g_2", "g_3"))).hexdigest())"""


@pytest.mark.skipif(not os.environ.get("DYNARE_PREPROCESSOR"), reason="DYNARE_PREPROCESSOR not set")
def test_same_bits_in_every_process(tmp_path):
    if pydyn.korder.load_library() is None:
        pytest.skip("no k-order library")
    (tmp_path / "m.mod").write_text(MOD)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    out = {subprocess.run([sys.executable, "-c", CODE, "m.mod"], cwd=tmp_path, env=env, capture_output=True, text=True, check=True).stdout
           for _ in range(4)}
    assert len(out) == 1


@pytest.mark.skipif(not os.environ.get("DYNARE_PREPROCESSOR"), reason="DYNARE_PREPROCESSOR not set")
def test_blas_of_each_mode(tmp_path, monkeypatch):
    """The default mode may use scipy's BLAS (last digits); without the regrouped paths and in Octave mode the library uses the one it is linked
    with, whatever was used before, and a rule solved with one is not handed out for the other."""
    import numpy as np
    from pydyn import korder, reflapack
    lib = korder.load_library()
    if not hasattr(lib, "pydyn_blas_select"):
        pytest.skip("the k-order library was built before korder/blas_switch.c")
    (tmp_path / "m.mod").write_text(MOD)
    m = pydyn.Model(pydyn.run_preprocessor(tmp_path / "m.mod"))

    def solve(on):
        monkeypatch.setenv("PYDYN_REGROUP", on)
        r = korder.k_order(m, order=3)
        assert lib._pydyn_blas == (on == "1" and not reflapack.exact())
        return r
    korder._CACHE.clear()
    a, b = solve("0"), solve("1")
    assert len(korder._CACHE) == 2
    for k in ("ghx", "ghxx", "ghxxx", "g_3"):
        assert np.abs(a[k] - b[k]).max() <= 1e-11 * np.abs(a[k]).max()
    korder._CACHE.clear()
    c = solve("0")
    assert all(np.array_equal(a[k], c[k]) for k in a if isinstance(a[k], np.ndarray))
    if reflapack.available():
        with reflapack.octave_exact():
            korder._CACHE.clear()
            c = solve("1")
        assert np.array_equal(a["g_3"], c["g_3"])
