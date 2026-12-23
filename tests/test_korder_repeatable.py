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
