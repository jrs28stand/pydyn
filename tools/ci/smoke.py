"""First steps with an installed pydyn: which parts are there, one model at order 1, its responses and a small estimation."""
import platform
import sys
import time
from pathlib import Path

import numpy as np

import pydyn
from pydyn import _ckernel, _parallel

print("system      ", platform.platform(), "python", sys.version.split()[0], "numpy", np.__version__)
print("pydyn from  ", Path(pydyn.__file__).parent)
try:
    _ckernel._numpy_blas()
    _ckernel.build()
    why = ""
except Exception as e:                                  # say why, the package itself falls back without a word
    why = f"{type(e).__name__}: {e}"
print("C kernels   ", "loaded" if _ckernel.lib() is not None else f"NOT loaded ({why})")
try:
    pydyn.korder.load_library()
    print("k-order     ", "loaded")
except Exception as e:
    print("k-order     ", f"NOT loaded ({type(e).__name__})")
print("fork        ", "yes" if sys.platform.startswith("linux") else "no: chains run one after the other")

Path("m.mod").write_text("""
var y p r a; varexo e u; parameters b k f s;
b=0.99; k=0.1; f=1.5; s=0.8;
model(linear); y=y(+1)-(r-p(+1))+a; p=b*p(+1)+k*y; r=f*p+0.1*y+u; a=s*a(-1)+e; end;
steady; check;
shocks; var e; stderr 0.1; var u; stderr 0.05; end;
varobs y p;
stoch_simul(order=1,irf=8,nograph);
estimated_params; s, beta_pdf, 0.7, 0.1; stderr e, inv_gamma_pdf, 0.1, 2; end;
estimation(datafile='d.csv',mode_compute=4,mh_replic=500,mh_nblocks=2,mh_jscale=0.8,nograph) y;
""")
rng = np.random.default_rng(0)
a, rows = 0.0, []
for _ in range(80):
    a = 0.8 * a + 0.1 * rng.normal()
    rows.append((a + 0.05 * rng.normal(), 0.5 * a + 0.02 * rng.normal()))
Path("d.csv").write_text("y,p\n" + "\n".join(f"{x:.10f},{z:.10f}" for x, z in rows) + "\n")
t = time.time()
res = pydyn.dynare("m.mod", quiet=True)
print("response    ", np.asarray(res.oo_.irfs.y_e).ravel()[:3])
print("mode        ", float(res.oo_.posterior_mode.parameters.s), float(res.oo_.posterior_mode.shocks_std.e))
print("mean        ", float(res.oo_.posterior_mean.parameters.s))
print(f"seconds      {time.time() - t:.1f}")
print("SMOKE OK")
