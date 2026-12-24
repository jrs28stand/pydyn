"""Ancestors, shocks, log weights and guides of the particle filter, period by period, from a copy of pydyn.obc_pf (the
package is not changed): port_probe.py MODEL METHOD PERIODS -> jwork/probe_{model}_{method}.mat; port_probe.jl compares."""
import sys
import types
from scipy.io import savemat
from fit2 import *
import pydyn.obc_pf as pf

name, method, periods = sys.argv[1], sys.argv[2], int(sys.argv[3])
src = open(pf.__file__).read()
a = "            lw = lW[anc] - np.log(pi[anc]) + ly + lp - lqs - np.log(N)\n"
assert a in src
src = src.replace(a, a + "            PROBE[f't{t + 1}'] = dict(anc=anc + 1, comp=comp + 1, z=z, lw=lw, logZ=logZ.T, mean=mean.T, pi=pi, cov=cov.transpose(2, 3, 1, 0))\n")
mod = types.ModuleType("pydyn.obc_pf_probe")
mod.__package__ = "pydyn"
mod.PROBE = {}
sys.modules[mod.__name__] = mod
exec(compile(src, mod.__name__, "exec"), mod.__dict__)
P = Problem(name, 1, method, "me1-1")
th, H = P.split(to_x(P.names, P.truth))
tr, Q, rows, ys = problem(P.e, th)
r = mod.regime_particle_filter(tr, (P.levels - ys).T[:, :periods], H, Q, 1000, P.seed, obs_rows=rows)
mod.PROBE["lik"] = r.lik
savemat(f"/home/claude/obc/jwork/probe_{name}_{method}.mat", mod.PROBE)
