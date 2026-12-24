"""The order-1 particle filter differs between the ports on the same draws: pydyn's state, guide (both sides) and step at
chosen periods, written out for port_o1.jl.   port_o1.py MODEL PERIOD..."""
import sys
from scipy.io import savemat
from fit2 import *
import pydyn.obc_pf as pf

name, periods = sys.argv[1], [int(a) for a in sys.argv[2:]]
METHOD = os.environ.get("O1_METHOD", "c")
P = Problem(name, 1, METHOD, "me1-1")
th, H = P.split(to_x(P.names, P.truth))
tr, Q, rows, ys = problem(P.e, th)
Y = (P.levels - ys).T
kept, state = {}, dict(t=0)
_prep, _sides = pf._Local.prepare, pf._sides


def prepare(self, X):
    state["X"] = X.copy()
    return _prep(self, X)


def sides(loc, y, Li, iterations, chunk=4000, N=None):
    out = _sides(loc, y, Li, iterations, chunk, N)
    state["t"] += 1
    if state["t"] in periods:
        kept[f"t{state['t']}"] = dict(X=state["X"], y=y, Li=Li, logZ=out[0].T, mean=out[1].T,
                                      cov=np.transpose(out[2], (2, 3, 1, 0)))
    return out


pf._Local.prepare, pf._sides = prepare, sides
pf.regime_particle_filter(tr, Y[:, :max(periods)], H, Q, 1000, P.seed, obs_rows=rows)
kept["B"] = pf._shock_basis(np.diag(np.sqrt(np.diag(Q))))
savemat(f"/home/claude/obc/jwork/o1_{name}_{METHOD}.mat", kept)
