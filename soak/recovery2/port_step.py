"""The model step of both ports at order 1 (and 2) on the same start and the same shocks, many periods: port_step.py
MODEL METHOD SD PERIODS writes the shocks, pydyn's observables and failures; port_step.jl compares."""
import sys
from scipy.io import savemat, loadmat
from fit2 import *

name, method, sd, periods = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
P = Problem(name, 1, method, "me1-1")
th, H = P.split(to_x(P.names, P.truth))
tr, Q, rows, ys = problem(P.e, th)
d = loadmat(f"/home/claude/obc/jwork/draws/{name}.mat", simplify_cells=False)[f"draws_{method}"][0, 0]
s = dict(en.DEFAULTS, members=1000, draws="random", moment_matching=False, seed=P.seed)
X = tr.initial(en.Draws(s))
tr.max_failed = 1000
rng = np.random.default_rng(5)
U = sd * rng.standard_normal((periods, Q.shape[0], 1000))
O, F, W = [], [], []
for t in range(periods):
    X, failed = tr.step(X, U[t])
    failed = np.zeros(1000, bool) if failed is None else np.asarray(failed, bool)
    X = np.where(failed[None, :], 0.0, X)
    O.append(X[rows].copy()); F.append(failed); W.append(tr.binding[:, 0].copy())
savemat(f"/home/claude/obc/jwork/step_{name}_{method}.mat", dict(U=U, O=np.array(O), F=np.array(F, float), B=np.array(W, float)))
print(name, method, "pydyn failures", int(np.sum(F)), "binding share", round(float(np.mean(W)), 3))
