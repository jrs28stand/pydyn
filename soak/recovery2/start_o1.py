"""Why the order-1 particle filter's start differs between the ports: the Lyapunov matrix of the states, its square root.
start_o1.py MODEL export            writes pydyn's P0;   start_o1.jl MODEL writes JDyn's;   start_o1.py MODEL compare"""
import json
import sys
from scipy.io import loadmat, savemat
from models import *

name, what = sys.argv[1], sys.argv[2]
W = "/home/claude/obc/jwork/p0_%s_%s.mat"
if what == "export":
    e = enkf_est(name, 1)
    tr = problem(e, truth(e))[0]
    savemat(W % (name, "py"), dict(P0=tr.P0s, G=tr.h.ghx[tr.h.ist], S=tr.h.SigS))
else:
    a = loadmat(W % (name, "py"))
    j = json.load(open(W[:-3] % (name, "jl") + "json"))
    n = a["P0"].shape[0]
    b = {k: np.array(v).reshape(n, n, order="F") for k, v in j.items()}
    w, V = np.linalg.eigh(a["P0"])
    Ra, Rb = en.sym_root(a["P0"]), en.sym_root(b["P0"])
    res = lambda d: np.abs(d["G"] @ d["P0"] @ d["G"].T + d["S"] - d["P0"]).max()
    print(f"{name}: states {len(w)}, eigenvalues of P0 below 1e-12 of the largest: {(w < 1e-12 * w[-1]).sum()}; "
          f"smallest/largest {w[0] / w[-1]:.1e}")
    print(f"  difference between ports: transition {np.abs(a['G'] - b['G']).max():.1e}, shock covariance {np.abs(a['S'] - b['S']).max():.1e}, "
          f"P0 {np.abs(a['P0'] - b['P0']).max():.1e} (largest element {np.abs(a['P0']).max():.1e}), square root {np.abs(Ra - Rb).max():.1e}")
    print(f"  Lyapunov residual: pydyn {res(a):.1e}, JDyn {res(b):.1e}")
    # JDyn's matrices through pydyn's solver: is it the solver or the inputs?
    from scipy.linalg import solve_discrete_lyapunov
    P = solve_discrete_lyapunov(b["G"], b["S"]); P = (P + P.T) / 2
    print(f"  JDyn's inputs in scipy's solver: root differs from pydyn's by {np.abs(en.sym_root(P) - Ra).max():.1e}, "
          f"from JDyn's by {np.abs(en.sym_root(P) - Rb).max():.1e}")
