"""Test of the cause of the order-1 gap: order-1 particle filter with the start covariance's round-off eigenvalues set to zero
(a patched square root in this process only).  nullroot.py MODEL ; nullroot.jl MODEL does the same in JDyn."""
import sys
from fit2 import *

def sym_root(S):
    S = np.asarray(S, float)
    d = np.diag(S)
    if not S.size or np.count_nonzero(S - np.diag(d)) == 0:
        return np.diag(np.sqrt(np.maximum(d, 0.0)))
    w, V = np.linalg.eigh((S + S.T) / 2)
    return (V * np.sqrt(np.where(w > 1e-13 * w.max(), w, 0.0))) @ V.T

name = sys.argv[1]
P = Problem(name, 1, "c", "me1-1")
th, H = P.split(to_x(P.names, P.truth))
for label, root in (("as is", en.sym_root), ("zeroed", sym_root)):
    old, en.sym_root = en.sym_root, root
    print(name, "pydyn", label, repr(float(np.sum(P(to_x(P.names, P.truth))))), flush=True)
    en.sym_root = old
