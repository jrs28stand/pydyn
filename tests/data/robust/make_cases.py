"""Sparse systems for the exactness tests of A\\b (singular included) and of sim1.m's lin_solve_robust (run_cases.m gives Octave 8.4's)."""
import numpy as np
from scipy import sparse
from scipy.io import savemat

r = np.random.default_rng(11)
cases = {}


def rnd(n, dens):
    return sparse.random(n, n, density=dens, random_state=r, format="csc") + sparse.identity(n, format="csc") * 3


def add(name, A, b):
    cases[name] = dict(A=sparse.csc_matrix(A), b=np.asarray(b, float).reshape(-1, 1))


n = 30
A = rnd(n, 0.1)
add("regular", A, r.standard_normal(n))
# structurally singular: an empty column
B = A.tolil(); B[:, 7] = 0; B[7, :] = B[7, :]
add("empty_col_consistent", B.tocsc(), (B @ r.standard_normal(n)))
add("empty_col_inconsistent", B.tocsc(), r.standard_normal(n))
# numerically singular: a repeated row and column combination
C = A.tolil(); C[5, :] = C[4, :]
Cc = C.tocsc()
add("dup_row_inconsistent", Cc, r.standard_normal(n))
x0 = r.standard_normal(n)
add("dup_row_consistent", Cc, Cc @ x0)
# Irreversible-investment like: a dependent equation pair in a stacked block structure
S = sparse.block_diag([rnd(4, 0.6) for _ in range(8)], format="lil")
S[4 * 3 + 1, :] = S[4 * 3, :]
S = S.tocsc()
add("block_dup", S, S @ r.standard_normal(32))
add("block_dup_inconsistent", S, r.standard_normal(32))
# singular tridiagonal and triangular
T = sparse.diags([np.ones(11), np.r_[1., 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1], np.ones(11)], [-1, 0, 1], format="csc")
add("tri_singular", T, r.standard_normal(12))
U = sparse.triu(rnd(10, 0.5)).tolil(); U[4, 4] = 0
add("upper_zero_diag", U.tocsc(), r.standard_normal(10))
# a nonfinite right-hand side and the near-singular case that goes to bicgstab / gmres
nb = r.standard_normal(n); nb[3] = np.nan
add("nan_rhs", A, nb)
W = A.tolil(); W[:, 9] = W[:, 8] * (1 + 1e-9)
add("near_singular", W.tocsc(), r.standard_normal(n))
add("zero_rhs", A, np.zeros(n))
add("tiny_rhs", A, 1e-9 * r.standard_normal(n))
savemat("cases.mat", {f"c{i + 1}": dict(name=k, A=v["A"], b=v["b"]) for i, (k, v) in enumerate(cases.items())} | {"ncases": len(cases)})
