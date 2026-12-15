"""Builds cases.mat: the systems of tests/test_krylov.py, run by run_cases.m under Octave 8.4 (octave_results.mat)."""
import numpy as np
from scipy import sparse
from scipy.io import savemat


def tri(n, a, b, c):
    return sparse.diags([a * np.ones(n - 1), b * np.ones(n), c * np.ones(n - 1)], [-1, 0, 1], format="csc")


def nonsym(n, seed):
    r = np.random.default_rng(seed)
    A = np.diag(4.0 + r.random(n)) + 0.6 * r.standard_normal((n, n)) * (r.random((n, n)) < 0.3)
    return A


def cases():
    out = []
    r = np.random.default_rng(1)

    def add(name, solver, A, b, **kw):
        d = dict(name=name, solver=solver, A=A, b=np.asarray(b, float).reshape(-1, 1))
        for k, v in kw.items():
            d[k] = v
        out.append(d)
    n = 30
    A1 = sparse.csc_matrix(nonsym(n, 2))
    b1 = r.standard_normal(n)
    A2 = tri(n, -1.0, 2.0, -1.0)                          # slow for unpreconditioned gmres
    b2 = np.ones(n)
    D1 = sparse.diags(1.0 / A1.diagonal()).tocsc()
    Dm = sparse.diags(A1.diagonal()).tocsc()
    # lower / upper triangular factors of A1 (no pivoting: A1 is diagonally dominant enough)
    L = sparse.tril(A1, format="csc")
    U = sparse.triu(A1, format="csc")
    Ad = A1.toarray()
    for solver in ("gmres", "bicgstab"):
        add(f"{solver}_plain", solver, A1, b1)
        add(f"{solver}_dense", solver, Ad, b1)
        add(f"{solver}_diag", solver, A1, b1, M1=Dm)
        add(f"{solver}_LU", solver, A1, b1, M1=L, M2=U)
        add(f"{solver}_denseM", solver, A1, b1, M1=Ad + 0.2 * np.eye(n))
        add(f"{solver}_tol", solver, A1, b1, tol=1e-10)
        add(f"{solver}_loose", solver, A1, b1, tol=1e-2)
        add(f"{solver}_x0", solver, A1, b1, x0=np.ones(n))
        add(f"{solver}_x0solved", solver, A1, b1, x0=np.linalg.solve(Ad, b1))
        add(f"{solver}_poisson", solver, A2, b2)
        add(f"{solver}_poisson_maxit", solver, A2, b2, maxit=3)
        add(f"{solver}_zero_rhs", solver, A1, np.zeros(n))
        Msing = sparse.diags(np.r_[np.ones(n - 1), 0.0]).tocsc()
        add(f"{solver}_singular_prec", solver, A1, b1, M1=Msing)
        add(f"{solver}_big_tol", solver, A1, b1, tol=0.5)
    add("gmres_restart5", "gmres", A2, b2, restart=5)
    add("gmres_restart5_maxit4", "gmres", A2, b2, restart=5, maxit=4)
    add("gmres_restart5_tol", "gmres", A2, b2, restart=5, tol=1e-8, maxit=20)
    add("gmres_restart_n", "gmres", A2, b2, restart=n, maxit=1)
    add("gmres_restart_n_maxit", "gmres", A2, b2, restart=n, maxit=7)
    add("gmres_restart_big", "gmres", A2, b2, restart=100)
    add("gmres_maxit_only", "gmres", A2, b2, maxit=8)
    add("gmres_maxit_big", "gmres", A2, b2, maxit=100)
    add("gmres_restart5_diag_x0", "gmres", A1, b1, restart=5, M1=Dm, x0=np.ones(n))
    add("gmres_stagnation", "gmres", sparse.csc_matrix(np.diag(np.r_[np.ones(n - 1), 1e-20])), np.ones(n), tol=1e-30, maxit=n)
    add("gmres_nan", "gmres", A1, np.r_[np.nan, np.ones(n - 1)])
    add("bicgstab_maxit3", "bicgstab", A2, b2, maxit=3)
    add("bicgstab_zero_matrix", "bicgstab", sparse.csc_matrix((n, n)), b2)
    add("bicgstab_stagnation", "bicgstab", sparse.csc_matrix(np.diag(np.r_[np.ones(n - 1), 1e-20])), np.ones(n), tol=1e-30, maxit=n)
    add("bicgstab_skew", "bicgstab", sparse.csc_matrix(np.eye(4, k=1) - np.eye(4, k=-1)), np.ones(4))
    add("bicgstab_nan", "bicgstab", A1, np.r_[np.nan, np.ones(n - 1)])
    return out


if __name__ == "__main__":
    cs = cases()
    d = {f"case_{i + 1}": c for i, c in enumerate(cs)}
    d["ncases"] = float(len(cs))
    savemat("cases.mat", d, do_compression=False)
    print(len(cs))
