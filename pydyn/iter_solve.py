# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
#
# Port of the choices of Dynare 7.2's matlab/perfect-foresight-models/lin_solve.m (Copyright (C) 1996-2025 Dynare Team,
# GPL-3.0-or-later), modified in 2026 for Python.
"""``lin_solve.m`` for ``stack_solve_algo`` 0, 2 and 3: the linear system ``A x = b`` of a Newton step of the stacked perfect foresight
problem.

* ``stack_solve_algo = 0`` (and ``force_lu``): ``A \\ b``.
* ``stack_solve_algo = 2`` (GMRES) and ``3`` (BiCGStab): Dynare's preconditioners (``options_.simul.preconditioner``: ``first_iter_lu``,
  ``block_diagonal_lu``, ``incomplete_lu``), ``iter_tol`` (``get_iter_tol``), ``iter_maxit``, ``gmres_restart`` and the errors of
  ``iter_solver_error_flag``.  The iterative solvers are **scipy's** ``gmres`` and ``bicgstab``, not Octave's: the solution agrees with
  Dynare's to the tolerance of the iteration (``iter_tol``, relative to the right-hand side), not to the bit, and an incomplete LU is
  scipy's SuperLU-based ``spilu`` (``simul.incomplete_lu``: ``droptol``, ``thresh``, ``udiag`` are mapped; ``milu`` is not available and
  ``type`` ``nofill`` is a fill factor of 1).  ``first_iter_lu`` factorises with SuperLU (COLAMD), Dynare with UMFPACK.  The first
  Newton iteration with ``first_iter_lu`` is a direct solve, as in Dynare.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

_EPS = np.finfo(float).eps

NOTICE = ("stack_solve_algo={algo} ({name}) runs scipy's {name} with Dynare's preconditioner choices, not Octave's: the solution agrees "
          "with Dynare's to the tolerance of the iteration (iter_tol), not to the bit")


class IterativeSolverError(RuntimeError):
    """The errors of lin_solve.m's ``iter_solver_error_flag``."""


def get_iter_tol(o, b):
    tol = o.get("simul.iter_tol")
    if tol is None or (hasattr(tol, "__len__") and len(tol) == 0):
        # The tolerance passed to gmres and bicgstab is a relative one (norm (Ax-b) / norm (b)); dynatol.f is an absolute error
        tol = o["dynatol.f"] / np.max(np.abs(b)) / 10
    return float(tol)


def _perm(p, rows=True):
    n = len(p)
    return sparse.csc_matrix((np.ones(n), (p, np.arange(n))) if rows else (np.ones(n), (np.arange(n), p)), shape=(n, n))


def _lu(A):
    """``[L, U, P, Q] = lu (A)``: ``P*A*Q = L*U`` (SuperLU with COLAMD)."""
    lu = spla.splu(sparse.csc_matrix(A), permc_spec="COLAMD")
    return lu.L.tocsc(), lu.U.tocsc(), _perm(lu.perm_r), _perm(lu.perm_c, rows=False)


def _tri(T, lower):
    """``T \\ v`` of a triangular sparse matrix as an operator (a SuperLU factorisation without permutation: the matrix itself)."""
    f = spla.splu(sparse.csc_matrix(T), permc_spec="NATURAL", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    return f


def _preconditioner(L, U):
    fl, fu = _tri(L, True), _tri(U, False)

    def solve(v):
        v = np.asarray(v, float)
        return fu.solve(fl.solve(v))
    return spla.LinearOperator(L.shape, matvec=solve, matmat=solve, dtype=float)


def _block_diagonal_lu(A, o, periods):
    n = A.shape[0]
    ny = n // periods
    if o["simul.block_diagonal_lu_nperiods"] > 0:
        if o["simul.block_diagonal_lu_nperiods"] > periods:
            raise ValueError("block_diagonal_lu preconditioner: block_diagonal_lu_nperiods option is greater than the periods options")
        lusize = ny * int(o["simul.block_diagonal_lu_nperiods"])
    elif o["simul.block_diagonal_lu_nlu"] != 0:
        if o["simul.block_diagonal_lu_nlu"] < 0:
            raise ValueError("block_diagonal_lu preconditioner: negative value of block_diagonal_lu_nlu option is not supported")
        lusize = int(np.floor(np.floor(n / o["simul.block_diagonal_lu_nlu"]) / ny)) * ny
        if lusize == 0:
            raise ValueError("block_diagonal_lu preconditioner: block_diagonal_lu_nlu option is too large")
    else:
        maxlu = o["simul.block_diagonal_lu_maxlu"]
        if n < maxlu:
            raise ValueError("block_diagonal_lu preconditioner: too small problem; either decrease block_diagonal_lu_maxlu option, "
                             "or use block_diagonal_lu_nperiods or block_diagonal_lu_nlu options")
        if ny > maxlu:
            raise ValueError("block_diagonal_lu preconditioner: too large problem; either increase block_diagonal_lu_maxlu option, "
                             "or use block_diagonal_lu_nperiods or block_diagonal_lu_nlu options")
        lusize = int(np.floor(maxlu / ny)) * ny
    relu = o["simul.block_diagonal_lu_relu"]
    if relu < 0 or relu > 1:
        raise ValueError("block_diagonal_lu preconditioner: block_diagonal_lu_relu option must be between 0 and 1")
    nb = n // lusize
    start = int(np.floor((nb - 1) * relu)) * lusize
    idx = np.arange(start, start + lusize)
    A = sparse.csc_matrix(A)
    L1, U1, P1, Q1 = _lu(A[idx][:, idx])
    eyek = sparse.identity(nb, format="csc")
    L, U, P, Q = (sparse.kron(eyek, M, format="csc") for M in (L1, U1, P1, Q1))
    r = n % lusize
    if r > 0:
        L2, U2, P2, Q2 = _lu(A[n - r:][:, n - r:])
        L, U, P, Q = (sparse.block_diag([a, b], format="csc") for a, b in ((L, L2), (U, U2), (P, P2), (Q, Q2)))
    return L, U, P, Q


def _ilu(A, opts):
    """``[L, U, P] = ilu (A, options_.simul.incomplete_lu)`` with scipy's ``spilu``."""
    opts = dict(opts or {})
    typ = opts.get("type", "ilutp")
    droptol = float(opts.get("droptol", 0.0))
    thresh = float(opts.get("thresh", 1.0))
    A = sparse.csc_matrix(A)
    if typ == "nofill":
        fill, thresh = 1.0, 0.0
        droptol = 0.0
    else:
        fill = 100.0
        if typ == "crout":
            thresh = 0.0
    if opts.get("milu", "off") not in ("off", False, 0, None):
        raise NotImplementedError("simul.incomplete_lu.milu is not available in pydyn (scipy's spilu has no modified ILU)")
    f = spla.spilu(A, drop_tol=droptol, fill_factor=fill, permc_spec="NATURAL", diag_pivot_thresh=thresh)
    L = f.L.tocsc()
    U = f.U.tocsc()
    if opts.get("udiag", False):
        d = U.diagonal().copy()
        zero = d == 0
        if zero.any():
            U = U + sparse.diags(np.where(zero, droptol, 0.0), format="csc")
    return L, U, _perm(f.perm_r)


def krylov(algo, PAQ, Pb, M, tol, restart, maxiter):
    """scipy's GMRES (``algo`` 2) or BiCGStab (3) on ``PAQ y = Pb`` with the preconditioner ``M`` (approximating the inverse), stopped
    as Octave's would: GMRES on ``norm (M\\(b - A x)) <= tol * norm (M\\b)`` (scipy tests ``norm (M (b - A x)) <= rtol * norm (b)``:
    it iterates to a tenth of Octave's threshold and Octave's test is applied to its result), BiCGStab on the relative residual.  Returns
    ``(y, info)`` with ``info > 0`` when the iteration limit was reached.  Shared by ``lin_solve.m`` (``stack_solve_algo`` 2/3) and
    ``newton_solve.m`` (``solve_algo`` 7/8)."""
    if algo == 2:
        Mb = M.matvec(Pb)
        nb = np.linalg.norm(Pb)
        rtol = 0.1 * tol * min(1.0, np.linalg.norm(Mb) / nb) if nb > 0 else tol
        y, info = spla.gmres(PAQ, Pb, restart=restart, rtol=rtol, atol=0.0, maxiter=maxiter, M=M)
        if info > 0:                  # as Octave (relres <= tol and flag 1: flag 0), the test is the preconditioned relative residual
            nm = np.linalg.norm(Mb)
            if nm > 0 and np.linalg.norm(M.matvec(Pb - PAQ @ y)) <= tol * nm:
                info = 0
        return y, info
    return spla.bicgstab(PAQ, Pb, rtol=tol, atol=0.0, maxiter=maxiter, M=M)


NOTICE_STEADY = ("solve_algo={algo} (newton_solve.m with {name}) runs scipy's {name} with Dynare's incomplete-LU preconditioner "
                 "(options_.steady.incomplete_lu), not Octave's: the Newton steps agree with Dynare's to the tolerance of the iteration "
                 "(1e-6, relative), not to the bit, and the iterates differ slightly")


def newton_inner_solve(A, b, algo, ilu_opts=None, model=None):
    """``p`` of ``newton_solve.m`` for ``solve_algo`` 7 and 8: ``[L1, U1] = ilu (fjac, options_.steady.incomplete_lu)`` then
    ``p = gmres (fjac, fvec, [], [], [], L1, U1)`` (7) or ``p = bicgstab (fjac, fvec, [], [], L1, U1)`` (8), with Octave's defaults
    (tolerance 1e-6, at most ``min (n, 10)`` GMRES iterations without restart, ``min (n, 20)`` for BiCGStab).  The solvers are
    scipy's (once-per-run notice); like Octave called with one output, a result that did not converge is used as it is."""
    name = "GMRES" if algo == 7 else "BiCGStab"
    from .dynare_bugs import warn_outer
    from .options import UnsupportedOptionWarning
    warn_outer(NOTICE_STEADY.format(algo=algo, name=name), UnsupportedOptionWarning, stacklevel=3)     # once per run
    A = sparse.csc_matrix(A)
    b = np.asarray(b, float)
    n = A.shape[0]
    L, U, P = _ilu(A, ilu_opts if ilu_opts is not None else STEADY_ILU)
    M = _preconditioner(L, U)
    PA, Pb = P @ A, P @ b
    if algo == 7:
        m = int(min(n, 10))
        y, _ = krylov(2, PA, Pb, M, 1e-6, m, 1)
    else:
        y, _ = krylov(3, PA, Pb, M, 1e-6, 1, int(min(n, 20)))
    return y


#: ``options_.steady.incomplete_lu`` (default_option_values.m)
STEADY_ILU = {"type": "ilutp", "droptol": 1e-10, "udiag": True}


def lin_solve(A, b, o, first_iter_lu=None, force_lu=False, periods=None, model=None):
    """``[x, first_iter_lu] = lin_solve (A, b, options_, first_iter_lu, force_lu)``."""
    from .perfect_foresight import _lu_solve
    b = np.asarray(b, float)
    if np.linalg.norm(b) < np.sqrt(_EPS):                      # then x = 0 is a solution
        return np.zeros_like(b), first_iter_lu
    algo = int(o["stack_solve_algo"])
    if algo == 0 or force_lu:
        x = _lu_solve(A, b)
    elif algo in (2, 3):
        name = "GMRES" if algo == 2 else "BiCGStab"
        if model is not None:
            from . import options as _opt
            _opt.warn_once(model, NOTICE.format(algo=algo, name=name), stacklevel=6)
        A = sparse.csc_matrix(A)
        pre = o["simul.preconditioner"]
        if pre == "first_iter_lu":
            if first_iter_lu is None:
                L, U, P, Q = _lu(A)
            else:
                L, U, P, Q = first_iter_lu
        elif pre == "block_diagonal_lu":
            L, U, P, Q = _block_diagonal_lu(A, o, periods)
        elif pre == "incomplete_lu":
            L, U, P = _ilu(A, o.get("simul.incomplete_lu"))
            Q = sparse.identity(A.shape[0], format="csc")
        else:
            raise ValueError(f"unknown simul.preconditioner '{pre}'")
        if pre == "first_iter_lu" and first_iter_lu is None:
            z = spla.spsolve_triangular(L.tocsr(), P @ b, lower=True)
            y = spla.spsolve_triangular(U.tocsr(), z, lower=False)
            first_iter_lu = (L, U, P, Q)
        else:
            tol = get_iter_tol(o, b)
            n = A.shape[0]
            maxit = int(min(o["simul.iter_maxit"], n))
            PAQ, Pb = (P @ A @ Q), P @ b
            M = _preconditioner(L, U)
            restart = int(min(o["simul.gmres_restart"], n))
            # Octave: with restart = n the iterations are not restarted and maxit counts iterations
            it = max(1, int(np.ceil(maxit / n))) if restart >= n else maxit
            y, info = krylov(algo, PAQ, Pb, M, tol, restart, it)
            _iter_solver_error_flag(1 if info > 0 else (4 if info < 0 else 0))
        x = Q @ y
    else:
        raise NotImplementedError(f"lin_solve with stack_solve_algo={algo}")
    if not o["simul.allow_nonfinite_values"]:
        x = np.where(np.isfinite(x), x, 0.0)                    # prevent non-finite values from propagating, see #1975
    return x, first_iter_lu


def _iter_solver_error_flag(flag):
    msg = {1: "Maximum number of iterations exceeded in GMRES/BiCGStab. You may want to increase the iter_maxit option or the "
              "gmres_restart option (if using stack_solve_algo=2 for the latter), or decrease iter_tol.",
           2: "The preconditioner matrix is ill conditioned in GMRES/BiCGStab. You should try another preconditioner.",
           3: "No progress between two successive iterations in GMRES/BiCGStab. You may want to increase the iter_tol option.",
           4: "One of the scalar quantities calculated by GMRES/BiCGStab became too small or too large. Try another preconditioner or "
              "algorithm."}.get(flag)
    if msg:
        raise IterativeSolverError(msg)
