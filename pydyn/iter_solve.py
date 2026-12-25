# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
#
# Port of the choices of Dynare 7.2's matlab/perfect-foresight-models/lin_solve.m (Copyright (C) 1996-2025 Dynare Team,
# GPL-3.0-or-later), modified in 2026 for Python.
"""``lin_solve.m`` for ``stack_solve_algo`` 0, 2 and 3: the linear system ``A x = b`` of a Newton step of the stacked perfect foresight
problem.

* ``stack_solve_algo = 0`` (and ``force_lu``): ``A \\ b``.
* ``stack_solve_algo = 2`` (GMRES) and ``3`` (BiCGStab): Dynare's preconditioners (``options_.simul.preconditioner``: ``first_iter_lu``,
  ``block_diagonal_lu``, ``incomplete_lu``), ``iter_tol`` (``get_iter_tol``), ``iter_maxit``, ``gmres_restart`` and the errors of
  ``iter_solver_error_flag``.  The iterative solvers are the **ports of Octave 8.4's** ``gmres.m`` and ``bicgstab.m``
  (:mod:`pydyn.krylov`, bit for bit, stopping rules and flags included).  What is not yet Octave's is the factorisation behind the
  preconditioner: ``lu`` (4 outputs, UMFPACK in Octave) is SuperLU's with COLAMD and ``ilu`` (``simul.incomplete_lu``, the
  ``__ilu__.cc`` of Octave) is scipy's SuperLU-based ``spilu`` (``droptol``, ``thresh``, ``udiag`` are mapped; ``milu`` is not available
  and ``type`` ``nofill`` is Octave's ILU(0), ported bit for bit; ``crout`` and ``milu`` are refused), so the iterates agree with Dynare's to the tolerance of the iteration, not to the bit.
  The first Newton iteration with ``first_iter_lu`` is a direct solve, as in Dynare.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from .dynare_bugs import dynare_bug

_EPS = np.finfo(float).eps

NOTICE = ("stack_solve_algo={algo} ({name}) is Octave's {name} (ported) but its preconditioner factors (lu, ilu) are SuperLU's, not "
          "UMFPACK's / Octave's ilu: the solution agrees with Dynare's to the tolerance of the iteration (iter_tol), not to the bit")


class IterativeSolverError(RuntimeError):
    """The errors of lin_solve.m's ``iter_solver_error_flag``."""


def exact_factors(o):
    """True when the preconditioner of ``o`` is Octave's bit for bit: ``incomplete_lu`` of ``type`` ``nofill`` (:func:`ilu0`)."""
    return o["simul.preconditioner"] == "incomplete_lu" and (o.get("simul.incomplete_lu") or {}).get("type") == "nofill"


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


def ilu0(A):
    """``[L, U] = ilu (A, struct ("type", "nofill"))``: Octave 8.4's ``__ilu0__`` (``ilu_0`` of ``__ilu__.cc``, ``milu`` off, the JKI variant),
    statement for statement: the sparsity pattern of ``A`` is kept, no pivoting, ``udiag`` does not apply.  Returns ``(L, U)`` with ``L``
    unit lower triangular."""
    A = sparse.csc_matrix(A, copy=True)
    A.sort_indices()
    n = A.shape[1]
    cidx, ridx, data = A.indptr, A.indices, A.data
    iw = np.full(n, -1, dtype=np.int64)
    uptr = np.zeros(n, dtype=np.int64)
    for k in range(n):
        j1, j2 = cidx[k], cidx[k + 1]
        if j1 == j2:
            raise ValueError("ilu: A has a zero on the diagonal")
        for j in range(j1, j2):
            iw[ridx[j]] = j
        j = j1
        jrow = ridx[j1]
        while jrow < k and j < j2:
            for jj in range(uptr[jrow] + 1, cidx[jrow + 1]):
                jw = iw[ridx[jj]]
                if jw != -1:
                    data[jw] -= data[j] * data[jj]
            j += 1
            jrow = ridx[j] if j < len(ridx) else -1      # (Octave reads one past the column; it is not used then)
        uptr[k] = j
        for jj in range(uptr[k] + 1, cidx[k + 1]):
            data[jj] /= data[uptr[k]]
        if k != jrow:
            raise ValueError("ilu: A has a zero on the diagonal")
        if data[j] == 0:
            raise ValueError("ilu: encountered a pivot equal to 0")
        for i in range(j1, j2):
            iw[ridx[i]] = -1
    L = sparse.identity(n, format="csc") + sparse.tril(A, -1, format="csc")
    U = sparse.triu(A, format="csc")
    return L.tocsc(), U.tocsc()


def _ilu(A, opts):
    """``[L, U, P] = ilu (A, opts)``: ``type`` ``nofill`` is Octave's ILU(0) (:func:`ilu0`, bit for bit, ``P = I``); ``ilutp`` is scipy's
    SuperLU-based ``spilu`` (``droptol``, ``thresh``, ``udiag`` mapped; category 2: the same family of algorithm, not Octave's code);
    ``crout`` and ``milu`` are refused."""
    opts = dict(opts or {})
    typ = opts.get("type", "ilutp")
    droptol = float(opts.get("droptol", 0.0))
    thresh = float(opts.get("thresh", 1.0))
    A = sparse.csc_matrix(A)
    if opts.get("milu", "off") not in ("off", False, 0, None):
        raise NotImplementedError("ilu: the modified incomplete LU (milu) is not supported in pydyn; use milu='off'")
    if typ == "crout":
        raise NotImplementedError("ilu: type 'crout' is not supported in pydyn; use 'ilutp' or 'nofill'")
    if typ == "nofill":
        L, U = ilu0(A)
        return L, U, sparse.identity(A.shape[0], format="csc")
    if typ != "ilutp":
        raise ValueError("ilu: invalid TYPE specified")
    f = spla.spilu(A, drop_tol=droptol, fill_factor=100.0, permc_spec="NATURAL", diag_pivot_thresh=thresh)
    L = f.L.tocsc()
    U = f.U.tocsc()
    if opts.get("udiag", False):
        d = U.diagonal().copy()
        zero = d == 0
        if zero.any():
            U = U + sparse.diags(np.where(zero, droptol, 0.0), format="csc")
    return L, U, _perm(f.perm_r)


def preconditioner_handles(L, U, P=None):
    """``(M1, M2)`` for :func:`krylov`: Octave mode, the sparse matrices themselves (``P'*L`` and ``U``: ``M \\ x`` is then Octave's
    sparse solve); otherwise functions applying ``U \\ (L \\ (P x))`` with SuperLU."""
    from . import reflapack as _rl
    if _rl.exact() and _rl.available():
        return (L if P is None else sparse.csc_matrix(P.T @ L)), U
    fl, fu = _tri(L, True), _tri(U, False)
    Pm = None if P is None else sparse.csr_matrix(P)

    def m1(v):
        v = np.asarray(v, float)
        return fl.solve(v if Pm is None else Pm @ v)

    def m2(v):
        return fu.solve(np.asarray(v, float))
    return m1, m2


def krylov(algo, PAQ, Pb, M1, M2, tol, restart, maxiter, nargout=2):
    """Octave's ``[y, flag] = gmres (PAQ, Pb, restart, tol, maxiter, M1, M2)`` (``algo`` 2) or ``bicgstab (PAQ, Pb, tol, maxiter, M1,
    M2)`` (3): :mod:`pydyn.krylov`, the ports of ``gmres.m`` and ``bicgstab.m`` (``None``: Octave's default).  With ``nargout`` below 2
    the convergence message is printed, as Octave does.  Shared by ``lin_solve.m`` (``stack_solve_algo`` 2/3) and ``newton_solve.m``
    (``solve_algo`` 7/8).  Returns ``(y, flag)``."""
    from . import krylov as _kr
    Pb = np.asarray(Pb, float).reshape(-1, 1)
    if algo == 2:
        r = _kr.gmres(PAQ, Pb, restart, tol, maxiter, M1, M2, None, nargout=nargout)
    else:
        r = _kr.bicgstab(PAQ, Pb, tol, maxiter, M1, M2, None, nargout=nargout)
    return np.asarray(r[0]).ravel(), r[1]


NOTICE_STEADY = ("solve_algo={algo} (newton_solve.m with {name}) is Octave's {name} (ported) with an incomplete-LU preconditioner "
                 "(options_.steady.incomplete_lu) factorised by scipy's spilu, not Octave's ilu: the Newton steps agree with Dynare's "
                 "to the tolerance of the iteration (1e-6, relative), not to the bit")


def newton_inner_solve(A, b, algo, ilu_opts=None, model=None):
    """``p`` of ``newton_solve.m`` for ``solve_algo`` 7 and 8: ``[L1, U1] = ilu (fjac, options_.steady.incomplete_lu)`` then
    ``p = gmres (fjac, fvec, [], [], [], L1, U1)`` (7) or ``p = bicgstab (fjac, fvec, [], [], L1, U1)`` (8), with Octave's defaults
    (tolerance 1e-6, at most ``min (n, 10)`` GMRES iterations without restart, ``min (n, 20)`` for BiCGStab).  The solvers are
    the ports of Octave's (:mod:`pydyn.krylov`); called with one output they print their convergence message, as in Octave, and a
    result that did not converge is used as it is."""
    name = "GMRES" if algo == 7 else "BiCGStab"
    if (ilu_opts if ilu_opts is not None else STEADY_ILU).get("type") != "nofill":
        from .dynare_bugs import warn_outer
        from .options import UnsupportedOptionWarning
        warn_outer(NOTICE_STEADY.format(algo=algo, name=name), UnsupportedOptionWarning, stacklevel=3)     # once per run
    A = sparse.csc_matrix(A)
    b = np.asarray(b, float)
    L, U, P = _ilu(A, ilu_opts if ilu_opts is not None else STEADY_ILU)
    M1, M2 = preconditioner_handles(L, U, P)       # [L1, U1] = ilu (...): L1 = P'*L
    y, _ = krylov(2 if algo == 7 else 3, A, b, M1, M2, None, None, None, nargout=1)
    return y


#: ``options_.simul.incomplete_lu`` (default_option_values.m)
SIMUL_ILU = {"type": "ilutp", "droptol": 1e-12, "udiag": True}

#: ``options_.steady.incomplete_lu`` (default_option_values.m)
STEADY_ILU = {"type": "ilutp", "droptol": 1e-10, "udiag": True}


#: lin_solve.m: below this norm of the right-hand side the solution is taken as zero
LIN_SOLVE_ZERO = float(np.sqrt(_EPS))


def zero_step(b, o):
    """lin_solve.m's ``if norm(b) < sqrt(eps), x = 0``: True where the step is zero.  With ``dynatol.f`` below that and a residual that
    has not met it, Newton's method would stand still (registered bug lin-solve-zero-step)."""
    if not np.linalg.norm(b) < LIN_SOLVE_ZERO:
        return False
    tolf = o.get("dynatol.f")
    if tolf is not None and np.max(np.abs(b), initial=0.0) >= tolf:
        return dynare_bug("lin-solve-zero-step", o.get("replicate_dynare_bugs", False))
    return True


def lin_solve(A, b, o, first_iter_lu=None, force_lu=False, periods=None, model=None):
    """``[x, first_iter_lu] = lin_solve (A, b, options_, first_iter_lu, force_lu)``."""
    from .perfect_foresight import _lu_solve
    b = np.asarray(b, float)
    if zero_step(b, o):                                        # then x = 0 is a solution
        return np.zeros_like(b), first_iter_lu
    algo = int(o["stack_solve_algo"])
    if algo == 0 or force_lu:
        x = _lu_solve(A, b)
    elif algo in (2, 3):
        name = "GMRES" if algo == 2 else "BiCGStab"
        if model is not None and not exact_factors(o):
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
            L, U, P = _ilu(A, {**SIMUL_ILU, **(o.get("simul.incomplete_lu") or {})})
            Q = sparse.identity(A.shape[0], format="csc")
        else:
            raise ValueError(f"unknown simul.preconditioner '{pre}'")
        if pre == "first_iter_lu" and first_iter_lu is None:
            from . import reflapack as _rl
            if _rl.exact() and _rl.available():             # z = L\(P*b); y = U\z with Octave's sparse triangular solves
                from .krylov import mldivide as _mld
                y = _mld(U, _mld(L, P @ b))
            else:
                z = spla.spsolve_triangular(L.tocsr(), P @ b, lower=True)
                y = spla.spsolve_triangular(U.tocsr(), z, lower=False)
            first_iter_lu = (L, U, P, Q)
        else:
            tol = get_iter_tol(o, b)
            n = A.shape[0]
            maxit = int(min(o["simul.iter_maxit"], n))
            PAQ, Pb = (P @ A @ Q), P @ b
            M1, M2 = preconditioner_handles(L, U)
            restart = int(min(o["simul.gmres_restart"], n))
            y, flag = krylov(algo, PAQ, Pb, M1, M2, tol, restart if algo == 2 else None, maxit)
            _iter_solver_error_flag(int(flag))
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
