# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``A \\ b`` for the Newton steps of stacked problems (perfect foresight, stochastic extended path) in the default mode.

The matrices of one problem have the same non-zero positions at every step, repeated from period to period.  :class:`StackedLU` takes
the row singletons out first (as UMFPACK does), orders the unknowns of one period once, keeps that order for all periods, going through
the periods forwards or backwards, whichever needs fewer multiplications, and factorises with partial pivoting
(``_ckernels/stacked_lu.c``).  Later steps repeat the elimination with the same pivots as long as each is at least 0.1 times the largest
candidate of its column, the rule UMFPACK chooses its pivots by; else the pivots are chosen again.

It is used where ``reflapack.regroup()`` allows another order of the same elimination.  Without the compiled kernels, and for a matrix
it finds singular or does not take, ``solve`` returns None and the caller goes on as before (SuperLU, then Octave's treatment of a
singular matrix)."""
from __future__ import annotations

import ctypes

import numpy as np
from scipy import sparse

from . import _ckernel, reflapack

#: pivots of the last factorisation are kept while they are at least this part of the largest candidate (UMFPACK's threshold)
PIVOT_TOL = 0.1
#: fewer periods than this are left to the general solver
MIN_BLOCKS = 12
#: periods of the short problem on which the orders are compared
TRIAL = 8
#: more entries of L and U per unknown than this: SuperLU's dense kernels are the better choice
MAX_FILL = 400
_EPS = float(np.finfo(float).eps)


def carry(new, old):
    """``new``, a matrix made from ``old`` with the same periods, with the solver of its problem (see :meth:`StackedLU.mark`)."""
    s = getattr(old, "stacked_lu", None)
    if s is not None and new is not old:
        new.stacked_lu = s
    return new


def solve_marked(A, b, check=True):
    """``A \\ b`` by the :class:`StackedLU` that ``A`` is marked with; None without one, or where that returns None."""
    s = getattr(A, "stacked_lu", None)
    return None if s is None else s.solve(A, b, check)


def _addr(a):
    return a.__array_interface__["data"][0]


class _Factors:
    """The factors made by ``_ckernels/stacked_lu.c`` (freed with the object); ``ptr`` None: singular."""

    def __init__(self, L, A, order):
        n = self.n = A.shape[0]
        self.L, self.ptr = L, None
        Ap, Ai = A.indptr, A.indices
        row, col = np.empty(n + 1, np.int32), np.empty(n + 1, np.int32)
        k = L.pydyn_slu_peel(n, _addr(Ap), _addr(Ai), _addr(A.data), _addr(row), _addr(col))
        if k < 0:
            return
        left = np.ones(n, bool)
        left[col[:k]] = False
        q = np.ascontiguousarray(order(left), np.int32)
        st = ctypes.c_int32()
        self.ptr = L.pydyn_slu_factor(n, _addr(Ap), _addr(Ai), _addr(A.data), k, _addr(row), _addr(col), _addr(q), ctypes.byref(st))

    def __del__(self):
        if self.ptr:
            self.L.pydyn_slu_free(self.ptr)
            self.ptr = None

    def refactor(self, A):
        return self.L.pydyn_slu_refactor(self.ptr, _addr(A.indptr), _addr(A.indices), _addr(A.data), PIVOT_TOL) == 0

    def info(self):
        """``(entries of L and U, multiplications, smallest over largest pivot)``; not after a solve."""
        out, ratio = np.empty(2), ctypes.c_double()
        self.L.pydyn_slu_info(self.ptr, _addr(out), ctypes.byref(ratio))
        return out[0], out[1], ratio.value

    def solve(self, A, b):
        x = np.empty(self.n)
        self.L.pydyn_slu_solve(self.ptr, _addr(A.indptr), _addr(A.indices), _addr(A.data), _addr(b), _addr(x))
        return x


def _period_order(A, n, left, backward):
    """An order of the unknowns of a period, from the pattern of a period in the middle of ``A`` (``n`` unknowns per period), the unknowns
    ``left`` false apart: minimum degree for an elimination with row exchanges (the rows an unknown appears in merge into one when it is
    eliminated), the unknowns that also appear in the equations of the periods still to come at the end.  Positions in the period."""
    t = A.shape[0] // n // 2
    C = A[:, t * n:(t + 1) * n].tocsc()
    here = np.flatnonzero(left[t * n:(t + 1) * n])
    rows = np.unique(np.concatenate([C.indices[C.indptr[j]:C.indptr[j + 1]] for j in here])) if here.size else np.zeros(0, int)
    R = A[rows].tocsr()
    done = (t + 1) * n if backward else t * n                        # the unknowns of the periods gone through do not count
    number, masks = {}, []
    for j in here:
        number[t * n + int(j)] = len(number)
    for i in range(len(rows)):
        mask = 0
        for c in R.indices[R.indptr[i]:R.indptr[i + 1]].tolist():
            if left[c] and (c < done if backward else c >= done):
                mask |= 1 << number.setdefault(c, len(number))
        masks.append(mask)
    late = [bool(((C.indices[C.indptr[j]:C.indptr[j + 1]] < t * n) if backward else (C.indices[C.indptr[j]:C.indptr[j + 1]] >= (t + 1) * n)).any())
            for j in here]
    m = len(here)
    where = [{i for i, r in enumerate(masks) if r >> j & 1} for j in range(m)]

    def degree(j):
        u = 0
        for i in where[j]:
            u |= masks[i]
        return u.bit_count() if u else 0
    deg = [(late[j], degree(j), j) for j in range(m)]
    todo, order = set(range(m)), []
    while todo:
        j = min(deg[k] for k in todo)[2]
        todo.discard(j)
        order.append(j)
        rs = where[j]
        if not rs:
            continue
        u = 0
        for i in rs:
            u |= masks[i]
        u &= ~(1 << j)
        touched = [k for k in todo if u >> k & 1]
        # the merged row stands for the rows left over: as many as there were, less the pivot row
        rest = sorted(rs)[1:]
        first = min(rs)
        for k in touched:
            where[k] -= rs
        masks[first] = 0
        for i in rest:
            masks[i] = 0
        if rest:
            masks[rest[0]] = u
            for k in touched:
                where[k].add(rest[0])
        for k in touched:
            deg[k] = (late[k], degree(k), k)
    pos = np.full(n, m)
    pos[here[order]] = np.arange(m)
    return pos


def _ordering(left, n, backward, pos):
    """The unknowns ``left`` of all periods in the order of elimination; ``pos``: the order in a period."""
    j = np.flatnonzero(left)
    t, v = np.divmod(j, n)
    return j[np.lexsort((v, pos[v], -t if backward else t))]


class StackedLU:
    """The solver of the Newton steps of one stacked problem with ``n`` unknowns per period.  ``tree=True``: the "periods" are the nodes of
    a tree of future innovations, numbered from the root; every branch is then eliminated from its end."""

    def __init__(self, n, tree=False):
        self.n, self.tree = int(n), tree
        self.fac = self.A = self.off = self.how = None

    def mark(self, A):
        """``A``, the matrix of a Newton step of this problem, marked so that the solvers it is handed to find this object."""
        A.stacked_lu = self
        return A

    def restart(self):
        """Forget the factors: the next matrix gets its own pivots, so that a simulation does not depend on what was solved before."""
        self.fac = self.A = None

    def _choose(self, L, A):
        """``(backward, the order in a period)``, from the first matrix of the problem."""
        n = self.n
        if self.tree:
            row, col = np.empty(A.shape[0] + 1, np.int32), np.empty(A.shape[0] + 1, np.int32)
            k = L.pydyn_slu_peel(A.shape[0], _addr(A.indptr), _addr(A.indices), _addr(A.data), _addr(row), _addr(col))
            left = np.ones(A.shape[0], bool)
            left[col[:max(k, 0)]] = False
            return True, _period_order(A, n, left, True)
        m = min(TRIAL, A.shape[0] // n) * n
        S = A[:m][:, :m].tocsc()
        S.sort_indices()
        S.indices, S.indptr = S.indices.astype(np.int32), S.indptr.astype(np.int32)
        best = None
        for backward in (False, True):
            for local in (False, True):
                pos = [n - 1 - np.arange(n) if backward else np.arange(n)]

                def order(left):
                    if local:
                        pos[0] = _period_order(S, n, left, backward)
                    return _ordering(left, n, backward, pos[0])
                f = _Factors(L, S, order)
                if f.ptr:
                    work = f.info()[1]
                    if best is None or work < best[0]:
                        best = (work, (backward, pos[0]))
        return (False, np.arange(n)) if best is None else best[1]

    def solve(self, A, b, check=True):
        """``A \\ b``, or None (see the module's text).  ``check``: a matrix singular to machine precision by UMFPACK's measure, the ratio
        of the smallest to the largest pivot, counts as singular."""
        L = _ckernel.lib()
        N = A.shape[0]
        if L is None or not reflapack.regroup() or self.off == N or np.ndim(b) != 1 or N % self.n or N // self.n < MIN_BLOCKS:
            return None
        A = A if sparse.issparse(A) and A.format == "csc" else sparse.csc_matrix(A)
        if not A.has_canonical_format:
            A = A.copy()
            A.sum_duplicates()
        if not A.has_sorted_indices:
            A = A.sorted_indices()
        if A.indices.dtype != np.int32 or A.indptr.dtype != np.int32:
            A = sparse.csc_matrix((A.data, A.indices.astype(np.int32), A.indptr.astype(np.int32)), shape=A.shape)
        b = np.ascontiguousarray(b, float)
        if A.data.dtype != np.float64 or not (np.isfinite(A.data).all() and np.isfinite(b).all()):
            return None
        P = self.A
        same = P is not None and P.shape == A.shape and np.array_equal(P.indptr, A.indptr) and np.array_equal(P.indices, A.indices)
        f = self.fac if same else None
        if f is None or not f.refactor(A):
            self.fac = self.A = None
            if self.how is None:
                self.how = self._choose(L, A)
            f = _Factors(L, A, lambda left: _ordering(left, self.n, *self.how))
            if not f.ptr:
                return None
        size, _, ratio = f.info()
        if check and not ratio + 1.0 != 1.0:
            self.restart()
            return None
        self.fac, self.A = f, A
        if size > MAX_FILL * N:                              # this system still, the next ones by SuperLU
            self.off = N
            self.restart()
        x = f.solve(A, b)
        return x if np.isfinite(x).all() else None

    def more(self, b):
        """``A \\ b`` for the matrix of the last ``solve``; None where its factors are gone."""
        return None if self.fac is None else self.fac.solve(self.A, np.ascontiguousarray(b, float))
