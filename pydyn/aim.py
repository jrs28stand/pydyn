"""Dynare's AIM solver (Anderson-Moore algorithm, ``options_.aim_solver``, ``stoch_simul(dr=aim)``).

A port of Dynare 7.2's ``matlab/AIM/SP*.m`` (``SPAmalg``, ``SPExact_shift``, ``SPNumeric_shift``, ``SPShiftright``, ``SPBuild_a``,
``SPEigensystem``, ``SPCopy_w``, ``SPReduced_form``, ``SPObstruct``, ``SPAimerr``) and of
``stochastic_solver/AIM_first_order_solver.m``.

In Octave mode (:mod:`pydyn.reflapack`) every step uses Octave 8.4's arithmetic: ``qr`` with column pivoting (``dgeqp3``),
``eig`` (``dgeevx`` with balancing, ``dsyev`` for a symmetric matrix), ``rcond``, the sparse ``\\`` of the sparse matrices AIM
builds (Octave's own triangular and band solvers, UMFPACK), the dense ``\\`` and the products with the reference BLAS (the
sparse products of ``SPNumeric_shift`` and ``SPObstruct`` add the same terms in the same order). On the default path numpy and
scipy do the same steps.
"""
from __future__ import annotations

import numpy as np

from .perturbation import SolverOptionError

AIM_MESSAGES = {
    1: "Aim: unique solution.",
    2: "Aim: roots not correctly computed by real_schur.",
    3: "Aim: too many big roots.",
    35: "Aim: too many big roots, and q(:,right) is singular.",
    4: "Aim: too few big roots.",
    45: "Aim: too few big roots, and q(:,right) is singular.",
    5: "Aim: q(:,right) is singular.",
    61: "Aim: too many exact shiftrights.",
    62: "Aim: too many numeric shiftrights.",
}

#: AIM_first_order_solver.m's convertAimCodeToInfo: the aimcode as Dynare's info code (get_error_message.m's 1xx texts)
AIM_INFO = {1: 0, 2: 102, 3: 103, 35: 135, 4: 104, 45: 145, 5: 105, 61: 161, 62: 162, 63: 163, 64: 164}


class AimError(SolverOptionError):
    """An ``error()`` of Dynare's AIM code (its own message, not an info code): the commands stop on it as on the other errors of
    Dynare's solver (:class:`pydyn.perturbation.SolverOptionError`)."""
    dynare_error = True

    def __init__(self, msg, matlab_message=None):
        super().__init__(msg)
        self.matlab_message = msg if matlab_message is None else matlab_message


def aimerr(c) -> str:
    """``SPAimerr.m``."""
    return AIM_MESSAGES.get(int(c), "Aimerr: return code not properly specified")


def _exact():
    from . import reflapack as rl
    return rl.exact()


def _sp(x):
    """A sparse result of Octave as a full matrix: its zeros are not stored, so they come back as +0 (``-0.0 + 0.0`` is ``+0.0``).
    The sign of a zero matters downstream (``eig`` of a matrix with signed zeros can differ in the last bit)."""
    return np.asarray(x, float) + 0.0


def _mul(A, B, ta=False):
    """The product of two sparse matrices of AIM's code."""
    if _exact():
        from . import reflapack as rl
        return _sp(rl.mtimes(A, B, ta=ta))
    return _sp((A.T if ta else A) @ B)


def _sparse_solve(A, B):
    """Octave's ``A \\ B`` for the sparse matrices of ``SPBuild_a``, ``SPReduced_form`` and ``SPObstruct``."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if _exact():
        from scipy import sparse
        from . import reflapack as rl
        X = rl.sparse_mldivide(sparse.csc_matrix(A), B)
        if X is not None:
            return _sp(np.asarray(X, float).reshape(B.shape))
    try:
        return _sp(np.linalg.solve(A, B))
    except np.linalg.LinAlgError:
        return _sp(np.linalg.lstsq(A, B, rcond=None)[0])


def _dense_solve(A, B):
    if _exact():
        from . import reflapack as rl
        return np.asarray(rl.mldivide(A, B), float).reshape(B.shape)
    try:
        return np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, B, rcond=None)[0]


def _rcond(A):
    A = np.asarray(A, float)
    if _exact():
        from . import reflapack as rl
        return float(rl.rcond(A))
    if A.size == 0:
        return np.inf
    from scipy.linalg import lapack
    lu, _, info = lapack.dgetrf(A)
    if info != 0:
        return 0.0
    rc, _ = lapack.dgecon(lu, float(np.max(np.sum(np.abs(A), axis=0))), norm="1")
    return float(rc)


def _qr_rdiag(A):
    """``[Q, R, E] = qr (A)``: ``Q`` and the diagonal of ``R``."""
    if _exact():
        from . import reflapack as rl
        Q, R, _ = rl.qrp(A)
        return Q, np.diag(R)
    from scipy.linalg import qr
    Q, R, _ = qr(A, pivoting=True)
    return Q, np.diag(R)


def _eig(A, vectors):
    if _exact():
        from . import reflapack as rl
        return rl.eig(A, vectors=vectors)
    if vectors:
        return np.linalg.eig(A)
    return np.linalg.eigvals(A)


def _rows(q, nrows):
    """``q(rows, :) = ...`` past the end grows ``q`` (MATLAB's assignment)."""
    if nrows > q.shape[0]:
        q = np.vstack([q, np.zeros((nrows - q.shape[0], q.shape[1]))])
    return q


def shiftright(x, n):
    """``SPShiftright.m``: the columns of ``x`` shifted ``n`` places to the right, zeros on the left."""
    y = np.zeros_like(x)
    if n < x.shape[1]:
        y[:, n:] = x[:, :x.shape[1] - n]
    return y


def exact_shift(h, q, iq, qrows, qcols, neq):
    """``SPExact_shift.m``: rows of ``h`` with an all-zero lead block go to ``q`` and are shifted right."""
    h = _sp(np.array(h, float))
    nexact = 0
    right = slice(qcols, qcols + neq)

    def zero_rows():
        return np.nonzero(np.sum(np.abs(h[:, right]), axis=1) == 0)[0]
    zr = zero_rows()
    while zr.size and iq <= qrows:
        nz = zr.size
        q = _rows(q, iq + nz)
        q[iq:iq + nz, :] = h[zr, :qcols]
        h[zr, :] = shiftright(h[zr, :], neq)
        iq += nz
        nexact += nz
        zr = zero_rows()
    return h, q, iq, nexact


def numeric_shift(h, q, iq, qrows, qcols, neq, condn):
    """``SPNumeric_shift.m``: rows that the QR factorisation of the lead block finds numerically zero go to ``q``."""
    nnumeric = 0
    right = slice(qcols, qcols + neq)
    Q, rd = _qr_rdiag(h[:, right])
    zr = np.nonzero(np.abs(rd) <= condn)[0]
    while zr.size and iq <= qrows:
        h = _mul(_sp(Q), _sp(h), ta=True)                 # h = sparse(h); Q = sparse(Q); h = Q'*h
        nz = zr.size
        q = _rows(q, iq + nz)
        q[iq:iq + nz, :] = h[zr, :qcols]
        h[zr, :] = shiftright(h[zr, :], neq)
        iq += nz
        nnumeric += nz
        Q, rd = _qr_rdiag(h[:, right])
        zr = np.nonzero(np.abs(rd) <= condn)[0]
    return h, q, iq, nnumeric


def build_a(h, qcols, neq):
    """``SPBuild_a.m``: the companion matrix of the transformed system, without its all-zero columns (and rows)."""
    left, right = slice(0, qcols), slice(qcols, qcols + neq)
    hl = _sparse_solve(-h[:, right], h[:, left])
    a = np.zeros((qcols, qcols))
    if qcols > neq:
        a[:qcols - neq, neq:qcols] = np.eye(qcols - neq)
    a[qcols - neq:, :] = hl
    js = np.arange(qcols)
    zc = np.sum(np.abs(a), axis=0) == 0
    while zc.any():
        keep = ~zc
        a = a[np.ix_(keep, keep)]
        js = js[keep]
        zc = np.sum(np.abs(a), axis=0) == 0
    return a, js.size, js


def eigensystem(a, uprbnd):
    """``SPEigensystem.m``: left eigenvectors of ``a`` (``eig (a')``) in decreasing order of the roots' moduli, as
    ``real + imag``, and the number of roots larger than ``uprbnd`` in modulus."""
    try:
        rts, w = _eig(a.T, True)
    except (ValueError, np.linalg.LinAlgError):
        return None, None, None, True
    mag = np.abs(rts)
    k = np.argsort(-mag, kind="stable")
    rts = rts[k]
    w = w[:, k]
    w = np.real(w) + np.imag(w)
    lgroots = int(np.sum(np.abs(rts) > uprbnd))
    return np.asarray(w, float), rts, lgroots, False


def copy_w(q, w, js, iq, qrows):
    """``SPCopy_w.m``: the remaining rows of ``q`` from the eigenvectors of the largest roots."""
    if iq < qrows:
        nl = qrows - iq
        if nl > w.shape[1]:
            raise AimError(f"index ({nl},_): out of bound {w.shape[1]}")
        q[np.ix_(np.arange(iq, qrows), js)] = w[:, :nl].T
    return q


def reduced_form(q, qrows, qcols, bcols, neq, condn):
    """``SPReduced_form.m``: ``b`` from ``q`` when its right block is non-singular (after a rescaling of the rows if needed)."""
    q = _sp(q)                                              # qs = sparse(q)
    left, right = slice(0, qcols - qrows), slice(qcols - qrows, qcols)
    qr_ = q[:, right]
    nonsing = _rcond(qr_) > condn
    if nonsing:
        ql = _sparse_solve(-qr_, q[:, left])
        return True, np.array(ql[:neq, :bcols])
    themax = np.max(np.abs(qr_), axis=1)
    oneover = 1.0 / themax
    s = oneover[:, None] * qr_
    nonsing = _rcond(s) > condn
    if nonsing:
        ql = _sparse_solve(-s, oneover[:, None] * q[:, left])
        return True, np.array(ql[:neq, :bcols])
    return False, None


def amalg(h, neq, nlag, nlead, condn, uprbnd, echo=print):
    """``SPAmalg.m``: ``(b, rts, ia, nexact, nnumeric, lgroots, aimcode)``; ``b`` the reduced form ``y_t = b y_{t-1}`` (for
    ``nlag = 1``) when ``aimcode`` is 1."""
    if nlag < 1 or nlead < 1:
        raise AimError("Aim_eig: model must have at least one lag and one lead")
    h = np.asarray(h, float)
    qrows, qcols, bcols = neq * nlead, neq * (nlag + nlead), neq * nlag
    q = np.zeros((qrows, qcols))
    iq = 0
    rts, lgroots = np.zeros(qcols), 0
    h, q, iq, nexact = exact_shift(h, q, iq, qrows, qcols, neq)
    if iq > qrows:
        return 0, rts, None, nexact, 0, lgroots, 61
    h, q, iq, nnumeric = numeric_shift(h, q, iq, qrows, qcols, neq, condn)
    if iq > qrows:
        return 0, rts, None, nexact, nnumeric, lgroots, 62
    a, ia, js = build_a(h, qcols, neq)
    if ia != 0:
        if not np.all(np.isfinite(a)):
            echo("A is NAN or INF")
            return 0, rts, ia, nexact, nnumeric, lgroots, 63
        w, rts, lgroots, trouble = eigensystem(a, uprbnd)
        if trouble:
            echo("Problem in SPEIG")
            return 0, rts, ia, nexact, nnumeric, lgroots, 64
        q = copy_w(q, w, js, iq, qrows)
    test = nexact + nnumeric + lgroots
    aimcode = 3 if test > qrows else (4 if test < qrows else 0)
    b = 0
    if aimcode == 0:
        nonsing, bb = reduced_form(q, qrows, qcols, bcols, neq, condn)
        if nonsing:
            aimcode, b = 1, bb
        else:
            aimcode = 5
    return b, rts, ia, nexact, nnumeric, lgroots, aimcode


def obstruct(cof, cofb, neq, nlag, nlead):
    """``SPObstruct.m``: the structural coefficients ``[H_{-1}, H_0 + H_{+1} B]`` (``scof``) that give the shocks' impact."""
    cof = np.asarray(cof, float)
    cofb = np.hstack([np.asarray(cofb, float), -np.eye(neq)])
    qs = np.zeros((neq * nlead, neq * (nlag + nlead)))
    rc, cc = cofb.shape
    qs[:rc, :cc] = _sp(cofb)
    for i in range(1, nlead):
        rows = slice(i * neq, (i + 1) * neq)
        qs[rows, :] = shiftright(qs[(i - 1) * neq:i * neq, :], neq)
    l_, r_ = slice(0, neq * nlag), slice(neq * nlag, neq * (nlag + nlead))
    qs[:, l_] = _sparse_solve(-qs[:, r_], qs[:, l_])
    minus = slice(0, neq * (nlag + 1))
    plus = slice(neq * (nlag + 1), neq * (nlag + 1 + nlead))
    scof = np.zeros((neq, neq * (nlag + 1)))
    scof[:, neq:neq * (nlag + 1)] = _mul(_sp(cof[:, plus]), qs[:, l_])
    return scof + _sp(cof[:, minus])


def _disp_column(v):
    """``disp`` of a column vector, as Octave's default format prints simple cases (fixed point, 4 decimals)."""
    v = np.asarray(v).ravel()
    if np.iscomplexobj(v) and np.any(np.imag(v) != 0):
        return "\n".join(f"   {x.real:.4f} {'-' if x.imag < 0 else '+'} {abs(x.imag):.4f}i" for x in v)
    v = np.real(v)
    w = max(9, max(len(f"{x:.4f}") for x in v) + 3) if v.size else 9
    return "\n".join(("0".rjust(w) if x == 0 else f"{x:.4f}".rjust(w)) for x in v)


class AimSolution:
    """``dr.ghx``, ``dr.ghu`` and ``dr.eigval`` of ``AIM_first_order_solver.m``, plus ``bb`` (the reduced form in declaration
    order)."""

    def __init__(self, ghx, ghu, eigval, bb):
        self.ghx, self.ghu, self.eigval, self.bb = ghx, ghu, eigval, bb


def first_order_solver(g1, n, nstatic, nspred, nsfwrd, order_var, qz_criterium, replicate=False, model=None, echo=print):
    """``AIM_first_order_solver.m``.  ``g1``: the dynamic Jacobian ``[lags (all n), current, leads, shocks]`` (Dynare's sparse
    ``dynamic_g1`` layout).  Returns an :class:`AimSolution`, or raises :class:`pydyn.perturbation.BlanchardKahnError` with
    Dynare's info vector (``info(1) = 3``: the solution has a root outside ``qz_criterium``; 102-105 when AIM itself fails, see
    the registered Dynare bug ``aim-code-to-info``) or :class:`AimError` for Dynare's ``error()`` calls."""
    from .perturbation import BlanchardKahnError
    from .dynare_bugs import dynare_bug
    g1 = np.asarray(g1, float)
    order_var = np.asarray(order_var, int)
    neq = n
    condn = 1.0e-10
    uprbnd = 1 + 1.0e-6
    bb, rts, _, _, _, _, aimcode = amalg(g1[:, :3 * n], neq, 1, 1, condn, uprbnd, echo=echo)
    if aimcode != 1:
        err = aimerr(aimcode)
        echo(f"Error in AIM: aimcode={aimcode} : {err}")
        if aimcode < 1 or aimcode > 5:
            raise AimError(f"Error in AIM: aimcode={aimcode} ; {err}")
        if dynare_bug("aim-code-to-info", replicate, model):
            raise AimError("'aimCode' undefined")
        exc = BlanchardKahnError(AIM_INFO_TEXT.get(aimcode, err))
        exc.info = (float(AIM_INFO.get(aimcode, 1)), 1.0e8)
        exc.partial = {"aim": True}
        raise exc
    sv = order_var[nstatic:nstatic + nspred]
    ghx = np.array(bb[np.ix_(order_var, sv)])
    nx = g1.shape[1] - 3 * n
    if nx:
        scof = obstruct(g1[:, :3 * n], bb, neq, 1, 1)
        scof1 = scof[:, neq:][:, order_var]
        ghu = _dense_solve(-scof1, g1[:, 3 * n:])
    else:
        ghu = np.zeros((n, 0))
    # kalman_transition_matrix(dr, nstatic+(1:nspred), 1:nspred)
    A = np.array(ghx[nstatic:nstatic + nspred, :])
    eigval = _eig(A, False)
    echo(_disp_column(eigval))
    nd = nspred + nsfwrd
    nba = nd - int(np.sum(np.abs(eigval) < qz_criterium))
    if nba != nsfwrd:
        temp = np.sort(np.abs(eigval))
        if nba > nsfwrd:
            temp = temp[nd - nba:nd - nsfwrd] - 1 - qz_criterium
            code = 3
        else:
            temp = temp[nd - nsfwrd:nd - nba] - 1 - qz_criterium
            code = 4
        info2 = float(_mul(temp.reshape(1, -1), temp.reshape(-1, 1))[0, 0]) if temp.size else 0.0
        kind = "no stable solution" if code == 3 else "indeterminacy"
        exc = BlanchardKahnError(f"Blanchard-Kahn conditions not satisfied ({kind}) at the AIM solution")
        exc.info = (float(code), info2)
        exc.partial = {"aim": True, "eigval": eigval, "ghx": ghx, "ghu": ghu}
        raise exc
    return AimSolution(ghx, ghu, eigval, np.asarray(bb, float))


AIM_INFO_TEXT = {2: "Aim: roots not correctly computed by real_schur", 3: "Aim: too many explosive roots: no stable equilibrium",
                 4: "Aim: too few explosive roots: indeterminacy", 5: "Aim: q(:,right) is singular"}

