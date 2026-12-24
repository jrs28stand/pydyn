# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
#
# Port of the reference LAPACK 3.12 routines that Octave 8.4's ``eig`` of a real symmetric matrix calls (``dsyev`` with
# ``jobz = 'V'`` and ``uplo = 'U'``): ``dsytd2``, ``dorgtr``/``dorg2l``, ``dsteqr`` with their BLAS 1/2 helpers (``dlarfg``,
# ``dlarf``, ``dlaev2``, ``dlasr``, ``dlartg`` of LAPACK 3.10 and later, ``dlapy2``, ``dnrm2`` of BLAS 3.10 and later).
# LAPACK is Copyright (C) 1992-2023 The University of Tennessee and others, modified-BSD licence (compatible with
# GPL-3.0-or-later); modified in 2026 for Python (this file keeps the algorithms and the order of the floating-point operations
# of the Fortran, without fused multiply-adds, so that the eigenvectors, which are only defined up to sign, have Octave's signs).
"""``eigh_dsyev(A)``: eigenvalues (ascending) and eigenvectors of a real symmetric matrix exactly as LAPACK's reference
``dsyev('V', 'U', ...)`` returns them.  Eigenvectors are determined only up to sign and the sign depends on the
implementation: ``scipy.linalg.eigh`` (OpenBLAS) and Octave (reference LAPACK) can differ, and Dynare's CMA-ES samples its
population through them, so the port is needed for CMA-ES to follow Octave.  Only the unblocked paths are written (the
blocked ``dsytrd``/``dorgtr`` of large matrices apply the same reflectors with different rounding)."""
from __future__ import annotations

import math

import numpy as np

from . import _ckernel

__all__ = ["eigh_dsyev", "dlartg"]

_EPS = np.finfo(float).eps * 0.5                       # dlamch('E'): relative machine precision, 2**-53
_SAFMIN = np.finfo(float).tiny                         # dlamch('S')
_SAFMAX = 1.0 / _SAFMIN
_RTMIN = math.sqrt(_SAFMIN)
_RTMAX = math.sqrt(_SAFMAX / 2)


def _seqsum(x):
    """The sequential left-to-right sum of a 1-D array (the order of the reference BLAS loops)."""
    return float(np.cumsum(x)[-1]) if len(x) else 0.0


def _sign(a, b):
    """Fortran ``SIGN(a, b)``."""
    return math.copysign(abs(a), b)


def _dnrm2(x):
    return math.sqrt(_seqsum(x * x))


def _dlapy2(x, y):
    w = max(abs(x), abs(y))
    z = min(abs(x), abs(y))
    if z == 0.0 or w > np.finfo(float).max:
        return w
    return w * math.sqrt(1.0 + (z / w) ** 2)


def dlartg(f, g):
    """LAPACK 3.10+ ``dlartg``: ``c, s, r`` with ``[c s; -s c] [f; g] = [r; 0]`` (``r`` has the sign of ``f``)."""
    f1, g1 = abs(f), abs(g)
    if g == 0.0:
        return 1.0, 0.0, f
    if f == 0.0:
        return 0.0, _sign(1.0, g), g1
    if _RTMIN < f1 < _RTMAX and _RTMIN < g1 < _RTMAX:
        d = math.sqrt(f * f + g * g)
        c = f1 / d
        r = _sign(d, f)
        s = g / r
        return c, s, r
    u = min(_SAFMAX, max(_SAFMIN, f1, g1))
    fs, gs = f / u, g / u
    d = math.sqrt(fs * fs + gs * gs)
    c = abs(fs) / d
    r = _sign(d, f)
    s = gs / r
    return c, s, r * u


def _dlarfg(alpha, x):
    """``dlarfg``: returns ``beta, tau`` and overwrites ``x`` with the reflector's ``v(2:)``."""
    if x.size == 0:
        return alpha, 0.0
    xnorm = _dnrm2(x)
    if xnorm == 0.0:
        return alpha, 0.0
    beta = -_sign(_dlapy2(alpha, xnorm), alpha)
    safmin = _SAFMIN / _EPS
    knt = 0
    if abs(beta) < safmin:                                  # rescale
        rsafmn = 1.0 / safmin
        while True:
            knt += 1
            x *= rsafmn
            beta *= rsafmn
            alpha *= rsafmn
            if not (abs(beta) < safmin and knt < 20):
                break
        xnorm = _dnrm2(x)
        beta = -_sign(_dlapy2(alpha, xnorm), alpha)
    tau = (beta - alpha) / beta
    x *= 1.0 / (alpha - beta)
    for _ in range(knt):
        beta *= safmin
    return beta, tau


def _dsytd2_upper(a):
    """``dsytd2('U')`` on the n x n array ``a`` (modified): returns ``d, e, tau``."""
    n = a.shape[0]
    r = _ckernel.rl_sytd2(a)                                # the loop below in C, bit for bit
    if r is not None:
        return r
    d = np.zeros(n)
    e = np.zeros(max(n - 1, 0))
    tau = np.zeros(max(n - 1, 0))
    for i in range(n - 2, -1, -1):                          # Fortran I = N-1 .. 1  (0-based i = I-1)
        # reflector H(i) annihilates A(1:i-1, i+1) (Fortran): column i+1 (0-based), rows 0..i-1, alpha = A(i, i+1)
        x = a[:i, i + 1]
        beta, taui = _dlarfg(a[i, i + 1], x)
        a[i, i + 1] = beta
        e[i] = a[i, i + 1]
        if taui != 0.0:
            a[i, i + 1] = 1.0
            m = i + 1                                       # order of the leading block
            v = a[:m, i + 1].copy()
            # x := taui * A * v  (dsymv, upper, beta = 0)
            y = np.zeros(m)
            for j in range(m):
                temp1 = taui * v[j]
                temp2 = 0.0
                for ii in range(j):
                    y[ii] = y[ii] + temp1 * a[ii, j]
                    temp2 = temp2 + a[ii, j] * v[ii]
                y[j] = y[j] + temp1 * a[j, j] + taui * temp2
            alpha = -0.5 * taui * _seqsum(y * v)
            y = y + alpha * v                               # daxpy
            # rank-2 update A := A - v w' - w v' (dsyr2 upper, alpha = -1)
            for j in range(m):
                if v[j] != 0.0 or y[j] != 0.0:
                    temp1 = -1.0 * y[j]
                    temp2 = -1.0 * v[j]
                    a[:j + 1, j] = a[:j + 1, j] + v[:j + 1] * temp1 + y[:j + 1] * temp2
            a[i, i + 1] = e[i]
        d[i + 1] = a[i + 1, i + 1]
        tau[i] = taui
    d[0] = a[0, 0]
    return d, e, tau


def _dorgtr_upper(a, tau):
    """``dorgtr('U')`` (through ``dorg2l``): overwrites ``a`` (the output of ``dsytd2``) with the orthogonal Q."""
    n = a.shape[0]
    for j in range(n - 1):
        a[:j, j] = a[:j, j + 1]
        a[n - 1, j] = 0.0
    a[:n - 1, n - 1] = 0.0
    a[n - 1, n - 1] = 1.0
    m = nn = k = n - 1
    for i in range(k):                                      # dorg2l: Fortran I = 1..K
        ii = nn - k + i                                     # 0-based column (II-1)
        rows = m - nn + ii + 1                              # M-N+II (number of rows of the block)
        a[rows - 1, ii] = 1.0
        if ii > 0 and tau[i] != 0.0:                        # dlarf('Left', rows, ii, v = A(1:rows, ii), tau, A(1:rows, 1:ii))
            v = a[:rows, ii].copy()
            c = a[:rows, :ii]
            w = np.array([_seqsum(c[:, j] * v) for j in range(ii)])        # dgemv 'T'
            for j in range(ii):
                if w[j] != 0.0:
                    temp = -tau[i] * w[j]
                    c[:, j] = c[:, j] + v * temp                            # dger
        a[:rows - 1, ii] = a[:rows - 1, ii] * (-tau[i])
        a[rows - 1, ii] = 1.0 - tau[i]
        a[rows:m, ii] = 0.0
    return a


def _dlaev2(a, b, c):
    sm = a + c
    df = a - c
    adf = abs(df)
    tb = b + b
    ab = abs(tb)
    if abs(a) > abs(c):
        acmx, acmn = a, c
    else:
        acmx, acmn = c, a
    if adf > ab:
        rt = adf * math.sqrt(1.0 + (ab / adf) ** 2)
    elif adf < ab:
        rt = ab * math.sqrt(1.0 + (adf / ab) ** 2)
    else:
        rt = ab * math.sqrt(2.0)
    if sm < 0.0:
        rt1 = 0.5 * (sm - rt)
        sgn1 = -1
        rt2 = (acmx / rt1) * acmn - (b / rt1) * b
    elif sm > 0.0:
        rt1 = 0.5 * (sm + rt)
        sgn1 = 1
        rt2 = (acmx / rt1) * acmn - (b / rt1) * b
    else:
        rt1 = 0.5 * rt
        rt2 = -0.5 * rt
        sgn1 = 1
    if df >= 0.0:
        cs = df + rt
        sgn2 = 1
    else:
        cs = df - rt
        sgn2 = -1
    acs = abs(cs)
    if acs > ab:
        ct = -tb / cs
        sn1 = 1.0 / math.sqrt(1.0 + ct * ct)
        cs1 = ct * sn1
    else:
        if ab == 0.0:
            cs1 = 1.0
            sn1 = 0.0
        else:
            tn = -cs / tb
            cs1 = 1.0 / math.sqrt(1.0 + tn * tn)
            sn1 = tn * cs1
    if sgn1 == sgn2:
        tn = cs1
        cs1 = -sn1
        sn1 = tn
    return rt1, rt2, cs1, sn1


def _dlasr_rv(direct, z, col0, c, s):
    """``dlasr('R', 'V', direct, n, len(c)+1, c, s, Z(:, col0:))``."""
    if _ckernel.rl_lasr(direct == "F", z, col0, c, s):
        return
    rng = range(len(c)) if direct == "F" else range(len(c) - 1, -1, -1)
    for j in rng:
        ct, st = c[j], s[j]
        if ct != 1.0 or st != 0.0:
            zj = z[:, col0 + j].copy()
            zj1 = z[:, col0 + j + 1].copy()
            z[:, col0 + j + 1] = ct * zj1 - st * zj
            z[:, col0 + j] = st * zj1 + ct * zj


def _dsteqr(d, e, z):
    """``dsteqr('V')``: eigenvalues of the tridiagonal (d, e) in ``d`` and the vectors in ``z`` (which holds Q on entry)."""
    n = d.size
    if n <= 1:
        return 0
    eps = _EPS
    eps2 = eps ** 2
    safmin = _SAFMIN
    safmax = _SAFMAX
    ssfmax = math.sqrt(safmax) / 3.0
    ssfmin = math.sqrt(safmin) / eps2
    nmaxit = n * 30
    jtot = 0
    work_c = np.zeros(n)
    work_s = np.zeros(n)
    l1 = 0                                                  # 0-based L1
    nm1 = n - 1
    while True:
        if l1 > n - 1:
            break
        if l1 > 0:
            e[l1 - 1] = 0.0
        m = n - 1
        if l1 <= nm1 - 1:
            for mm in range(l1, nm1):
                tst = abs(e[mm])
                if tst == 0.0:
                    m = mm
                    break
                if tst <= (math.sqrt(abs(d[mm])) * math.sqrt(abs(d[mm + 1]))) * eps:
                    e[mm] = 0.0
                    m = mm
                    break
        l = l1
        lsv = l
        lend = m
        lendsv = lend
        l1 = m + 1
        if lend == l:
            continue
        # scale submatrix
        anorm = max(np.max(np.abs(d[l:lend + 1])), np.max(np.abs(e[l:lend])) if lend > l else 0.0)
        iscale = 0
        if anorm == 0.0:
            continue
        if anorm > ssfmax:
            iscale = 1
            d[l:lend + 1] = d[l:lend + 1] * (ssfmax / anorm)
            e[l:lend] = e[l:lend] * (ssfmax / anorm)
        elif anorm < ssfmin:
            iscale = 2
            d[l:lend + 1] = d[l:lend + 1] * (ssfmin / anorm)
            e[l:lend] = e[l:lend] * (ssfmin / anorm)
        if abs(d[lend]) < abs(d[l]):
            lend = lsv
            l = lendsv
        if lend > l:
            # QL iteration
            while True:
                m = lend
                if l != lend:
                    for mm in range(l, lend):
                        tst = abs(e[mm]) ** 2
                        if tst <= (eps2 * abs(d[mm])) * abs(d[mm + 1]) + safmin:
                            m = mm
                            break
                if m < lend:
                    e[m] = 0.0
                p = d[l]
                if m == l:
                    d[l] = p
                    l += 1
                    if l <= lend:
                        continue
                    break
                if m == l + 1:
                    rt1, rt2, c, s = _dlaev2(d[l], e[l], d[l + 1])
                    work_c[l] = c
                    work_s[l] = s
                    _dlasr_rv("B", z, l, work_c[l:l + 1], work_s[l:l + 1])
                    d[l] = rt1
                    d[l + 1] = rt2
                    e[l] = 0.0
                    l += 2
                    if l <= lend:
                        continue
                    break
                if jtot == nmaxit:
                    break
                jtot += 1
                g = (d[l + 1] - p) / (2.0 * e[l])
                r = _dlapy2(g, 1.0)
                g = d[m] - p + (e[l] / (g + _sign(r, g)))
                s = 1.0
                c = 1.0
                p = 0.0
                for i in range(m - 1, l - 1, -1):
                    f = s * e[i]
                    b = c * e[i]
                    c, s, r = dlartg(g, f)
                    if i != m - 1:
                        e[i + 1] = r
                    g = d[i + 1] - p
                    r = (d[i] - g) * s + 2.0 * c * b
                    p = s * r
                    d[i + 1] = g + p
                    g = c * r - b
                    work_c[i] = c
                    work_s[i] = -s
                _dlasr_rv("B", z, l, work_c[l:m], work_s[l:m])
                d[l] = d[l] - p
                e[l] = g
        else:
            # QR iteration
            while True:
                m = lend
                if l != lend:
                    for mm in range(l, lend, -1):
                        tst = abs(e[mm - 1]) ** 2
                        if tst <= (eps2 * abs(d[mm])) * abs(d[mm - 1]) + safmin:
                            m = mm
                            break
                if m > lend:
                    e[m - 1] = 0.0
                p = d[l]
                if m == l:
                    d[l] = p
                    l -= 1
                    if l >= lend:
                        continue
                    break
                if m == l - 1:
                    rt1, rt2, c, s = _dlaev2(d[l - 1], e[l - 1], d[l])
                    work_c[m] = c
                    work_s[m] = s
                    _dlasr_rv("F", z, l - 1, work_c[m:m + 1], work_s[m:m + 1])
                    d[l - 1] = rt1
                    d[l] = rt2
                    e[l - 1] = 0.0
                    l -= 2
                    if l >= lend:
                        continue
                    break
                if jtot == nmaxit:
                    break
                jtot += 1
                g = (d[l - 1] - p) / (2.0 * e[l - 1])
                r = _dlapy2(g, 1.0)
                g = d[m] - p + (e[l - 1] / (g + _sign(r, g)))
                s = 1.0
                c = 1.0
                p = 0.0
                for i in range(m, l):
                    f = s * e[i]
                    b = c * e[i]
                    c, s, r = dlartg(g, f)
                    if i != m:
                        e[i - 1] = r
                    g = d[i] - p
                    r = (d[i + 1] - g) * s + 2.0 * c * b
                    p = s * r
                    d[i] = g + p
                    g = c * r - b
                    work_c[i] = c
                    work_s[i] = s
                _dlasr_rv("F", z, m, work_c[m:l], work_s[m:l])
                d[l] = d[l] - p
                e[l - 1] = g
        # undo scaling
        if iscale == 1:
            d[lsv:lendsv + 1] = d[lsv:lendsv + 1] * (anorm / ssfmax)
            e[lsv:lendsv] = e[lsv:lendsv] * (anorm / ssfmax)
        elif iscale == 2:
            d[lsv:lendsv + 1] = d[lsv:lendsv + 1] * (anorm / ssfmin)
            e[lsv:lendsv] = e[lsv:lendsv] * (anorm / ssfmin)
        if jtot >= nmaxit:
            return int(np.count_nonzero(e))
    # selection sort of the eigenvalues, swapping eigenvectors
    for ii in range(1, n):
        i = ii - 1
        k = i
        p = d[i]
        for j in range(ii, n):
            if d[j] < p:
                k = j
                p = d[j]
        if k != i:
            d[k] = d[i]
            d[i] = p
            z[:, [i, k]] = z[:, [k, i]]
    return 0


def eigh_dsyev(A):
    """``[V, D] = eig (A)`` for a real symmetric ``A`` as Octave 8.4 computes it (reference LAPACK 3.12 ``dsyev('V','U')``):
    returns ``(w, V)`` with ``w`` ascending.  Only the upper triangle of ``A`` is read."""
    a = np.array(A, float, order="C", copy=True)
    n = a.shape[0]
    if n == 0:
        return np.zeros(0), np.zeros((0, 0))
    if n == 1:
        return np.array([a[0, 0]]), np.ones((1, 1))
    anrm = float(np.max(np.abs(np.triu(a))))
    smlnum = _SAFMIN / _EPS
    if anrm != 0.0 and (anrm < math.sqrt(smlnum) or anrm > math.sqrt(1.0 / smlnum)):
        from scipy.linalg import eigh as _eigh               # dsyev rescales: not reproduced, scipy's dsyev does it
        return _eigh(a, driver="ev", lower=False)
    d, e, tau = _dsytd2_upper(a)
    q = _dorgtr_upper(a, tau)
    info = _dsteqr(d, e, q)
    if info:
        raise np.linalg.LinAlgError("dsteqr did not converge")
    return d, q
