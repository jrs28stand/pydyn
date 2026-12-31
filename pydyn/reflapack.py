# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Octave's dense linear algebra, operation for operation: the reference BLAS/LAPACK that Octave 8.4 links, called with
the arguments Octave passes.

Octave on Linux links the system's ``libblas.so.3`` / ``liblapack.so.3``; with the netlib reference implementation (Debian's
``libblas3``/``liblapack3`` 3.12, the configuration of the Dynare 7.2 / Octave 8.4 reference runs) every matrix product is a
sequential sum without fused multiply-adds and every factorisation is the reference Fortran.  numpy and scipy use OpenBLAS
(blocked kernels with FMA, own ``getrf``/``potrf``), whose results differ from Octave's in the last bits; an optimiser driven
by finite differences turns such differences into different iterates.  This module loads the same two libraries with
ctypes and reproduces the m-code operators Dynare's likelihood uses:

* ``mtimes(A, B, ta, tb)``: Octave's ``xgemm`` (``dgemv``/``ddot`` for vector results, ``dgemm`` otherwise; scalar operands
  elementwise);
* ``mldivide(A, B, trans, typ)``: ``A \\ B`` (``Matrix::solve``): Octave's matrix-type probe (upper / lower triangular,
  symmetric with positive diagonal, full); ``dtrtrs``; lower Cholesky ``dpotrf``/``dpotrs`` with the LU fallback;
  ``dgetrf``/``dgecon``/``dgetrs``; ``dgelsd`` (Octave's ``lssolve``) when the LU factorisation finds an exact zero pivot;
* ``rcond``, ``qr_q`` (full ``Q`` of ``[Q, R] = qr (A)``: ``dgeqrf`` + ``dorgqr``), ``schur`` (``dgeesx``, ``lwork = 8 n``),
  ``ordschur`` (``dtrsen``), ``ordeig`` (the m-file), ``mjdgges`` (Dynare's MEX: ``dgges`` with its selection function).

``available()`` says whether the libraries were found and are the reference implementation (a library exporting OpenBLAS,
MKL, BLIS or ATLAS entry points is refused, a 17 x 17 ``dgemm`` must equal the sequential sum bit for bit, and a 64 x 64
``dpotrf`` through LAPACK must reproduce stored reference bits, which detects that LAPACK was bound to another library's BLAS).
``PYDYN_REFLAPACK=0`` disables the module; ``PYDYN_REFLAPACK=<libblas path>:<liblapack path>`` names the libraries.
Callers keep their numpy/scipy path when the module is not available (results then agree with Octave to rounding only).
"""
from __future__ import annotations

import ctypes
import math
import os
import sys
import warnings

import numpy as np

from . import _ckernel

__all__ = ["available", "exact", "EXACT", "set_exact", "octave_exact", "log", "exp", "lgamma", "tgamma", "chol", "inv", "mtimes", "mldivide", "rcond", "qr_q", "schur", "ordschur", "ordeig", "mjdgges", "matrix_type",
           "norm1", "OctaveSingularWarning"]

_c_int, _c_double, _c_size = ctypes.c_int, ctypes.c_double, ctypes.c_size_t
_P = ctypes.POINTER
_dp = _P(_c_double)
_ip = _P(_c_int)

_LIBS = None            # (blas, lapack) or False


class OctaveSingularWarning(UserWarning):
    """Octave's "warning: matrix singular to machine precision" (``warn_singular_matrix``)."""


def _candidates(name):
    out = []
    for d in ("/usr/lib/x86_64-linux-gnu/%s" % name, "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib",
              "/usr/lib/aarch64-linux-gnu/%s" % name, "/usr/lib/aarch64-linux-gnu"):
        p = os.path.join(d, "lib%s.so.3" % name)
        if os.path.exists(p):
            out.append(p)
    return out


def _is_reference(lib):
    for sym in ("openblas_get_config", "openblas_set_num_threads", "MKL_Get_Version", "mkl_get_version", "bli_init",
                "bli_info_get_version_str", "ATL_xerbla", "FLA_Init", "flexiblas_avail"):
        if hasattr(lib, sym):
            return False
    return True


def _load():
    global _LIBS
    if _LIBS is not None:
        return _LIBS
    _LIBS = False
    env = os.environ.get("PYDYN_REFLAPACK", "")
    if env == "0":
        return _LIBS
    try:
        if ":" in env:
            bpaths, lpaths = [env.split(":")[0]], [env.split(":")[1]]
        else:
            bpaths, lpaths = _candidates("blas"), _candidates("lapack")
        blas = lapack = None
        for p in bpaths:
            try:
                b = ctypes.CDLL(p)
            except OSError:
                continue
            if _is_reference(b) and hasattr(b, "dgemm_"):
                blas = b
                break
        for p in lpaths:
            try:
                q = ctypes.CDLL(p)
            except OSError:
                continue
            if _is_reference(q) and hasattr(q, "dgges_"):
                lapack = q
                break
        if blas is None or lapack is None:
            return _LIBS
        _LIBS = (blas, lapack)
        if not _self_test():
            _LIBS = False
        elif not _lapack_uses_reference_blas():
            warnings.warn("pydyn.reflapack: liblapack.so.3 appears to be bound to a BLAS other than the reference one (another "
                          "library already loaded in this process provides the soname libblas.so.3, e.g. an optimised BLAS "
                          "from numpy/scipy); Octave mode is unavailable and the numpy path is used", RuntimeWarning, stacklevel=2)
            _LIBS = False
    except Exception:  # noqa: BLE001 - any loading problem: the module is not available
        _LIBS = False
    return _LIBS


def available():
    """True when the reference BLAS/LAPACK were loaded (see the module docstring)."""
    return bool(_load())


#: Octave mode (Octave-exact arithmetic: first-order solution, products, solves, ``lyapunov_symm``, elementary functions, ...)
#: when the libraries are available.  OFF by default: the default is the numpy/OpenBLAS path (faster; agrees with Octave to
#: rounding per call).  ``PYDYN_OCTAVE_EXACT=1`` turns it on for the process, ``set_exact`` / ``octave_exact()`` /
#: ``pydyn.dynare(..., octave_exact=True)`` from Python.  It is the testing device for bit-for-bit comparisons with Dynare 7.2
#: under Octave 8.4 (tools/accept_pydyn.py turns it on); see the README, "Two arithmetic modes".
EXACT = os.environ.get("PYDYN_OCTAVE_EXACT", "0").strip().lower() not in ("", "0", "false", "no", "off")


def regroup() -> bool:
    """True where a faster order of the same sums and products may be used although it can change the last digits of a result: in the default
    mode, unless ``PYDYN_REGROUP=0`` (which gives the order of the code it replaces; the tests compare the two).  Never in Octave mode."""
    return not _UNGROUPED[0] and os.environ.get("PYDYN_REGROUP", "1") != "0" and not exact()


_UNGROUPED = [0]


class ungrouped:
    """``with ungrouped(): ...``: :func:`regroup` is False inside (an evaluation whose outcome rounding decides is made with the definition)."""

    def __enter__(self):
        _UNGROUPED[0] += 1

    def __exit__(self, *exc):
        _UNGROUPED[0] -= 1
        return False


def exact():
    """Whether callers should take their Octave-exact path (``EXACT`` and the libraries are available)."""
    return EXACT and available()


def set_exact(on):
    """Turn Octave mode on or off for the process; returns the previous setting. Warns when turned on without the libraries."""
    global EXACT
    prev, EXACT = EXACT, bool(on)
    if EXACT and not available():
        warnings.warn("Octave mode requested but the reference BLAS/LAPACK are not available: the numpy path is used",
                      RuntimeWarning, stacklevel=2)
    return prev


class octave_exact:
    """Context manager (and decorator-free helper): ``with reflapack.octave_exact(): ...`` runs the block in Octave mode
    (``octave_exact(False)``: on the numpy path) and restores the previous setting."""

    def __init__(self, on=True):
        self.on = bool(on)

    def __enter__(self):
        self.prev = set_exact(self.on)
        return self

    def __exit__(self, *exc):
        set_exact(self.prev)
        return False


def _self_test():
    from .refblas import gemm as _seq_gemm
    rs = np.random.RandomState(12345)
    A, B = rs.standard_normal((17, 17)), rs.standard_normal((17, 17))
    C = _dgemm("N", "N", A, B)
    return np.array_equal(C, _seq_gemm(A, B))


#: sha256 of the lower Cholesky factor (``dpotrf`` 'L') of ``_potrf_matrix()`` from the reference LAPACK 3.12 on the reference
#: BLAS; OpenBLAS gives a different digest (tests/test_reflapack.py checks both).
_POTRF_DIGEST = "89ad9ef501fe3d4813b7eb5a27fdd6decaf07f07b708583ab8974533ccfd3a7f"


def _potrf_matrix():
    from .refblas import gemm as _seq_gemm
    M = np.random.RandomState(2024).standard_normal((64, 64))
    return np.asfortranarray(_seq_gemm(M, np.ascontiguousarray(M.T)) + np.eye(64))


def _lapack_uses_reference_blas():
    """liblapack.so.3 resolves its dependency ``libblas.so.3`` by soname to whatever library with that soname the process has
    already loaded, so the BLAS *inside* LAPACK can differ from the one ``_self_test`` calls directly.  A 64 x 64 ``dpotrf``
    depends on the BLAS rounding; its bits must equal those stored from the reference implementation."""
    import hashlib
    A = np.array(_potrf_matrix(), order="F", copy=True)
    info = ctypes.c_int(0)
    _LIBS[1].dpotrf_(_ch("L"), _i(64), _ptr(A), _i(64), ctypes.byref(info), _ONE)
    return info.value == 0 and hashlib.sha256(np.tril(A).tobytes()).hexdigest() == _POTRF_DIGEST


# ------------------------------------------------------------------------------------------ raw calls

def _f(a):
    """A Fortran-ordered float64 copy (the routines overwrite their arguments)."""
    return np.array(a, dtype=float, order="F", copy=True)


_VP = ctypes.c_void_p


_addressof, _c_char = ctypes.addressof, ctypes.c_char


def _ptr(a):
    """The data address of ``a`` as a ``c_void_p`` (``from_buffer`` of a contiguous writable array is about twice as fast as
    ``__array_interface__``; other arrays take the general route)."""
    try:
        f = a.flags
        if f.c_contiguous:
            return _VP(_addressof(_c_char.from_buffer(a)))
        if f.f_contiguous:
            return _VP(_addressof(_c_char.from_buffer(a.T)))
    except (TypeError, ValueError, BufferError, AttributeError):
        pass
    return _VP(a.__array_interface__["data"][0])


_iptr = _ptr

_ICACHE: dict = {}
_DCACHE: dict = {}
_CCACHE: dict = {}


def _i(v):
    """A pointer to an input integer (cached: the routines never write their input arguments)."""
    r = _ICACHE.get(v)
    if r is not None:
        return r
    v = int(v)
    r = _ICACHE.get(v)
    if r is None:
        r = ctypes.byref(_c_int(v))
        if len(_ICACHE) < 4096:
            _ICACHE[v] = r
    return r


def _d(v):
    v = float(v)
    r = _DCACHE.get(v)
    if r is None:
        r = ctypes.byref(_c_double(v))
        if len(_DCACHE) < 64:
            _DCACHE[v] = r
    return r


def _ch(c):
    r = _CCACHE.get(c)
    if r is None:
        r = _CCACHE[c] = ctypes.c_char_p(c.encode())
    return r


_ONE = _c_size(1)
_D1, _D0 = _d(1.0), _d(0.0)


def _dgemm(ta, tb, A, B):
    blas = _LIBS[0]
    A = np.asarray(A, float, order="F")
    B = np.asarray(B, float, order="F")
    ar, br = A.shape[0], B.shape[0]
    m = A.shape[1] if ta == "T" else ar
    k = ar if ta == "T" else A.shape[1]
    n = br if tb == "T" else B.shape[1]
    C = np.zeros((m, n), order="F")
    blas.dgemm_(_CCACHE[ta] if ta in _CCACHE else _ch(ta), _CCACHE[tb] if tb in _CCACHE else _ch(tb), _i(m), _i(n), _i(k), _D1,
                _ptr(A), _i(ar if ar > 1 else 1), _ptr(B), _i(br if br > 1 else 1), _D0, _ptr(C), _i(m if m > 1 else 1), _ONE, _ONE)
    return C


def dgemm_acc(ta, tb, A, B, C):
    """``C + op(A) * op(B)`` by the BLAS's ``dgemm`` with ``beta = 1`` (each column of C accumulates the products in place,
    as Fortran callers such as Dynare's ``matmul_add`` get it; not the same rounding as forming the product, then adding)."""
    blas = _LIBS[0]
    A = np.asarray(A, float, order="F")
    B = np.asarray(B, float, order="F")
    C = np.array(C, float, order="F", copy=True)
    m = A.shape[1] if ta == "T" else A.shape[0]
    k = A.shape[0] if ta == "T" else A.shape[1]
    n = B.shape[0] if tb == "T" else B.shape[1]
    blas.dgemm_(_ch(ta), _ch(tb), _i(m), _i(n), _i(k), _d(1.0), _ptr(A), _i(max(1, A.shape[0])), _ptr(B),
                _i(max(1, B.shape[0])), _d(1.0), _ptr(C), _i(max(1, m)), _ONE, _ONE)
    return C


def _dgemv(t, A, x):
    blas = _LIBS[0]
    A = np.asarray(A, float, order="F")
    x = np.ascontiguousarray(np.asarray(x, float).ravel())
    m, n = A.shape
    y = np.zeros(n if t == "T" else m)
    blas.dgemv_(_ch(t), _i(m), _i(n), _d(1.0), _ptr(A), _i(max(1, m)), _ptr(x), _i(1), _d(0.0), _ptr(y), _i(1), _ONE)
    return y


def _ddot(x, y):
    blas = _LIBS[0]
    blas.ddot_.restype = _c_double
    x = np.ascontiguousarray(np.asarray(x, float).ravel())
    y = np.ascontiguousarray(np.asarray(y, float).ravel())
    return float(blas.ddot_(_i(x.size), _ptr(x), _i(1), _ptr(y), _i(1)))


def _dsyrk_upper(t, A):
    """``A*A'`` (t = 'N') or ``A'*A`` (t = 'T') with the upper triangle from dsyrk, mirrored (xgemm)."""
    blas = _LIBS[0]
    A = np.asarray(A, float, order="F")
    n = A.shape[0] if t == "N" else A.shape[1]
    k = A.shape[1] if t == "N" else A.shape[0]
    C = np.zeros((n, n), order="F")
    blas.dsyrk_(_ch("U"), _ch(t), _i(n), _i(k), _d(1.0), _ptr(A), _i(max(1, A.shape[0])), _d(0.0), _ptr(C), _i(max(1, n)),
                _ONE, _ONE)
    iu = np.triu_indices(n, 1)
    C[(iu[1], iu[0])] = C[iu]
    return C


# ------------------------------------------------------------------------------------------ Octave operators

def log(x):
    """Octave's elementwise ``log`` of a real array (the C library's ``log`` of every element; numpy's vectorised ``log``
    differs from it in the last bit for about 0.5% of the arguments).  Non-positive arguments give NaN / -Inf here
    (callers check the domain), not Octave's complex result."""
    x = np.asarray(x, float)
    from . import _ckernel
    out = _ckernel.log_vec(x)                 # the same C-library log in a compiled loop
    if out is not None:
        return out.reshape(x.shape)
    with np.errstate(all="ignore"):
        out = np.empty_like(x)
        flat, of = x.ravel(), out.reshape(-1)
        for i, v in enumerate(flat.tolist()):
            of[i] = math.log(v) if v > 0 else (-math.inf if v == 0 else math.nan)
    return out


_LIBM = None


def lgamma(x):
    """Octave's ``gammaln`` of a real scalar (``std::lgamma``, i.e. the C library's ``lgamma``; scipy's ``gammaln`` and
    Python's ``math.lgamma`` are other implementations).  Falls back to ``math.lgamma`` without a loadable libm."""
    global _LIBM
    if _LIBM is None:
        try:
            import ctypes.util
            L = ctypes.CDLL(ctypes.util.find_library("m") or ("ucrtbase" if sys.platform == "win32" else "libm.so.6"))
            L.lgamma.restype = _c_double
            L.lgamma.argtypes = [_c_double]
            _LIBM = L
        except OSError:
            _LIBM = False
    x = float(x)
    if _LIBM:
        return float(_LIBM.lgamma(x))
    return math.lgamma(x)


def exp(x):
    """Octave's elementwise ``exp`` (the C library's; numpy's differs in the last bit for about 5% of the arguments)."""
    x = np.asarray(x, float)
    out = _ckernel.libm_array("exp", x)        # the same C-library exp in a compiled loop (an overflow gives Inf)
    if out is not None:
        return out[0]
    out = np.empty_like(x)
    of = out.reshape(-1)
    for i, v in enumerate(x.ravel().tolist()):
        try:
            of[i] = math.exp(v)
        except OverflowError:
            of[i] = math.inf
    return out


def mtimes(A, B, ta=False, tb=False, same=False):
    """Octave's ``A * B`` (``ta``/``tb``: the operand is transposed, i.e. ``A' * B`` ...).  ``same`` marks the case where
    both operands are the same variable (``X * X'``), which Octave computes with ``dsyrk``."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if A.ndim < 2:
        A = A.reshape(1, -1) if A.ndim == 1 else A.reshape(1, 1)
    if B.ndim < 2:
        B = B.reshape(-1, 1) if B.ndim == 1 else B.reshape(1, 1)
    if A.size == 1 or B.size == 1:                      # scalar operand: elementwise
        Ae = A.T if ta else A
        Be = B.T if tb else B
        return Ae * Be
    a_nr, a_nc = (A.shape[1], A.shape[0]) if ta else A.shape
    b_nr, b_nc = (B.shape[1], B.shape[0]) if tb else B.shape
    if a_nc != b_nr:
        raise ValueError(f"operator *: nonconformant arguments (op1 is {a_nr}x{a_nc}, op2 is {b_nr}x{b_nc})")
    if a_nr == 0 or a_nc == 0 or b_nc == 0:
        return np.zeros((a_nr, b_nc))
    if same and a_nr == b_nc and ta != tb:
        return _dsyrk_upper("T" if ta else "N", A)
    L = _ckernel._lib if _ckernel._tried else _ckernel.lib()
    if L is not None:                                   # the same sums in a compiled loop (_ckernels/kalman.c, pydyn_mtimes)
        a0, a1 = A.strides
        b0, b1 = B.strides
        if (a0 | a1 | b0 | b1) & 7 == 0:
            C = np.empty((a_nr, b_nc), order="F")
            if ta:
                a0, a1 = a1, a0
            if tb:
                b0, b1 = b1, b0
            _addr = _ckernel._addr
            L.pydyn_mtimes(a_nr, a_nc, b_nc, _addr(A), a0, a1, _addr(B), b0, b1, _addr(C))
            return C
    if b_nc == 1:
        if a_nr == 1:
            return np.array([[_ddot(A, B)]])
        return _dgemv("T" if ta else "N", A, B).reshape(-1, 1)
    if a_nr == 1:
        return _dgemv("N" if tb else "T", B, A).reshape(1, -1)
    return _dgemm("T" if ta else "N", "T" if tb else "N", A, B)


_TRI: dict = {}


def matrix_type(A):
    """Octave's ``matrix_real_probe``: 'upper', 'lower', 'hermitian', 'full' (square) or 'rectangular'."""
    A = np.asarray(A, float)
    nr, nc = A.shape
    if nr != nc:
        return "rectangular"
    idx = _TRI.get(nc)
    if idx is None:
        iu = np.triu_indices(nc, 1)
        idx = _TRI[nc] = (iu, (iu[1], iu[0]))
    d = A.diagonal()
    nz = bool((d != 0).all())
    herm = bool((d > 0).all())
    if not (nz or herm):
        return "full"
    aij, aji = A[idx[0]], A[idx[1]]
    if nz:
        if not aji.any():
            return "upper"
        if not aij.any():
            return "lower"
    if herm and bool(((aij == aji) & (aij * aij < d[idx[0][0]] * d[idx[0][1]])).all()):
        return "hermitian"
    return "full"


def norm1(A):
    """Octave's ``norm1`` (largest column sum of absolute values; the column sums from the first row to the last)."""
    A = np.abs(np.asarray(A, float))
    if A.size == 0:
        return 0.0
    s = np.cumsum(A, axis=0)[-1]
    if np.isfinite(s).all():
        return float(s.max())                 # the largest of the (non-negative) column sums; max is exact
    an = 0.0
    for v in s:
        if not np.isfinite(v):
            return float(v)
        an = max(an, float(v))
    return an


def _warn_singular(rc=None):
    warnings.warn("matrix singular to machine precision" + ("" if rc is None else f", rcond = {rc:g}"),
                  OctaveSingularWarning, stacklevel=3)


def _getrf(A):
    lap = _LIBS[1]
    LU = _f(A)
    n = LU.shape[0]
    ipiv = np.zeros(n, dtype=np.int32)
    info = _c_int(0)
    lap.dgetrf_(_i(n), _i(n), _ptr(LU), _i(max(1, n)), _iptr(ipiv), ctypes.byref(info))
    return LU, ipiv, info.value


def getrs(LU, ipiv, B):
    """``dgetrs``: the solution for the right-hand sides ``B`` with the factors of ``dgetrf``."""
    X, n, info = _f(B), LU.shape[0], _c_int(0)
    _LIBS[1].dgetrs_(_ch("N"), _i(n), _i(X.shape[1]), _ptr(LU), _i(max(1, n)), _iptr(ipiv), _ptr(X), _i(max(1, n)), ctypes.byref(info), _ONE)
    return X


def _gecon(LU, anorm):
    lap = _LIBS[1]
    n = LU.shape[0]
    rc = _c_double(0.0)
    work = np.zeros(4 * n)
    iwork = np.zeros(n, dtype=np.int32)
    info = _c_int(0)
    lap.dgecon_(_ch("1"), _i(n), _ptr(LU), _i(max(1, n)), _d(anorm), ctypes.byref(rc), _ptr(work), _iptr(iwork),
                ctypes.byref(info), _ONE)
    return rc.value


_SLICOT = None


def sb03od_discrete(A, B):
    """The Octave control package's ``dlyapchol(A, B)``: ``__sl_sb03od__(A.', B.', true)``, SLICOT's SB03OD with DICO='D',
    FACT='N', TRANS='N' on the system libslicot (the library the package links, bound to the reference BLAS/LAPACK loaded
    here).  Returns ``(U, scale, info)`` with ``U'*U = A*U'*U*A' + B*B'`` scaled by ``scale**2``; None without libslicot."""
    global _SLICOT
    if _SLICOT is None:
        _SLICOT = False
        if _load():
            for nm in ("libslicot.so.0", "libslicot.so"):
                try:
                    _SLICOT = ctypes.CDLL(nm)
                    break
                except OSError:
                    continue
    if not _SLICOT:
        return None
    a = _f(np.asarray(A, float).T)                   # a.'
    b0 = np.asarray(B, float).T                       # b.': m x n
    n = a.shape[0]
    m = b0.shape[0]
    ldb = max(1, n, m)
    b = np.zeros((ldb, n), order="F")
    b[:m, :] = b0
    q = np.zeros((max(1, n), n), order="F")
    wr, wi = np.zeros(max(n, 1)), np.zeros(max(n, 1))
    ldwork = max(1, 4 * n + min(m, n))
    dwork = np.zeros(ldwork)
    scale = _c_double(0.0)
    info = _c_int(0)
    _SLICOT.sb03od_(_ch("D"), _ch("N"), _ch("N"), _i(n), _i(m), _ptr(a), _i(max(1, n)), _ptr(q), _i(max(1, n)), _ptr(b),
                    _i(ldb), ctypes.byref(scale), _ptr(wr), _ptr(wi), _ptr(dwork), _i(ldwork), ctypes.byref(info),
                    _ONE, _ONE, _ONE)
    return np.array(b[:n, :n]), scale.value, info.value


def _slicot_lib():
    global _SLICOT
    if _SLICOT is None:
        _SLICOT = False
        if _load():
            for nm in ("libslicot.so.0", "libslicot.so"):
                try:
                    _SLICOT = ctypes.CDLL(nm)
                    break
                except OSError:
                    continue
    return _SLICOT


SB02OD_MESSAGES = {
    1: "The computed extended matrix pencil is singular, possibly due to rounding errors.",
    2: "The QZ (or QR) algorithm failed!",
    3: "The reordering of the (generalized) eigenvalues failed!",
    4: "After reordering, roundoff changed values of some complex eigenvalues so that leading eigenvalues\n in the (generalized) "
       "Schur form no longer satisfy the stability condition; this could also be caused due to scaling.",
    5: "The computed dimension of the solution does not equal n!",
    6: "A singular matrix was encountered during the computation of the solution matrix P!",
}


def sb02od_discrete(A, B, Q, R):
    """SLICOT's SB02OD exactly as ``kalman_steady_state.cc`` calls it (DICO='D', JOBB='B', FACT='N', UPLO='U', JOBL='Z',
    SORT='S', TOL=1e-16): the stabilising solution X of ``X = A'XA - A'XB (R + B'XB)^-1 B'XA + Q``.  ``A`` n x n, ``B`` n x m,
    ``Q`` n x n, ``R`` m x m (the arguments of the mex: ``T'``, the transposed selection matrix, ``R*Q*R'``, ``H``).
    Returns ``(X, info)``; None without libslicot."""
    lib = _slicot_lib()
    if not lib:
        return None
    a = _f(np.asarray(A, float))
    n = a.shape[0]
    b = _f(np.asarray(B, float).reshape(n, -1))
    m = b.shape[1]
    q = _f(np.asarray(Q, float))
    r = _f(np.asarray(R, float).reshape(m, m))
    nn = 2 * n
    ldu, lds = max(1, nn), max(1, nn + m)
    ll = np.zeros((max(1, n), max(1, m)), order="F")
    x = np.zeros((max(1, n), n), order="F")
    wr, wi, beta = np.zeros(max(1, nn)), np.zeros(max(1, nn)), np.zeros(max(1, nn))
    S = np.zeros((lds, nn + m), order="F")
    T = np.zeros((lds, max(1, nn)), order="F")
    U = np.zeros((ldu, max(1, nn)), order="F")
    iwork = np.zeros(max(1, m, nn), dtype=np.int32)
    ldwork = max(7 * (2 * n + 1) + 16, 16 * n, 2 * n + m, 3 * m)
    dwork = np.zeros(ldwork)
    bwork = np.zeros(max(1, nn), dtype=np.int32)
    rcond, tol, info = _c_double(0.0), _c_double(1e-16), _c_int(0)
    lib.sb02od_(_ch("D"), _ch("B"), _ch("N"), _ch("U"), _ch("Z"), _ch("S"), _i(n), _i(m), _i(m), _ptr(a), _i(max(1, n)),
                _ptr(b), _i(max(1, n)), _ptr(q), _i(max(1, n)), _ptr(r), _i(max(1, m)), _ptr(ll), _i(max(1, n)),
                ctypes.byref(rcond), _ptr(x), _i(max(1, n)), _ptr(wr), _ptr(wi), _ptr(beta), _ptr(S), _i(lds), _ptr(T),
                _i(lds), _ptr(U), _i(ldu), ctypes.byref(tol), _iptr(iwork), _ptr(dwork), _i(ldwork), _iptr(bwork),
                ctypes.byref(info), _ONE, _ONE, _ONE, _ONE, _ONE, _ONE)
    return np.array(x[:n, :n]), info.value


def _potrf_lower(A):
    lap = _LIBS[1]
    L = _f(A)
    n = L.shape[0]
    info = _c_int(0)
    lap.dpotrf_(_ch("L"), _i(n), _ptr(L), _i(max(1, n)), ctypes.byref(info), _ONE)
    return L, info.value


def _pocon_lower(L, anorm):
    lap = _LIBS[1]
    n = L.shape[0]
    rc = _c_double(0.0)
    work = np.zeros(3 * n)
    iwork = np.zeros(n, dtype=np.int32)
    info = _c_int(0)
    lap.dpocon_(_ch("L"), _i(n), _ptr(L), _i(max(1, n)), _d(anorm), ctypes.byref(rc), _ptr(work), _iptr(iwork),
                ctypes.byref(info), _ONE)
    return rc.value


def _trcon(A, uplo):
    lap = _LIBS[1]
    A = np.asarray(A, float, order="F")
    n = A.shape[0]
    rc = _c_double(0.0)
    work = np.zeros(3 * n)
    iwork = np.zeros(n, dtype=np.int32)
    info = _c_int(0)
    lap.dtrcon_(_ch("1"), _ch(uplo), _ch("N"), _i(n), _ptr(A), _i(max(1, n)), ctypes.byref(rc), _ptr(work), _iptr(iwork),
                ctypes.byref(info), _ONE, _ONE, _ONE)
    return rc.value


def _lssolve(A, B):
    """Octave's ``Matrix::lssolve`` (``dgelsd``, ``rcond = -1``, workspace from the query, as Octave sizes it)."""
    lap = _LIBS[1]
    A = _f(A)
    m, n = A.shape
    nrhs = B.shape[1]
    ldb = max(1, m, n)
    Bw = np.zeros((ldb, nrhs), order="F")
    Bw[:m] = B
    minmn = min(m, n)
    s = np.zeros(max(1, minmn))
    rank = _c_int(0)
    info = _c_int(0)
    # dgelsd workspace query (Octave: smlsiz from ilaenv, nlvl, liwork)
    smlsiz = 25
    nlvl = max(0, int(np.log2(minmn / (smlsiz + 1.0))) + 1) if minmn > 0 else 0
    liwork = max(1, 3 * minmn * nlvl + 11 * minmn)
    iwork = np.zeros(liwork, dtype=np.int32)
    wq = np.zeros(1)
    lap.dgelsd_(_i(m), _i(n), _i(nrhs), _ptr(A), _i(max(1, m)), _ptr(Bw), _i(ldb), _ptr(s), _d(-1.0), ctypes.byref(rank),
                _ptr(wq), _i(-1), _iptr(iwork), ctypes.byref(info))
    lwork = max(1, int(wq[0]))
    work = np.zeros(lwork)
    A2 = _f(A)
    lap.dgelsd_(_i(m), _i(n), _i(nrhs), _ptr(A2), _i(max(1, m)), _ptr(Bw), _i(ldb), _ptr(s), _d(-1.0), ctypes.byref(rank),
                _ptr(work), _i(lwork), _iptr(iwork), ctypes.byref(info))
    return np.array(Bw[:n], order="F")


def mldivide(A, B, trans=False, typ=None):
    """Octave's ``A \\ B`` (``A' \\ B`` with ``trans``); ``typ`` forces the matrix type (``matrix_type (A, 'upper')``)."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    vec = B.ndim == 1
    if vec:
        B = B.reshape(-1, 1)
    if A.ndim < 2:
        A = A.reshape(1, 1)
    if A.size == 1:                                     # scalar \ matrix: elementwise division
        x = B / A.ravel()[0]
        return x.ravel() if vec else x
    n = A.shape[0]
    if A.shape[0] != A.shape[1]:
        x = _lssolve(A.T if trans else A, B)
        return x.ravel() if vec else x
    if B.shape[0] != n:
        raise ValueError("operator \\: nonconformant arguments")
    lap = _LIBS[1]
    nrhs = B.shape[1]
    if n and nrhs:                                      # the steps below in one compiled call (_ckernels/octave_la.c, pydyn_oct_solve)
        X = _f(B)
        rcs = _ckernel.oct_solve(lap, A, trans, typ, X)
        if rcs is not None:
            for rc in rcs:
                _warn_singular(rc)
            return X.ravel() if vec else X
    t = typ or matrix_type(A)
    if t in ("upper", "lower"):
        uplo = "U" if t == "upper" else "L"
        Af = np.asarray(A, float, order="F")
        X = _f(B)
        info = _c_int(0)
        lap.dtrtrs_(_ch(uplo), _ch("T" if trans else "N"), _ch("N"), _i(n), _i(nrhs), _ptr(Af), _i(max(1, n)), _ptr(X),
                    _i(max(1, n)), ctypes.byref(info), _ONE, _ONE, _ONE)
        rc = _trcon(Af, uplo)
        if rc + 1.0 == 1.0 or np.isnan(rc):
            _warn_singular(rc)
        return X.ravel() if vec else X
    anorm = norm1(A)
    if t == "hermitian":
        L, info = _potrf_lower(A)
        rc = _pocon_lower(L, anorm) if info == 0 else 0.0
        if info == 0 and (rc + 1.0 == 1.0 or np.isnan(rc)):
            # Matrix::fsolve: a Cholesky factor whose condition estimate is negligible marks the matrix as unsymmetric and the
            # solve goes on with LU (checked against Octave 8.4 on newrat's near-singular outer-product Hessian of algoH1)
            _warn_singular(rc)
            info = -2
        if info == 0:
            X = _f(B)
            inf2 = _c_int(0)
            lap.dpotrs_(_ch("L"), _i(n), _i(nrhs), _ptr(L), _i(max(1, n)), _ptr(X), _i(max(1, n)), ctypes.byref(inf2), _ONE)
            return X.ravel() if vec else X
    LU, ipiv, info = _getrf(A)
    if info != 0:
        _warn_singular()
        x = _lssolve(A.T if trans else A, B)
        return x.ravel() if vec else x
    rc = _gecon(LU, anorm)
    if rc + 1.0 == 1.0 or np.isnan(rc):
        _warn_singular(rc)
    X = _f(B)
    inf2 = _c_int(0)
    lap.dgetrs_(_ch("T" if trans else "N"), _i(n), _i(nrhs), _ptr(LU), _i(max(1, n)), _iptr(ipiv), _ptr(X), _i(max(1, n)),
                ctypes.byref(inf2), _ONE)
    return X.ravel() if vec else X


def chol(A):
    """``[R, p] = chol (A)`` of a real symmetric matrix (``dpotrf`` 'U' on the upper triangle, as Octave's ``chol``):
    ``(R, p)`` with ``p = 0`` on success (``R`` then upper triangular), else LAPACK's ``info``.  Without the reference libraries
    (macOS, Windows, a Linux machine without them) the same routine of scipy's LAPACK."""
    A = np.asarray(A, float)
    n = A.shape[0]
    if not available():
        import scipy.linalg.lapack as _sl
        if n == 0:
            return np.zeros((0, 0)), 0
        R, p = _sl.dpotrf(np.triu(A), lower=0, clean=0)
        return (np.array(np.triu(R[:p - 1, :p - 1])), p) if p > 0 else (np.triu(R), 0)
    lap = _LIBS[1]
    R = np.array(np.triu(A), order="F")
    info = _c_int(0)
    lap.dpotrf_(_ch("U"), _i(n), _ptr(R), _i(max(1, n)), ctypes.byref(info), _ONE)
    p = info.value
    if p:
        k = p - 1
        return np.array(np.triu(R[:k, :k])), p
    return np.triu(R), 0


def _inv_nonfinite(A):
    """``Matrix::inverse`` of liboctave on a square matrix with NaN or Inf entries or of order above 64 (``force`` and ``calc_cond`` true, as ``inv`` calls it):
    the matrix type probe; ``dtrtri`` + ``dtrcon`` for a triangular matrix; the upper Cholesky factor, ``dpocon``, ``dpotri`` for a
    hermitian one (LU where the factorisation fails); ``dgetrf``, ``dgecon`` (not asked when ``dgetrf`` reports a zero pivot: rcond 0),
    ``dgetri`` otherwise; an Inf matrix where rcond is exactly 0 (NaN is not 0)."""
    lap = _LIBS[1]
    n = A.shape[0]
    typ = matrix_type(A)
    rc = 0.0
    X = None
    info = _c_int(0)
    with np.errstate(all="ignore"):
        if typ in ("upper", "lower"):
            uplo = "U" if typ == "upper" else "L"
            X = _f(np.triu(A) if typ == "upper" else np.tril(A))
            lap.dtrtri_(_ch(uplo), _ch("N"), _i(n), _ptr(X), _i(max(1, n)), ctypes.byref(info), _ONE, _ONE)
            rc = _trcon(X, uplo) if info.value == 0 else 0.0           # (tinverse: dtrcon of the inverse)
        else:
            if typ == "hermitian":
                R, p = chol(A)
                if p == 0:
                    X = _f(R)
                    lap.dpotri_(_ch("U"), _i(n), _ptr(X), _i(max(1, n)), ctypes.byref(info), _ONE)
                    X = np.triu(X)
                    X = X + np.triu(X, 1).T
                    Rf = _f(R)
                    w = np.zeros(3 * n)
                    iw = np.zeros(n, dtype=np.int32)
                    i2 = _c_int(0)
                    r = _c_double(0.0)
                    lap.dpocon_(_ch("U"), _i(n), _ptr(Rf), _i(max(1, n)), _d(norm1(A)), ctypes.byref(r), _ptr(w), _iptr(iw),
                                ctypes.byref(i2), _ONE)
                    rc = r.value
            if X is None:
                anorm = norm1(A)
                LU, ipiv, inf = _getrf(A)
                if inf == 0:
                    rc = float("nan") if np.isnan(anorm) else _gecon(LU, anorm)
                X = LU
                wq = np.zeros(1)
                lap.dgetri_(_i(n), _ptr(X), _i(max(1, n)), _iptr(ipiv), _ptr(wq), _i(-1), ctypes.byref(info))
                lwork = max(int(wq[0]), 4 * n)
                work = np.zeros(lwork)
                lap.dgetri_(_i(n), _ptr(X), _i(max(1, n)), _iptr(ipiv), _ptr(work), _i(lwork), ctypes.byref(info))
    if typ not in ("upper", "lower") and rc == 0.0:        # (tinverse's result is returned whatever its rcond: no Inf matrix)
        return np.full(A.shape, np.inf), rc
    return np.array(X), rc


def inv(A, warn=True):
    """Octave's ``inv (A)`` (matrix-type probe; ``dtrtri`` for a triangular matrix, the upper Cholesky factor and
    ``dpotri`` for a symmetric one with positive diagonal, ``dgetrf``/``dgetri`` otherwise: :mod:`pydyn.octave_la`, ports
    of those routines in their operation order; the matrices with NaN or Inf entries or of order above 64 through LAPACK itself,
    ``Matrix::inverse``).  A singular matrix gives a matrix of Inf, as Octave, and the warning ``matrix singular to machine
    precision`` (with ``rcond = ...`` where it is neither 0 nor ... as ``warn_singular_matrix``; NaN rcond too)."""
    from . import octave_la as _ola
    A = np.asarray(A, float)
    if A.size == 1:
        with np.errstate(all="ignore"):
            return np.array([[1.0 / A.ravel()[0]]]) if A.ndim == 2 else 1.0 / A          # (inv (0) = Inf, inv (Inf) = 0)
    # above order 64 LAPACK's blocked algorithms, which octave_la has not; it has no lower triangular matrices either (dtrtri 'L')
    if A.shape[0] > 64 or not np.all(np.isfinite(A)) or (A[0, -1] == 0 and matrix_type(A) == "lower"):
        iA, rc = _inv_nonfinite(A)
    else:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rc, _, iA = _ola.inv_det_rcond(A, True)
        if iA is None:
            iA = np.full(A.shape, np.inf)
    if warn and (rc + 1.0 == 1.0 or np.isnan(rc)):
        _warn_singular(None if rc == 0 else rc)
    return iA


def tgamma(x):
    """Octave's ``gamma`` of a real scalar (the C library's ``tgamma``)."""
    lgamma(1.0)                                    # loads the library
    if _LIBM:
        _LIBM.tgamma.restype = _c_double
        _LIBM.tgamma.argtypes = [_c_double]
        return float(_LIBM.tgamma(float(x)))
    return math.gamma(float(x))


def rcond(A, typ=None):
    """Octave's ``rcond (A)`` (lower Cholesky for a symmetric matrix with positive diagonal, else LU; dtrcon for a triangular
    one).  0 for an exactly singular matrix."""
    A = np.asarray(A, float)
    if A.size == 1:
        v = float(A.ravel()[0])
        return 0.0 if v == 0 else (1.0 if np.isfinite(v) else 0.0)
    if A.size and A.shape[0] == A.shape[1]:
        rc = _ckernel.oct_solve(_LIBS[1], A, False, typ)
        if rc is not None:
            return rc[0]
    t = typ or matrix_type(A)
    if t in ("upper", "lower"):
        return _trcon(A, "U" if t == "upper" else "L")
    anorm = norm1(A)
    if t == "hermitian":
        L, info = _potrf_lower(A)
        if info == 0:
            return _pocon_lower(L, anorm)
    LU, ipiv, info = _getrf(A)
    if info != 0:
        return 0.0
    return _gecon(LU, anorm)


_QR_LWORK: dict = {}


def qr_q(A):
    """``[Q, ~] = qr (A)`` (full ``Q``) of a real matrix: ``dgeqrf`` and ``dorgqr`` with Octave's workspace queries."""
    lap = _LIBS[1]
    A = np.asarray(A, float)
    m, n = A.shape
    af = np.zeros((m, max(m, n)), order="F")
    af[:, :n] = A
    if m > n:
        af = af[:, :m].copy(order="F")
    else:
        af = af[:, :n].copy(order="F")
    minmn = min(m, n)
    tau = np.zeros(max(1, minmn))
    info = _c_int(0)
    if m > 0:
        lwork = _QR_LWORK.get(("geqrf", m, n))
        if lwork is None:                                 # the workspace query depends on the dimensions only
            wq = np.zeros(1)
            lap.dgeqrf_(_i(m), _i(n), _ptr(af), _i(m), _ptr(tau), _ptr(wq), _i(-1), ctypes.byref(info))
            lwork = _QR_LWORK[("geqrf", m, n)] = max(1, int(wq[0]))
        work = np.zeros(lwork)
        lap.dgeqrf_(_i(m), _i(n), _ptr(af), _i(m), _ptr(tau), _ptr(work), _i(lwork), ctypes.byref(info))
    if m >= n:
        q = af                                           # m x m
    else:
        q = np.array(af[:, :m], order="F")
    k = q.shape[1]
    if m > 0:
        lwork = _QR_LWORK.get(("orgqr", m, k, minmn))
        if lwork is None:
            wq = np.zeros(1)
            lap.dorgqr_(_i(m), _i(k), _i(minmn), _ptr(q), _i(m), _ptr(tau), _ptr(wq), _i(-1), ctypes.byref(info))
            lwork = _QR_LWORK[("orgqr", m, k, minmn)] = max(1, int(wq[0]))
        work = np.zeros(lwork)
        lap.dorgqr_(_i(m), _i(k), _i(minmn), _ptr(q), _i(m), _ptr(tau), _ptr(work), _i(lwork), ctypes.byref(info))
    return q


def qrp(A):
    """``[Q, R, E] = qr (A)`` of a real matrix (``qrp<Matrix>`` of liboctave): ``dgeqp3`` from a zero pivot vector, then ``R`` and
    ``dorgqr`` as :func:`qr_q`, with Octave's workspace queries.  Returns ``(Q, R, p)``: ``p`` the 0-based column order (``A(:, p) =
    Q * R``; ``E`` is the permutation matrix with ``E(p(j), j) = 1``)."""
    lap = _LIBS[1]
    A = np.asarray(A, float)
    m, n = A.shape
    minmn = min(m, n)
    af = np.zeros((m, max(m, n)), order="F")          # (afact.resize (m, m) when m > n)
    af[:, :n] = A
    tau = np.zeros(max(1, minmn))
    jpvt = np.zeros(max(1, n), dtype=np.int32)
    info = _c_int(0)
    if m > 0:
        wq = np.zeros(1)
        lap.dgeqp3_(_i(m), _i(n), _ptr(af), _i(m), _iptr(jpvt), _ptr(tau), _ptr(wq), _i(-1), ctypes.byref(info))
        lwork = max(1, int(wq[0]))
        work = np.zeros(lwork)
        lap.dgeqp3_(_i(m), _i(n), _ptr(af), _i(m), _iptr(jpvt), _ptr(tau), _ptr(work), _i(lwork), ctypes.byref(info))
        perm = jpvt[:n].astype(int) - 1
    else:
        perm = np.arange(n)
    R = np.triu(af[:, :n])
    q = np.array(af[:, :m], order="F")
    if m > 0:
        wq = np.zeros(1)
        lap.dorgqr_(_i(m), _i(m), _i(minmn), _ptr(q), _i(m), _ptr(tau), _ptr(wq), _i(-1), ctypes.byref(info))
        lwork = max(1, int(wq[0]))
        work = np.zeros(lwork)
        lap.dorgqr_(_i(m), _i(m), _i(minmn), _ptr(q), _i(m), _ptr(tau), _ptr(work), _i(lwork), ctypes.byref(info))
    return np.array(q), np.array(R), perm


def eig(A, vectors=False):
    """Octave's ``eig (A)`` / ``[V, D] = eig (A)`` of a real square matrix (``EIG::init``): ``dsyev`` ('U') for an exactly
    symmetric matrix, else ``dgeevx`` with balancing ('B'), right eigenvectors when asked, no condition numbers, after a
    workspace query.  Returns the eigenvalues (real for the symmetric case, complex otherwise) and, with ``vectors``, ``V``
    (complex conjugate pairs of eigenvectors formed from LAPACK's real and imaginary columns)."""
    lap = _LIBS[1]
    A = np.asarray(A, float)
    n = A.shape[0]
    if not np.all(np.isfinite(A)):
        raise ValueError("EIG: matrix contains Inf or NaN values")
    info = _c_int(0)
    if n == 0:
        return (np.zeros(0), np.zeros((0, 0))) if vectors else np.zeros(0)
    if np.array_equal(A, A.T):
        a = _f(A)
        w = np.zeros(n)
        job = "V" if vectors else "N"
        wq = np.zeros(1)
        lap.dsyev_(_ch(job), _ch("U"), _i(n), _ptr(a), _i(n), _ptr(w), _ptr(wq), _i(-1), ctypes.byref(info), _ONE, _ONE)
        lwork = max(1, int(wq[0]))
        work = np.zeros(lwork)
        lap.dsyev_(_ch(job), _ch("U"), _i(n), _ptr(a), _i(n), _ptr(w), _ptr(work), _i(lwork), ctypes.byref(info), _ONE, _ONE)
        return (w, np.array(a)) if vectors else w
    a = _f(A)
    wr, wi = np.zeros(n), np.zeros(n)
    nv = n if vectors else 1
    vr = np.zeros((nv, nv), order="F")
    vl = np.zeros((1, 1), order="F")
    ilo, ihi = _c_int(0), _c_int(0)
    scale = np.zeros(n)
    abnrm = _c_double(0.0)
    rconde, rcondv = np.zeros(n), np.zeros(n)
    iwork = np.zeros(max(1, 2 * n - 2), dtype=np.int32)
    jobvr = "V" if vectors else "N"

    def call(work, lwork):
        lap.dgeevx_(_ch("B"), _ch("N"), _ch(jobvr), _ch("N"), _i(n), _ptr(a), _i(n), _ptr(wr), _ptr(wi), _ptr(vl), _i(1),
                    _ptr(vr), _i(nv), ctypes.byref(ilo), ctypes.byref(ihi), _ptr(scale), ctypes.byref(abnrm), _ptr(rconde),
                    _ptr(rcondv), _ptr(work), _i(lwork), _iptr(iwork), ctypes.byref(info), _ONE, _ONE, _ONE, _ONE)
    wq = np.zeros(1)
    call(wq, -1)
    lwork = max(1, int(wq[0]))
    call(np.zeros(lwork), lwork)
    if info.value != 0:
        raise ValueError(f"eig: dgeevx failed (info = {info.value})")
    lam = wr + 1j * wi
    if not vectors:
        return lam
    V = np.zeros((n, n), complex)
    j = 0
    while j < n:
        if wi[j] == 0.0:
            V[:, j] = vr[:, j]
            j += 1
        else:
            V[:, j] = vr[:, j] + 1j * vr[:, j + 1]
            V[:, j + 1] = vr[:, j] - 1j * vr[:, j + 1]
            j += 2
    return lam, V


def svd_values(A):
    """``svd (A)`` (singular values only) as Octave computes them: ``dgesvd`` with jobu = jobvt = 'N' and the workspace of
    its query."""
    lap = _LIBS[1]
    a = _f(A)
    m, n = a.shape
    k = min(m, n)
    s = np.zeros(max(1, k))
    if k == 0:
        return np.zeros(0)
    u = np.zeros(1)
    vt = np.zeros(1)
    info = _c_int(0)
    wq = np.zeros(1)
    lap.dgesvd_(_ch("N"), _ch("N"), _i(m), _i(n), _ptr(a), _i(max(1, m)), _ptr(s), _ptr(u), _i(1), _ptr(vt), _i(1),
                _ptr(wq), _i(-1), ctypes.byref(info), _ONE, _ONE)
    lwork = max(1, int(wq[0]))
    work = np.zeros(lwork)
    lap.dgesvd_(_ch("N"), _ch("N"), _i(m), _i(n), _ptr(a), _i(max(1, m)), _ptr(s), _ptr(u), _i(1), _ptr(vt), _i(1),
                _ptr(work), _i(lwork), ctypes.byref(info), _ONE, _ONE)
    if info.value != 0:
        raise np.linalg.LinAlgError(f"svd: dgesvd failed (info {info.value})")
    return s[:k].copy()


def svd_full(A):
    """``[U, S, V] = svd (A)`` of Octave (full ``U`` and ``V``): ``dgesvd`` with jobu = jobvt = 'A' and the workspace of its query.
    Returns ``(U, s, Vt)`` with ``s`` the vector of singular values and ``Vt = V'``."""
    lap = _LIBS[1]
    a = _f(A)
    m, n = a.shape
    k = min(m, n)
    s = np.zeros(max(1, k))
    u = np.zeros((m, m), order="F")
    vt = np.zeros((n, n), order="F")
    info = _c_int(0)
    wq = np.zeros(1)
    lap.dgesvd_(_ch("A"), _ch("A"), _i(m), _i(n), _ptr(a), _i(max(1, m)), _ptr(s), _ptr(u), _i(max(1, m)), _ptr(vt), _i(max(1, n)),
                _ptr(wq), _i(-1), ctypes.byref(info), _ONE, _ONE)
    lwork = max(1, int(wq[0]))
    work = np.zeros(lwork)
    lap.dgesvd_(_ch("A"), _ch("A"), _i(m), _i(n), _ptr(a), _i(max(1, m)), _ptr(s), _ptr(u), _i(max(1, m)), _ptr(vt), _i(max(1, n)),
                _ptr(work), _i(lwork), ctypes.byref(info), _ONE, _ONE)
    if info.value != 0:
        raise np.linalg.LinAlgError(f"svd: dgesvd failed (info {info.value})")
    return np.array(u), s[:k].copy(), np.array(vt)


def svd_econ(A):
    """``[U, S, V] = svd (A, "econ")`` of Octave: ``dgesvd`` with jobu = jobvt = 'S'.  Returns ``(U, s, Vt)`` (``U`` m x k, ``Vt`` k x n)."""
    lap = _LIBS[1]
    a = _f(A)
    m, n = a.shape
    k = min(m, n)
    s = np.zeros(max(1, k))
    u = np.zeros((m, k), order="F")
    vt = np.zeros((k, n), order="F")
    info = _c_int(0)
    wq = np.zeros(1)
    args = (_i(m), _i(n), _ptr(a), _i(max(1, m)), _ptr(s), _ptr(u), _i(max(1, m)), _ptr(vt), _i(max(1, k)))
    lap.dgesvd_(_ch("S"), _ch("S"), *args, _ptr(wq), _i(-1), ctypes.byref(info), _ONE, _ONE)
    lwork = max(1, int(wq[0]))
    work = np.zeros(lwork)
    lap.dgesvd_(_ch("S"), _ch("S"), *args, _ptr(work), _i(lwork), ctypes.byref(info), _ONE, _ONE)
    if info.value != 0:
        raise np.linalg.LinAlgError(f"svd: dgesvd failed (info {info.value})")
    return np.array(u), s[:k].copy(), np.array(vt)


def pinv(A, tol=0.0):
    """Octave 8.4's ``pinv (A)`` (``Matrix::pseudo_inverse``): the economy SVD, ``tol = max (rows, cols) * sigma(1) * eps``
    (``DBL_MIN`` if that is 0), singular values below it dropped, and ``Vr * inv (D) * Ur'`` (column scaling, then ``dgemm``)."""
    A = np.asarray(A, float)
    nr, nc = A.shape
    if A.size == 0:
        return np.zeros((nc, nr))
    U, sigma, Vt = svd_econ(A)
    if tol <= 0.0:
        tol = max(nr, nc) * sigma[0] * np.finfo(float).eps
        if tol == 0:
            tol = np.finfo(float).tiny
    r = sigma.size - 1
    while r >= 0 and sigma[r] < tol:
        r -= 1
    if r < 0:
        return np.zeros((nc, nr))
    Vr = Vt[:r + 1, :].T * (1.0 / sigma[:r + 1])
    return mtimes(np.asfortranarray(Vr), np.asfortranarray(U[:, :r + 1].T))


def rank(A, tol):
    """Octave's ``rank (A, tol)``: the number of singular values above ``tol``."""
    A = np.asarray(A, float)
    if A.size == 0:
        return 0
    return int(np.count_nonzero(svd_values(A) > tol))


def schur(A):
    """``[U, S] = schur (A)`` of a real square matrix (``dgeesx``, jobvs 'V', no ordering, ``lwork = 8 n``)."""
    lap = _LIBS[1]
    S = _f(A)
    n = S.shape[0]
    U = np.zeros((n, n), order="F")
    wr, wi = np.zeros(n), np.zeros(n)
    lwork = max(1, 8 * n)
    work = np.zeros(lwork)
    iwork = np.zeros(1, dtype=np.int32)
    bwork = np.zeros(max(1, n), dtype=np.int32)
    sdim, info = _c_int(0), _c_int(0)
    rce, rcv = _c_double(0.0), _c_double(0.0)
    lap.dgeesx_(_ch("V"), _ch("N"), None, _ch("N"), _i(n), _ptr(S), _i(max(1, n)), ctypes.byref(sdim), _ptr(wr), _ptr(wi),
                _ptr(U), _i(max(1, n)), ctypes.byref(rce), ctypes.byref(rcv), _ptr(work), _i(lwork), _iptr(iwork), _i(1),
                _iptr(bwork), ctypes.byref(info), _ONE, _ONE, _ONE)
    if info.value != 0:
        raise np.linalg.LinAlgError(f"schur: dgeesx failed (info {info.value})")
    return U, S


def sqrtm(A):
    """Octave's ``sqrtm (A)`` of a real square matrix (sqrtm.cc): in real arithmetic for a triangular matrix with a non-negative diagonal,
    else by the complex Schur form (``zgeesx``), the imaginary part dropped where it is rounding."""
    A = np.asarray(A, float)
    n = A.shape[0]
    kind = matrix_type(A)
    if kind in ("upper", "lower") and not (np.diag(A) < 0).any():
        T = np.array(A.T if kind == "lower" else A, complex)
        _sqrtm_utri(T)
        return (T.T if kind == "lower" else T).real.copy()
    T = np.array(A, complex, order="F")
    U = np.zeros((n, n), complex, order="F")
    w, work = np.zeros(n, complex), np.zeros(max(1, 8 * n), complex)
    rwork, bwork = np.zeros(max(1, n)), np.zeros(max(1, n), dtype=np.int32)
    sdim, info = _c_int(0), _c_int(0)
    rce, rcv = _c_double(0.0), _c_double(0.0)
    addr = lambda z: z.ctypes.data_as(ctypes.c_void_p)                                               # noqa: E731
    _LIBS[1].zgeesx_(_ch("V"), _ch("N"), None, _ch("N"), _i(n), addr(T), _i(max(1, n)), ctypes.byref(sdim), addr(w), addr(U), _i(max(1, n)),
                     ctypes.byref(rce), ctypes.byref(rcv), addr(work), _i(len(work)), addr(rwork), addr(bwork), ctypes.byref(info),
                     _ONE, _ONE, _ONE)
    if info.value != 0:
        raise np.linalg.LinAlgError(f"sqrtm: zgeesx failed (info {info.value})")
    _sqrtm_utri(T)
    X = _zgemm(_zgemm(U, T), np.conj(U.T))
    cutoff = 10 * n * np.finfo(float).eps * norm1(A)
    return X.real.copy() if np.abs(X.imag).sum(axis=0).max(initial=0.0) <= cutoff else X


def _sqrtm_utri(T):
    """``sqrtm_utri_inplace``: the square root of an upper triangular matrix, in place."""
    for j in range(T.shape[0]):
        if T[j, j] != 0:
            T[j, j] = np.sqrt(T[j, j])
        for i in range(j - 1, -1, -1):
            if T[i, j] != 0:
                d = T[i, i] + T[j, j]
                q, z = d.real * d.real + d.imag * d.imag, T[i, j]
                T[i, j] = complex((z.real * d.real + z.imag * d.imag) / q, (z.imag * d.real - z.real * d.imag) / q)
            for k in range(i):
                a, b = T[k, i], T[i, j]
                T[k, j] -= complex(a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real)


def _zgemm(A, B):
    """The complex product as reference ``zgemm`` adds it up, on real and imaginary parts (numpy's product may use fused operations)."""
    ar, ai, br, bi = A.real, A.imag, B.real, B.imag
    cr, ci = np.zeros((A.shape[0], B.shape[1])), np.zeros((A.shape[0], B.shape[1]))
    for l in range(A.shape[1]):
        cr = cr + (ar[:, l:l + 1] * br[l] - ai[:, l:l + 1] * bi[l])
        ci = ci + (ar[:, l:l + 1] * bi[l] + ai[:, l:l + 1] * br[l])
    return cr + 1j * ci


def zgemm(A, B, ta="N", tb="N"):
    """The product of two complex matrices by the reference ``zgemm`` (``ta``/``tb``: 'N', 'T' or 'C')."""
    blas = _LIBS[0]
    A = np.array(A, dtype=complex, order="F", ndmin=2)
    B = np.array(B, dtype=complex, order="F", ndmin=2)
    m, k = A.shape if ta == "N" else A.shape[::-1]
    k2, n = B.shape if tb == "N" else B.shape[::-1]
    if k != k2:
        raise ValueError(f"operator *: nonconformant arguments (op1 is {m}x{k}, op2 is {k2}x{n})")
    C = np.zeros((m, n), dtype=complex, order="F")
    if m and n and k:
        one, zero = np.ones(1, complex), np.zeros(1, complex)
        blas.zgemm_(_ch(ta), _ch(tb), _i(m), _i(n), _i(k), _ptr(one), _ptr(A), _i(A.shape[0]), _ptr(B), _i(B.shape[0]), _ptr(zero),
                    _ptr(C), _i(m), _ONE, _ONE)
    return C


def zinv(A):
    """Octave's ``inv (A)`` of a complex square matrix (``ComplexMatrix::inverse``): ``1 / a`` for a scalar, ``ztrtri`` for a triangular
    matrix, ``zgetrf`` and ``zgetri`` otherwise (Inf where the factorisation meets a zero pivot).  A hermitian matrix with positive
    diagonal, for which Octave takes ``zpotrf``, goes the LU way here."""
    lap = _LIBS[1]
    X = np.array(A, dtype=complex, order="F", ndmin=2)
    n = X.shape[0]
    if n == 0:
        return X
    if n == 1:
        z = X[0, 0]
        return np.array([[np.inf + 0j if z == 0 else _cdiv(1.0, 0.0, z.real, z.imag)]])
    info = _c_int(0)
    d = X.diagonal()
    upper, lower = not np.tril(X, -1).any(), not np.triu(X, 1).any()
    if (d != 0).all() and (upper or lower):
        lap.ztrtri_(_ch("U" if upper else "L"), _ch("N"), _i(n), _ptr(X), _i(n), ctypes.byref(info), _ONE, _ONE)
        return np.array(X)
    ipiv = np.zeros(n, dtype=np.int32)
    lap.zgetrf_(_i(n), _i(n), _ptr(X), _i(n), _iptr(ipiv), ctypes.byref(info))
    if info.value:
        return np.full((n, n), np.inf + 0j)
    wq = np.zeros(1, complex)
    lap.zgetri_(_i(n), _ptr(X), _i(n), _iptr(ipiv), _ptr(wq), _i(-1), ctypes.byref(info))
    lwork = max(int(wq[0].real), 2 * n)
    work = np.zeros(lwork, complex)
    lap.zgetri_(_i(n), _ptr(X), _i(n), _iptr(ipiv), _ptr(work), _i(lwork), ctypes.byref(info))
    return np.array(X)


def qz_complex(A, B):
    """``[AA, BB, Q, Z] = qz (complex (A), complex (B))`` of Octave 8.4 (qz.cc: ``zggbal`` 'P', the QR factorisation of ``B``, ``zgghrd``,
    ``zhgeqz``, ``zggbak``): ``AA = Q * A * Z`` and ``BB = Q * B * Z`` upper triangular, eigenvalues not reordered."""
    lap = _LIBS[1]
    a = np.array(A, dtype=complex, order="F", ndmin=2)
    b = np.array(B, dtype=complex, order="F", ndmin=2)
    n = a.shape[0]
    if n == 0:
        return a, b, a.copy(), b.copy()
    ilo, ihi, info = _c_int(0), _c_int(0), _c_int(0)
    lo, hi, inf = ctypes.byref(ilo), ctypes.byref(ihi), ctypes.byref(info)
    ls, rs, rwork, nn = np.zeros(n), np.zeros(n), np.zeros(6 * n), _i(n)          # (named: a pointer does not keep its array alive)
    lap.zggbal_(_ch("P"), nn, _ptr(a), nn, _ptr(b), nn, lo, hi, _ptr(ls), _ptr(rs), _ptr(rwork), inf, _ONE)
    tau, wq = np.zeros(n, complex), np.zeros(1, complex)
    f = b.copy(order="F")
    lap.zgeqrf_(nn, nn, _ptr(f), nn, _ptr(tau), _ptr(wq), _i(-1), inf)
    work = np.zeros(max(1, int(wq[0].real)), complex)
    lap.zgeqrf_(nn, nn, _ptr(f), nn, _ptr(tau), _ptr(work), _i(work.size), inf)
    b = np.asfortranarray(np.triu(f))
    lap.zungqr_(nn, nn, nn, _ptr(f), nn, _ptr(tau), _ptr(wq), _i(-1), inf)
    work = np.zeros(max(1, int(wq[0].real)), complex)
    lap.zungqr_(nn, nn, nn, _ptr(f), nn, _ptr(tau), _ptr(work), _i(work.size), inf)
    a = np.asfortranarray(zgemm(np.asfortranarray(f.conj().T), a))
    Q = np.asfortranarray(zgemm(np.eye(n, dtype=complex), f))
    Z = np.eye(n, dtype=complex, order="F")
    lap.zgghrd_(_ch("V"), _ch("V"), nn, lo, hi, _ptr(a), nn, _ptr(b), nn, _ptr(Q), nn, _ptr(Z), nn, inf, _ONE, _ONE)
    al, be, work = np.zeros(n, complex), np.zeros(n, complex), np.zeros(n, complex)
    lap.zhgeqz_(_ch("S"), _ch("V"), _ch("V"), nn, lo, hi, _ptr(a), nn, _ptr(b), nn, _ptr(al), _ptr(be), _ptr(Q), nn, _ptr(Z), nn,
                _ptr(work), nn, _ptr(rwork), inf, _ONE, _ONE, _ONE)
    lap.zggbak_(_ch("P"), _ch("L"), nn, lo, hi, _ptr(ls), _ptr(rs), nn, _ptr(Q), nn, inf, _ONE, _ONE)
    lap.zggbak_(_ch("P"), _ch("R"), nn, lo, hi, _ptr(ls), _ptr(rs), nn, _ptr(Z), nn, inf, _ONE, _ONE)
    return np.array(a), np.array(b), np.array(Q.conj().T), np.array(Z)


def ordschur(U, S, select):
    """``[UR, SR] = ordschur (U, S, select)`` (``dtrsen`` with job 'N', compq 'V')."""
    lap = _LIBS[1]
    U = _f(U)
    S = _f(S)
    n = S.shape[0]
    sel = np.ascontiguousarray(np.asarray(select, bool).ravel().astype(np.int32))
    wr, wi = np.zeros(n), np.zeros(n)
    work = np.zeros(max(1, n))
    iwork = np.zeros(max(1, n), dtype=np.int32)
    m, info = _c_int(0), _c_int(0)
    s_, sep = _c_double(0.0), _c_double(0.0)
    lap.dtrsen_(_ch("N"), _ch("V"), _iptr(sel), _i(n), _ptr(S), _i(max(1, n)), _ptr(U), _i(max(1, n)), _ptr(wr), _ptr(wi),
                ctypes.byref(m), ctypes.byref(s_), ctypes.byref(sep), _ptr(work), _i(max(1, n)), _iptr(iwork),
                _i(max(1, n)), ctypes.byref(info), _ONE, _ONE)
    if info.value != 0:
        raise np.linalg.LinAlgError(f"ordschur: dtrsen failed (info {info.value})")
    return U, S


def _cdiv(a, b, c, d):
    """``(a + ib) / (c + id)`` as libgcc's ``__divdc3`` (Smith's algorithm; the rescaling branches for extreme magnitudes
    are not reproduced), the complex division of Octave's C++ code."""
    if abs(c) < abs(d):
        ratio = c / d
        denom = (c * ratio) + d
        return complex(((a * ratio) + b) / denom, ((b * ratio) - a) / denom)
    ratio = d / c
    denom = (d * ratio) + c
    return complex(((b * ratio) + a) / denom, (b - (a * ratio)) / denom)


def ordeig(A):
    """Octave 8.4's ``ordeig (A)`` of a real quasi-triangular matrix (B = I), as the m-file computes it (``sqrt`` of a
    negative number is ``0 + i sqrt(-x)``; complex divisions as the C++ library's)."""
    A = np.asarray(A, float)
    n = A.shape[0]
    lam = np.zeros(n, dtype=complex)
    i = 0
    while i < n:
        if i == n - 1 or A[i + 1, i] == 0:
            lam[i] = A[i, i] / 1.0
        else:
            a = 1.0 * 1.0
            b = -(A[i, i] * 1.0 + A[i + 1, i + 1] * 1.0)
            c = A[i, i] * A[i + 1, i + 1] - (A[i, i + 1] - 0.0) * (A[i + 1, i] - 0.0)
            disc = math.pow(b, 2) - 4 * a * c
            if disc < 0:
                sq = (0.0, math.sqrt(-disc))
            else:
                sq = (math.sqrt(disc), 0.0)
            if b > 0:
                den = (-b - sq[0], -sq[1])
                lam[i] = _cdiv(2 * c, 0.0, den[0], den[1]) if den[1] != 0 else 2 * c / den[0]
                i += 1
                lam[i] = complex(den[0] / 2 / a, den[1] / 2 / a)
            else:
                num = (-b + sq[0], sq[1])
                lam[i] = complex(num[0] / 2 / a, num[1] / 2 / a)
                i += 1
                lam[i] = _cdiv(2 * c, 0.0, num[0], num[1]) if num[1] != 0 else 2 * c / num[0]
        i += 1
    return lam


_SELCTG = ctypes.CFUNCTYPE(_c_int, _dp, _dp, _dp)
_SELCB: dict = {}


def mjdgges(E, D, qz_criterium=1 + 1e-6, zhreshold=1e-6):
    """Dynare's ``[ss, tt, w, sdim, eigval, info] = mjdgges (E, D, qz_criterium, qz_zero_threshold)``."""
    lap = _LIBS[1]
    S = _f(E)
    T = _f(D)
    n = S.shape[0]
    crit = float(qz_criterium)
    cb = _SELCB.get(crit)
    if cb is None:                            # the selection function depends on the criterium only: one callback per value
        def sel(ar, ai, b):
            r, i, bb = ar[0], ai[0], b[0]
            return int(r * r + i * i < (crit * crit) * (bb * bb))
        cb = _SELCTG(sel)
        if len(_SELCB) < 16:
            _SELCB[crit] = cb
    ar, ai, be = np.zeros(n), np.zeros(n), np.zeros(n)
    vsl = np.zeros((1, 1), order="F")
    Z = np.zeros((n, n), order="F")
    lwork = 16 * n + 16
    work = np.zeros(lwork)
    bwork = np.zeros(max(1, n), dtype=np.int32)
    sdim, info = _c_int(0), _c_int(0)
    lap.dgges_(_ch("N"), _ch("V"), _ch("S"), cb, _i(n), _ptr(S), _i(max(1, n)), _ptr(T), _i(max(1, n)), ctypes.byref(sdim),
               _ptr(ar), _ptr(ai), _ptr(be), _ptr(vsl), _i(max(1, n)), _ptr(Z), _i(max(1, n)), _ptr(work), _i(lwork),
               _iptr(bwork), ctypes.byref(info), _ONE, _ONE, _ONE)
    # mjdgges.f08: gev = cmplx(alpha_r, alpha_i)/beta, a complex divided by a real, which gfortran divides component by component
    # (numpy's complex / real division multiplies by a reciprocal instead and differs in the last bit)
    with np.errstate(divide="ignore", invalid="ignore"):
        gre = ar / be
        gim = np.where((ai == 0) & (be == 0), 0.0, ai / be)
    gev = gre + 1j * 0.0
    gev.imag = gim
    inf = info.value
    if inf == 0 and np.any((np.abs(ar) <= zhreshold) & (np.abs(be) <= zhreshold)):
        inf = -30
    return S, T, Z, int(sdim.value), gev, inf


# ------------------------------------------------------------------------------------------------- sparse ``\``
SPARSE_BANDDEN = 0.5               # sparse_params: bandden


def sparse_type(A):
    """The class Octave's ``MatrixType`` gives a square sparse matrix (``matrix_type (S)``): ``diagonal``, ``upper``, ``lower``,
    ``tridiagonal``, ``banded``, ``tridiagonal positive definite``, ``banded positive definite``, or ``full`` (anything else: a
    singular pattern, a scattered one, a dense symmetric one: UMFPACK or CHOLMOD in Octave).  Returns ``(type, kl, ku)``."""
    from scipy import sparse as _sp
    A = _sp.csc_matrix(A)
    A.eliminate_zeros()
    A.sort_indices()
    n = A.shape[0]
    nnz = A.nnz
    ip, ix = A.indptr, A.indices
    cols = np.repeat(np.arange(n), np.diff(ip))
    on = ix == cols
    if nnz == n and on.all():
        return "diagonal", 0, 0
    has = np.zeros(n, bool)
    has[cols[on]] = True
    if not has.all():
        return "full", 0, 0                          # a column without a diagonal element: singular pattern
    j = np.arange(n)
    ku = int((j - ix[ip[:-1]]).max())
    kl = int((ix[ip[1:] - 1] - j).max())
    if ku == 0:
        return "lower", kl, ku
    if kl == 0:
        return "upper", kl, ku
    band = nnz / (n * (kl / 2.0 * (2.0 - kl / n) + ku / 2.0 * (2.0 - ku / n) + 1.0))
    if band <= SPARSE_BANDDEN:
        return "full", kl, ku
    sym = kl == ku
    if sym:
        D = A - A.T
        sym = D.nnz == 0 or not np.any(D.data)
        if sym:
            dg = A.diagonal()
            sym = bool(np.all(dg > 0))
            if sym:                  # a necessary condition of positive definiteness, checked by Octave's MatrixType: |a_ij|^2 < a_ii a_jj
                C = A.tocoo()
                off = C.row != C.col
                sym = bool(np.all(np.abs(C.data[off]) < np.sqrt(dg[C.row[off]] * dg[C.col[off]])))
    if kl == 1 and ku == 1:
        return ("tridiagonal positive definite" if sym else "tridiagonal"), kl, ku
    return ("banded positive definite" if sym else "banded"), kl, ku


def sparse_mldivide(A, b):
    """Octave's ``A \\ b`` for the classes of :func:`sparse_type` that Octave solves with its own substitutions and LAPACK's band
    routines (diagonal, triangular, tridiagonal and banded: ``dgttrf``/``dgttrs``, ``dgbtrf``/``dgbtrs``, or the Cholesky
    ``dpttrf``/``dpbtrf`` of a symmetric one with a positive diagonal, then LU if that fails).  Returns ``None`` for the others
    (the caller's UMFPACK stand-in) and where a factorisation reports a zero pivot."""
    from scipy import sparse as _sp
    A = _sp.csc_matrix(A, copy=True)       # (eliminate_zeros prunes in place: not the caller's matrix)
    A.eliminate_zeros()
    A.sort_indices()
    n = A.shape[0]
    if n != A.shape[1]:
        return sparse_dmsolve(A, b)                     # a rectangular matrix: dmsolve (SPQR for the over- and under-determined parts)
    B = np.asarray(b, float)
    vec = B.ndim == 1
    B = B.reshape(n, -1)
    typ, kl, ku = sparse_type(A)
    ip, ix, dat = A.indptr, A.indices, A.data
    if typ == "diagonal":
        X = B / A.diagonal().reshape(-1, 1)
    elif typ in ("upper", "lower"):
        X = _f(B)
        rng = range(n - 1, -1, -1) if typ == "upper" else range(n)
        for c in range(X.shape[1]):
            w = X[:, c]
            for k in rng:
                if w[k] != 0.0:
                    lo, hi = ip[k], ip[k + 1]
                    if typ == "upper":
                        tmp = w[k] / dat[hi - 1]
                        w[k] = tmp
                        for i in range(lo, hi - 1):
                            w[ix[i]] = w[ix[i]] - tmp * dat[i]
                    else:
                        tmp = w[k] / dat[lo]
                        w[k] = tmp
                        for i in range(lo + 1, hi):
                            w[ix[i]] = w[ix[i]] - tmp * dat[i]
        X = np.array(X)
    elif typ in ("tridiagonal", "tridiagonal positive definite"):
        d = np.ascontiguousarray(A.diagonal(), dtype=float)
        du = np.ascontiguousarray(A.diagonal(1), dtype=float)
        dl = np.ascontiguousarray(A.diagonal(-1), dtype=float)
        X = None
        if typ.endswith("definite"):
            e = du.copy()
            d2 = d.copy()
            info = _c_int(0)
            _LIBS[1].dpttrf_(_i(n), _ptr(d2), _ptr(e), ctypes.byref(info))
            if info.value == 0:
                X = _f(B)
                _LIBS[1].dpttrs_(_i(n), _i(X.shape[1]), _ptr(d2), _ptr(e), _ptr(X), _i(max(1, n)), ctypes.byref(info))
        if X is None:
            du2 = np.zeros(max(n - 2, 1))
            ipiv = np.zeros(n, dtype=np.int32)
            info = _c_int(0)
            _LIBS[1].dgttrf_(_i(n), _ptr(dl), _ptr(d), _ptr(du), _ptr(du2), _iptr(ipiv), ctypes.byref(info))
            if info.value != 0:
                return sparse_dmsolve(A, b)             # Octave marks the matrix rectangular and goes on with dmsolve
            X = _f(B)
            _LIBS[1].dgttrs_(_ch("N"), _i(n), _i(X.shape[1]), _ptr(dl), _ptr(d), _ptr(du), _ptr(du2), _iptr(ipiv), _ptr(X),
                             _i(max(1, n)), ctypes.byref(info), _ONE)
    elif typ in ("banded", "banded positive definite"):
        X = None
        if typ.endswith("definite"):
            ab = np.zeros((kl + 1, n), order="F")
            for j in range(n):
                for i in range(ip[j], ip[j + 1]):
                    r = ix[i]
                    if r >= j:
                        ab[r - j, j] = dat[i]
            info = _c_int(0)
            _LIBS[1].dpbtrf_(_ch("L"), _i(n), _i(kl), _ptr(ab), _i(kl + 1), ctypes.byref(info), _ONE)
            if info.value == 0:
                X = _f(B)
                _LIBS[1].dpbtrs_(_ch("L"), _i(n), _i(kl), _i(X.shape[1]), _ptr(ab), _i(kl + 1), _ptr(X), _i(max(1, n)),
                                 ctypes.byref(info), _ONE)
        if X is None:
            ldab = 2 * kl + ku + 1
            ab = np.zeros((ldab, n), order="F")
            for j in range(n):
                for i in range(ip[j], ip[j + 1]):
                    ab[kl + ku + ix[i] - j, j] = dat[i]
            ipiv = np.zeros(n, dtype=np.int32)
            info = _c_int(0)
            _LIBS[1].dgbtrf_(_i(n), _i(n), _i(kl), _i(ku), _ptr(ab), _i(ldab), _iptr(ipiv), ctypes.byref(info))
            if info.value != 0:
                return sparse_dmsolve(A, b)
            X = _f(B)
            _LIBS[1].dgbtrs_(_ch("N"), _i(n), _i(kl), _i(ku), _i(X.shape[1]), _ptr(ab), _i(ldab), _iptr(ipiv), _ptr(X),
                             _i(max(1, n)), ctypes.byref(info), _ONE)
    elif typ == "full":
        x = umfpack_solve(A, b)
        if x is None and _umfpack():
            _warn_singular()                    # fsolve: rcond 0 (or UMFPACK's own warning): "matrix singular to machine precision"
        return x if x is not None or not spqr_available() else sparse_dmsolve(A, b)     # singular: marked rectangular, dmsolve
    else:
        return None
    return X.ravel() if vec else X


#: The ``Control`` entries Octave 8.4 gives UMFPACK in ``SparseMatrix::fsolve`` (index: value), found by matching Octave's solutions bit
#: for bit on 339 random sparse matrices and on two 19375 x 19375 stacked Jacobians: pivot tolerances (3, 15) 0.1, strategy (5) auto,
#: ordering (10) AMD, fixq (13) 1, singletons (11) on, aggressive (19) on, one step of iterative refinement (7).
UMFPACK_CONTROL = {3: 0.1, 15: 0.1, 5: 0, 10: 1, 13: 1, 11: 1, 19: 1, 7: 1}
_UMF = None


def _umfpack():
    global _UMF
    if _UMF is None:
        try:
            import ctypes.util
            _UMF = ctypes.CDLL(ctypes.util.find_library("umfpack") or "libumfpack.so.6")
            _UMF.umfpack_dl_defaults  # noqa: B018 - the long-integer entry points (Octave's 64-bit indexing)
        except (OSError, AttributeError):
            _UMF = False
    return _UMF


def umfpack_solve(A, b):
    """``A \\ b`` of a square sparse matrix as Octave's ``SparseMatrix::fsolve`` computes it for the matrices it hands to UMFPACK:
    ``umfpack_dl_qsymbolic`` (no given column order), ``umfpack_dl_numeric``, ``umfpack_dl_solve`` with ``UMFPACK_CONTROL``, from the
    library ``liboctave`` links.  ``None`` where the library is missing or the matrix is singular (``rcond`` 0 or negligible)."""
    lib = _umfpack()
    if not lib:
        return None
    from scipy import sparse as _sp
    A = _sp.csc_matrix(A)
    A.sort_indices()
    n = A.shape[0]
    B = np.asarray(b, float)
    vec = B.ndim == 1
    B = B.reshape(n, -1)
    Ap = np.ascontiguousarray(A.indptr, dtype=np.int64)
    Ai = np.ascontiguousarray(A.indices, dtype=np.int64)
    Ax = np.ascontiguousarray(A.data, dtype=float)
    control = np.zeros(20)
    info = np.zeros(90)
    lib.umfpack_dl_defaults(_ptr(control))
    for k, v in UMFPACK_CONTROL.items():
        control[k] = v
    sym, num = _VP(), _VP()
    st = lib.umfpack_dl_qsymbolic(ctypes.c_int64(n), ctypes.c_int64(n), _ptr(Ap), _ptr(Ai), _ptr(Ax), _VP(0), ctypes.byref(sym),
                                  _ptr(control), _ptr(info))
    if st < 0:
        return None
    st = lib.umfpack_dl_numeric(_ptr(Ap), _ptr(Ai), _ptr(Ax), sym, ctypes.byref(num), _ptr(control), _ptr(info))
    lib.umfpack_dl_free_symbolic(ctypes.byref(sym))
    if st < 0:
        return None
    rcond = info[67]                                     # UMFPACK_RCOND
    if st == 1 or rcond == 0.0 or rcond + 1.0 == 1.0:    # UMFPACK_WARNING_singular_matrix
        lib.umfpack_dl_free_numeric(ctypes.byref(num))
        return None
    X = np.zeros((n, B.shape[1]), order="F")
    for j in range(B.shape[1]):
        xj = np.zeros(n)
        bj = np.ascontiguousarray(B[:, j])
        lib.umfpack_dl_solve(ctypes.c_int64(0), _ptr(Ap), _ptr(Ai), _ptr(Ax), _ptr(xj), _ptr(bj), num, _ptr(control), _ptr(info))
        X[:, j] = xj
    lib.umfpack_dl_free_numeric(ctypes.byref(num))
    return X.ravel() if vec else np.array(X)


# ---------------------------------------------------------------------------------------------------------------------------
# Octave's sparse ``A \ b`` for a rectangular (or flagged-singular) sparse matrix: ``dmsolve`` of liboctave (sparse-dmsolve.cc;
# ``USE_QRSOLVE`` is not defined in Octave 8.4, so ``SparseMatrix::solve`` calls ``dmsolve``): CXSparse's ``cs_dmperm`` splits the
# problem into an over-determined, a structurally non-singular and an under-determined part; the over- and under-determined
# parts are solved with ``qrsolve`` = ``sparse_qr<SparseMatrix>::min2norm_solve`` = ``SuiteSparseQR_min2norm<double>`` (ordering
# SPQR_ORDERING_DEFAULT, tolerance SPQR_DEFAULT_TOL, cholmod_l_* with 64-bit indices), the square part with UMFPACK (``fsolve``
# of a matrix of type Full; a singular one goes to ``qrsolve``).  The system libraries are the ones liboctave links.
# ---------------------------------------------------------------------------------------------------------------------------

SPQR_ORDERING_DEFAULT = 7
SPQR_DEFAULT_TOL = -2.0
_SPQR = None


class _CholmodSparse(ctypes.Structure):
    _fields_ = [("nrow", ctypes.c_size_t), ("ncol", ctypes.c_size_t), ("nzmax", ctypes.c_size_t), ("p", ctypes.c_void_p),
                ("i", ctypes.c_void_p), ("nz", ctypes.c_void_p), ("x", ctypes.c_void_p), ("z", ctypes.c_void_p),
                ("stype", ctypes.c_int), ("itype", ctypes.c_int), ("xtype", ctypes.c_int), ("dtype", ctypes.c_int),
                ("sorted", ctypes.c_int), ("packed", ctypes.c_int)]


class _CholmodDense(ctypes.Structure):
    _fields_ = [("nrow", ctypes.c_size_t), ("ncol", ctypes.c_size_t), ("nzmax", ctypes.c_size_t), ("d", ctypes.c_size_t),
                ("x", ctypes.c_void_p), ("z", ctypes.c_void_p), ("xtype", ctypes.c_int), ("dtype", ctypes.c_int)]


def _spqr_libs():
    """``(libspqr, libcholmod, libcxsparse)`` or ``None`` where one is missing."""
    global _SPQR
    if _SPQR is None:
        try:
            import ctypes.util
            spqr = ctypes.CDLL(ctypes.util.find_library("spqr") or "libspqr.so.4")
            chol = ctypes.CDLL(ctypes.util.find_library("cholmod") or "libcholmod.so.5")
            cxs = ctypes.CDLL(ctypes.util.find_library("cxsparse") or "libcxsparse.so.4")
            fn = getattr(spqr, "_Z22SuiteSparseQR_min2normIdlEP20cholmod_dense_structidP21cholmod_sparse_structS1_P21cholmod_common_struct")
            fn.restype = ctypes.c_void_p
            fn.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            chol.cholmod_l_start.argtypes = [ctypes.c_void_p]
            chol.cholmod_l_finish.argtypes = [ctypes.c_void_p]
            chol.cholmod_l_free_dense.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            cxs.cs_di_dmperm.restype = ctypes.c_void_p
            cxs.cs_di_dmperm.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            cxs.cs_di_dfree.argtypes = [ctypes.c_void_p]
            _SPQR = (spqr, fn, chol, cxs)
        except (OSError, AttributeError):
            _SPQR = False
    return _SPQR or None


def spqr_available():
    return _spqr_libs() is not None


def spqr_min2norm(cols, ridx, data, nr, nc, B):
    """``SuiteSparseQR_min2norm<double>`` as ``sparse_qr<SparseMatrix>::min2norm_solve`` calls it: the CSC arrays (row indices in the given
    order within a column: Octave marks the matrix unsorted) and a dense right-hand side ``B`` (nr x k)."""
    spqr, fn, chol, _ = _spqr_libs()
    Ap = np.ascontiguousarray(cols, dtype=np.int64)
    Ai = np.ascontiguousarray(ridx, dtype=np.int64)
    Ax = np.ascontiguousarray(data, dtype=float)
    Bf = np.array(B, dtype=float, order="F").reshape(nr, -1)
    k = Bf.shape[1]
    A = _CholmodSparse(nr, nc, len(Ax), Ap.ctypes.data, Ai.ctypes.data, None, Ax.ctypes.data, None, 0, 2, 1, 0, 0, 1)   # stype 0, itype LONG, REAL, DOUBLE, unsorted, packed
    Bd = _CholmodDense(nr, k, nr * k, nr, Bf.ctypes.data, None, 1, 0)
    cc = ctypes.create_string_buffer(1 << 16)
    ccp = ctypes.cast(cc, ctypes.c_void_p)
    chol.cholmod_l_start(ccp)
    Xp = fn(SPQR_ORDERING_DEFAULT, SPQR_DEFAULT_TOL, ctypes.addressof(A), ctypes.addressof(Bd), ccp)
    if not Xp:
        chol.cholmod_l_finish(ccp)
        raise RuntimeError("sparse_qr: sparse matrix QR factorization failed")
    X = _CholmodDense.from_address(Xp)
    out = np.ctypeslib.as_array(ctypes.cast(X.x, ctypes.POINTER(ctypes.c_double)), shape=(nc * k,)).copy().reshape((nc, k), order="F")
    chol.cholmod_l_free_dense(ctypes.byref(ctypes.c_void_p(Xp)), ccp)
    chol.cholmod_l_finish(ccp)
    return out


def _dm_extract(ip, ix, dat, pinv, q, rst, rend, cst, cend, lazy):
    """``dmsolve_extract`` of a sparse matrix: the entries of the columns q[cst:cend] whose permuted row is in [rst, rend); ``lazy`` keeps
    the order of the original row indices within a column, otherwise the rows are sorted."""
    cp = [0]
    rows, vals = [], []
    for j in range(cst, cend):
        qq = int(q[j])
        r = pinv[ix[ip[qq]:ip[qq + 1]]]
        v = dat[ip[qq]:ip[qq + 1]]
        sel = (r >= rst) & (r < rend)
        r, v = r[sel] - rst, v[sel]
        if not lazy:
            o = np.argsort(r, kind="stable")
            r, v = r[o], v[o]
        rows.append(r)
        vals.append(v)
        cp.append(cp[-1] + len(r))
    ri = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    va = np.concatenate(vals) if vals else np.zeros(0)
    return np.array(cp, np.int64), ri.astype(np.int64), va, rend - rst, cend - cst


def _spmat_dense(cp, ri, va, nr, nc, X):
    """``SparseMatrix * Matrix`` as Octave computes it: for each column of X, the columns of the sparse matrix are accumulated in order."""
    out = np.zeros((nr, X.shape[1]))
    for j in range(X.shape[1]):
        col = out[:, j]
        for k in range(nc):
            lo, hi = cp[k], cp[k + 1]
            if hi > lo:
                col[ri[lo:hi]] += va[lo:hi] * X[k, j]
    return out


def sparse_dmsolve(A, b):
    """Octave 8.4's ``A \\ b`` for a sparse matrix of type Rectangular (``dmsolve``); ``None`` where a library is missing."""
    if not spqr_available():
        return None
    from scipy import sparse as _sp
    A = _sp.csc_matrix(A, copy=True)
    A.sort_indices()
    nr, nc = A.shape
    Bv = np.asarray(b, float)
    vec = Bv.ndim == 1
    Bm = Bv.reshape(nr, -1)
    nb = Bm.shape[1]
    if not (np.all(np.isfinite(A.data)) and np.all(np.isfinite(Bm))):
        return np.full(nc if vec else (nc, nb), np.nan)       # (Octave's result is NaN as well; SPQR is not asked)
    if nr == 0 or nc == 0 or nb == 0:
        return np.zeros(nc) if vec else np.zeros((nc, nb))
    spqr, fn, chol, cxs = _spqr_libs()
    ip = np.ascontiguousarray(A.indptr, dtype=np.int32)
    ix = np.ascontiguousarray(A.indices, dtype=np.int32)

    class _CsDi(ctypes.Structure):
        _fields_ = [("nzmax", ctypes.c_int32), ("m", ctypes.c_int32), ("n", ctypes.c_int32), ("p", ctypes.c_void_p),
                    ("i", ctypes.c_void_p), ("x", ctypes.c_void_p), ("nz", ctypes.c_int32)]

    class _CsDid(ctypes.Structure):
        _fields_ = [("p", ctypes.c_void_p), ("q", ctypes.c_void_p), ("r", ctypes.c_void_p), ("s", ctypes.c_void_p),
                    ("nb", ctypes.c_int32), ("rr", ctypes.c_int32 * 5), ("cc", ctypes.c_int32 * 5)]
    csm = _CsDi(A.nnz, nr, nc, ip.ctypes.data, ix.ctypes.data, None, -1)
    dmp = cxs.cs_di_dmperm(ctypes.addressof(csm), 0)
    dm = _CsDid.from_address(dmp)
    p = np.ctypeslib.as_array(ctypes.cast(dm.p, ctypes.POINTER(ctypes.c_int32)), shape=(nr,)).astype(np.int64)
    q = np.ctypeslib.as_array(ctypes.cast(dm.q, ctypes.POINTER(ctypes.c_int32)), shape=(nc,)).astype(np.int64)
    rr, cc = list(dm.rr), list(dm.cc)
    cxs.cs_di_dfree(ctypes.c_void_p(dmp))
    pinv = np.zeros(nr, np.int64)
    pinv[p] = np.arange(nr)
    btmp = np.zeros((nr, nb))
    btmp[pinv, :] = Bm
    ret = np.zeros((nc, nb))
    dat = A.data
    aip, aix = A.indptr.astype(np.int64), A.indices.astype(np.int64)
    ok = True

    def ext(r0, r1, c0, c1, lazy):
        return _dm_extract(aip, aix, dat, pinv, q, r0, r1, c0, c1, lazy)

    if rr[2] < nr and cc[3] < nc:                      # leading over-determined block
        cp, ri, va, mr, mc = ext(rr[2], nr, cc[3], nc, True)
        mtmp = spqr_min2norm(cp, ri, va, mr, mc, btmp[rr[2]:nr])
        ret[q[cc[3]:cc[3] + mtmp.shape[0]], :] = mtmp
        if rr[2] > 0:
            cp, ri, va, mr, mc = ext(0, rr[2], cc[3], nc, True)
            btmp[0:rr[2]] = btmp[0:rr[2]] - _spmat_dense(cp, ri, va, mr, mc, mtmp)
    if rr[1] < rr[2] and cc[2] < cc[3]:                # structurally non-singular block
        cp, ri, va, mr, mc = ext(rr[1], rr[2], cc[2], cc[3], False)
        btmp2 = btmp[rr[1]:rr[2]]
        M = _sp.csc_matrix((va, ri, cp), shape=(mr, mc))
        mtmp = None
        if mr == mc:
            cols = [umfpack_solve(M, btmp2[:, j]) for j in range(nb)]
            if all(c is not None for c in cols):
                mtmp = np.column_stack(cols)
        if mtmp is None:                               # singular (info != 0): qrsolve
            mtmp = spqr_min2norm(cp, ri, va, mr, mc, btmp2)
        ret[q[cc[2]:cc[2] + mtmp.shape[0]], :] = mtmp
        if rr[1] > 0:
            cp, ri, va, mr, mc = ext(0, rr[1], cc[2], cc[3], True)
            btmp[0:rr[1]] = btmp[0:rr[1]] - _spmat_dense(cp, ri, va, mr, mc, mtmp)
    if rr[1] > 0 and cc[2] > 0:                        # trailing under-determined block
        cp, ri, va, mr, mc = ext(0, rr[1], 0, cc[2], True)
        mtmp = spqr_min2norm(cp, ri, va, mr, mc, btmp[0:rr[1]])
        ret[q[0:mtmp.shape[0]], :] = mtmp
    return ret.ravel() if vec else ret


def sparse_qr_r(A, order=0):
    """``R`` of ``[~, R] = qr (S)`` for a sparse real ``S`` as Octave 8.4 computes it (``sparse_qr<SparseMatrix> (S, 0)``: SPQR with the
    fixed column order, tolerance SPQR_DEFAULT_TOL, all rows kept), as a dense matrix; ``None`` where the libraries are missing."""
    if not spqr_available():
        return None
    from scipy import sparse as _sp
    spqr = _spqr_libs()[0]
    chol = _spqr_libs()[2]
    fn = getattr(spqr, "_Z13SuiteSparseQRIdlET0_idS0_P21cholmod_sparse_structPS2_PPS0_S3_S5_PP20cholmod_dense_structP21cholmod_common_struct")
    fn.restype = ctypes.c_long
    fn.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_long, ctypes.c_void_p] + [ctypes.c_void_p] * 6
    M = _sp.csc_matrix(A, copy=True)
    M.eliminate_zeros()
    nr, nc = M.shape
    Ap = np.ascontiguousarray(M.indptr, dtype=np.int64)
    Ai = np.ascontiguousarray(M.indices, dtype=np.int64)
    Ax = np.ascontiguousarray(M.data, dtype=float)
    Sx = _CholmodSparse(nr, nc, len(Ax), Ap.ctypes.data, Ai.ctypes.data, None, Ax.ctypes.data, None, 0, 2, 1, 0, 0, 1)
    cc = ctypes.create_string_buffer(1 << 16)
    ccp = ctypes.cast(cc, ctypes.c_void_p)
    chol.cholmod_l_start(ccp)
    R, E, H, HP, HT = (ctypes.c_void_p() for _ in range(5))
    rank = fn(order, SPQR_DEFAULT_TOL, nr, ctypes.addressof(Sx), ctypes.byref(R), ctypes.byref(E), ctypes.byref(H), ctypes.byref(HP),
              ctypes.byref(HT), ccp)
    if rank < 0 or not R.value:
        chol.cholmod_l_finish(ccp)
        raise RuntimeError("sparse_qr: sparse matrix QR factorization failed")
    Rs = _CholmodSparse.from_address(R.value)
    k = Rs.ncol
    p = np.ctypeslib.as_array(ctypes.cast(Rs.p, ctypes.POINTER(ctypes.c_int64)), shape=(k + 1,)).copy()
    nz = int(p[k])
    ri = np.ctypeslib.as_array(ctypes.cast(Rs.i, ctypes.POINTER(ctypes.c_int64)), shape=(nz,)).copy() if nz else np.zeros(0, np.int64)
    rx = np.ctypeslib.as_array(ctypes.cast(Rs.x, ctypes.POINTER(ctypes.c_double)), shape=(nz,)).copy() if nz else np.zeros(0)
    out = np.zeros((nr, nc))
    for j in range(k):
        out[ri[p[j]:p[j + 1]], j] = rx[p[j]:p[j + 1]]
    libc = ctypes.CDLL(None)
    chol.cholmod_l_free_sparse.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    chol.cholmod_l_free_sparse(ctypes.byref(R), ccp)
    chol.cholmod_l_free_sparse(ctypes.byref(H), ccp)
    chol.cholmod_l_free_dense(ctypes.byref(HT), ccp)
    libc.free(ctypes.c_void_p(E.value))
    libc.free(ctypes.c_void_p(HP.value))
    chol.cholmod_l_finish(ccp)
    return out
