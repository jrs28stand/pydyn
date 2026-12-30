# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Optional compiled inner loops (``pydyn/_ckernels/*.c``), loaded with ctypes.

The kernels reproduce the Python code they replace bit for bit: they evaluate every matrix product
with the BLAS and LAPACK functions of numpy's own OpenBLAS, the way numpy evaluates the Python
expression (see the header of ``_ckernels/kalman.c``). They are used only when that library can be
found (numpy wheels on Linux); elsewhere pydyn runs the pure-Python code.

The library is built on first use with the system C compiler (``cc``, or ``$CC``) into a per-user
cache (``$PYDYN_CACHE``, default ``~/.cache/pydyn``), under a name that hashes the sources;
``tools/build_ckernels.sh`` builds it ahead of time. ``PYDYN_CKERNEL=0`` forces the Python code;
``PYDYN_CKERNEL=1`` makes an unavailable kernel an error (used by the tests).
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import shutil
import subprocess
import tempfile
from itertools import repeat as _repeat
from operator import is_ as _is
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parent / "_ckernels"
_SOURCES = ["kalman.c", "perturbation.c", "analytic_derivation.c", "octave_la.c", "octave_cplx.c", "libm_vec.c", "particle.c",
            "simfold.c", "pfold.c", "regroup.c", "reflapack_small.c", "stacked_lu.c", "reduction.c", "occbin.c", "obc.c", "csn.c", "csn_ss.c", "chandra.c", "ms_gibbs.c", "hank.c"]
_FLAGS = ["-O2", "-ffp-contract=off", "-std=c99", "-shared", "-fPIC"] + ([] if os.name == "nt" else ["-pthread"])
_lib = None
_tried = False

_dp = _lp = _u8 = ctypes.c_void_p      # arrays are passed as raw data pointers (see _p): checked by the callers here
_ip = ctypes.POINTER(ctypes.c_int)
_i, _d, _vp = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
_addressof, _c_double, _c_char, _byref = ctypes.addressof, ctypes.c_double, ctypes.c_char, ctypes.byref

#: symbols of numpy's OpenBLAS (scipy-openblas64, ILP64) in the order pydyn_set_blas takes them
_BLAS = ["scipy_cblas_dgemm64_", "scipy_cblas_dgemv64_", "scipy_cblas_ddot64_", "scipy_dgetrf_64_", "scipy_dgesv_64_"]
_NEEDED = _BLAS + ["scipy_dgeqrf_64_"]


def library_path() -> Path:
    """Where the library for the current sources lives (it may not be built yet)."""
    h = hashlib.sha1(" ".join(_FLAGS).encode())
    for src in _SOURCES:
        h.update((_DIR / src).read_bytes())
    cache = Path(os.environ.get("PYDYN_CACHE") or Path.home() / ".cache" / "pydyn")
    return cache / f"libpydyn_kernels-{h.hexdigest()[:16]}.so"


def build(quiet: bool = True) -> Path:
    """Compile the kernels into the cache (atomic replace, so concurrent builds are safe)."""
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("no C compiler found (set CC)")
    target = library_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".so", dir=target.parent)
    os.close(fd)
    try:
        cmd = [cc, *_FLAGS, "-o", tmp, *[str(_DIR / s) for s in _SOURCES], "-lm"]
        subprocess.run(cmd, check=True, capture_output=quiet)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return target


def _numpy_blas():
    """ctypes handle of the OpenBLAS numpy's matmul and linalg call (already loaded in the process)."""
    libs = Path(np.__file__).resolve().parent.parent / "numpy.libs"
    for path in sorted(glob.glob(str(libs / "libscipy_openblas64_*.so*"))):
        L = ctypes.CDLL(path)
        if all(hasattr(L, s) for s in _NEEDED):
            return L
    raise OSError("numpy's OpenBLAS (scipy-openblas64) not found")


def lib():
    """The loaded kernel library, or None (pure-Python fallback)."""
    global _lib, _tried
    if _tried:
        return _lib
    _tried = True
    mode = os.environ.get("PYDYN_CKERNEL", "")
    if mode == "0":
        return None
    try:
        B = _numpy_blas()
        path = library_path()
        if not path.exists():
            build()
        L = ctypes.CDLL(str(path))
    except Exception:
        if mode == "1":
            raise
        return None
    L.pydyn_set_blas.restype = None
    L.pydyn_set_blas.argtypes = [_vp] * 5
    L.pydyn_set_blas(*[ctypes.cast(getattr(B, s), _vp) for s in _BLAS])
    L.pydyn_mendell_elston.restype = _i
    L.pydyn_mendell_elston.argtypes = [ctypes.c_int64, _vp, _vp, _d, _d, _i, _vp, _vp]
    L.pydyn_csn_gradient.restype = _i
    L.pydyn_csn_gradient.argtypes = [ctypes.c_int64, _vp, _vp, _i, _vp]
    L.pydyn_skewed_filter.restype = _i
    L.pydyn_skewed_filter.argtypes = [_i] * 4 + [_vp] * 6 + [_i] + [_vp] * 7 + [_d, _i, _d, _i, _i, _vp, _i, _i, _vp, _vp]
    L.pydyn_skewed_filter_ss.restype = _i
    L.pydyn_skewed_filter_ss.argtypes = [_i] * 5 + [_vp] * 7 + [_i] + [_vp] * 7 + [_d, _i, _d, _vp, _vp]
    L.pydyn_chandrasekhar.restype = _i
    L.pydyn_chandrasekhar.argtypes = [_i] * 4 + [_vp] * 7 + [_d, _vp, _vp]
    L.pydyn_csn_gradient_ss.restype = _i
    L.pydyn_csn_gradient_ss.argtypes = [_i] * 3 + [_vp] * 8
    L.pydyn_simult2_cov.restype = None
    L.pydyn_simult2_cov.argtypes = [_i] * 4 + [_vp] * 9 + [_i, _i, _vp, _vp]
    L.pydyn_lssi2.restype = None
    L.pydyn_lssi2.argtypes = [_i] * 4 + [_vp] * 12
    L.pydyn_lssi2_vec.restype = None
    L.pydyn_lssi2_vec.argtypes = [_i] * 4 + [_vp] * 12
    L.pydyn_lssi2_np.restype = None
    L.pydyn_lssi2_np.argtypes = [_vp] + [_vp, ctypes.c_int64, ctypes.c_int64] * 3 + [_vp, _vp]
    L.pydyn_contract_first.restype = L.pydyn_contract_step.restype = None
    L.pydyn_contract_first.argtypes = [ctypes.c_int64] + [_vp] * 5 + [ctypes.c_int64, _vp]
    L.pydyn_contract_step.argtypes = [ctypes.c_int64, _vp, _vp, _vp, ctypes.c_int64, _vp, ctypes.c_int64, _vp]
    L.pydyn_pf_move.restype = None
    L.pydyn_pf_move.argtypes = [_vp, _i] + [_vp, ctypes.c_int64, ctypes.c_int64] * 2 + [_vp, _vp, _vp, _i, _vp, _vp]
    L.pydyn_pf_weigh.restype = _i
    L.pydyn_pf_weigh.argtypes = [_i, ctypes.c_int64, ctypes.c_int64, _vp, _vp, ctypes.c_int64, ctypes.c_int64, _vp, _vp, ctypes.c_int64,
                                 ctypes.c_int64, _d, _vp, _vp, _vp]
    L.pydyn_pf_weights.restype = _d
    L.pydyn_pf_weights.argtypes = [ctypes.c_int64, _vp, _vp, _d, _vp]
    L.pydyn_pf_kitagawa.restype = _i
    L.pydyn_pf_kitagawa.argtypes = [ctypes.c_int64, _vp, _d, _vp]
    L.pydyn_trtrs_stack.restype = _i
    L.pydyn_trtrs_stack.argtypes = [ctypes.c_int64, _i, _vp] + [ctypes.c_int64] * 3 + [_i, _vp, _vp]
    L.pydyn_gm_quad.restype = _i
    L.pydyn_gm_quad.argtypes = [ctypes.c_int64, _i, ctypes.c_int64, _vp] + [ctypes.c_int64] * 3 + [_i] + [_vp, ctypes.c_int64, ctypes.c_int64] * 2 + [_vp]
    L.pydyn_set_geqrf.restype = None
    L.pydyn_set_geqrf.argtypes = [_vp]
    L.pydyn_set_geqrf(ctypes.cast(B.scipy_dgeqrf_64_, _vp))
    L.pydyn_np_qr_factor.restype = _i
    L.pydyn_np_qr_factor.argtypes = [ctypes.c_int64, ctypes.c_int64, _vp, ctypes.c_int64, ctypes.c_int64, _vp]
    _q = ctypes.c_int64
    _st = [_vp, _q, _q]
    L.pydyn_joint_update.restype = _i
    L.pydyn_joint_update.argtypes = [_q] * 3 + [_vp] + _st + [_vp] + _st + [_vp] * 4
    L.pydyn_gs_propose.restype = _i
    L.pydyn_gs_propose.argtypes = [_vp, _vp] + _st + _st + [_vp, _vp, _q, _vp, _vp] + _st + [_vp, _vp]
    L.pydyn_gs_weigh.restype = _i
    L.pydyn_gs_weigh.argtypes = [_vp, _vp] + _st + _st + [_vp, _vp, _q, _vp, _vp] + _st + [_i, _d, _d] + [_vp] * 3
    L.pydyn_gs_moments.restype = _i
    L.pydyn_gs_moments.argtypes = [_q, _q] + [_vp] * 4
    L.pydyn_mt_words.restype = None
    L.pydyn_mt_words.argtypes = [_vp, _vp, ctypes.c_int64, _vp]
    L.pydyn_pf_gather.restype = None
    L.pydyn_pf_gather.argtypes = [ctypes.c_int64, ctypes.c_int64, _vp, ctypes.c_int64, ctypes.c_int64, _vp, _vp, _vp]
    L.pydyn_lyap_loop.restype = _i
    L.pydyn_lyap_loop.argtypes = [_i, _vp, _vp, _vp, _d]
    L.pydyn_lyap_set_lapack.restype = None
    L.pydyn_lyap_set_lapack.argtypes = [_vp] * 5
    L.pydyn_oct_set_lapack.restype = None
    L.pydyn_oct_set_lapack.argtypes = [_vp] * 4
    L.pydyn_oct_solve.restype = _i
    L.pydyn_oct_solve.argtypes = [_i, _i, _vp, ctypes.c_int64, ctypes.c_int64, _i, _i, _vp, _vp]
    L.pydyn_ms_gibbs.restype = ctypes.c_int64
    L.pydyn_ms_gibbs.argtypes = [_i] * 3 + [_vp] * 5 + [ctypes.c_int64] * 2 + [_vp] * 7
    L.pydyn_np_solve.restype = _i
    L.pydyn_np_solve.argtypes = [_i, _i, _vp, ctypes.c_int64, ctypes.c_int64, _vp, ctypes.c_int64, ctypes.c_int64, _vp]
    L.pydyn_mt_init_by_array.restype = None
    L.pydyn_mt_init_by_array.argtypes = [_i, _vp, _vp]
    L.pydyn_libm_vec.restype = ctypes.c_int64
    L.pydyn_libm_vec.argtypes = [_i, ctypes.c_int64, _vp, _vp]
    L.pydyn_pow_vec.restype = ctypes.c_int64
    L.pydyn_pow_vec.argtypes = [ctypes.c_int64, _vp, _vp, ctypes.c_int64, _vp]
    L.pydyn_log_vec.restype = None
    L.pydyn_log_vec.argtypes = [ctypes.c_int64, _vp, _vp]
    L.pydyn_lyap_backsub_np.restype = _i
    L.pydyn_lyap_backsub_np.argtypes = [_i, _i, _vp, ctypes.c_int64, ctypes.c_int64, _vp, ctypes.c_int64,
                                        ctypes.c_int64, _vp, _i, _d]
    L.pydyn_set_ref_matmul.restype = None
    L.pydyn_set_ref_matmul.argtypes = [_i]
    _q = ctypes.c_int64
    L.pydyn_mtimes.restype = None
    L.pydyn_mtimes.argtypes = [_q, _q, _q, _vp, _q, _q, _vp, _q, _q, _vp]
    L.pydyn_sq.restype = None
    L.pydyn_sq.argtypes = [_q] * 4 + ([_vp] + [_q] * 3) * 2 + [_vp]
    L.pydyn_simult1_ref.restype = None
    L.pydyn_simult1_ref.argtypes = [_i] * 3 + [_vp] * 7
    L.pydyn_hp_ref.restype = _i
    L.pydyn_hp_ref.argtypes = [_i, _i, _vp, _vp]
    L.pydyn_hp1_filter.restype = None
    L.pydyn_hp1_filter.argtypes = [_i, _i, _vp, _vp, _vp]
    L.pydyn_simult23_ref.restype = _i
    L.pydyn_simult23_ref.argtypes = [_i] * 6 + [_vp] * 8
    L.pydyn_sylvester_doubling.restype = None
    L.pydyn_sylvester_doubling.argtypes = [_i, _i, _vp, _vp, _vp, _d, _i, _vp]
    L.pydyn_univariate_filter.restype = _i
    L.pydyn_univariate_filter.argtypes = ([_i] * 5 + [_vp] * 4 + [_q, _q] + [_vp] * 5 + [_i, _d, _d, _d, _vp])
    L.pydyn_ad_full.restype = _i
    L.pydyn_ad_full.argtypes = [_i] * 7 + [_d, _d] + [_vp] * 20
    L.pydyn_discretion.restype = _i
    L.pydyn_discretion.argtypes = [_i, _i] + [_vp] * 7 + [_d, _d, _i] + [_vp] * 5
    L.pydyn_set_scipy_lapack.restype = None
    L.pydyn_set_scipy_lapack.argtypes = [_vp] * 8
    L.pydyn_first_order.restype = _i
    L.pydyn_first_order.argtypes = [_i, _i] + [_vp, _q, _q] * 4 + [_vp, _vp, _d, _d] + [_vp] * 6 + [_i]
    L.pydyn_rg_reorder.restype = _i
    L.pydyn_rg_reorder.argtypes = [_i, _vp, _vp, _vp, _d] + [_vp] * 4
    L.pydyn_set_scipy_lapack2.restype = None
    L.pydyn_set_scipy_lapack2.argtypes = [_vp] * 2
    L.pydyn_schur_sorted.restype = _i
    L.pydyn_schur_sorted.argtypes = [_i, _vp, _q, _q, _d, _vp, _vp, _ip]
    L.pydyn_c_matmul.restype = None
    L.pydyn_c_matmul.argtypes = [_q] * 3 + ([_vp] + [_q] * 2) * 2 + [_vp]
    L.pydyn_irf.restype = None
    L.pydyn_irf.argtypes = [_i, _i, _vp, _q, _q, _vp, _vp]
    L.pydyn_lyapunov_np.restype = _i
    L.pydyn_lyapunov_np.argtypes = [_i, _i, _vp, _vp, _vp, _q, _q, _d, _vp]
    L.pydyn_kalman_lik.restype = _i
    L.pydyn_kalman_lik.argtypes = [_i] * 4 + [_vp] * 3 + [_d, _vp, _vp]
    L.pydyn_ad_score_np.restype = _i
    L.pydyn_ad_score_np.argtypes = [_i] * 7 + [_d, _d] + [_vp] * 14
    L.pydyn_ad_full_np.restype = _i
    L.pydyn_ad_full_np.argtypes = [_i] * 6 + [_d, _d] + [_vp] * 19
    f = L.pydyn_kalman_filter
    f.restype = _i
    f.argtypes = [_i, _i, _i, _dp, _dp, _dp, _dp, _dp, _dp, _lp, _vp, _i, _d, _d, _dp, _dp, _lp, _ip, _vp, _i, _i, _dp]
    f = L.pydyn_rg_kalman_filter
    f.restype = _i
    f.argtypes = [_i, _i, _i, _dp, _dp, _dp, _dp, _dp, _dp, _lp, _vp, _i, _d, _d, _dp, _dp, _lp, _ip, _vp, _i]
    L.pydyn_rg_lyap_backsub.restype = _i
    L.pydyn_rg_lyap_backsub.argtypes = [_i, _i, _vp, _q, _q, _vp, _q, _q, _vp, _i, _d]
    L.pydyn_rg_smoother_fwd.restype = L.pydyn_rg_smoother_bwd.restype = _i
    L.pydyn_rg_smoother_fwd.argtypes = [_i] * 5 + [_vp] * 7 + [_d] + [_vp] * 8
    L.pydyn_rg_smoother_bwd.argtypes = [_i] * 5 + [_vp] * 11
    L.pydyn_rb_gemm.restype = L.pydyn_rb_gemv.restype = L.pydyn_rl_lasr.restype = None
    L.pydyn_rb_gemm.argtypes = [_q] * 3 + [_vp, _q, _q] * 2 + [_vp]
    L.pydyn_rb_gemv.argtypes = [_q, _q, _vp, _q, _q, _vp, _i, _vp]
    L.pydyn_rl_lasr.argtypes = [_i, _q, _q, _vp, _q, _q, _q, _vp, _vp]
    L.pydyn_rl_potrf2.restype = L.pydyn_rl_chol2inv.restype = L.pydyn_rl_null_rows.restype = L.pydyn_rl_sytd2.restype = _i
    L.pydyn_rl_potrf2.argtypes = [_q, _vp, _q]
    L.pydyn_rl_chol2inv.argtypes = [_q, _vp, _vp]
    L.pydyn_rl_null_rows.argtypes = [_q, _q, _vp, _vp, _vp]
    L.pydyn_rl_sytd2.argtypes = [_q] + [_vp] * 5
    L.pydyn_rg_univariate_filter.restype = _i
    L.pydyn_rg_univariate_filter.argtypes = [_i] * 3 + [_vp] * 9 + [_i, _d, _d, _d, _vp]
    L.pydyn_rg_solution.restype = _i
    L.pydyn_rg_solution.argtypes = [_i, _i, _i, _vp, _vp, _d, _d] + [_vp] * 8
    L.pydyn_rg_lik.restype = _i
    L.pydyn_rg_lik.argtypes = [_i] * 5 + [_vp] * 6 + [_i] + [_vp] * 4 + [_i] + [_d] * 5 + [_i, _d] + [_vp] * 4 + [_vp, _i, _vp, _d]
    L.pydyn_rg_ad_univariate.restype = _i
    L.pydyn_rg_ad_univariate.argtypes = [_i] * 7 + [_d, _d] + [_vp] * 20
    L.pydyn_rg_pinf_pstar.restype = L.pydyn_rg_diffuse_stage.restype = _i
    L.pydyn_rg_pinf_pstar.argtypes = [_i] * 4 + [_vp] * 5 + [_d, _vp, _vp]
    L.pydyn_rg_diffuse_stage.argtypes = [_i] * 4 + [_vp] * 9 + [_d, _d, _d, _vp, _vp]
    L.pydyn_rg_lyapunov.restype = _i
    L.pydyn_rg_lyapunov.argtypes = [_i, _i, _vp, _vp, _vp, _q, _q, _d, _vp]
    L.pydyn_rg_level.restype = _i
    L.pydyn_rg_level.argtypes = [_i]
    L.pydyn_rg_matmul.restype = None
    L.pydyn_rg_matmul.argtypes = [_q, _q, _q, _d, _vp, _q, _q, _vp, _q, _vp, _q, _vp, _q, _i]
    L.pydyn_ola_idr.restype = _i
    L.pydyn_ola_idr.argtypes = [_i, _dp, _i, _i, _vp, _vp, _dp]
    f = L.pydyn_smoother_fwd
    f.restype = _i
    f.argtypes = [_i] * 6 + [_dp] * 5 + [_u8, _d] + [_dp] * 6 + [_vp, _vp, _ip]
    f = L.pydyn_smoother_bwd
    f.restype = None
    f.argtypes = [_i] * 6 + [_dp, _u8] + [_dp] * 6 + [_dp, _vp, _dp, _dp, _vp]
    f = L.pydyn_conditional_lik
    f.restype = None
    f.argtypes = [_i] * 4 + [_dp] * 5 + [_d, _dp]
    f = L.pydyn_bk_filter
    f.restype = None
    f.argtypes = [_i, _i, _i, _dp, _dp, _dp]
    L.pydyn_rng_uniforms.restype = L.pydyn_rng_normals.restype = _q
    L.pydyn_rng_uniforms.argtypes = [_vp, _q, _q, _vp]
    L.pydyn_rng_normals.argtypes = [_vp, _q, _q, _vp, _vp, _vp, _vp]
    L.pydyn_state_path2.restype = None
    L.pydyn_state_path2.argtypes = [_q] * 3 + [_i] + [_vp] * 5
    L.pydyn_varexo_det_sim.restype = None
    L.pydyn_varexo_det_sim.argtypes = [_q] * 8 + [_i] + [_vp] * 6
    f = L.pydyn_simulate
    f.restype = None
    f.argtypes = [_i] * 7 + [_dp] * 3 + [_lp] * 3 + [_vp, ctypes.c_int64, ctypes.c_int64] * 5 + [_dp, _dp, _dp]
    L.pydyn_red_set_blas.restype = None
    L.pydyn_red_set_blas.argtypes = [_vp] * 2
    L.pydyn_red_set_blas(ctypes.cast(B.scipy_cblas_dgemm64_, _vp), ctypes.cast(B.scipy_dgesv_64_, _vp))
    for f in (L.pydyn_cycle_reduction, L.pydyn_logarithmic_reduction):
        f.restype = _i
        f.argtypes = [_q] * 5 + [_vp] * 3 + [_d, _q, _vp, _vp]
    L.pydyn_cs_augment.restype = L.pydyn_cs_scc.restype = ctypes.c_int32
    L.pydyn_cs_augment.argtypes = [ctypes.c_int32] * 2 + [_vp] * 3
    L.pydyn_cs_scc.argtypes = [ctypes.c_int32] + [_vp] * 6
    L.pydyn_slu_peel.restype = ctypes.c_int32
    L.pydyn_slu_peel.argtypes = [ctypes.c_int32] + [_vp] * 5
    L.pydyn_slu_factor.restype = _vp
    L.pydyn_slu_factor.argtypes = [ctypes.c_int32] + [_vp] * 3 + [ctypes.c_int32] + [_vp] * 4
    L.pydyn_slu_refactor.restype = ctypes.c_int32
    L.pydyn_slu_refactor.argtypes = [_vp] * 4 + [_d]
    L.pydyn_slu_solve.restype = L.pydyn_slu_info.restype = L.pydyn_slu_free.restype = None
    L.pydyn_slu_solve.argtypes = [_vp] * 6
    L.pydyn_slu_info.argtypes = [_vp] * 3
    L.pydyn_slu_free.argtypes = [_vp]
    _lib = L
    return _lib


_obs_kept = [None, None, None]


def _obs_mask_kept(index_lists, smpl, pp):
    """:func:`_obs_mask`, kept for the next call with the same index arrays (the likelihood evaluations of an estimation)."""
    ids = tuple(index_lists)
    old, dims, mask = _obs_kept
    if old is None or dims != (smpl, pp) or len(old) != len(ids) or not all(map(_is, old, ids)):
        mask = _obs_mask(index_lists, smpl, pp)
        _obs_kept[:] = ids, (smpl, pp), mask
    return mask


def _obs_mask(index_lists, smpl, pp):
    """(smpl, pp) uint8 mask, 1 where series i is in index_lists[t]."""
    obs = np.zeros((smpl, pp), np.uint8)
    lists = index_lists[:smpl]
    if len(lists) and all(map(_is, lists, _repeat(lists[0]))):          # one array for all periods (nothing missing)
        obs[:len(lists), np.asarray(lists[0], np.int64)] = 1
    elif len(lists):
        lens = np.fromiter(map(len, lists), np.int64, len(lists))
        if lens.sum():
            obs[np.repeat(np.arange(len(lists)), lens), np.concatenate(lists).astype(np.int64, copy=False)] = 1
    return obs


def _p(x, dtype=np.float64):
    """Data pointer of ``x`` as a C-contiguous array of ``dtype`` (the array must stay alive during the call:
    the callers keep a reference)."""
    assert x.dtype == dtype and x.flags.c_contiguous
    try:                                    # from_buffer: about twice as fast as __array_interface__; read-only and empty arrays take the other route
        return _addressof(_c_char.from_buffer(x))
    except (TypeError, ValueError, BufferError):
        return x.__array_interface__["data"][0]


def _ptr(x):
    return None if x is None else _p(x, x.dtype)


def _regroup():
    from .reflapack import regroup
    return regroup()


#: state vectors longer than this stay with OpenBLAS's products (regroup.c has no cache blocking)
REGROUP_MAX = 400
#: Lyapunov equations smaller than this gain a microsecond or two at most: they keep their bits
REGROUP_MIN = 8


def kalman_filter(Y, a, P, T, QQ, H, z, kalman_tol, riccati_tol, data_index=None, no_more_missing=0, steady_from=0,
                  octave=False, zorder=False, regroup=False):
    """The recursion of ``kalman.kalman_filter`` (constant QQ, no rescaling). Returns ``(status, det, q,
    k, t_steady, F)``: per period the forecast-error determinant, ``v @ iF @ v`` and the number of observed
    series; status 0 ok, 2 singular until the end of the sample, 3 rerun in Python (``t_steady``: the period; ``F``, the last output,
    its forecast-error variance, None otherwise).  ``octave``: products in the order
    of the reference BLAS (Octave's), as ``reflapack.mtimes``.  ``zorder``: the covariance update sums over the observed states in
    increasing order (``kalman.kalman_filter``).  ``regroup``: the same sums in the faster order of ``_ckernels/regroup.c``
    (:func:`pydyn.reflapack.regroup`)."""
    pp, smpl = Y.shape
    n = T.shape[0]
    qpath = None
    if np.ndim(QQ) == 3:                       # (n, n, smpl + 1) path: time-first copy for the kernel
        qpath = np.ascontiguousarray(np.moveaxis(np.asarray(QQ, float)[:, :, :smpl + 1], 2, 0), float)
        QQ = qpath[0]
    if type(H) is not np.ndarray or H.shape != (pp, pp):
        H = np.broadcast_to(np.asarray(H, float), (pp, pp))
    Y, a, P, T, QQ, H = [_contiguous(x) for x in (Y, a, P, T, QQ, H)]
    z = np.ascontiguousarray(z, np.int64)
    if not (T.shape == P.shape == QQ.shape == (n, n) and a.shape == (n,) and z.shape == (pp,) and qpath is None):
        _sizes("kalman_filter", T=(T, (n, n)), a=(a, (n,)), P=(P, (n, n)), QQ=(QQ, (n, n)), z=(z, (pp,)),
               QQ_path=(qpath, (smpl + 1, n, n)))
    if pp and not (0 <= min(zl := z.tolist()) and max(zl) < n):
        raise ValueError("kalman_filter: an element of z is not the index of a state")
    if data_index is not None and len(data_index) != smpl:
        raise ValueError(f"kalman_filter: data_index has {len(data_index)} periods, the data {smpl}")
    obs = None if data_index is None else _obs_mask_kept(data_index, smpl, pp)
    F = np.empty(pp * pp)
    det, q, kk = np.empty(smpl), np.empty(smpl), np.empty(smpl, np.int64)        # (the kernel sets them to zero first)
    ts = ctypes.c_int(smpl)
    L = lib()
    if regroup and not (octave or zorder) and n <= (REGROUP_MAX if L.pydyn_rg_level(-1) else 12):      # level 0: no vector instructions
        status = L.pydyn_rg_kalman_filter(pp, smpl, n, _addr(Y), _addr(a), _addr(P), _addr(T), _addr(QQ), _addr(H), _addr(z), _ptr(obs),
                                          int(no_more_missing), float(kalman_tol), float(riccati_tol), _addr(det), _addr(q), _addr(kk),
                                          _byref(ts), _ptr(qpath), int(steady_from))
        if status != 3:                         # 3: a forecast-error variance for the code below
            return status, det, q, kk, ts.value, None
    L.pydyn_set_ref_matmul(1 if octave else 0)
    try:
        status = L.pydyn_kalman_filter(pp, smpl, n, _addr(Y), _addr(a), _addr(P), _addr(T), _addr(QQ), _addr(H), _addr(z), _ptr(obs),
                                       int(no_more_missing), float(kalman_tol), float(riccati_tol), _addr(det), _addr(q), _addr(kk),
                                       _byref(ts), _ptr(qpath), int(steady_from), int(bool(zorder)), _addr(F))
    finally:
        L.pydyn_set_ref_matmul(0)
    if status == 3:
        k = int(kk[ts.value])
        F = F[:k * k].reshape(k, k)
    return status, det, q, kk, ts.value, F if status == 3 else None


def chandrasekhar(Y, a, K, T, F, z, kalman_tol):
    """The recursions of ``kalman.kalman_filter_fast`` from ``K = T*P*Z'`` and ``F`` (``_ckernels/chandra.c``): ``(periods filtered, det, q)``, or None
    when the Python code has to run."""
    L = _lib if _tried else lib()
    pp, smpl = Y.shape
    if L is None or not pp or not smpl:
        return None
    s = np.flatnonzero(T.any(axis=0)).astype(np.int64)
    X = [np.ascontiguousarray(x, dtype=float) for x in (Y, a, K, F, T[:, s])]
    z, det, q = np.ascontiguousarray(z, dtype=np.int64), np.empty(smpl), np.empty(smpl)
    m = L.pydyn_chandrasekhar(pp, smpl, len(a), len(s), *map(_addr, X), _addr(s), _addr(z), float(kalman_tol), _addr(det), _addr(q))
    return None if m < 0 else (m, det, q)


def kalman_lik(pp, det, q, kk, ts, start, log2pi):
    """The period densities and their sum from ``start`` as ``kalman.kalman_filter`` adds them up: ``(LIK, lik)``, or None when a determinant
    is not positive."""
    smpl = det.shape[0]
    out = np.empty(smpl + 1)
    p = _addr(out)
    if _lib.pydyn_kalman_lik(pp, smpl, ts, start, _addr(det), _addr(q), _addr(kk), log2pi, p, p + 8 * smpl):
        return None
    return float(out[smpl]), out[:smpl]


# ------------------------------------------------------------ small matrices in the reference BLAS's and LAPACK's order (reflapack_small.c)
def _any_view(a):
    """(address, row stride, column stride) of a non-empty 2-D float64 array of any layout, strides in elements; or None."""
    if type(a) is not np.ndarray or a.dtype != np.float64 or a.ndim != 2 or not a.size:
        return None
    s0, s1 = a.strides
    return None if (s0 | s1) & 7 or s0 < 0 or s1 < 0 else (_addr(a), s0 >> 3, s1 >> 3)


def rb_gemm(A, B):
    """``refblas.gemm`` or None."""
    L = _lib if _tried else lib()
    v, w = (None, None) if L is None else (_any_view(A), _any_view(B))
    if v is None or w is None or A.shape[1] != B.shape[0]:
        return None
    C = np.empty((A.shape[0], B.shape[1]))
    L.pydyn_rb_gemm(A.shape[0], A.shape[1], B.shape[1], *v, *w, _addr(C))
    return C


def rb_gemv(A, x, zero):
    """``refblas.gemv_n`` (``zero``: the sums start from 0) or ``gemv_t`` of ``A'`` (they start from the first product); or None."""
    L = _lib if _tried else lib()
    v = None if L is None else _any_view(A)
    if v is None or x.shape != (A.shape[1],):
        return None
    x, y = _contiguous(x), np.empty(A.shape[0])
    L.pydyn_rb_gemv(A.shape[0], A.shape[1], *v, _addr(x), int(zero), _addr(y))
    return y


def rl_chol_upper(A):
    """``fmincon._chol_upper``: ``(R, info)`` or None."""
    L = _lib if _tried else lib()
    if L is None or A.ndim != 2 or A.shape[0] != A.shape[1] or not A.size:
        return None
    a = np.array(np.triu(A), float, order="F")
    info = L.pydyn_rl_potrf2(a.shape[0], _addr(a), a.shape[0])
    return np.triu(a), info


def rl_chol2inv(R):
    """``fmincon._chol2inv`` or None."""
    L = _lib if _tried else lib()
    if L is None or R.ndim != 2 or R.shape[0] != R.shape[1] or not R.size:
        return None
    a, w = np.array(np.triu(R), float, order="F"), np.empty(R.shape[0])
    return None if L.pydyn_rl_chol2inv(a.shape[0], _addr(a), _addr(w)) else np.ascontiguousarray(a)


def rl_null_rows(A):
    """``fmincon._null_rows_ref`` or None."""
    L = _lib if _tried else lib()
    m, n = A.shape
    if L is None or not 0 < m < n:
        return None
    a, vt, w = np.array(A, float, order="F"), np.empty((n, n), order="F"), np.empty(3 * n + 3 * m + 2)
    return None if L.pydyn_rl_null_rows(m, n, _addr(a), _addr(vt), _addr(w)) else np.ascontiguousarray(vt[m:, :])


def rl_sytd2(a):
    """``lapack_ref._dsytd2_upper``: ``(d, e, tau)`` with ``a`` overwritten, or None (``a`` unchanged)."""
    L = _lib if _tried else lib()
    n = a.shape[0]
    if L is None or n < 2:
        return None
    f, w = np.array(a, float, order="F"), np.empty(5 * n)
    p = _addr(w)
    if L.pydyn_rl_sytd2(n, _addr(f), p, p + 8 * n, p + 16 * n, p + 24 * n):
        return None
    a[:] = f
    return w[:n].copy(), w[n:2 * n - 1].copy(), w[2 * n:3 * n - 1].copy()


def rl_lasr(forward, z, col0, c, s):
    """``lapack_ref._dlasr_rv``: True when done."""
    L = _lib if _tried else lib()
    v, k = None if L is None else _any_view(z), len(c)
    if v is None or not 0 <= col0 <= z.shape[1] - k - 1 or not z.flags.writeable:
        return False
    c, s = _contiguous(c), _contiguous(s)
    L.pydyn_rl_lasr(int(forward), z.shape[0], k, *v, col0, _addr(c), _addr(s))
    return True


def pinf_pstar(mf, T, R, Q, col, threshold):
    """``kalman.compute_Pinf_Pstar`` (``_ckernels/regroup.c``, equal up to rounding): ``(Pstar, Pinf)`` or None."""
    L = _lib if _tried else lib()
    n = T.shape[0]
    if L is None or n > REGROUP_MAX or not L.pydyn_rg_level(-1) or not quick_ready():
        return None
    mf, col = np.ascontiguousarray(mf, np.int64), np.ascontiguousarray(col, np.int64)
    T, R, Q = [_contiguous(np.asarray(x, float)) for x in (T, R, Q)]
    k = Q.shape[0]
    if (T.shape != (n, n) or R.shape != (n, k) or Q.shape != (k, k) or mf.ndim != 1 or not mf.size or not 0 <= mf.min() <= mf.max() < n
            or not col.size or col.min() < 0 or col.max() >= n or np.any(np.diff(col) <= 0) or not all(np.isfinite(x).all() for x in (T, R, Q))):
        return None
    Ps, Pi = np.empty((n, n)), np.empty((n, n))
    if L.pydyn_rg_pinf_pstar(n, k, mf.size, col.size, _addr(mf), _addr(T), _addr(R), _addr(Q), _addr(col), threshold, _addr(Ps), _addr(Pi)):
        return None
    return Ps, Pi


def diffuse_stage(uni, Y, a, Pinf, Pstar, T, QQ, H, z, data_index, kalman_tol, diffuse_tol, log2pi):
    """``kalman.kalman_filter_d`` / ``univariate_kalman_filter_d`` with ``Z`` = rows ``z`` of the identity: ``(dlik, a, Pstar)``, or the
    status (1: singular, 2: a variance that is zero but for rounding, 3: the Python code has to run).  For the tests: an estimation calls
    ``pydyn_rg_lik``."""
    pp, smpl = Y.shape
    n = T.shape[0]
    Y, T, QQ, H = [np.ascontiguousarray(x, float) for x in (Y, T, QQ, H)]
    a, Pinf, Pstar, z = np.array(a, float), np.array(Pinf, float, order="C"), np.array(Pstar, float, order="C"), np.ascontiguousarray(z, np.int64)
    _sizes("diffuse_stage", a=(a, (n,)), Pinf=(Pinf, (n, n)), Pstar=(Pstar, (n, n)), T=(T, (n, n)), QQ=(QQ, (n, n)), H=(H, (pp, pp)), z=(z, (pp,)))
    if pp and not 0 <= z.min() <= z.max() < n:
        raise ValueError("diffuse_stage: an element of z is not the index of a state")
    obs, dlik, s = None if data_index is None else _obs_mask(data_index, smpl, pp), np.zeros(smpl), ctypes.c_int(0)
    st = lib().pydyn_rg_diffuse_stage(int(uni), n, pp, smpl, *[_addr(x) for x in (Y, a, Pinf, Pstar, T, QQ, H, z)], _ptr(obs), kalman_tol,
                                      diffuse_tol, log2pi, _addr(dlik), _byref(s))
    return st if st else (dlik[:s.value], a, Pstar)


def quick_ready():
    """Can :func:`quick_solution` run?"""
    L = lib()
    return L is not None and bool(_scipy_ready[0] or _scipy_lapack(L))


def quick_solution(n, k, vals, pos, qz_criterium, zero_threshold, is_state, ys, loggable):
    """``pydyn_rg_solution`` (``_ckernels/regroup.c``): ``(G, H)`` from the non-zeros of the Jacobian, ``(status, eig, counts,
    rcond)`` as :func:`first_order` when there is no solution, or None.  The caller has checked ``pos``;
    ``is_state``, ``loggable``: n bytes; ``ys``: n numbers (loglinear) or None."""
    if vals.shape != pos.shape:
        return None
    G, H = np.empty((n, n)), np.empty((n, k))
    eig, cnt = np.empty(4 * n + 1), (ctypes.c_int * 6)()
    p = _addr(eig)
    st = _lib.pydyn_rg_solution(n, k, vals.size, _addr(vals), _addr(pos), qz_criterium, zero_threshold, _addr(is_state),
                              None if ys is None else _addr(ys), _addr(loggable), _addr(G), _addr(H), p, cnt, p + 32 * n)
    if st == 0:
        return G, H
    if st == 1:
        return None
    ns, npred, nboth, nfwrd, sdim, cplx = cnt
    nd = npred + 2 * nboth + nfwrd
    return st, eig[:2 * nd].view(np.complex128).copy() if cplx else eig[:nd].copy(), (ns, npred, nboth, nfwrd, sdim), eig[4 * n]


class PlainLikelihood:
    """The steps of ``Estimation._minus_loglik`` after the first-order solution in one call, for the plain case (``pydyn_rg_lik`` in
    ``_ckernels/regroup.c``; the caller decides what is plain).  Holds what does not change between evaluations; ``key``: what it was made from."""

    def __init__(self, key, restrict, z, obs_decl, data, data_index, no_more_missing, restrict_columns):
        self.key = key
        i64 = lambda v: np.array(v, np.int64)             # noqa: E731 - copies: the compiled code trusts these sizes and positions
        self.r, self.z, self.od, self.data = i64(restrict), i64(z), i64(obs_decl), np.ascontiguousarray(data, float)
        self.smpl, self.pp = self.data.shape
        self.obs = None if data_index is None else _obs_mask(data_index, self.smpl, self.pp).copy()
        self.nmm = int(no_more_missing)
        n = self.r.size
        self.keep = np.zeros(2 + 3 * n * n)
        self.col = i64(restrict_columns)
        self.dp = ctypes.c_int(0)
        self.col_ok = self.col.size > 0 and self.col.min() >= 0 and self.col.max() < n and bool(np.all(np.diff(self.col) > 0))
        self.fixed = [_addr(x) for x in (self.r, self.z, self.od)]
        self.tail = _addr(self.data), None if self.obs is None else _addr(self.obs)
        self.keep_at, self.col_at = _addr(self.keep), _addr(self.col)
        self.top = max((int(v.max()) for v in (self.r, self.od) if v.size), default=0)
        self.ok = (lib() is not None and self.pp > 0 and 1 < n <= REGROUP_MAX and self.z.shape == self.od.shape == (self.pp,)
                   and 0 <= min(int(v.min()) for v in (self.r, self.z, self.od)) and int(self.z.max()) < n and lib().pydyn_rg_level(-1) > 0
                   and (_scipy_ready[0] or _scipy_lapack(lib())))

    def __call__(self, ys, G, H, Q, Hm, loglinear, kalman_tol, riccati_tol, threshold, cthr, harvey, presample, log2pi, a0=None,
                 diffuse_tol=None):
        """``(minus the log likelihood, densities)`` or None when the Python code has to run.  ``a0``: the state before the first
        period (all variables), or None: zero.  ``diffuse_tol``: lik_init = 3 with this diffuse_kalman_tol; ``dp.value`` is then the number of
        diffuse periods.  2: a variance that is zero but for rounding decides (Estimation._minus_loglik_ungrouped)."""
        n, k, pp = G.shape[0], H.shape[1], self.pp
        G, H, Q, Hm, ys = [_contiguous(x) for x in (G, H, Q, Hm, ys)]
        if (G.shape != (n, n) or H.shape != (n, k) or Q.shape != (k, k) or Hm.shape != (pp, pp) or ys.shape != (n,) or self.top >= n
                or not 0 <= presample < self.smpl):
            return None
        if a0 is not None:
            if a0.shape != (n,):
                return None
            a0 = np.ascontiguousarray(a0[self.r], float)
        if diffuse_tol is not None and not self.col_ok:
            return None
        out = np.empty(self.smpl + 1)
        p = _addr(out)
        self.dp.value = 0
        st = _lib.pydyn_rg_lik(n, k, self.r.size, pp, self.smpl, _addr(G), _addr(H), *self.fixed, _addr(ys), loglinear, _addr(Q), _addr(Hm),
                             *self.tail, self.nmm, kalman_tol, riccati_tol, threshold, cthr, harvey, presample, log2pi,
                             self.keep_at, p, p + 8 * self.smpl, None if a0 is None else _addr(a0),
                             *((None, 0, None, 0.0) if diffuse_tol is None else (_byref(self.dp), self.col.size, self.col_at, diffuse_tol)))
        if st:
            return 2 if st == 2 else None
        return float(out[-1]), out[:-1]


def _contiguous(x):
    """``x`` as a C-contiguous float64 array (itself when it is one)."""
    return x if type(x) is np.ndarray and x.dtype == np.float64 and x.flags.c_contiguous else np.ascontiguousarray(x, float)


def schur_sorted(a, threshold):
    """``kalman._schur_sorted`` of a float64 matrix of order >= 2: ``(T, U, k)``, or None when the Python code has to run."""
    L = _lib if _tried else lib()
    if L is None or not (_scipy_ready[0] or _scipy_lapack(L)):
        return None
    n = a.shape[0]
    s0, s1 = a.strides
    if a.dtype != np.float64 or a.shape != (n, n) or n < 2 or (s0 | s1) & 7 or s0 <= 0 or s1 <= 0:
        return None
    U, T = np.empty((n, n), order="F"), np.empty((n, n), order="F")
    k = ctypes.c_int(0)
    if L.pydyn_schur_sorted(n, _addr(a), s0 >> 3, s1 >> 3, threshold, _addr(U), _addr(T), _byref(k)):
        return None
    return T, U, k.value


def irf(G, y0, periods):
    """The loop of ``perturbation.FirstOrderSolution.irf``: (periods, n) with row 0 = ``y0`` and row t + 1 = ``G @`` row t, or None."""
    L = _lib if _tried else lib()
    n = y0.shape[0]
    v = _view(G) if L is not None and y0.ndim == 1 and y0.dtype == np.float64 and G.shape == (n, n) and n else None
    if v is None:
        return None
    y0, out = _contiguous(y0), np.empty((periods, n))
    L.pydyn_irf(n, periods, *v, _addr(y0), _addr(out))
    return out


def lyapunov_np(U, T, k, b, cthr):
    """The steps of ``kalman.lyapunov_symm`` after the Schur decomposition (``U``, ``T`` column-major), or None when the Python code has to run."""
    L = _lib if _tried else lib()
    if L is None:
        return None
    n = U.shape[0]
    s0, s1 = b.strides
    if (b.dtype != np.float64 or b.shape != (n, n) or T.shape != (n, n) or not (U.flags.f_contiguous and T.flags.f_contiguous)
            or (s0 | s1) & 7 or s0 <= 0 or s1 <= 0):
        return None
    x = np.empty((n, n))
    if REGROUP_MIN <= n <= REGROUP_MAX and _regroup() and not L.pydyn_rg_lyapunov(n, k, _addr(U), _addr(T), _addr(b), s0 >> 3, s1 >> 3, cthr, _addr(x)):
        return x                               # equal up to rounding (_ckernels/regroup.c)
    return None if L.pydyn_lyapunov_np(n, k, _addr(U), _addr(T), _addr(b), s0 >> 3, s1 >> 3, cthr, _addr(x)) else x


def _sizes(where, **shapes):
    """The compiled code reads as many numbers as the dimensions say: an array of another shape would be read out of bounds."""
    for name, (x, shape) in shapes.items():
        if x is not None and x.shape != shape:
            raise ValueError(f"{where}: {name} is {' x '.join(map(str, x.shape))}, expected {' x '.join(map(str, shape))}")


def _check(*arrs):
    for x in arrs:
        if x is not None and (x.dtype != np.float64 or not x.flags.c_contiguous):
            raise ValueError("kernel arrays must be C-contiguous float64")


def smoother_forward(T, Z, QQ, H, Y, di_list, kalman_tol, d, nk, a, P, atilde, v, iF, L, aK, PK, octave=False):
    """Stationary forward pass of ``smoother._smoother_multivariate`` for periods ``d``.., writing into
    its arrays. ``Y`` is (pp, smpl). Returns (status, failing period): status 0 or 422.  ``octave``: the pass of
    ``smoother._smoother_stationary_exact`` (Octave's products, ``rcond`` and ``inv``); status 3 then means that the Python code has to run."""
    _check(a, P, atilde, v, iF, L, aK, PK)
    pp, smpl = Y.shape
    mm = T.shape[0]
    c = lambda x: np.ascontiguousarray(x, dtype=float)
    ins = [c(T), c(Z), c(QQ), c(np.broadcast_to(H, (pp, pp))), c(Y.T if octave else np.nan_to_num(Y.T))]
    _sizes("smoother_forward", T=(ins[0], (mm, mm)), Z=(ins[1], (pp, mm)), QQ=(ins[2], (mm, mm)), a=(a, (smpl + 1, mm)),
           P=(P, (smpl + 1, mm, mm)), atilde=(atilde, (smpl, mm)), v=(v, (smpl, pp)), iF=(iF, (smpl, pp, pp)), L=(L, (smpl, mm, mm)))
    obs = _obs_mask(di_list, smpl, pp)
    tf = ctypes.c_int(-1)
    lb = lib()
    lb.pydyn_set_ref_matmul(int(octave))
    try:
        st = lb.pydyn_smoother_fwd(mm, pp, smpl, int(d), int(nk), int(PK is not None), *[_p(x) for x in ins],
                                   _p(obs, np.uint8), float(kalman_tol), *[_p(x) for x in (a, P, atilde, v, iF, L)],
                                   _ptr(aK), _ptr(PK), ctypes.byref(tf))
    finally:
        lb.pydyn_set_ref_matmul(0)
    return st, tf.value


def smoother_regrouped(T, Z, QQ, H, Y, di_list, kalman_tol, d, nk, a, P, atilde, v, iF, L, aK, PK, QRt, r, alphahat, etahat,
                       QQpath=None):
    """The stationary phase of ``smoother._smoother_multivariate`` in the faster order of ``_ckernels/regroup.c`` (equal up to rounding): 0,
    422, or None when the other kernels have to run.  With ``L`` None the backward pass runs too (it needs no ``L``, and the smoothed state
    uncertainty is not wanted); otherwise only the forward pass, which fills ``L``.  ``QQpath`` (smpl + 1, n, n): heteroskedastic_filter."""
    _check(a, P, atilde, v, iF, L, aK, PK, r, alphahat, etahat)
    pp, smpl = Y.shape
    n = T.shape[0]
    lb = lib()
    if lb.pydyn_rg_level(-1) == 0 or n > REGROUP_MAX or Z.shape != (pp, n) or np.count_nonzero(Z) != pp or not pp:
        return None
    z = np.argmax(Z, axis=1).astype(np.int64)
    if not np.all(Z[np.arange(pp), z] == 1.0):
        return None
    T, QQ, H, Yt, QRt = [np.ascontiguousarray(x, float) for x in (T, QQ, np.broadcast_to(H, (pp, pp)), np.nan_to_num(Y.T), QRt)]
    ne = QRt.shape[0]
    _sizes("smoother_regrouped", T=(T, (n, n)), QQ=(QQ, (n, n)), a=(a, (smpl + 1, n)), P=(P, (smpl + 1, n, n)), atilde=(atilde, (smpl, n)),
           v=(v, (smpl, pp)), iF=(iF, (smpl, pp, pp)), L=(L, (smpl, n, n)), aK=(aK, (nk, n, smpl + nk)), PK=(PK, (nk, n, n, smpl + nk)),
           QRt=(QRt, (ne, n)), r=(r, (smpl + 1, n)), alphahat=(alphahat, (smpl, n)), etahat=(etahat, (smpl, ne)))
    obs = _obs_mask(di_list, smpl, pp)
    if QQpath is not None:
        QQpath = np.ascontiguousarray(QQpath, float)
        _sizes("smoother_regrouped", QQpath=(QQpath, (smpl + 1, n, n)))
    st = lb.pydyn_rg_smoother_fwd(n, pp, smpl, int(d), int(nk), _addr(T), _addr(z), _addr(QQ), _ptr(QQpath), _addr(H), _addr(Yt), _addr(obs),
                                  float(kalman_tol), *[_addr(x) for x in (a, P, atilde, v, iF)], _ptr(L), _addr(aK), _ptr(PK))
    if st == 3:
        return None
    if st == 0 and L is None and lb.pydyn_rg_smoother_bwd(n, pp, ne, smpl, int(d), _addr(T), _addr(z), _addr(obs),
                                                          *[_addr(x) for x in (iF, v, a, P, QRt, r, alphahat, etahat)]):
        return None
    return st


def smoother_backward(Z, di_list, iF, v, L, a, P, QRt, d, r, N, alphahat, etahat, V, octave=False):
    """Backward pass of ``smoother._smoother_multivariate`` (``octave``: of ``_smoother_stationary_exact``) for periods ``smpl - 1``
    down to ``d``."""
    _check(iF, v, L, a, P, r, N, alphahat, etahat, V)
    smpl, pp = v.shape
    mm = L.shape[1]
    Zc, QRt = np.ascontiguousarray(Z, float), np.ascontiguousarray(QRt, float)
    _sizes("smoother_backward", Z=(Zc, (pp, mm)), iF=(iF, (smpl, pp, pp)), L=(L, (smpl, mm, mm)), a=(a, (smpl + 1, mm)),
           P=(P, (smpl + 1, mm, mm)), QRt=(QRt, (QRt.shape[0], mm)), r=(r, (smpl + 1, mm)), N=(N, (smpl + 1, mm, mm)),
           alphahat=(alphahat, (smpl, mm)), etahat=(etahat, (smpl, QRt.shape[0])), V=(V, (smpl, mm, mm)))
    obs = _obs_mask(di_list, smpl, pp)
    lb = lib()
    lb.pydyn_set_ref_matmul(int(octave))
    try:
        lb.pydyn_smoother_bwd(mm, pp, QRt.shape[0], smpl, int(d), int(N is not None), _p(Zc), _p(obs, np.uint8),
                              *[_p(x) for x in (iF, v, L, a, P, QRt, r)], _ptr(N), _p(alphahat), _p(etahat), _ptr(V))
    finally:
        lb.pydyn_set_ref_matmul(0)


def ola_inv_det_rcond(F, want_inv, shared_type):
    """``octave_la.inv_det_rcond`` of a square float64 matrix ``F`` in C order (``_ckernels/octave_la.c``): ``(rcond, det, inv)``, or None
    when the Python code has to run (see ``pydyn_ola_idr``)."""
    L = _lib if _tried else lib()
    if L is None:
        return None
    n = F.shape[0]
    out = np.empty(2)
    iF = np.empty((n, n)) if want_inv else None
    p = _addressof(_c_char.from_buffer(out))
    st = L.pydyn_ola_idr(n, _p(F), int(bool(want_inv)), int(bool(shared_type)), p, p + 8, _p(iF) if want_inv else None)
    if st == 0:
        return None
    return out[0], out[1], iF if st == 1 else None


def _view(a):
    """(pointer, row stride, column stride) of a 2-D float64 array as numpy sees it, or None if a stride is not a
    positive multiple of the item size (the caller then uses the Python code)."""
    if a.dtype != np.float64 or a.ndim != 2:
        return None
    s0, s1 = a.strides
    if a.size and (s0 <= 0 or s1 <= 0 or s0 % 8 or s1 % 8):
        return None
    if a.size and min(a.shape) > 1 and 8 not in (s0, s1):
        return None             # neither rows nor columns contiguous: numpy copies such operands before calling BLAS
    return a.__array_interface__["data"][0], s0 // 8 if a.shape[0] > 0 else 1, s1 // 8 if a.shape[1] > 0 else 1


def simulate(order, pruning, ys, ov, sv, ipred, mats, shocks, y0):
    """The recursion of ``simulate.simulate_batch`` at order 1 or 2: ``mats`` are the views numpy multiplies by
    (ghx.T, ghu.T and at order 2 ghxx.T, ghuu.T, ghxu.T and ghs2); ``shocks`` (R, T, n_exo), ``y0`` (R, n). Returns
    None when an array has a layout the kernel does not take."""
    R, T, ne = shocks.shape
    gx, gu = mats[0], mats[1]
    n, nx = gx.shape[1], gx.shape[0]
    views = [_view(m) for m in mats[:5]] if order == 2 else [_view(gx), _view(gu)] + [(0, 1, 1)] * 3
    if any(v is None for v in views):
        return None
    c = lambda x: np.ascontiguousarray(x, dtype=float)
    ov, sv, ipred = (np.ascontiguousarray(i, np.int64) for i in (ov, sv, ipred))
    ys_ov, ys_sv = c(ys[ov]), c(ys[sv])
    cst = c(ys_ov + 0.5 * mats[5]) if order == 2 else ys_ov
    shocks = c(shocks)
    x0 = c(y0[:, sv] - ys[sv])
    out = np.empty((R, T, n))
    flat = [v for view in views for v in view]
    lib().pydyn_simulate(int(order), int(bool(pruning)), R, T, n, nx, ne, _p(ys_ov), _p(ys_sv), _p(cst),
                         _p(ov, np.int64), _p(sv, np.int64), _p(ipred, np.int64), *flat, _p(shocks), _p(x0), _p(out))
    return out


def state_path2(mats, cst, yss, y0, ex, pruning):
    """The path (ns, T + 1) of ``nonlinear_estimation._state_path``: ``mats`` = ghx, ghu, 0.5*ghxx, 0.5*ghuu, ghxu.  None without the
    kernels or for a layout they do not take."""
    lb = lib()
    if lb is None:
        return None
    views = [_view(m) for m in mats]
    if any(v is None for v in views):
        return None
    c = lambda x: np.ascontiguousarray(x, dtype=float)      # noqa: E731
    out = np.empty((len(ex) + 1, len(y0)))
    out[0] = y0
    cst, yss, ex, M = c(cst), c(yss), c(ex), np.array(views, np.int64).reshape(-1)
    lb.pydyn_state_path2(len(y0), ex.shape[1], len(ex), int(bool(pruning)), *(a.__array_interface__["data"][0] for a in (M, cst, yss, ex, out)))
    return np.ascontiguousarray(out.T)


def varexo_det_sim(mats, order, L, n0, ns, yss, hs2, ex, ud, y0):
    """The recursion of ``varexo_det.simulate`` for the paths ``ex`` (R, T, n_exo): ``mats`` in the order the kernel takes them,
    ``ud`` (T + 1, n_exo_det) deviations, ``y0`` the initial state, all in decision-rule order.  Returns (R, T + 1, n), or None without
    the kernels or for an array with a layout they do not take."""
    lb = lib()
    if lb is None:
        return None
    views = [_view(m) for m in mats]
    if any(v is None for v in views):
        return None
    c = lambda x: np.ascontiguousarray(x, dtype=float)      # noqa: E731
    R, T, nu = ex.shape
    n = len(yss)
    out = np.empty((R, T + 1, n))
    out[:, 0] = y0
    yss, hs2, ex, ud = c(yss), c(hs2), c(ex), c(ud)
    M = np.array(views, np.int64).reshape(-1)
    lb.pydyn_varexo_det_sim(R, T, n, n0, ns, nu, ud.shape[1], L, int(order), *(a.__array_interface__["data"][0] for a in (M, yss, hs2, ex, ud, out)))
    return out


def bk_filter(w, y2, K):
    """The loop of ``moments.baxter_king_filter`` (``y2``: T x nv)."""
    T, nv = y2.shape
    out = np.empty((T - 2 * K, nv))
    w, y2 = np.ascontiguousarray(w, float), np.ascontiguousarray(y2, float)
    lib().pydyn_bk_filter(T, nv, K, _p(w), _p(y2), _p(out))
    return out


def conditional_lik(Ytild, Ttild, T, R, Lq, cst, pre, octave=False):
    """The loop of ``Estimation._conditional_minus_loglik`` (``Lq``: the lower Cholesky factor whose transpose is iQc); ``octave``: of
    ``_conditional_minus_loglik_octave``."""
    pp, smpl = Ytild.shape
    n = T.shape[0]
    c = lambda x: np.ascontiguousarray(x, dtype=float)
    arrs = [c(Ytild), c(Ttild), c(T), c(R), c(Lq)]
    llik = np.zeros(smpl)
    _sizes("conditional_lik", Ttild=(arrs[1], (pp, n)), T=(arrs[2], (n, n)), R=(arrs[3], (n, pp)), Lq=(arrs[4], (pp, pp)))
    L = lib()
    L.pydyn_set_ref_matmul(int(octave))
    try:
        L.pydyn_conditional_lik(pp, n, smpl, int(pre), *[_p(x) for x in arrs], float(cst), _p(llik))
    finally:
        L.pydyn_set_ref_matmul(0)
    return llik


_lyap_ready = [False]


def _set_lapack(L, lap):
    """Hand the routines of the reference LAPACK (``lap``) to the kernels."""
    f = lambda *names: [ctypes.cast(getattr(lap, s_), _vp) for s_ in names]           # noqa: E731
    L.pydyn_lyap_set_lapack(*f("dtrtrs_", "dgetrf_", "dgetrs_", "dpotrf_", "dpotrs_"))
    L.pydyn_oct_set_lapack(*f("dgecon_", "dpocon_", "dtrcon_"), *(f("dgetrf2_") if hasattr(lap, "dgetrf2_") else [None]))
    _lyap_ready[0] = True


_OCT_TYPE = {None: -1, "upper": 0, "lower": 1, "hermitian": 2, "full": 3}


def oct_solve(lap, A, trans, typ, X=None):
    """Octave's ``A \\ X`` (``A' \\ X``) in place for a square float64 matrix and a column-major right-hand side, or its ``rcond (A)`` (``X``
    None), with the reference LAPACK ``lap``: the list of the condition estimates to warn about (``rcond``: the estimate), or None when
    the Python code has to run (no kernels, or a zero pivot)."""
    L = _lib if _tried else lib()
    if L is None:
        return None
    if not _lyap_ready[0]:
        _set_lapack(L, lap)
    a0, a1 = A.strides
    if (a0 | a1) & 7 or typ not in _OCT_TYPE:
        return None
    rc = np.empty(2)
    k = L.pydyn_oct_solve(A.shape[0], 0 if X is None else X.shape[1], _addr(A), a0, a1, 1 if trans else 0, _OCT_TYPE[typ],
                          None if X is None else _addr(X), _addr(rc))
    return None if k < 0 else rc[:k].tolist()


def ms_gibbs(lap, k, fss, q, UT, Tinv, b, A0, iters, skip, normals, uniforms, out, const):
    """``pydyn.ms_sbvar._gibbs``: ``iters`` sweeps of the Gibbs sampler (``_ckernels/ms_gibbs.c``; matrices column-major, ``A0`` and ``out``
    are written).  Returns how many were done; None without kernels."""
    L = _lib if _tried else lib()
    if L is None:
        return None
    if not _lyap_ready[0]:
        _set_lapack(L, lap)
    f = [ctypes.cast(getattr(lap, s_), _vp) for s_ in ("dgetrf_", "dgeqrf_", "dorgqr_")]
    return L.pydyn_ms_gibbs(A0.shape[0], k, fss, q.ctypes.data, UT.ctypes.data, Tinv.ctypes.data, b.ctypes.data, A0.ctypes.data, iters, skip,
                            normals.ctypes.data, uniforms.ctypes.data, out.ctypes.data, const.ctypes.data, *f)


def lyap_loop(T, B, cthr):
    """The back substitution of ``lyapunov_symm.m`` in Octave's arithmetic (``_ckernels/octave_la.c``): ``x`` (n x n), or
    None when the kernel or the reference LAPACK is not available or Octave's least-squares fallback is needed."""
    L = lib()
    if L is None:
        return None
    from . import reflapack as _rl
    if not _rl.available():
        return None
    if not _lyap_ready[0]:
        _set_lapack(L, _rl._LIBS[1])
    n = T.shape[0]
    Tf = np.asfortranarray(T, dtype=float)
    Bf = np.asfortranarray(B, dtype=float)
    X = np.zeros((n, n), order="F")
    st = L.pydyn_lyap_loop(n, Tf.ctypes.data, Bf.ctypes.data, X.ctypes.data, float(cthr))
    return None if st else X


def discretion(A00, A11, A22, A33, A44, WW, Q, H0, F0, beta, tol, maxit):
    """The default-mode loop of ``optimal_policy.discretionary_policy_engine`` (``_ckernels/perturbation.c``, the same bits):
    ``(rcode, iterations, H1, F1, A3DPD, Dinv)``, or None when the Python code has to run."""
    L = lib()
    if L is None:
        return None
    n, m = A00.shape[0], Q.shape[0]
    arrays = [(A00, (n, n)), (A11, (n, n)), (A22, (n, n)), (A33, (n, m)), (A44, (n, m)), (WW, (n, n)), (Q, (m, m))]
    if n == 0 or m == 0 or H0.shape != (n, n) or F0.shape != (m, n) \
            or any(a.shape != shape or a.dtype != np.float64 or not a.flags.c_contiguous for a, shape in arrays + [(H0, (n, n)), (F0, (m, n))]):
        return None
    H, F = H0.copy(), F0.copy()
    A3DPD, Dinv, it = np.empty((m, n)), np.empty((n, n)), ctypes.c_int()
    code = L.pydyn_discretion(n, m, *[a.ctypes.data for a, _ in arrays], float(beta), float(tol), int(maxit), H.ctypes.data,
                              F.ctypes.data, A3DPD.ctypes.data, Dinv.ctypes.data, ctypes.byref(it))
    return None if code == 0 else (code, it.value, H, F, A3DPD, Dinv)


def np_solve(a, b):
    """``numpy.linalg.solve(a, b)`` (``a`` n x n, ``b`` a vector or n x k) through numpy's own OpenBLAS ``dgesv`` from C
    (``_ckernels/kalman.c``): the same bits, without numpy's per-call Python overhead.  None when the kernels are not available, an
    operand is not a plain float64 array of the supported shapes, or ``a`` is singular (``numpy.linalg.solve`` then raises)."""
    L = lib()
    if L is None or a.dtype != np.float64 or b.dtype != np.float64 or a.ndim != 2 or a.shape[0] != a.shape[1] or b.ndim not in (1, 2):
        return None
    n = a.shape[0]
    b2 = b.reshape(-1, 1) if b.ndim == 1 else b
    if n == 0 or b2.shape[0] != n or b2.shape[1] == 0 or any(x % 8 or x <= 0 for x in a.strides + b2.strides):
        return None
    out = np.empty((n, b2.shape[1]))
    if L.pydyn_np_solve(n, b2.shape[1], a.ctypes.data, a.strides[0] // 8, a.strides[1] // 8, b2.ctypes.data,
                        b2.strides[0] // 8, b2.strides[1] // 8, out.ctypes.data):
        return None
    return out.reshape(n) if b.ndim == 1 else out


_scipy_ready = [None]


def _scipy_lapack(L):
    """Hand the routines of scipy's LAPACK, those ``scipy.linalg.lapack`` wraps, to the kernels (once); False when scipy does not give
    them with 32-bit integers."""
    if _scipy_ready[0] is None:
        try:
            from scipy.linalg import cython_lapack
            name, ptr = ctypes.pythonapi.PyCapsule_GetName, ctypes.pythonapi.PyCapsule_GetPointer
            name.restype, name.argtypes, ptr.restype, ptr.argtypes = ctypes.c_char_p, [ctypes.py_object], _vp, [ctypes.py_object, ctypes.c_char_p]
            fs = []
            for f in ("dgeqrf", "dormqr", "dgges", "dgetrf", "dgecon", "dgetrs", "dtrtrs", "dgees", "dlagv2", "dlag2"):
                cap = cython_lapack.__pyx_capi__[f]
                sig = name(cap)
                if (b" *, int *)" not in sig[-12:] and f not in ("dlagv2", "dlag2")) or b"int64" in sig or b"long" in sig:
                    raise ImportError("scipy's LAPACK has 64-bit integers")
                fs.append(ptr(cap, sig))
            L.pydyn_set_scipy_lapack(*fs[:8])
            L.pydyn_set_scipy_lapack2(*fs[8:])
            _scipy_ready[0] = True
        except (ImportError, AttributeError, KeyError):
            if os.environ.get("PYDYN_CKERNEL") == "1":
                raise
            _scipy_ready[0] = False
    return _scipy_ready[0]


def _addr_strides(x):
    """(address, strides in elements) of a 2-D float64 array of any layout with positive strides, or None."""
    s0, s1 = x.strides
    if x.dtype != np.float64 or (s0 | s1) & 7 or s0 < 0 or s1 < 0:
        return None
    return x.__array_interface__["data"][0], s0 >> 3, s1 >> 3


def first_order(fm, f0, fp, fu, lag, lead, qz_criterium, zero_threshold, want_gx=True, jac=None):
    """The QZ branch of ``perturbation._solve_reduced`` (``_ckernels/perturbation.c``): ``(status, G, H, eig, gx, counts, rcond)`` with
    ``counts`` = (nstatic, npred, nboth, nfwrd, sdim), or None when the Python code has to run.  ``lag``, ``lead``: boolean arrays, or
    None to read them off the non-zero columns of ``fm`` and ``fp``.  status 0: solved; 2: an eigenvalue 0/0; 3: Blanchard-Kahn conditions; 5: rank
    condition.  ``jac``: the array ``[fm f0 fp fu]`` whose views the four matrices are, if there is one."""
    L = _lib if _tried else lib()
    if L is None or not (_scipy_ready[0] or _scipy_lapack(L)):
        return None
    n = f0.shape[0]
    if n == 0 or f0.shape != (n, n) or fm.shape != (n, n) or fp.shape != (n, n) or fu.ndim != 2 or fu.shape[0] != n:
        return None
    k = fu.shape[1]
    if jac is not None and jac.dtype == np.float64 and jac.flags.c_contiguous and jac.shape == (n, 3 * n + k):
        p, c = _addr(jac), 3 * n + k
        a = (p, c, 1, p + 8 * n, c, 1, p + 16 * n, c, 1, p + 24 * n, c, 1)
    else:
        a = []
        for x in (fm, f0, fp, fu):
            v = _addr_strides(x)
            if v is None:
                return None
            a += v
    if lag is not None:
        lag, lead = np.ascontiguousarray(lag, np.uint8), np.ascontiguousarray(lead, np.uint8)
        if lag.shape != (n,) or lead.shape != (n,):
            return None
    G, H = np.empty((n, n)), np.empty((n, k))
    buf = np.empty(4 * n + 1 + n * n)
    cnt = (ctypes.c_int * 6)()
    p = _addressof(_c_char.from_buffer(buf))
    st = L.pydyn_first_order(n, k, *a, _ptr(lag), _ptr(lead), qz_criterium, zero_threshold, _addr(G), _addr(H), p + 8 * (4 * n + 1), p, cnt,
                             p + 32 * n, _regroup())
    if st == 1:
        return None
    ns, npred, nboth, nfwrd, sdim, cplx = cnt
    nd = npred + 2 * nboth + nfwrd
    eig = buf[:2 * nd].view(np.complex128).copy() if cplx else buf[:nd].copy()
    gx = None
    if want_gx and st == 0:
        sp, sf = npred + nboth, nboth + nfwrd
        gx = buf[4 * n + 1:4 * n + 1 + sf * sp].reshape((sf, sp), order="F").copy(order="F")
    return st, G, H, eig, gx, (ns, npred, nboth, nfwrd, sdim), buf[4 * n]


def mt_init_by_array(key):
    """MT19937 state (624 uint32 words) after ``init_by_array(key)`` of Matsumoto and Nishimura (``_ckernels/kalman.c``), or None
    without the compiled kernels; ``key``: a non-empty list of Python ints in [0, 2^32)."""
    L = lib()
    if L is None or not key:
        return None
    k = np.array(key, dtype=np.uint32)
    out = np.empty(624, dtype=np.uint32)
    L.pydyn_mt_init_by_array(len(k), k.ctypes.data, out.ctypes.data)
    return out


#: the order of ``LIBM_FN`` in ``_ckernels/libm_vec.c``
LIBM_NAMES = ("exp", "log", "log10", "log2", "cbrt", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh",
              "acosh", "atanh", "erf", "erfc", "log1p", "expm1")
LIBM_ID = {n: i for i, n in enumerate(LIBM_NAMES)}


def libm_vec(name, x):
    """``(out, nbad)``: the C library function ``name`` (a key of ``LIBM_ID``) of every element of the non-empty float64 array
    ``x``, as ``math.<name>`` evaluates each element, in a compiled loop; ``nbad`` counts the elements for which ``math`` raises
    (NaN result for a non-NaN argument, infinite result for a finite argument), whose ``out`` entries are the C library's raw
    results.  None without the compiled kernels (or for an array that is not float64)."""
    L = _lib if _tried else lib()
    if L is None or x.dtype != np.float64:
        return None
    fn = LIBM_ID.get(name)
    if fn is None:
        return None
    if not x.flags.c_contiguous:
        x = np.ascontiguousarray(x)
    out = np.empty(x.shape)
    try:                                    # the data addresses (from_buffer is several times faster than ``.ctypes.data``)
        px = _addressof(_c_double.from_buffer(x))
    except (TypeError, ValueError):         # a read-only array
        px = x.__array_interface__["data"][0]
    nbad = L.pydyn_libm_vec(fn, x.size, px, _addressof(_c_double.from_buffer(out)))
    return out, nbad


#: arrays of at most this many elements keep the Python loops of the callers (the compiled call costs about a dozen elements)
LIBM_MIN = 12


def libm_array(name, x):
    """``libm_vec`` for the callers outside this module: None (Python loop) for a small array or when the kernels are missing."""
    if x.size <= LIBM_MIN:
        return None
    try:
        return libm_vec(name, x)
    except Exception:
        if os.environ.get("PYDYN_CKERNEL") == "1":
            raise
        return None


def pow_vec(x, y):
    """``(out, nbad)``: the C library's ``pow`` of every pair, as ``math.pow`` evaluates it (``nbad``: pairs it raises on), for a
    float64 array ``x`` and a float64 array of the same shape or a Python float ``y``.  None without the kernels."""
    L = _lib if _tried else lib()
    if L is None or x.dtype != np.float64:
        return None
    if not x.flags.c_contiguous:
        x = np.ascontiguousarray(x)
    if isinstance(y, np.ndarray):
        if y.dtype != np.float64 or y.shape != x.shape:
            return None
        if not y.flags.c_contiguous:
            y = np.ascontiguousarray(y)
        stride = 1
    else:
        y = np.array([y], dtype=np.float64)
        stride = 0
    out = np.empty(x.shape)
    nbad = L.pydyn_pow_vec(x.size, x.__array_interface__["data"][0], y.__array_interface__["data"][0], stride,
                           out.__array_interface__["data"][0])
    return out, nbad


def log_vec(x):
    """The C library's ``log`` of every element of a float array (``_ckernels/kalman.c``): positive arguments give ``log``, zero
    ``-Inf``, anything else NaN.  None without the compiled kernels."""
    L = lib()
    if L is None:
        return None
    if x.dtype != np.float64 or not x.flags.c_contiguous:
        return None                           # keep the layout of the Python loop's result
    out = np.empty_like(x)
    L.pydyn_log_vec(x.size, x.ctypes.data, out.ctypes.data)
    return out


def lyap_backsub_np(ST, B, nk, exact_zero, cthr):
    """``kalman._lyap_backsub`` on numpy's arithmetic (``_ckernels/kalman.c``, ``pydyn_lyap_backsub_np``), bit for bit: ``X`` (n x n),
    or None when the kernels are not available, an operand has a layout the kernel does not take, or a solve is singular (the
    Python function then runs and raises numpy's error)."""
    L = lib()
    if L is None:
        return None
    ST = np.asarray(ST)
    B = np.asarray(B)
    if ST.dtype != np.float64 or B.dtype != np.float64 or ST.ndim != 2 or B.ndim != 2:
        return None
    n = ST.shape[0]
    if n == 0 or ST.shape[1] != n or B.shape[0] < n or B.shape[1] < n:
        return None
    sz = 8
    if any(x % sz or x <= 0 for x in ST.strides + B.strides):
        return None
    X = np.zeros((n, n))
    if REGROUP_MIN <= n <= REGROUP_MAX and _regroup() and not L.pydyn_rg_lyap_backsub(
            n, int(nk), ST.ctypes.data, ST.strides[0] // sz, ST.strides[1] // sz, B.ctypes.data, B.strides[0] // sz, B.strides[1] // sz,
            X.ctypes.data, int(bool(exact_zero)), float(cthr)):
        return X                               # equal up to rounding (_ckernels/regroup.c)
    st = L.pydyn_lyap_backsub_np(n, int(nk), ST.ctypes.data, ST.strides[0] // sz, ST.strides[1] // sz, B.ctypes.data,
                                 B.strides[0] // sz, B.strides[1] // sz, X.ctypes.data, int(bool(exact_zero)), float(cthr))
    return None if st else X


def lssi2(yhat, epsilon, ghx, ghu, constant, ghxx, ghuu, ghxu, yhat_=None, ss=None):
    """Dynare's local_state_space_iteration_2 MEX in its order of operations: ``y`` or ``(y, y_)``; None without the compiled kernels.
    ``pydyn_lssi2`` (``_ckernels/kalman.c``) has the MEX file's loops, ``pydyn_lssi2_vec`` (``_ckernels/particle.c``) treats several
    particles at a time."""
    L = lib()
    if L is None:
        return None
    F = lambda a: np.asfortranarray(np.asarray(a, float))           # noqa: E731
    yhat, epsilon, ghx, ghu, ghxx, ghuu, ghxu = (F(a) for a in (yhat, epsilon, ghx, ghu, ghxx, ghuu, ghxu))
    constant = np.ascontiguousarray(np.asarray(constant, float).ravel())
    m, n = ghx.shape
    q, s = epsilon.shape
    if yhat.shape != (n, s) or ghu.shape != (m, q) or ghxx.shape != (m, n * n) or ghuu.shape != (m, q * q) \
            or ghxu.shape != (m, n * q) or constant.size != m:
        return None
    y = np.empty((m, s), order="F")
    y_ = None
    if yhat_ is not None:
        yhat_ = F(yhat_)
        ss = np.ascontiguousarray(np.asarray(ss, float).ravel())
        if yhat_.shape != (n, s) or ss.size != m or n < q:
            return None
        y_ = np.empty((m, s), order="F")
    pr = yhat_ is not None
    L.pydyn_lssi2_vec(m, n, q, s, _addr(yhat), _addr(yhat_) if pr else None, _addr(epsilon), _addr(ghx), _addr(ghu), _addr(constant),
                      _addr(ghxx), _addr(ghuu), _addr(ghxu), _addr(ss) if pr else None, _addr(y), _addr(y_) if pr else None)
    return (y, y_) if pr else y


_kron_layouts: dict = {}


def _kron_layout(a_shape, a_f, b_shape, b_f):
    """The memory layout numpy gives ``nonlinear_filters._kron_cols(a, b)`` of two contiguous arrays (``_f``: by columns): 1 by columns, 0 by
    rows, None neither.  numpy is asked, once per combination: the layout decides which BLAS call the product with it becomes."""
    key = a_shape, a_f, b_shape, b_f
    if key not in _kron_layouts:
        from .nonlinear_filters import _kron_cols
        if len(_kron_layouts) > 1000:
            _kron_layouts.clear()
        f = _kron_cols(np.zeros(a_shape, order="F" if a_f else "C"), np.zeros(b_shape, order="F" if b_f else "C")).flags
        _kron_layouts[key] = 0 if f.c_contiguous else 1 if f.f_contiguous else None
    return _kron_layouts[key]


_context_kept = [None, None]


def _lssi2_context(mats, constant, ss, N):
    """:func:`_new_lssi2_context`, kept for the next call with the same arrays (the periods of a filter); the caller gets its own copy of the
    numbers."""
    args = (*mats, constant, ss)
    old, out = _context_kept
    if old is None or old[1] != N or not all(map(_is, old[0], args)):
        out = _new_lssi2_context(mats, constant, ss, N)
        if out is None or out[1][1] is not constant or out[1][2] is not ss:         # (a copy would not follow a change of the original)
            return out
        _context_kept[:] = (args, N), out
    return out[0].copy(), out[1], out[2]


def _new_lssi2_context(mats, constant, ss, N):
    """``(context, arrays to keep alive, doubles of work space used by pydyn_lssi2_np)`` of ``_ckernels/particle.c`` without the layouts of
    the Kronecker products (``context[21:24]``) and the work space (``context[24]``), or None."""
    m, n = mats[0].shape
    q = mats[1].shape[1]
    views = [_view(M) if type(M) is np.ndarray else None for M in mats]
    if None in views or not (m and n and q and N) or N * max(n * n, q * q) >= 2 ** 31:
        return None
    if [M.shape for M in mats] != [(m, n), (m, q), (m, n * n), (m, q * q), (m, n * q)]:
        return None
    constant = _contiguous(constant)
    ss = None if ss is None else _contiguous(ss)
    if constant.shape != (m,) or (ss is not None and ss.shape != (m,)):
        return None
    c = np.array([m, n, q, N] + [v[0] for v in views] + [v[1] for v in views] + [v[2] for v in views]
                 + [_addr(constant), 0 if ss is None else _addr(ss), 0, 0, 0, 0], np.int64)
    return c, (mats, constant, ss), (max(n * n, q * q) + m + 2 * max(n, q) + 1) * N


def lssi2_np(yhat, epsilon, ghx, ghu, constant, ghxx, ghuu, ghxu, yhat_=None, ss=None):
    """``nonlinear_filters.local_state_space_iteration_2`` in numpy's arithmetic (``_ckernels/particle.c``): ``y`` or ``(y, y_)``, or None when
    the Python code has to run (no kernels, arrays of another type or layout)."""
    L = _lib if _tried else lib()
    if L is None:
        return None
    arrs = (yhat, epsilon) if yhat_ is None else (yhat, epsilon, yhat_)
    for x in arrs:
        if type(x) is not np.ndarray or x.dtype != np.float64 or x.ndim != 2 or not x.flags.forc:
            return None
    n, N = yhat.shape
    q = epsilon.shape[0]
    if (n, q) != (ghx.shape[1], ghu.shape[1]) or epsilon.shape[1] != N or (yhat_ is not None and yhat_.shape != (n, N)):
        return None
    out = _lssi2_context((ghx, ghu, ghxx, ghuu, ghxu), constant, None if yhat_ is None else ss, N)
    if out is None:
        return None
    c, keep, nw = out
    yf, ef = not (yhat if yhat_ is None else yhat_).flags.c_contiguous, not epsilon.flags.c_contiguous
    k = _kron_layout((n, N), yf, (n, N), yf), _kron_layout((q, N), ef, (q, N), ef), _kron_layout((n, N), yf, (q, N), ef)
    if None in k:
        return None
    work = np.empty(nw)
    c[21:24], c[24] = k, _addr(work)
    m = ghx.shape[0]
    y, y_ = np.empty((m, N)), None if yhat_ is None else np.empty((m, N))
    L.pydyn_lssi2_np(_addr(c), *_view(yhat), *(_view(yhat_) if yhat_ is not None else (None, 1, 1)), *_view(epsilon), _addr(y),
                     None if yhat_ is None else _addr(y_))
    return y if yhat_ is None else (y, y_)


class ParticleStep:
    """The steps of a particle filter at order 2 (``_ckernels/particle.c``) for one model and number of particles; the arrays that do not
    change are looked at once.  Made by :func:`particle_step`."""

    def __init__(self, L, rf, N, Qc, octave, pruning, context):
        self.L, self.N, self.octave, self.pruning = L, N, int(octave), pruning
        self.c, self.keep, nw = context
        self.m, self.n, self.q = (int(x) for x in self.c[:3])
        self.work = np.empty(nw + (2 * self.n + self.q) * N)
        self.c[24] = _addr(self.work)
        self.ssv = _contiguous(rf.state_variables_steady_state)
        self.Qc = Qc
        self.head = _addr(self.c), self.octave, *_view(Qc)
        n, q = self.n, self.q
        # eps = Qc @ z is by rows; the states by rows or by columns
        self.kf = [(_kron_layout((n, N), f, (n, N), f), _kron_layout((q, N), False, (q, N), False), _kron_layout((n, N), f, (q, N), False))
                   for f in (False, True)]

    def move(self, z, X, X1):
        """``iterate_law_of_motion(X, Qc @ z, rf, pruning, X1)``, or None."""
        n, N = self.n, self.N
        f = X.flags
        byrow = f.c_contiguous
        k = self.kf[0 if byrow else 1]
        if (z.shape != (self.q, N) or z.dtype != np.float64 or X.shape != (n, N) or X.dtype != np.float64 or not f.forc or None in k
                or (X1 is not None) != self.pruning):
            return None
        vz = _view(z)
        if vz is None:
            return None
        if X1 is not None and (X1.shape != (n, N) or X1.dtype != np.float64 or not X1.flags.forc or X1.flags.c_contiguous != byrow):
            return None
        self.c[21:24] = k
        order = "F" if self.octave else "C"
        y = np.empty((self.m, N), order=order)
        y1 = None if X1 is None else np.empty((self.m, N), order=order)
        self.L.pydyn_pf_move(*self.head, *vz, _addr(self.ssv), _addr(X), None if X1 is None else _addr(X1), int(byrow), _addr(y),
                             None if y1 is None else _addr(y1))
        return y, y1


def particle_step(rf, N, Qc, octave, pruning):
    """A :class:`ParticleStep`, or None when the Python code has to run."""
    L = _lib if _tried else lib()
    if L is None or rf.order != 2 or rf.use_k_order_solver or N < 2 or N >= 2 ** 31:
        return None
    mats = rf.ghx, rf.ghu, rf.ghxx, rf.ghuu, rf.ghxu
    if any(type(M) is not np.ndarray or M.dtype != np.float64 or M.ndim != 2 for M in mats):
        return None
    q, n = rf.ghu.shape[1], rf.ghx.shape[1]
    if octave:
        if pruning and n < q:
            return None
        mats = tuple(np.asfortranarray(M) for M in mats)
    if type(Qc) is not np.ndarray or Qc.shape != (q, q) or _view(Qc) is None or rf.state_variables_steady_state.shape != (n,):
        return None
    context = _lssi2_context(mats, rf.constant, rf.steadystate, N)
    return None if context is None else ParticleStep(L, rf, N, Qc, octave, pruning, context)


def pf_weigh(y, Yt, mf1, H, cst, octave, work):
    """``lnw, max(lnw)`` of the prediction errors ``Yt - y[mf1]`` (H: their covariance, ``cst`` its constant), or None when the Python code
    has to run.  ``work``: room for 2 p N."""
    L = _lib if _tried else lib()
    if L is None or y.dtype != np.float64 or y.ndim != 2 or Yt.dtype != np.float64 or H.dtype != np.float64:
        return None
    p, N = len(mf1), y.shape[1]
    vy, vH = _addr_strides(y), _addr_strides(H)
    if vy is None or vH is None or Yt.shape != (p,) or H.shape != (p, p) or not p or not N:
        return None
    if p > 7 and not y.flags.c_contiguous:
        return None                             # numpy may add up the errors of a particle in pairs
    mf1 = np.ascontiguousarray(mf1, np.int64)
    if octave and p > 1 and not _lyap_ready[0]:
        from . import reflapack as _rl
        _set_lapack(L, _rl._LIBS[1])
    Yt = _contiguous(Yt)
    lnw = np.empty(N)
    d = _c_double()
    if L.pydyn_pf_weigh(int(octave), p, N, _addr(Yt), *vy, _addr(mf1), *vH, float(cst), _addr(work), _addr(lnw), _byref(d)):
        return None
    return lnw, d.value


def pf_weights(w, lnw, dfac):
    """``(sum, w * exp(lnw - dfac) / sum)`` in Octave's arithmetic (contiguous arrays of one length, kernels available)."""
    out = np.empty(len(w))
    return _lib.pydyn_pf_weights(len(w), _addr(w), _addr(lnw), dfac, _addr(out)), out


def kitagawa(weights, u):
    """The indices of ``nonlinear_filters.traditional_resampling`` with one uniform number, or None when the Python code has to run."""
    L = _lib if _tried else lib()
    if L is None or weights.dtype != np.float64 or not len(weights):
        return None
    weights = _contiguous(weights)
    idx = np.empty(len(weights), np.int64)
    return None if L.pydyn_pf_kitagawa(len(weights), _addr(weights), float(u), _addr(idx)) else idx


def mt_words(state, skip, n):
    """``n`` words of ``numpy.random.MT19937`` (``random_raw``) after the first ``skip`` of them from its state ``{"key": .., "pos": ..}``:
    ``(words, state at the first of them)``; None without the kernels."""
    L = _lib if _tried else lib()
    if L is None:
        return None
    key, pos = np.array(state["key"], np.uint32), ctypes.c_int64(int(state["pos"]))
    if key.shape != (624,) or not 0 <= pos.value <= 624:
        return None
    out = np.empty(n, np.uint64)
    if skip:
        L.pydyn_mt_words(_addr(key), _byref(pos), skip, None)
    first = {"key": key.copy(), "pos": pos.value}
    L.pydyn_mt_words(_addr(key), _byref(pos), n, _addr(out))
    return out, first


def trtrs_stack(S, B):
    """``scipy.linalg.solve_triangular(S[i], B[i], lower=True, check_finite=False)`` for a stack ``S`` (K x n x n) and the rows of ``B``
    (K x n), one call of scipy's dtrtrs each; None when the Python code has to run (no kernels, a singular matrix)."""
    L = _lib if _tried else lib()
    if L is None or not (_scipy_ready[0] or _scipy_lapack(L)):
        return None
    K, n = B.shape
    if S.shape != (K, n, n) or not S.size or S.dtype != np.float64 or B.dtype != np.float64 or any(x & 7 for x in S.strides):
        return None
    B, X = _contiguous(B), np.empty((K, n))
    if L.pydyn_trtrs_stack(K, n, S.__array_interface__["data"][0], *(x >> 3 for x in S.strides), int(S[0].flags.f_contiguous), _addr(B), _addr(X)):
        return None
    return X


def gm_quad(mu, sqrtP, X):
    """The sums of squares of ``nonlinear_filters._gm_likelihood`` (components x columns of ``X``), or None when the Python code has to run."""
    L = _lib if _tried else lib()
    if L is None or not (_scipy_ready[0] or _scipy_lapack(L)):
        return None
    n, nov = X.shape
    M = mu.shape[1]
    if n < 2 or not nov or not M or sqrtP.shape != (n, n, M) or any(a.dtype != np.float64 or any(x & 7 for x in a.strides) for a in (mu, sqrtP, X)):
        return None
    out = np.empty((M, nov))
    p = lambda a: (a.__array_interface__["data"][0], *(x >> 3 for x in a.strides))               # noqa: E731
    return None if L.pydyn_gm_quad(M, n, nov, *p(sqrtP), int(sqrtP[:, :, 0].flags.f_contiguous), *p(mu), *p(X), _addr(out)) else out


def qr_factor(A):
    """``nonlinear_filters_corrected._triangular_factor`` of one matrix with at least as many rows as columns, or None."""
    L = _lib if _tried else lib()
    if L is None or A.ndim != 2 or A.dtype != np.float64 or A.shape[0] < A.shape[1] or not A.size or (A.strides[0] | A.strides[1]) & 7:
        return None
    R = np.empty((A.shape[1], A.shape[1]))
    p, a0, a1 = A.__array_interface__["data"][0], A.strides[0] >> 3, A.strides[1] >> 3
    return None if L.pydyn_np_qr_factor(*A.shape, p, a0, a1, _addr(R)) else R


def joint_update(dO, dZ, wc, Lh, err):
    """``nonlinear_filters_corrected._joint_update`` with weights ``wc >= 0`` (``Lh``: the lower factor of Hi): ``(C @ u, triangular factor of
    order p + r, u @ u)``, or None when the Python code has to run."""
    L = _lib if _tried else lib()
    if L is None or not (_scipy_ready[0] or _scipy_lapack(L)):
        return None
    p, K = dO.shape
    r = dZ.shape[0]
    vz, vl = _addr_strides(dZ), _addr_strides(Lh)
    if vz is None or vl is None or Lh.shape != (p, p) or dZ.shape[1] != K or not p or not r or not K:
        return None
    dO, wc, err = _contiguous(dO), _contiguous(wc), _contiguous(err)
    Rq, cu, uu = np.empty((p + r, p + r)), np.empty(r), _c_double()
    if L.pydyn_joint_update(p, r, K, _addr(dO), *vz, _addr(wc), *vl, _addr(err), _addr(Rq), _addr(cu), _byref(uu)):
        return None
    return cu, Rq, uu.value


class GaussianStep:
    """The compiled parts of ``nonlinear_filters_corrected._gaussian_step`` at order 2 in the default mode, for one model and ``K`` nodes.
    Made by :func:`gaussian_step`.  Every method returns None when the Python code has to run."""

    def __init__(self, L, rf, Lq, K, context):
        c, keep, nw = context
        n, q = int(c[1]), int(c[2])
        self.L, self.n, self.q, self.K = L, n, q, K
        self.work = np.empty(nw)
        self.ssv, self.mf0 = _contiguous(rf.state_variables_steady_state), np.ascontiguousarray(rf.mf0, np.int64)
        c[21:24], c[24] = [_kron_layout(a, False, b, False) for a, b in (((n, K),) * 2, ((q, K),) * 2, ((n, K), (q, K)))], _addr(self.work)
        self.g = np.array([_addr(c), _addr(self.ssv), *_view(Lq), _addr(self.mf0)], np.int64)
        self.keep = c, keep, Lq
        self.head = _addr(self.g)

    def _args(self, mean, S, x):
        vS, vx = _view(S), _view(x)
        n = self.n
        if vS is None or vx is None or mean.shape != (n,) or S.shape != (n, n) or x.shape != (n + self.q, self.K) or mean.dtype != np.float64:
            return None
        return vS, vx

    def propose(self, mean, S, x, w, wc, y, rows, Lh):
        """``(mu, triangular factor)``: R of ``_gaussian_step`` is the transposed lower right block of the factor."""
        v, vl = self._args(mean, S, x), _addr_strides(Lh)
        p, r = len(rows), self.n + self.q
        if v is None or vl is None or Lh.shape != (p, p) or not len(w) == len(wc) == self.K or len(y) != p:
            return None
        mean, w, wc, y, rows = _contiguous(mean), _contiguous(w), _contiguous(wc), _contiguous(y), np.ascontiguousarray(rows, np.int64)
        mu, Rq = np.empty(r), np.empty((p + r, p + r))
        if self.L.pydyn_gs_propose(self.head, _addr(mean), *v[0], *v[1], _addr(w), _addr(wc), p, _addr(y), _addr(rows), *vl, _addr(mu), _addr(Rq)):
            return None
        return mu, Rq

    def weigh(self, mean, S, x, mu, Rq, y, rows, Lh, cst, logdet):
        """``(lw, max(lw), states)``."""
        v, vl = self._args(mean, S, x), _addr_strides(Lh)
        p, r = len(rows), self.n + self.q
        if v is None or vl is None or Rq.shape != (p + r, p + r) or mu.shape != (r,) or Lh.shape != (p, p) or len(y) != p:
            return None
        mean, y, rows = _contiguous(mean), _contiguous(y), np.ascontiguousarray(rows, np.int64)
        lw, X, top = np.empty(self.K), np.empty((self.n, self.K)), _c_double()
        if self.L.pydyn_gs_weigh(self.head, _addr(mean), *v[0], *v[1], _addr(mu), _addr(Rq), p, _addr(y), _addr(rows), *vl,
                                 int(Lh.flags.f_contiguous), cst, logdet, _addr(lw), _byref(top), _addr(X)):
            return None
        return lw, top.value, X


_gaussian_kept = [None, {}]


def gaussian_step(rf, Lq, K):
    """The :class:`GaussianStep` of the model ``rf`` for ``K`` nodes (those of the last model are kept: the periods of a filter), or None."""
    args = (rf.ghx, rf.ghu, rf.ghxx, rf.ghuu, rf.ghxu, rf.constant, rf.state_variables_steady_state, rf.mf0, Lq)
    old, kept = _gaussian_kept
    key = K, rf.order, rf.use_k_order_solver
    if _lib is not None and old is not None and key in kept and all(map(_is, old, args)):
        return kept[key]
    L = _lib if _tried else lib()
    if L is None or not (_scipy_ready[0] or _scipy_lapack(L)):
        return None
    out = None
    if rf.order == 2 and not rf.use_k_order_solver and K > 1 and type(Lq) is np.ndarray:
        context = _new_lssi2_context(args[:5], rf.constant, None, K)
        if context is not None and _view(Lq) is not None and Lq.shape == (context[0][2],) * 2 and len(rf.mf0) == context[0][1]:
            n, q = int(context[0][1]), int(context[0][2])
            if None not in (_kron_layout((n, K), False, (n, K), False), _kron_layout((q, K), False, (q, K), False),
                            _kron_layout((n, K), False, (q, K), False)):
                out = GaussianStep(L, rf, Lq, K, context)
                if out.keep[1][1] is not rf.constant or out.ssv is not rf.state_variables_steady_state:
                    return out                  # (made from a copy: not kept)
    if old is None or not all(map(_is, old, args)):
        kept = {}
        _gaussian_kept[:] = args, kept
    kept[key] = out
    return out


def gs_moments(X, w):
    """``nonlinear_filters_corrected._moments(X, w)`` for weights >= 0 and finite deviations, or None."""
    L = _lib if _tried else lib()
    n, K = X.shape
    if L is None or K < n or not n or K < 2 or X.dtype != np.float64 or not X.flags.c_contiguous or w.shape != (K,):
        return None
    w, mean, Rq = _contiguous(w), np.empty(n), np.empty((n, n))
    return None if L.pydyn_gs_moments(n, K, _addr(X), _addr(w), _addr(mean), _addr(Rq)) else (mean, Rq.T)


def pf_gather(y, rows, idx):
    """``y[rows][:, idx]`` by columns for a float64 array ``y`` with N columns and indices ``idx`` of :func:`kitagawa` (kernels available)."""
    out = np.empty((len(rows), len(idx)), order="F")
    s0, s1 = y.strides
    rows = np.ascontiguousarray(rows, np.int64)
    _lib.pydyn_pf_gather(len(rows), len(idx), _addr(y), s0 >> 3, s1 >> 3, _addr(rows), _addr(idx), _addr(out))
    return out


def simult2_cov(ghx, ghu, ghxx, ghuu, ghxu, cst, ys, y0, ex, pruning, first, last):
    """simult_.m at order 2 for the state variables and cov of the path's columns first..last (0-based, column 0 = y0),
    in Octave's arithmetic (``_ckernels/kalman.c``): ``(cov, path)``, or None without the kernels."""
    L = lib()
    if L is None:
        return None
    F = lambda a: np.asfortranarray(np.asarray(a, float))           # noqa: E731
    ghx, ghu, ex = F(ghx), F(ghu), F(ex)
    hxx, huu, ghxu = F(0.5 * np.asarray(ghxx, float)), F(0.5 * np.asarray(ghuu, float)), F(ghxu)
    C = lambda a: np.ascontiguousarray(np.asarray(a, float).ravel())   # noqa: E731
    cst, ys, y0 = C(cst), C(ys), C(y0)
    ns, q = ghu.shape
    periods = ex.shape[0]
    cov = np.empty((ns, ns), order="F")
    path = np.empty((ns, periods + 1), order="F")
    L.pydyn_simult2_cov(ns, q, periods, int(bool(pruning)), ghx.ctypes.data, ghu.ctypes.data, hxx.ctypes.data,
                        huu.ctypes.data, ghxu.ctypes.data, cst.ctypes.data, ys.ctypes.data, y0.ctypes.data, ex.ctypes.data,
                        int(first), int(last), cov.ctypes.data, path.ctypes.data)
    return cov, path


def _addr(x):
    """Data address of an array of any layout."""
    try:
        f = x.flags
        if f.c_contiguous or f.f_contiguous:
            return _addressof(_c_char.from_buffer(x if f.c_contiguous else x.T))
    except (TypeError, ValueError, BufferError):
        pass
    return x.__array_interface__["data"][0]


def simult1_ref(ghx, eps, ov, sv, yd0, ys):
    """The recursion of ``simult_.m`` at order 1 with Octave's operators (``simulate.simulate_batch``): the path (T x n) in levels."""
    n, T = eps.shape
    ghx, eps = np.asfortranarray(ghx, float), np.asfortranarray(eps, float)
    ov, sv = np.ascontiguousarray(ov, np.int64), np.ascontiguousarray(sv, np.int64)
    yd0, ys = np.ascontiguousarray(yd0, float), np.ascontiguousarray(ys, float)
    _sizes("simult1_ref", ghx=(ghx, (n, sv.size)), ov=(ov, (n,)), yd0=(yd0, (n,)), ys=(ys, (n,)))
    out = np.empty((T, n))
    lib().pydyn_simult1_ref(n, sv.size, T, *[_addr(x) for x in (ghx, eps, ov, sv, yd0, ys, out)])
    return out


def hp_ref(band, y):
    """The trend of ``sample_hp_filter.m`` as Octave's ``D \\ y`` computes it; ``band``: the lower band of ``D`` (T x 3), ``y`` (T x n)."""
    T, n = y.shape
    d, out = np.array(band, float, order="C"), np.array(y, float, order="C")
    _sizes("hp_ref", band=(d, (T, 3)))
    if lib().pydyn_hp_ref(T, n, _addr(d), _addr(out)):
        raise np.linalg.LinAlgError("sample_hp_filter: the matrix is not positive definite")
    return out


def hp1_filter(K, y):
    """The trend of ``one_sided_hp_filter.m`` with the gains ``K`` (T x 2)."""
    y, K = np.ascontiguousarray(y, float), np.ascontiguousarray(K, float)
    _sizes("hp1_filter", K=(K, (len(y), 2)))
    out = np.empty_like(y)
    lib().pydyn_hp1_filter(y.shape[0], y.shape[1], _addr(K), _addr(y), _addr(out))
    return out


def simult23_ref(order, pruning, rules, ex, ov, sv, ipred, y0, ys):
    """The recursions of ``simult_.m`` at order 2 and (pruned) order 3 with Octave's operators: the path (T x n) in levels.  ``rules``: at
    order 2 ghx, ghu, ghxx/2, ghuu/2, ghxu, ghs2, at order 3 ghx, ghu, ghxx, ghuu, ghxu, ghs2, ghxxx, ghxxu, ghxuu, ghuuu, ghxss, ghuss."""
    T, nu = ex.shape
    n, nx = len(ys), len(sv)
    rules = [np.asfortranarray(np.asarray(r, float).reshape(n, -1)) for r in rules]
    cols = [nx, nu, nx * nx, nu * nu, nx * nu, 1, nx**3, nx * nx * nu, nx * nu * nu, nu**3, nx, nu]
    ex, y0, ys = (np.ascontiguousarray(x, float) for x in (ex, y0, ys))
    ov, sv, ipred = (np.ascontiguousarray(x, np.int64) for x in (ov, sv, ipred))
    _sizes("simult23_ref", ov=(ov, (n,)), ipred=(ipred, (nx,)), y0=(y0, (n,)), **{f"rule{i}": (r, (n, c)) for i, (r, c) in enumerate(zip(rules, cols))})
    out = np.empty((T, n))
    ptr = (ctypes.c_void_p * len(rules))(*[_addr(r) for r in rules])
    if lib().pydyn_simult23_ref(order, int(bool(pruning)), n, nx, nu, T, ptr, *[_addr(x) for x in (ov, sv, ipred, ex, y0, ys, out)]):
        raise MemoryError("simult23_ref")
    return out


def _unvech_pages(X, mm):
    """The ``dyn_vech`` columns of ``X`` as a stack of full matrices."""
    X = np.asarray(X, float)
    r = np.concatenate([np.arange(j + 1) for j in range(mm)])
    s = np.repeat(np.arange(mm), np.arange(1, mm + 1))
    out = np.empty((X.shape[1], mm, mm))
    out[:, r, s] = X.T
    out[:, s, r] = X.T
    return out


_einsum_order: dict = {}


def _einsum_by_rows(k, p):
    """How numpy adds up ``np.einsum("i,kij,j->k", f, D, f)`` for these dimensions: True: a sum over j for each i, then these; False: one sum
    over all (i, j); None: neither, or ``np.einsum("ij,kji->k", F, D)`` is not summed over j for each i.  It depends on how numpy's iterator
    groups the loop, so numpy is asked, once per (k, p), with numbers for which the orders give different last bits."""
    if (k, p) not in _einsum_order:
        rng = np.random.default_rng(1)
        rows = one = trace = True
        for _ in range(60):
            f, F, D = rng.normal(size=p), rng.normal(size=(p, p)), rng.normal(size=(k, p, p))
            q, t = np.einsum("i,kij,j->k", f, D, f), np.einsum("ij,kji->k", F, D)
            for c in {0, k // 2, k - 1}:
                T = (f[:, None] * D[c] * f[None, :]).tolist()
                a = b = d = 0.0
                for i in range(p):
                    s = r = 0.0
                    for j, x in enumerate(T[i]):
                        s += x
                        b += x
                        r += float(F[i, j]) * float(D[c, j, i])
                    a, d = s + a, r + d
                rows, one, trace = rows and a == q[c], one and b == q[c], trace and d == t[c]
        _einsum_order[k, p] = None if not trace or not (rows or one) else bool(rows)
    return _einsum_order[k, p]


def ad_filter_np(Y, a, P, T, QQ, H, z, D, kalman_tol, riccati_tol, presample, ss_all, full):
    """The multivariate filter with analytic derivatives in numpy's arithmetic without rescaling (``_ckernels/analytic_derivation.c``):
    ``analytic_derivation.multivariate_filter`` (``full`` false: ``(DLIK, dlik)``, parameter on the first axis of the arrays of ``D``) or
    ``analytic_hessian.multivariate_filter_full`` (``(DLIK, Hess)``, parameter on the last axis).  None when the Python code has to run: no
    kernels, a forecast-error variance that needs the correlation matrix or is singular, arrays of another layout than these functions
    get (numpy would multiply them by other routines).  ``ss_all``: as for :func:`ad_filter`."""
    L = lib()
    if L is None:
        return None
    pp, smpl = Y.shape
    mm, k = T.shape[0], int(D["k"])
    nc = k * (k + 1) // 2
    if smpl == 0 or k == 0 or mm == 0 or pp == 0:
        return None
    z = np.ascontiguousarray(z, np.int64)
    if z.shape != (pp,) or not (0 <= z.min() and z.max() < mm):
        return None
    H = np.asarray(H)
    arrs = [np.ascontiguousarray(Y, float), np.ascontiguousarray(a, float), P, T, QQ, H, z] + [D[x] for x in ("DT", "DYss", "DOm", "DH", "DP")]
    shapes = [(pp, smpl), (mm,), (mm, mm), (mm, mm), (mm, mm), (pp, pp), (pp,)]
    shapes += [(mm, mm, k), (mm, k), (mm, mm, k), (pp, pp, k), (mm, mm, k)] if full else [(k, mm, mm), (k, mm), (k, mm, mm), (k, pp, pp), (k, mm, mm)]
    if full:
        if D["D2Om"].shape != (mm * (mm + 1) // 2, nc) or D["D2P"].shape != D["D2Om"].shape:
            return None
        arrs += [D["D2T"], D["D2Yss"], _unvech_pages(D["D2Om"], mm), D["D2H"], _unvech_pages(D["D2P"], mm)]
        shapes += [(mm * mm, nc), (mm, k, k), (nc, mm, mm), (pp, pp, k, k), (nc, mm, mm)]
    if any(type(x) is not np.ndarray or x.shape != sh or not x.flags.c_contiguous or x.dtype != (np.int64 if x is z else np.float64)
           for x, sh in zip(arrs, shapes)):
        return None
    DLIK, out = np.empty(k), np.empty((k, k) if full else (smpl, k))
    f, order = (L.pydyn_ad_full_np, ()) if full else (L.pydyn_ad_score_np, (_einsum_by_rows(k, pp),))
    if order == (None,):
        return None
    st = 4
    for undecided in (True, False):
        if st == 4:
            st = f(*order, k, mm, pp, smpl, int(presample), -1 if undecided else int(bool(ss_all())), float(kalman_tol), float(riccati_tol),
                   *[_ptr(x) for x in arrs], _p(DLIK), _p(out))
    return None if st else (DLIK, out)


def ad_univariate(Y, a, P, T, QQ, Hd, z, D, kalman_tol, riccati_tol, presample, ss_all, full):
    """The univariate filter with analytic derivatives, equal up to rounding (``_ckernels/regroup.c``): ``analytic_hessian.univariate_filter_full``
    (``full``: ``(DLIK, Hess)``, parameter on the last axis of the arrays of ``D``) or ``analytic_derivation.univariate_filter`` (``(DLIK, dlik)``,
    parameter first).  None when the Python code has to run (a variance not above ``kalman_tol``, no kernels).  ``ss_all``: as for :func:`ad_filter`."""
    L = _lib if _tried else lib()
    pp, smpl = Y.shape
    n, k = T.shape[0], int(D["k"])
    if L is None or not (pp and smpl and k) or n > REGROUP_MAX or not L.pydyn_rg_level(-1):
        return None
    c = lambda x: np.ascontiguousarray(x, float)                                      # noqa: E731
    front = (lambda x: c(np.moveaxis(np.asarray(x, float), -1, 0))) if full else c      # parameter first
    z = np.ascontiguousarray(z, np.int64)
    arrs = [c(Y), c(a), c(P), c(T), c(QQ), c(Hd), z, front(D["DT"]), front(D["DYss"]), front(D["DOm"]), c(D["DH"]) if full else c(np.asarray(D["DH"]).T),
            front(D["DP"])]
    shapes = [(pp, smpl), (n,), (n, n), (n, n), (n, n), (pp,), (pp,), (k, n, n), (k, n), (k, n, n), (pp, k), (k, n, n)]
    if full:
        nc = k * (k + 1) // 2
        arrs += [c(np.asarray(D["D2T"], float).T.reshape(nc, n, n).transpose(0, 2, 1)), c(D["D2Yss"]), _unvech_pages(D["D2Om"], n), c(D["D2H"]),
                 _unvech_pages(D["D2P"], n)]
        shapes += [(nc, n, n), (n, k, k), (nc, n, n), (pp, k, k), (nc, n, n)]
    if any(x.shape != s for x, s in zip(arrs, shapes)) or not 0 <= z.min() <= z.max() < n:
        return None
    DLIK, out = np.empty(k), np.empty((k, k) if full else (smpl, k))
    ptrs = [_addr(x) for x in arrs] + ([] if full else [None] * 5) + [_addr(DLIK)] + ([_addr(out), None] if full else [None, _addr(out)])
    st = 4
    for undecided in (True, False):
        if st == 4:
            st = L.pydyn_rg_ad_univariate(int(full), k, n, pp, smpl, int(presample), -1 if undecided else int(bool(ss_all())), float(kalman_tol),
                                          float(riccati_tol), *ptrs)
    return None if st else (DLIK, out)


def ad_filter(Y, a, P, T, QQ, H, z, D, kalman_tol, riccati_tol, presample, ss_all, full):
    """The multivariate filter with analytic derivatives in Octave mode without rescaling: ``analytic_derivation_octave.multivariate_filter``
    (``full`` false: ``(DLIK, dlik)``) or ``analytic_hessian.multivariate_filter_full`` (``(DLIK, Hess)``).  None when the Python code
    has to run (no kernels, or a forecast-error variance that needs the correlation matrix or is singular).  ``ss_all``: a function
    without arguments, called only when the steady-state phase starts before the end of the presample: do those periods count?"""
    L = lib()
    if L is None:
        return None
    pp, smpl = Y.shape
    mm, k = T.shape[0], int(D["k"])
    nc = k * (k + 1) // 2
    if smpl == 0 or k == 0 or mm == 0 or pp == 0:
        return None
    c = lambda x: np.ascontiguousarray(x, dtype=float)                   # noqa: E731
    unvech = _unvech_pages
    pages = lambda x: c(np.moveaxis(np.asarray(x, float), -1, 0))        # noqa: E731  (last axis first)
    pages2 = lambda x: c(np.moveaxis(np.asarray(x, float), (-2, -1), (0, 1)))     # noqa: E731
    arrs = [c(Y), c(a), c(P), c(T), c(QQ), c(np.broadcast_to(np.asarray(H, float), (pp, pp))), np.ascontiguousarray(z, np.int64),
            pages(D["DT"]), pages(D["DYss"]), pages(D["DOm"]), pages(D["DH"]), pages(D["DP"])]
    shapes = [(pp, smpl), (mm,), (mm, mm), (mm, mm), (mm, mm), (pp, pp), (pp,), (k, mm, mm), (k, mm), (k, mm, mm), (k, pp, pp),
              (k, mm, mm)]
    if full:
        if D["D2T"].shape != (mm * mm, nc) or D["D2Om"].shape != (mm * (mm + 1) // 2, nc) or D["D2P"].shape != D["D2Om"].shape:
            return None
        arrs += [c(D["D2T"].T.reshape(nc, mm, mm).swapaxes(1, 2)),       # columns in Fortran order
                 pages2(D["D2Yss"]), unvech(D["D2Om"], mm), pages2(D["D2H"]), unvech(D["D2P"], mm)]
        shapes += [(nc, mm, mm), (k, k, mm), (nc, mm, mm), (k, k, pp, pp), (nc, mm, mm)]
    if any(x.shape != sh for x, sh in zip(arrs, shapes)) or not (0 <= arrs[6].min() and arrs[6].max() < mm):
        return None
    if not full:
        arrs += [None] * 5
    DLIK, Hess, dlik = np.empty(k), np.empty((k, k)) if full else None, None if full else np.empty((smpl, k))
    st = 4
    for undecided in (True, False):
        if st == 4:
            st = L.pydyn_ad_full(int(bool(full)), k, mm, pp, smpl, int(presample), -1 if undecided else int(bool(ss_all())),
                                 float(kalman_tol), float(riccati_tol), *[_ptr(x) for x in arrs], _p(DLIK), _ptr(Hess), _ptr(dlik))
    return None if st else (DLIK, Hess if full else dlik)


def sq(A, B):
    """``analytic_derivation_octave._sq``: the products of a stack of matrices, every element summed from 0 in the order of the inner index.
    None for the arrays it does not take (more than one stack axis, not float64) or without the kernels."""
    L = _lib if _tried else lib()
    na, nb = A.ndim, B.ndim
    if L is None or not (2 <= na <= 3 and 2 <= nb <= 3) or A.dtype != np.float64 or B.dtype != np.float64:
        return None
    m, n = A.shape[-2:]
    n2, p = B.shape[-2:]
    qa, qb = A.shape[0] if na == 3 else 1, B.shape[0] if nb == 3 else 1
    if n != n2 or (qa != qb and qa != 1 and qb != 1):
        return None
    q = qa if qb == 1 else qb
    a0, a1 = A.strides[-2:]
    b0, b1 = B.strides[-2:]
    aq, bq = A.strides[0] if qa > 1 else 0, B.strides[0] if qb > 1 else 0
    if (a0 | a1 | b0 | b1 | aq | bq) & 7:
        return None
    C = np.empty((q, m, p) if na == 3 or nb == 3 else (m, p))
    L.pydyn_sq(q, m, n, p, _addr(A), aq, a0, a1, _addr(B), bq, b0, b1, _addr(C))
    return C


#: set when the regrouped univariate filter met a variance that is not above kalman_tol (Estimation._minus_loglik resets and reads it)
singular_variance = [False]


def univariate_filter(Y, a, P, T, QQ, Hdiag, Z, kalman_tol, riccati_tol, data_index, no_more_missing, octave, log2pi):
    """The recursion of ``kalman.univariate_kalman_filter``: ``(negative variance?, lik)`` with the terms of the likelihood before the
    division by two, or None when the Python code has to run (no kernels, an array whose layout makes numpy multiply differently)."""
    L = lib()
    pp, smpl = Y.shape
    mm = T.shape[0]
    qvec = np.ndim(QQ) == 3
    if L is None or pp == 0 or mm == 0 or smpl == 0 or not kalman_tol >= 0:
        return None
    if any(type(x) is not np.ndarray or x.dtype != np.float64 for x in (Y, a, P, T, QQ, Hdiag, Z)) or not Z.flags.c_contiguous:
        return None
    if Z.shape != (pp, mm) or a.shape != (mm,) or P.shape != (mm, mm) or T.shape != (mm, mm) or Hdiag.shape != (pp,) \
            or a.strides != (8,) or (not qvec and QQ.shape != (mm, mm)):
        return None
    Tv = _view(T)
    if Tv is None or (data_index is not None and len(data_index) != smpl):
        return None
    c = np.ascontiguousarray
    f_order = qpath = None
    if qvec:
        if QQ.shape[:2] != (mm, mm) or QQ.shape[2] < smpl + 1:
            return None
        qpath = c(np.moveaxis(QQ[:, :, :smpl + 1], 2, 0))
        f_order = False
    else:                                      # the layout numpy gives T*P*T' + QQ (Octave mode: the BLAS writes the product column by column)
        f_order = bool(octave) and not (np.empty((mm, mm), order="F") + QQ).flags.c_contiguous
    if data_index is not None:
        if any(len(d) > 1 and np.any(np.diff(d) <= 0) for d in data_index):
            return None                        # (the kernel takes the observations in increasing order)
        obs = _obs_mask(data_index, smpl, pp)
    else:
        obs = None
    arrs = [c(Y), a, c(P)], [None if qvec else c(QQ), qpath, c(Hdiag), Z, obs]
    lik = np.zeros((smpl, pp))
    if not octave and mm <= REGROUP_MAX and L.pydyn_rg_level(-1) and _regroup():         # equal up to rounding (_ckernels/regroup.c)
        Tc = c(T)
        if not L.pydyn_rg_univariate_filter(pp, smpl, mm, *[_ptr(x) for x in arrs[0]], _addr(Tc), *[_ptr(x) for x in arrs[1]],
                                            int(no_more_missing), float(kalman_tol), float(riccati_tol), float(log2pi), _p(lik)):
            return False, lik
        lik[:] = 0.0
        singular_variance[0] = True
    st = L.pydyn_univariate_filter(pp, smpl, mm, int(bool(octave)), int(f_order), *[_ptr(x) for x in arrs[0]], *Tv,
                                   *[_ptr(x) for x in arrs[1]], int(no_more_missing), float(kalman_tol), float(riccati_tol),
                                   float(log2pi), _p(lik))
    return bool(st), lik


def reduction(kind, A0, A1, A2, S, F, tol, max_it):
    """``reduction._cycle_reduction_columns`` (``kind`` "cycle") or ``_logarithmic_reduction_columns`` in C (``_ckernels/reduction.c``) for the
    column ranges ``S`` and ``F``: ``(X, iterations)``, None where the iteration does not simply converge, False without the kernels."""
    L = lib()
    if L is None:
        return False
    n = A0.shape[0]
    A0, A1, A2 = (np.asfortranarray(a, float) for a in (A0, A1, A2))
    X, its = np.zeros((n, n), order="F"), ctypes.c_int64()
    f = L.pydyn_cycle_reduction if kind == "cycle" else L.pydyn_logarithmic_reduction
    st = f(n, S.start, S.stop - S.start, F.start, F.stop - F.start, A0.ctypes.data, A1.ctypes.data, A2.ctypes.data, tol, max_it, X.ctypes.data + 8 * n * S.start,
           _addressof(its))
    return None if st else (X, its.value)


def cs_augment(cm, cn, Cp, Ci):
    """The matching of ``steady._cs_maxtrans`` (a list), None without the kernels."""
    L = lib()
    if L is None:
        return None
    Cp, Ci, jm = np.array(Cp, np.int32), np.array(Ci, np.int32), np.empty(cm + 1, np.int32)
    if L.pydyn_cs_augment(cm, cn, Cp.ctypes.data, Ci.ctypes.data, jm.ctypes.data):
        return None
    return jm[:cm].tolist()


def cs_scc(n, Ap, Ai, ATp, ATi):
    """``steady._cs_scc``: ``(p, r, number of blocks)``, None without the kernels."""
    L = lib()
    if L is None:
        return None
    a = [np.array(v, np.int32) for v in (Ap, Ai, ATp, ATi)]
    p, r = np.empty(n + 1, np.int32), np.empty(n + 2, np.int32)
    nb = L.pydyn_cs_scc(n, *(v.ctypes.data for v in a), p.ctypes.data, r.ctypes.data)
    return None if nb < 0 else (p[:n].tolist(), r[:nb + 1].tolist(), nb)


def sylvester_doubling(d, g, h, tol, maxit):
    """``optimal_policy._sylvester_doubling`` in Octave mode, or None without the kernels."""
    L = lib()
    if L is None:
        return None
    d = np.ascontiguousarray(d, float)
    g, h = np.array(g, float, order="C"), np.array(h, float, order="C")          # copies: overwritten
    n, m = d.shape
    _sizes("sylvester_doubling", g=(g, (n, n)), h=(h, (m, m)))
    if not d.size:
        return None
    v = np.empty((n, m))
    L.pydyn_sylvester_doubling(n, m, _addr(d), _addr(g), _addr(h), float(tol), int(maxit), _addr(v))
    return v


def mendell_elston(Z, R, cutoff, fast):
    """``skew_normal.log_mvncdf_mendell_elston`` (``_ckernels/csn.c``) for a symmetric finite ``R``: the value, NaN where Octave's ``erfc``
    stops is told apart by the second item (``(value, stopped)``); None without the kernels."""
    L = _lib if _tried else lib()
    if L is None:
        return None
    n = Z.size
    Z, R, w = np.array(Z, float), np.array(R, float, order="F"), np.empty(4 * n + 1)
    out = ctypes.c_double()
    st = L.pydyn_mendell_elston(n, _addr(Z), _addr(R), cutoff[0], cutoff[1], int(fast), _addr(w), ctypes.addressof(out))
    return out.value, bool(st)


def csn_gradient(D1, nu, fast):
    """The loop of ``skew_normal.mean`` over the skewness dimensions with the approximation of Mendell and Elston (``_ckernels/csn.c``): the
    gradient, or None when the Python code has to run (no kernels, an error or a number that is not finite)."""
    L = _lib if _tried else lib()
    if L is None or not (np.isfinite(D1).all() and np.isfinite(nu).all()):
        return None
    q = len(nu)
    D, v, der = np.asfortranarray(D1, dtype=float), np.ascontiguousarray(nu, dtype=float), np.empty(q)
    return None if L.pydyn_csn_gradient(q, _addr(D), _addr(v), int(fast), _addr(der)) else der


def csn_gradient_groups(L, Mp, q, E, zz, C, live):
    """``skew_normal.gradient_ratio`` where the variables come in groups, one per period, whose covariances go through the states (``_ckernels/csn_ss.c``,
    pydyn.skewed_kalman._smoother_moments).  First axis: the period; ``live``: which variables take part.  None when the dense code has to run."""
    lib_ = _lib if _tried else lib()
    if lib_ is None:
        return None
    T, ns, ne = L.shape[0], L.shape[1], zz.shape[1]
    # each period's matrix column-major
    F = [np.ascontiguousarray(x.transpose(0, 2, 1)) for x in (L, Mp, q, E)]
    zz, C, live = np.ascontiguousarray(zz), np.ascontiguousarray(C), np.ascontiguousarray(live, dtype=np.uint8)
    if not (np.isfinite(C).all() and np.isfinite(zz).all()):
        return None
    out = np.empty(ne * T)
    return None if lib_.pydyn_csn_gradient_ss(T, ns, ne, *map(_addr, F), _addr(zz), _addr(C), _addr(live), _addr(out)) else out


_gesvd = [None, {}, 0]            # the routine, {order: work space}, the largest number of skewness dimensions met


def _dgesvd():
    """The address of ``dgesvd``: the reference LAPACK's, else that of scipy."""
    if _gesvd[0] is None:
        from . import reflapack as _rl
        if _rl.available():
            _gesvd[0] = ctypes.cast(_rl._LIBS[1].dgesvd_, _vp).value
        else:
            try:
                from scipy.linalg import cython_lapack
                name, ptr = ctypes.pythonapi.PyCapsule_GetName, ctypes.pythonapi.PyCapsule_GetPointer
                name.restype, name.argtypes, ptr.restype, ptr.argtypes = ctypes.c_char_p, [ctypes.py_object], _vp, [ctypes.py_object, ctypes.c_char_p]
                cap = cython_lapack.__pyx_capi__["dgesvd"]
                sig = name(cap)
                _gesvd[0] = False if b"int64" in sig or b"long" in sig else ptr(cap, sig)
            except (ImportError, AttributeError, KeyError):
                _gesvd[0] = False
    return _gesvd[0]


def _svd_work(fn, n):
    """The workspace ``dgesvd('S', 'S')`` asks for, as Octave's calls query it."""
    k = _gesvd[1].get(n)
    if k is None:
        f = ctypes.CFUNCTYPE(None, *[_vp] * 14, ctypes.c_size_t, ctypes.c_size_t)(fn)
        a, wq = np.zeros((max(1, n * n), 1)), np.zeros(1)
        i, m, info = ctypes.c_int(n), ctypes.c_int(-1), ctypes.c_int(0)
        S, r = ctypes.c_char(b"S"), ctypes.byref
        ad = lambda x: ctypes.cast(ctypes.byref(x), _vp)                               # noqa: E731
        del r
        f(ad(S), ad(S), ad(i), ad(i), _addr(a), ad(i), _addr(a), _addr(a), ad(i), _addr(a), ad(i), _addr(wq), ad(m), ad(info), 1, 1)
        k = _gesvd[1][n] = max(1, int(wq[0]))
    return k


def skewed_filter(Y, a, P, T, z, H, mu_e, S_e, GS_e, D22, nu_e, kalman_tol, rescale, prune_tol, cdf, fast, seen=None, predicted=False,
                  moments=False):
    """The pruned skewed Kalman filter (``_ckernels/csn.c``, pydyn.skewed_kalman.kalman_filter): the log densities, ``False`` where Dynare
    leaves the filter (``"columns"`` where it does because of two skewness dimensions in Octave's mvncdf), or None when the Python code has to run.
    ``seen`` (as ``Y``): True where there is an observation, None for complete data;
    ``predicted``: ``(a, P)`` is the prediction for period 1, not the state in period 0;
    ``moments``: from the joint moments, without the inverse of the states' variance that Dynare's formulas take."""
    L = _lib if _tried else lib()
    if L is None:
        return None
    fn = _dgesvd()
    if not fn:
        return None
    n, (pp, smpl), ne = len(a), Y.shape, len(nu_e)
    F = [np.asfortranarray(x, dtype=float) for x in (Y, np.ascontiguousarray(a, dtype=float), P, T)]
    z = np.ascontiguousarray(z, dtype=np.int32)
    H = np.asfortranarray(np.broadcast_to(np.asarray(H, float), (pp, pp)))
    F2 = [np.asfortranarray(x, dtype=float) for x in (H, mu_e, S_e, GS_e, D22, nu_e)]
    lik, top = np.empty(smpl), ctypes.c_int()
    nseen = rows = None
    if seen is not None:
        nseen = np.ascontiguousarray(seen.sum(axis=0), dtype=np.int32)
        rows = np.asfortranarray(np.argsort(~seen, axis=0, kind="stable"), dtype=np.int32)       # the observed ones first
    seen_at = [None if x is None else _addr(x) for x in (nseen, rows)]
    if moments and cdf == 0:                           # the same filter in the space of the states (_ckernels/csn_ss.c)
        W, Ce, nu = F2[3], F2[4], F2[5]
        off = Ce - np.diag(np.diag(Ce))
        # a normal shock: its skewness dimensions multiply both distribution functions by the same number
        k = np.flatnonzero(W.any(axis=1) | off.any(axis=0) | off.any(axis=1))
        s = np.flatnonzero(F[3].any(axis=0)).astype(np.int32)
        if len(s):
            G2 = [np.asfortranarray(x) for x in (F[3][:, s], W[k], Ce[np.ix_(k, k)], nu[k])]
            st = L.pydyn_skewed_filter_ss(pp, smpl, n, len(s), len(k), _addr(F[0]), _addr(F[1]), _addr(F[2]), _addr(G2[0]), _addr(s), _addr(z), _addr(F2[0]),
                                          int(predicted), *seen_at, _addr(F2[1]), _addr(F2[2]), *map(_addr, G2[1:]), kalman_tol,
                                          int(bool(rescale)), prune_tol, _addr(lik), ctypes.addressof(top))
            if st < 2:
                return lik if st == 0 else False
    q = max(_gesvd[2], n + 8 * ne)
    lwork = _svd_work(fn, n)
    while True:
        st = L.pydyn_skewed_filter(pp, smpl, n, ne, *map(_addr, F), _addr(z), _addr(F2[0]), int(predicted), *seen_at, *map(_addr, F2[1:]),
                                   kalman_tol, int(bool(rescale)), prune_tol, cdf, int(fast), fn, lwork, q, _addr(lik), ctypes.addressof(top))
        if st != 3 or q > n + ne * smpl:
            break
        q = min(2 * q, n + ne * smpl + 1)
    if st == 0:
        _gesvd[2] = max(_gesvd[2], top.value)
        return lik
    return False if st == 1 else "columns" if st == 5 else None
