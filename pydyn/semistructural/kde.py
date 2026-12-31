# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""kernel_density_estimate.m (Gaussian kernel) with Octave's operations, for Octave mode.

What differs from :func:`pydyn.posterior.kernel_density_estimate` at rounding level, each needed for the same bits:

* Octave's ``linspace`` counts the first half of the points from the lower end and the second half from the upper one;
* the draws are spread on the grid one by one (both neighbours of a draw, then the next draw);
* ``exp`` is libm's (numpy's array ``exp`` differs by a unit in the last place for some arguments);
* ``fft`` / ``ifft`` are FFTW's (numpy's pocketfft rounds differently), called as Octave does: the real-input transform with
  the other half conjugated, the full complex inverse divided by the length, both with ``FFTW_ESTIMATE``;
* the product of the two transforms is ``(ac - bd) + i(ad + bc)`` with each product rounded (numpy's uses a fused multiply-add).
"""
from __future__ import annotations

import ctypes
import ctypes.util
import math

import numpy as np

_FLAGS = (1 << 6) | (1 << 4)                     # FFTW_ESTIMATE | FFTW_PRESERVE_INPUT
_lib = None


def fftw():
    """The FFTW library (the one Octave is linked with), or None."""
    global _lib
    if _lib is None:
        _lib = False
        for name in ("libfftw3.so.3", ctypes.util.find_library("fftw3")):
            if not name:                              # CDLL(None) is the running program on Linux and macOS, not FFTW
                continue
            try:
                lib = ctypes.CDLL(name)
            except OSError:
                continue
            p, i, u = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint
            lib.fftw_plan_dft_r2c_1d.restype, lib.fftw_plan_dft_r2c_1d.argtypes = p, [i, p, p, u]
            lib.fftw_plan_dft_1d.restype, lib.fftw_plan_dft_1d.argtypes = p, [i, p, p, i, u]
            lib.fftw_execute.argtypes = lib.fftw_destroy_plan.argtypes = [p]
            _lib = lib
            break
    return _lib or None


def _run(lib, plan):
    lib.fftw_execute(plan)
    lib.fftw_destroy_plan(plan)


def _fft(lib, x):
    n = x.size
    inp, out = np.array(x, np.float64), np.zeros(n, np.complex128)
    _run(lib, lib.fftw_plan_dft_r2c_1d(n, inp.ctypes.data, out.ctypes.data, _FLAGS))
    out[n // 2 + 1:] = np.conj(out[1:(n + 1) // 2][::-1])
    return out


def _ifft(lib, x):
    n = x.size
    inp, out = np.array(x, np.complex128), np.zeros(n, np.complex128)
    _run(lib, lib.fftw_plan_dft_1d(n, inp.ctypes.data, out.ctypes.data, 1, _FLAGS))       # 1: backward
    return out / n


def linspace(lo, hi, n):
    """Octave 8.4's linspace."""
    d = (hi - lo) / (n - 1)
    out = np.array([lo + i * d if i < n // 2 else hi - (n - 1 - i) * d for i in range(n)])
    out[0], out[-1] = lo, hi
    return out


def kernel_density_estimate(data, bandwidth, ng=512, steps=None):
    """(abscissa, density) of a column of draws, or None without FFTW.  ``steps``: posterior._grid_steps (``ng - 1``; ``ng`` is
    Dynare's)."""
    lib = fftw()
    if lib is None:
        return None
    d = np.asarray(data, float).ravel()
    n = d.size
    lo, hi = float(d.min() - (d.max() - d.min()) / 3), float(d.max() + (d.max() - d.min()) / 3)
    abscissa = linspace(lo, hi, ng)
    inc = abscissa[1] - abscissa[0]
    xa = ((d - lo) / (hi - lo) * (ng - 1 if steps is None else steps)).tolist()
    xi = [0.0] * ng
    for v in xa:
        k = math.floor(v)
        t = v - k
        xi[k] += 1 - t
        xi[k + 1] += t
    c = 1 / math.sqrt(2 * math.pi)
    kk = [c * math.exp(-0.5 * (u * u)) for u in (np.arange(-ng, ng) * inc / bandwidth).tolist()]
    total = 0.0
    for v in kk:
        total += v
    kk = np.array(kk) / (total * inc * n)
    a = _fft(lib, np.fft.fftshift(kk))
    b = _fft(lib, np.concatenate([xi, np.zeros(ng)]))
    q = np.empty(2 * ng, np.complex128)
    q.real = a.real * b.real - a.imag * b.imag
    q.imag = a.real * b.imag + a.imag * b.real
    return abscissa, _ifft(lib, q).real[:ng]
