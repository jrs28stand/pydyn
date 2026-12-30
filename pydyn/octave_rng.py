# This file is part of pydyn.
#
# It reproduces the random-number generators of GNU Octave (liboctave/numeric/randmtzig.cc and the state handling of
# liboctave/numeric/oct-rand.cc, Copyright (C) 2006-2024 The Octave Project Developers, GPL-3.0-or-later; the Mersenne
# Twister MT19937 and its init_by_array seeding are by Makoto Matsumoto and Takuji Nishimura, 1997-2002, BSD-3-Clause;
# the ziggurat method is that of Marsaglia and Tsang, 2000, as implemented in Octave by David Bateman) as used by
# Dynare 7.2 under Octave (matlab/set_dynare_seed_local_options.m, matlab/set_dynare_random_generator_state.m,
# Copyright (C) 2010-2026 Dynare Team, GPL-3.0-or-later). Written in 2026 from the published algorithms and checked
# against Octave 8.4.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Octave's ``rand``, ``randn`` and ``randperm``, bit for bit, so that pydyn reproduces Dynare's random numbers
(run under Octave) from Dynare's seeds alone. This is pydyn's only port of Octave's generator; it has two front ends.

Under Octave Dynare seeds with ``rand('state', s); randn('state', s)``. Octave keeps one Mersenne Twister state per
distribution, so the uniform and the normal stream are two independent MT19937 generators that start from the same
state (``init_by_array([s])``). :class:`MTStream` is one such generator:

* uniforms: 53-bit ``(a 2^26 + b) / 2^53`` with ``a``, ``b`` the top 27 and 26 bits of two MT outputs (never 0);
* normals: Octave's 256-level ziggurat (64-bit variant, 54 random bits per try; the tail and wedge tests draw
  uniforms from the normal generator).

Both have a scalar and a vectorised path that consume the generator identically.

Front end for the posterior samplers (:mod:`pydyn.samplers`), Octave-shaped calls::

    r = OctaveRandom(seed)          # rand('state', seed); randn('state', seed)
    r.rand(3); r.randn((4, 2)); r.randperm(6)

with :class:`NumpyRandom` (the same interface on a numpy generator: statistically equivalent, not Dynare's numbers),
:class:`ArrayRandom` (recorded numbers) and :func:`dynare_chain_seeds` (chain ``j`` of a run with seed ``k`` is seeded
with ``k + 1 + 2 + ... + j``, posterior_sampler_initialization.m). ``randperm(n, m)`` takes ``m`` uniforms from the
uniform stream and does a Knuth shuffle.

Front end for the particle filters (:mod:`pydyn.nonlinear_filters`), MATLAB's ``randn(r, c)``/``rand(r, c)`` calls:
:class:`OctaveRandomStream` (seed converted as Octave's ``double2uint32`` does; Dynare's filters reseed with 0 before
each likelihood evaluation, so a pydyn likelihood equals Dynare's under Octave bit for bit),
:class:`NumpyRandomStream` (numpy's PCG64), :class:`ReplayStream` (recorded numbers) and :func:`make_stream`.

Checked against Octave 8.4 on 2 million uniforms and 2 million normals (seeds 1 and 7), on generator state vectors,
on ``randperm`` interleaved with ``rand``/``randn`` (tests/test_samplers.py) and on four seeds of
reference/r_octave_rng.m (tests/test_nonlinear_estimation.py). :class:`OctaveRandom` emulates only integer seeds
0 <= s < 2^32 - 1; a 625-element state vector as returned by ``rand('state')`` (Dynare's
``record.InitialSeeds``/``LastSeeds``) can also be set.

:class:`OldRanlib` is Octave's *old* generators (RANLIB: L'Ecuyer's combined multiplicative generator and the
Ahrens-Dieter FL normal method, all in single precision), which ``rand('seed', s)``/``randn('seed', s)`` switch on.
"""
from __future__ import annotations

import math

import numpy as np

from . import _ckernel

__all__ = ["OldRanlib", "OctaveRandom", "NumpyRandom", "ArrayRandom", "MTStream", "dynare_chain_seeds", "init_by_array",
           "OctaveRandomStream", "NumpyRandomStream", "ReplayStream", "make_stream"]

_M32 = 0xFFFFFFFF


def init_by_array(key) -> np.ndarray:
    """MT19937 state (624 words) after ``init_by_array(key)`` (Matsumoto and Nishimura's reference code)."""
    key = [int(k) & _M32 for k in key]
    from . import _ckernel
    out = _ckernel.mt_init_by_array(key)          # the same integer recurrences in C
    if out is not None:
        return out
    mt = [0] * 624
    mt[0] = 19650218
    for i in range(1, 624):
        mt[i] = (1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & _M32
    i, j = 1, 0
    for _ in range(max(624, len(key))):
        mt[i] = ((mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525)) + key[j] + j) & _M32
        i += 1
        j += 1
        if i >= 624:
            mt[0] = mt[623]
            i = 1
        if j >= len(key):
            j = 0
    for _ in range(623):
        mt[i] = ((mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941)) - i) & _M32
        i += 1
        if i >= 624:
            mt[0] = mt[623]
            i = 1
    mt[0] = 0x80000000
    return np.array(mt, dtype=np.uint32)


# ziggurat tables of randmtzig.cc (normal distribution, ZIGGURAT_TABLE_SIZE 256, 64-bit integers)
_NOR_R = 3.6541528853610088
_NOR_INV_R = 0.27366123732975828
_NOR_AREA = 0.00492867323399
_NMANTISSA = 9007199254740992.0           # 2^53


def _ziggurat_tables():
    ki, wi, fi = [0] * 256, [0.0] * 256, [0.0] * 256
    x1 = _NOR_R
    wi[255] = x1 / _NMANTISSA
    fi[255] = math.exp(-0.5 * x1 * x1)
    ki[0] = int(x1 * fi[255] / _NOR_AREA * _NMANTISSA)
    wi[0] = _NOR_AREA / fi[255] / _NMANTISSA
    fi[0] = 1.0
    for i in range(254, 0, -1):
        x = math.sqrt(-2.0 * math.log(_NOR_AREA / x1 + fi[i + 1]))
        ki[i + 1] = int(x / x1 * _NMANTISSA)
        wi[i] = x / _NMANTISSA
        fi[i] = math.exp(-0.5 * x * x)
        x1 = x
    ki[1] = 0
    return ki, wi, fi


_KI, _WI, _FI = _ziggurat_tables()                       # Python lists (scalar path)
_KI_A, _WI_A, _FI_A = np.array(_KI, dtype=np.int64), np.array(_WI), np.array(_FI)   # arrays (vectorised and compiled paths)
_TABLES = tuple(a.ctypes.data for a in (_KI_A, _WI_A, _FI_A))


def _seed_word(seed) -> int:
    """Strict seed check of :class:`OctaveRandom`: only the seeds whose Octave behaviour was verified."""
    s = float(seed)
    if not (np.isfinite(s) and s == int(s) and 0 <= s < 4294967295.0):
        raise ValueError(f"Octave seed {seed!r}: only integers 0 <= seed < 2^32 - 1 are emulated")
    return int(s)


def _double2uint32(d) -> int:
    """Octave's conversion of a seed value to a 32-bit word (oct-rand.cc)."""
    if not math.isfinite(d):
        return 0
    top = float(_M32)
    d = math.fmod(float(d), top)
    if d < 0:
        d += top
    return int(d)


class MTStream:
    """One MT19937 generator with Octave's conversions (one Octave distribution state).

    Words are drawn from numpy's MT19937 in blocks; the generator state at the start of the current block is kept so
    that :meth:`get_state` is exact at any point."""

    _BLOCK = 65536
    _SMALL = 8                  # below this many numbers the scalar path is faster than the vectorised one

    def __init__(self, seed=None, state=None, *, word=None):
        self._bg_ = None
        if state is not None:
            self.set_state(state)
        elif word is not None:
            self._set(init_by_array([int(word) & _M32]), 624)
        else:
            self.seed(0 if seed is None else seed)

    @property
    def _bg(self):
        """numpy's generator, made when the compiled loop does not run (or when somebody wants its state)."""
        if self._bg_ is None:
            self._bg_ = np.random.MT19937(0)
            self._bg_.state = self._origin
        return self._bg_

    # -- state
    def seed(self, seed):
        """``rand('state', seed)``."""
        self._set(init_by_array([_seed_word(seed)]), 624)

    def set_state(self, state):
        """A 625-element Octave state vector (``rand('state')``): 624 words and the count ``left``."""
        s = np.asarray(state, float).ravel()
        if s.size != 625 or not (0 < s[624] <= 624):
            raise ValueError("an Octave generator state has 625 elements, the last in 1..624")
        self._set(s[:624].astype(np.uint64).astype(np.uint32), 625 - int(s[624]))

    def get_state(self) -> np.ndarray:
        """The state vector Octave would return now (625 doubles)."""
        bg = np.random.MT19937(0)
        bg.state = self._origin
        if self._p:
            bg.random_raw(self._p)
        st = bg.state["state"]
        return np.concatenate([np.asarray(st["key"], np.uint32).astype(float), [625 - int(st["pos"])]])

    def mark(self):
        """The place in the stream, for :meth:`rewind` (cheaper than ``get_state`` and ``set_state``)."""
        return self._origin, self._buf, self._p, self._block

    def rewind(self, mark):
        self._origin, self._buf, self._p, self._block = mark
        self._behind = True

    def _set(self, key, pos):
        self._origin = {"bit_generator": "MT19937", "state": {"key": np.array(key, np.uint32), "pos": int(pos)}}      # at self._buf[0]
        self._buf = np.empty(0, np.uint64)
        self._p = 0
        self._behind = True                       # True: self._bg is not at the end of self._buf (the words came from the compiled loop)
        self._block = min(1024, self._BLOCK)      # (a generator that is asked for a few numbers only makes few)

    # -- raw words
    def _refill(self, need):
        """Make at least ``need`` unread words available: rewind to the first unread word and draw a new block."""
        n = max(int(need), self._block)
        self._block = min(8 * self._block, self._BLOCK)
        out = _ckernel.mt_words(self._origin["state"], self._p, n)      # the lines below, compiled
        if out is not None:
            self._buf, first = out
            self._origin = {**self._origin, "state": first}
            self._p, self._behind = 0, True
            return
        if self._p < len(self._buf) or self._behind:     # unread words: put the generator back at the first of them
            self._bg.state = self._origin
            if self._p:
                self._bg.random_raw(self._p)
            self._behind = False
        self._origin = self._bg.state
        self._buf = self._bg.random_raw(n)
        self._p = 0

    def _take(self, k):
        if self._p + k > len(self._buf):
            self._refill(k)
        out = self._buf[self._p:self._p + k]
        self._p += k
        return out

    def r32(self) -> int:
        if self._p >= len(self._buf):
            self._refill(1)
        v = int(self._buf[self._p])
        self._p += 1
        return v

    # -- scalar path
    def u53(self) -> float:
        while True:
            a = self.r32() >> 5
            b = self.r32() >> 6
            if a or b:
                return (a * 67108864.0 + b) / _NMANTISSA

    def normal(self) -> float:
        ki, wi, fi = _KI, _WI, _FI
        while True:
            lo = self.r32()
            hi = self.r32() & 0x3FFFFF
            r = (hi << 32) | lo
            rabs = r >> 1
            idx = rabs & 0xFF
            x = (-rabs if (r & 1) else rabs) * wi[idx]
            if rabs < ki[idx]:
                return x
            if idx == 0:
                while True:
                    xx = -_NOR_INV_R * math.log(self.u53())
                    yy = -math.log(self.u53())
                    if yy + yy > xx * xx:
                        break
                return (-_NOR_R - xx) if (rabs & 0x100) else (_NOR_R + xx)
            if (fi[idx - 1] - fi[idx]) * self.u53() + fi[idx] < math.exp(-0.5 * x * x):
                return x

    # -- compiled path (_ckernels/kalman.c; same words, same numbers)
    def _compiled(self, name, k):
        """``k`` numbers from the compiled loop, or None without it."""
        L = _ckernel.lib()
        if L is None:
            return None
        out = np.empty(k)
        need = 2 * k
        while True:
            n = len(self._buf) - self._p
            if n < need:
                self._refill(need)
                n = len(self._buf)
            w = _ckernel._addr(self._buf) + 8 * self._p
            o = _ckernel._addr(out)
            used = L.pydyn_rng_uniforms(w, n, k, o) if name == "u" else L.pydyn_rng_normals(w, n, k, *_TABLES, o)
            if used >= 0:
                self._p += used
                return out
            need = n + 2 * k + 64                 # the rejections took more words than there were

    # -- vectorised path (same consumption of words as the scalar path)
    def uniforms(self, k: int) -> np.ndarray:
        """``k`` uniforms (1-D array)."""
        k = int(k)
        if k > 2:
            out = self._compiled("u", k)
            if out is not None:
                return out
        if k < self._SMALL:
            return np.array([self.u53() for _ in range(k)], float)
        out = np.empty(k)
        got = 0
        while got < k:
            m = k - got
            w = self._take(2 * m)
            a = (w[0::2] >> np.uint64(5)).astype(np.float64)
            b = (w[1::2] >> np.uint64(6)).astype(np.float64)
            bad = (a == 0) & (b == 0)
            if bad.any():                       # u53 rejects a zero (probability 2^-53)
                f = int(np.argmax(bad))
                self._p -= 2 * (m - f) - 2      # the rejected pair stays consumed
                out[got:got + f] = (a[:f] * 67108864.0 + b[:f]) / _NMANTISSA
                got += f
                continue
            out[got:] = (a * 67108864.0 + b) / _NMANTISSA
            got = k
        return out

    def normals(self, k: int) -> np.ndarray:
        """``k`` standard normals (1-D array)."""
        k = int(k)
        if k > 2:
            out = self._compiled("n", k)
            if out is not None:
                return out
        if k < self._SMALL:
            return np.array([self.normal() for _ in range(k)], float)
        out = np.empty(k)
        got = 0
        while got < k:
            m = min(k - got, 4096)
            w = self._take(2 * m)
            lo = w[0::2]
            hi = w[1::2] & np.uint64(0x3FFFFF)
            r = (hi << np.uint64(32)) | lo
            rabs = (r >> np.uint64(1)).astype(np.int64)
            idx = rabs & 0xFF
            x = np.where((r & np.uint64(1)) == 1, -rabs, rabs).astype(np.float64) * _WI_A[idx]
            ok = rabs < _KI_A[idx]
            if ok.all():
                out[got:got + m] = x
                got += m
                continue
            f = int(np.argmin(ok))               # first number that needs the slow path
            out[got:got + f] = x[:f]
            got += f
            self._p -= 2 * (m - f)               # give back its words; the scalar path redraws it
            out[got] = self.normal()
            got += 1
        return out


# ====================================================================== sampler front end (Octave-shaped calls)
def _shape(size):
    if size is None:
        return ()
    return (int(size),) if np.isscalar(size) else tuple(int(s) for s in size)


def _knuth_shuffle(rv, n, m):
    iv = list(range(n))
    for i in range(m):
        k = i + int(math.floor(rv[i] * (n - i)))
        iv[i], iv[k] = iv[k], iv[i]
    return np.array(iv[:m], int)                  # 0-based


class OctaveRandom:
    """Octave's uniform and normal generators after ``rand('state', seed); randn('state', seed)``.

    ``rand(size)`` / ``randn(size)`` return arrays filled in column-major order (``rand(3)`` is a vector of three
    numbers here, not Octave's 3 x 3 matrix); without ``size`` a float. ``randperm(n, m)`` as Octave's."""

    def __init__(self, seed=0, state_u=None, state_n=None):
        self.u = MTStream(seed, state_u)
        self.n = MTStream(seed, state_n)
        self.old = False                  # rand('seed', s) switches every distribution to the old generators
        self.rl = OldRanlib()

    @staticmethod
    def _fill(shape, stream_vec, scalar):
        if not shape:
            return scalar()
        return stream_vec(int(np.prod(shape))).reshape(shape, order="F")

    def rand(self, size=None):
        if size is None:
            return self.u.u53()
        if type(size) is int:
            return self.u.uniforms(size)
        return self._fill(_shape(size), self.u.uniforms, self.u.u53)

    def randn(self, size=None):
        if type(size) is int:
            return self.n.normals(size)
        return self._fill(_shape(size), self.n.normals, self.n.normal)

    def randperm(self, n, m=None):
        m = n if m is None else m
        return _knuth_shuffle([self.u.u53() for _ in range(m)], n, m)

    def get_state(self):
        return self.u.get_state(), self.n.get_state()


class NumpyRandom:
    """The interface of :class:`OctaveRandom` on a numpy ``Generator`` (pydyn's default random numbers)."""

    def __init__(self, rng=None):
        self.rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

    def rand(self, size=None):
        s = _shape(size)
        return float(self.rng.random()) if not s else self.rng.random(s)

    def randn(self, size=None):
        s = _shape(size)
        return float(self.rng.standard_normal()) if not s else self.rng.standard_normal(s)

    def randperm(self, n, m=None):
        m = n if m is None else m
        return _knuth_shuffle(self.rng.random(m), n, m)


class ArrayRandom:
    """Uniforms and normals taken in order from given arrays (random numbers recorded elsewhere); raises
    ``IndexError`` when one runs out."""

    def __init__(self, uniforms=(), normals=()):
        self._u = np.asarray(uniforms, float).ravel()
        self._z = np.asarray(normals, float).ravel()
        self.iu = self.iz = 0

    def _take(self, arr, attr, shape):
        n = int(np.prod(shape)) if shape else 1
        i = getattr(self, attr)
        if i + n > arr.size:
            raise IndexError("ArrayRandom: not enough recorded random numbers")
        setattr(self, attr, i + n)
        v = arr[i:i + n]
        return float(v[0]) if not shape else v.reshape(shape, order="F")

    def rand(self, size=None):
        return self._take(self._u, "iu", _shape(size))

    def randn(self, size=None):
        return self._take(self._z, "iz", _shape(size))

    def randperm(self, n, m=None):
        m = n if m is None else m
        rv = self.rand(m) if m else np.zeros(0)
        return _knuth_shuffle(np.atleast_1d(rv), n, m)


def dynare_chain_seeds(seed: int, nblocks: int) -> list:
    """Seeds of Dynare's chains 1..nblocks for a run with ``set_dynare_seed(seed)`` (default 0):
    ``seed + 1``, ``seed + 1 + 2``, ... (posterior_sampler_initialization.m adds ``j`` to the seed cumulatively)."""
    out, s = [], int(seed)
    for j in range(1, nblocks + 1):
        s += j
        out.append(s)
    return out


# ====================================================================== particle-filter front end (randn(r, c) calls)
class OctaveRandomStream:
    """The numbers of Octave's ``rand(r, c)`` and ``randn(r, c)`` after ``rand('state', seed)`` and
    ``randn('state', seed)`` (two independent Mersenne Twisters), filled in column-major order. Any finite seed is
    reduced to 32 bits as Octave does (``double2uint32``)."""

    def __init__(self, seed=0):
        word = _double2uint32(seed)
        self._u = MTStream(word=word)
        self._n = MTStream(word=word)

    def randn(self, r, c=1):
        return self._n.normals(int(r) * int(c)).reshape((int(r), int(c)), order="F")

    def rand(self, r, c=1):
        return self._u.uniforms(int(r) * int(c)).reshape((int(r), int(c)), order="F")


class NumpyRandomStream:
    """numpy's PCG64 generators (one for uniform, one for normal numbers), column-major fill."""

    def __init__(self, seed=0):
        su, sn = np.random.SeedSequence(seed).spawn(2)
        self._u = np.random.default_rng(su)
        self._n = np.random.default_rng(sn)

    def randn(self, r, c=1):
        return self._n.standard_normal((int(c), int(r))).T

    def rand(self, r, c=1):
        return self._u.random((int(c), int(r))).T


class ReplayStream:
    """Replays recorded normal and uniform numbers in order (column-major fill); raises ``RuntimeError`` when more
    are requested than were recorded."""

    def __init__(self, normals=(), uniforms=()):
        self.normals = np.asarray(normals, float).ravel(order="F")
        self.uniforms = np.asarray(uniforms, float).ravel(order="F")
        self.i_n = self.i_u = 0

    def randn(self, r, c=1):
        k = int(r) * int(c)
        if self.i_n + k > self.normals.size:
            raise RuntimeError("ReplayStream: not enough recorded normal numbers")
        out = self.normals[self.i_n:self.i_n + k]
        self.i_n += k
        return out.reshape((int(r), int(c)), order="F")

    def rand(self, r, c=1):
        k = int(r) * int(c)
        if self.i_u + k > self.uniforms.size:
            raise RuntimeError("ReplayStream: not enough recorded uniform numbers")
        out = self.uniforms[self.i_u:self.i_u + k]
        self.i_u += k
        return out.reshape((int(r), int(c)), order="F")


def make_stream(spec, seed=0):
    """A fresh stream from ``spec``: ``'octave'`` (default), ``'numpy'``, a callable returning a stream
    (called with no argument), or a stream instance (returned as is)."""
    if spec is None or spec == "octave":
        return OctaveRandomStream(seed)
    if spec == "numpy":
        return NumpyRandomStream(seed)
    if callable(spec) and not hasattr(spec, "randn"):
        return spec()
    if hasattr(spec, "randn") and hasattr(spec, "rand"):
        return spec
    raise ValueError(f"unknown random stream {spec!r}: use 'octave', 'numpy', a stream or a factory")


# ---- Octave's old generators (liboctave/external/ranlib: ignlgi.f, ranf.f, snorm.f, genunf.f, gennor.f, setsd.f,
# getsd.f, wrap.f; liboctave/numeric/oct-rand.cc do_seed).  Everything the Fortran does in REAL*4 is rounded to
# single precision after each operation (a double operation on two singles, rounded once, is the single result).

_f32 = np.float32


def _r(x):
    return float(_f32(x))


def _tab(s):
    return [_r(float(v)) for v in s.split()]


_SN_A = _tab("0.0 .3917609E-1 .7841241E-1 .1177699 .1573107 .1970991 .2372021 .2776904 .3186394 .3601299 .4022501 "
             ".4450965 .4887764 .5334097 .5791322 .6260990 .6744898 .7245144 .7764218 .8305109 .8871466 .9467818 "
             "1.009990 1.077516 1.150349 1.229859 1.318011 1.417797 1.534121 1.675940 1.862732 2.153875")
_SN_D = _tab("0.0 0.0 0.0 0.0 0.0 .2636843 .2425085 .2255674 .2116342 .1999243 .1899108 .1812252 .1736014 .1668419 "
             ".1607967 .1553497 .1504094 .1459026 .1417700 .1379632 .1344418 .1311722 .1281260 .1252791 .1226109 "
             ".1201036 .1177417 .1155119 .1134023 .1114027 .1095039")
_SN_T = _tab(".7673828E-3 .2306870E-2 .3860618E-2 .5438454E-2 .7050699E-2 .8708396E-2 .1042357E-1 .1220953E-1 "
             ".1408125E-1 .1605579E-1 .1815290E-1 .2039573E-1 .2281177E-1 .2543407E-1 .2830296E-1 .3146822E-1 "
             ".3499233E-1 .3895483E-1 .4345878E-1 .4864035E-1 .5468334E-1 .6184222E-1 .7047983E-1 .8113195E-1 "
             ".9462444E-1 .1123001 .1364980 .1716886 .2276241 .3304980 .5847031")
_SN_H = _tab(".3920617E-1 .3932705E-1 .3950999E-1 .3975703E-1 .4007093E-1 .4045533E-1 .4091481E-1 .4145507E-1 "
             ".4208311E-1 .4280748E-1 .4363863E-1 .4458932E-1 .4567523E-1 .4691571E-1 .4833487E-1 .4996298E-1 "
             ".5183859E-1 .5401138E-1 .5654656E-1 .5953130E-1 .6308489E-1 .6737503E-1 .7264544E-1 .7926471E-1 "
             ".8781922E-1 .9930398E-1 .1155599 .1404344 .1836142 .2790016 .7010474")
assert (len(_SN_A), len(_SN_D), len(_SN_T), len(_SN_H)) == (32, 31, 31, 31)
_RANF_SCALE = _r(4.656613057e-10)
_M1, _M2, _A1, _A2 = 2147483563, 2147483399, 40014, 40692


def _fit_range(i, lo, hi):
    """oct-rand.cc force_to_fit_range."""
    i = abs(i)
    if i < lo:
        i = lo
    elif i > hi:
        i = i % hi
    return i


class OldRanlib:
    """RANLIB as Octave links it: 32 generators, each with a current seed (two integers); ``setcgn`` selects
    the current one (Octave selects the generator of the distribution: uniform 1, normal 2).  A generator that
    nothing has seeded holds a clock-based seed in Octave, so drawing from it is refused (``seeded`` is False)."""

    UNIFORM, NORMAL = 1, 2

    def __init__(self):
        self.cur = self.UNIFORM
        self.seed = {}                    # generator -> [cg1, cg2]

    def setcgn(self, g):
        self.cur = g

    def seeded(self):
        return self.cur in self.seed

    def setsd(self, i0, i1):
        self.seed[self.cur] = [i0, i1]

    def seed_from_double(self, d):
        """oct-rand.cc rand::do_seed(double) on a little-endian machine, then setsd on the current generator."""
        import struct
        lo, hi = struct.unpack("<ii", struct.pack("<d", float(d)))
        self.setsd(_fit_range(lo, 1, _M1), _fit_range(hi, 1, _M2))

    def getsd_double(self):
        import struct
        s1, s2 = self.seed[self.cur]
        return struct.unpack("<d", struct.pack("<ii", s1, s2))[0]

    def ignlgi(self):
        sd = self.seed[self.cur]
        s1, s2 = sd
        k = s1 // 53668
        s1 = _A1 * (s1 - k * 53668) - k * 12211
        if s1 < 0:
            s1 += _M1
        k = s2 // 52774
        s2 = _A2 * (s2 - k * 52774) - k * 3791
        if s2 < 0:
            s2 += _M2
        sd[0], sd[1] = s1, s2
        z = s1 - s2
        if z < 1:
            z += _M1 - 1
        return z

    def ranf(self):
        return _r(_r(self.ignlgi()) * _RANF_SCALE)

    def snorm(self):
        """snorm.f (Ahrens and Dieter's FL method), with its GO TO structure."""
        a, d, t, h = _SN_A, _SN_D, _SN_T, _SN_H
        ranf = self.ranf
        u = ranf()
        s = 0.0
        if u > 0.5:
            s = 1.0
        u = _r(_r(u + u) - s)
        u = _r(32.0 * u)
        i = int(u)
        if i == 32:
            i = 31
        w = aa = tt = ustar = 0.0
        pc = 100 if i == 0 else 30
        while True:
            if pc == 30:
                ustar = _r(u - float(i))
                aa = a[i - 1]
                pc = 40
            elif pc == 40:
                if ustar <= t[i - 1]:
                    pc = 60
                else:
                    w = _r(_r(ustar - t[i - 1]) * h[i - 1])
                    pc = 50
            elif pc == 50:
                y = _r(aa + w)
                return -y if s == 1.0 else y
            elif pc == 60:
                u = ranf()
                w = _r(u * _r(a[i] - aa))
                tt = _r(_r(_r(0.5 * w) + aa) * w)
                pc = 80
            elif pc == 70:
                tt = u
                ustar = ranf()
                pc = 80
            elif pc == 80:
                if ustar > tt:
                    pc = 50
                else:
                    u = ranf()
                    if ustar >= u:
                        pc = 70
                    else:
                        ustar = ranf()
                        pc = 40
            elif pc == 100:
                i = 6
                aa = a[31]
                pc = 120
            elif pc == 110:
                aa = _r(aa + d[i - 1])
                i += 1
                pc = 120
            elif pc == 120:
                u = _r(u + u)
                pc = 110 if u < 1.0 else 130
            elif pc == 130:
                u = _r(u - 1.0)
                pc = 140
            elif pc == 140:
                w = _r(u * d[i - 1])
                tt = _r(_r(_r(0.5 * w) + aa) * w)
                pc = 160
            elif pc == 150:
                tt = u
                pc = 160
            elif pc == 160:
                ustar = ranf()
                if ustar > tt:
                    pc = 50
                else:
                    u = ranf()
                    if ustar >= u:
                        pc = 150
                    else:
                        u = ranf()
                        pc = 140

    def uniforms(self, n):
        """dgenunf(0, 1): genunf = low + (high - low) * ranf() in single precision, returned as double."""
        return np.array([self.ranf() for _ in range(n)], float)

    def normals(self, n):
        """dgennor(0, 1): sd * snorm() + av in single precision."""
        return np.array([self.snorm() for _ in range(n)], float)
