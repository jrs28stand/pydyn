# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Record-and-replay of Octave's unseeded generators (``randg``, ``rande`` ...), for tests and acceptance runs.

Dynare's ``set_dynare_seed`` seeds Octave's ``rand`` and ``randn`` but not ``randg`` (gamma, and through ``gamrnd`` and
``betarnd`` the gamma, beta and inverse gamma priors), ``rande`` (``wblrnd``, the Weibull prior) or ``randp``: a Dynare run that
draws from them cannot be repeated, in Octave or here.  The way to compare pydyn with such a run is to record the numbers
Octave's generators returned and make pydyn use them:

* Octave side (reference generation only): ``tools/replay_octave/randg.m`` and ``rande.m`` shadow the built-ins, call
  ``builtin(...)`` and append every call (the arguments, their shapes and the values returned) to the file named by the
  environment variable ``PYDYN_REPLAY_RECORD``, one JSON line per call; the numbers returned are the built-in's, unchanged.
* pydyn side: the code that draws calls :func:`randg` / :func:`rande` with the arguments Octave's own code uses (``gamrnd(k, theta)``
  is ``theta * randg(k, sz, "double")`` or ``theta(valid) .* randg(k(valid), "double")``, ``betarnd`` is two ``randg`` calls ...).
  Normally they return numbers of a numpy generator.  With a recording *activated* they return the recorded values, in call order;
  a call whose function, arguments (values and shapes) or number differs from the recording, or that comes after the last
  recorded call, raises :class:`ReplayError`.

The switch is explicit and never on by default: :func:`using` (a context manager, for tests), :func:`activate` / :func:`deactivate`,
or the environment variable ``PYDYN_REPLAY_FILE`` (read when a generator is first called: the acceptance runner sets it per test
from ``PYDYN_ACCEPT_REPLAY_DIR``).  See docs/REPLAY.md.
"""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

import numpy as np


class ReplayError(RuntimeError):
    """The replayed calls do not follow the recording."""


def _num(x):
    return {"NaN": np.nan, "Inf": np.inf, "-Inf": -np.inf}.get(x, x) if isinstance(x, str) else x


def _array(d):
    shape = tuple(d["shape"])
    data = np.array([_num(v) for v in d["data"]], float)
    return data.reshape(shape, order="F") if data.size else np.zeros(shape)


class Recording:
    """The calls of a recording file in order, and the position of the next one."""

    def __init__(self, path):
        self.path = Path(path)
        self.calls = []
        for n, line in enumerate(self.path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            c = json.loads(line)
            c["args"] = [a if isinstance(a, str) else _array(a) for a in c["args"]]
            c["out"] = _array(c["out"])
            self.calls.append(c)
        self.pos = 0

    def next(self, fn, args):
        where = f"{self.path.name}, call {self.pos + 1} of {len(self.calls)}"
        if self.pos >= len(self.calls):
            raise ReplayError(f"{fn}: the recording is exhausted ({where}): pydyn makes more calls than Octave did")
        c = self.calls[self.pos]
        if c["fn"] != fn:
            raise ReplayError(f"{fn}: the recording has a call to {c['fn']} here ({where})")
        if len(args) != len(c["args"]):
            raise ReplayError(f"{fn}: {len(args)} arguments, the recording has {len(c['args'])} ({where})")
        for i, (a, b) in enumerate(zip(args, c["args"])):
            if isinstance(a, str) or isinstance(b, str):
                if a != b:
                    raise ReplayError(f"{fn}: argument {i + 1} is {a!r}, the recording has {b!r} ({where})")
                continue
            a = np.asarray(a, float)
            if a.shape != b.shape and not (a.ndim <= 1 and a.size == b.size and 1 in b.shape and a.ndim == 1):
                raise ReplayError(f"{fn}: argument {i + 1} has shape {a.shape}, the recording has {b.shape} ({where})")
            if not np.allclose(a.ravel(order="F"), b.ravel(order="F"), rtol=1e-12, atol=0, equal_nan=True):
                raise ReplayError(f"{fn}: argument {i + 1} is {a.ravel(order='F')[:4]}..., the recording has "
                                  f"{b.ravel(order='F')[:4]}... ({where})")
        self.pos += 1
        return c["out"]

    def finished(self):
        return self.pos == len(self.calls)


_active: Recording | None = None
_env_checked = False


def activate(path) -> Recording:
    """Replay the recording in ``path`` from its first call."""
    global _active
    _active = Recording(path)
    return _active


def deactivate():
    global _active, _env_checked
    _active = None
    _env_checked = True


def current() -> Recording | None:
    """The active recording (the one named by ``PYDYN_REPLAY_FILE`` is activated at the first call), or None."""
    global _env_checked
    if _active is None and not _env_checked:
        _env_checked = True
        p = os.environ.get("PYDYN_REPLAY_FILE")
        if p:
            activate(p)
    return _active


@contextlib.contextmanager
def using(path):
    """``with replay.using(path) as rec:`` replays the recording inside the block; afterwards the previous state is restored."""
    global _active, _env_checked
    old, old_env = _active, _env_checked
    _active, _env_checked = Recording(path), True
    try:
        yield _active
    finally:
        _active, _env_checked = old, old_env


_gen = np.random.default_rng(0)

NOTICE = ("{name}: no recorded Octave numbers are being replayed, so the gamma / exponential draws (gamrnd, betarnd, wblrnd of the prior "
          "draws, randg and rande of MATLAB code) come from numpy's generator, not from Octave's {name} stream: the distribution is "
          "the same, the individual draws are not Dynare's (the results agree in distribution, not draw by draw)")


def _notice(name):
    """Once per run (and message): the unreplayed draws are numpy's."""
    from .dynare_bugs import warn_outer
    from .options import UnsupportedOptionWarning
    warn_outer(NOTICE.format(name=name), UnsupportedOptionWarning, stacklevel=3)


def seed(s):
    """Reseed the numpy generator behind the unreplayed calls."""
    global _gen
    _gen = np.random.default_rng(s)


def randg(a, sz=None, cls="double"):
    """Octave's ``randg(a)``, ``randg(a, sz, cls)`` or ``randg(a, cls)`` (``a`` an array, ``sz`` the optional size vector).  The
    result has the shape of ``a`` (or ``sz``), column-major.  Replays the recording when one is active, else numpy's gamma."""
    a_arr = np.asarray(a, float)
    a_arr = a_arr.reshape(1, 1) if a_arr.ndim == 0 else (a_arr.reshape(-1, 1) if a_arr.ndim == 1 else a_arr)   # Octave: a column
    args = [a_arr] + ([np.asarray(sz, float).reshape(1, -1)] if sz is not None else []) + [cls]
    rec = current()
    out_shape = tuple(int(v) for v in np.ravel(sz)) if sz is not None else (a_arr.shape if a_arr.ndim == 2 else (a_arr.size, 1))
    if rec is not None:
        out = rec.next("randg", args)
        if out.shape != out_shape and out.size != int(np.prod(out_shape)):
            raise ReplayError(f"randg: the recorded result has shape {out.shape}, the call asks for {out_shape}")
        return out.reshape(out_shape, order="F")
    _notice("randg")
    shape_a = np.broadcast_to(a_arr, out_shape) if a_arr.size == 1 else a_arr.reshape(out_shape, order="F")
    return _gen.standard_gamma(shape_a)


def rande(sz, cls="double"):
    """Octave's ``rande(sz, cls)``: standard exponential numbers of size ``sz`` (a vector), column-major."""
    sz_arr = np.asarray(sz, float).reshape(1, -1)
    out_shape = tuple(int(v) for v in sz_arr.ravel())
    if len(out_shape) == 1:
        out_shape = (out_shape[0], out_shape[0])
    rec = current()
    if rec is not None:
        out = rec.next("rande", [sz_arr, cls])
        return out.reshape(out_shape, order="F")
    _notice("rande")
    return _gen.standard_exponential(out_shape)
