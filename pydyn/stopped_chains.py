# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
"""Metropolis-Hastings chains in several processes that stop because one of the processes dies: what is kept, and how to go on.

While chains run in worker processes, each writes its draws, with the state of its random numbers, a few times a second into memory that it
shares with the main process.  When a process dies (:class:`pydyn._parallel.WorkerDied`; usually the operating system killed it because memory
ran out) the draws of all chains up to that moment are therefore still there: ``sample()`` raises :class:`ChainsStopped`, whose
``stopped`` is a :class:`StoppedChains` (also ``Estimation.stopped_chains``, and a file).  The same call with ``recover=`` that object or file
goes on from there and gives the numbers of a run that was never stopped."""
from __future__ import annotations

import json
import mmap
import os
import tempfile
import time
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._parallel import ParallelFallbackWarning, WorkerDied, how_it_ended, map_forked
from .estimation import EstimationError

EVERY = 0.2                 # seconds between two records of a chain
_STATE = 2 * 625 * 8 + 8    # bytes for the state of the random numbers


# ------------------------------------------------------------------------------------------------ the state of the random numbers
def pack(r) -> bytes:
    """An int (uniform numbers used), an ``OctaveRandom`` or a ``NumpyRandom`` as bytes."""
    if isinstance(r, (int, np.integer)):
        return b"U" + str(int(r)).encode()
    if hasattr(r, "get_state"):
        return b"O" + np.concatenate(r.get_state()).tobytes()
    return b"N" + json.dumps(r.rng.bit_generator.state).encode()


def unpack(b: bytes, r=None):
    """The int, or ``r`` with the state set."""
    kind, b = b[:1], b[1:]
    if kind == b"U":
        return int(b)
    if kind == b"O":
        from .octave_rng import OctaveRandom
        v = np.frombuffer(b, float)
        r.__dict__.update(OctaveRandom(0, state_u=v[:625].copy(), state_n=v[625:].copy()).__dict__)
    else:
        r.rng.bit_generator.state = json.loads(b)
    return r


class Record:
    """What one chain has done, in memory shared with the main process.  ``save`` is called by the chain, ``read`` by the main process."""

    def __init__(self, replic, n, snaps=0):
        self.replic, self.n, self.snaps = replic, n, snaps
        sizes = [16, 2 * 32, 2 * _STATE, 8 * replic * (n + 3), 8 * snaps * 1251]
        self._map = mmap.mmap(-1, sum(sizes))
        at = np.cumsum([0] + sizes)
        self.head = np.frombuffer(self._map, np.int64, 2, at[0])
        self.info = np.frombuffer(self._map, np.int64, 8, at[1]).reshape(2, 4)    # draws, bytes of the state, states kept for the files, flag
        self.state = np.frombuffer(self._map, np.uint8, 2 * _STATE, at[2]).reshape(2, _STATE)
        self.data = np.frombuffer(self._map, float, replic * (n + 3), at[3]).reshape(replic, n + 3)
        self.snap = np.frombuffer(self._map, float, snaps * 1251, at[4]).reshape(snaps, 1251)
        self._done, self._next = 0, 0.0

    def due(self) -> bool:
        return time.perf_counter() >= self._next

    def save(self, done, draws, logpo, acc, neval, state, snap=None, flag=True):
        """The first ``done`` draws of the chain; ``state``: of the random numbers after them."""
        d, a = self.data, self._done
        d[a:done, :self.n], d[a:done, self.n], d[a:done, self.n + 1] = draws[a:done], logpo[a:done], acc[a:done]
        d[a:done, self.n + 2] = 1.0 if neval is None else neval[a:done]
        k = 0
        for k, (count, (u, v)) in enumerate(sorted((snap or {}).items()), 1):
            self.snap[k - 1] = np.concatenate([[count], u, v])
        b = pack(state)
        slot = 1 - int(self.head[0])                  # the other one stays valid if the process dies here
        self.state[slot, :len(b)] = np.frombuffer(b, np.uint8)
        self.info[slot] = done, len(b), k, bool(flag)
        self.head[0] = slot
        self._done, self._next = done, time.perf_counter() + EVERY

    def read(self):
        slot = int(self.head[0])
        done, nb, k, flag = (int(v) for v in self.info[slot])
        d = self.data[:done].copy()
        return dict(draws=d[:, :self.n], log_posterior=d[:, self.n], accepted=d[:, self.n + 1], neval=d[:, self.n + 2],
                    state=self.state[slot, :nb].tobytes(), snap=self.snap[:k].copy(), flag=flag)


# ------------------------------------------------------------------------------------------------ what is kept
@dataclass
class StoppedChains:
    """The draws made before the chains stopped (``draws``, ``log_posterior``, ``accepted``, ``neval``: one array per chain, of different
    lengths) and what is needed to go on.  ``done``: draws per chain, ``replic``: draws asked for."""
    names: list
    method: str
    replic: int
    seed: int
    starts: np.ndarray
    start_log_posterior: np.ndarray
    proposal_chol: np.ndarray
    jscale_vector: np.ndarray
    jscale: float
    center: np.ndarray
    chains: list = field(repr=False, default_factory=list)       # what Record.read gives, one per chain
    extra: dict = field(default_factory=dict)                    # the caller's own (pydyn.mh_files)

    done = property(lambda self: [len(c["log_posterior"]) for c in self.chains])
    draws = property(lambda self: [c["draws"] for c in self.chains])
    log_posterior = property(lambda self: [c["log_posterior"] for c in self.chains])
    accepted = property(lambda self: [c["accepted"] for c in self.chains])
    neval = property(lambda self: [c["neval"] for c in self.chains])

    def arrays(self) -> dict:
        d = {"stopped_chains": np.array([1.0]), "nchains": np.array([float(len(self.chains))]), "replic": np.array([float(self.replic)]),
             "text": np.frombuffer(json.dumps([list(self.names), self.method, int(self.seed), self.extra]).encode(), np.uint8).astype(float)}
        for k in ("starts", "start_log_posterior", "proposal_chol", "jscale_vector", "jscale", "center"):
            v = getattr(self, k)
            d[k] = np.zeros((0, 0)) if v is None else np.asarray(v, float)
        for j, c in enumerate(self.chains, 1):
            for k, v in c.items():
                d[f"{k}_{j}"] = np.frombuffer(v, np.uint8).astype(float) if k == "state" else v
        return d

    @classmethod
    def from_arrays(cls, d):
        def text(k):
            return np.asarray(d[k], float).ravel().astype(np.uint8).tobytes()
        names, method, seed, extra = json.loads(text("text"))
        nb, n = int(np.ravel(d["nchains"])[0]), len(names)
        chains = []
        for j in range(1, nb + 1):
            chains.append(dict(draws=np.asarray(d[f"draws_{j}"], float).reshape(-1, n), state=text(f"state_{j}"),
                               snap=np.asarray(d[f"snap_{j}"], float).reshape(-1, 1251),
                               **{k: np.asarray(d[f"{k}_{j}"], float).ravel() for k in ("log_posterior", "accepted", "neval")}))
            if f"flag_{j}" in d:                                 # the slice sampler's use_prior_draws of the chain
                chains[-1]["flag"] = int(np.ravel(d[f"flag_{j}"])[0])
        chol = np.asarray(d["proposal_chol"], float)
        return cls(names, method, int(np.ravel(d["replic"])[0]), seed, np.asarray(d["starts"], float).reshape(nb, n),
                   np.asarray(d["start_log_posterior"], float).ravel(), chol.reshape(n, n) if chol.size else None,
                   np.asarray(d["jscale_vector"], float).ravel(), float(np.ravel(d["jscale"])[0]), np.asarray(d["center"], float).ravel(),
                   chains, extra)

    def save(self, path):
        np.savez_compressed(path, **self.arrays())

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            if "stopped_chains" not in z.files:
                raise EstimationError(f"recover: {path} does not hold stopped chains")
            return cls.from_arrays({k: z[k] for k in z.files})


class ChainsStopped(EstimationError):
    """The chains stopped because one of their processes died.  ``stopped``: a :class:`StoppedChains`; ``path``: its file, or None."""

    def __init__(self, text, stopped, path=None):
        super().__init__(text)
        self.stopped, self.path = stopped, path


# ------------------------------------------------------------------------------------------------ for the two samplers
def read(recover, names, method, replic, nblocks, seed):
    """The :class:`StoppedChains` of the argument ``recover`` of ``sample()``, compared with the arguments of the call."""
    st = recover if isinstance(recover, StoppedChains) else StoppedChains.load(recover)
    for what, got, was in (("parameters", list(names), list(st.names)), ("sampler", method, st.method), ("number of draws (replic, mh_replic)", replic, st.replic),
                           ("number of chains (nblocks, mh_nblocks)", nblocks, len(st.chains)), ("seed", seed, st.seed)):
        if got != was:
            raise EstimationError(f"recover: the {what} of this call ({got}) differs from that of the stopped run ({was}); repeat the call as it was "
                                  "and add recover=... only")
    return st


def _write(st, save):
    """The file next to the one the call was to write, else in the present folder, else in the system's folder for temporary files."""
    name = f"pydyn_stopped_chains_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.npz"
    places = [Path(name), Path(tempfile.gettempdir()) / name]
    if save is not None and not hasattr(save, "write"):
        p = Path(str(save))
        places.insert(0, p.with_name((p.name[:-4] if p.name.endswith(".npz") else p.name) + ".stopped.npz"))
    for p in places:
        try:
            st.save(p)
            return p.resolve()
        except OSError:
            continue
    return None


_KEEPS_STATE = re.compile(r"\b(rand|randn|randi|randperm|randg|rng|set_dynare_seed|persistent|assignin)\b")


def _steady_state_file_keeps_state(model):
    """Whether the .m steady state file in use, or a file beside it that it names, has persistent variables or random numbers."""
    f = getattr(model, "steady_state_file", None) if model.steady_state_model is None and model.steady_state_fn is None else None
    todo, done = [] if f is None else [f], set()
    while todo:
        f = todo.pop()
        done.add(f)
        try:
            text = re.sub(r"%[^\n]*", "", f.read_text(errors="replace"))
        except OSError:
            continue
        if _KEEPS_STATE.search(text):
            return True
        words = set(re.findall(r"[A-Za-z_]\w*", text))
        todo += [g for g in f.parent.glob("*.m") if g.stem in words and g not in done]
    return False


def carried_between_chains(est, own_streams=False):
    """Why a chain's numbers depend on the chains run before it, or None.  ``own_streams``: every chain's generator stands for Dynare's global
    stream while it runs (rng='octave'), so what the likelihood draws from that stream is the chain's own.

    Only what is known to keep state counts. Code that pydyn cannot look into (a Python ``steady_state_fn``, external functions, a prior
    restrictions file) does not stop chains from running side by side, as in Dynare, whose parallel chains are processes of their own."""
    from . import optimal_policy
    if optimal_policy.is_discretionary(est.model):
        return "the objective depends on the evaluations before it (discretionary_policy_1.m starts each solution from the previous one)"
    if est.options.get("lyapunov_fp"):
        return "the objective depends on the evaluations before it (lyapunov_symm.m's fixed point starts from the previous solution)"
    if _steady_state_file_keeps_state(est.model):
        return "the steady state file has persistent variables or draws random numbers"
    if own_streams:
        return None
    if getattr(getattr(est, "particle", None), "initialization", None) == 2:
        return "nonlinear_filter_initialization=2 draws the initial particles from one random stream, which every evaluation moves on"
    if (getattr(est, "global_rng", None) is not None and getattr(est.model, "_replicate_dynare_bugs", False)
            and getattr(est, "uses_inversion_filter", lambda: False)()):
        return "the inversion filter draws from Dynare's global random stream under replicate_dynare_bugs"
    return None


def _noting_warnings(est, chain, j, record):
    """``chain(j, record)`` in a worker process, with what would be lost there: its warnings and the Dynare bugs it has reported."""
    from . import dynare_bugs
    with warnings.catch_warnings(record=True) as said:       # the filters in force stay
        out = chain(j, record)
    state = dynare_bugs._CURRENT.get()
    return (out, [(str(w.message), w.category, w.filename, w.lineno) for w in said],
            set(getattr(est.model, "_dynare_bug_seen", ())), set() if state is None else set(state.seen))


def _pass_on(est, results):
    """The warnings of the workers, issued here (each text once), and the chains' results."""
    from . import dynare_bugs
    state, given = dynare_bugs._CURRENT.get(), set()
    for _, said, bugs, run_seen in results:
        for text, category, filename, lineno in said:
            if (text, category) not in given:
                given.add((text, category))
                warnings.warn_explicit(text, category, filename, lineno)
        if hasattr(est.model, "_dynare_bug_seen"):
            est.model._dynare_bug_seen |= bugs
        if state is not None:
            state.seen |= run_seen
    return [r[0] for r in results]


def run(est, chain, nblocks, workers, make_stopped, save=None, snaps=None, own_streams=False):
    """``[chain(j, record) for j in range(nblocks)]`` in ``workers`` processes; ``record`` is None without processes.  ``make_stopped(chains)``: the
    :class:`StoppedChains` when a process dies.  ``snaps[j]``: states of the random numbers that chain ``j`` keeps for Dynare's files."""
    if workers > 1 and nblocks > 1:
        why = carried_between_chains(est, own_streams)
        if why is not None:
            workers = 1
            if (est.parallel_workers or 1) > 1:
                warnings.warn(f"the chains run one after the other: {why}. The numbers are those of a serial run",
                              ParallelFallbackWarning, stacklevel=3)
    if workers <= 1 or nblocks <= 1:
        return [chain(j, None) for j in range(nblocks)]
    first = make_stopped([])
    records = [Record(first.replic, len(first.names), 0 if snaps is None else len(snaps[j])) for j in range(nblocks)]
    try:
        return _pass_on(est, map_forked(lambda j: _noting_warnings(est, chain, j, records[j]), range(nblocks), workers))
    except WorkerDied as exc:
        died = exc
    st = make_stopped([r.read() for r in records])
    est.stopped_chains = st
    keep = getattr(est, "_keep_stopped", None)        # pydyn.mh_files: the file goes to Dynare's metropolis folder
    path = _write(st, save) if keep is None else keep(st)
    counts = ", ".join(f"chain {j + 1}: {d:,}" for j, d in enumerate(st.done))
    text = (f"the Metropolis-Hastings chains have stopped: the process of chain {died.job + 1} {how_it_ended(died.exitcode)}. The other chains were stopped too. "
            f"The draws made so far are kept ({counts} of {st.replic:,}) in ")
    if keep is not None:
        text += f"{path}. To go on from there, run the same file again with mh_recover added to the estimation command"
    else:
        where = "the estimation object's stopped_chains" + ("" if path is None else f" and in the file {path}")
        text += where + (". To go on from there, repeat the same call of sample() with recover=est.stopped_chains"
                         + ("" if path is None else f" or, in a new session, recover={str(path)!r}"))
    text += ("; the result is that of a run without the stop. If memory was the cause, run the chains one after the other: "
             + ("set parallel_workers=1 on the estimation object" if keep is None else "set the environment variable PYDYN_PARALLEL=0")
             + ", or close other programs first.")
    raise ChainsStopped(text, st, path) from None
