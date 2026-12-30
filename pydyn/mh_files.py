# This file is part of pydyn.
#
# It follows matlab/estimation/{posterior_sampler.m, posterior_sampler_initialization.m, posterior_sampler_core.m,
# write_mh_history_file.m, load_last_mh_history_file.m, update_last_mh_history_file.m, delete_mh_history_files.m,
# CutSample.m} of Dynare 7.2 (Copyright (C) 2003-2026 Dynare Team, https://www.dynare.org; GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Dynare's Metropolis-Hastings files in ``<fname>/metropolis/`` for :func:`pydyn.dynare`.

Dynare writes the chains of a posterior sampler to ``<fname>_mh<k>_blck<b>.mat`` (variables ``x2``, ``logpo2``, ``LastSeeds`` and
four counters; at most ``ceil(MaxNumberOfBytes / (npar + 2) / 8)`` draws per file) and the description of the run to
``<fname>_mh_history_<n>.mat`` (the structure ``record`` and ``version = 2``), one new history file per session
(``load_mh_file`` adds a session; ``mh_recover`` rewrites the last one).  ``load_mh_file`` continues the chains from the last
parameters and the generator states of the record, ``mh_recover`` completes the chains a crashed run left unfinished from the
files that are present.  This module writes and reads these files, with Dynare's names, variables, shapes and chunking, and runs
the sessions of ``posterior_sampler_initialization.m`` (new, load, recover) around :func:`pydyn.samplers.sample`, whose draws
are the draws Dynare's sampler makes from the same generator states (``rng='octave'``).

Sandbox: the files are written inside the .mod file's folder, and a file that exists is replaced or deleted only if pydyn.dynare()
wrote it (the SHA-256 record of ``save``); Dynare's own files are read, but never replaced.  See docs/MH_FILES.md."""
from __future__ import annotations

import contextlib
import fnmatch
import math
import os
import re
import time
from pathlib import Path

import numpy as np

from .dynare_bugs import dynare_bug

__all__ = ["MHError", "MHStore", "run_session", "cut_sample", "load_chains_from_files", "write_posterior_draws"]


class MHError(Exception):
    """An error of Dynare's own (its message is Dynare's)."""


def _R():
    from . import results
    return results


# ===================================================================================== MAT-file values <-> python
def _to_py(v):
    """A value read by scipy.io.loadmat as plain python: struct -> dict, struct array -> list of dicts, char array -> str,
    numeric -> 2-D float array."""
    if isinstance(v, np.ndarray) and v.dtype.names:
        flat = [{n: _to_py(v[n].flat[i]) for n in v.dtype.names} for i in range(v.size)]
        return flat[0] if v.size == 1 else flat
    if isinstance(v, np.ndarray) and v.dtype.kind in "US":
        return "".join(str(x) for x in v.ravel(order="F")) if v.ndim <= 2 and v.shape[0] <= 1 else v
    if isinstance(v, np.ndarray) and v.dtype == object:
        return v
    return v


def _to_mat(v):
    """The python value of :func:`_to_py` as scipy.io.savemat takes it."""
    if isinstance(v, dict):
        return {k: _to_mat(x) for k, x in v.items()}
    if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
        names = list(v[0].keys())
        arr = np.empty((1, len(v)), dtype=[(n, "O") for n in names])
        for i, d in enumerate(v):
            for n in names:
                arr[0, i][n] = _to_mat(d[n])
        return arr
    if isinstance(v, (bool, np.bool_)):
        return np.array([[float(v)]])
    if isinstance(v, (int, float, np.integer, np.floating)):
        return np.array([[float(v)]])
    return v


def _mat(x):
    return np.atleast_2d(np.asarray(x, float))


def _col(x):
    return np.asarray(x, float).reshape(-1, 1)


def _row(x):
    return np.asarray(x, float).reshape(1, -1)


def _num2str(x):
    """Octave's ``num2str`` of a real scalar (what Dynare's metropolis.log prints)."""
    x = float(x)
    if x == int(x) and math.isfinite(x):
        return str(int(x))
    if not math.isfinite(x):
        return "NaN" if math.isnan(x) else ("Inf" if x > 0 else "-Inf")
    nd = int(math.floor(math.log10(abs(x)))) if x != 0 else 0
    nd = min(max(nd + 5, 5), 16)
    return ("%.*g" % (nd, x)).strip()


def _datestr():
    return time.strftime("%d-%b-%Y %H:%M:%S")


# ===================================================================================== the folder
class MHStore:
    """``<mod folder>/<fname>/metropolis`` of one run, with the sandbox rule for every write."""

    def __init__(self, sess, model_name=None):
        self.sess = sess
        self.ledger = sess.gfx.ledger
        self.base = Path(sess.model.json_dir.parents[2])
        self.fname = sess.name
        self.model = model_name or sess.name
        self.dir = Path(sess.dname_dir()) / "metropolis"

    # -- names
    def blck(self, k, b):
        return self.dir / f"{self.model}_mh{int(k)}_blck{int(b)}.mat"

    def history(self, n):
        return self.dir / f"{self.model}_mh_history_{int(n)}.mat"

    def glob(self, pattern):
        """``dir([BaseName pattern])``: the files of the folder whose names match, sorted by name."""
        if not self.dir.is_dir():
            return []
        pat = self.model + pattern
        return sorted(p for p in self.dir.iterdir() if p.is_file() and fnmatch.fnmatchcase(p.name, pat))

    # -- sandbox
    def _check(self, path, what):
        if not self.ledger.may_write(path):
            raise _R().ResultsError(
                f"estimation: {what}: {path.relative_to(self.base).as_posix()} exists and was not written by pydyn.dynare() "
                "(or was changed since); pydyn does not overwrite or delete it. Move it away, or run the .mod file in a "
                "folder where Dynare's old output is not present.")

    def save(self, path, variables):
        """``save(path, ...)``: MAT-file with the variables (a dict, in order)."""
        from .matio import savemat
        path = Path(path)
        self._check(path, "save")
        path.parent.mkdir(parents=True, exist_ok=True)
        savemat(str(path), {k: _to_mat(v) for k, v in variables.items()}, do_compression=False, oned_as="column",
                long_field_names=True)
        self.ledger.record(path)

    def delete(self, path):
        path = Path(path)
        if not path.exists():
            return
        self._check(path, "delete")
        path.unlink()
        rec = self.ledger._load()
        rec.pop(self.ledger.key(path), None)
        self.ledger.path.write_text(__import__("json").dumps(rec, indent=0))

    def load(self, path, names=None):
        """``load(path)``: dict of python values (struct -> dict)."""
        from .mat73 import loadmat_any
        try:
            d = loadmat_any(str(path), squeeze_me=False, structs=True, chars_as_strings=True, struct_as_record=True)
        except Exception as exc:  # noqa: BLE001
            raise _R().ResultsError(f"estimation: {Path(path).name} cannot be read as a MAT-file ({exc})") from None
        return {k: _to_py(v) for k, v in d.items() if not k.startswith("__") and (names is None or k in names)}

    def append_log(self, text, new=False):
        path = self.dir / "metropolis.log"
        self._check(path, "metropolis.log")
        self.dir.mkdir(parents=True, exist_ok=True)
        old = "" if new or not path.exists() else path.read_text()
        path.write_text(old + text)
        self.ledger.record(path)

    # -- history files (write_mh_history_file.m, load_last_mh_history_file.m, update_last_mh_history_file.m)
    def history_files(self):
        return self.glob("_mh_history_*.mat")

    def write_history(self, record):
        n = len(self.history_files())
        self.save(self.history(n), {"record": record, "version": 2.0})
        return n

    def update_last_history(self, record):
        files = self.history_files()
        if not files:
            raise MHError(f"update_last_mh_history_file: I cannot find any mh-history file in {self.dir.as_posix()}!")
        self.save(self.history(len(files) - 1), {"record": record, "version": 2.0})

    def load_last_record(self):
        files = self.history_files()
        if not files:
            if (self.dir / f"{self.model}_mh_history.mat").is_file():
                raise _R().ResultsError("estimation: the old (Dynare < 4.4) mh_history format is not supported by pydyn")
            raise MHError(f"Estimation::load_mh_file: I cannot find any mh-history file in {self.dir.as_posix()}!")
        rec = self.load(self.history(len(files) - 1), ["record"])["record"]
        if "MCMCConcludedSuccessfully" not in rec:
            rec["MCMCConcludedSuccessfully"] = np.array([[np.nan]])
        if "MAX_nruns" not in rec:
            rec["MAX_nruns"] = np.full((np.atleast_2d(rec["MhDraws"]).shape[0], 1), np.nan)
        for k in ("MhDraws", "AcceptanceRatio", "FunctionEvalPerIteration", "LastParameters", "LastLogPost", "InitialParameters",
                  "InitialLogPost", "MAX_nruns", "ProposalScaleVec", "ProposalCovariance"):
            if k in rec and isinstance(rec[k], np.ndarray):
                rec[k] = np.atleast_2d(rec[k])
        if isinstance(rec.get("InitialSeeds"), dict):
            rec["InitialSeeds"] = [rec["InitialSeeds"]]
        if isinstance(rec.get("LastSeeds"), dict):
            rec["LastSeeds"] = [rec["LastSeeds"]]
        return rec


def _int(x):
    return int(np.asarray(x, float).ravel()[0])


def _isnan(x):
    return bool(np.all(np.isnan(np.asarray(x, float))))


def _state(v):
    return np.asarray(v, float).reshape(-1, 1)


def _seed_struct(u, n, algo="state", initial=False):
    """``record.LastSeeds(j)`` (Unifor, Normal, algo, global_stream) or, for ``initial``, ``record.InitialSeeds(j)`` of a new run
    (Unifor, Normal, global_stream, algo: the order posterior_sampler_initialization.m creates the fields in)."""
    if initial:
        return {"Unifor": _state(u), "Normal": _state(n), "global_stream": np.zeros((0, 0)), "algo": algo}
    return {"Unifor": _state(u), "Normal": _state(n), "algo": algo, "global_stream": np.zeros((0, 0))}


# ===================================================================================== planning of the files
def segments(nruns, max_nruns, fline, newfile):
    """The files one chain's ``nruns`` new draws fill, as posterior_sampler_core.m saves them: ``[(file number, rows of the file,
    new draws in it, first new row (0-based))]``.  The first file starts at line ``fline`` of file ``newfile``."""
    out = []
    if nruns <= 0:
        return out
    size = min(max_nruns, fline + nruns - 1)
    done, k, row0 = 0, newfile, fline - 1
    while True:
        take = size - row0
        out.append((k, size, take, row0))
        done += take
        if done >= nruns:
            break
        size = min(nruns - done, max_nruns)
        k += 1
        row0 = 0
    return out


# ===================================================================================== a session
class _Plan:
    """What ``posterior_sampler_initialization.m`` returns for one session (arrays per chain), plus the record."""

    def __init__(self):
        self.record = None
        self.nblck = 1
        self.fblck = 1
        self.nruns = None           # per chain
        self.fline = None           # per chain (1-based line of the first new draw)
        self.newfile = None         # per chain
        self.ix2 = None
        self.ilogpo2 = None
        self.max_nruns = None
        self.mode = "new"           # new | load | recover
        self.states = None          # generator states per chain (list of (u, n)) for load/recover
        self.d = None               # upper Cholesky factor of the proposal covariance
        self.js = None
        self.replic = None


def _fmt_seed_log(rec, nb):
    lines = []
    for j in range(nb):
        s = rec["InitialSeeds"][j]
        lines.append(f"    Initial state of the Gaussian random number generator for chain number {j + 1}:\n")
        lines += [f"      {_num2str(x)}\n" for x in np.ravel(s["Normal"])]
        lines.append(f"    Initial state of the Uniform random number generator for chain number {j + 1}:\n")
        lines += [f"      {_num2str(x)}\n" for x in np.ravel(s["Unifor"])]
    return "".join(lines)


def _proposal_from_record(record, use_mh_cov, d, js, sampler, warn):
    """set_proposal_density_to_previous_value.m."""
    if not use_mh_cov:
        if "ProposalCovariance" in record and "ProposalScaleVec" in record:
            pc = np.asarray(record["ProposalCovariance"], float)
            d = None if pc.size == 0 else pc
            js = np.asarray(record["ProposalScaleVec"], float).ravel()
    if "Sampler" in record and record["Sampler"] != sampler:
        warn(f"{sampler}: The posterior_sampling_method {sampler} selected differs from the {record['Sampler']} of the "
             "original chain. This may create problems with the convergence diagnostics.")
        record["Sampler"] = sampler
    return d, js




def _neval(mc):
    """The function evaluations per iteration that Dynare records: ``neval = 1`` for every TaRB iteration (the evaluations of the
    block optimisations are not counted), those of the sampler otherwise."""
    from . import samplers
    nev = np.asarray(mc.neval, float)
    return np.ones_like(nev) if getattr(mc, "method", None) == samplers.TARB else nev


def _new_arrays(mc, replic, nchains):
    """The draws of this session of the chains of ``mc`` (a continued run holds the earlier draws first)."""
    sl = slice(mc.draws.shape[1] - replic, None)
    acc = np.asarray(mc.accepted, float)
    if acc.shape[1] != replic:
        acc = acc[:, acc.shape[1] - replic:]
    nev = _neval(mc)
    if nev.shape[1] != replic:
        nev = nev[:, nev.shape[1] - replic:]
    return mc.draws[:, sl, :], mc.log_posterior[:, sl], acc, nev


def run_session(sess, est, mode, seed, kw, replic, nblck, load_mh_file, mh_recover, use_mh_cov=False):
    """One call of the posterior sampler (``posterior_sampler.m`` with ``posterior_sampler_initialization.m``): runs and writes
    the session, returns the chains of the whole run (every draw in the files, as the posterior analyses read them)."""
    R = _R()
    store = MHStore(sess)
    npar = est.n
    MAX_nruns = int(math.ceil(float(sess.opt("MaxNumberOfBytes", 1e8)) / (npar + 2) / 8))
    method = est.options["posterior_sampling_method"]
    try:
        if mh_recover:
            stopped = _load_stopped(store)
            if stopped is not None:                    # the chains of pydyn's own processes: go on after the last draw of each
                return _go_on(sess, store, est, mode, kw, int(replic), int(nblck), stopped, method, use_mh_cov)
        elif replic:
            store.delete(_stopped_file(store))         # a new run: what an older one left is of no use any more
        if not load_mh_file and not mh_recover:
            return _new_session(sess, store, est, mode, seed, kw, int(replic), int(nblck), MAX_nruns, method)
        if load_mh_file and not mh_recover:
            return _load_session(sess, store, est, mode, seed, kw, int(replic), int(nblck), MAX_nruns, method, use_mh_cov)
        return _recover_session(sess, store, est, mode, seed, kw, int(replic), int(nblck), MAX_nruns, method, use_mh_cov)
    except MHError as exc:
        raise R.ResultsError(f"estimation: {exc}", matlab_message=str(exc)) from None


# ------------------------------------------------------------------------------------------------ chains whose process died
def _stopped_file(store):
    return store.dir / f"{store.model}_stopped_chains.mat"


def _load_stopped(store):
    from .stopped_chains import StoppedChains
    f = _stopped_file(store)
    return StoppedChains.from_arrays(store.load(f)) if f.is_file() else None


@contextlib.contextmanager
def _keeping(est, store, session, MAX_nruns, undo=None):
    """While the chains of a session run: if one of their processes dies, the draws of all of them go to ``<fname>_stopped_chains.mat`` (pydyn's
    own file), from which ``mh_recover`` goes on."""
    def keep(st):
        if undo is not None:
            undo()
        st.extra = dict(st.extra, session=session, MAX_nruns=MAX_nruns)
        store.save(_stopped_file(store), st.arrays())
        return _stopped_file(store).relative_to(store.base).as_posix()
    est._keep_stopped = keep
    try:
        yield
    finally:
        del est._keep_stopped


def _go_on(sess, store, est, mode, kw, replic, nblck, st, method, use_mh_cov):
    """``mh_recover`` with the file of :func:`_keeping`: the stopped session again, from the last draw of every chain."""
    disp = "Estimation::mcmc"
    for name, got, was in (("mh_replic", replic, st.replic), ("mh_nblocks", nblck, len(st.chains))):
        if got != was:
            sess.warnings.append(f"{disp}: You cannot specify a different {name} than in the chain you are trying to recover; I am resetting {name} to {was}")
    if list(st.names) != list(est.names):
        raise MHError(f"{disp}: the chains in {_stopped_file(store).name} are for other parameters")
    kw = dict(kw, recover=st)
    args = (sess, store, est, mode, st.seed, kw, st.replic, len(st.chains), int(st.extra["MAX_nruns"]), method)
    mc = _new_session(*args) if st.extra["session"] == "new" else _load_session(*args, use_mh_cov)
    store.delete(_stopped_file(store))
    return mc


def _record_core(est, d, js, method, nblck, replic, MAX_nruns, starts, lp0, init_states):
    npar = est.n
    n_files = int(math.ceil(replic / MAX_nruns))
    last_lines = replic - (n_files - 1) * MAX_nruns
    return {
        "Sampler": method,
        "Nblck": float(nblck),
        "MhDraws": _mat([replic, n_files, last_lines]),
        "MAX_nruns": float(MAX_nruns),
        "AcceptanceRatio": np.zeros((1, nblck)),
        "FunctionEvalPerIteration": np.full((1, nblck), np.nan),
        "InitialSeeds": [_seed_struct(u, n, initial=True) for u, n in init_states],
        "InitialParameters": _mat(starts).reshape(nblck, npar),
        "InitialLogPost": _col(lp0),
        "LastParameters": np.zeros((nblck, npar)),
        "LastLogPost": np.zeros((nblck, 1)),
        "LastFileNumber": float(n_files),
        "LastLineNumber": float(last_lines),
        "MCMCConcludedSuccessfully": 0.0,
        "ProposalScaleVec": _col(js),
        "ProposalCovariance": np.zeros((0, 0)) if d is None else np.asarray(d, float),
    }


def _log_session_header(nblck, replic, session):
    txt = ""
    if session == 1:
        txt += "% MH log file (Dynare).\n" + f"% {_datestr()}.\n" + " \n\n"
    else:
        txt += "\n"
    txt += f"% Session {session}.\n \n  Number of blocks...............: {nblck}\n"
    txt += f"  Number of simulations per block: {replic}\n \n"
    return txt


def _delete_old(store):
    """posterior_sampler_initialization.m: a new Metropolis-Hastings deletes the old mh files, the log and the history."""
    for p in store.glob("_mh*_blck*.mat"):
        store.delete(p)
    store.delete(store.dir / "metropolis.log")
    for p in store.history_files():
        store.delete(p)
    store.delete(store.dir / f"{store.model}_mh_history.mat")


def _write_one_chain(store, npar, chain, segs, draws, logpo, acc, neval, snaps, old):
    """posterior_sampler_core.m: the files of one chain (``chain`` is 1-based) from its new draws; ``old`` is the content of the
    file the new draws continue (``load_mh_file``, ``mh_recover``).  Returns the counters of the chain."""
    done = 0
    acc_chain = feval_chain = 0.0
    seeds = {} if old is None else dict(old.get("LastSeeds") or {})
    for k, rows, take, row0 in segs:
        x2 = np.zeros((rows, npar))
        lp2 = np.zeros((rows, 1))
        if row0 > 0:
            if old is None:
                raise MHError(f"I cannot continue file {k} of chain {chain}: it is missing")
            # posterior_sampler_core.m appends rows - row0 rows of zeros to what the file holds. The file holds row0 rows, except when
            # mh_recover restarts in a file that was already completed (mh-recover-several-saved-files): the zeros then stay
            ox, ol = np.asarray(old["x2"], float), np.asarray(old["logpo2"], float).reshape(-1, 1)
            x2 = np.vstack([ox, np.zeros((rows - row0, npar))])
            lp2 = np.vstack([ol, np.zeros((rows - row0, 1))])
        x2[row0:row0 + take] = draws[done:done + take]
        lp2[row0:row0 + take, 0] = logpo[done:done + take]
        a_file = float(np.sum(np.asarray(acc[done:done + take], float)))
        f_file = float(np.sum(neval[done:done + take]))
        acc_chain += a_file
        feval_chain += f_file
        u, n = snaps[done + take]
        seeds[f"file{k}"] = {"Unifor": _state(u), "Normal": _state(n), "global_stream": np.zeros((0, 0))}
        store.save(store.blck(k, chain), {
            "x2": x2, "logpo2": lp2, "LastSeeds": dict(seeds), "accepted_draws_this_chain": acc_chain,
            "accepted_draws_this_file": a_file, "feval_this_chain": feval_chain, "feval_this_file": f_file})
        done += take
        log = f"\n% Mh{k}Blck{chain} ({_datestr()})\n \n  Number of simulations.: {rows}\n"
        log += f"  Acceptance ratio......: {_num2str(a_file / rows)}\n  Feval per iteration...: {_num2str(f_file / rows)}\n"
        log += "  Posterior mean........:\n" + "".join(f"    params:{i + 1}: {_num2str(np.mean(x2[:, i]))}\n" for i in range(npar))
        log += f"    log2po:{_num2str(np.mean(lp2))}\n  Minimum value.........:\n"
        log += "".join(f"    params:{i + 1}: {_num2str(np.min(x2[:, i]))}\n" for i in range(npar))
        log += f"    log2po:{_num2str(np.min(lp2))}\n  Maximum value.........:\n"
        log += "".join(f"    params:{i + 1}: {_num2str(np.max(x2[:, i]))}\n" for i in range(npar))
        log += f"    log2po:{_num2str(np.max(lp2))}\n \n"
        store.append_log(log)
    return acc_chain, feval_chain


def _record_chain_end(rec, j, x_last, lp_last, acc_chain, feval_chain, nruns, state):
    """posterior_sampler_core.m / posterior_sampler.m: what the record keeps of chain ``j`` (0-based) after it ran."""
    rec["LastParameters"][j, :] = x_last
    rec["LastLogPost"][j, 0] = lp_last
    rec["AcceptanceRatio"][0, j] = acc_chain / nruns
    rec["FunctionEvalPerIteration"][0, j] = feval_chain / nruns
    ls = rec.get("LastSeeds")
    if not isinstance(ls, list):
        ls = [dict(s) for s in rec["InitialSeeds"]] if "InitialSeeds" in rec and isinstance(rec["InitialSeeds"], list) else []
    while len(ls) <= j:
        ls.append(None)
    ls[j] = _seed_struct(*state)
    rec["LastSeeds"] = ls


def _finish(store, rec):
    rec["MCMCConcludedSuccessfully"] = 1.0
    store.update_last_history(rec)


def _previous_mcmc(sess, store, est, nblck):
    """posterior_sampler_initialization.m, ``mh_initialize_from_previous_mcmc``: the last parameters of an earlier MCMC (its
    ``metropolis`` folder, or the record file named) placed on the parameters both runs estimate (matched by name through the
    earlier run's ``prior/definition.mat``, or the file named), the parameters that are new (or whose earlier value lies outside
    the present bounds) marked for a draw around the mode, and the generator states the chains continue from.  Returns a dict."""
    from scipy.io import loadmat
    R = _R()
    disp = "Estimation::mcmc"
    d0 = sess.opt("mh_initialize_from_previous_mcmc.directory", "") or ""
    rec0 = sess.opt("mh_initialize_from_previous_mcmc.record", "") or ""
    pri0 = sess.opt("mh_initialize_from_previous_mcmc.prior", "") or ""
    base = Path(store.base)

    def at(p):
        p = Path(str(p).replace("\\", "/"))
        return p if p.is_absolute() else base / p        # Dynare runs in the .mod folder: relative paths are relative to it
    prev = MHStore(sess)
    if rec0:
        f = at(rec0)
        if not f.is_file():
            raise MHError(f"{disp}: Path to record file is not found!")
        record = prev.load(f, ["record"])["record"]
        metro = f.parent
        folder = metro.parent
        model0 = folder.name
        prev.dir, prev.model = metro, model0
    else:
        folder = at(d0)
        metro = folder / "metropolis"
        model0 = folder.name
        prev.dir, prev.model = metro, model0
        record = prev.load_last_record()
    conc = record.get("MCMCConcludedSuccessfully", np.array([[np.nan]]))
    if not _isnan(conc) and not _int(conc):
        raise MHError(f"{disp}: You are trying to load an MCMC that did not finish successfully. Please use 'mh_recover'!")
    print(f"{disp}: Initializing from past Metropolis-Hastings simulations...")
    metro_str = os.path.dirname(rec0.replace("\\", "/")) if rec0 else f"{d0.replace(chr(92), '/')}/metropolis"
    print(f"{disp}: Past MH path {metro_str}")
    print(f"{disp}: Past model name {model0}")
    past = _int(record["Nblck"])
    if past != nblck:
        print(f"{disp}: The specified number of blocks doesn't match with the previous number of blocks!")
        print(f"{disp}: You declared {nblck} blocks, but the previous number of blocks was {past}.")
        print(f"{disp}: I will run the Metropolis-Hastings with {past} block.")
        nblck = past
    if pri0:
        f = at(pri0)
        if not f.is_file():
            raise MHError(f"{disp}: Path to prior file is not found!")
    else:
        f = folder / "prior" / "definition.mat"
    try:
        old = loadmat(str(f), squeeze_me=False, chars_as_strings=True, struct_as_record=True)["bayestopt_"]
    except Exception as exc:                                                      # noqa: BLE001
        raise MHError(f"{disp}: cannot read the prior definition of the earlier run ({f.name}: {exc})") from None
    names0 = [str(np.ravel(x)[0]) if isinstance(x, np.ndarray) else str(x) for x in np.ravel(old["name"][0, 0], order="F")]
    npar = est.n
    new = np.array([n not in names0 for n in est.names], bool)
    ix2 = np.zeros((nblck, npar))
    last = np.atleast_2d(np.asarray(record["LastParameters"], float))
    for i, n in enumerate(est.names):
        if n in names0:
            ix2[:, i] = last[:, names0.index(n)]
    for j in range(nblck):
        if not (np.all(ix2[j] >= est.lb) and np.all(ix2[j] <= est.ub)):
            new = new | (ix2[j] < est.lb) | (ix2[j] > est.ub)
    seeds = record["LastSeeds"]
    seeds = [seeds] if isinstance(seeds, dict) else list(seeds)
    init0 = record.get("InitialSeeds")
    init0 = [init0] if isinstance(init0, dict) else list(init0 or [])
    if nblck > 1 and init0 and ("algo" in init0[0] or "global_stream" in init0[0]):
        from .dynare_bugs import dynare_bug
        if dynare_bug("mh-init-previous-mcmc-multichain-seeds", bool(getattr(est.model, "_replicate_dynare_bugs", False)), est.model):
            # posterior_sampler_initialization.m, lines 314-319: record.InitialSeeds = record0.LastSeeds (1 x Nblck), then
            # record.InitialSeeds.algo = record0.InitialSeeds.algo without an index: Octave 8.4 stops here
            raise RuntimeError("invalid dot name structure assignment because the structure array is empty.  Specify a "
                               "subscript on the structure array to resolve. (Dynare 7.2's posterior_sampler_initialization.m, "
                               "mh_initialize_from_previous_mcmc with several chains)")
        # corrected: each chain keeps its own seeds, with algo/global_stream of record0.InitialSeeds(j) (the evident intent)
    return {"nblck": nblck, "ix2": ix2, "new": new, "states": _states_of({"LastSeeds": seeds}, "LastSeeds"), "seeds": seeds,
            "path": metro_str, "model": model0}


def _new_session(sess, store, est, mode, seed, kw, replic, nblck, MAX_nruns, method):
    """A new Metropolis-Hastings: the old files are deleted, the chains run and their files are written."""
    npar = est.n
    prev = None
    if sess.opt_flag("mh_initialize_from_previous_mcmc.status"):
        prev = _previous_mcmc(sess, store, est, nblck)           # read before the old files are deleted
        nblck = prev["nblck"]
        kw = dict(kw, init_prev={"ix2": prev["ix2"], "new": prev["new"]}, states=prev["states"])
    _delete_old(store)
    segs = segments(replic, MAX_nruns, 1, 1)
    bounds = [int(c) for c in np.cumsum([s[2] for s in segs])]
    with _keeping(est, store, "new", MAX_nruns):
        mc = est.sample(replic=replic, nblocks=nblck, snapshots=[bounds] * nblck, mode=mode, rng="octave", seed=int(seed), **kw)
    nb = mc.draws.shape[0]
    x0, lp0 = np.asarray(mc.x0, float).reshape(nb, npar), np.asarray(mc.initial_log_posterior, float)
    rec = _record_core(est, mc.proposal_chol, mc.jscale_vector, method, nb, replic, MAX_nruns, x0, lp0, mc.init_states)
    log = _log_session_header(nb, replic, 1)
    if prev is not None:
        log += ("  Loading initial values from previous MH\n" f"  Past MH path: {prev['path']}\n"
                f"  Past model name: {prev['model']}\n \n")
    log += "  Initial values of the parameters:\n"
    if nb > 1 or prev is not None:
        for j in range(nb):
            log += f"    Blck {j + 1}:\n" + "".join(f"      params:{i + 1}: {_num2str(x0[j, i])}\n" for i in range(npar))
            log += f"      logpo2: {_num2str(lp0[j])}\n"
    else:
        log += "    Blck 1params:\n" + "".join(f"      {i + 1}:{_num2str(x0[0, i])}\n" for i in range(npar))
        log += f"    Blck 1logpo2:{_num2str(lp0[0])}\n"
    log += " \n \n"
    store.append_log(log, new=True)
    store.write_history(rec)
    store.append_log("  CREATION OF THE MH HISTORY FILE!\n\n"
                     f"    Expected number of files per block.......: {len(segs)}.\n"
                     f"    Expected number of lines in the last file: {segs[-1][1]}.\n\n" + _fmt_seed_log(rec, nb) + " \n")
    d, dp, a, nv = mc.draws, mc.log_posterior, np.asarray(mc.accepted, float), _neval(mc)
    for j in range(nb):
        ac, fe = _write_one_chain(store, npar, j + 1, segs, d[j], dp[j], a[j], nv[j], mc.rng_snapshots[j], None)
        _record_chain_end(rec, j, d[j][-1], dp[j][-1], ac, fe, replic, mc.final_states[j])
    _finish(store, rec)
    return mc


def _fmt_seed_log(rec, nb):
    out = []
    for j in range(nb):
        s = rec["InitialSeeds"][j]
        out.append(f"    Initial state of the Gaussian random number generator for chain number {j + 1}:\n")
        out += [f"      {_num2str(x)}\n" for x in np.ravel(s["Normal"])]
        out.append(f"    Initial state of the Uniform random number generator for chain number {j + 1}:\n")
        out += [f"      {_num2str(x)}\n" for x in np.ravel(s["Unifor"])]
    return "".join(out)


# ------------------------------------------------------------------------------------------------ reading the files
def load_chains_from_files(sess, est, record=None, store=None):
    """The chains of all the files of the last record (``GetAllPosteriorDraws.m`` with every draw): a SamplerResult."""
    from . import samplers as _samplers
    store = store or MHStore(sess)
    record = record or store.load_last_record()
    nb = _int(record["Nblck"])
    nfiles = _int(record["LastFileNumber"])
    npar = est.n
    xs, ls, lines = [], [], []
    for b in range(1, nb + 1):
        xb, lb = [], []
        for k in range(1, nfiles + 1):
            f = store.blck(k, b)
            if not f.is_file():
                raise MHError(f"I cannot find the file {f.name} of chain {b} (the record lists {nfiles} files per chain)")
            d = store.load(f, ["x2", "logpo2"])
            if np.atleast_2d(d["x2"]).shape[1] != npar:
                raise MHError(f"the chain in {f.name} has {np.atleast_2d(d['x2']).shape[1]} parameters, the estimation {npar}")
            xb.append(np.asarray(d["x2"], float).reshape(-1, npar))
            lb.append(np.asarray(d["logpo2"], float).reshape(-1))
            if b == 1:
                lines.append(len(xb[-1]))
        xs.append(np.vstack(xb))
        ls.append(np.concatenate(lb))
    T = min(len(x) for x in xs)
    draws = np.stack([x[:T] for x in xs])
    logpo = np.stack([l[:T] for l in ls])
    pc = np.asarray(record.get("ProposalCovariance", np.zeros((0, 0))), float)
    js = np.asarray(record["ProposalScaleVec"], float).ravel() if "ProposalScaleVec" in record else np.full(npar, np.nan)
    cls = _samplers._result_cls()
    mc = cls(draws=draws, log_posterior=logpo, acceptance_rate=np.asarray(record["AcceptanceRatio"], float).ravel(),
               names=list(est.names), x0=np.asarray(record["InitialParameters"], float), drop=est.options["mh_drop"],
               accepted=None, jscale=float(np.mean(js)) if js.size else None, jscale_vector=js,
               proposal_chol=None if pc.size == 0 else pc, method=str(record.get("Sampler", "")))
    kd = record.get("KeepedDraws")
    if isinstance(kd, dict) and "FirstLine" in kd:
        # (chains of one length: the lines of chain 1's files before the first kept file)
        mc.kept_from = int(sum(lines[:_int(kd["FirstMhFile"]) - 1])) + _int(kd["FirstLine"]) - 1
    return mc


def _states_of(record, key):
    seeds = record[key]
    if not isinstance(seeds, list):
        seeds = [seeds]
    return [(np.asarray(s["Unifor"], float).ravel(), np.asarray(s["Normal"], float).ravel()) for s in seeds]


# ------------------------------------------------------------------------------------------------ load_mh_file
def _load_session(sess, store, est, mode, seed, kw, replic, nblck, MAX_nruns, method, use_mh_cov):
    """posterior_sampler_initialization.m (``load_mh_file``) and the chains that continue the previous run."""
    disp = "Estimation::mcmc"
    npar = est.n
    warn = sess.warnings.append
    record = store.load_last_record()
    if "LastSeeds" not in record:
        raise _R().ResultsError("estimation: load_mh_file: the state of the random numbers in the last history file cannot be read (a file of "
                                "MATLAB's version 7.3): MATLAB's generator cannot be continued here, and Dynare under Octave stops with such a file too")
    conc = record["MCMCConcludedSuccessfully"]
    if not _isnan(conc) and not _int(conc):
        raise MHError(f"{disp}: You are trying to load an MCMC that did not finish successfully. Please use mh_recover.")
    if replic == 0:
        # dynare_estimation_1.m does not call the sampler: CutSample and the analyses read the files as they are
        mc = load_chains_from_files(sess, est, record, store)
        mc.final_rng = sess.rng
        return mc
    record["MCMCConcludedSuccessfully"] = 0.0
    if not store.glob("_mh*.mat"):
        raise MHError(f"{disp}: I cannot find any MH file to load here!")
    past = _int(record["Nblck"])
    if past != nblck:
        warn(f"{disp}: You declared {nblck} blocks, but the previous number of blocks was {past}. "
             f"I will run the Metropolis-Hastings with {past} blocks.")
        nblck = past
    LastFileNumber, LastLineNumber = _int(record["LastFileNumber"]), _int(record["LastLineNumber"])
    if LastLineNumber < MAX_nruns:
        newfile, fline = LastFileNumber, LastLineNumber + 1
    else:
        newfile, fline = LastFileNumber + 1, 1
    if not use_mh_cov and not ("ProposalCovariance" in record and "ProposalScaleVec" in record):
        if method != "slice":
            if est.options["mode_compute"] not in (None, 0) or est.options["mode_file"]:
                pass                                    # Dynare continues with the proposal implied by the mode
            else:
                raise MHError(f"{disp}: No stored previous proposal density found, no mode-finding conducted, and no "
                              "mode-file provided. I don't know how to continue!")
    if "Sampler" in record and record["Sampler"] != method:
        warn(f"{disp}: The posterior_sampling_method {method} selected differs from the {record['Sampler']} of the original "
             "chain. This may create problems with the convergence diagnostics.")
        record["Sampler"] = method
    md = np.asarray(record["MhDraws"], float)
    prev_total = float(np.sum(md[:, 0]))
    record["MhDraws"] = np.vstack([md, np.zeros((1, 3))])
    written = MAX_nruns - LastLineNumber
    to_save = replic - written
    n_files = int(math.ceil(to_save / MAX_nruns))
    lines = to_save - (n_files - 1) * MAX_nruns
    record["LastFileNumber"] = float(LastFileNumber + n_files)
    record["LastLineNumber"] = float(lines)
    record["MhDraws"][-1] = [replic, n_files, lines]
    record["MAX_nruns"] = np.vstack([np.asarray(record["MAX_nruns"], float).reshape(-1, 1), [[float(MAX_nruns)]]])
    record["InitialSeeds"] = [dict(s) for s in record["LastSeeds"]]
    previous = load_chains_from_files(sess, est, store.load_last_record(), store)
    sess_no = md.shape[0] + 1
    logfile = store.dir / "metropolis.log"
    log_before = logfile.read_text() if logfile.exists() else ""

    def undo():                                       # the session has not taken place: the files are those of the last one
        store.delete(store.history_files()[-1])
        store.append_log(log_before, new=True)
    store.append_log(_log_session_header(nblck, replic, sess_no))
    store.write_history(record)
    segs = segments(replic, MAX_nruns, fline, newfile)
    bounds = [int(c) for c in np.cumsum([s[2] for s in segs])]
    old = None
    if fline > 1:
        old = {b: store.load(store.blck(newfile, b)) for b in range(1, nblck + 1)}
    states = _states_of(record, "InitialSeeds")
    with _keeping(est, store, "load", MAX_nruns, undo):
        mc = est.sample(replic=replic, nblocks=nblck, load=previous, states=states, snapshots=[bounds] * nblck, mode=mode,
                        rng="octave", seed=int(seed), **kw)
    d, dp, a, nv = _new_arrays(mc, replic, nblck)
    for j in range(nblck):
        ac, fe = _write_one_chain(store, npar, j + 1, segs, d[j], dp[j], a[j], nv[j], mc.rng_snapshots[j],
                                  None if old is None else old[j + 1])
        _record_chain_end(record, j, d[j][-1], dp[j][-1], ac, fe, replic, mc.final_states[j])
    if mc.proposal_chol is not None and np.size(mc.proposal_chol):
        # posterior_sampler_core.m: record.ProposalCovariance = d, the proposal of this session (use_mh_covariance_matrix changes it)
        record["ProposalCovariance"], record["ProposalScaleVec"] = np.asarray(mc.proposal_chol, float), _col(mc.jscale_vector)
    _finish(store, record)
    return mc


# ------------------------------------------------------------------------------------------------ mh_recover
def _recover_session(sess, store, est, mode, seed, kw, replic, nblck, MAX_nruns, method, use_mh_cov):
    """posterior_sampler_initialization.m (``mh_recover``): find out which chains of the last run are unfinished, from the files
    that are present, and run them again from the last draw saved (and the generator state saved with it)."""
    disp = "Estimation::mcmc"
    npar = est.n
    warn = sess.warnings.append
    if use_mh_cov:
        raise _R().ResultsError("estimation: mh_recover with use_mh_covariance_matrix is not supported by pydyn.dynare() "
                                "(Dynare takes the covariance from the draws of the files present)")
    if store.glob("_mh_tmp*_blck*.mat"):
        raise _R().ResultsError("estimation: mh_recover with a temporary file (<fname>_mh_tmp_blck<b>.mat, written by "
                                "posterior_sampler_options 'save_tmp_file' in an interrupted run) is not supported by pydyn.dynare()")
    bug = bool(getattr(sess.model, "_replicate_dynare_bugs", False))
    record = store.load_last_record()
    nblck = _int(record["Nblck"])
    md = np.asarray(record["MhDraws"], float)
    if _int(md[-1, 0]) != replic:
        warn(f"{disp}: You cannot specify a different mh_replic than in the chain you are trying to recover; "
             f"I am resetting mh_replic to {_int(md[-1, 0])}")
        replic = _int(md[-1, 0])
    mx = np.asarray(record["MAX_nruns"], float).reshape(-1, 1)
    if not np.isnan(mx[-1, 0]) and int(mx[-1, 0]) != MAX_nruns:
        warn(f"{disp}: You cannot specify a different MaxNumberOfBytes than in the chain you are trying to recover; "
             f"I am resetting MAX_nruns to {int(mx[-1, 0])}")
        MAX_nruns = int(mx[-1, 0])
    old_exists = md.shape[0] > 1
    if old_exists:
        ilogpo2, ix2 = np.array(record["LastLogPost"], float).reshape(nblck, 1), np.array(record["LastParameters"], float)
    else:
        ilogpo2, ix2 = np.array(record["InitialLogPost"], float).reshape(nblck, 1), np.array(record["InitialParameters"], float)
    nruns = np.full(nblck, replic, int)
    if old_exists:
        last_line_prev = _int(md[-2, 2])
        last_file_prev = int(np.sum(md[:-1, 1]))
        if last_line_prev < MAX_nruns:
            newfile, fline, last_full = np.full(nblck, last_file_prev), np.full(nblck, last_line_prev + 1), False
        else:
            newfile, fline, last_full = np.full(nblck, last_file_prev + 1), np.ones(nblck, int), True
    else:
        last_line_prev = last_file_prev = 0
        newfile, fline, last_full = np.ones(nblck, int), np.ones(nblck, int), True
    d_rec, js_rec = _proposal_from_record_checked(record, est, method, warn, disp)
    expected_per = int(np.sum(md[:, 1]))
    expected = expected_per * nblck
    all_files = store.glob("_mh*_blck*.mat")
    total = len(all_files) - len(store.glob("_mh_tmp*_blck*.mat"))
    if expected_per > last_file_prev and total == expected:
        raise MHError(f"{disp}: mh_recover option not required! It appears that you don't need to use the mh_recover option! "
                      "You have to edit the mod file and remove the mh_recover option in the estimation command.")
    nfiles = np.zeros(nblck, int)
    complete = np.ones(nblck, bool)
    for b in range(1, nblck + 1):
        nfiles[b - 1] = len(store.glob(f"_mh*_blck{b}.mat")) - len(store.glob(f"_mh_tmp*_blck{b}.mat"))
        if expected_per == last_file_prev:
            tmp = store.load(store.blck(last_file_prev, b), ["logpo2"])
            if np.asarray(tmp["logpo2"]).size == last_line_prev:
                complete[b - 1] = False
    fblock = np.zeros(nblck, bool)
    for b in range(nblck):
        if nfiles[b] < expected_per or not complete[b]:
            fblock[b] = True
    existing_last = np.zeros(nblck, int)
    update_record = False
    for k in range(nblck):
        fb = k + 1                                    # FirstBlock (1-based)
        if fblock[k]:
            saved = int(nfiles[k])
            if not last_full:
                if saved == newfile[k]:
                    loaded = store.load(store.blck(newfile[k], fb), ["x2"])
                    if np.asarray(loaded["x2"]).shape[0] == MAX_nruns:
                        newfile[k] += 1
                        fline[k] = 1
                        existing_last[k] = MAX_nruns - _int(md[-2, 2])
                    else:
                        existing_last[k] = 0
            else:
                existing_last[k] = 0
                if saved == newfile[k]:
                    newfile[k] += 1
            # posterior_sampler_initialization.m moves NewFile on only when the number of files saved EQUALS it (lines 540 and 553): when
            # the crashed run had saved two or more files, the recovered draws overwrite the first of them and the last files are
            # never written.  Corrected: go on after the last file saved (always full here, since saved < expected_per); the crashed
            # run also completed the partly full file of the session before
            first_new = last_file_prev + 1                  # the first file that only the crashed run writes
            if (first_new < saved if last_full else first_new <= saved) and saved < expected_per \
                    and not dynare_bug("mh-recover-several-saved-files", bug):
                if not last_full:
                    existing_last[k] = MAX_nruns - last_line_prev
                newfile[k] = saved + 1
                fline[k] = 1
            if 0 < saved < expected_per:
                loaded = store.load(store.blck(saved, fb))
                ilogpo2[k, 0] = np.asarray(loaded["logpo2"], float).ravel()[-1]
                ix2[k, :] = np.asarray(loaded["x2"], float)[-1]
                nruns[k] = nruns[k] - existing_last[k] - (saved - last_file_prev) * MAX_nruns
                if "LastSeeds" in loaded:
                    s = loaded["LastSeeds"][f"file{saved}"]
                    ini = record["InitialSeeds"] if isinstance(record["InitialSeeds"], list) else [record["InitialSeeds"]]
                    while len(ini) < nblck:
                        ini.append(dict(ini[0]))
                    ini[k] = dict(ini[k])
                    ini[k]["Unifor"], ini[k]["Normal"] = _state(s["Unifor"]), _state(s["Normal"])
                    record["InitialSeeds"] = ini
                else:
                    warn(f"{disp}: You are trying to recover a chain generated with an older Dynare version. "
                         "I am using the default seeds to continue the chain.")
                if update_record:
                    store.update_last_history(record)
                else:
                    store.write_history(record)
                update_record = True
        else:
            loaded = store.load(store.blck(expected_per, fb))
            ilogpo2[k, 0] = np.asarray(loaded["logpo2"], float).ravel()[-1]
            ix2[k, :] = np.asarray(loaded["x2"], float)[-1]
            nruns[k] = 0
            if "LastSeeds" in loaded:
                s = loaded["LastSeeds"][f"file{expected_per}"]
                ls = record.get("LastSeeds")
                ls = [dict(x) for x in ls] if isinstance(ls, list) else []
                while len(ls) < nblck:
                    ls.append(dict(record["InitialSeeds"][len(ls)]))
                ls[k]["Unifor"], ls[k]["Normal"] = _state(s["Unifor"]), _state(s["Normal"])
                record["LastSeeds"] = ls
            else:
                warn(f"{disp}: You are trying to recover a chain generated with an older Dynare version. "
                     "I am using the default seeds to continue the chain.")
            if "accepted_draws_this_chain" in loaded:
                acc = float(np.asarray(loaded["accepted_draws_this_chain"]).ravel()[0]) / float(md[-1, 0])
                record["AcceptanceRatio"][0, k] = acc
                # Dynare 7.2 stores the acceptance ratio in FunctionEvalPerIteration too (posterior_sampler_initialization.m)
                fev = float(np.asarray(loaded.get("feval_this_chain", loaded["accepted_draws_this_chain"])).ravel()[0]) / float(md[-1, 0])
                record["FunctionEvalPerIteration"][0, k] = acc if (acc != fev and dynare_bug("mh-recover-function-evals", bug)) else fev
            record["LastLogPost"][k, 0] = ilogpo2[k, 0]
            record["LastParameters"][k, :] = ix2[k]
            store.update_last_history(record)
    todo = [k for k in range(nblck) if fblock[k]]
    if not todo:
        raise MHError(f"{disp}: mh_recover found no unfinished chain")
    fb0 = todo[0]
    if any(not fblock[k] for k in range(fb0, nblck)):
        raise _R().ResultsError("estimation: mh_recover of a chain followed by a complete chain (a run in parallel) is not "
                                "supported by pydyn.dynare() (Dynare's posterior_sampler_core.m itself fails there)")
    mc_last = None
    for k in todo:
        if nruns[k] <= 0:
            continue
        segs = segments(int(nruns[k]), MAX_nruns, int(fline[k]), int(newfile[k]))
        bounds = [int(c) for c in np.cumsum([s[2] for s in segs])]
        st = _states_of(record, "InitialSeeds")[k]
        resume = dict(starts=ix2[k:k + 1], lp=ilogpo2[k:k + 1, 0], d=d_rec, js=js_rec)
        mc = est.sample(replic=int(nruns[k]), nblocks=1, resume=resume, states=[st], snapshots=[bounds], mode=mode, rng="octave",
                        seed=int(seed), **kw)
        old = None
        if segs[0][3] > 0:
            old = store.load(store.blck(int(newfile[k]), k + 1))
        ac, fe = _write_one_chain(store, npar, k + 1, segs, mc.draws[0], mc.log_posterior[0], np.asarray(mc.accepted[0], float),
                                  _neval(mc)[0], mc.rng_snapshots[0], old)
        _record_chain_end(record, k, mc.draws[0][-1], mc.log_posterior[0][-1], ac, fe, int(nruns[k]), mc.final_states[0])
        mc_last = mc
    _finish(store, record)
    full = load_chains_from_files(sess, est, record, store)
    full.final_rng = getattr(mc_last, "final_rng", None) or sess.rng
    return full


def _proposal_from_record_checked(record, est, method, warn, disp):
    """set_proposal_density_to_previous_value.m for ``mh_recover`` (not for the slice sampler, which has its own proposal)."""
    d = js = None
    if method == "slice":
        return None, np.full(est.n, np.nan)
    if "ProposalCovariance" in record and "ProposalScaleVec" in record:
        pc = np.asarray(record["ProposalCovariance"], float)
        d = None if pc.size == 0 else pc
        js = np.asarray(record["ProposalScaleVec"], float).ravel()
    else:
        raise MHError(f"{disp}: No stored previous proposal density found; pydyn does not rebuild the one implied by mode_compute "
                      "or the mode_file for a recovery")
    if "Sampler" in record and record["Sampler"] != method:
        warn(f"{disp}: The posterior_sampling_method {method} selected differs from the {record['Sampler']} of the original "
             "chain. This may create problems with the convergence diagnostics.")
        record["Sampler"] = method
    return d, js


# ------------------------------------------------------------------------------------------------ CutSample
def cut_sample(sess, est, drop):
    """CutSample.m: the share of draws dropped as burn-in, in the last mh-history file (``record.KeepedDraws``)."""
    store = MHStore(sess)
    record = store.load_last_record()
    npar = est.n
    MAX_nruns = int(math.ceil(float(sess.opt("MaxNumberOfBytes", 1e8)) / (npar + 2) / 8))
    md = np.asarray(record["MhDraws"], float)
    total_files, total_draws = int(np.sum(md[:, 1])), int(np.sum(md[:, 0]))
    first_draw = max(1, int(math.floor(float(drop) * total_draws)) + 1)
    first_file = int(math.ceil(first_draw / MAX_nruns))
    first_line = first_draw - (first_file - 1) * MAX_nruns
    kd = record.get("KeepedDraws")
    kd = dict(kd) if isinstance(kd, dict) else {}
    kd["FirstMhFile"], kd["FirstLine"] = float(first_file), float(first_line)
    if (total_files - 1) - (first_file + 1) + 1 > 0:
        kd["Distribution"] = np.concatenate([[MAX_nruns - first_line + 1], np.ones((total_files - 1) - (first_file + 1) + 1) * MAX_nruns,
                                             [md[-1, 2]]]).reshape(-1, 1)
    elif total_files == 1:
        kd["Distribution"] = np.zeros((0, 0))
    elif total_files == 2 and first_file > 1:
        kd["Distribution"] = np.array([[MAX_nruns - first_line + 1], [md[-1, 2]]], float)
    record["KeepedDraws"] = kd
    store.update_last_history(record)
    sess.print_cut_sample(total_draws, total_files, first_file, first_line, first_draw)


def store_inefficiency_factors(sess, est, ifac):
    """mcmc_diagnostics.m: ``record.InefficiencyFactorsPerBlock`` in the last mh-history file."""
    store = MHStore(sess)
    record = store.load_last_record()
    record["InefficiencyFactorsPerBlock"] = np.asarray(ifac, float)
    store.update_last_history(record)


# ===================================================================================== posterior_draws files
def _estim_params_struct(sess):
    """``estim_params_`` as ``dynare_estimation_init`` / ``set_prior`` / ``get_matrix_entries_for_psd_check`` leave it."""
    R = _R()
    ep = sess.I.globals["estim_params_"]
    m = sess.model
    f = {k: np.asarray(R.farr(ep.get_field(k)), float) for k in ("var_exo", "var_endo", "corrx", "corrn", "param_vals", "skew_exo")}
    nvx, nvn, ncx, ncn, nsx, npar = (f[k].shape[0] for k in ("var_exo", "var_endo", "corrx", "corrn", "skew_exo", "param_vals"))
    obs = [m._ie[v] for v in m.varobs]
    corr = np.array([obs.index(int(r) - 1) + 1 for r in f["var_endo"][:, 0]], float).reshape(-1, 1) if nvn else None
    Sg = np.atleast_2d(np.asarray(farr_(sess.M_["Sigma_e"]), float))
    H = np.atleast_2d(np.asarray(farr_(sess.M_["H"]), float))

    def nonzero_rows(A):                          # find(~all(A==0,1)): a row; the scalar 0 gives the 0x0 of find(false)
        idx = np.flatnonzero(np.any(A != 0, axis=0)) + 1.0
        return idx.reshape(1, -1) if A.size > 1 else (idx.reshape(1, -1) if idx.size else np.zeros((0, 0)))

    def union(row, col):                          # union(row, col): sorted unique values, a column; 0x0 when empty
        v = np.union1d(row.ravel(), col.ravel())
        if col.size == 1 and row.size > 1:        # (one number is a row as well)
            return v.reshape(1, -1)
        return _col(v) if v.size else np.zeros((0, 0))

    h_rows, s_rows = nonzero_rows(H), nonzero_rows(Sg)
    h_entries = union(h_rows, corr) if corr is not None else h_rows
    s_entries = union(s_rows, f["var_exo"][:, :1]) if nvx else s_rows
    full = not np.isnan(np.asarray(m.params, float)[(f["param_vals"][:, 0] - 1).astype(int)]).any() if npar else True
    out = {k: f[k] for k in ("var_exo", "var_endo", "corrx", "corrn", "param_vals", "skew_exo")}
    out.update(nendoinit=np.array([[0.0]]), endo_init_vals=np.zeros((0, 10)),
               nvx=_mat(nvx), nvn=_mat(nvn), ncx=_mat(ncx), ncn=_mat(ncn), nsx=_mat(nsx), np=_mat(npar),
               full_calibration_detected=_mat(1.0 if full else 0.0),
               H_entries_to_check_for_positive_definiteness=h_entries,
               Sigma_e_entries_to_check_for_positive_definiteness=s_entries)
    if corr is not None:
        out["nvn_observable_correspondence"] = corr
    return out


def farr_(x):
    return _R().farr(x)


def _dr_numel(v):
    """``prod(size(v))`` of ``size_of_the_reduced_form_model.m``: the number of elements, whatever their class (oo_.dr.eigval
    is complex when the model has complex eigenvalues; a complex number counts once)."""
    if isinstance(v, str):
        return len(v)
    if isinstance(v, np.ndarray):
        return int(np.prod(v.shape)) if v.ndim >= 2 else int(v.size)
    if isinstance(v, dict):                          # a struct is one element
        return 1
    return int(np.prod(np.shape(farr_(v))))


def _dr_megabytes(dr):
    return 8.0 * sum(_dr_numel(v) for v in dr.values()) / 1048576.0


#: select_posterior_draws.m: ``MAX_mega_bytes = 100``, the size of a ``_posterior_draws<k>.mat`` file
POSTERIOR_DRAWS_FILE_MB = 100.0


def stored_posterior_draws(sess, est):
    """The draws in the ``<fname>_posterior_draws<k>.mat`` files, or None: check_posterior_analysis_data.m finds them up to date when
    they are not older than the last chain file, i.e. after ``load_mh_file`` without new draws."""
    from scipy.io import loadmat
    store = MHStore(sess)
    files = sorted(store.glob("_posterior_draws*.mat"), key=lambda p: int(re.search(r"(\d+)\.mat$", p.name).group(1)))
    chains = store.glob("_mh*_blck*.mat")
    if not files or not chains or files[-1].stat().st_mtime < max(p.stat().st_mtime for p in chains):
        return None
    out = []
    for p in files:
        cell = loadmat(str(p), struct_as_record=True, variable_names=["pdraws"])["pdraws"]
        for row in cell:
            x = np.asarray(row[0], float).ravel()
            if x.size != est.n:
                return None
            out.append(x)
    return np.array(out)


def write_posterior_draws(sess, est, params, make_rules):
    """posterior_analysis.m's ``select_posterior_draws``: ``<fname>_posterior_draws<k>.mat`` in the metropolis folder (``pdraws``,
    one row per draw: the parameters and, if the decision rules of all the draws fit in ``MaximumNumberOfMegaBytes``, the
    decision rules; ``estim_params_``), the old ones deleted first.  ``make_rules(est, params)`` gives the decision rules of
    every draw.  Dynare's ``pdraws(i,1)`` (``i``: the draw's number in the sample, ``linee`` is meant) misplaces the draws of every
    file after the first, grows their cell arrays and, with decision rules (``set_parameters_locally(M_, pdraws{linee,1})`` then
    reads an empty cell), stops with an error: pydyn writes every draw in its row; ``replicate_dynare_bugs`` reproduces Dynare
    (the misplaced draws, or the error)."""
    R = _R()
    store = MHStore(sess)
    params = np.atleast_2d(np.asarray(params, float))
    size = params.shape[0]
    max_mb = sess._opt_scalar("MaximumNumberOfMegaBytes")
    max_mb = 111.0 if max_mb is None else max_mb
    dr0 = sess.oo_.get("dr")
    drsize = _dr_megabytes(dr0) if dr0 is not None else 0.0
    if drsize * size > max_mb:
        drsize = 0.0
    info = 2 if drsize > 0 else 1
    ep = _estim_params_struct(sess)
    npar = int(sum(ep[k][0, 0] for k in ("nvx", "nvn", "ncx", "ncn", "np")))
    drawsize = drsize + npar * 8 / 1048576
    nfiles = int(math.ceil(size * drawsize / POSTERIOR_DRAWS_FILE_MB))
    per_file = int(math.floor(POSTERIOR_DRAWS_FILE_MB / drawsize))
    for p in store.glob("_posterior_draws*.mat"):
        store.delete(p)
    rules = make_rules(est, params) if info == 2 else None
    replicate = bool(getattr(sess.model, "_replicate_dynare_bugs", False))
    last = size - (nfiles - 1) * per_file
    fnum, linee = 1, 0

    def blank(n):
        c = np.empty((n, info), dtype=object)
        for ij in np.ndindex(c.shape):
            c[ij] = np.zeros((0, 0))
        return c

    cell = blank(per_file if fnum < nfiles else last)
    for i in range(size):
        linee += 1
        row = i if (i != linee - 1 and dynare_bug("mh-posterior-draws-index", replicate)) else linee - 1
        if row >= cell.shape[0]:                    # Octave grows a cell array that is assigned beyond its size
            cell = np.vstack([cell, blank(row + 1 - cell.shape[0])])
        cell[row, 0] = params[i].reshape(1, -1)
        if info == 2 and row != linee - 1:
            # set_parameters_locally(M_, pdraws{linee,1}) reads the cell that pdraws(i,1) did not fill: Dynare stops here
            raise _R().ResultsError("estimation: select_posterior_draws: xparam1(1): out of bound 0 (dimensions are 0x0) "
                                    "(Dynare's pdraws(i,1) index bug with more than one posterior_draws file)",
                                    "xparam1(1): out of bound 0 (dimensions are 0x0)")
        if info == 2:
            if linee - 1 >= cell.shape[0]:
                cell = np.vstack([cell, blank(linee - cell.shape[0])])
            cell[linee - 1, 1] = {k: (v.copy() if isinstance(v, np.ndarray) and v.dtype.kind == "c" else R._to_mat_file(v, "dr"))
                                    for k, v in rules[i].items()}
        if (fnum < nfiles and linee == per_file) or (fnum <= nfiles and i == size - 1):
            linee = 0
            store.save(store.dir / f"{store.model}_posterior_draws{fnum}.mat", {"pdraws": cell, "estim_params_": ep})
            fnum += 1
            cell = blank(per_file if fnum < nfiles else last)
