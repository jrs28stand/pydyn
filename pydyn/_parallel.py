# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Independent jobs (MCMC chains, ...) in forked worker processes.

Each job is a pure function of its arguments (its random numbers are drawn beforehand), so running the jobs in
parallel gives the same results as running them one after the other. Workers are forked, so the jobs may hold
closures over the estimation objects; fork is used on Linux only (macOS's system libraries are not fork-safe, Windows
has no fork), elsewhere the jobs run sequentially. ``PYDYN_PARALLEL=0`` forces sequential runs everywhere.
"""
from __future__ import annotations

import os
import sys

class ParallelFallbackWarning(RuntimeWarning):
    """Work that was asked to run in worker processes is run in this process instead (the numbers are the same)."""


_JOBS = None          # set in the parent before forking: the children read their job from here (no pickling)


def cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def available() -> bool:
    return sys.platform.startswith("linux") and os.environ.get("PYDYN_PARALLEL", "1") != "0"


def portable(exc):
    """``exc``, or a RuntimeError with its text where it cannot be sent between processes."""
    try:
        import pickle
        pickle.loads(pickle.dumps(exc))
        return exc
    except Exception:                                 # noqa: BLE001
        return RuntimeError(f"{type(exc).__name__}: {exc}")


def _run(i):
    fn, jobs = _JOBS
    return fn(jobs[i])


def map_forked(fn, jobs, workers):
    """``[fn(job) for job in jobs]``, in up to ``workers`` forked processes."""
    global _JOBS
    jobs = list(jobs)
    if workers <= 1 or len(jobs) <= 1 or not available():
        return [fn(job) for job in jobs]
    import multiprocessing as mp
    _JOBS = (fn, jobs)
    try:
        with mp.get_context("fork").Pool(min(workers, len(jobs))) as pool:
            return pool.map(_run, range(len(jobs)), chunksize=1)
    finally:
        _JOBS = None


# ---------------------------------------------------------------------------------------------- a pool for one function
_EVAL = None          # the function the workers of the live EvalPool apply (set before forking, so it is never pickled)


def _eval_one(point):
    """Run in a worker: the result of the pool's function at ``point``, or the exception it raised (returned, not raised, so
    that the parent can re-raise the one of the first failing point in submission order, as a serial loop would)."""
    try:
        return True, _EVAL(point)
    except Exception as exc:                          # noqa: BLE001 - handed to the parent
        return False, portable(exc)


class EvalPool:
    """Forked worker processes that evaluate one function (an objective) at many points, kept alive for the whole run of an
    optimiser.  The function is inherited through ``fork`` together with the whole model and estimation state (nothing of it
    is pickled; only the points and the results travel).  ``map(points)`` returns ``[fn(p) for p in points]`` in submission
    order: the workers only decide *where* each evaluation runs, never its inputs or the order in which the caller uses the
    results.  ``broken`` is set when the processes cannot be started or one of them dies; the caller then evaluates serially
    (``map`` returns None, the evaluations being pure so that recomputing them in the parent gives the same numbers)."""

    def __init__(self, fn, workers):
        global _EVAL
        self.workers = int(workers)
        self.broken = None                            # the reason, once the pool cannot be used
        self._ex = None
        if _EVAL is not None:
            self.broken = "another pool of evaluations is already running"
            return
        try:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            _EVAL = fn
            self._owns = True
            self._ex = ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context("fork"))
        except Exception as exc:                      # noqa: BLE001 - no processes: serial
            self._release()
            self.broken = f"{type(exc).__name__}: {exc}"

    def _release(self):
        global _EVAL
        if getattr(self, "_owns", False):
            _EVAL = None
            self._owns = False

    def map(self, points):
        """Results in the order of ``points``, or None when the pool is (or has become) unusable."""
        if self._ex is None:
            return None
        from concurrent.futures.process import BrokenProcessPool
        try:
            out = list(self._ex.map(_eval_one, points))
        except (BrokenProcessPool, OSError, RuntimeError) as exc:
            self.broken = f"{type(exc).__name__}: {exc}"
            self.close()
            return None
        res = []
        for ok, val in out:
            if not ok:
                raise val
            res.append(val)
        return res

    def close(self):
        ex, self._ex = self._ex, None
        if ex is not None:
            try:
                ex.shutdown(wait=True, cancel_futures=True)
            except Exception:                         # noqa: BLE001
                pass
        self._release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
