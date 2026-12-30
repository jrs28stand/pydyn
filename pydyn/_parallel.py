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
import signal
import sys
import time

import numpy as np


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


class WorkerDied(RuntimeError):
    """A worker process ended without handing over its result (killed by the system, or a crash in compiled code).

    ``job``: the number of its job, ``exitcode``: as ``multiprocessing.Process.exitcode`` (negative: the signal), ``results``: a dict of the
    results of the jobs that had finished.  The other workers have been stopped."""

    def __init__(self, job, exitcode, results):
        self.job, self.exitcode, self.results = job, exitcode, results
        super().__init__(f"the worker process of job {job + 1} {how_it_ended(exitcode)}")


def how_it_ended(exitcode):
    """What happened to a process that gave no result, and the usual cause, in words."""
    if exitcode == -signal.SIGKILL:
        text = ("was killed from outside (signal 9). The usual cause is memory: when the machine runs out of it, the operating system kills the "
                "largest process")
        try:
            import resource
            most = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024.0       # kilobytes on Linux
            text += f" (the largest worker process so far held {most / 1e9:.1f} GB)" if most >= 1e8 else ""
        except Exception:                             # noqa: BLE001 - only a hint
            pass
        return text
    if exitcode is not None and exitcode < 0:
        try:
            name = signal.Signals(-exitcode).name
        except ValueError:
            name = "unknown"
        return f"was ended by signal {-exitcode} ({name}): a crash in compiled code, or a kill from outside. Too little memory can be behind it too"
    return f"ended without a result (exit code {exitcode}). Too little memory can be behind it"


def _run(i, conn):
    fn, jobs = _JOBS
    try:
        out = True, fn(jobs[i])
    except Exception as exc:                          # noqa: BLE001 - raised by the parent
        out = False, portable(exc)
    conn.send(out)
    conn.close()


def map_forked(fn, jobs, workers):
    """``[fn(job) for job in jobs]``, in up to ``workers`` forked processes at a time, one process per job.  An exception of a job is raised here
    once the running jobs are done; if a process dies the others are stopped and :class:`WorkerDied` is raised."""
    global _JOBS
    jobs = list(jobs)
    if workers <= 1 or len(jobs) <= 1 or not available():
        return [fn(job) for job in jobs]
    import multiprocessing as mp
    from multiprocessing.connection import wait
    ctx = mp.get_context("fork")
    _JOBS = (fn, jobs)
    results, running, waiting, error = {}, {}, list(range(len(jobs))), None
    try:
        while running or waiting and error is None:
            while waiting and error is None and len(running) < workers:
                i = waiting.pop(0)
                here, there = ctx.Pipe(duplex=False)
                proc = ctx.Process(target=_run, args=(i, there), daemon=True)
                proc.start()
                there.close()                         # only the worker holds this end: when it dies, the read below ends
                running[here] = i, proc
            for conn in wait(list(running)):
                i, proc = running[conn]
                try:
                    ok, value = conn.recv()
                except (EOFError, OSError):           # nothing, or half a result
                    proc.join()
                    raise WorkerDied(i, proc.exitcode, results) from None
                del running[conn]
                conn.close()
                proc.join()
                if ok:
                    results[i] = value
                elif error is None or i < error[0]:
                    error = i, value
        if error is not None:
            raise error[1]
        return [results[i] for i in range(len(jobs))]
    finally:
        _JOBS = None
        for conn, (_, proc) in running.items():
            proc.terminate()
        for conn, (_, proc) in running.items():
            proc.join(5)
            if proc.is_alive():
                proc.kill()
                proc.join()
            conn.close()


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


# ------------------------------------------------------------------------------------- many points of one step of a sampler
class Points:
    """``[fn(p) for p in points]`` for the points that one step of a sampler evaluates, in forked processes when that pays (``workers`` > 1), else
    here.  The processes live as long as this object (a context manager).  The numbers are the same either way."""

    def __init__(self, fn, workers):
        self.fn, self.workers, self.pool = fn, int(workers) if available() else 1, None
        self.evaluated = 0                            # points that ran in workers
        # speculate(): steps done, those without a valid value; seconds per point; whether points drawn again after a failure are the same
        self.steps, self.failed, self.cost, self.same = 20.0, 0.2, 1e-3, False

    def _some(self, points):
        return [self.fn(p) for p in points]

    def map(self, points):
        points = list(points)
        if self.workers > 1 and len(points) > 1:
            if self.pool is None:
                self.pool = EvalPool(self._some, self.workers)
            few = len(points) <= 128 * self.workers           # one message for each process, or some more to balance the load
            k = -(-len(points) // (self.workers if few else 4 * self.workers))
            clock = time.perf_counter()
            out = self.pool.map([points[i:i + k] for i in range(0, len(points), k)])
            if out is not None:
                self.cost += 0.2 * ((time.perf_counter() - clock) * self.workers / len(points) - self.cost)
                self.evaluated += len(points)
                return [v for part in out for v in part]
            self.workers = 1                          # no processes: from here on in this one
            from .dynare_bugs import warn_outer
            warn_outer(f"the worker processes of the sampler cannot go on ({self.pool.broken}): one of them was killed, usually because the machine ran "
                       "out of memory, or none could be started. The rest of the run is done in this process: the same numbers, more slowly.",
                       ParallelFallbackWarning)
        return self._some(points)

    def batch(self, left):
        """How many steps :func:`speculate` draws ahead: the number with the best expected speed, given the share of steps that fail (each costs what was
        evaluated behind it); 0 where none is faster than one step after the other."""
        f, w, tau, message = self.failed / self.steps, self.workers, self.cost, 5e-4
        if self.same:                                 # nothing is lost but the drawing
            return min(left, max(8 * w, int(3 / f)))
        best, speed = 0, 1.1 / tau
        c = w
        while True:
            c = min(c, left)
            v = (1 - (1 - f) ** c) / f / (-(-c // w) * tau + message + (1 - (1 - f) ** c) * 2 * tau)
            if v > speed:
                best, speed = c, v
            if c == left:
                return best
            c *= 2

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.close()
        return False


def speculate(n, r, points, draw, valid, accept, serial):
    """The loop ``for i in range(n): serial(i)`` of a sampler whose steps are independent of one another but share the random source ``r``, where the
    numbers a step takes depend on its evaluation only through ``valid(value)``: the points of many steps are drawn as if all of them
    were valid and evaluated together.  ``draw(i)`` takes the random numbers of step ``i`` and returns ``(point or None, rest)``; ``accept(i, rest, value)`` finishes
    the step (``value`` None without a point).  At the first step whose value is not valid the source goes back to its start, ``serial(i)`` does that
    step, and the drawing goes on from there: the numbers are those of the serial loop."""
    import copy
    i, known = 0, {}
    while i < n:
        m = points.batch(n - i)
        if not m:                                     # too many steps would be drawn for nothing: one after the other
            m = min(50, n - i)
            for j in range(i, i + m):
                serial(j)
            i += m
            points.steps += m
            continue
        start = copy.deepcopy(r.__dict__)
        steps = [draw(j) for j in range(i, i + m)]
        at = [k for k, s in enumerate(steps) if s[0] is not None]
        keys = {k: _bytes(steps[k][0]) for k in at}
        if known:
            points.same = 2 * sum(keys[k] in known for k in at) > min(len(at), len(known))
        new = [k for k in at if keys[k] not in known]     # after a failure the same points often come again: the normal numbers of Octave's
        for k, v in zip(new, points.map([steps[k][0] for k in new])):      # generators do not depend on how many uniform ones were taken
            known[keys[k]] = v
        values = [known[keys[k]] if k in keys else None for k in range(m)]
        bad = next((k for k in at if not valid(values[k])), None)
        done = m if bad is None else bad
        points.steps += done
        if bad is None:
            known = {}
        else:
            r.__dict__.update(start)
        for k in range(done):
            if bad is not None:
                draw(i + k)
            accept(i + k, steps[k][1], values[k])
        i += done
        if bad is not None:
            serial(i)
            i += 1
            points.steps += 1
            points.failed += 1


def _bytes(point):
    return b"|".join(np.asarray(x, float).tobytes() for x in point)
