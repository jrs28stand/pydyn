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

_JOBS = None          # set in the parent before forking: the children read their job from here (no pickling)


def cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def available() -> bool:
    return sys.platform.startswith("linux") and os.environ.get("PYDYN_PARALLEL", "1") != "0"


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
