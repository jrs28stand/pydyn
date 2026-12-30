# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
"""Memory of finished runs.  The workspace of a ``pydyn.dynare`` run (its interpreter holds methods of itself) goes only when Python's
collector runs, and that knows nothing of the size of arrays: in a process that runs many files gigabytes can wait."""
from __future__ import annotations

import ctypes
import gc
import os

#: growth of the process (bytes) since the last look that makes ``collect_finished_runs`` act
GROWTH = 100 * 2 ** 20
_seen = [None]


def resident():
    """Resident memory of the process in bytes, or None where the system does not say (it is read from /proc)."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def collect_finished_runs():
    """At the start of a run: one collection (about 0.05 s) if the process has grown by ``GROWTH`` since the last one, or, where its size is
    not known, if this is not the first run.  Nothing where the collector is switched off (``gc.disable()``).  True if it ran."""
    now, before = resident(), _seen[0]
    if before is None:
        _seen[0] = now or 0
        return False
    if not gc.isenabled() or (now is not None and now - before < GROWTH):
        return False
    gc.collect()
    if now is not None:
        try:
            ctypes.CDLL(None).malloc_trim(0)             # glibc: hand the free pages back
        except (OSError, AttributeError, TypeError):
            pass
        _seen[0] = resident() or 0
    return True
