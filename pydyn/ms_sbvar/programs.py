# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Running Dynare's compiled MS-SBVAR programs (``contrib/ms-sbvar``, built by ``msbvar/build.sh``).

The programs talk to each other through files with fixed names (``est_final_<tag>.out``, ``simulation_<tag>.out`` ...) in the current
folder, call ``exit`` on errors and do not free all their memory.  So each call is a process of its own, in a scratch folder that holds copies
of (or links to) the files of its tags; what it wrote is handed back only when it has ended well.  A run that fails or is interrupted leaves
the user's folder as it was, and two runs in one folder cannot mix their files."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections import deque
from contextlib import contextmanager
from pathlib import Path

INIT, COMMAND = "ms_sbvar_create_init_file", "ms_sbvar_command_line"
#: files larger than this are linked, not copied, where the program only reads them
_LINK_BYTES = 1_000_000


class ProgramError(Exception):
    """A program of the toolbox is missing or has failed."""


def find(name):
    """The path of a program: ``$PYDYN_MSBVAR_DIR``, then ``msbvar/`` next to the package, then the user's folder
    (:func:`pydyn.korder.user_lib_dir`)."""
    from ..korder import user_lib_dir
    places = [os.environ.get("PYDYN_MSBVAR_DIR"), Path(__file__).resolve().parents[2] / "msbvar", user_lib_dir() / "msbvar"]
    for p in places:
        if p:
            f = Path(p) / name
            if f.is_file() and os.access(f, os.X_OK):
                return f
    raise ProgramError(f"the program {name} was not found: the ms_* commands run Dynare's own C programs, which are built with "
                       "msbvar/build.sh <Dynare 7.2 source tree> (docs/MS_SBVAR.md; PYDYN_MSBVAR_DIR names another folder)")


def available():
    """Whether both programs are built."""
    try:
        return bool(find(INIT) and find(COMMAND))
    except ProgramError:
        return False


@contextmanager
def scratch(sources):
    """A temporary folder with ``sources``: ``{name in the folder: (path, read only)}``."""
    d = Path(tempfile.mkdtemp(prefix="pydyn_msbvar_"))
    try:
        for name, (path, read_only) in sources.items():
            if read_only and path.stat().st_size > _LINK_BYTES:
                (d / name).symlink_to(path.resolve())
            else:
                shutil.copyfile(path, d / name)
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run(name, args, folder, log=None):
    """Run a program in ``folder``; its output goes line by line to ``log``.  Raises :class:`ProgramError` with the last lines when it fails."""
    exe = find(name)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "LC_ALL": "C"}
    last = deque(maxlen=8)
    p = subprocess.Popen([str(exe), *map(str, args)], cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, errors="replace")
    try:
        for line in p.stdout:
            line = line.rstrip("\n")
            if line.strip():
                last.append(line)
            if log is not None:
                log(line)
        code = p.wait()
    finally:
        if p.poll() is None:                                     # Ctrl-C, or an exception of log
            p.kill()
            p.wait()
        p.stdout.close()
    if code:
        how = f"was stopped by signal {-code}" if code < 0 else "stopped with an error"
        raise ProgramError(f"the program {name} {how}" + (":\n  " + "\n  ".join(last) if last else ""))
    return list(last)
