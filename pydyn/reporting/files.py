"""Where the report builder writes and what it runs.

``Files`` is the Python API's rule: the paths the caller gives (relative ones from the current folder), any compiler the
caller names.  The .mod file route uses ``pydyn.reporting.mod.ModFiles``: inside the model's folder only.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


class Files:
    base = None                                          # None: relative to the current folder

    def path(self, name):
        return Path(name) if self.base is None else Path(self.base) / name

    def describe(self, name):
        return os.path.abspath(self.path(name))

    def mkdir(self, name):
        self.path(name).mkdir(parents=True, exist_ok=True)

    def isfile(self, name):
        return self.path(name).is_file()

    def write(self, name, text):
        p = self.path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode("utf-8"))

    def read(self, name):
        return self.path(name).read_text()

    def find_compiler(self):
        return shutil.which("pdflatex")

    def run(self, compiler, args, texfile, folder):
        """Exit status and output of the compiler, run in ``folder``."""
        try:
            r = subprocess.run([compiler, *args, texfile], cwd=str(self.path(folder)), capture_output=True, text=True,
                               errors="replace", timeout=1800, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return 127, f"{compiler}: {exc}\n"
        return r.returncode, r.stdout + r.stderr
