"""``report(...)`` in the MATLAB lines of a .mod file: the report object the interpreter sees, and the file rule.

Files are written inside the .mod file's folder only, a file that pydyn did not write is never overwritten (the SHA-256
record that ``save`` and the figures keep), and the only programs run are TeX compilers found on the PATH (or an absolute
path to one outside the .mod folder), with shell escape off.
"""
from __future__ import annotations

import os
import posixpath
import shutil
from pathlib import Path

from ..matlab import Unsupported, _Obj
from .files import Files
from .report import Report

#: the programs a .mod file may name as ``compiler``
_COMPILERS = ("pdflatex", "lualatex", "xelatex")
_METHODS = ("addPage", "addSection", "addGraph", "addTable", "addVspace", "addParagraph", "addSeries", "addData", "numPages",
            "write", "compile")
_OUTPUTS = (".pdf", ".log", ".aux", ".out", ".toc", ".synctex.gz")


class ModFiles(Files):
    def __init__(self, core):
        self.core, self.base = core, Path(core.gfx.root)

    def path(self, name):
        if not isinstance(name, str) or not name:
            raise Unsupported("report: computed or empty path", "file")
        rel = posixpath.normpath(name)
        if name.startswith("/") or ".." in name.split("/") or "\\" in name or "\0" in name:
            raise Unsupported(f"report: {name!r} is not a plain relative path in the .mod file's folder (from a .mod file "
                              "pydyn writes there only; use pydyn.reporting from Python to write elsewhere)", "file")
        p = self.base / rel
        if not os.path.realpath(p).startswith(os.path.realpath(self.base) + os.sep) and rel != ".":
            raise Unsupported(f"report: {name!r} leaves the .mod file's folder", "file")
        return p

    def write(self, name, text):
        p = self.path(name)
        if not self.core.gfx.ledger.may_write(p):
            raise Unsupported(f"report: {name} exists and was not written by pydyn.dynare() (or has been changed since); it is "
                              "not overwritten. Remove it, or give the report another directory or file name.", "file")
        super().write(name, text)
        self.core.gfx.ledger.record(p)

    def find_compiler(self):
        return self._resolve("pdflatex")

    def _resolve(self, name):
        """The program ``name`` on the PATH, never one inside the .mod folder."""
        found = shutil.which(name)
        if found is None:
            return None
        found = os.path.abspath(found)
        return None if os.path.realpath(found).startswith(os.path.realpath(self.base) + os.sep) else found

    def run(self, compiler, args, texfile, folder):
        name = os.path.basename(compiler)
        program = self._resolve(compiler) if compiler == name or os.path.isabs(compiler) else None
        if name.removesuffix(".exe") not in _COMPILERS or program is None:
            raise Unsupported(f"report.compile: from a .mod file the compiler must be {', '.join(_COMPILERS)} (a name on the "
                              f"PATH or a full path outside the .mod folder), not {compiler!r}", "function")
        if texfile.startswith("./-") or "\\" in texfile:
            raise Unsupported(f"report.compile: the file name {texfile!r}", "file")
        folder_path = self.path(folder)
        self.path(posixpath.join(folder, texfile))
        stem = os.path.splitext(os.path.basename(texfile))[0]
        outs = [folder_path / (stem + s) for s in _OUTPUTS]
        for o in outs:
            if not self.core.gfx.ledger.may_write(o):
                raise Unsupported(f"report.compile: {o.name} exists and was not written by pydyn.dynare(); {name} is not run",
                                  "file")
        before = {o: o.stat().st_mtime_ns for o in outs if o.exists()}
        status, out = super().run(program, ["-no-shell-escape", "-interaction=nonstopmode", *args], texfile, folder)
        for o in outs:
            if o.is_file() and (o not in before or o.stat().st_mtime_ns != before[o]):
                self.core.gfx.ledger.record(o)
        return status, out


class _Bound:
    """``r.addPage`` before its arguments."""
    ml_autocall = True

    def __init__(self, obj, name):
        self.obj, self.name = obj, name

    def ml_index(self, args, brace=False):
        if brace:
            raise Unsupported(f"report: {self.name}{{...}}", "function")
        out = getattr(self.obj.report, self.name)(*args)
        return float(out) if self.name == "numPages" else self.obj


class MLReport(_Obj):
    obj_kind = "report"

    def __init__(self, report):
        self.report = report

    def get_field(self, name):
        if name in _METHODS:
            return _Bound(self, name)
        raise Unsupported(f"report: '{name}' is not a method of a report that pydyn has ({', '.join(_METHODS)})", "function")


def replicates(core):
    return bool(getattr(getattr(core, "model", None), "_replicate_dynare_bugs", False))


def ml_report(core, args):
    if len(args) == 1 and isinstance(args[0], MLReport):
        return args[0]
    if core is None:
        raise Unsupported("report() outside the .mod file's own code", "function")
    report = Report(*args, files=ModFiles(core), replicate_dynare_bugs=replicates(core))
    if hasattr(core, "_palette_scheme"):                   # options_.palette and palette_pins of the run
        report.scheme = core._palette_scheme()
    return MLReport(report)
