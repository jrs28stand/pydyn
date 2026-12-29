"""The report object: pages, the .tex files, and the LaTeX compiler.

Port of matlab/reporting/@report/{report, addPage, addSection, addGraph, addTable, addVspace, addParagraph, addSeries,
addData, numPages, write, compile}.m (Dynare 7.2, Copyright (C) 2013-2025 Dynare Team, GPL-3.0-or-later).
"""
from __future__ import annotations

import os
import sys

from ..dynare_bugs import dynare_bug, scoped
from .common import Options, check, fail, fmt, islogical, isnumber
from .files import Files
from .. import palettes
from .graph import Graph
from .page import Page


class _Context:
    def __init__(self, report):
        self.directory, self.files = report.directory, report._files
        self.replicate = report._replicate

    def stamp(self):
        from ..latex import datestr_now
        return datestr_now()

    def warn(self, msg):
        import warnings
        warnings.warn(msg, stacklevel=3)


class Report(Options):
    """Dynare's ``report``: ``Report(title=..., directory=...)``, then ``addPage``, ``addSection``, ``addGraph``, ``addTable``,
    ``addSeries``, ``addParagraph``, ``addVspace``, ``addData``, ``write`` and ``compile``.  Every method returns the report.
    Options have Dynare's names and are given as keywords (or as name/value pairs)."""
    DEFAULTS = dict(directory=".", title="", orientation="portrait", paper="a4", margin=2.5, marginUnit="cm",
                    fileName="report", showDate=True, compiler="", showOutput=True, header="", reportDirName="tmpRepDir",
                    maketoc=False)
    UNKNOWN = "@report.report: %s is not a recognized option."
    PAIRS = "@report.report: options must be supplied in name/value pairs"

    def __init__(self, *pairs, files=None, replicate_dynare_bugs=False, palette=None, palette_pins=None, **kw):
        self._set_options(pairs, kw)
        p = "@report.report"
        if isinstance(self.directory, os.PathLike):
            self.directory = os.fspath(self.directory)
        for name, what in (("directory", "directory"), ("title", "title"), ("fileName", "fileName"),
                           ("compiler", "compiler file"), ("header", "header"), ("reportDirName", "reportDirName")):
            check(isinstance(getattr(self, name), str), f"{p}: {what} must be a string")
        check(islogical(self.showDate), f"{p}: showDate must be either true or false")
        check(islogical(self.showOutput), f"{p}: showOutput must be either true or false")
        check(isnumber(self.margin) and self.margin > 0, f"{p}: margin must be a float > 0.")
        check(self.marginUnit in ("cm", "in"), f"{p}: marginUnit must be one of cm, in")
        check(self.paper in ("a4", "letter"), f"{p}: paper must be one of a4, letter")
        check(self.orientation in ("portrait", "landscape"), f"{p}: orientation must be one of portrait, landscape")
        check(islogical(self.maketoc), f"{p}: maketock must be logical")
        self._files = files if files is not None else Files()
        self._replicate = bool(replicate_dynare_bugs)          # not an option of Dynare's report
        self.pages = []
        # pydyn's own: docs/PALETTES.md
        self.scheme = palettes.Scheme(palette, palette_pins)

    def _colour_series(self):
        """With a chosen list (or pins), the series that set no colour of their own get one by name, the same in every graph."""
        series = [s for page in self.pages for sec in page.sections for e in sec.elements if isinstance(e, Graph)
                  for s in e.series if s.has_data]
        for s in series:
            s.chosen = None
        scheme = self.scheme
        if not scheme.changed:
            return
        names = ["".join(s.data.names) for s in series]
        universe = list(dict.fromkeys(names))
        got = scheme.assign(universe, hatch_from=0)
        for s, name in zip(series, names):
            if scheme.palette is not None or name in scheme.pins:
                colour, hatch = got[name]
                s.chosen = (colour, (1 if hatch == palettes.HATCHES[0] else 2) if hatch else 0)

    # ---------------------------------------------------------------- building
    def _print(self, text):
        sys.stdout.write(text)

    def addPage(self, *pairs, **kw):
        if self.showOutput:
            self._print(f"Adding Page: {len(self.pages) + 1}\n")
        self.pages.append(Page("orientation", self.orientation, "paper", self.paper, *pairs, **kw))
        return self

    def numPages(self):
        return len(self.pages)

    def _last(self, what):
        check(self.pages, what)
        return self.pages[-1]

    def addSection(self, *pairs, **kw):
        self._last("@report.addSection: Before adding a section, you must add a page.").addSection(*pairs, **kw)
        return self

    def addGraph(self, *pairs, **kw):
        self._last("@report.addGraph: Before adding a graph, you must add a page and a section.").addGraph(*pairs, **kw)
        return self

    def addTable(self, *pairs, **kw):
        self._last("@report.addTable: Before adding a table, you must add a page and a section.").addTable(*pairs, **kw)
        return self

    def addVspace(self, *pairs, **kw):
        self._last("@report.addVspace: Before adding a vspace, you must add a page and a section.").addVspace(*pairs, **kw)
        return self

    def addParagraph(self, *pairs, **kw):
        self._last("@report.addParagraph: Before adding a paragraph, you must add a page and a section.").addParagraph(*pairs, **kw)
        return self

    def addSeries(self, *pairs, **kw):
        self._last("@report.addSeries: Before adding a series, you must add a page, section, and either a graph or a table."
                   ).addSeries(*pairs, **kw)
        return self

    def addData(self, *pairs, **kw):
        self._last("@report.addData: Before adding data, you must add a page, section, and a table.").addData(*pairs, **kw)
        return self

    # ---------------------------------------------------------------- write
    def _tex_name(self):
        return self.fileName if self.fileName.endswith(".tex") else self.fileName + ".tex"

    @scoped
    def write(self):
        """Writes the LaTeX source: ``<directory>/<fileName>.tex`` and its parts."""
        d, sub = self.directory, self.reportDirName
        self._files.mkdir(d)
        self._files.mkdir(f"{d}/{sub}")
        stem = self.fileName[:self.fileName.find(".tex")] if self.fileName.endswith(".tex") else self.fileName
        self.fileName = self._tex_name()
        preamble = f"{sub}/{stem}_preamble.tex"
        document = f"{sub}/{stem}_document.tex"
        ctx = _Context(self)
        self._colour_series()
        mac, win = sys.platform == "darwin", sys.platform == "win32"
        unix = not mac and not win
        P = [f"% Report Object written {ctx.stamp()}\n", "\\documentclass[11pt,notitlepage]{article}\n",
             f"\\usepackage[{self.paper}paper,margin={fmt('%f', self.margin)}{self.marginUnit}"]
        if self.orientation.lower() == "landscape":
            P.append(",landscape")
        P += ["]{geometry}\n", "\\usepackage{pdflscape, booktabs, pgfplots, colortbl, adjustbox, multicol}\n",
              "\\pgfplotsset{compat=1.5.1}",
              "\\makeatletter\n\\def\\blfootnote{\\gdef\\@thefnmark{}\\@footnotetext}\n\\makeatother\n"]
        if not mac:
            P += ["\\usepackage[T1]{fontenc}\n", "\\usepackage[utf8x]{inputenc}\n"]
        if win or mac:
            P.append("\\usepgfplotslibrary{fillbetween}\n")
        P += ["\\definecolor{LightCyan}{rgb}{0.88,1,1}\n", "\\definecolor{Gray}{gray}{0.9}\n"]
        if self.showDate:
            P += ["\\usepackage{fancyhdr, datetime}\n",
                  "\\newdateformat{reportdate}{\\THEDAY\\ \\shortmonthname\\ \\THEYEAR}\n", "\\pagestyle{fancy}\n",
                  "\\renewcommand{\\headrulewidth}{0pt}\n", "\\renewcommand{\\footrulewidth}{0.5pt}\n",
                  "\\rfoot{\\scriptsize\\reportdate\\today\\ -- \\currenttime}\n"]
        P += ["\\renewcommand{\\textfraction}{0.05}\n", "\\renewcommand{\\topfraction}{0.8}\n",
              "\\renewcommand{\\bottomfraction}{0.8}\n", "\\setlength{\\parindent}{0in}\n",
              "\\setlength{\\tabcolsep}{1em}\n", "\\newlength\\sectionheight\n"]
        if self.header:
            P.append(f"{self.header}\n")
        D = []
        if self.title:
            if self.showDate:
                P.append("\\newdateformat{reportdatelong}{\\THEDAY\\ \\monthname\\ \\THEYEAR}\n")
            D.append(f"\\title{{\\huge\\bfseries {self.title}\\vspace{{-1em}}}}\n\\author{{}}\n")
            D.append("\\date{\\reportdatelong\\today}\n" if self.showDate else "\\date{}\n")
            D.append("\\maketitle\n")
        if self.maketoc:
            if self.showDate:
                P.append("\\rhead{}\n\\lhead{}\n")
            D.append("\\tableofcontents\n")
        if self.title or self.maketoc:
            D.append("\\clearpage\n")
        if unix:
            D += ["\\pgfdeclarelayer{axis background}\n", "\\pgfdeclarelayer{axis lines}\n",
                  "\\pgfsetlayers{axis background,axis lines,main}\n"]
        D += ["\\pgfplotsset{tick scale binop={\\times},\ntrim axis left}\n", "\\centering\n"]
        for i, page in enumerate(self.pages, 1):
            if self.showOutput:
                self._print(f"Writing Page: {i}\n")
            name = f"{sub}/{stem}_pg{i}.tex"
            F = []
            try:
                page.write(F, i, ctx)
            finally:
                self._files.write(f"{d}/{name}", "".join(F))
            D.append(f"\\input{{{name}}}\n")
        P.append("\\begin{document}\n")
        self._files.write(f"{d}/{preamble}", "".join(P))
        self._files.write(f"{d}/{document}", "".join(D))
        self._files.write(f"{d}/{self.fileName}", f"\\input{{{preamble}}}\n\\input{{{document}}}\n\\end{{document}}\n")
        if self.showOutput:
            self._print("Finished Writing Report!\n")
        return self

    # ---------------------------------------------------------------- compile
    @scoped
    def compile(self, *pairs, **kw):
        """Runs pdflatex (or ``compiler``) twice on the .tex file, writing it first if it does not exist.  Options:
        ``compiler``, ``showReport`` (accepted; nothing is opened, as under Octave), ``showOutput``."""
        opts = dict(compiler=self.compiler, showReport=True, showOutput=self.showOutput)
        if len(pairs) % 2:
            fail("@report.compile: options must be supplied in name/value pairs")
        lower = {k.lower(): k for k in opts}
        for name, value in list(zip(pairs[::2], pairs[1::2])) + list(kw.items()):
            if not isinstance(name, str) or name.lower() not in lower:
                fail(f"@report.compile: {name} is not a recognized option.")
            opts[lower[name.lower()]] = value
        check(isinstance(opts["compiler"], str), "@report.compile: compiler file must be a string")
        check(islogical(opts["showReport"]), "@report.compile: showReport must be either true or false")
        check(islogical(opts["showOutput"]), "@report.compile: showOutput must be either true or false")
        if not self._files.isfile(f"{self.directory}/{self.fileName}"):
            self.write()
        compiler = opts["compiler"]
        if not compiler:
            compiler = self._files.find_compiler()
            if compiler is None:
                fail("@report.compile: Could not find a tex compiler on your system (no 'pdflatex' on the PATH). The LaTeX "
                     f"source is in {self._files.describe(self.directory + '/' + self._tex_name())}: compile it where LaTeX is "
                     "installed, or give its path with the 'compiler' option.")
            self.compiler = compiler
            if opts["showOutput"]:
                self._print(f"Using compiler: {compiler}\n")
        name = self.fileName
        stem = os.path.splitext(os.path.basename(name))[0]
        args = ["-synctex=1", "-halt-on-error"]
        for extra in (["-draftmode"], []):
            a = ([] if opts["showOutput"] else ["-interaction=batchmode"]) + args + extra
            status, out = self._files.run(compiler, a, "./" + name, self.directory)
            if opts["showOutput"]:
                self._print(out)
                if status != 0 and dynare_bug("report-compile-errors-ignored", self._replicate):
                    status = 0
            if status != 0:
                fail(f"@report.compile: There was an error in compiling {stem}.pdf.  {compiler} returned the error code: {status}")
        if self.showOutput or opts["showOutput"]:
            self._print("Done.\n\nYour compiled report is located here:\n  "
                        f"{self._files.describe(self.directory + '/' + stem)}.pdf\n\n\n")
        return self
