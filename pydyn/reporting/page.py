"""Pages, sections, paragraphs and vertical space of a report.

Port of matlab/reporting/@page/{page, write}.m, @section/{section, write}.m, @paragraph/{paragraph, write}.m and
@vspace/{vspace, write}.m (Dynare 7.2, Copyright (C) 2013-2025 Dynare Team, GPL-3.0-or-later), with the add* methods of
those classes.
"""
from __future__ import annotations

import posixpath

from ..dynare_bugs import dynare_bug
from .common import Options, cellstr, check, empty, fmt, islogical, isint, scalar_int
from .graph import Graph
from .table import Table


class Paragraph(Options):
    DEFAULTS = dict(balancedCols=True, cols=1, heading="", indent=True, text="")
    UNKNOWN = "@paragraph.paragraph: %s is not a recognized option."
    PAIRS = "@paragraph.paragraph: options must be supplied in name/value pairs."

    def __init__(self, *pairs, **kw):
        self._set_options(pairs, kw)
        p = "@paragraph.paragraph"
        check(islogical(self.indent), f"{p}: indent must be either true or false")
        check(islogical(self.balancedCols), f"{p}: balancedCols must be either true or false")
        check(isint(self.cols), f"{p}: cols must be an integer")
        check(isinstance(self.text, str), f"{p}: text must be a string")
        check(isinstance(self.heading, str), f"{p}: heading must be a string")

    def write(self, f, stamp):
        cols = scalar_int(self.cols)
        f.append(f"% Paragraph Object written {stamp}\n")
        f.append("\\multicolumn{1}{p{\\linewidth}}{%\n")
        bc = "*" if self.balancedCols else ""
        if cols != 1:
            f.append(f"\\begin{{multicols{bc}}}{{{cols}}}%\n")
        if self.heading:
            f.append(f"[{self.heading}\n]\n" if cols != 1 else f"{self.heading}\\newline \\newline\n")
        if self.indent:
            f.append("\\hspace{4ex}")
        f.append(self.text)
        if cols != 1:
            f.append(f"\\end{{multicols{bc}}}\n")
        f.append("}\n% End Paragraph Object\n\n")


class Vspace(Options):
    DEFAULTS = dict(hline=0, number=1)
    UNKNOWN = "@vspace.vspace: %s is not a recognized option."
    PAIRS = "@vspace.vspace: options must be supplied in name/value pairs."

    def __init__(self, *pairs, **kw):
        self._set_options(pairs, kw)
        check(isint(self.number), "@vspace.vspace: number must be an integer")
        check(isint(self.hline), "@vspace.vspace: hline must be an integer")

    def write(self, f):
        f.append(" \\par \\medskip " * max(scalar_int(self.number), 0))
        h = scalar_int(self.hline)
        if h > 0:
            f.append("\\\\\n" + "\\noindent\\makebox[\\linewidth]{\\rule{\\linewidth}{0.4pt}}\\\\" * h)


class Section(Options):
    DEFAULTS = dict(cols=1, height="")
    UNKNOWN = "@section.section: %s is not a recognized option."
    PAIRS = "@section.section: options must be supplied in name/value pairs."

    def __init__(self, *pairs, **kw):
        self._set_options(pairs, kw)
        check(isint(self.cols), "@section.section: cols must be an integer")
        check(empty(self.height) or isinstance(self.height, str), "@section.section: cols must be a string")
        self.elements = []

    def _no_paragraph(self):
        if self.elements:
            check(not isinstance(self.elements[0], Paragraph),
                  "@section.addSeries: A section that contains a paragraph cannot contain a graph or a table")

    def addGraph(self, *pairs, **kw):
        self._no_paragraph()
        self.elements.append(Graph(*pairs, **kw))
        return self

    def addTable(self, *pairs, **kw):
        self._no_paragraph()
        self.elements.append(Table(*pairs, **kw))
        return self

    def addVspace(self, *pairs, **kw):
        self._no_paragraph()
        self.elements.append(Vspace(*pairs, **kw))
        return self

    def addParagraph(self, *pairs, **kw):
        check(self.cols == 1, "@addParagraph: you can only add a paragraph to a Section that contains one column")
        check(all(isinstance(e, Paragraph) for e in self.elements),
              "@addParagraph: you can only add a paragraph to a Section that contains only paragraphs")
        self.elements.append(Paragraph(*pairs, **kw))
        return self

    def addSeries(self, *pairs, **kw):
        check(self.elements, "@section.addSeries: Before adding a series, you must add either a graph or a table")
        check(not isinstance(self.elements[0], Paragraph),
              "@section.addSeries: A section that contains a paragraph cannot contain a graph or a table")
        check(isinstance(self.elements[-1], (Graph, Table)),
              "@report.addSeries: you can only add a series to a report_table or report_graph object")
        self.elements[-1].addSeries(*pairs, **kw)
        return self

    def addData(self, *pairs, **kw):
        check(self.elements and isinstance(self.elements[-1], Table),
              "@section.addData: you can only add data to a report_table object")
        self.elements[-1].addData(*pairs, **kw)
        return self

    def write(self, f, pg, sec, ctx):
        f.append(f"% Section Object written {ctx.stamp()}\n")
        if not self.elements:
            ctx.warn("reporting:section.write(): trying to print a section with no elements. Perhaps you forgot to overwrite "
                     "the report object.")
            return
        if not empty(self.height):
            f.append(f"\\setlength\\sectionheight{{{self.height}}}%\n")
        f.append("\\maxsizebox{\\linewidth}{" + ("!" if empty(self.height) else "\\sectionheight") + "}{%\n")
        cols = scalar_int(self.cols)
        f.append("\\begin{tabular}[t]{" + ("c" if isinstance(self.elements[0], Paragraph) else "l") * cols + "}\n")
        row = col = 1
        for k, e in enumerate(self.elements, 1):
            if isinstance(e, Vspace):
                e.write(f)
                f.append("\\\\\n")
                if col != cols:
                    # (the last element ends the section in any case)
                    if k < len(self.elements) and dynare_bug("report-vspace-ends-section", ctx.replicate):
                        f.append("\\end{tabular}}\\\\\n")
                        f.append("% End Section Object\n\n")
                        return
                    if col > 1:
                        row += 1
                        col = 1
                continue
            if isinstance(e, Paragraph):
                e.write(f, ctx.stamp())
            else:
                e.write(f, pg, sec, row, col, ctx)
            if col != cols:
                f.append(" & ")
                col += 1
            else:
                f.append("\\\\\n")
                row += 1
                col = 1
        f.append("\\end{tabular}}\\\\\n")
        f.append("% End Section Object\n\n")


class Page(Options):
    DEFAULTS = dict(paper="", title=[""], titleFormat=[r"\large\bfseries"], titleTruncate="", orientation="", footnote=[],
                    pageDirName="tmpRepDir", latex="", setPageNumber="", removeHeaderAndFooter=False)
    UNKNOWN = "@page.page: %s is not a recognized option."
    PAIRS = "@page.page: options must be supplied in name/value pairs."

    def __init__(self, *pairs, **kw):
        self._set_options(pairs, kw)
        p = "@page.page"
        title = cellstr(self.title)
        tf = cellstr(self.titleFormat)
        check(title is not None, f"{p}: title must be a cell array of strings")
        check(tf is not None, f"{p}: titleFormat must be a cell array of strings")
        if len(title) != len(tf):
            tf = [r"\large\bfseries"] * len(title)
        self.title, self.titleFormat = title, tf
        check((isinstance(self.titleTruncate, str) and not self.titleTruncate) or isint(self.titleTruncate),
              f"{p}: titleTruncate must be empty or an integer.")
        check(isinstance(self.pageDirName, str), f"{p}: pageDirName must be a string")
        check(isinstance(self.latex, str), f"{p}: latex must be a string")
        check(self.paper in ("a4", "letter"), f"{p}: paper must be one of a4, letter")
        check(self.orientation in ("portrait", "landscape"), f"{p}: orientation must be one of portrait, landscape")
        note = cellstr(self.footnote)
        check(note is not None, f"{p}: footnote must be a cell array of string(s)")
        self.footnote = note
        check(empty(self.setPageNumber) or isint(self.setPageNumber), f"{p}: setPageNumber must be an integer")
        check(islogical(self.removeHeaderAndFooter), f"{p}: removeHeaderAndFooter must be boolean")
        self.sections = []

    def addSection(self, *pairs, **kw):
        self.sections.append(Section(*pairs, **kw))
        return self

    def _last(self, what):
        check(self.sections, what)
        return self.sections[-1]

    def addGraph(self, *pairs, **kw):
        self._last("@page.addGraph: Before adding a graph, you must add a section.").addGraph(*pairs, **kw)
        return self

    def addTable(self, *pairs, **kw):
        self._last("@page.addTable: Before adding a table, you must add a section.").addTable(*pairs, **kw)
        return self

    def addVspace(self, *pairs, **kw):
        self._last("@page.addVspace: Before adding a vspace, you must add a section.").addVspace(*pairs, **kw)
        return self

    def addParagraph(self, *pairs, **kw):
        self._last("@page.addParagraph: Before adding a paragraph, you must add a section.").addParagraph(*pairs, **kw)
        return self

    def addSeries(self, *pairs, **kw):
        self._last("@page.addSeries: Before adding a series, you must add a section.").addSeries(*pairs, **kw)
        return self

    def addData(self, *pairs, **kw):
        self._last("@page.addData: Before adding data, you must add a section.").addData(*pairs, **kw)
        return self

    def write(self, f, pg, ctx):
        f.append(f"\n% Page Number {pg} written {ctx.stamp()}\n")
        if not empty(self.setPageNumber):
            f.append(fmt("%d", self.setPageNumber).join(("\\setcounter{page}{", "}\n")))
        if self.removeHeaderAndFooter:
            f.append("\\thispagestyle{empty}\n")
        landscape = self.orientation.lower() == "landscape"
        if landscape:
            f.append("\\begin{landscape}\n")
        for i, note in enumerate(self.footnote, 1):
            f.append(f"\\blfootnote{{\\tiny {i}. {note}}}")
        f.append("\n")
        if self.latex:
            sub = f"{self.pageDirName}/page_{pg}.tex"
            full = f"{ctx.directory}/{sub}"
            ctx.files.write(full, self.latex)
            # with directory '.' Dynare's "./" in front does no harm
            if posixpath.normpath(ctx.directory) != "." and not dynare_bug("report-latex-page-path", ctx.replicate):
                full = sub
            f.append(f"\\input{{{full}}}")
        else:
            if self.title:
                f.append(f"\\addcontentsline{{toc}}{{subsection}}{{{self.title[0]}}}\n")
            f.append("\\begin{tabular}[t]{c}\n")
            for i, t in enumerate(self.title):
                if isint(self.titleTruncate) and len(t) > scalar_int(self.titleTruncate):
                    t = self.title[i] = t[:max(scalar_int(self.titleTruncate), 0)]
                f.append(f"\\multicolumn{{1}}{{c}}{{{self.titleFormat[i]} {t}}}\\\\\n")
            for i, s in enumerate(self.sections, 1):
                s.write(f, pg, i, ctx)
            f.append("\\end{tabular}\n")
        if landscape:
            f.append("\\end{landscape}\n")
        f.append("\\clearpage\n")
        f.append("% End Page Object\n\n")
