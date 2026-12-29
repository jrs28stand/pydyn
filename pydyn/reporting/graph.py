"""Graphs and their series, and the series rows of tables (one class for both, as in Dynare).

Port of matlab/reporting/@report_graph/{report_graph, write, writeGraphFile, addSeries}.m and
@report_series/{report_series, writeSeriesForGraph, writeSeriesForTable, printSeries, setDataToZeroFromZeroTol, getRange,
getNameForLegend, isZero}.m (Dynare 7.2, Copyright (C) 2013-2025 Dynare Team, GPL-3.0-or-later).
"""
from __future__ import annotations

import posixpath

import numpy as np

from ..dseries import DSeries, hcat
from ..dynare_bugs import dynare_bug
from .common import (Options, cellstr, check, empty, fail, fmt, islogical, isint, isnumber, max_range, num2str,
                     on_dates, same_dates, scalar_int, series_dates, to_dates, vector)

_FONTS = ["tiny", "scriptsize", "footnotesize", "small", "normalsize", "large", "Large", "LARGE", "huge", "Huge"]
_LEGEND = ["south west", "south east", "north west", "north east", "outer north east"]
_MARKERS = ["x", "+", "-", "|", "o", "asterisk", "star", "10-pointed star", "oplus", "oplus*", "otimes", "otimes*", "square",
            "square*", "triangle", "triangle*", "diamond", "diamond*", "halfdiamond*", "halfsquare*", "halfsquare right*",
            "halfsquare left*", "Mercedes star", "Mercedes star flipped", "halfcircle", "halfcircle*", "pentagon",
            "pentagon star"]


def _platform():
    import sys
    return sys.platform == "darwin", sys.platform == "win32"


def write_csv(ds, base, ctx):
    """dseries/save.m in the csv format (an existing file is first copied to .old.csv)."""
    name = base + ".csv"
    if ctx.files.isfile(name):
        ctx.files.write(base + ".old.csv", ctx.files.read(name))
    out = ["".join(f",{n}" for n in ds.names) + "\n"]
    for d, row in zip(ds.dates_list(), ds.data):
        out.append(str(d) + "".join(", " + fmt("%15.8g", x) for x in row) + "\n")
    ctx.files.write(name, "".join(out))


def csv_base(ctx, dirname, chosen, default):
    """The file written by ``writeCSV``: Dynare saves ``strrep(<name option>, '.tex', '')`` in the current folder, which is
    ``dynare_series`` when no name was given; the manual says <dirname>/<name>.csv."""
    dynare = chosen.replace(".tex", "") or "dynare_series"
    fixed = f"{ctx.directory}/{dirname}/{(chosen or default).replace('.tex', '')}"
    if posixpath.normpath(dynare) == posixpath.normpath(fixed):
        return fixed
    return dynare if dynare_bug("report-writecsv-file-name", ctx.replicate) else fixed


class Series(Options):
    DEFAULTS = dict(data="", graphFanShadeColor="", graphFanShadeOpacity=50, graphLegendName="", graphLineColor="black",
                    graphLineStyle="solid", graphLineWidth=0.5, graphShowInLegend=True, graphMarker="",
                    graphMarkerEdgeColor="", graphMarkerFaceColor="", graphMarkerSize=1, graphMiscTikzAddPlotOptions="",
                    graphHline=[], graphVline=[], graphBar=False, graphBarColor="black", graphBarFillColor="black",
                    graphBarWidth=2, tableShowMarkers=False, tableNegColor="red", tablePosColor="blue", tableMarkerLimit=1e-4,
                    tableSubSectionHeader="", tableAlignRight=False, tableRowColor="white", tableRowIndent=0, tableDataRhs="",
                    tableNaNSymb="NaN", tablePrecision="", zeroTol=1e-6)
    UNKNOWN = "@report_series.report_series: %s is not a recognized option."
    PAIRS = "@report_series.report_series: options must be supplied in name/value pairs."

    #: ((r, g, b), hatched) from pydyn.palettes, set by Report.write when a list or a pin applies to the series
    chosen = None

    def __init__(self, *pairs, **kw):
        self._set_options(pairs, kw)
        self.given = {str(k).lower() for k in (*pairs[::2], *kw)}
        if not empty(self.graphLegendName):
            check(isinstance(self.data, DSeries), "@report_series.report_series: graphLegendName needs data")
            check(self.data.vobs == 1, "dseries::tex_rename: with one argument, the dseries contain only one variable.")
            self.data = self.data.copy()
            self.data.tex = [self.graphLegendName]

    @property
    def has_data(self):
        return isinstance(self.data, DSeries) and not empty(self.data)

    def legend(self):
        if not self.has_data or not self.graphShowInLegend:
            return ""
        return "".join(self.data.tex)

    def is_zero(self):
        check(isinstance(self.data, DSeries), "@report_series.isZero: the series has no data (give yrange, or add a series with "
                                              "data first)")
        return bool(np.all(self.data.data == 0))

    def values(self, ds):
        """setDataToZeroFromZeroTol.m"""
        d = ds.data.copy()
        d[(d < self.zeroTol) & (d > -self.zeroTol)] = 0
        return d

    def _line_options(self, out, num):
        mac, win = _platform()
        line, bar, fill, style = self.graphLineColor, self.graphBarColor, self.graphBarFillColor, self.graphLineStyle
        if self.chosen is not None:                # colours the series did not set itself
            (r, g, b), repeated = self.chosen
            colour = f"{{rgb,255:red,{round(255 * r)};green,{round(255 * g)};blue,{round(255 * b)}}}"
            if "graphlinecolor" not in self.given:
                line = colour
                if repeated and "graphlinestyle" not in self.given:          # too short a list: dashed on the repeats
                    style = "dashed" if repeated == 1 else "dotted"
            if "graphbarcolor" not in self.given:
                bar = colour
            if "graphbarfillcolor" not in self.given:
                fill = colour + (",fill opacity=0.5" if repeated else "")
        if self.graphBar:
            out.append(f"[ybar,ybar legend,color={bar},fill={fill},line width="
                       f"{fmt('%f', self.graphBarWidth)}pt")
        else:
            out.append(f"[color={line},{style},line width={fmt('%f', self.graphLineWidth)}pt,"
                       "line join=round")
            if not empty(self.graphMarker):
                edge = self.graphMarkerEdgeColor or line
                face = self.graphMarkerFaceColor or line
                out.append(f",mark={self.graphMarker},mark size={fmt('%f', self.graphMarkerSize)},every mark/.append style="
                           f"{{draw={edge},fill={face}}}")
        if not empty(self.graphMiscTikzAddPlotOptions):
            out.append(f",{self.graphMiscTikzAddPlotOptions}")
        out.append(f",name path={num}]" if mac or win else "]")

    def write_graph(self, out, xrange, num):
        """writeSeriesForGraph.m"""
        p = "@report_series.writeSeriesForGraph"
        if empty(self.graphVline) and empty(self.graphHline):
            check(isinstance(self.data, DSeries), f"{p}: must provide data as a dseries")
        for name in ("graphLineColor", "graphLineStyle", "graphMiscTikzAddPlotOptions"):
            check(isinstance(getattr(self, name), str), f"{p}: {name} file must be a string")
        check(islogical(self.graphShowInLegend), f"{p}: graphShowInLegend must be either true or false")
        check(isnumber(self.graphLineWidth) and self.graphLineWidth > 0, f"{p}: graphLineWidth must be a positive number")
        check(isnumber(self.graphBarWidth) and self.graphBarWidth > 0, f"{p}: graphbarWidth must be a positive number")
        for name in ("graphMarker", "graphMarkerEdgeColor", "graphMarkerFaceColor", "graphBarColor", "graphBarFillColor",
                     "graphFanShadeColor"):
            check(isinstance(getattr(self, name), str) or empty(getattr(self, name)), f"{p}: {name} must be a string")
        check(isnumber(self.graphFanShadeOpacity) and 0 <= self.graphFanShadeOpacity <= 100,
              f"{p}: graphFanShadeOpacity must be a real in [0 100]")
        check(empty(self.graphMarker) or self.graphMarker in _MARKERS,
              f"{p}: graphMarker must be one of {', '.join(_MARKERS)}")
        check(isnumber(self.graphMarkerSize) and self.graphMarkerSize > 0, f"{p}: graphMarkerSize must be a positive number")
        check(not empty(self.graphLineStyle) or not empty(self.graphMarker),
              f"{p}: you must provide at least one of graphLineStyle and graphMarker")
        check(islogical(self.graphBar), f"{p}: graphBar must be either true or false")
        vline = None
        if not empty(self.graphVline):
            vline = to_dates(self.graphVline)
            check(vline is not None and vline.ndat == 1, f"{p}: graphVline must be a dates of size one")
        check(empty(self.graphHline) or (isnumber(self.graphHline) and np.size(self.graphHline) == 1),
              f"{p}: graphHline must a single numeric value")
        if vline is not None:
            out.append("%Vertical Line\n\\begin{pgfonlayer}{axis lines}\n\\draw")
            self._line_options(out, num)
            sd = xrange.strings()
            v = vline.strings()[0]
            x = [i + 1 for i, s in enumerate(sd) if s.lower() == v.lower()]
            xs = fmt("%d", x[0]) if x else ""
            out.append(f"(axis cs:{xs},\\pgfkeysvalueof{{/pgfplots/ymin}}) -- (axis cs:{xs},\\pgfkeysvalueof{{/pgfplots/ymax}});\n"
                       "\\end{pgfonlayer}\n")
        if not empty(self.graphHline):
            out.append("%Horizontal Line\n\\begin{pgfonlayer}{axis lines}\n\\addplot")
            self._line_options(out, num)
            h = fmt("%f", float(np.asarray(self.graphHline, float).reshape(-1)[0]))
            out.append(f"coordinates {{(\\pgfkeysvalueof{{/pgfplots/xmin}},{h})(\\pgfkeysvalueof{{/pgfplots/xmax}},{h})}};\n"
                       "\\end{pgfonlayer}\n")
        if vline is not None or not empty(self.graphHline):
            return
        ds = self.data if same_dates(xrange, series_dates(self.data)) else on_dates(self.data, xrange)
        y = self.values(ds)
        out.append(f"%series {''.join(self.data.names)}\n\\addplot")
        self._line_options(out, num)
        out.append("\ntable[row sep=crcr]{\nx y\\\\\n")
        flat = y.reshape(-1, order="F")
        for i in range(ds.nobs):
            if not np.isnan(flat[i]):
                out.append(f"{i + 1} {fmt('%f', flat[i])}\\\\\n")
        out.append("};\n")
        mac, win = _platform()
        if (mac or win) and not empty(self.graphFanShadeColor):
            check(num > 1, f"{p}: you can only add graphFanShadeColor and graphFanShadeOpacity starting from the second series "
                           "in the graph")
            out.append(f"\\addplot[{self.graphFanShadeColor}!{fmt('%d', self.graphFanShadeOpacity)}, forget plot] fill between"
                       f"[of={num} and {num - 1}];\n")

    def _print_row(self, out, ds, dd, precision):
        """printSeries.m"""
        data = self.values(on_dates(ds, dd)).reshape(-1, order="F")
        p = 10.0 ** precision
        for x in data:
            out.append("&")
            if self.tableShowMarkers:
                if x < -self.tableMarkerLimit:
                    out.append(f"\\color{{{self.tableNegColor}}}")
                elif x > self.tableMarkerLimit:
                    out.append(f"\\color{{{self.tablePosColor}}}")
                out.append("[")
            v = x * p
            v = (np.sign(v) * np.floor(np.abs(v) + 0.5) if abs(v) < 2 ** 52 else v) / p
            v = np.copysign(v, x) if v == 0 else v
            out.append(self.tableNaNSymb if np.isnan(v) else fmt(f"%.{precision}f", v))
            if self.tableShowMarkers:
                out.append("]")

    def write_table(self, out, ranges, precision, ncols, rowcolor):
        """writeSeriesForTable.m"""
        p = "@report_series.writeSeriesForTable"
        if empty(self.tableSubSectionHeader):
            check(isinstance(self.data, DSeries), f"{p}: must provide data as a dseries")
            if not empty(self.tableDataRhs):
                check(isinstance(self.tableDataRhs, DSeries), f"{p}: must provide tableDataRhs as a dseries")
                check(len(ranges) == 2, f"{p}: must provide second range with tableDataRhs")
        for name in ("tableShowMarkers", "tableAlignRight"):
            check(islogical(getattr(self, name)), f"{p}: {name} must be true or false")
        for name in ("tableNegColor", "tablePosColor", "tableRowColor", "tableSubSectionHeader", "tableNaNSymb"):
            check(isinstance(getattr(self, name), str), f"{p}: {name} must be a string")
        check(isnumber(self.tableMarkerLimit) and self.tableMarkerLimit >= 0, f"{p}: tableMarkerLimit must be a positive number")
        check(isint(self.tableRowIndent) and self.tableRowIndent >= 0, f"{p}: tableRowIndent must be an integer >= 0")
        check(isnumber(self.zeroTol), f"{p}: zeroTol must be a number")
        if not empty(self.tablePrecision):
            check(isint(self.tablePrecision) and self.tablePrecision >= 0, f"{p}: tablePrecision must be a non-negative integer")
            precision = scalar_int(self.tablePrecision)
        out.append("% Table Row (report_series)\n")
        if self.tableRowColor and self.tableRowColor.lower() != "white":
            out.append(f"\\rowcolor{{{self.tableRowColor}}}")
        elif rowcolor:
            out.append(f"\\rowcolor{{{rowcolor}}}")
        else:
            out.append(f"\\rowcolor{{{self.tableRowColor}}}")
        if self.tableSubSectionHeader:
            out.append(f"\\textbf{{{self.tableSubSectionHeader}}}" + " &" * (ncols - 1) + "\\\\%\n")
            return
        if self.tableAlignRight:
            out.append("\\multicolumn{1}{r}{")
        indent = scalar_int(self.tableRowIndent)
        out.append("\\noindent" if indent == 0 else "\\indent" * indent)
        out.append("".join(f" {t}" for t in self.data.tex))
        if self.tableAlignRight:
            out.append("}")
        self._print_row(out, self.data, ranges[0], precision)
        if not empty(self.tableDataRhs):
            self._print_row(out, self.tableDataRhs, ranges[1], precision)
        out.append("\\\\%\n")


def series_from_data(data, use, who):
    """The series of the ``data`` / ``seriesToUse`` options of a graph or a table."""
    if empty(data):
        return []
    check(isinstance(data, DSeries), f"{who}: data must be a dseries")
    if empty(use):
        names = data.names
    else:
        names = cellstr(use)
        check(names is not None, f"{who}: seriesToUse must be a cell array of string(s)")
    return [Series("data", data.extract([n])) for n in names]


class Graph(Options):
    DEFAULTS = dict(title="", titleFormat="", titleFontSize="normalsize", ylabel="", xlabel="", axisShape="box",
                    graphDirName="tmpRepDir", graphName="", data="", seriesToUse="", xrange="", xAxisTight=True, yrange="",
                    yAxisTight=False, shade="", shadeColor="green", shadeOpacity=20, showGrid=True, showLegend=False,
                    legendAt=[], showLegendBox=False, legendLocation="south east", legendOrientation="horizontal",
                    legendFontSize="tiny", showZeroline=False, zeroLineColor="black", xTicks=[], xTickLabels=[],
                    xTickLabelRotation=0, xTickLabelAnchor="east", yTickLabelScaled=True, yTickLabelPrecision=0,
                    yTickLabelFixed=True, yTickLabelZeroFill=True, tickFontSize="normalsize", width=6, height=4.5,
                    miscTikzPictureOptions="", miscTikzAxisOptions="", writeCSV=False)
    UNKNOWN = "@report_graph.report_graph: %s is not a recognized option."
    PAIRS = "@report_graph.report_graph: options must be supplied in name/value pairs."

    def __init__(self, *pairs, **kw):
        self._set_options(pairs, kw)
        # report_graph.m returns early without arguments, leaving title a char array that writeGraphFile.m indexes with {}
        self.no_options = not pairs and not kw
        p = "@report_graph.report_graph"
        title = cellstr(self.title)
        check(title is not None, f"{p}: title must be a cell array of string(s)")
        self.title = title
        for name, what in (("titleFormat", "titleFormat file"), ("xlabel", "xlabel file"), ("ylabel", "ylabel file"),
                           ("miscTikzPictureOptions", "miscTikzPictureOptions file"),
                           ("miscTikzAxisOptions", "miscTikzAxisOptions file"), ("graphName", "graphName"),
                           ("graphDirName", "graphDirName"), ("xTickLabelAnchor", "xTickLabelAnchor"),
                           ("shadeColor", "shadeColor"), ("zeroLineColor", "zeroLineColor")):
            check(isinstance(getattr(self, name), str), f"{p}: {what} must be a string")
        for name in ("showGrid", "xAxisTight", "yAxisTight", "showLegend", "showLegendBox", "showZeroline", "yTickLabelFixed",
                     "yTickLabelZeroFill", "yTickLabelScaled", "writeCSV"):
            check(islogical(getattr(self, name)), f"{p}: {name} must be either true or false")
        check(empty(self.legendAt) or (isnumber(self.legendAt) and np.size(self.legendAt) == 2),
              f"{p}: legendAt must be a double array of size two")
        check(isnumber(self.shadeOpacity) and np.size(self.shadeOpacity) == 1 and 0 <= self.shadeOpacity <= 100,
              f"{p}: o.shadeOpacity must be a real in [0 100]")
        for name in ("width", "height", "xTickLabelRotation"):
            check(isnumber(getattr(self, name)), f"{p}: o.{name} must be a real number")
        check(isint(self.yTickLabelPrecision), f"{p}: o.yTickLabelPrecision must be an integer")
        check(self.axisShape in ("box", "L"), f"{p}: axisShape must be one of 'box' or 'L'")
        check(self.legendLocation in _LEGEND, f"{p}: legendLocation must be one of {', '.join(_LEGEND)}")
        for name in ("legendFontSize", "titleFontSize", "tickFontSize"):
            check(getattr(self, name) in _FONTS, f"{p}: {name} must be one of {', '.join(_FONTS)}")
        check(self.legendOrientation in ("vertical", "horizontal"),
              f"{p}: legendOrientation must be one of vertical, horizontal")
        for name in ("shade", "xrange"):
            v = getattr(self, name)
            if not empty(v):
                d = to_dates(v)
                check(d is not None and d.ndat >= 2,
                      f"{p}: {name} is specified as a dates range, e.g. 'dates('1999q1'):dates('1999q3')'.")
                setattr(self, name, d)
        check(empty(self.yrange) or (isnumber(self.yrange) and np.size(self.yrange) == 2 and
                                     vector(self.yrange)[0] < vector(self.yrange)[1]),
              f"{p}: yrange is specified an array with two float entries, the lower bound and upper bound.")
        check(empty(self.xTicks) or isnumber(self.xTicks), f"{p}: xTicks must be a numerical array")
        if isinstance(self.xTickLabels, str) and self.xTickLabels:
            check(self.xTickLabels.upper() == "ALL",
                  f"{p}: xTickLabels must be a cell array of strings or equivalent to the string 'ALL'")
            self.xTickLabels = "ALL"
        elif not empty(self.xTickLabels):
            labels = cellstr(self.xTickLabels)
            check(labels is not None, f"{p}: xTickLabels must be a cell array of strings or equivalent to the string 'ALL'")
            self.xTickLabels = labels
            check(not empty(self.xTicks), f"{p}: if you set xTickLabels and it's not equal to 'ALL', you must set xTicks")
        else:
            self.xTickLabels = []
        if not empty(self.xTicks):
            check(not empty(self.xTickLabels), f"{p}: if you set xTicks, you must set xTickLabels")
        self.series = series_from_data(self.data, self.seriesToUse, p)
        self.data = self.seriesToUse = ""

    def addSeries(self, *pairs, **kw):
        self.series.append(Series(*pairs, **kw))
        return self

    def write(self, f, pg, sec, row, col, ctx):
        name = self._write_file(pg, sec, row, col, ctx)
        if name is not None:
            f.append(f"\\input{{{name}}}")

    def _write_file(self, pg, sec, row, col, ctx):
        """writeGraphFile.m"""
        ne = len(self.series)
        if ne < 1:
            ctx.warn("@report_graph.writeGraphFile: no series to plot, returning")
            return None
        ctx.files.mkdir(f"{ctx.directory}/{self.graphDirName}")
        default = f"graph_pg{pg}_sec{sec}_row{row}_col{col}.tex"
        graph_name = f"{self.graphDirName}/{self.graphName or default}"
        out = []
        try:
            self._body(out, ctx, default)
        finally:
            ctx.files.write(f"{ctx.directory}/{graph_name}", "".join(out))
        return graph_name

    def _body(self, out, ctx, default):
        mac, win = _platform()
        out.append(f"% Graph Object written {ctx.stamp()}\n")
        out.append("\\begin{tikzpicture}[baseline")
        if self.miscTikzPictureOptions:
            out.append(f",{self.miscTikzPictureOptions}")
        out.append("]")
        dd = max_range(self.series) if empty(self.xrange) else self.xrange
        out.append("\\begin{axis}[%\nset layers,\n" if mac or win else "\\begin{axis}[%\n")

        def where(d):
            s = d.lower()
            return next((i + 1 for i, x in enumerate(dd.strings()) if x.lower() == s), None)

        sd = dd.strings()
        shade = None if empty(self.shade) else (self.shade.strings()[0], self.shade.strings()[-1])
        if empty(self.xTickLabels):
            if shade:
                x1, x2 = where(shade[0]), where(shade[1])
                if x1 == 1:
                    x = [1, x2, dd.ndat]
                elif x2 == dd.ndat:
                    x = [1, x1, dd.ndat]
                else:
                    x = [1, x1, x2, dd.ndat]
                x = [i for i in x if i is not None]
            else:
                x = [1, dd.ndat]
            labels = [sd[i - 1] for i in x]
            out.append("xminorticks=true,\nyminorticks=true,\n")
        elif isinstance(self.xTickLabels, list):
            out.append("minor xtick,\n")
            x, labels = vector(self.xTicks), self.xTickLabels
        else:
            x, labels = list(range(1, dd.ndat + 1)), sd
        check(len(labels) >= len(x), "@report_graph.writeGraphFile: xTickLabels has fewer entries than xTicks")
        out.append("xticklabels={" + "".join(f"{labels[i].lower()}," for i in range(len(x))))
        out.append("},\nxtick={" + ",".join(fmt("%d", v) for v in x))
        out.append("},\ny tick label style={\n/pgf/number format/.cd,\n")
        if self.yTickLabelFixed:
            out.append("fixed,\n")
        if self.yTickLabelZeroFill:
            out.append("zerofill,\n")
        out.append(f"precision={fmt('%d', self.yTickLabelPrecision)},\n/tikz/.cd\n}},\n")
        out.append(f"x tick label style={{rotate={fmt('%f', self.xTickLabelRotation)}")
        if self.xTickLabelRotation != 0:
            out.append(f",anchor={self.xTickLabelAnchor}")
        out.append(f"}},\nwidth={fmt('%f', self.width)}in,\nheight={fmt('%f', self.height)}in,\n"
                   "scale only axis,\nunbounded coords=jump,\n")
        if self.no_options and dynare_bug("report-graph-without-options", ctx.replicate):
            fail("'{' undefined for arguments of type 'char' (Dynare 7.2 cannot write a graph that was added without any "
                 "option; give one, e.g. addGraph('showGrid', true))")
        out.append("axis lines=box,\n" if self.axisShape.lower() == "box" else "axis x line=bottom,\naxis y line=left,\n")
        title = self.title[0] if self.title else ""
        if title:
            out.append("title style={align=center")
            if self.titleFormat:
                out.append(f",font={self.titleFormat}")
            out.append("},\ntitle=" + "\\\\".join(self.title) + ",\n")
        out.append(f"enlarge x limits={'false' if self.xAxisTight else 'true'},\n")
        if empty(self.yrange):
            if not any(not s.is_zero() for s in self.series):
                out.append("ymin=-1,\nymax=1,\n")
            out.append(f"enlarge y limits={'false' if self.yAxisTight else 'true'},\n")
        else:
            lo, hi = vector(self.yrange)
            out.append(f"ymin={fmt('%f', lo)},\nymax={fmt('%f', hi)},\n")
        out.append(f"xmin = 1,\nxmax = {dd.ndat},\n")
        if self.showLegend:
            out.append("legend style={")
            if not self.showLegendBox:
                out.append("draw=none,")
            out.append(f"font=\\{self.legendFontSize},")
            if self.legendOrientation == "horizontal":
                out.append("legend columns=-1,")
            if empty(self.legendAt):
                out.append(f"}},\nlegend pos={self.legendLocation},\n")
            else:
                a, b = vector(self.legendAt)
                out.append(f"at={{({fmt('%f', a)},{fmt('%f', b)})}}}},\n")
        out.append(f"tick label style={{font=\\{self.tickFontSize}}},\n")
        if self.showGrid:
            out.append("xmajorgrids=true,\nymajorgrids=true,\n")
        if self.xlabel:
            out.append(f"xlabel={self.xlabel},\n")
        if self.ylabel:
            out.append(f"ylabel={self.ylabel},\n")
        if not self.yTickLabelScaled:
            out.append("scaled y ticks = false,\n")
        out.append(self.miscTikzAxisOptions)
        out.append("]\n")
        if title:
            out.append(f"\\pgfplotsset{{every axis title/.append style={{}}}}=[font=\\{self.titleFontSize}]\n")
        if shade:
            out.append("%shading\n")
            x1, x2 = where(shade[0]), where(shade[1])
            check(x1 is not None and x2 is not None,
                  f"@report_graph.writeGraphFile: either {shade[0]} or {shade[1]} is not in the date range of data selected.")
            a = f"cs:{fmt('%f', x1)}"
            b = f"cs:{fmt('%f', x2)}"
            if x1 == 1:
                a = "cs:\\pgfkeysvalueof{/pgfplots/xmin}"
            elif x2 == dd.ndat:
                b = "cs:\\pgfkeysvalueof{/pgfplots/xmax}"
            out.append(f"\\begin{{pgfonlayer}}{{axis background}}\n\\fill[{self.shadeColor}!{fmt('%f', self.shadeOpacity)}]\n"
                       f"(axis {a},\\pgfkeysvalueof{{/pgfplots/ymin}})\nrectangle (axis {b},\\pgfkeysvalueof{{/pgfplots/ymax}});\n"
                       "\\end{pgfonlayer}\n")
        if self.showZeroline:
            out.append(f"%zeroline\n\\addplot[{self.zeroLineColor},line width=.5,forget plot] coordinates "
                       f"{{(1,0)({dd.ndat},0)}};\n")
        if not mac and not win:
            self._fan(out, dd, ctx.replicate)
        csv = []
        for i, s in enumerate(self.series, 1):
            s.write_graph(out, dd, i)
            if self.writeCSV:
                check(s.has_data, "@report_graph.writeGraphFile: writeCSV needs data in every series")
                d = on_dates(s.data, dd).copy()
                d.names = ["_".join(["".join(s.data.names), s.graphLegendName, s.graphLineColor, s.graphLineStyle,
                                     num2str(s.graphLineWidth), s.graphMarker, s.graphMarkerEdgeColor,
                                     s.graphMarkerFaceColor, num2str(s.graphMarkerSize)])]
                csv.append(d)
            if self.showLegend:
                le = s.legend()
                if le:
                    out.append(f"\\addlegendentry{{{le}}}\n")
        if self.writeCSV:
            write_csv(hcat(csv), csv_base(ctx, self.graphDirName, self.graphName, default), ctx)
        out.append("\\end{axis}\n\\end{tikzpicture}%")

    def _fan(self, out, dd, replicate):
        """The fan chart areas (the branch of writeGraphFile.m for Linux, where pgfplots' fillbetween is not used)."""
        if all(empty(s.graphFanShadeColor) for s in self.series):
            return
        ne = len(self.series)
        parts = []
        for i, s in enumerate(self.series, 1):
            check(s.has_data and s.data.vobs == 1, "@report_graph.writeGraphFile: a fan chart needs data in every series")
            # tmp = o.series{i}.data; tmp = tmp.set_names(int2str(i)): dseries are handles and set_names renames in place,
            # so the series keeps the name in the graph file's comment and in the caller's variable
            renamed = s.data.names != [str(i)]
            d = s.data if renamed and dynare_bug("report-fan-chart-renames-series", replicate) else s.data.copy()
            d.names = [str(i)]
            parts.append(d)
        data = hcat(parts)
        ds = data if empty(dd) or same_dates(dd, series_dates(data)) else on_dates(data, dd)
        split = None
        for i in range(1, ne):
            diff = ds.data[:, i] - ds.data[:, i - 1]
            idx = np.flatnonzero(diff != 0)
            check(idx.size, "Problem creating fan area for data provided. Please check your data.")
            split = int(idx[0])
        check(split is not None, "Problem creating fan area for data provided. Please check your data.")
        first = split + 1                                                     # 1-based position of the first differing period
        check(first > 1, "index (0): out of bound; value 0 out of bound (a fan chart needs a common history: the series must "
                         "not differ in the first period)")
        for i in range(1, ne):
            s = self.series[i]
            out.append(f"\\addplot[fill={s.graphFanShadeColor}!{fmt('%d', s.graphFanShadeOpacity)}, draw=none, forget plot] "
                       "coordinates {")
            for j in range(first - 1, ds.nobs + 1):
                out.append(f"({j}, {fmt('%f', ds.data[j - 1, i - 1])}) ")
            for j in range(ds.nobs, first - 2, -1):
                out.append(f"({j}, {fmt('%f', ds.data[j - 1, i])}) ")
            out.append("} \\closedcycle;\n")
