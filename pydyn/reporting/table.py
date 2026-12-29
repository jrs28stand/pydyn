"""Tables of series and tables of data.

Port of matlab/reporting/@report_table/{report_table, write, writeTableFile, addSeries, addData}.m and
@report_data/{report_data, writeDataForTable}.m (Dynare 7.2, Copyright (C) 2013-2025 Dynare Team, GPL-3.0-or-later).
"""
from __future__ import annotations

import numpy as np

from ..dseries import hcat
from ..matlab import Cell, DatesV
from ..dynare_bugs import dynare_bug
from .common import (Options, cellstr, check, empty, fmt, islogical, isint, max_range, on_dates,
                     scalar_int, strings, to_dates)
from .graph import Series, csv_base, series_from_data, write_csv


def _rows(data):
    """The data of addData as a list of rows: a numeric matrix, a cell array, or (from Python) a list of rows."""
    if isinstance(data, Cell):
        r, c = data.shape if len(data.shape) == 2 else (1, len(data.items))
        items = np.empty(len(data.items), dtype=object)
        items[:] = data.items
        a = items.reshape((r, c), order="F")
        return [list(row) for row in a], c
    if isinstance(data, (list, tuple)):
        rows = [list(r) if isinstance(r, (list, tuple, np.ndarray)) else [r] for r in data]
        check(len({len(r) for r in rows}) <= 1, "@report_data: the rows of data must have the same length")
        return rows, len(rows[0]) if rows else 0
    a = np.asarray(data)
    if a.ndim < 2:
        a = a.reshape(1, -1) if a.size else a.reshape(0, 0)
    return [list(row) for row in a], a.shape[1]


class Data(Options):
    DEFAULTS = dict(data="", column_names="", tableAlignRight=False, tableRowColor="white", tableRowIndent=0,
                    tableNaNSymb="NaN", tablePrecision="", zeroTol=1e-6)
    UNKNOWN = "@report_data.report_data: %s is not a recognized option."
    PAIRS = "@report_data.report_data: options must be supplied in name/value pairs."

    def __init__(self, *pairs, **kw):
        self._set_options(pairs, kw)
        check(not empty(self.data), "@report_data.writeDataForTable: must provide data")

    def write(self, out, precision):
        p = "@report_data.writeDataForTable"
        check(islogical(self.tableAlignRight), f"{p}: tableAlignRight must be true or false")
        check(isinstance(self.tableRowColor, str), f"{p}: tableRowColor must be a string")
        check(isinstance(self.tableNaNSymb, str), f"{p}: tableNaNSymb must be a string")
        check(isint(self.tableRowIndent) and self.tableRowIndent >= 0, f"{p}: tableRowIndent must be an integer >= 0")
        if not empty(self.tablePrecision):
            check(isint(self.tablePrecision) and self.tablePrecision >= 0, f"{p}: tablePrecision must be a non-negative integer")
            precision = scalar_int(self.tablePrecision)
        rounding = 10.0 ** precision
        out.append("% Table Data (report_data)\n")
        rows, ncols = _rows(self.data)
        indent = scalar_int(self.tableRowIndent)
        for row in rows:
            out.append(f"\\rowcolor{{{self.tableRowColor}}}")
            if self.tableAlignRight:
                out.append("\\multicolumn{1}{r}{")
            out.append("\\noindent " if indent == 0 else "\\indent " * indent)
            if self.tableAlignRight:
                out.append("}")
            for j, val in enumerate(row):
                if isinstance(val, str):
                    out.append(val.replace("_", "\\_"))
                else:
                    check(np.size(val) == 1 and not isinstance(val, Cell),
                          f"{p}: each entry of data must be one number or one string")
                    x = float(np.asarray(val).reshape(-1)[0])
                    if np.isnan(x):
                        out.append(self.tableNaNSymb)
                    else:
                        if -self.zeroTol < x < self.zeroTol:
                            x = 0.0
                        v = x * rounding
                        v = (np.sign(v) * np.floor(np.abs(v) + 0.5) if abs(v) < 2 ** 52 else v) / rounding
                        v = np.copysign(v, x) if v == 0 else v
                        out.append(fmt(f"%.{precision}f", v))
                out.append(" & " if j != ncols - 1 else "\\\\%\n")


class Table(Options):
    DEFAULTS = dict(tableDirName="tmpRepDir", tableName="", title=[""], titleFormat=[r"\large"], showHlines=False,
                    showVlines=False, vlineAfter="", vlineAfterEndOfPeriod=False, data="", seriesToUse="", range=[],
                    precision=1, writeCSV=False, highlightRows=[""])
    UNKNOWN = "%s is not a recognized option to the Report_Table constructor."
    PAIRS = "Options to Report_Table constructor must be supplied in name/value pairs."

    def __init__(self, *pairs, **kw):
        self._set_options(pairs, kw)
        p = "@report_table.report_table"
        r = self.range
        if not empty(r):
            if isinstance(r, Cell):
                r = list(r.items)
            elif isinstance(r, list) and all(isinstance(x, DatesV) for x in r) and any(x.ndat > 1 for x in r):
                pass
            else:
                r = [r]
            r = [to_dates(x) for x in r]
            check(all(x is not None and x.ndat >= 2 for x in r),
                  f"{p}: range is specified as a dates range, e.g. 'dates('1999q1'):dates('1999q3')'.")
        else:
            r = []
        self.range = r
        v = self.vlineAfter
        if not empty(v):
            v = list(v.items) if isinstance(v, Cell) else (v if isinstance(v, list) else [v])
            v = [to_dates(x) for x in v]
            check(all(x is not None and x.ndat == 1 for x in v), f"{p}: vlineAfter must be a dates")
        else:
            v = []
        self.vlineAfter = v
        title, tf = cellstr(self.title), cellstr(self.titleFormat)
        check(title is not None, f"{p}: title must be a cell array of string(s)")
        check(tf is not None, f"{p}: titleFormat must be a cell array of string(s)")
        if len(title) != len(tf):
            tf = [r"\large"] * len(title)
        self.title, self.titleFormat = title, tf
        for name in ("tableDirName", "tableName"):
            check(isinstance(getattr(self, name), str), f"{p}: {name} must be a string")
        for name in ("showHlines", "showVlines", "vlineAfterEndOfPeriod", "writeCSV"):
            check(islogical(getattr(self, name)), f"{p}: {name} must be true or false")
        check(isint(self.precision), f"{p}: precision must be an integer")
        rows = cellstr(self.highlightRows)
        check(rows is not None and not isinstance(self.highlightRows, str), f"{p}: highlightRows must be a cell array of strings")
        self.highlightRows = rows or [""]
        if self.showVlines:
            self.vlineAfter = []
        self.series = series_from_data(self.data, self.seriesToUse, p)
        self.data = self.seriesToUse = ""
        self.table_data = None

    def addSeries(self, *pairs, **kw):
        self.series.append(Series(*pairs, **kw))
        return self

    def addData(self, *pairs, **kw):
        check(self.table_data is None, "@report_table.addData: You can only use addData once per table")
        self.table_data = Data(*pairs, **kw)
        return self

    def write(self, f, pg, sec, row, col, ctx):
        name = self._write_file(pg, sec, row, col, ctx)
        if name is not None:
            f.append(f"\\input{{{name}}}")

    def _write_file(self, pg, sec, row, col, ctx):
        """writeTableFile.m"""
        if not self.series and self.table_data is None:
            ctx.warn("@report_table.write: no series to plot, returning")
            return None
        ctx.files.mkdir(f"{ctx.directory}/{self.tableDirName}")
        default = f"table_pg{pg}_sec{sec}_row{row}_col{col}.tex"
        table_name = f"{self.tableDirName}/{self.tableName or default}"
        out = [f"% Report_Table Object written {ctx.stamp()}\n", "\\begin{tabular}[t]{l}\n",
               "\\setlength{\\parindent}{6pt}\n", "\\setlength{\\tabcolsep}{4pt}\n"]
        try:
            if self.table_data is None:
                self._series_table(out, ctx, default)
            else:
                self._data_table(out, ctx)
            out += ["\\bottomrule\n", "\\end{tabular}\n", "\\end{tabular}\n", "\\setlength{\\parindent}{0pt}\n \\par \\medskip\n\n",
                    "% End Report_Table Object\n"]
        finally:
            ctx.files.write(f"{ctx.directory}/{table_name}", "".join(out))
        return table_name

    def _titles(self, out, ncols):
        for i, t in enumerate(self.title):
            if t:
                out.append(f"\\multicolumn{{{ncols}}}{{c}}{{{self.titleFormat[i]} {t}}}\\\\\n")

    def _data_table(self, out, ctx):
        d = self.table_data
        _, ne = _rows(d.data)
        out.append("\\begin{tabular}{")
        if self.showVlines:
            out.append("|")
        names = []
        if not empty(d.column_names):
            names = cellstr(d.column_names)
            check(names is not None, "@report_data: column_names must be a cell array of strings")
            check(ne == len(names), "@report_table.writeTableFile: when writing a data table and passing the `column_names` "
                                    "option, it must have the same number of elements as the number of columns in the data")
        for i in range(ne):
            out.append("r" if names and names[i] else "l")
            if self.showVlines:
                out.append("|")
        out.append("}")
        if any(self.title) and not dynare_bug("report-data-table-title-dropped", ctx.replicate):
            out.append("%\n")
            self._titles(out, ne)
            out.append("\\toprule%\n")
        if names:
            out += ["%\n", "\\hline%\n", "%\n"]
        for i in range(ne):
            if names and names[i]:
                out.append(names[i])
            if i != ne - 1:
                out.append(" & ")
        out += ["\\\\[-2pt]%\n", "\\hline%\n"]
        d.write(out, scalar_int(self.precision))

    def _series_table(self, out, ctx, default):
        out.append("\\begin{tabular}{@{}l")
        if not self.range:
            self.range = [max_range(self.series)]
        dates = self.range[0]
        freq, times = dates.freq, [int(t) for t in dates.time]
        ndates = len(times)
        ds = dates._dates()

        def after(d):
            for v in self.vlineAfter:
                check(v.freq == freq, "dates:eq:ArgCheck: Input arguments must have common frequency!")
            return sum(1 for v in self.vlineAfter if int(v.time[0]) == d)

        year = [d.year for d in ds]
        sub = [getattr(d, "subperiod", 1) if freq != 1 else 1 for d in ds]
        for i in range(ndates):
            out.append("r")
            if self.showVlines:
                out.append("|")
            elif self.vlineAfterEndOfPeriod and sub[i] == freq:
                out.append("|")
            elif self.vlineAfter:
                out.append("|" * after(times[i]))
        years = sorted(set(year))
        rhs = []
        if len(self.range) > 1:
            rhs = strings(self.range[1])
            if self.range[1].freq == 1:
                rhs = [s.replace("Y", "") for s in rhs]
        for _ in rhs:
            out.append("r")
            if self.showVlines:
                out.append("|")
        ncols = ndates + 1 + len(rhs)
        out.append("@{}}%\n")
        self._titles(out, ncols)
        out.append("\\toprule%\n")
        if freq == 1:
            for y in years:
                out.append(f" & {y}")
            for s in rhs:
                out.append(f" & {s}")
        else:
            groups = [list(sub)]
            for i in range(1, len(years)):
                prev = groups[i - 1]
                check(freq in prev, "@report_table.writeTableFile: a year of the range does not end with its last period")
                cut = prev.index(freq) + 1
                groups.append(prev[cut:])
                groups[i - 1] = prev[:cut]
            for y, g in zip(years, groups):
                out.append(f" & \\multicolumn{{{len(g)}}}{{c}}{{{y}}}")
            for s in rhs:
                out.append(f" & {s}")
            out.append("\\\\\n")
            sep = {4: "Q", 12: "M", 52: "W"}.get(freq)
            check(sep, "@report_table.writeTableFile: Invalid frequency.")
            for y, g in zip(years, groups):
                for j, per in enumerate(g):
                    out.append(" & \\multicolumn{1}{c")
                    if self.showVlines:
                        out.append("|")
                    elif self.vlineAfterEndOfPeriod and j == len(g) - 1:
                        out.append("|")
                    elif self.vlineAfter:
                        for v in self.vlineAfter:
                            d = v._dates()[0]
                            if d.year == y and d.subperiod == per:
                                out.append("|")
                    out.append(f"}}{{{sep}{per}}}")
        out += ["\\\\[-2pt]%\n", "\\hline%\n", "%\n"]
        csv = []
        nh = len(self.highlightRows)
        for i, s in enumerate(self.series, 1):
            s.write_table(out, self.range, scalar_int(self.precision), ncols, self.highlightRows[i % nh])
            if self.writeCSV and not s.tableSubSectionHeader:
                d = on_dates(s.data, dates).copy()
                d.names = [f"{i}_{''.join(s.data.names)}"]
                csv.append(d)
            if self.showHlines:
                out.append("\\hline\n")
        if self.writeCSV:
            check(csv, "@report_table.writeTableFile: writeCSV needs at least one series with data")
            write_csv(hcat(csv), csv_base(ctx, self.tableDirName, self.tableName, default), ctx)
