# This file is part of pydyn.
#
# It is a Python port of dseries/src/read/load_xls_file_data.m from Dynare 7.2 (Copyright (C) 2013-2026 Dynare Team,
# GPL-3.0-or-later), with the part of Octave's io-package xlsread that it uses, modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Data from an ``.xlsx`` file as Dynare reads it under Octave (``load_xls_file_data.m``; ``xls_sheet``, ``xls_range`` options).

``xlsread(file, sheet, range)`` of Octave's io package returns ``num`` (the smallest rectangle holding the numeric cells, other
cells NaN), ``txt`` (the text cells, in a rectangle anchored at the top left of the range and as large as the text) and
``raw``.  Dynare then decides from the shape of ``txt`` whether the first column holds dates and the first row names.  ``.xls``
files are not read (the io package of the reference runs does not read them either)."""
from __future__ import annotations

import os
import re

import numpy as np

from .dates import Date


class XlsError(Exception):
    pass


def _range_bounds(rng):
    m = re.fullmatch(r"\s*([A-Za-z]+)(\d+)\s*(?::\s*([A-Za-z]+)(\d+))?\s*", str(rng))
    if not m:
        raise XlsError(f"xls_range {rng!r} is not a range of cells such as a1:b54")

    def col(s):
        n = 0
        for ch in s.upper():
            n = n * 26 + ord(ch) - 64
        return n
    c1, r1 = col(m.group(1)), int(m.group(2))
    c2, r2 = (col(m.group(3)), int(m.group(4))) if m.group(3) else (c1, r1)
    return min(r1, r2), min(c1, c2), max(r1, r2), max(c1, c2)


_KEPT = {}          # (file, its time and size, sheet, range) -> what it holds: an estimation reads its data file at several places


def read_xlsx(path, sheet=None, rng=None, warn=False):
    """``(names, data, init)`` of :func:`_read_xlsx`, kept while the file does not change.  ``warn``: say, once per run and file, that
    dated rows without numbers at the end are not read (for the callers that read the data; not for those that want the date)."""
    try:
        st = os.stat(path)
        key = (os.path.abspath(path), st.st_mtime_ns, st.st_ctime_ns, st.st_size, repr(sheet), repr(rng))
    except OSError:
        key = None
    out = _KEPT.get(key)
    if out is None:
        out = _read_xlsx(path, sheet, rng)
        if key is not None:
            if len(_KEPT) >= 4:
                _KEPT.clear()
            _KEPT[key] = out
    names, num, init, dropped = out
    if dropped and warn:
        _warn_dropped(path, *dropped)
    return list(names), num.copy(), init


class DroppedRowsWarning(UserWarning):
    """Dated rows at the end of an Excel sheet hold no numbers and are not read (as in Dynare)."""


def _warn_dropped(path, rows, first, last):
    from .dynare_bugs import warn_outer
    name = os.path.basename(str(path))
    what = f"the last {rows} rows of the sheet have a date ({first} to {last}) but no numbers" if rows > 1 else \
        f"the last row of the sheet has a date ({first}) but no numbers"
    them, are = ("them", "are") if rows > 1 else ("it", "is")
    warn_outer(
        f"data file {name}: {what}, and {are} not read (Dynare does the same: MATLAB's xlsread cuts them off). The sample ends before "
        f"{first}. If these periods are meant as missing observations, for example to forecast, do one of these: (1) to decompose a "
        f"forecast, leave the file as it is and write `options_.shock_decomp.forecast_periods = {rows};` before shock_decomposition "
        f"(pydyn only); (2) save the sheet as a .csv file and use it as the datafile: such rows are kept there (for Dynare under "
        f"Octave write NaN in the empty cells, which it otherwise reads as zeros); (3) add a column of numbers to the sheet that is filled in every row, for "
        f"example a column `row` with 1, 2, 3, ...: Excel files with it are read to the end, in Dynare too. The text NaN in the cells and "
        f"the option xls_range do not help. If you do not need the rows, delete {them}.",
        DroppedRowsWarning, stacklevel=4, key="xls-rows " + os.path.abspath(str(path)))


def _read_xlsx(path, sheet=None, rng=None):
    """``(names, data, init, dropped)``: the variables' names, the (nobs, nvar) data and the first date (None: the data have no dates,
    Dynare then counts from 1Y); ``dropped``: None, or the number of dated rows after the last number, with the first and last date."""
    try:
        import openpyxl
    except ImportError:
        raise XlsError("reading .xlsx files needs the openpyxl package") from None
    if str(path).lower().endswith(".xls"):
        raise XlsError("XLS files are not supported (as in Octave): use XLSX")
    wb = openpyxl.load_workbook(str(path), data_only=True, read_only=False)
    if sheet is None or (isinstance(sheet, (float, int, np.number)) and not isinstance(sheet, bool)) or \
            (isinstance(sheet, str) and sheet.strip().isdigit()):
        k = 1 if sheet is None else int(float(sheet))
        if not 1 <= k <= len(wb.sheetnames):
            raise XlsError(f"xls_sheet {k}: the file has {len(wb.sheetnames)} sheet(s)")
        ws = wb[wb.sheetnames[k - 1]]
    else:
        name = str(sheet).strip("'\"")
        if name not in wb.sheetnames:
            raise XlsError(f"xls_sheet {name!r} is not a sheet of the file (sheets: {wb.sheetnames})")
        ws = wb[name]
    if rng is None or str(rng).strip("'\"").strip() == "":
        r1, c1, r2, c2 = ws.min_row, ws.min_column, ws.max_row, ws.max_column
    else:
        r1, c1, r2, c2 = _range_bounds(str(rng).strip("'\""))
    nr, nc = r2 - r1 + 1, c2 - c1 + 1
    num = np.full((nr, nc), np.nan)
    istext = np.zeros((nr, nc), bool)
    isnum = np.zeros((nr, nc), bool)
    txt = [[""] * nc for _ in range(nr)]
    for i, row in enumerate(ws.iter_rows(min_row=r1, max_row=r2, min_col=c1, max_col=c2, values_only=True)):
        for j, v in enumerate(row):
            if v is None or isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                num[i, j] = float(v)
                isnum[i, j] = True
            elif isinstance(v, str):
                if v != "":
                    txt[i][j] = v
                    istext[i, j] = True
            else:
                raise XlsError(f"cell value of type {type(v).__name__} (a date or time cell): not read")
    rows, cols = np.nonzero(isnum)
    after = rows.max() + 1 if rows.size else nr             # the rows below the last number
    num = num[rows.min():rows.max() + 1, cols.min():cols.max() + 1] if rows.size else np.zeros((0, 0))
    rows, cols = np.nonzero(istext)
    t1, t2 = (rows.max() + 1, cols.max() + 1) if rows.size else (0, 0)
    txt = [r[:t2] for r in txt[:t1]]
    n2 = num.shape[1]
    # load_xls_file_data.m
    if t1 == 0 and t2 == 0:
        notime, noname = True, True
    elif t2 == 1 and t1 >= t2 and n2 != t2:
        notime, noname = False, True
    elif t2 == 1 and t1 >= t2 and n2 == t2:
        notime, noname = True, False
    elif t1 == 1 and t2 >= t1:
        notime, noname = True, False
    else:
        notime, noname = False, False
    init = None
    if not notime:
        first = txt[0][0] if txt[0][0] != "" else (txt[1][0] if len(txt) > 1 else "")
        if not Date.is_date(first):
            raise XlsError("load_xls_file_data: I am not able to read the dates!")
        init = Date.parse(first)
    if not noname:
        names = [x.strip() for x in (txt[0] if notime else txt[0][1:])]
        if len(names) != n2:
            raise XlsError("the header names do not match the numeric columns")
    else:
        names = [f"Variable_{i + 1}" for i in range(n2)]
    dated = [r[0].strip() for r in txt[after:] if r and Date.is_date(r[0].strip())] if init is not None else []
    return names, num, init, (len(dated), dated[0], dated[-1]) if dated else None
