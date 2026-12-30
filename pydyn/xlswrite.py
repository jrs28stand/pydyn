# This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
"""The Excel files of ``occbin_write_regimes_xls`` (``+occbin/write_regimes_to_xls.m``) and of the ``write_xls`` option of the
shock-decomposition plots (``shock_decomposition/WriteShockDecomp2Excel.m``).

Dynare calls ``xlswrite`` (MATLAB; under Octave it needs the io package) with a name ending in ``.xls``.  pydyn writes the
same sheets and cells with openpyxl, which writes the ``.xlsx`` format only, so the file's name ends in ``.xlsx``."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class XlsWriteError(Exception):
    pass


def openpyxl():
    try:
        import openpyxl as module
    except ImportError:
        raise XlsWriteError("writing Excel files needs the openpyxl package (pip install openpyxl)") from None
    return module


def write_sheet(path, sheet: str, rows) -> None:
    """``xlswrite (path, rows, sheet)``: ``rows`` from cell A1 of the sheet ``sheet``; None and NaN leave a cell empty.  Other
    sheets of an existing file are kept."""
    write_sheets(path, [(sheet, rows)])


def write_sheets(path, sheets) -> None:
    """:func:`write_sheet` for every ``(sheet, rows)`` of ``sheets`` in turn; the file is read and written once, not once per sheet.
    At a sheet that cannot be written the ones before it are in the file."""
    xl = openpyxl()
    path = Path(path)
    book = None
    try:
        for sheet, rows in sheets:
            if len(sheet) > 31:
                raise XlsWriteError(f"the sheet name {sheet} is longer than Excel's 31 characters")
            if book is None and path.is_file():
                book = xl.load_workbook(path)
            if book is None:
                path.parent.mkdir(parents=True, exist_ok=True)
                book = xl.Workbook()
                ws = book.active
                ws.title = sheet
            else:
                if sheet in book.sheetnames:
                    del book[sheet]
                ws = book.create_sheet(sheet)
            for i, row in enumerate(rows, 1):
                for j, v in enumerate(row, 1):
                    if v is None:
                        continue
                    if isinstance(v, (float, np.floating)):
                        if not np.isfinite(v):
                            continue
                        v = float(v)
                    ws.cell(row=i, column=j, value=v)
    finally:
        if book is not None:
            book.save(path)
