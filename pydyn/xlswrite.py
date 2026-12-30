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
    xl = openpyxl()
    path = Path(path)
    if len(sheet) > 31:
        raise XlsWriteError(f"the sheet name {sheet} is longer than Excel's 31 characters")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        book = xl.load_workbook(path)
        if sheet in book.sheetnames:
            del book[sheet]
        ws = book.create_sheet(sheet)
    else:
        book = xl.Workbook()
        ws = book.active
        ws.title = sheet
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row, 1):
            if v is None:
                continue
            if isinstance(v, (float, np.floating)):
                if not np.isfinite(v):
                    continue
                v = float(v)
            ws.cell(row=i, column=j, value=v)
    book.save(path)
