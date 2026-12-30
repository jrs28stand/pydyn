# This file is part of pydyn.
#
# It follows matlab/dseries/src/utilities/read/load_csv_file_data.m (the Octave branch) of Dynare 7.2 (Copyright (C)
# 2012-2025 Dynare Team, GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""``dseries('file.csv')``: a header of names, one row per period, the dates (if any) in the first column."""
from __future__ import annotations

import numpy as np

from ..dates import Date, DateError
from ..dseries import DSeries
from ..matlab import MatlabError, Unsupported


def read_csv(path, init=None):
    if not path.is_file():
        raise MatlabError(f"dseries: file {path.name} does not exist!")
    lines = path.read_text().replace("\r\n", "\n").split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        raise MatlabError(f"load_csv_file_data: {path.name} is empty")
    if len(lines) < 2:
        raise MatlabError(f"load_csv_file_data: no data below column headers in {path.name}")
    names = lines[0].split(",")
    second = lines[1].split(",")
    start, withtime = Date(1, 1), False
    try:
        start = Date.parse(second[0])
        withtime = True
    except (DateError, ValueError):
        pass
    if withtime:
        if len(names) < 2:
            raise MatlabError(f"load_csv_file_data: no data right to row headers in {path.name}")
        names = names[1:]
    rows = []
    for k, line in enumerate(lines[1:], 2):
        cells = line.split(",")[int(withtime):]
        row = []
        for c in cells:
            c = c.strip().strip('"')
            try:
                row.append(float(c) if c else 0.0)          # csvread: an empty field is 0
            except ValueError:
                raise Unsupported(f"dseries('{path.name}'): line {k} holds {c!r}, which is not a number", "file") from None
        rows.append(row)
    if any(len(r) != len(names) for r in rows):
        raise MatlabError("load_csv_file_data: number of row headers not equal to number of data columns")
    return DSeries(np.array(rows, float), [n.replace('"', "") for n in names], init if init is not None else start)
