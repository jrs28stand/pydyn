# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
#
# Number formats ported from GNU Octave 8.4 libinterp/corefcn/pr-output.cc, Copyright (C) The Octave Project
# Developers, GPL-3.0-or-later.
"""The text that Octave 8.4's ``disp`` prints: real double and logical matrices, text and cell arrays of text, in
``format short`` and ``format long``.  Used by the printing functions of MATLAB lines (:mod:`pydyn.matlab`).

Ported from pr-output.cc: ``make_real_format``, ``make_real_matrix_format``, ``pr_any_float``,
``pr_col_num_header`` and ``octave_print_matrix_internal`` (rows split at a terminal width of 80 columns)."""
from __future__ import annotations

import math

import numpy as np

TERMINAL_WIDTH = 80
_MAX_FW, _DIGITS10 = 21, 16


def _digits(x):
    return 1 + math.floor(math.log10(x))


def _scalar_format(v, prec):
    """(width, precision, conversion) of a scalar (make_scalar_format / make_real_format)."""
    inf_or_nan = not math.isfinite(v)
    int_only = not inf_or_nan and v == math.floor(v)
    digits = 0 if inf_or_nan or v == 0 else _digits(abs(v))
    fw = ld = rd = 0
    if inf_or_nan:
        fw = 3
    elif int_only:
        fw = ld = digits
    else:
        if digits > 0:
            ld, rd = digits, (prec - digits if prec > digits else prec)
        elif digits < 0:
            ld, rd = 1, (prec - digits if prec > digits else prec)
        else:
            ld, rd = 1, (prec - 1 if prec > digits else prec)
        fw = ld + 1 + rd
    if not inf_or_nan and (ld + rd > _DIGITS10 or fw > _MAX_FW or ld + rd > 1.5 * prec):
        return prec + 5, prec - 1, "e"
    if inf_or_nan or int_only:
        return fw, ld, "g"
    return fw, rd, "f"


def _side(x, prec):
    """(ld, rd, x) of the largest or smallest magnitude in make_real_matrix_format."""
    if x > 0:
        return x, (prec - x if prec > x else prec), x + 1
    if x < 0:
        return 1, (prec - x if prec > x else prec), -x + 1
    return 1, (prec - 1 if prec > 1 else prec), 1


def _matrix_format(a, prec):
    finite = a[np.isfinite(a)]
    inf_or_nan = finite.size < a.size
    # Octave 8.4 as built here decides this in single precision (nint of float(x)): [8388609 1] is printed in e format and
    # [1.0000000001 1] as integers.  Checked against it.
    with np.errstate(over="ignore", invalid="ignore"):
        single = finite.astype(np.float32)
        int_or = bool(np.all(np.floor(single + np.float32(0.5)) == single))
    big = float(np.max(np.abs(finite))) if finite.size else 0.0
    small = float(np.min(np.abs(finite))) if finite.size else 0.0
    x_max = 0 if big == 0 else _digits(big)
    x_min = 0 if small == 0 else _digits(small)
    ld = rd = 0
    if int_or:
        digits = max(x_max, x_min)
        fw = 2 if digits <= 0 else digits + 1
        if inf_or_nan and fw < 4:
            fw = 4
        rd = fw
    else:
        ld_max, rd_max, x_max = _side(x_max, prec)
        ld_min, rd_min, x_min = _side(x_min, prec)
        ld, rd = max(ld_max, ld_min), max(rd_max, rd_min)
        fw = 1 + ld + 1 + rd
        if inf_or_nan and fw < 4:
            fw = 4
    if ld + rd > _DIGITS10 or fw > _MAX_FW or ld + rd > 1.5 * prec:
        ex = 4 + (1 if x_max > 100 or x_min > 100 else 0)
        fw = 2 + prec + ex
        if inf_or_nan and fw < 4:
            fw = 4
        return fw, prec - 1, "e"
    return fw, rd, ("g" if int_or else "f")


def _number(v, fmt):
    fw, p, conv = fmt
    if v == 0:
        return "0".rjust(fw)
    if math.isinf(v):
        return ("-Inf" if v < 0 else "Inf").rjust(fw)
    if v != v:
        return "NaN".rjust(fw)
    return ("%*.*" + conv) % (fw, p, v)


def _matrix(a, fmt):
    """octave_print_matrix_internal (without the final newline)."""
    nr, nc = a.shape
    width = fmt[0] + 2
    total = nc * width
    inc = nc
    if total > TERMINAL_WIDTH:
        inc = max(TERMINAL_WIDTH // width, 1)
    out = []
    for col in range(0, nc, inc):
        lim = min(col + inc, nc)
        if total > TERMINAL_WIDTH:
            if col != 0:
                out.append("\n")
            n = lim - col
            head = f" Column {col + 1}" if n == 1 else f" Columns {col + 1} and {lim}" if n == 2 else \
                f" Columns {col + 1} through {lim}"
            out.append(head + ":\n\n")
        out.append("\n".join("".join("  " + _number(float(a[i, j]), fmt) for j in range(col, lim))
                             for i in range(nr)))
        if total > TERMINAL_WIDTH and lim < nc:
            out.append("\n")
    return "".join(out)


def disp_numeric(a, long=False):
    """What ``disp(a)`` prints for a real 2-D array (bool: logical), with its final newline."""
    prec = 16 if long else 5
    logical = a.dtype == bool
    a = np.atleast_2d(np.asarray(a, float))
    if a.ndim > 2:
        raise ValueError("N-d array")
    nr, nc = a.shape
    if nr == 0 or nc == 0:
        return "[](%dx%d)\n" % (nr, nc)
    if logical:                               # printed as uint8: integer format
        if a.size == 1:
            return "%d\n" % a[0, 0]
        return "".join("".join("  %d" % v for v in row) + "\n" for row in a)
    if a.size == 1:
        v = float(a[0, 0])
        return _number(v, _scalar_format(v, prec)) + "\n"
    return _matrix(a, _matrix_format(a, prec)) + "\n"


def disp_int(a):
    """What Octave's ``disp`` prints for a 2-D array of an integer class; None where the rows would be split into column blocks."""
    nr, nc = a.shape
    if nr == 0 or nc == 0:
        return "[](%dx%d)\n" % (nr, nc)
    if a.size == 1:
        return "%d\n" % a[0, 0]
    w = max(len("%d" % abs(v)) for v in a.ravel()) + int((a < 0).any())
    if nc * (w + 2) > TERMINAL_WIDTH:
        return None
    return "".join("".join("  %*d" % (w, v) for v in row) + "\n" for row in a)


def disp_cellstr(items, shape):
    """What ``disp(c)`` prints for a 2-D cell array of character row vectors."""
    nr, nc = shape
    if nr == 0 or nc == 0:
        return "{}(%dx%d)\n" % (nr, nc)
    lines = ["{"]
    for j in range(nc):
        for i in range(nr):
            lines.append(f"  [{i + 1},{j + 1}] = {items[j * nr + i]}")
    lines.append("}")
    return "\n".join(lines) + "\n"
