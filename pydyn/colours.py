# This file is part of pydyn.
#
# :func:`distinguishable_colors` follows matlab/utilities/graphics/distinguishable_colors.m of Dynare 7.2 (Copyright (C) 2010-2011
# Timothy E. Holy; GPL-3.0-or-later), modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Colour lists of figures that need one colour per variable or shock."""
from __future__ import annotations

import numpy as np


def _lab(rgb):
    """sRGB (rows in [0, 1]) to CIE L*a*b* (D65)."""
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]]) / [0.95047, 1.0, 1.08883]
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.column_stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])])


def distinguishable_colors(n, taken=()):
    """``n`` RGB triples, each as far (in L*a*b*) as possible from white, from the colours ``taken`` and from those before it."""
    x = np.linspace(0, 1, 30)
    rgb = np.array(np.meshgrid(x, x, x, indexing="ij")).reshape(3, -1, order="F").T
    lab = _lab(rgb)
    nearest = np.full(len(rgb), np.inf)
    for c in _lab(np.array([(1.0, 1.0, 1.0), *taken])):
        nearest = np.minimum(nearest, np.sum((lab - c) ** 2, axis=1))
    out = []
    for _ in range(n):
        i = int(np.argmax(nearest))
        out.append(tuple(float(v) for v in rgb[i]))
        nearest = np.minimum(nearest, np.sum((lab - lab[i]) ** 2, axis=1))
    return out


def series_colours(n, first):
    """``n`` distinct colours that start with the list ``first``."""
    return list(first[:n]) + distinguishable_colors(max(n - len(first), 0), first)
