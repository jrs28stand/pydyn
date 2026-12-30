# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Models with heterogeneous agents (HANK): Dynare 7.2's ``matlab/+heterogeneity`` and ``mex/sources/heterogeneity``.

An optional part of pydyn: imported when a .mod file with ``heterogeneity_dimension`` runs one of its commands (docs/HETEROGENEITY.md).
From Python: the methods ``heterogeneity_load_steady_state``, ``heterogeneity_compute_steady_state``, ``heterogeneity_solve`` and
``heterogeneity_simulate`` of the result of :func:`pydyn.dynare`, and the helpers below."""
from __future__ import annotations

from .kernels import bracket, rouwenhorst

__all__ = ["bracket", "rouwenhorst"]
