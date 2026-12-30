# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Dynare's semi-structural tools, an optional part of pydyn (docs/SEMI_STRUCTURAL.md): ``dyn_ols``, ``sur``,
``pooled_ols``, ``pooled_fgls``, ``olsgibbs``, ``surgibbs``, ``cherrypick``, ``aggregate``, ``evaluate``
(``equation.evaluate``) and ``plot_contributions``.

Nothing here is imported by ``import pydyn`` or by a run that does not call one of these functions.  Each function takes
first the workspace that ``pydyn.dynare()`` returns::

    import pydyn
    from pydyn import semistructural as ss
    r = pydyn.dynare("model.mod")                    # M_, options_, oo_ and the model's JSON
    ds = ss.dseries("data.csv", workspace=r)
    ds = ss.dyn_ols(r, ds, eqtags=["eq1"])
    r.oo_["ols"]["eq1"]["beta"]
"""
from __future__ import annotations

from pathlib import Path

from ..dates import Date
from ..dseries import DSeries
from .cherry import aggregate, cherrypick
from .contributions import plot_contributions
from .equation import evaluate
from .gibbs import olsgibbs, surgibbs
from .ols import dyn_ols, pooled_fgls, pooled_ols, sur
from .parse import DynareWarning

__all__ = ["Date", "DSeries", "DynareWarning", "dseries", "dates", "dyn_ols", "sur", "pooled_ols", "pooled_fgls",
           "olsgibbs", "surgibbs", "cherrypick", "aggregate", "evaluate", "plot_contributions"]


def dates(first, last=None):
    """The dates from ``first`` to ``last`` (``'2000Q1'``; a list, as the ``ds_range`` arguments take)."""
    a = Date.parse(first) if isinstance(first, str) else first
    if last is None:
        return [a]
    b = Date.parse(last) if isinstance(last, str) else last
    return [a + k for k in range((b - a) + 1)]


def dseries(data, first_date=None, names=None, workspace=None):
    """A series: ``dseries(array, '2000Q1', ['y', 'x'])`` or ``dseries('data.csv')`` (also ``.mat`` / ``.m``; the path of a
    ``.csv`` file is read as given, or from the folder of the workspace's .mod file)."""
    import numpy as np
    if isinstance(data, (str, Path)):
        p = Path(data)
        if workspace is not None and not p.is_absolute() and not p.exists():
            p = workspace.model.json_dir.parents[2] / p
        if p.suffix == ".csv":
            from .csvfile import read_csv
            return read_csv(p, Date.parse(first_date) if isinstance(first_date, str) else first_date)
        if workspace is None:
            raise ValueError("dseries: pass workspace= to read a .mat or .m file")
        return workspace.dseries_read(str(data), first_date)
    d = np.asarray(data, float)
    if d.ndim == 1:
        d = d.reshape(-1, 1)
    names = list(names) if names is not None else [f"Variable_{i + 1}" for i in range(d.shape[1])]
    return DSeries(d, names, first_date if first_date is not None else Date(1, 1))
