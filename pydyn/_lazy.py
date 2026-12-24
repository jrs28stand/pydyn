# This file is part of pydyn.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
# GNU General Public License (file LICENSE) for details.
"""Modules imported on first attribute access (``scipy.stats`` alone takes ~0.3 s to import and most
runs never use it)."""
from __future__ import annotations

import importlib


class LazyModule:
    def __init__(self, name: str):
        self._name = name

    def __getattr__(self, attr):
        mod = importlib.import_module(self._name)
        return getattr(mod, attr)

    def __repr__(self):
        return f"<lazy module {self._name!r}>"


stats = LazyModule("scipy.stats")
optimize = LazyModule("scipy.optimize")      # 0.2-0.3 s; only numerical steady states and some optimisers need it
