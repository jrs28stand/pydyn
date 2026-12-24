"""The particle filter's guide: a diagnostic copy of pydyn.obc_pf (the package is not changed).

``load(fix)`` returns a copy of the module that records, for every period, the share of particles for which the search found
NO guide on either side of the bound (their shocks are then drawn from the shock distribution alone).  With ``fix=True`` a
starting point that has no model solution is pulled back towards zero shocks (the proposed remedy)."""
import types

import numpy as np

import pydyn.obc_pf as pf

FIX = """        E0 = ev(np.arange(R), z0)
        bad = np.flatnonzero(~np.isfinite(E0[0]))
        for frac in (0.5, 0.25, 0.0):
            if not bad.size:
                break
            zt = z0[:, bad] * frac
            Et = ev(bad, zt)
            fin = np.isfinite(Et[0])
            _put(z0, E0, bad[fin], zt[:, fin], Et, fin)
            bad = bad[~fin]
"""


def load(fix=False, name="obc_pf_copy"):
    """pydyn now contains the remedy (commit 2a5e637), so the copy is the package as it is, with the record added.  The
    "default" figures in guide_theta4.jsonl and the failures in guide_scan.jsonl were measured BEFORE that commit and cannot
    be reproduced with this module."""
    src = open(pf.__file__).read()
    a = "            none = ~np.isfinite(lev)\n"
    assert a in src
    src = src.replace(a, a + "            UNGUIDED.append((t + 1, float(np.exp(lW)[none].sum()), float(none.mean())))\n")
    if fix:
        a = "        E0 = ev(np.arange(R), z0)\n"
        assert a in src
        src = src.replace(a, FIX)
    mod = types.ModuleType("pydyn." + name)
    mod.__package__ = "pydyn"
    mod.__dict__["UNGUIDED"] = []
    import sys
    sys.modules[mod.__name__] = mod
    exec(compile(src, mod.__name__, "exec"), mod.__dict__)
    return mod
