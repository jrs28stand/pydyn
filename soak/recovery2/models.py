"""The three models of the second recovery study: model, observables, parameters and their transitions."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "recovery"))
from common import *          # noqa: E402,F403  (model, simulate, ee, en, ...)

HERE2 = Path(__file__).resolve().parent
FILES = dict(borrow=HERE2 / "borrow.mod", nkbase=HERE2 / "nkbase.mod", sw=HERE2 / "swzlb.mod")


def est(name, data=None, T=10, **kw):
    m = model(FILES[name])
    if data is None:
        data = np.zeros((T, len(m.varobs)))
    if name == "borrow" and kw.get("obc_filter") == "piecewise_kalman":      # its regimes can alternate, as in Dynare's bf.mod
        kw.setdefault("occbin", {"likelihood.periodic_solution": True})
    return OccbinEstimation(m, data={v: data[:, j] for j, v in enumerate(m.varobs)}, nobs=data.shape[0], first_obs=1, **kw)


def problem(e, th):
    tr, _Y, _H, Q, ob = ee.occbin_problem(e, np.asarray(th, float))
    return tr, Q, tr.obs_rows_of(e._obs_decl), ob.ys[e._obs_decl]
