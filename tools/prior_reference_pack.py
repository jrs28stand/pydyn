"""Packs the files Dynare 7.2 (Octave 8.4) wrote for reference/prior/<case>.mod into reference/prior/octave_<case>.npz.

usage: python tools/prior_reference_pack.py <octave working folder> <case> [<oct_result.mat>]

Keys: def/<field> (definition.mat), draws/params (npar x draws), draws/info, draws/ghx0, draws/ghu0, draws/ys0, endo/<variable> (the
FirstOrderMoments, SecondOrderMoments file; ImpulseResponseFunctions as endo/irf/<shock>), mom/<path> (oo_.PriorTheoreticalMoments
leaves, with the third argument).  The recordings of randg and rande (replay_<case>.txt) are copied next to it by hand."""
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def leaves(s, path, out):
    if hasattr(s, "_fieldnames"):
        for f in s._fieldnames:
            leaves(getattr(s, f), f"{path}/{f}", out)
    elif isinstance(s, np.ndarray) and s.dtype == object:
        for i, x in enumerate(s.ravel(order="F")):
            leaves(x, f"{path}/{i}", out)
    else:
        try:
            out[path] = np.asarray(s, float)
        except (TypeError, ValueError):
            pass


def main(wd, case, octres=None):
    wd = Path(wd)
    base = wd / case / "prior"
    out = {}
    d = loadmat(base / "definition.mat", squeeze_me=True, struct_as_record=False)["bayestopt_"]
    for f in d._fieldnames:
        if f != "name":
            out[f"def/{f}"] = np.asarray(getattr(d, f), float)
    pd = loadmat(base / "draws" / "prior_draws1.mat", squeeze_me=False, struct_as_record=True)["pdraws"]
    out["draws/params"] = np.array([pd[i, 0].ravel() for i in range(pd.shape[0])]).T
    out["draws/info"] = np.array([float(pd[i, 1][0, 0]) for i in range(pd.shape[0])])
    for k in ("ghx", "ghu", "ys"):
        out[f"draws/{k}0"] = np.asarray(pd[0, 2][k][0, 0], float)
    e = loadmat(base / f"{case}_endogenous_variables_prior_draws.mat", squeeze_me=True, struct_as_record=False)
    for k, v in e.items():
        if k.startswith("__"):
            continue
        if hasattr(v, "_fieldnames"):
            for f in v._fieldnames:
                out[f"endo/irf/{f}"] = np.asarray(getattr(v, f), float)
        else:
            out[f"endo/{k}"] = np.asarray(v, float)
    if octres:
        oo = loadmat(octres, squeeze_me=True, struct_as_record=False)["oo_"]
        if hasattr(oo, "PriorTheoreticalMoments"):
            tmp = {}
            leaves(oo.PriorTheoreticalMoments, "", tmp)
            for k, v in tmp.items():
                out["mom" + k] = v
    dest = Path(__file__).resolve().parent.parent / "reference" / "prior" / f"octave_{case}.npz"
    np.savez_compressed(dest, **out)
    print(dest, dest.stat().st_size, "bytes,", len(out), "arrays")


if __name__ == "__main__":
    main(*sys.argv[1:4])
