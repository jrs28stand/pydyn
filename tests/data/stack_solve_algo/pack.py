"""Packs the Octave logs of the shadow files in ``octave/`` (perfect_foresight_problem.m, linear_perfect_foresight_problem.m,
controlled_paths_substitute_stacked_jacobian.m) into ``fixtures.npz``: for every case the calls (argument, residuals, Jacobian triplets)
and the result of Dynare 7.2 under Octave 8.4.  ``python pack.py`` after running the mod files of ``octave/`` in the folders of the logs."""
import sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat
sys.path.insert(0, str(Path(__file__).parent))
from pflog import read_calls

LOGS = {"rbc_a0": "/tmp/ssa/fx/rbc_a0", "rbc_a1": "/tmp/ssa/fx/rbc_a1", "rbc_a2": "/tmp/ssa/fx/rbc_a2", "rbc_a3": "/tmp/ssa/fx/rbc_a3",
        "rbc_a4": "/tmp/ssa/fx/rbc_a4", "rbc_a9": "/tmp/ssa/fx/rbc_a9", "rbc_a12": "/tmp/ssa/fx/rbc_a12", "rbc_ssa0": "/tmp/ssa/fx/rbc_ssa0",
        "ramst": "/tmp/ssa/ramst/log"}
out = {}
for name, base in LOGS.items():
    calls = read_calls(base + ".bin")
    out[name + "__x"] = np.array([c[0] for c in calls])
    out[name + "__r"] = np.array([c[1] for c in calls])
    hasA = np.array([c[2] is not None for c in calls])
    out[name + "__hasA"] = hasA
    I, J, V, P = [], [], [], [0]
    for c in calls:
        if c[2] is not None and not isinstance(c[2], str):
            C = c[2].tocoo()
            I.append(C.row); J.append(C.col); V.append(C.data)
        P.append(P[-1] + (0 if c[2] is None else c[2].nnz))
    out[name + "__I"], out[name + "__J"], out[name + "__V"] = np.concatenate(I), np.concatenate(J), np.concatenate(V)
    out[name + "__P"] = np.array(P)
    out[name + "__N"] = np.array(calls[0][2].shape[0] if calls[0][2] is not None else 0)
    mat = loadmat(base + ".mat") if Path(base + ".mat").exists() else loadmat(str(Path(base).parent / "res.mat"))
    out[name + "__E"] = np.asarray(mat["E"], float)
    if "X" in mat:
        out[name + "__X"] = np.asarray(mat["X"], float)
# the controlled-paths substituted Jacobians of the ramst run
d = np.fromfile("/tmp/ssa/ramst/cplog.bin", dtype="<f8"); p = 0; I, J, V, P = [], [], [], [0]; N = 0
while p < len(d):
    N = int(d[p]); nnz = int(d[p + 1]); p += 2
    I.append(d[p:p + nnz].astype(int) - 1); J.append(d[p + nnz:p + 2 * nnz].astype(int) - 1); V.append(d[p + 2 * nnz:p + 3 * nnz]); p += 3 * nnz
    P.append(P[-1] + nnz)
out["ramst_cp__I"], out["ramst_cp__J"], out["ramst_cp__V"], out["ramst_cp__P"], out["ramst_cp__N"] = (
    np.concatenate(I), np.concatenate(J), np.concatenate(V), np.array(P), np.array(N))
# linear problem (sw, 8 periods): residual calls and the constant Jacobian (first call)
calls = read_calls("/tmp/ssa/fxsw/sw.bin")
A0 = next(c[2] for c in calls if c[2] is not None and not isinstance(c[2], str)).tocoo()
out["sw__x"], out["sw__r"] = np.array([c[0] for c in calls]), np.array([c[1] for c in calls])
out["sw__hasA"] = np.array([c[2] is not None for c in calls])
out["sw__I"], out["sw__J"], out["sw__V"], out["sw__N"] = A0.row, A0.col, A0.data, np.array(A0.shape[0])
out["sw__E"] = np.asarray(loadmat("/tmp/ssa/fxsw/sw.mat")["E"], float)
np.savez_compressed(Path(__file__).parent / "fixtures.npz", **out)
