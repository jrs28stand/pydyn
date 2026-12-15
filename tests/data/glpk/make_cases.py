"""Phase-1 LPs of qp.m (minimise sum of slacks, Ain x + s >= bin): box rows with one-sided and two-sided bounds, and general rows."""
import numpy as np
from scipy.io import savemat
r = np.random.default_rng(21)
cases = []
for k in range(120):                                     # box rows: each coordinate has none, one or both bounds
    n = int(r.integers(1, 7))
    rows, rhs = [], []
    for j in range(n):
        kind = r.integers(0, 4)
        lo, hi = np.sort(r.standard_normal(2) * 3)
        if kind in (1, 3):
            e = np.zeros(n); e[j] = 1; rows.append(e); rhs.append(lo)
        if kind in (2, 3):
            e = np.zeros(n); e[j] = -1; rows.append(e); rhs.append(-hi)
    if not rows:
        continue
    cases.append((np.array(rows), np.array(rhs)))
for k in range(120):                                     # general rows
    n = int(r.integers(2, 7)); m = int(r.integers(2, 9))
    Ain = np.round(r.standard_normal((m, n)), 2)
    if k % 3 == 0:
        Ain[r.random((m, n)) < 0.4] = 0
        Ain[np.all(Ain == 0, axis=1), 0] = 1
    cases.append((Ain, np.round(r.standard_normal(m) * 2, 2)))
out = {"ncases": len(cases)}
for i, (A, b) in enumerate(cases):
    out[f"A{i + 1}"] = A; out[f"b{i + 1}"] = b.reshape(-1, 1)
savemat("cases.mat", out)
