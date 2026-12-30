"""All runs of run2.py: python summary2.py -> data/summary2.txt.  Reference of a model, filter and dataset: DIME seed 1 (its last half).
ESS: effective draws, smallest and median over parameters (one chain; DIME: pooled chains; SMC: not defined, particles are listed).
gap: largest |mean - reference mean| in reference standard deviations, and its median; sd: smallest and largest ratio of standard deviations."""
import glob
from pathlib import Path
import numpy as np
from nuts import ess
D = Path(__file__).resolve().parent / "data"


def pooled(q):
    E = []
    for j in range(q.shape[2]):
        y = q[:, :, j] - q[:, :, j].mean(); m = len(y); F = np.fft.rfft(y, 2 * m, axis=0)
        a = np.fft.irfft(F * F.conj(), axis=0)[:m].mean(1) / m; r = a / a[0]
        G = r[0:m - 1:2][:(m - 1) // 2] + r[1:m:2][:(m - 1) // 2]; k = np.argmax(G < 0) if (G < 0).any() else len(G)
        E.append(q.shape[0] * q.shape[1] / max(-1 + 2 * G[:max(k, 1)].sum(), 1))
    return np.array(E)


R = {}
for f in glob.glob(str(D / "*_*_[0-9]_*_[0-9].npz")):
    p = Path(f).stem.split("_")
    if len(p) == 5: R[tuple(p)] = np.load(f, allow_pickle=True)
order = ["dime", "rwmh", "rwmht", "imh", "imht", "slice", "rslice", "tarb", "hssmc", "dsmh"]
print(f"{'run':24s} {'ESS min':>7s} {'median':>6s} {'likelihoods':>11s} {'+before':>7s} {'ESSmin/1000':>11s} {'ESSmed/1000':>11s} {'gap max':>7s} {'median':>6s}  sd ratio     truth in")
for key in sorted(R, key=lambda k: (k[0], k[1], k[2], order.index(k[3]), k[4])):
    z, ref = R[key], R.get(key[:3] + ("dime", "1"))
    x = z["x"]
    E = pooled(z["chains"].astype(float)) if "chains" in z else np.full(x.shape[1], np.nan) if key[3] in ("hssmc", "dsmh") else np.array([ess(a) for a in x.T])
    n, pre = int(z["evals"]), int(z["pre"])
    lo, hi = np.quantile(x, [.025, .975], axis=0); t = z["truth"]
    g = np.abs(x.mean(0) - ref["x"].mean(0)) / ref["x"].std(0) if ref is not None else np.full(2, np.nan)
    s = x.std(0) / ref["x"].std(0) if ref is not None else np.full(2, np.nan)
    print(f"{'_'.join(key):24s} {E.min():7.0f} {np.median(E):6.0f} {n:11d} {pre:7d} {1000 * E.min() / n:11.2f} {1000 * np.median(E) / n:11.2f} {g.max():7.2f} {np.median(g):6.2f}  {s.min():.2f} - {s.max():.2f}  {int(((lo < t) & (t < hi)).sum())}/{len(t)}")
