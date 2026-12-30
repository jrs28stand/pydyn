"""Effective draws per 1,000 likelihoods and per minute, and coverage, of the runs in data/."""
import glob
from models import *
from nuts import ess
th = np.array(design("borrow")["truth"])
D = HERE2.parent / "samplers/data"
print("run, ESS min and median over parameters, likelihoods, seconds, ESS min per 1000 likelihoods; truth inside of 7")
for f in sorted(glob.glob(str(D / "*_1.npz"))):
    z = np.load(f); x = z["x"]; n = Path(f).stem
    c = f[:-4] + "_chains.npz"
    if "hssmc" in n: E = np.array([np.nan])
    elif os.path.exists(c):                              # ensemble: autocovariance of the pooled chains around the common mean
        q = np.load(c)["chains"].astype(float); q = q[len(q) // 2:]
        E = []
        for j in range(7):
            y = q[:, :, j] - q[:, :, j].mean(); m = len(y); F = np.fft.rfft(y, 2 * m, axis=0)
            a = (np.fft.irfft(F * F.conj(), axis=0)[:m]).mean(1) / m; r = a / a[0]
            G = r[0:m - 1:2][:(m - 1) // 2] + r[1:m:2][:(m - 1) // 2]; k = np.argmax(G < 0) if (G < 0).any() else len(G)
            E.append(q.shape[0] * q.shape[1] / max(-1 + 2 * G[:max(k, 1)].sum(), 1))
        E = np.array(E)
    else: E = np.array([ess(a) for a in x.T])
    lo, hi = np.quantile(x, [.025, .975], axis=0)
    print(f"{n:18s} {E.min():6.0f} {np.median(E):6.0f} {int(z['evals']):7d} {float(z['time']):6.0f} {1000 * E.min() / int(z['evals']):6.2f}  {int(((lo < th) & (th < hi)).sum())}")
