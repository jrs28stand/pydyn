"""Summary of the chain of mcmc.py: acceptance, effective sample size (Geyer's initial monotone sequence), posterior
against the truth and the maximum likelihood fit.  Writes mcmc_summary.csv."""
import csv
import json

import numpy as np

from common import HERE, Store
from design import truth
from fit import K

BURN = 500


def ess(x):
    x = x - x.mean()
    n = x.size
    f = np.fft.rfft(x, 2 * n)
    r = np.fft.irfft(f * np.conj(f))[:n] / (x @ x)
    tau, last = -1.0, np.inf
    for k in range(0, n - 1, 2):
        g = r[k] + r[k + 1]
        if g <= 0:
            break
        last = min(last, g)
        tau += 2 * last
    return n / tau


d = np.loadtxt(HERE / "mcmc_high_1.csv", delimiter=",", skiprows=1)
ml = Store(HERE / "fits.jsonl").rows["high|1|d|base"]
x, th = d[BURN:, 1:5], truth("high")[K]
print(f"draws {len(d)}, burn-in {BURN}, acceptance {d[:, 6].mean():.3f}, seconds per draw {np.median(d[:, 7]):.1f}")
rows = [["parameter", "truth", "ml", "mean", "sd", "q2.5", "q97.5", "ess", "mean_first_half", "mean_second_half"]]
for j, name in enumerate(["phipi", "rhos", "sigs", "sigi"]):
    c = x[:, j]
    h = len(c) // 2
    rows.append([name] + [f"{v:.5g}" for v in (th[j], ml["estimate"][j], c.mean(), c.std(), *np.quantile(c, [.025, .975]),
                                              ess(c), c[:h].mean(), c[h:].mean())])
    print(rows[-1])
with open(HERE / "mcmc_summary.csv", "w") as f:
    csv.writer(f).writerows(rows)
