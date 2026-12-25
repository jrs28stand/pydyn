"""Makes nk_term_premium_irfs.csv, the illustrative "empirical" responses of nk_term_premium.mod: the model's own responses at other
parameter values, plus smooth noise.  They are not estimates from actual data.

    python make_irfs.py
"""
import re
import tempfile
from pathlib import Path

import numpy as np

import pydyn

here = Path(__file__).resolve().parent
truth = dict(h=0.75, sigma=0.8, kappa=0.05, rho_i=0.85, phi_pi=1.7, omega=0.8, rho_tp=0.85)
text = (here / "nk_term_premium.mod").read_text()
text = text[:text.index("varobs")] + "stoch_simul(order=1, irf=16, nograph, noprint);\n"
for name, value in truth.items():
    text = re.sub(rf"^{name}\s*=.*?;", f"{name} = {value};", text, flags=re.M)
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "truth.mod"
    f.write_text(text)
    irfs = pydyn.dynare(str(f)).oo_["irfs"]

rng = np.random.default_rng(12345)
t = np.arange(16)
names = ["y", "pi_ann", "i_ann", "rl_ann"]
resp, se = [], []
for shock in ("eps_i", "eps_tp"):
    for v in names:
        r = np.ravel(np.asarray(irfs[f"{v}_{shock}"], float))
        s = 0.25 * np.abs(r).max() * (0.5 + 0.5 * np.minimum(t / 6, 1)) + 0.002
        # noise that is correlated over the horizons, as in estimated responses
        e = np.zeros(16)
        for k in t[1:]:
            e[k] = 0.85 * e[k - 1] + np.sqrt(1 - 0.85**2) * rng.standard_normal()
        resp.append(r + 0.5 * s * e)
        se.append(s)
head = ["quarter"] + [f"{p}{v}_{s}" for p in ("", "se_") for s in ("eps_i", "eps_tp") for v in names]
table = np.column_stack([t + 1, *resp, *se])
np.savetxt(here / "nk_term_premium_irfs.csv", table, delimiter=",", header=",".join(head), comments="", fmt=["%d"] + ["%.6f"] * 16)
