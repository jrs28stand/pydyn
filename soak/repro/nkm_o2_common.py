"""Shared helpers for the NKM order-2 horizon repro scripts: regenerate the December soak part D draws for a task index."""
import sys, warnings
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "soak"))
import os
os.environ.setdefault("SOAK_TAG", "dec")
import lib
from lib import perturb_params, rng_for
import part_d2
from part_d2 import MODELS, CFGS, BASE


def draw(i):
    """(model, params, S, info) exactly as part_d2.task_D builds them."""
    rng = rng_for("D", i)
    name = MODELS[i % len(MODELS)]
    cname, copt = CFGS[(i // len(MODELS)) % len(CFGS)]
    m = part_d2.load(name)
    pscale = float(rng.choice([0.0, 0.0, 0.02, 0.1]))
    params = perturb_params(m, rng, pscale, net_rates=False)
    sscale = float(np.exp(rng.uniform(np.log(0.5), np.log(4.0)))) * BASE.get(name, 1.0)
    npd = int(rng.choice([12, 20, 30]))
    sd = np.sqrt(np.maximum(np.diag(np.array(m.Sigma_e, float)), 0.0))
    S = rng.standard_normal((npd, m.n_exo)) * sd * sscale
    return m, params, S, dict(i=i, name=name, cfg=cname, copt=copt, pscale=pscale, sscale=sscale, periods=npd)
