"""Shared set-up of the filter studies (docs/OBC_RECOVERY.md): models, simulation, ensemble and particle likelihoods.

Run from the repository root with PYTHONPATH set to it.  Model files are preprocessed in $RECOVERY_SCRATCH."""
import json
import os
import shutil
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import pydyn
from pydyn import enkf as en
from pydyn import enkf_estimation as ee
from pydyn.obc_irf import build_engine
from pydyn.obc_pf import regime_particle_filter
from pydyn.occbin import Occbin
from pydyn.occbin_estimation import OccbinEstimation

warnings.simplefilter("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
REF = ROOT / "reference"
BF = Path(os.environ.get("DYNARE_SRC", "/home/claude/ref/dynare-7.2")) / "tests/estimation/slice/bf.mod"
SCRATCH = Path(os.environ.get("RECOVERY_SCRATCH", "/home/claude/obc/recovery_work")) / "m"
_models = {}


def model(src, **kw):
    """The preprocessed model (cached)."""
    src = Path(src)
    if src.name not in _models:
        d = SCRATCH / f"{src.stem}_{os.getpid()}"
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, d / src.name)
        _models[src.name] = pydyn.Model(pydyn.run_preprocessor(d / src.name, **kw))
        shutil.rmtree(d, ignore_errors=True)
    return _models[src.name]


# ------------------------------------------------------------------------------------------ NKM
def nkm_model():
    return model(REF / "occest_nkm.mod")


def nkm_truth():
    """The nine estimated parameters of occest_nkm.mod (the point of occest_nkm_lik.mat)."""
    X = np.atleast_2d(loadmat(REF / "occest_nkm_lik.mat", squeeze_me=True)["X"])
    X = X if X.shape[0] == 9 else X.T
    return X[:, 0].astype(float)


def nkm_est(data=None, **kw):
    """OccbinEstimation of NKM; ``data`` (T, 3) in levels."""
    m = nkm_model()
    if data is None:
        d = loadmat(REF / "occest_nkm_lik.mat", squeeze_me=True)["data"]
        data = np.atleast_2d(d.T).T
    return OccbinEstimation(m, data={v: data[:, j] for j, v in enumerate(m.varobs)}, nobs=data.shape[0], first_obs=1,
                            **kw)


def nkm_problem(e, th):
    """(transition, Sigma_e, rows of the observables, steady state of the observables) at the nine parameters ``th``."""
    tr, _Y, _H, Q, ob = ee.occbin_problem(e, np.asarray(th, float))
    return tr, Q, tr.obs_rows_of(e._obs_decl), ob.ys[e._obs_decl]


def simulate(tr, rows, Q, seed, T, burn=100):
    """(observables (p, T) in deviations, binding (T,), generator for the measurement errors)."""
    rng = np.random.default_rng(seed)
    L = en.sym_root(Q)
    X = tr.initial(en.Draws(en.settings(dict(members=20, draws="random", moment_matching=False, seed=seed), "")))[:, :1]
    Y, B, t = [], [], 0
    while t < burn + T:
        Xn, f = tr.step(X, L @ rng.standard_normal((L.shape[0], 1)))
        if f is not None and f.any():
            continue                                       # no solution for this draw: draw again
        X, t = Xn, t + 1
        if t > burn:
            Y.append(X[rows, 0].copy())
            B.append(bool(tr.binding[0, 0]))
    return np.array(Y).T, np.array(B), rng


# ------------------------------------------------------------------------------------------ likelihoods on a transition
def ll_enkf(tr, rows, Y, R, Q, **opts):
    o = en.settings(opts, "")
    return en.enkf_filter(tr, Y, R, Q, o, obs_rows=rows).log_likelihood


#: (largest weight without a guide, smallest effective share) of every particle likelihood computed
GUIDE = []


def ll_pf(tr, rows, Y, R, Q, particles, seed):
    r = regime_particle_filter(tr, Y, R, Q, particles, seed, obs_rows=rows)
    GUIDE.append((float(r.unguided.max()), float(r.ess.min() / particles)))
    worst = max(r.failed_periods, key=lambda a: a[1], default=(0, 0))[1]
    if worst > 0.05 * particles:
        raise RuntimeError(f"particle filter: {worst} draws without a solution in one period")
    return r.log_likelihood


class Store:
    """Append-only JSON lines; ``done(key)`` makes a driver resumable."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue                              # a line cut short by a restart
                self.rows[r["key"]] = r

    def done(self, key):
        return key in self.rows

    def add(self, key, **rec):
        rec = dict(key=key, **rec)
        self.rows[key] = rec
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
