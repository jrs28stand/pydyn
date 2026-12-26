"""The three models of the second recovery study: model, observables, parameters, truth, datasets."""
import json
import time
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "recovery"))
from common import *          # noqa: E402,F403  (model, simulate, ee, en, ...)

HERE2 = Path(__file__).resolve().parent
DATA = HERE2 / "data"
FILES = dict(borrow=HERE2 / "borrow.mod", nkbase=HERE2 / "nkbase.mod", sw=HERE2 / "swzlb.mod")
#: diagnostic variants (levels observed): not part of the study
LEVELS = dict(swlev=HERE2 / "swzlb_levels.mod", nklev=HERE2 / "nkbase_levels.mod")
T = 150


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


def enkf_est(name, order=2):
    return est(name, obc_filter="enkf", obc_method="news", obc_order=order)


def truth(e):
    """The values in the model file of the estimated parameters of ``e``."""
    m = e.model
    return np.array([m.params[m.param_names.index(n)] if n in m.param_names
                     else m.Sigma_e[(m.exo_names.index(n.split()[-1]),) * 2] ** .5 for n in e.names], float)


def path(tr, rows, Q, seed, T, burn=100):
    """As common.simulate, but also counts the draws without a solution: (Y (p, T), binding (T,), draws redrawn, draws)."""
    rng = np.random.default_rng(seed)
    L = en.sym_root(Q)
    X = tr.initial(en.Draws(en.settings(dict(members=20, draws="random", moment_matching=False, seed=seed), "")))[:, :1]
    Y, B, t, bad, n = [], [], 0, 0, 0
    while t < burn + T:
        Xn, f = tr.step(X, L @ rng.standard_normal((L.shape[0], 1)))
        n += 1
        if f is not None and f.any():
            bad += 1
            if bad > 0.2 * (burn + T):
                raise RuntimeError("too many draws without a solution")
            continue
        X, t = Xn, t + 1
        if t > burn:
            Y.append(X[rows, 0].copy())
            B.append(bool(tr.binding[0, 0]))
    return np.array(Y).T, np.array(B), bad, n


def design(name):
    """Population facts of the model at the truth (order 2, with the bound), from 20,000 periods, kept in data/design.json:
    variance of each observable (the measurement error is a share of it), share of periods at the bound, draws redrawn."""
    f = DATA / f"design_{name}.json"
    if not f.exists():
        DATA.mkdir(exist_ok=True)
        e = enkf_est(name)
        th = truth(e)
        tr, Q, rows, ys = problem(e, th)
        Y, B, bad, n = path(tr, rows, Q, 999, 20000)
        f.write_text(json.dumps(dict(var=Y.var(axis=1).tolist(), ys=ys.tolist(), binding=float(B.mean()), redrawn=bad,
                                     draws=n, obs=list(e.model.varobs), names=list(e.names), truth=th.tolist()), indent=1))
    return json.loads(f.read_text())


def dataset(name, k):
    """Dataset k: (levels without measurement error (T, p), binding (T,), standard normals for the errors (T, p)).
    Kept in data/{name}_{k}.csv, so that the Julia port reads the same numbers: columns observables, binding, normals."""
    f = DATA / f"{name}_{k}.csv"
    if not f.exists():
        d = design(name)
        e = enkf_est(name)
        tr, Q, rows, ys = problem(e, truth(e))
        Y, B, bad, n = path(tr, rows, Q, 1000 + k, T)
        Z = np.random.default_rng([7, k]).standard_normal((T, len(rows)))
        np.savetxt(f, np.column_stack([Y.T + ys, B.astype(float), Z]), delimiter=",", fmt="%.17g",
                   header=",".join(d["obs"] + ["binding"] + ["z_" + v for v in d["obs"]]), comments="")
    a = np.loadtxt(f, delimiter=",", skiprows=1)
    p = (a.shape[1] - 1) // 2
    return a[:, :p], a[:, p].astype(bool), a[:, p + 1:]


def observed(name, k, share):
    """Data with measurement error of ``share`` of each observable's variance: (levels (T, p), error variances (p,))."""
    Y, _B, Z = dataset(name, k)
    var = share * np.array(design(name)["var"])
    return Y + np.sqrt(var) * Z, var


# ------------------------------------------------------------------------------------------ parameters of the fits
#: parameters in (0, 0.999): estimated in logits; policy responses to inflation above 1; everything else in logs
UNIT = {"RHO", "RHOM", "h", "thetap", "thetaw", "chi", "gammmaR", "rhod", "rhophi", "chabb", "cprobw", "cprobp", "cindw",
        "cindp", "czcap", "crr", "crhoa", "crhob", "crhog", "crhoqs"}
ABOVE1 = {"gammmaPI", "crpi"}
TOP = 0.999
#: parameters held at the truth (weakly identified: identify.py)
FIXED = dict(borrow=(), nkbase=("sigma_mu",), sw=("csigl",))          # weakly identified (identify.py): held at the truth
#: not identified when the bound is ignored: GAMMAC only moves the point at which borrow's limit stops binding
FIXED_A = dict(borrow=("GAMMAC",), nkbase=(), sw=())


def to_x(nm, th):
    out = np.empty(len(nm))
    for i, (n, t) in enumerate(zip(nm, th)):
        out[i] = np.log(t / (TOP - t)) if n in UNIT else np.log(t - 1) if n in ABOVE1 else np.log(t)
    return out


def to_th(nm, x):
    """(theta, d theta / dx)."""
    x = np.clip(x, -14, 10)
    th, dth = np.empty(len(nm)), np.empty(len(nm))
    for i, (n, v) in enumerate(zip(nm, x)):
        if n in UNIT:
            s = 1 / (1 + np.exp(-v))
            th[i], dth[i] = TOP * s, TOP * s * (1 - s)
        else:
            e = np.exp(v)
            th[i], dth[i] = (1 + e if n in ABOVE1 else e), e
    return th, dth


def _commit():
    import subprocess
    import pydyn
    r = subprocess.run(["git", "-C", str(Path(pydyn.__file__).resolve().parents[1]), "log", "-1", "--format=%h", "--", "pydyn"],
                       capture_output=True, text=True)
    return r.stdout.strip() or "?"


PYDYN = _commit()          # recorded with every result
