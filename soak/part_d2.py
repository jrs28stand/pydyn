"""Part D of the December 2026 re-run (SOAK_TAG=dec): HigherOrderNews at order 2 without cubature and with cubature at the defaults
(full average, level 11, the split failure rule) on nk, NKM (occest_nkm), zlb2, a constructed approximate model (soak/approx), bf and the
Smets-Wouters model (reference/obc_sw_zlb.mod), across parameter draws and shock scales.  Records raise decisions (scope, period, counts by
class), dropped shares, and anything unexpected."""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np

from pydyn.obc_ho import CubatureFailure, HigherOrderNews

sys.path.insert(0, str(Path(__file__).resolve().parent / "approx"))
from lib import Alarm, alarm, count, load_model, note_time, perturb_params, rng_for  # noqa: E402
from part_cd import check_failure_payload, classify, report_exc  # noqa: E402

MODELS = ["nk", "nkm_est", "zlb2", "approx", "bf", "sw"]
CFGS = [("order2", dict(cubature=False)), ("cub_default", dict(cubature=True))]
BASE = {"bf": 0.5, "sw": 0.2}
T_ALARM = 300


_CACHE = {}


def load(name):
    """The models of part D, preprocessed with output=second (bf needs it for order 2)."""
    if name in _CACHE:
        return _CACHE[name]
    import shutil
    import tempfile
    import pydyn
    import lib
    d = Path(tempfile.mkdtemp(prefix="soak2_"))
    if name == "approx":
        import gen
        p = d / "zlbm_1e_2.mod"
        p.write_text(gen.FAMILIES["zlbm"](1e-2))
    elif name == "sw_cp":
        raise ValueError("not used")
    else:
        src = lib.SRC[name]
        for f in src.parent.iterdir():
            if f.is_file() and f.suffix in (".mod", ".inc", ".mat", ".m", ".csv"):
                shutil.copy(f, d)
        p = d / src.name
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _CACHE[name] = pydyn.Model(pydyn.run_preprocessor(p, extra_args=("output=second",)))
    return _CACHE[name]


def check(r, ob, anom, where, cls):
    """check_ho_result of part_cd, except that the wedge sign is tested for the LCP class only (regime wedges are signed)."""
    ys = ob.ys
    for k in ("with_bound", "without_bound"):
        P = r[k]
        if not np.all(np.isfinite(P)):
            anom("nonfinite_path", **where, field=k)
        elif np.abs(P - ys).max() > 1e6 * max(1.0, np.abs(ys).max()):
            anom("absurd_path", **where, field=k, maxabs=float(np.abs(P - ys).max()))
    W = r["wedges"]
    if not np.all(np.isfinite(W)) or (cls == "HigherOrderNews" and W.size and W.min() < -1e-8 * max(1.0, np.abs(W).max())):
        anom("wedge_negative_or_nonfinite", **where, cls=cls)
    if r["dropped"].any() and not (r["dropped_a"] + r["dropped_b"] + r["dropped_c"] == r["dropped"]).all():
        anom("dropped_classes_do_not_add_up", **where)


def task_D(i, st, anom):
    rng = rng_for("D", i)
    name = MODELS[i % len(MODELS)]
    cname, copt = CFGS[(i // len(MODELS)) % len(CFGS)]
    m = load(name)
    pscale = float(rng.choice([0.0, 0.0, 0.02, 0.1]))
    params = perturb_params(m, rng, pscale)
    sscale = float(np.exp(rng.uniform(np.log(0.5), np.log(4.0)))) * BASE.get(name, 1.0)
    npd = int(rng.choice([12, 20, 30]))
    sd = np.sqrt(np.maximum(np.diag(np.array(m.Sigma_e, float)), 0.0))
    S = rng.standard_normal((npd, m.n_exo)) * sd * sscale
    where = dict(task=i, model=name, cfg=cname, pscale=pscale, shock_scale=round(sscale, 4), params=params.tolist(), periods=npd,
                 rep=f"soak/run.py D --replay {i}  (SOAK_TAG=dec)")
    rec = dict(i=i, kind="ho", model=name, cfg=cname, pscale=pscale, sscale=round(sscale, 3), periods=npd)
    t0 = time.time()
    try:
        with alarm(T_ALARM):
            with warnings.catch_warnings(record=True) as W:
                warnings.simplefilter("always")
                h = HigherOrderNews(m, params=params, order=2, **copt)          # formulation 'auto', everything else at the defaults
                rec["cls"] = type(h).__name__
                t1 = time.time()
                try:
                    r = h.simulate(S)
                finally:
                    rec["t_sim"] = round(time.time() - t1, 2)
            for w in W:
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        rel, da, db, dc = (int(r[k].sum()) for k in ("relevant", "dropped_a", "dropped_b", "dropped_c"))
        per = (r["dropped_b"] + r["dropped_c"]) / np.maximum(r["relevant"], 1)
        rec.update(ok=True, nbind=int((r["wedges"].max(axis=1) > 1e-10).sum()), relevant=rel, da=da, db=db, dc=dc,
                   share_bc=round((db + dc) / max(rel, 1), 5), max_period_share=round(float(per.max()), 5), stats=dict(h.stats))
        check(r, h.ob, anom, where, rec["cls"])
        note_time(st, f"D2|{name}|{cname}", rec["t_sim"] / npd)
        count(st, f"D2|{name}|{cname}|ok")
        if db + dc:
            count(st, f"D2|{name}|{cname}|runs_with_drops")
        count(st, f"D2|{name}|{cname}|relevant", rel)
        count(st, f"D2|{name}|{cname}|dropped_bc", db + dc)
    except Alarm:
        anom("timeout", **where, seconds=T_ALARM)
        rec["timeout"] = True
        count(st, f"D2|{name}|{cname}|timeout")
    except Exception as exc:                                   # noqa: BLE001
        ex = classify(exc)
        key = report_exc(anom, ex, where)
        rec["err"] = key
        count(st, f"D2|{name}|{cname}|{key}")
        if isinstance(exc, CubatureFailure):
            if getattr(exc, "scope", "period") == "run":
                # whole-run failures count points over all periods so far (n_relevant > n_points by design): check what applies
                if sum(exc.counts.values()) != exc.n_failed or not exc.advice or exc.n_failed <= 0:
                    anom("cubature_run_failure_payload_inconsistent", **where, counts=exc.counts, n_failed=exc.n_failed)
            else:
                check_failure_payload(exc, anom, where)
            rec["fail"] = dict(period=getattr(exc, "period", None), scope=getattr(exc, "scope", None), n_failed=exc.n_failed,
                               relevant=exc.n_relevant, counts=exc.counts, status=getattr(exc, "status", None))
            count(st, f"D2|{name}|{cname}|raise_scope_{getattr(exc, 'scope', None)}")
    rec["t"] = round(time.time() - t0, 2)
    return rec
