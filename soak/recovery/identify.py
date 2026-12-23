"""Identification check for study 2: (1) outer-product information of all nine parameters of NKM from a long sample,
ensemble filter at order 2 with the bound (smooth with lcp); (2) likelihood profiles of the four chosen parameters on a long
sample with the particle filter.  identify.py info | profile"""
import sys
from common import *
from design import SIGS_FACTOR, truth, me_cov, NAMES9, FREE

e = nkm_est(obc_filter="enkf", obc_method="news", obc_order=2, obc_formulation="lcp")


def data(design, T, seed=4242):
    th = truth(design)
    tr, Q, rows, ys = nkm_problem(e, th)
    Y, B, rng = simulate(tr, rows, Q, seed, T)
    R = me_cov(design)
    return Y + np.sqrt(np.diag(R))[:, None] * rng.standard_normal(Y.shape), B, R


if sys.argv[1] == "info":
    T = 1500
    for design in ("low", "high"):
        th = truth(design)
        Y, B, R = data(design, T)

        def per(q):
            tr, Q, rows, ys = nkm_problem(e, q)
            return -en.enkf_filter(tr, Y, R, Q, en.settings(dict(members=400), ""), obs_rows=rows).lik
        S = np.zeros((9, T))
        for i in range(9):
            d = np.zeros(9)
            d[i] = 1e-3 * th[i]
            S[i] = (per(th + d) - per(th - d)) / (2e-3)           # score per unit of relative change
        I = S @ S.T * (120 / T)
        V = np.linalg.pinv(I)
        sd = np.sqrt(np.diag(V))
        C = V / np.outer(sd, sd)
        print(design, "binding %.3f" % B.mean())
        print("  relative se at T=120, all nine free:  ", dict(zip(NAMES9, sd.round(3).tolist())))
        print("  relative se, this one alone:          ", dict(zip(NAMES9, (1 / np.sqrt(np.diag(I))).round(3).tolist())))
        for sel in (("phipi", "rhos", "sigs", "sigi"), ("phipi", "h", "rhos", "sigs"), ("h", "rhos", "sigs", "sigi"),
                    ("phipi", "rhos", "sigz", "sigs")):
            k = [NAMES9.index(n) for n in sel]
            v = np.linalg.inv(I[np.ix_(k, k)])
            s = np.sqrt(np.diag(v))
            print("  ", sel, "se", s.round(3).tolist(), "largest |corr|", round(float(np.abs(v / np.outer(s, s) - np.eye(4)).max()), 2),
                  flush=True)
else:
    T = 600
    store = Store(HERE / "profiles.jsonl")
    ep = e
    for design in ("low", "high"):
        th = truth(design)
        Y, B, R = data(design, T)
        for name in FREE:
            k = NAMES9.index(name)
            step = {"phipi": 0.06, "phiy": 0.12, "h": 0.03, "rhos": 0.02, "rhoi": 0.02, "sigz": 0.05, "sigs": 0.08,
                    "sigi": 0.05}[name]
            for j in range(-3, 4):
                key = f"{design} {name} {j}"
                if store.done(key):
                    continue
                q = th.copy()
                q[k] *= 1 + j * step
                tr, Q, rows, ys = nkm_problem(e, q)
                store.add(key, design=design, name=name, value=q[k], truth=th[k], T=T, binding=float(B.mean()),
                          ll=ll_pf(tr, rows, Y, R, Q, 500, 11))
            v = [(store.rows[f"{design} {name} {j}"]["value"], store.rows[f"{design} {name} {j}"]["ll"]) for j in range(-3, 4)]
            x, l = np.array(v).T
            c = np.polyfit((x - th[k]) / th[k], l, 2)
            print(design, name, "ll - max", (l - l.max()).round(1).tolist(), "curvature se (rel, T=600)",
                  round(float(1 / np.sqrt(max(-2 * c[0], 1e-9))), 3), "peak (rel)", round(float(-c[1] / (2 * c[0])), 3), flush=True)
