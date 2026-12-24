"""Which parameters can 150 periods pin down, at the truth?  Two information matrices, per 150 periods, relative changes:

  linear  exact Gaussian (Whittle) information of the first-order model without the bound, mean included;
  enkf    outer product of the per-period scores of the ensemble filter (order 2 with the bound, common draws), averaged
          over K datasets simulated from the same model.

Measurement error 1% or 5% of each observable's variance; its standard deviations are the last parameters.
identify.py MODEL linear | MODEL enkf K [step] | report"""
import sys
from models import *

SHARES = (0.01, 0.05)


def names(name):
    d = design(name)
    return d["names"] + ["me " + v for v in d["obs"]]


def linear(name, share, nfreq=1000, step=1e-5):
    e = enkf_est(name, 1)
    d = design(name)
    th, var = np.array(d["truth"]), share * np.array(d["var"])
    om = np.pi * (np.arange(nfreq) + .5) / nfreq

    def spectrum(th, me):
        tr, Q, rows, ys = problem(e, th)
        h = tr.h
        od = np.argsort(h.ov)[np.asarray(rows) - (tr.blocks - 1) * tr.n]
        F, G, Z, Zu = h.ghxs, h.ghus, h.ghx[od], h.ghu[od]
        z = np.exp(-1j * np.concatenate([[0.0], om]))
        A = np.linalg.solve(np.eye(len(F)) - z[:, None, None] * F, np.broadcast_to(G, (len(z),) + G.shape))
        H = Zu + z[:, None, None] * (Z @ A)
        return H @ Q @ H.conj().transpose(0, 2, 1) + np.diag(me), ys.copy()
    f0, _ = spectrum(th, var)
    n, p = len(th), len(var)
    dF, dm = [], []
    for i in range(n + p):
        hi, lo, mh, ml = th.copy(), th.copy(), var.copy(), var.copy()
        if i < n:
            hi[i] *= 1 + step
            lo[i] *= 1 - step
        else:
            mh[i - n] *= (1 + step) ** 2
            ml[i - n] *= (1 - step) ** 2
        (a, ya), (b, yb) = spectrum(hi, mh), spectrum(lo, ml)
        dF.append((a - b) / (2 * step))
        dm.append((ya - yb) / (2 * step))
    W = [np.linalg.solve(f0[1:], x[1:]) for x in dF]
    I = np.array([[np.einsum("kab,kba->", a, b).real for b in W] for a in W]) * T / 2 / nfreq
    M = np.array(dm)
    return I + T * M @ np.linalg.solve(f0[0].real, M.T)


def enkf(name, K, step=1e-7, only=None):
    store = Store(DATA / "scores.jsonl")
    e = enkf_est(name, 2)
    d = design(name)
    th = np.array(d["truth"])
    s = en.settings(dict(members=400), "")
    for share in SHARES:
        for k in ([only] if only else range(1, K + 1)):
            key = f"{name}|{share}|{k}|mm{step:g}"
            if store.done(key):
                continue
            t = time.time()
            Y, var = observed(name, k, share)

            def per(q, v):
                tr, Q, rows, ys = problem(e, q)
                r = en.enkf_filter(tr, (Y - ys).T, np.diag(v), Q, s, obs_rows=rows)
                return -np.asarray(r.lik, float)
            try:
                l0 = per(th, var)
                S = []
                for i in range(len(th) + len(var)):
                    hi, lo, vh, vl = th.copy(), th.copy(), var.copy(), var.copy()
                    if i < len(th):
                        hi[i] *= 1 + step
                        lo[i] *= 1 - step
                    else:
                        vh[i - len(th)] *= (1 + step) ** 2
                        vl[i - len(th)] *= (1 - step) ** 2
                    f, g = (per(hi, vh) - l0) / step, (l0 - per(lo, vl)) / step        # smaller one-sided difference:
                    S.append(np.where(np.abs(f) < np.abs(g), f, g))                     # robust to jumps (optim2.scores)
                S = np.array(S)
                store.add(key, pydyn="b0d228b", ll=float(l0.sum()), info=(S @ S.T).tolist(), score=S.sum(axis=1).tolist(),
                          seconds=time.time() - t)
                print(key, "%.0f s" % (time.time() - t), flush=True)
            except Exception as x:
                store.add(key, pydyn="b0d228b", failed=f"{type(x).__name__}: {x}"[:200])
                print(key, "failed", str(x)[:150], flush=True)


def summary(I, nm, keep):
    V = np.linalg.pinv(I[np.ix_(keep, keep)], rcond=1e-14, hermitian=True)
    sd = np.sqrt(np.clip(np.diag(V), 0, None))
    C = V / np.outer(sd, sd)
    return sd, C


def report():
    store = Store(DATA / "scores.jsonl")
    for name in FILES:
        d = design(name)
        nm = names(name)
        n, p = len(d["truth"]), len(d["obs"])
        print(f"\n######## {name}: binding {d['binding']:.3f}, draws without a solution {d['redrawn']}/{d['draws']}")
        for share in SHARES:
            rows = [r for k, r in store.rows.items() if k.startswith(f"{name}|{share}|") and k.endswith(dict(borrow="|0.001", nkbase="|mm1e-07", sw="|1e-05")[name])]
            good = [r for r in rows if "info" in r]
            if not good:
                print(f"== ME {share:.0%}; not computed at the step used for this model")
                continue
            L = linear(name, share)
            E = sum(np.array(r["info"]) for r in good) / len(good)
            score = np.array([r["score"] for r in good])
            t = score.mean(axis=0) / (score.std(axis=0, ddof=1) / np.sqrt(len(good)))
            keep = list(range(n))
            print(f"== ME {share:.0%}; {len(good)} datasets ({len(rows) - len(good)} failed)")
            print("   relative s.e. at T=150 (%):   others free, ME known | ME estimated too | this one alone;  score t at truth")
            res = {}
            for lab, I in (("linear", L), ("enkf", E)):
                res[lab] = (summary(I, nm, keep), summary(I, nm, list(range(n + p))), 1 / np.sqrt(np.diag(I)))
            for i, x in enumerate(nm):
                line = f"   {x:18s} {d['truth'][i] if i < n else np.sqrt(share * d['var'][i - n]):10.5g}"
                for lab in ("linear", "enkf"):
                    (a, _), (b, _), c = res[lab]
                    line += f" | {lab} " + (f"{100 * a[i]:8.1f}" if i < n else "       -") + f" {100 * b[i]:8.1f} {100 * c[i]:7.1f}"
                print(line + f" | t {t[i]:5.1f}")
            for lab in ("linear", "enkf"):
                sd, C = res[lab][0]
                pairs = sorted(((abs(C[i, j]), nm[i], nm[j], C[i, j]) for i in range(n) for j in range(i)), reverse=True)
                print(f"   {lab} correlations above 0.9:", [(a, b, round(float(c), 3)) for v, a, b, c in pairs if v > 0.9])


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    elif sys.argv[2] == "linear":
        nm = names(sys.argv[1])
        I = linear(sys.argv[1], 0.01)
        n = len(design(sys.argv[1])["truth"])
        sd, C = summary(I, nm, list(range(n)))
        for x, a, b in zip(nm, sd, 1 / np.sqrt(np.diag(I))):
            print(f"{x:18s} {100 * a:8.1f} {100 * b:8.1f}")
    else:
        enkf(sys.argv[1], int(sys.argv[2 + 1]), *(float(a) for a in sys.argv[4:]))
