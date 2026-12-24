"""Study 2's estimates in terms of impulse responses (no new estimation): responses to every shock at the estimated and at
the true parameters, from normal times and from a period in which the bound binds.

The model simulated is always the true one (order 2, with the bound); only the parameters differ.  The response is the path
with the shock minus the path without it, no other shocks.  Normal times: the mean state.  At the bound: after three risk
premium shocks of 1.5 true standard deviations.  Shocks: fixed size (one TRUE standard deviation) or one ESTIMATED one.
Writes irf.csv (one line per fit, state, size, shock, variable)."""
import csv

from common import *
from design import NAMES9, truth

VARS = ("y", "pi", "inom")
P = 24
e = nkm_est(obc_filter="enkf", obc_method="news", obc_order=2, obc_formulation="lcp")
m = nkm_model()
iv = [m._ie[v] for v in VARS]
EXO = ("epsg", "epsi", "epss")
SIG = {"epsg": "sigz", "epsi": "sigi", "epss": "sigs"}


def responses(th, t0):
    """{(state, size, shock): (P, 3) array in percent (rates: annual percentage points)}, periods at the bound without shock."""
    tr, Q, rows, ys = nkm_problem(e, th)
    eng, ss = tr.eng, tr.h.ob.ys[iv]
    out, ratio = {}, {s: t0[NAMES9.index(n)] / th[NAMES9.index(n)] for s, n in SIG.items()}
    for state in ("normal", "bound"):
        pre = 3 if state == "bound" else 0
        cols = [("base", None)] + [(z, s) for z in ("fixed", "own") for s in EXO]
        U = np.zeros((pre + P, len(cols), 3))
        U[:pre, :, 2] = 1.5 * ratio["epss"]
        for c, (z, s) in enumerate(cols[1:], 1):
            U[pre, c, EXO.index(s)] += ratio[s] if z == "fixed" else 1.0
        _, tot, _, B = eng.simulate(U, eng.mean_state(len(cols)))
        X = tot[pre:, :, iv] / ss * 100 * np.array([1, 4, 4])
        for c, (z, s) in enumerate(cols[1:], 1):
            out[state, z, s] = X[:, c] - X[:, 0]
        out[state, "spell"] = int(B[:, 0, 0].sum())
    return out


def peak(x):
    return x[np.abs(x).argmax()]


if __name__ == "__main__":
    fits = [r for r in csv.DictReader(open(HERE / "fits.csv")) if r["variant"] == "base"]
    res = []
    for d in ("low", "high"):
        t0 = truth(d)
        ref = responses(t0, t0)
        print(d, "periods at the bound, true parameters:", ref["bound", "spell"])
        for k, v in ref.items():
            if len(k) == 3 and k[1] == "own":
                print("  true", k, "peaks y %.3f pi %.3f i %.3f" % tuple(peak(v[:, j]) for j in range(3)))
        for r in (f for f in fits if f["design"] == d):
            th = t0.copy()
            for n in ("phipi", "rhos", "sigs", "sigi"):
                th[NAMES9.index(n)] = float(r["est_" + n])
            try:
                g = responses(th, t0)
            except Exception as exc:
                print("failed", d, r["dataset"], r["method"], type(exc).__name__)
                continue
            for k, v in g.items():
                if len(k) != 3:
                    continue
                for j, n in enumerate(VARS):
                    a, b = v[:, j], ref[k][:, j]
                    res.append([d, r["dataset"], r["method"], *k, n, peak(b), peak(a), np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum())])
    with open(HERE / "irf.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("design dataset method state size shock variable peak_true peak_est path_error".split())
        w.writerows(res)
    for d in ("low", "high"):
        for state in ("normal", "bound"):
            for z in ("fixed", "own"):
                print(f"\n== {d} {state} {z}: mean peak ratio estimated/true - 1 in % (rms path error in %)")
                for s in EXO:
                    for n in VARS:
                        line = f"{s} {n:5s}"
                        for meth in "abcdef":
                            q = [x for x in res if x[0] == d and x[2] == meth and x[3] == state and x[4] == z and x[5] == s and x[6] == n]
                            line += f" | {meth} {100 * (np.mean([x[8] / x[7] for x in q]) - 1):6.0f} ({100 * np.sqrt(np.mean([x[9] ** 2 for x in q])):4.0f})"
                        print(line)
