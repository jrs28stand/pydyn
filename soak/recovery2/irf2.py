"""Impulse responses at estimated against true parameters, for every shock (no new estimation).

The model simulated is always the true one (order 2, with the bound); only the parameters differ.  Response: path with the
shock minus path without it.  States: `normal` (the mean state) and `other` (after three shocks that take the TRUE model
into its other regime: for nkbase and sw that is the bound on the policy rate, for borrow, whose limit binds in the steady
state, it is the slack regime).  Sizes: `fixed` (one TRUE standard deviation) and `own` (one ESTIMATED one).
irf2.py [fits.jsonl]  -> data/irf.csv (one line per fit, state, size, shock, variable)."""
import csv
import os
import sys
import time
from fit2 import *

#: shock -> the estimated parameter that is its size
SIZE = dict(borrow=dict(eu="su", ev="sv", em="sm"),
            nkbase=dict(epsd="sigma_d", epsphi="sigma_phi", epsmu_I="sigma_mu", epsA="sigma_A", epsm="sigma_m"),
            sw={z: "stderr " + z for z in ("ea", "eb", "eg", "eqs", "em", "epinf", "ew")})
#: (variable, how): pct = percent of the steady state, x4 = annualised, as it is otherwise
VARS = dict(borrow=(("co", ""), ("bo", ""), ("lb", "pct")), nkbase=(("yd", "pct"), ("pio", "x4"), ("Ro", "x4")),
            sw=(("y", ""), ("pinfobs", "x4"), ("robs", "x4")))
P, PRE = 24, 3


class Model:
    def __init__(self, name):
        self.name, self.e = name, enkf_est(name, 2)
        d = design(name)
        self.names, self.truth = d["names"], np.array(d["truth"])
        self.m = self.e.model
        self.exo = list(self.m.exo_names)
        self.pre = self._pre()

    def eng(self, th):
        tr, Q, rows, ys = problem(self.e, th)
        return tr.eng, tr.h.ob.ys

    def units(self, th, z, sd):
        """The engine's shock value that is a shock of size ``sd`` (a standard deviation) of shock ``z`` at parameters th."""
        par = SIZE[self.name][z]
        return sd if par.startswith("stderr") else sd / th[self.names.index(par)]

    def sd(self, th, z):
        return th[self.names.index(SIZE[self.name][z])]

    def run(self, th, U):
        eng, ys = self.eng(th)
        _, tot, _, B = eng.simulate(U, eng.mean_state(U.shape[1]))
        out = []
        for v, how in VARS[self.name]:
            i = self.m._ie[v]
            out.append(tot[:, :, i] * (100 / ys[i] if how == "pct" else 4 if how == "x4" else 1))
        return np.stack(out, axis=2), B[:, :, 0]

    def _pre(self):
        """(shock, sign): the first that takes the true model out of the regime of its mean state."""
        cands = [(z, s) for z in self.exo for s in (-1.0, 1.0)]
        U = np.zeros((PRE + 1, len(cands) + 1, len(self.exo)))
        for c, (z, s) in enumerate(cands):
            U[:PRE, c, self.exo.index(z)] = 1.5 * s * self.units(self.truth, z, self.sd(self.truth, z))
        _, B = self.run(self.truth, U)
        flips = [(int((B[PRE, c] != B[PRE, -1])), int((B[:, c] != B[:, -1]).sum()), c) for c in range(len(cands))]
        best = max(flips)
        if best[0] == 0:
            raise RuntimeError(f"{self.name}: no shock takes the model to its other regime")
        return cands[best[2]]

    def responses(self, th):
        """{(state, size, shock): (P, 3)} and the number of periods in the other regime without the shock."""
        out, spell, self.lost = {}, None, []
        z0, s0 = self.pre
        for state in ("normal", "other"):
            pre = PRE if state == "other" else 0
            cols = [("base", None)] + [(z, s) for z in ("fixed", "own") for s in self.exo]
            U = np.zeros((pre + P, len(cols), len(self.exo)))
            U[:pre, :, self.exo.index(z0)] = 1.5 * s0 * self.units(th, z0, self.sd(self.truth, z0))
            for c, (size, z) in enumerate(cols[1:], 1):
                sd = self.sd(self.truth if size == "fixed" else th, z)
                U[pre, c, self.exo.index(z)] += self.units(th, z, sd)
            try:
                X, B = self.run(th, U)
            except Exception as x:                          # no solution with the bound at these parameters (or none found)
                self.lost.append((state, type(x).__name__, str(x)[:160]))
                continue
            for c, (size, z) in enumerate(cols[1:], 1):
                out[state, size, z] = X[pre:, c] - X[pre:, 0]
            if state == "other":
                spell = int(B[pre:, 0].sum())
        return out, spell


def peak(x):
    return x[np.abs(x).argmax()]


def main(*paths):
    paths = paths or (DATA / "fits.jsonl",)
    fits = [r for p in paths for r in Store(p).rows.values() if "estimate" in r and "single" not in r["key"]]
    have = set()                                          # incremental: fits already in data/irf.csv are not redone
    out = Path(os.environ.get("IRF_OUT", DATA / "irf.csv"))
    if out.exists():
        with open(out) as f:
            have = {(x["model"], x["dataset"], x["method"], x["case"], x["variant"]) for x in csv.DictReader(f)}
    fits = [r for r in fits if (r["model"], str(r["dataset"]), r["method"], r["case"], r["variant"]) not in have]
    models, ref, res, lost, t0 = {}, {}, [], [], time.time()
    for r in fits:
        if time.time() - t0 > float(os.environ.get("IRF_SECONDS", 1e9)):
            break
        name = r["model"]
        if name not in models:
            models[name] = M = Model(name)
            ref[name], spell = M.responses(M.truth)
            print(name, "other regime: 3 x 1.5 sd of", M.pre, "- periods in it under the true parameters:", spell)
        M = models[name]
        th = M.truth.copy()
        for n, v in zip(r["names"], r["estimate"]):
            if n in M.names:
                th[M.names.index(n)] = v
        try:
            g, _ = M.responses(th)
            for state, kind, text in M.lost:
                lost.append(dict(key=r["key"], state=state, error=kind, text=text))
        except Exception as x:
            print("failed", r["key"], type(x).__name__, str(x)[:100])
            continue
        for k, v in g.items():
            for j, (var, _) in enumerate(VARS[name]):
                a, b = v[:, j], ref[name][k][:, j]
                nb = float(np.sqrt((b ** 2).sum()))
                res.append([name, r["dataset"], r["method"], r["case"], r["variant"], *k, var, peak(b), peak(a),
                            float(np.sqrt(((a - b) ** 2).sum()))/ nb if nb > 1e-10 else np.nan])
    with open(out, "a", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if f.tell() == 0:
            w.writerow("model dataset method case variant state size shock variable peak_true peak_est path_error".split())
        w.writerows(res)
    if lost:
        with open(str(out).replace(".csv", "_failed.jsonl"), "a") as f:
            f.writelines(json.dumps(x) + "\n" for x in lost)
    print(len(res), "lines;", len(lost), "states without a solution")


if __name__ == "__main__":
    main(*sys.argv[1:])
