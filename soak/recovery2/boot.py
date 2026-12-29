"""Bias and standard errors of the piecewise filter's estimates by simulation: data are simulated from the NONLINEAR model (order 2, bound)
at the estimate and estimated again with the piecewise filter, from the estimate.  Needs only simulations of the nonlinear model, no
nonlinear filter.  boot.py MODEL KFIRST KSTEP B -> data/boot.jsonl"""
import json, subprocess, sys, time
from fit2 import *
name, k0, ks, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
subprocess.run([sys.executable, "pick.py", "me1-1", f"/tmp/pk{k0}.jsonl"], check=True, stdout=subprocess.DEVNULL)
f = DATA / "boot.jsonl"
done = {(r["model"], r["dataset"]) for r in map(json.loads, open(f))} if f.exists() else set()
R = sorted((r for r in map(json.loads, open(f"/tmp/pk{k0}.jsonl")) if r["model"] == name and r["method"] == "b"), key=lambda r: r["dataset"])
e2 = enkf_est(name)
for r in R[k0::ks]:
    k = r["dataset"]
    if (name, k) in done:
        continue
    t = time.time(); P = Problem(name, k, "b", "me1-1"); x = np.array(r["x"]); full, _ = P.split(x); xs, bad = [], 0
    try:
        tr, Q, rows, ys = problem(e2, full)
    except Exception as ex:
        print(k, "no solution", type(ex).__name__, flush=True); continue
    for b in range(B):
        try:
            Y = path(tr, rows, Q, 50000 + 1000 * k + b, T)[0].T + ys
        except Exception:
            bad += 1; continue
        P.levels = Y + np.sqrt(np.diag(P.R)) * np.random.default_rng([41, k, b]).standard_normal(Y.shape)
        P.e = est(name, data=P.levels, obc_filter="piecewise_kalman")
        ev = Cache(P)
        if ev(x) is None:
            bad += 1; continue
        z = polish(ev, x, width=0.2, rounds=3, maxfev=100)
        xs.append(z[0].tolist())
    with open(f, "a") as h:
        h.write(json.dumps(dict(model=name, dataset=k, names=P.names, x=x.tolist(), err=(x - to_x(P.names, P.truth)).tolist(), boot=xs, bad=bad)) + "\n")
    print(k, len(xs), "bad", bad, "s %.0f" % (time.time() - t), flush=True)
