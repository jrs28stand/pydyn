"""Joint sampling on a study dataset of borrow (with the bound): run_borrow.py K DRAWS CHAIN.  Result: data/borrow_{K}_{CHAIN}.npz.
Start: the ensemble filter's estimate; coordinates, warm-up and metric: chain2.py."""
import sys, time
from check import *
from chain2 import *

OUT = Path(__file__).resolve().parent / "data"


if __name__ == "__main__":
    k, N, c = map(int, sys.argv[1:4])
    fit = [json.loads(l.replace("-Infinity", "null")) for l in open(DATA / "fits.jsonl")]
    x0 = np.array(next(r["x"] for r in fit if r["key"] == f"borrow|{k}|e|me1-1|base"))
    P0, e, th, names = borrow(k, x0=x0)
    P = Guided(P0.rules, P0.to_th, 7, P0.data, P0.sd ** 2, 3, 3)
    out, info, tw = chain(P, x0, N, 100 * k + c, lambda *a: print(*a, flush=True))
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / f"borrow_{k}_{c}.npz", x=out[:, :7], v=out[::5].astype(np.float32), info=info, warm_time=tw)
    x = out[:, :7]
    print("ESS", np.round([ess(a) for a in x.T]), "of", len(x), "warm-up %.0f s, sampling %.0f s" % (tw, info[-1, 5] - info[0, 5]))
    t = np.array([to_th(names, a)[0] for a in x])
    for n, tr_, m, lo, hi in zip(names, th, t.mean(0), *np.quantile(t, [.025, .975], axis=0)): print(f"{n:8s} true {tr_:.3f} mean {m:.4f} [{lo:.4f}, {hi:.4f}]")
