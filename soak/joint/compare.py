"""Joint sampling against the particle filter's chains of the study (borrow, soak/recovery2/data/mcmc_borrow_K_d_me1-1.jsonl)."""
import sys
from models import *
from nuts import ess
O = Path(__file__).resolve().parent / "data"
nm, th = design("borrow")["names"], np.array(design("borrow")["truth"])
D = {json.loads(l.replace("-Infinity", "null"))["key"]: json.loads(l.replace("-Infinity", "null")) for l in open(DATA / "fits.jsonl")}
for k in (1, 2, 3):
    f = O / f"borrow_{k}_1.npz"
    if not f.exists(): continue
    z = np.load(f)
    d = np.array([json.loads(l)["x"] for l in open(DATA / f"mcmc_borrow_{k}_d_me1-1.jsonl")])[2000:]
    n = lambda X: np.array([to_th(nm, a)[0] for a in X])
    A, B = n(z["x"]), n(d)
    Ea, Eb = np.array([ess(a) for a in z["x"].T]), np.array([ess(a) for a in d.T])
    print(f"dataset {k}: joint {len(A)} draws, ESS min {Ea.min():.0f} median {np.median(Ea):.0f}, {z['info'][-1,5]-z['info'][0,5]:.0f} s + {z['warm_time']:.0f} s warm-up; particle ESS min {Eb.min():.0f} median {np.median(Eb):.0f}")
    for i, a in enumerate(nm):
        se = np.sqrt(A[:, i].var() / Ea[i] + B[:, i].var() / Eb[i])
        qa, qb = np.quantile(A[:, i], [.025, .975]), np.quantile(B[:, i], [.025, .975])
        print(f"  {a:7s} mean {A[:, i].mean():.4f} / {B[:, i].mean():.4f} (difference {(A[:, i].mean() - B[:, i].mean()) / se:+.1f} se, {(A[:, i].mean() - B[:, i].mean()) / B[:, i].std():+.2f} sd)  sd ratio {A[:, i].std() / B[:, i].std():.2f}  95% [{qa[0]:.4f}, {qa[1]:.4f}] / [{qb[0]:.4f}, {qb[1]:.4f}]  truth in {qa[0] < th[i] < qa[1]} / {qb[0] < th[i] < qb[1]}")
