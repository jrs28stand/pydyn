"""The same shocks through the grid solution and pydyn's solutions of borrow.mod with the bound: news method orders 1 and 2, and the order-2 solution with
cubature (risk of the bound priced)."""
import pickle, sys
from models import *
from grid import solve, simulate, TRUE
from pydyn.obc_ho import HigherOrderNews
p = np.array(list(TRUE.values())); T = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
E = np.random.default_rng(1).standard_normal((T + 200, 3))
f = Path("/tmp/grid_true.pkl")
if not f.exists(): f.write_bytes(pickle.dumps(solve(p, tol=1e-7)))
g = simulate(*pickle.loads(f.read_bytes()), p, E, 1.0)[200:]
m = model(FILES["borrow"]); ix = [list(m.endo_names).index(v) for v in ("c", "b", "y", "m")]
import pickle
def show(nm, z, sl=None):
    lim = p[3] * z[:, 2] * z[:, 3]; sl = z[:, 4] > 0 if sl is None else sl
    e = 100 * (z[:, 0] / g[:, 0] - 1); eb = 100 * (z[:, 1] - g[:, 1])
    print(f"{nm:22s} slack {sl.mean():.3f}  mean c {z[:,0].mean():.4f} b {z[:,1].mean():.4f}  sd 100 log c {100*np.log(z[:,0]).std():.3f} sd b {100*z[:,1].std():.2f} | error in c, %: mean {e.mean():+.3f} abs {np.abs(e).mean():.3f} 99% {np.quantile(np.abs(e),.99):.2f} | b, % of income: mean {eb.mean():+.2f} abs {np.abs(eb).mean():.2f} 99% {np.quantile(np.abs(eb),.99):.2f} | same regime {((sl) == (g[:,4]>0)).mean():.3f}", flush=True)
show("grid", g)
for nm, kw in (("order 1", dict(order=1)), ("order 2", dict(order=2)), ("order 2, cubature", dict(order=2, cubature=True, qmc_level=6, horizon=120, check_ahead=80))):
    t = time.time(); h = HigherOrderNews(m, **kw)
    n = len(E) if "cub" not in nm else min(len(E), 1200)
    try:
        q = h.simulate(E[:n]); z = q["with_bound"][200:][:, ix]; sl = np.abs(q["wedges"][200:, 0]) > 1e-12
    except Exception as x: print(nm, "failed", str(x)[:300]); continue
    gg = g; g = gg[:len(z)]; show(nm, z, sl); g = gg; print("   s", time.time() - t)
