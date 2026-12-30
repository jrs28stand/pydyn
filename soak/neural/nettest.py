"""The network over all parameters against the grid solution at random parameter vectors of its box, beside pydyn's order-2 solution with the bound."""
import pickle, sys, torch
from models import *
from grid import solve, simulate, TRUE
from net import Net, path as netpath, LO, HI, OUT
from pydyn.obc_ho import HigherOrderNews
d = torch.load(OUT + "net_params.pt"); net = Net(True, d["width"]); net.load_state_dict(d["state"])
m = model(FILES["borrow"]); ix = [list(m.endo_names).index(v) for v in ("c", "b", "y", "m")]
E = np.random.default_rng(3).standard_normal((2200, 3)); rng = np.random.default_rng(11)
print("training s", round(d["seconds"]))
for i in range(int(sys.argv[1])):
    p = np.array(list(TRUE.values())) if i == 0 else np.array(LO + (HI - LO) * torch.tensor(rng.random(7), dtype=torch.float32), float)
    f = Path(f"/tmp/grid_{i}.pkl")
    if not f.exists(): f.write_bytes(pickle.dumps(solve(p, ny=21, nm=15, ns=80, nq=(7, 3, 5), tol=1e-6, smax=2.0)))
    g = simulate(*pickle.loads(f.read_bytes()), p, E, p[3])[200:]
    z = netpath(net, p, E[:, None])[200:, 0]
    q = np.array(m.params, float).copy()
    for k, v in zip(TRUE, p): q[m.param_names.index(k)] = v
    try: o = HigherOrderNews(m, order=2, params=q).simulate(E)["with_bound"][200:][:, ix]
    except Exception as x: o = np.full((2000, 4), np.nan)
    err = lambda a: 100 * np.abs(a[:, 0] / g[:, 0] - 1)
    print(np.round(p, 3), f"slack {(g[:, 4] > 0).mean():.2f} | error in c %: net mean {err(z).mean():.3f} 99% {np.quantile(err(z), .99):.2f}, order 2 mean {err(o).mean():.3f} 99% {np.quantile(err(o), .99):.2f} | b: net {100 * np.abs(z[:, 1] - g[:, 1]).mean():.2f} order 2 {100 * np.abs(o[:, 1] - g[:, 1]).mean():.2f}", flush=True)
