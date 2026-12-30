"""Estimation with the network as the model's solution, inside pydyn's ensemble filter (400 members): netfit.py DATASETS [variant].  Data of gfit.py (grid solution)."""
import sys, torch
import gfit, models, fit2
import numpy as np
from net import Net, forward_state, LO, HI, OUT
from pydyn import enkf as en
torch.set_num_threads(1)
d = torch.load(OUT + "net_params.pt"); NET = Net(True, d["width"]); NET.load_state_dict(d["state"]); NET = NET.double()
gfit.D = gfit.D.parent / "study_net"; gfit.D.mkdir(exist_ok=True)
import shutil
for f in (gfit.D.parent / "study").glob("*borrow*.*"):
    if f.suffix in (".csv", ".json"): shutil.copy(f, gfit.D)
models.DATA = fit2.DATA = gfit.D; fit2.CACHE = gfit.D / "cache"
lo, hi = LO.double().numpy(), HI.double().numpy()


class Transition:
    """Rows: b, log y, log m, then the observables 100 log(c / steady state), 100 log(b / M), 100 log y."""
    dim, n_exo, obs_rows, nburn = 6, 3, np.array([3, 4, 5]), 200

    def __init__(self, p):
        self.p, self.css, self.max_failed = torch.as_tensor(p, dtype=torch.float64), 1 + p[3] - 1.05 * p[3], np.inf
        self.binding = None

    def advance(self, X, U):
        with torch.no_grad():
            b, ly, lm = torch.as_tensor(X[:3])
            q = self.p.expand(b.shape[0], 7)
            x, ly, lm = forward_state(b, ly, lm, q, torch.as_tensor(U.T))
            c, s = NET(x, ly, lm, q)
            b = c - x
            return torch.stack([b, ly, lm, 100 * torch.log(c / self.css), 100 * torch.log((b / self.p[3]).clamp(min=1e-3)), 100 * ly]).numpy(), s.numpy()

    def initial(self, draws):
        X = np.vstack([np.full((1, draws.N), float(self.p[3])), np.zeros((5, draws.N))])
        for t in range(self.nburn):
            X, _ = self.advance(X, draws.burnin(t, 3))
        return X

    def step(self, X, U):
        X, s = self.advance(X, U)
        self.binding = (s < 1e-3)[:, None]
        return X, None

    def state_of(self, X): return X[:3]
    def total(self, X): return X


def problem(e, th):
    th = np.asarray(th, float)
    if ((th < lo * .999) | (th > hi * 1.001)).any(): raise ValueError("outside the network's box")
    return Transition(th), np.eye(3), np.array([3, 4, 5]), np.zeros(3)


fit2.problem = problem
if __name__ == "__main__":
    fit2.main("borrow", sys.argv[1], "e", "me1-1", *(sys.argv[2:3]))
