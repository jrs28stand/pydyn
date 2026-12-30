"""borrow.mod solved by a neural network: net.py fixed|params STEPS WIDTH.  PyTorch.
Input: consumption if the limit binds (x + limit), log y, log m, and with 'params' the seven parameters (drawn from a box; one network for all).
Output: distance from the limit s = softplus(net) (relative to income 1).  Loss: Fischer-Burmeister of (Euler consumption / consumption - 1, s): both >= 0,
product 0.  States come from the network's own simulated paths; expectations by Gauss-Hermite."""
import sys, time
import numpy as np
import torch
from grid import gh, R, BETA, TRUE
torch.set_num_threads(1)
torch.set_default_dtype(torch.float32)
P0 = torch.tensor(list(TRUE.values()), dtype=torch.float32)
LO = torch.tensor([1.0, .75, .30, .80, .020, .003, .010])
HI = torch.tensor([3.5, .97, .90, 1.20, .045, .020, .035])
OUT = __file__.rsplit("/", 1)[0] + "/data/"


class Net(torch.nn.Module):
    def __init__(self, params, width):
        super().__init__()
        n = 10 if params else 3
        self.params = params
        self.f = torch.nn.Sequential(torch.nn.Linear(n, width), torch.nn.SiLU(), torch.nn.Linear(width, width), torch.nn.SiLU(), torch.nn.Linear(width, width), torch.nn.SiLU(),
                                     torch.nn.Linear(width, 1))
        with torch.no_grad():
            self.f[-1].bias.fill_(-2.)

    def forward(self, x, ly, lm, p):
        """(consumption, distance from the limit)"""
        cb = x + p[..., 3] * torch.exp(ly + lm)
        z = [(cb - .95) / .08, ly / .08, lm / .04]
        if self.params:
            z += list(torch.unbind(((p - (LO + HI) / 2) / ((HI - LO) / 2)), -1))
        s = .1 * torch.nn.functional.softplus(5 * self.f(torch.stack(z, -1))[..., 0]) / 5 * 2
        s = torch.minimum(s, .95 * cb.clamp(min=1e-3))
        return cb - s, s


def nodes(nq):
    a = [gh(n) for n in nq]
    G = np.array([(u, v, m, wu * wv * wm) for u, wu in zip(*a[0]) for v, wv in zip(*a[1]) for m, wm in zip(*a[2])])
    return torch.tensor(G, dtype=torch.float32)


def forward_state(b, ly, lm, p, e):
    ly1, lm1 = p[..., 1] * ly + p[..., 4] * e[..., 0], p[..., 2] * lm + p[..., 6] * e[..., 2]
    return torch.exp(ly1) - R * b + p[..., 5] * e[..., 1], ly1, lm1


def residual(net, x, ly, lm, p, G):
    c, s = net(x, ly, lm, p)
    b = c - x
    q = p[:, None, :]
    x1, ly1, lm1 = forward_state(b[:, None], ly[:, None], lm[:, None], q, G[None, :, :3])
    c1, _ = net(x1, ly1, lm1, q.expand(-1, G.shape[0], -1))
    g = p[:, 0]
    lr = -g[:, None] * torch.log(c1.clamp(min=1e-3) / c[:, None].clamp(min=1e-3))
    a = (BETA * R * (torch.exp(lr) * G[:, 3]).sum(1)) ** (-1 / g) - 1              # Euler consumption / c - 1
    return a + s - torch.sqrt(a * a + s * s + 1e-12), a, s


def draw(n, params):
    return LO + (HI - LO) * torch.rand(n, 7) if params else P0.expand(n, 7).clone()


def train(params, steps, width, batch=512, lr=2e-3, seed=0, log=print):
    torch.manual_seed(seed)
    net = Net(params, width)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 200) * .5 * (1 + np.cos(np.pi * min(i / steps, 1))) + 5e-4)
    G = nodes((5, 3, 3))
    p = draw(batch, params)
    ly, lm, b = torch.zeros(batch), torch.zeros(batch), .95 * p[:, 3]
    x = torch.exp(ly) - R * b
    avg, t0 = {k: v.clone() for k, v in net.state_dict().items()}, time.time()
    for i in range(steps):
        with torch.no_grad():                                          # one period on, wide shocks for a tenth of the batch
            c, _ = net(x, ly, lm, p)
            e = torch.randn(batch, 3) * torch.where(torch.rand(batch, 1) < .15, 2.0, 1.0)
            b = c - x
            x, ly, lm = forward_state(b, ly, lm, p, e)
            new = torch.rand(batch) < .02
            if new.any():
                q = draw(batch, params)
                p = torch.where(new[:, None], q, p)
                b0 = p[:, 3] * (.75 + .25 * torch.rand(batch))
                ly = torch.where(new, p[:, 4] / torch.sqrt(1 - p[:, 1] ** 2) * torch.randn(batch), ly); lm = torch.where(new, p[:, 6] / torch.sqrt(1 - p[:, 2] ** 2) * torch.randn(batch), lm)
                x = torch.where(new, torch.exp(ly) - R * b0 * torch.exp(ly + lm).clamp(max=1.), x)
        r, a, s = residual(net, x, ly, lm, p, G)
        loss = (r ** 2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sch.step()
        with torch.no_grad():
            for k, v in net.state_dict().items(): avg[k].mul_(.999).add_(v, alpha=.001)
        if (i + 1) % (steps // 10) == 0:
            log(f"step {i + 1} loss {loss.item():.2e} rms residual {100 * loss.item() ** .5:.3f}% of c, {time.time() - t0:.0f} s, slack {(s > 1e-3).float().mean():.2f}", flush=True)
    net.load_state_dict(avg)
    return net


def path(net, p, E, b0=1.0):
    """Paths for parameter vectors p (n, 7) and shocks E (T, n, 3): (T, n, 5) c, b, y, m, s"""
    p = torch.as_tensor(np.atleast_2d(p), dtype=torch.float32)
    E = torch.as_tensor(E, dtype=torch.float32)
    b, ly, lm, out = p[:, 3] * b0, torch.zeros(len(p)), torch.zeros(len(p)), []
    with torch.no_grad():
        for e in E:
            x, ly, lm = forward_state(b, ly, lm, p, e)
            c, s = net(x, ly, lm, p)
            b = c - x
            out.append(torch.stack([c, b, torch.exp(ly), torch.exp(lm), s], -1))
    return torch.stack(out).numpy().astype(float)


if __name__ == "__main__":
    kind, steps, width = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    t = time.time()
    net = train(kind == "params", steps, width)
    torch.save(dict(state=net.state_dict(), kind=kind, width=width, seconds=time.time() - t), OUT + f"net_{kind}.pt")
    from grid import solve, simulate
    import pickle
    p = np.array(list(TRUE.values()))
    E = np.random.default_rng(1).standard_normal((3200, 3))
    g = simulate(*pickle.load(open("/tmp/grid_true.pkl", "rb")), p, E, 1.0)[200:]
    z = path(net, p, E[:, None])[200:, 0]
    e = 100 * (z[:, 0] / g[:, 0] - 1)
    print(f"{kind}: {time.time() - t:.0f} s; error in c %: mean {e.mean():+.3f} abs {np.abs(e).mean():.3f} 99% {np.quantile(np.abs(e), .99):.3f}; b abs {100 * np.abs(z[:, 1] - g[:, 1]).mean():.3f}; "
          f"slack {(z[:, 4] > 2e-3).mean():.3f} against {(g[:, 4] > 0).mean():.3f} ({(g[:, 2] * g[:, 3] - g[:, 1] > 2e-3).mean():.3f} above 0.002)")
