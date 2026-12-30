"""One chain of the joint sampler in the coordinates of rules.Guided."""
import time
import numpy as np
from nuts import sample, ess


def hessian(P, v, h):
    """Second derivatives of the log density in the parameters at fixed w (central differences, steps h)."""
    p = P.np
    f = lambda d: P.logp(v + np.r_[d, np.zeros(P.dim - p)])[0]
    E, f0, H = np.diag(h), f(np.zeros(p)), np.zeros((p, p))
    for i in range(p):
        H[i, i] = (f(E[i]) - 2 * f0 + f(-E[i])) / h[i] ** 2
        for j in range(i):
            H[i, j] = H[j, i] = (f(E[i] + E[j]) - f(E[i] - E[j]) - f(E[j] - E[i]) + f(-E[i] - E[j])) / (4 * h[i] * h[j])
    return H


def chain(P, x0, N, seed, log=print, warm=(100, 150), depth=6):
    """(draws, info, seconds before the kept draws)"""
    t0, p = time.time(), P.np
    v, f = P.start(x0)
    H = -hessian(P, v, np.full(p, .02))
    w, V = np.linalg.eigh(H)
    S = (V / np.clip(w, 4.0, None)) @ V.T                         # (steps of at most 0.5 in any direction)
    log("start %.1f after %.1f s; sd of x" % (f, time.time() - t0), np.round(np.sqrt(np.diag(S)), 3))
    L = lambda S: np.block([[np.linalg.cholesky(S), np.zeros((p, P.dim - p))], [np.zeros((P.dim - p, p)), np.eye(P.dim - p)]])

    def each(i, out, info):
        if (i + 1) % 50 == 0:
            a = np.array(info, float)[-50:]
            log(i + 1, "acc %.2f leaps %.0f div %d eps %.3f s/draw %.2f lp %.1f fails %d" % (a[:, 1].mean(), a[:, 2].mean(), a[:, 3].sum(), a[-1, 4], (a[-1, 5] - a[0, 5]) / 49, a[-1, 0], P.fails))
    rng = np.random.default_rng(seed)
    v = v.copy()
    v[p:] = .5 * rng.standard_normal(P.dim - p)
    for r, W in enumerate(warm):
        out, info = sample(P.grad, v, L(S), W, W, seed=seed + 1000 * (r + 1), step=.5, depth=depth, each=each)
        h = out[W // 3:, :p]
        n = len(h)
        S = n / (n + 5.) * np.cov(h.T) + 1e-3 * 5 / (n + 5.) * np.eye(p)
        P.start(h.mean(0))
        v = np.r_[h.mean(0), .5 * rng.standard_normal(P.dim - p)]
    tw = time.time() - t0
    out, info = sample(P.grad, v, L(S), N + 75, 75, seed=seed, step=.5, depth=depth, each=each)
    return out[75:], info[75:], tw + info[74, 5]
