"""No-U-turn sampler (multinomial version, as in Stan) with a fixed dense metric and step-size adaptation (dual averaging).

``logp_grad(v)`` -> (log density, gradient or None).  Sampling is in w with v = v0 + L w, where L L' is the inverse metric, so the
metric is the identity there."""
import time
import numpy as np


def sample(logp_grad, v0, L, draws, warm, seed=0, target=0.8, depth=8, step=0.3, adapt_metric=True, each=None):
    rng = np.random.default_rng(seed)
    dim = v0.size
    f = lambda w: logp_grad(v0 + L @ w)
    w = np.zeros(dim)
    lp, g = f(w)
    if g is None:
        raise ValueError("no density at the start")
    g = L.T @ g
    eps, mu, Hbar, lbar, m = step, np.log(10 * step), 0.0, 0.0, 0
    out, info, leaps, t0 = np.empty((draws, dim)), [], 0, time.time()

    def leap(w, p, g, e):
        p = p + 0.5 * e * g
        w = w + e * p
        l, gn = f(w)
        if gn is None:
            return w, p, None, -np.inf
        gn = L.T @ gn
        return w, p + 0.5 * e * gn, gn, l

    for i in range(draws):
        p = rng.standard_normal(dim)
        H0 = lp - 0.5 * p @ p
        left = right = (w, p, g)
        rho, logw, best = p.copy(), 0.0, (w, lp, g)
        acc = n = 0
        div = False
        for d in range(depth):
            s = 1 if rng.random() < 0.5 else -1
            stack, new, nlw, nrho, stop = [], None, -np.inf, np.zeros(dim), False
            cur = right if s == 1 else left
            for j in range(2 ** d):
                a, b, c, l = leap(*cur, s * eps)
                n += 1
                H = l - 0.5 * b @ b
                dH = H - H0 if np.isfinite(H) else -np.inf
                acc += min(1.0, np.exp(min(dH, 0.0)))
                if dH < -1000:
                    div = stop = True
                    break
                cur = (a, b, c)
                nlw2 = np.logaddexp(nlw, dH)
                if np.log(rng.random()) < dH - nlw2:
                    new = (a, l, c)
                nlw = nlw2
                nrho = nrho + b
                # turning checks inside the new subtree (iterative form: merge completed halves)
                node = (b, b, b.copy(), 1)                      # first momentum, last momentum, sum, size
                while stack and stack[-1][3] == node[3]:
                    q = stack.pop()
                    r = q[2] + node[2]
                    if r @ q[0] <= 0 or r @ node[1] <= 0:
                        stop = True
                    node = (q[0], node[1], r, 2 * q[3])
                stack.append(node)
                if stop:
                    break
            if stop:
                break
            if s == 1:
                right = cur
            else:
                left = cur
            if new is not None and np.log(rng.random()) < nlw - logw:
                best = new
            logw = np.logaddexp(logw, nlw)
            rho = rho + nrho
            if rho @ left[1] <= 0 or rho @ right[1] <= 0:
                break
        w, lp, g = best
        leaps += n
        out[i] = v0 + L @ w
        if i < warm:
            m += 1
            eta = 1 / (m + 10)
            Hbar = (1 - eta) * Hbar + eta * (target - acc / max(n, 1))
            le = mu - np.sqrt(m) / 0.05 * Hbar
            lbar = m ** -0.75 * le + (1 - m ** -0.75) * lbar
            eps = np.exp(le)
            if i == warm - 1:
                eps = np.exp(lbar)
        info.append((lp, acc / max(n, 1), n, div, eps, time.time() - t0))
        if each is not None:
            each(i, out[:i + 1], info)
    return out, np.array(info, float)


def ess(x):
    """Bulk effective sample size of one chain (Geyer's initial monotone sequence)."""
    x = np.asarray(x, float)
    n = len(x)
    y = x - x.mean()
    f = np.fft.rfft(y, 2 * n)
    a = np.fft.irfft(f * np.conj(f))[:n] / n
    if a[0] <= 0:
        return 0.0
    r = a / a[0]
    G = r[0:n - 1:2][: (n - 1) // 2] + r[1:n:2][: (n - 1) // 2]
    k = np.argmax(G < 0) if (G < 0).any() else len(G)
    return min(n / max(-1 + 2 * np.minimum.accumulate(G[:max(k, 1)]).sum(), 1e-3), 1.5 * n)
