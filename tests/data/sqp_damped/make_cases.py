"""Non-convex problems on which sqp's BFGS update is damped (theta < 1): f = sum(x^4/4 + q x^2/2 + a x) + c x1 x2, s.t. 9 - x'x >= 0.
Kept are the random problems on which the old order of evaluation, (1-theta)*(B*delx), gave a different path from Octave's ((1-theta)*B)*delx."""
import numpy as np
from scipy.io import savemat
from pydyn import fmincon as new          # run against a copy of fmincon.py with the old line r = theta*y + (1-theta)*Bd as `old`
old = new                                 # (replace by that copy to regenerate the selection)


def mk(q, a, c):
    fo = lambda x: float(np.sum(0.25 * x * x * x * x + 0.5 * q * x * x + a * x) + c * x[0] * x[1])

    def g(x):
        v = x * x * x + q * x + a
        v = v.copy(); v[0] += c * x[1]; v[1] += c * x[0]; return v
    return fo, g, (lambda x: np.array([9.0 - np.sum(x * x)])), (lambda x: -2 * x.reshape(1, -1))


rng = np.random.default_rng(7); out = {}; k = 0
for t in range(300):
    n = int(rng.integers(2, 5)); q = np.round(rng.standard_normal(n) * 2, 2); a = np.round(rng.standard_normal(n), 2)
    c = round(float(rng.standard_normal()), 2); x0 = np.round(rng.standard_normal(n), 2)
    fo, g, ci, cig = mk(q, a, c)
    try:
        r1 = new.sqp(x0, fo, g, None, None, ci, cig); r0 = old.sqp(x0, fo, g, None, None, ci, cig)
    except Exception:
        continue
    if not np.array_equal(r1[0], r0[0]) or r1[3] != r0[3]:
        k += 1; out[f"q{k}"] = q.reshape(-1, 1); out[f"a{k}"] = a.reshape(-1, 1); out[f"c{k}"] = c; out[f"x0{k}"] = x0.reshape(-1, 1)
        if k == 6:
            break
out["ncases"] = k
savemat("cases.mat", out)
