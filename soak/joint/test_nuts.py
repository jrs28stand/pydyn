"""The sampler on densities with known moments: a correlated normal of 100 dimensions, and a curved two-dimensional density."""
from nuts import *
rng = np.random.default_rng(0)
sd = np.linspace(.5, 1.5, 100)
f = lambda v: (-.5 * ((v / sd) ** 2).sum(), -v / sd ** 2)
o, i = sample(f, np.zeros(100), np.eye(100), 3000, 500)
o = o[500:]; print("normal: sd ratio", (o.std(0) / sd).mean(), "ess", np.mean([ess(a) for a in o.T]), "leaps", i[500:, 2].mean())
def g(v):
    x, y = v; r = y - x * x
    return -.5 * x * x - 2 * r * r, np.array([-x + 8 * r * x, -4 * r])          # x ~ N(0,1), y | x ~ N(x^2, 1/4)
o, i = sample(g, np.zeros(2), np.eye(2), 40000, 1000, target=.9); o = o[1000:]
print("curved: mean x %.3f var x %.3f (0, 1); mean y %.3f var y %.3f (1, 2.25)" % (o[:, 0].mean(), o[:, 0].var(), o[:, 1].mean(), o[:, 1].var()), "ess", ess(o[:, 0]), ess(o[:, 1]))
