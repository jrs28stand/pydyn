import numpy as np
from scipy import sparse
from scipy.io import savemat
r = np.random.default_rng(3)
c = {}
def rnd(n, d):
    return (sparse.random(n, n, density=d, random_state=r, format="csc") + sparse.identity(n, format="csc") * 2).tocsc()
c["a1"] = rnd(12, 0.3)
c["a2"] = rnd(40, 0.1)
c["a3"] = rnd(100, 0.05)
c["tri"] = sparse.diags([np.full(19, -1.), np.full(20, 2.), np.full(19, -1.)], [-1, 0, 1], format="csc")
c["dense"] = sparse.csc_matrix(r.standard_normal((8, 8)) + 5 * np.eye(8))
c["stack"] = sparse.block_diag([rnd(5, 0.5) for _ in range(6)], format="csc") + sparse.diags([np.full(25, 0.3)], [5], shape=(30, 30), format="csc")
savemat("cases.mat", c)
