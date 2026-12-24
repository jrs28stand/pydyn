# This file is part of pydyn, distributed under the GNU General Public License, version 3 or later (see LICENSE).
"""reflapack.sparse_type: the class, from the definition column by column."""
import numpy as np
from scipy import sparse

from pydyn.reflapack import sparse_type


def _bands(D):
    """(kl, ku) of a matrix with a full diagonal, None where a column has a zero on it, "diagonal" for a diagonal matrix."""
    n = len(D)
    if all((D[:, j] != 0).sum() == 1 and D[j, j] != 0 for j in range(n)):
        return "diagonal"
    kl = ku = 0
    for j in range(n):
        r = np.flatnonzero(D[:, j])
        if j not in r:
            return None
        ku, kl = max(ku, j - r[0]), max(kl, r[-1] - j)
    return kl, ku


def test_against_the_definition():
    rng = np.random.default_rng(4)
    seen = set()
    for t in range(3000):
        n = int(rng.integers(1, 9))
        D = np.triu(np.tril(rng.normal(size=(n, n)), rng.integers(0, 4)), -rng.integers(0, 4)) * (rng.random((n, n)) < rng.choice([0.5, 0.9, 1.0]))
        if rng.random() < 0.8:
            D[np.arange(n), np.arange(n)] = 1 + rng.random(n)
        if rng.random() < 0.2:
            D = (D + D.T) / 2
        A = sparse.csc_matrix(D)
        if t % 2:                                       # a stored zero does not count
            A = sparse.csc_matrix((np.append(A.data, 0.0), (np.append(A.tocoo().row, 0), np.append(A.tocoo().col, n - 1))), shape=(n, n))
        typ, kl, ku = sparse_type(A)
        want = _bands(D)
        seen.add(typ)
        if want == "diagonal":
            assert (typ, kl, ku) == ("diagonal", 0, 0)
        elif want is None:
            assert (typ, kl, ku) == ("full", 0, 0)
        else:
            assert (kl, ku) == want
            assert typ == "lower" if want[1] == 0 else typ == "upper" if want[0] == 0 else typ not in ("diagonal", "upper", "lower")
    assert {"diagonal", "full", "lower", "upper", "tridiagonal", "banded"} <= seen
