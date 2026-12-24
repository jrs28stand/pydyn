"""identification.cosn_many (one LAPACK call for many multiple cosines) against cosn, bit for bit."""
import numpy as np

from pydyn.identification import cosn, cosn_many


def test_cosn_many():
    rs = np.random.RandomState(1)
    for trial in range(300):
        m, n, k = rs.randint(1, 80), rs.randint(1, 9), rs.randint(1, 12)
        J = rs.standard_normal((m, n + k)) * 10.0 ** rs.randint(-4, 5, n + k)
        if trial % 3 == 0 and n > 2:
            J[:, 1] = J[:, 2] * (1 + 1e-14 * rs.standard_normal(m))
        if trial % 7 == 0:
            J[:, 0] = 0.0
        if trial % 11 == 0:
            J[0, -1] = np.nan
        Hs = [np.hstack([J[:, [n + i]], J[:, list(range(n))]]) for i in range(k)]
        with np.errstate(all="ignore"):
            try:
                one = [cosn(H) for H in Hs]
            except ValueError:          # NaN: refused by the least-squares routine, both ways
                continue
            np.testing.assert_array_equal(cosn_many(Hs), one)
