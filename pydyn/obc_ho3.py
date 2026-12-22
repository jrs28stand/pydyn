# This file is part of pydyn. Released under the GNU General Public License, version 3 or later; see LICENSE.
# No warranty.
#
# The construction (pruned base simulation, first-order bound offset, expected path of the pruned system) follows T. D. Holden and
# DynareOBC (ExpectedReturn.m, CacheConditionalCovariancesAndAugmentedStateTransitionMatrices.m; GPL-3.0-or-later); the pruned
# third-order recursion is that of Dynare 7.2's simult_.m (Andreasen, Fernandez-Villaverde and Rubio-Ramirez, 2018). Written for
# pydyn's data structures; not a translation.
"""Order 3 for the news-shock method (mixed into ``pydyn.obc_ho.HigherOrderNews`` and so ``HigherOrderRegime``).

Pruned system (deviations; ``x1, x2, x3`` the state parts of the components ``y1, y2, y3`` of the previous period; ``S = Sigma_e``)::

    y1 = ghx x1 + ghu u
    y2 = ghx x2 + (ghxx x1x1 + 2 ghxu x1u + ghuu uu + ghs2) / 2
    y3 = ghx x3 + ghxx x1x2 + ghxu x2u + (ghxxx x1x1x1 + ghuuu uuu) / 6 + (ghxxu x1x1u + ghxuu x1uu + ghxss x1 + ghuss u) / 2

The expected path needs the moments ``s1 = E x1``, ``W = E x1 x1'``, ``s2 = E x2``, ``Z = E x2 x1'``, ``s3 = E x3``,
``T = E x1 (x) x1 (x) x1``; they follow a linear recursion (``expected_path3``, the slow reference).  The gap path is therefore
affine in the time-t values of ``(y1+y2+y3, x1, x1x1, x2x1, x1x1x1, o_pre)`` and its coefficients are obtained once per parameter
set by propagating each functional backwards through the recursion (``_rows3``), without forming the augmented transition
matrix (DynareOBC forms it, of size ``3 n + 2 ns^2 + ns^3``).  Storage per functional and period: the distinct monomials
(``ns (ns+1)(ns+2) / 6`` cubic, ``ns^2`` for ``x2x1``); work per functional and period: ``O(ns^4)``.
"""
from __future__ import annotations

import numpy as np

__all__ = ["Order3"]


class Order3:
    def _setup3(self):
        """Arrays of the third-order terms (states ``ns``, shocks ``ne``)."""
        dr, ist, S = self.dr, self.ist, self.Sigma
        ns, ne, n = len(ist), self.ghu.shape[1], self.n
        self.ghxxx, self.ghxxu, self.ghxuu, self.ghuuu = dr["ghxxx"], dr["ghxxu"], dr["ghxuu"], dr["ghuuu"]
        self.ghxss, self.ghuss = dr["ghxss"], dr["ghuss"]
        # distinct monomials x_a x_b x_c, a <= b <= c, with the number of orderings of each
        idx = [(a, b, c) for a in range(ns) for b in range(a, ns) for c in range(b, ns)]
        abc = np.array(idx, dtype=int).reshape(len(idx), 3)
        self._i3 = (abc[:, 0], abc[:, 1], abc[:, 2])
        self._m3 = np.array([1.0 if a == c else 3.0 if (a == b or b == c) else 6.0 for a, b, c in idx])
        self.ghxxx_s = self._fold3(self.ghxxx.reshape(n, ns, ns, ns))
        self.M1 = 0.5 * (self.ghxss + self.ghxuu.reshape(n, ns, ne * ne) @ S.ravel())    # the terms linear in x1 of E y3

    def _fold3(self, A):
        """Coefficients on the distinct monomials of a symmetric cubic form ``A[..., a, b, c]``."""
        a, b, c = self._i3
        return A[..., a, b, c] * self._m3

    def step3(self, x1, x2, x3, u):
        """Third-order component (DR order) from the previous period's state components and the shock."""
        x1x1u = np.multiply.outer(np.multiply.outer(x1, x1), u).ravel()
        x1uu = np.multiply.outer(np.multiply.outer(x1, u), u).ravel()
        uuu = np.multiply.outer(np.multiply.outer(u, u), u).ravel()
        a, b, c = self._i3
        return (self.ghx @ x3 + self.ghxx @ np.multiply.outer(x1, x2).ravel() + self.ghxu @ np.multiply.outer(x2, u).ravel()
                + (self.ghxxx_s @ (x1[a] * x1[b] * x1[c]) + self.ghuuu @ uuu) / 6.0
                + 0.5 * (self.ghxxu @ x1x1u + self.ghxuu @ x1uu + self.ghxss @ x1 + self.ghuss @ u))

    # ------------------------------------------------------------------------------------------- slow reference
    def expected_path3(self, y1, y2, y3, o_pre):
        """E_t of the total deviation (declaration order), periods 0..N, by the forward recursion of the moments."""
        N, n, ist, S = self.N, self.n, self.ist, self.Sigma
        ns, ne = len(ist), self.ghu.shape[1]
        F, G = self.ghxs, self.ghus
        SigS = self.SigS
        Hs = self.ghxx[ist].reshape(ns, ns, ns)
        Xu = self.ghxu[ist].reshape(ns, ns, ne)
        g = self.c2[ist]
        out = np.zeros((N + 1, n))
        m1, m2, m3 = y1.copy(), y2.copy(), y3.copy()
        x1, x2 = y1[ist], y2[ist]
        W, Z = np.outer(x1, x1), np.outer(x2, x1)
        T = np.einsum("a,b,c->abc", x1, x1, x1)
        o, P = o_pre.copy(), self.ob.P
        for k in range(N + 1):
            if k > 0:
                s1, s2, s3 = m1[ist], m2[ist], m3[ist]
                m3 = (self.ghx @ s3 + self.ghxx @ Z.T.ravel() + self.ghxxx @ T.ravel() / 6.0 + self.M1 @ s1)
                m2 = self.ghx @ s2 + 0.5 * (self.ghxx @ W.ravel()) + self.c2
                m1 = self.ghx @ s1
                Fs = F @ s1
                Z = (F @ Z @ F.T + 0.5 * np.einsum("iab,abc,jc->ij", Hs, T, F, optimize=True)
                     + np.einsum("iae,a,ef,jf->ij", Xu, s1, S, G, optimize=True) + np.outer(g, Fs))
                T = (np.einsum("ia,jb,kc,abc->ijk", F, F, F, T, optimize=True)
                     + np.einsum("i,jk->ijk", Fs, SigS) + np.einsum("j,ik->ijk", Fs, SigS) + np.einsum("k,ij->ijk", Fs, SigS))
                W = F @ W @ F.T + SigS
                o = P @ o
            tot = np.empty(n)
            tot[self.ov] = m1 + m2 + m3
            out[k] = tot + o
        return out

    # ------------------------------------------------------------------------------------------- precomputed map
    def _rows3(self, Ay, K):
        """Coefficients of the functionals ``a . E y(t+k)`` (rows of ``Ay``, DR order), k = 0..K-1, on the time-t values: a dict of
        ``y`` (K, m, n: on y1+y2+y3), ``x1`` (K, m, ns: further coefficient on x1), ``x1x1`` (folded), ``x2x1`` (ns^2),
        ``x1x1x1`` (folded) and the constants ``c`` (K, m)."""
        ist, n, S = self.ist, self.n, self.Sigma
        ns, ne, m = len(ist), self.ghu.shape[1], Ay.shape[0]
        F, G, SigS = self.ghxs, self.ghus, self.SigS
        Hs = self.ghxx[ist].reshape(ns, ns, ns)
        Xu = self.ghxu[ist].reshape(ns, ns, ne)
        Cs = self.ghxxx[ist].reshape(ns, ns, ns, ns)
        M1s = self.M1[ist]
        g = self.c2[ist]
        GS = G @ S
        iu, ju = self._iu, self._ju
        rY = np.zeros((K, m, n))
        rY[0] = Ay
        r1 = np.zeros((K, m, ns))
        r2 = np.zeros((K, m, iu.size))
        rZ = np.zeros((K, m, ns * ns))
        r3 = np.zeros((K, m, self._m3.size))
        rc = np.zeros((K, m))
        # the functional one period ahead
        com = Ay @ self.ghx                                                       # on x1, x2, x3 alike
        ext = Ay @ self.M1                                                        # further on x1
        L2 = 0.5 * (Ay @ self.ghxx).reshape(m, ns, ns)
        LZ = (Ay @ self.ghxx).reshape(m, ns, ns)
        L3 = (Ay @ self.ghxxx).reshape(m, ns, ns, ns) / 6.0
        c = Ay @ self.c2
        for k in range(1, K):
            rY[k][:, ist] = com
            r1[k] = ext
            r2[k] = self._fold(L2)
            rZ[k] = LZ.reshape(m, ns * ns)
            r3[k] = self._fold3(L3)
            rc[k] = c
            if k == K - 1:
                break
            LZF = LZ @ F                                                           # (m, ns, ns)
            V = 0.5 * np.einsum("iab,mic->mabc", Hs, LZF, optimize=True)
            V = (V + V.transpose(0, 3, 1, 2) + V.transpose(0, 2, 3, 1)) / 3.0      # V is symmetric in (a, b) already
            L3n = L3
            for _ in range(3):                                                     # contract each index with F, cycling the axes
                L3n = np.moveaxis(L3n @ F, 3, 1)
            L3n += V + np.einsum("mi,iabc->mabc", com, Cs, optimize=True) / 6.0
            L2n = F.T @ L2 @ F + 0.5 * np.einsum("mi,iab->mab", com, Hs, optimize=True)
            LZn = F.T @ LZF + np.einsum("mi,iab->mab", com, Hs, optimize=True)
            extn = (ext @ F + np.einsum("iae,mie->ma", Xu, LZ @ GS, optimize=True)
                    + (g @ LZ) @ F + 3.0 * np.einsum("mijk,jk->mi", L3, SigS, optimize=True) @ F + com @ M1s)
            c = c + np.einsum("mab,ab->m", L2, SigS) + com @ g
            com, ext, L2, LZ, L3 = com @ F, extn, L2n, LZn, L3n
        return dict(y=rY, x1=r1, x1x1=r2, x2x1=rZ, x1x1x1=r3, c=rc)

    def _maps3(self, Ay, Ao, K, comb):
        """(Gz, c0) of the gap-like functionals: ``comb`` turns per-period rows of (aB, aA, aC) into the functionals' rows."""
        r = self._rows3(Ay, K)
        rO = np.empty((K,) + Ao.shape)
        rO[0] = Ao
        P = self.ob.P
        for k in range(1, K):
            rO[k] = rO[k - 1] @ P
        cols = [comb(r[key]) for key in ("y", "x1", "x1x1", "x2x1", "x1x1x1")] + [comb(rO)]
        return np.ascontiguousarray(np.hstack(cols)), comb(r["c"][:, :, None])[:, 0]

    def _zvec3(self, y1, y2, y3, o_pre, z):
        """Fill ``z = (y1+y2+y3, x1, x1x1, x2x1, x1x1x1, o_pre)`` (the columns of the gap map at order 3)."""
        n, ist = self.n, self.ist
        x1, x2 = y1[ist], y2[ist]
        ns, i2 = x1.size, self._iu.size
        z[:n] = y1
        z[:n] += y2
        z[:n] += y3
        p = n
        z[p:p + ns] = x1
        p += ns
        z[p:p + i2] = x1[self._iu] * x1[self._ju]
        p += i2
        z[p:p + ns * ns] = np.multiply.outer(x2, x1).ravel()
        p += ns * ns
        a, b, c = self._i3
        z[p:p + a.size] = x1[a] * x1[b] * x1[c]
        z[-n:] = o_pre
        return z
