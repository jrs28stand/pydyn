"""One simulated path of the pruned second-order model, with or without one bound (news method), and its derivative with respect to the
shocks by the adjoint method.  Numba; the matrices of one parameter vector come from rules.py.

Order of variables as in pydyn: y1, y2 in DR order, o and total in declaration order.  Periods 0 .. b-1 are the presample (no
bound, as the start of pydyn's particle filter), periods b .. b+T-1 the sample."""
import numpy as np
from numba import njit


@njit(cache=True)
def lcp(M, q, act):
    """Active-set search for y >= 0, w = q + M y >= 0, y'w = 0 (first ns rows; the later rows of w must be >= 0 too).  ``act``: first guess,
    overwritten.  Returns (y, ok)."""
    nr, ns = M.shape
    y = np.zeros(ns)
    tol = 1e-8 * max(1.0, np.abs(q).max())
    if q.min() >= -tol:
        act[:] = False
        return y, True
    if not act.any():
        act[:] = q[:ns] < -tol
    for it in range(60):
        A = np.flatnonzero(act)
        y[:] = 0.0
        if A.size:
            S = np.empty((A.size, A.size))
            for i in range(A.size):
                for j in range(A.size):
                    S[i, j] = M[A[i], A[j]]
            y[A] = np.linalg.solve(S, -q[A])
        w = q + M @ y
        ok, single = True, it > 25                         # late: change one entry at a time (Murty), which cannot cycle for a P-matrix
        for i in range(ns):
            if act[i] and y[i] < -1e-10:
                act[i] = False
                ok = False
            elif not act[i] and w[i] < -tol:
                act[i] = True
                ok = False
            if single and not ok:
                break
        if ok:
            return y, w[ns:].min() >= -tol if nr > ns else True
    return y, False


@njit(cache=True)
def forward(gx, gu, Gxx, gxu, guu, gs2, ist, ov, iu, ju, start1, start2, U, b, bound, Gz, q0, row0, aC, aJ, P, V0, M, obs):
    """(observables (T, p) in deviations, x1 path, x2 path, active sets, period of failure or -1)."""
    n, ns, S, k = gx.shape[0], ist.size, U.shape[0], U.shape[1]
    X1, X2 = np.zeros((S + 1, ns)), np.zeros((S + 1, ns))
    X1[0], X2[0] = start1, start2
    Y = np.zeros((S - b, obs.size))
    act = np.zeros((S, M.shape[1]), np.bool_)
    a = np.zeros(M.shape[1], np.bool_)
    o, prev = np.zeros(n), np.zeros(n)
    nq = iu.size
    xx, uu, xu = np.empty(nq), np.empty(k * k), np.empty(ns * k)
    z = np.zeros(Gz.shape[1])
    for t in range(S):
        x1, x2, u = X1[t], X2[t], U[t]
        for i in range(nq):
            xx[i] = x1[iu[i]] * x1[ju[i]]
        for i in range(k):
            for j in range(k):
                uu[i * k + j] = u[i] * u[j]
        for i in range(ns):
            for j in range(k):
                xu[i * k + j] = x1[i] * u[j]
        y1 = gx @ x1 + gu @ u
        y2 = gx @ x2 + 0.5 * (Gxx @ xx + guu @ uu + gs2) + gxu @ xu
        tot = np.empty(n)
        for i in range(n):
            tot[ov[i]] = y1[i] + y2[i]
        if t >= b and bound:
            op = P @ o
            z[:n] = y1 + y2
            for i in range(nq):
                z[n + i] = y1[ist[iu[i]]] * y1[ist[ju[i]]]
            z[n + nq:] = op
            q = Gz @ z + q0
            q[row0] += aC @ prev + aJ @ u
            y, ok = lcp(M, q, a)
            if not ok:
                return Y, X1, X2, act, t
            act[t] = a
            o = op + V0 @ y
            tot += o
        prev = tot
        if t >= b:
            Y[t - b] = tot[obs]
        X1[t + 1], X2[t + 1] = y1[ist], y2[ist]
        if not np.isfinite(tot.sum()):
            return Y, X1, X2, act, t
    return Y, X1, X2, act, -1


@njit(cache=True)
def backward(gx, gu, Gxx, gxu, guu, ist, ov, iu, ju, X1, U, b, bound, Gz, row0, aC, aJ, P, V0, M, obs, act, Yb):
    """(derivative with respect to U, to the first-order start state) of sum(Yb * Y), the active sets held fixed."""
    n, ns, S, k = gx.shape[0], ist.size, U.shape[0], U.shape[1]
    Ub = np.zeros((S, k))
    s1, s2, ob, pb = np.zeros(ns), np.zeros(ns), np.zeros(n), np.zeros(n)
    nq = iu.size
    g3 = guu.reshape(n, k, k)
    x3 = gxu.reshape(n, ns, k)
    for t in range(S - 1, -1, -1):
        x1, u = X1[t], U[t]
        tb = pb.copy()
        if t >= b:
            for i in range(obs.size):
                tb[obs[i]] += Yb[t - b, i]
        y1b, y2b = tb[ov].copy(), tb[ov].copy()
        for i in range(ns):
            y1b[ist[i]] += s1[i]
            y2b[ist[i]] += s2[i]
        pb = np.zeros(n)
        ub = np.zeros(k)
        if t >= b and bound:
            opb = ob + tb
            A = np.flatnonzero(act[t])
            if A.size:
                St = np.empty((A.size, A.size))
                for i in range(A.size):
                    for j in range(A.size):
                        St[j, i] = M[A[i], A[j]]
                yb = V0.T @ opb
                qA = np.linalg.solve(St, -yb[A])
                qb = np.zeros(Gz.shape[0])
                qb[A] = qA
                zb = Gz.T @ qb
                y1b += zb[:n]
                y2b += zb[:n]
                y1n = X1[t + 1]
                for i in range(nq):
                    y1b[ist[iu[i]]] += zb[n + i] * y1n[ju[i]]
                    y1b[ist[ju[i]]] += zb[n + i] * y1n[iu[i]]
                opb = opb + zb[n + nq:]
                pb = aC * qb[row0]
                ub += aJ * qb[row0]
            ob = P.T @ opb
        s2 = gx.T @ y2b
        s1 = gx.T @ y1b
        xxb = 0.5 * (Gxx.T @ y2b)
        for i in range(nq):
            s1[iu[i]] += xxb[i] * x1[ju[i]]
            s1[ju[i]] += xxb[i] * x1[iu[i]]
        ub += gu.T @ y1b
        for v in range(n):
            c = y2b[v]
            if c != 0.0:
                for i in range(k):
                    for j in range(k):
                        ub[i] += 0.5 * c * (g3[v, i, j] + g3[v, j, i]) * u[j]
                for i in range(ns):
                    for j in range(k):
                        s1[i] += c * x3[v, i, j] * u[j]
                        ub[j] += c * x3[v, i, j] * x1[i]
        Ub[t] = ub
    return Ub, s1


@njit(cache=True)
def linearise(gx, gu, Gxx, gxu, guu, gs2, rootQ, ist, ov, iu, ju, b, bound, Gz, q0, row0, aC, aJ, P, V0, M, obs, act, X1r, Zr):
    """The model linearised around a reference path (first-order states X1r (S + 1, ns), standard normals Zr (S, k)) with its regimes ``act``:
    state (x1, x2, o), matrices of every period as ``guide`` wants them."""
    n, ns, S, k, p = gx.shape[0], ist.size, Zr.shape[0], Zr.shape[1], obs.size
    m = 2 * ns + (n if bound else 0)
    nq = iu.size
    A, B, c = np.zeros((S, m, m)), np.zeros((S, m, k)), np.zeros((S, m))
    H, Hz, h = np.zeros((S, p, m)), np.zeros((S, p, k)), np.zeros((S, p))
    gz = gu @ rootQ
    g3 = guu.reshape(n, k, k)
    x3 = gxu.reshape(n, ns, k)
    for t in range(S):
        x, u = X1r[t], rootQ @ Zr[t]
        # y2 = gx x2 + Jx x1 + Ju u + d
        Jx, Ju = np.zeros((n, ns)), np.zeros((n, k))
        d = 0.5 * gs2
        for v in range(n):
            for i in range(nq):
                a, f = 0.5 * Gxx[v, i], 0.0
                Jx[v, iu[i]] += a * x[ju[i]]
                Jx[v, ju[i]] += a * x[iu[i]]
                d[v] -= a * x[iu[i]] * x[ju[i]]
            for i in range(k):
                for j in range(k):
                    a = 0.5 * g3[v, i, j]
                    Ju[v, i] += a * u[j]
                    Ju[v, j] += a * u[i]
                    d[v] -= a * u[i] * u[j]
            for i in range(ns):
                for j in range(k):
                    a = x3[v, i, j]
                    Jx[v, i] += a * u[j]
                    Ju[v, j] += a * x[i]
                    d[v] -= a * x[i] * u[j]
        Jz = Ju @ rootQ
        T, Tz, T0 = np.zeros((n, m)), np.zeros((n, k)), np.zeros(n)          # total = y1 + y2 (+ o), declaration order
        for v in range(n):
            T[ov[v], :ns] = gx[v] + Jx[v]
            T[ov[v], ns:2 * ns] = gx[v]
            Tz[ov[v]] = gz[v] + Jz[v]
            T0[ov[v]] = d[v]
        for i in range(ns):
            A[t, i, :ns] = gx[ist[i]]
            B[t, i] = gz[ist[i]]
            A[t, ns + i, :ns] = Jx[ist[i]]
            A[t, ns + i, ns:2 * ns] = gx[ist[i]]
            B[t, ns + i] = Jz[ist[i]]
            c[t, ns + i] = d[ist[i]]
        if t >= b and bound:
            O, Oz, o0 = np.zeros((n, m)), np.zeros((n, k)), np.zeros(n)
            O[:, 2 * ns:] = P
            a = np.flatnonzero(act[t])
            if a.size:
                na = a.size
                Maa, q, qz, qc = np.empty((na, na)), np.zeros((na, m)), np.zeros((na, k)), np.empty(na)
                xn = X1r[t + 1]
                for i in range(na):
                    G = Gz[a[i]]
                    for j in range(na):
                        Maa[i, j] = M[a[i], a[j]]
                    qc[i] = q0[a[i]]
                    for v in range(n):
                        w = ov[v]
                        q[i] += G[v] * T[w]
                        qz[i] += G[v] * Tz[w]
                        qc[i] += G[v] * T0[w]
                        q[i, 2 * ns:] += G[n + nq + v] * P[v]
                    for l in range(nq):
                        e, f = iu[l], ju[l]
                        g = G[n + l]
                        q[i] += g * (xn[f] * A[t, e] + xn[e] * A[t, f])
                        qz[i] += g * (xn[f] * B[t, e] + xn[e] * B[t, f])
                        qc[i] -= g * xn[e] * xn[f]
                    if a[i] == row0:
                        for j in range(ns):
                            z = aC[ov[ist[j]]]
                            q[i, j] += z
                            q[i, ns + j] += z
                            q[i, 2 * ns + ov[ist[j]]] += z
                        qz[i] += aJ @ rootQ
                V = np.empty((n, na))
                for j in range(na):
                    V[:, j] = V0[:, a[j]]
                KK = V @ np.linalg.inv(Maa)
                O -= KK @ q
                Oz -= KK @ qz
                o0 -= KK @ qc
            A[t, 2 * ns:], B[t, 2 * ns:], c[t, 2 * ns:] = O, Oz, o0
            T, Tz, T0 = T + O, Tz + Oz, T0 + o0
        for i in range(p):
            H[t, i], Hz[t, i], h[t, i] = T[obs[i]], Tz[obs[i]], T0[obs[i]]
    return A, B, c, H, Hz, h


@njit(cache=True)
def guide(A, B, c, H, Hu, h, Y, W, S, b):
    """Backward pass for a linear model with matrices for every period: state' = A state + B z + c, observables H state + Hu z + h with
    precisions W (0 = missing).  Returns k, F, L with z_t = k_t - F_t state + L_t w_t the law of the shock given the state and all later data,
    the sum of log det L, and the last (Lambda, eta) for the start."""
    m, k = A.shape[1], B.shape[2]
    Lam, eta = np.zeros((m, m)), np.zeros(m)
    kt, Ft, Lt = np.zeros((S, k)), np.zeros((S, k, m)), np.zeros((S, k, k))
    ld = 0.0
    for t in range(S - 1, -1, -1):
        i = t
        At, Bt, ct = A[i], B[i], c[i]
        LB, LA = Lam @ Bt, Lam @ At
        r = eta - Lam @ ct
        Pi, G, g0 = np.eye(k) + Bt.T @ LB, Bt.T @ LA, Bt.T @ r
        Ln, en = At.T @ LA, At.T @ r
        if t >= b:
            w = W[t - b]
            Ht, Hz = H[i], Hu[i]
            d = w * (Y[t - b] - h[i])
            WH, WZ = np.empty_like(Ht), np.empty_like(Hz)
            for j in range(w.size):
                WH[j] = w[j] * Ht[j]
                WZ[j] = w[j] * Hz[j]
            Pi += Hz.T @ WZ
            G += Hz.T @ WH
            g0 += Hz.T @ d
            Ln += Ht.T @ WH
            en += Ht.T @ d
        C = np.linalg.cholesky(Pi)
        Li = np.linalg.inv(C)
        PG = Li.T @ (Li @ G)
        kt[t] = Li.T @ (Li @ g0)
        Ft[t], Lt[t] = PG, Li.T
        for j in range(k):
            ld -= np.log(C[j, j])
        Lam = Ln - G.T @ PG
        Lam = 0.5 * (Lam + Lam.T)
        eta = en - PG.T @ g0
    return kt, Ft, Lt, ld, Lam, eta


@njit(cache=True)
def forward_guided(gx, gu, Gxx, gxu, guu, gs2, ist, ov, iu, ju, start1, start2, rootQ, kt, Ft, Lt, wt, b, bound, Gz, q0, row0, aC, aJ, P, V0, M, obs):
    """(observables (T, p) in deviations, x1 path, x2 path, active sets, period of failure or -1)."""
    n, ns, S, k = gx.shape[0], ist.size, wt.shape[0], wt.shape[1]
    X1, X2 = np.zeros((S + 1, ns)), np.zeros((S + 1, ns))
    X1[0], X2[0] = start1, start2
    U, Z = np.zeros((S, k)), np.zeros((S, k))
    sg = np.zeros(Ft.shape[2])
    Y = np.zeros((S - b, obs.size))
    act = np.zeros((S, M.shape[1]), np.bool_)
    a = np.zeros(M.shape[1], np.bool_)
    o, prev = np.zeros(n), np.zeros(n)
    nq = iu.size
    xx, uu, xu = np.empty(nq), np.empty(k * k), np.empty(ns * k)
    z = np.zeros(Gz.shape[1])
    for t in range(S):
        x1, x2 = X1[t], X2[t]
        sg[:ns], sg[ns:2 * ns] = x1, x2
        if bound:
            sg[2 * ns:] = o
        Z[t] = kt[t] - Ft[t] @ sg + Lt[t] @ wt[t]
        U[t] = rootQ @ Z[t]
        u = U[t]
        for i in range(nq):
            xx[i] = x1[iu[i]] * x1[ju[i]]
        for i in range(k):
            for j in range(k):
                uu[i * k + j] = u[i] * u[j]
        for i in range(ns):
            for j in range(k):
                xu[i * k + j] = x1[i] * u[j]
        y1 = gx @ x1 + gu @ u
        y2 = gx @ x2 + 0.5 * (Gxx @ xx + guu @ uu + gs2) + gxu @ xu
        tot = np.empty(n)
        for i in range(n):
            tot[ov[i]] = y1[i] + y2[i]
        if t >= b and bound:
            op = P @ o
            z[:n] = y1 + y2
            for i in range(nq):
                z[n + i] = y1[ist[iu[i]]] * y1[ist[ju[i]]]
            z[n + nq:] = op
            q = Gz @ z + q0
            q[row0] += aC @ prev + aJ @ u
            y, ok = lcp(M, q, a)
            if not ok:
                return Y, X1, X2, act, U, Z, t
            act[t] = a
            o = op + V0 @ y
            tot += o
        prev = tot
        if t >= b:
            Y[t - b] = tot[obs]
        X1[t + 1], X2[t + 1] = y1[ist], y2[ist]
        if not np.isfinite(tot.sum()):
            return Y, X1, X2, act, U, Z, t
    return Y, X1, X2, act, U, Z, -1


@njit(cache=True)
def backward_guided(gx, gu, Gxx, gxu, guu, ist, ov, iu, ju, X1, U, b, bound, Gz, row0, aC, aJ, P, V0, M, obs, act, Yb, rootQ, Z, Ft, Lt):
    """(derivative with respect to U, to the first-order start state) of sum(Yb * Y), the active sets held fixed."""
    n, ns, S, k = gx.shape[0], ist.size, U.shape[0], U.shape[1]
    Wb = np.zeros((S, k))
    s1, s2, ob, pb = np.zeros(ns), np.zeros(ns), np.zeros(n), np.zeros(n)
    nq = iu.size
    g3 = guu.reshape(n, k, k)
    x3 = gxu.reshape(n, ns, k)
    for t in range(S - 1, -1, -1):
        x1, u = X1[t], U[t]
        tb = pb.copy()
        if t >= b:
            for i in range(obs.size):
                tb[obs[i]] += Yb[t - b, i]
        y1b, y2b = tb[ov].copy(), tb[ov].copy()
        for i in range(ns):
            y1b[ist[i]] += s1[i]
            y2b[ist[i]] += s2[i]
        pb = np.zeros(n)
        ub = np.zeros(k)
        if t >= b and bound:
            opb = ob + tb
            A = np.flatnonzero(act[t])
            if A.size:
                St = np.empty((A.size, A.size))
                for i in range(A.size):
                    for j in range(A.size):
                        St[j, i] = M[A[i], A[j]]
                yb = V0.T @ opb
                qA = np.linalg.solve(St, -yb[A])
                qb = np.zeros(Gz.shape[0])
                qb[A] = qA
                zb = Gz.T @ qb
                y1b += zb[:n]
                y2b += zb[:n]
                y1n = X1[t + 1]
                for i in range(nq):
                    y1b[ist[iu[i]]] += zb[n + i] * y1n[ju[i]]
                    y1b[ist[ju[i]]] += zb[n + i] * y1n[iu[i]]
                opb = opb + zb[n + nq:]
                pb = aC * qb[row0]
                ub += aJ * qb[row0]
            ob = P.T @ opb
        s2 = gx.T @ y2b
        s1 = gx.T @ y1b
        xxb = 0.5 * (Gxx.T @ y2b)
        for i in range(nq):
            s1[iu[i]] += xxb[i] * x1[ju[i]]
            s1[ju[i]] += xxb[i] * x1[iu[i]]
        ub += gu.T @ y1b
        for v in range(n):
            c = y2b[v]
            if c != 0.0:
                for i in range(k):
                    for j in range(k):
                        ub[i] += 0.5 * c * (g3[v, i, j] + g3[v, j, i]) * u[j]
                for i in range(ns):
                    for j in range(k):
                        s1[i] += c * x3[v, i, j] * u[j]
                        ub[j] += c * x3[v, i, j] * x1[i]
        zb1 = rootQ.T @ ub - Z[t]
        Wb[t] = Lt[t].T @ zb1
        fb = -(Ft[t].T @ zb1)
        s1 += fb[:ns]
        s2 += fb[ns:2 * ns]
        if bound:
            ob = ob + fb[2 * ns:]
    return Wb, s1, s2
