/* This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
 *
 * The Chandrasekhar recursions of kalman_filter_fast.m (Herbst 2015; pydyn/kalman.py: kalman_filter_fast) for the default mode: the same recursions with
 * T*W formed once a period from the columns of T that are not zero.  Matrices are row-major but for F, which is symmetric. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define CLONES __attribute__((target_clones("avx512f", "avx2", "default"), optimize("O3")))
typedef long I;
int pydyn_ola_inv_det_rcond(int n, const double *F, int want_inv, int shared_type, double *rc_out, double *det_out, double *iF);

/* C (m x n) = A (m x k) * B (k x n), row-major */
CLONES static void mul(I m, I k, I n, const double *restrict A, const double *restrict B, double *restrict C)
{
    for (I i = 0; i < m; i++) {
        double *restrict c = C + i * n;
        for (I j = 0; j < n; j++) c[j] = 0.0;
        for (I l = 0; l < k; l++) {
            const double t = A[i * k + l], *restrict b = B + l * n;
            for (I j = 0; j < n; j++) c[j] += t * b[j];
        }
    }
}

/* Y (pp x smpl), a (n), K (n x pp) = T*P*Z', F (pp x pp) = Z*P*Z' + H, Ts (n x ns) the columns st of T, z.  det, q (smpl): determinant of F and v'*inv(F)*v.
 * Returns the number of periods filtered: smpl, or fewer where rcond(F) < tol; -1: the Python code has to run. */
int pydyn_chandrasekhar(int pp_, int smpl, int n_, int ns_, const double *Y, const double *a0, const double *K0, const double *F0, const double *Ts, const long long *st,
                        const long long *z, double tol, double *det, double *q)
{
    const I pp = pp_, n = n_, ns = ns_;
    double *mem = (double *)malloc(sizeof(double) * (size_t)(2 * n + 7 * n * pp + 8 * pp * pp + 2 * pp + ns * pp + 1)), *p = mem;
    int t = 0;
    if (!mem) return -1;
#define TAKE(name, count) double *name = p; p += (count)
    TAKE(a, n); TAKE(an, n); TAKE(K, n * pp); TAKE(W, n * pp); TAKE(TW, n * pp); TAKE(Kg, n * pp); TAKE(X, n * pp); TAKE(ZW, pp * pp); TAKE(ZWM, pp * pp); TAKE(ZWMt, pp * pp);
    TAKE(M, pp * pp); TAKE(F, pp * pp); TAKE(iF, pp * pp); TAKE(U, pp * pp); TAKE(V, pp * pp); TAKE(v, pp); TAKE(iv, pp); TAKE(Ws, ns * pp);
    memcpy(a, a0, sizeof(double) * (size_t)n);
    memcpy(K, K0, sizeof(double) * (size_t)(n * pp));
    memcpy(W, K0, sizeof(double) * (size_t)(n * pp));
    memcpy(F, F0, sizeof(double) * (size_t)(pp * pp));
    for (;; t++) {
        double rc = 0.0, d = 0.0, chk = 0.0;
        for (I i = 0; i < pp * pp; i++) chk += F[i] * 0.0;
        if (chk != 0.0) { t = -1; break; }
        if (pp == 1) { d = F[0]; rc = d != 0.0; iF[0] = 1.0 / d; }
        else if (pydyn_ola_inv_det_rcond((int)pp, F, 1, 0, &rc, &d, iF) != 1 && !(rc < tol)) { t = -1; break; }
        if (rc < tol) break;
        if (!(d > 0)) { t = -1; break; }
        for (I i = 0; i < pp; i++) for (I j = 0; j < i; j++) iF[i * pp + j] = iF[j * pp + i] = 0.5 * (iF[i * pp + j] + iF[j * pp + i]);
        if (t == 0) for (I i = 0; i < pp * pp; i++) M[i] = -iF[i];
        mul(n, pp, pp, K, iF, Kg);
        if (t) {                                                   /* W = T*W - K*inv(F)*Z*W, ZW that of the period before */
            mul(n, pp, pp, Kg, ZW, X);
            for (I i = 0; i < n * pp; i++) W[i] = TW[i] - X[i];
        }
        for (I i = 0; i < pp; i++) v[i] = Y[i * smpl + t] - a[z[i]];
        mul(pp, pp, 1, iF, v, iv);
        q[t] = 0.0;
        for (I i = 0; i < pp; i++) q[t] += v[i] * iv[i];
        det[t] = d;
        if (t == smpl - 1) { t++; break; }
        for (I i = 0; i < n; i++) {
            double s = 0.0;
            for (I l = 0; l < ns; l++) s += Ts[i * ns + l] * a[st[l]];
            for (I l = 0; l < pp; l++) s += Kg[i * pp + l] * v[l];
            an[i] = s;
        }
        double *x = a; a = an; an = x;
        for (I i = 0; i < pp; i++) memcpy(ZW + i * pp, W + z[i] * pp, sizeof(double) * (size_t)pp);
        for (I i = 0; i < ns; i++) memcpy(Ws + i * pp, W + st[i] * pp, sizeof(double) * (size_t)pp);
        mul(pp, pp, pp, ZW, M, ZWM);
        for (I i = 0; i < pp; i++) for (I j = 0; j < pp; j++) ZWMt[j * pp + i] = ZWM[i * pp + j];
        mul(pp, pp, pp, iF, ZWM, U);
        mul(pp, pp, pp, ZWMt, U, V);
        for (I i = 0; i < pp; i++) for (I j = 0; j <= i; j++) M[i * pp + j] = M[j * pp + i] = 0.5 * ((M[i * pp + j] + V[i * pp + j]) + (M[j * pp + i] + V[j * pp + i]));
        mul(pp, pp, pp, ZW, ZWMt, U);                              /* Z*W*M*W'*Z' */
        for (I i = 0; i < pp; i++) for (I j = 0; j <= i; j++) F[i * pp + j] = F[j * pp + i] = 0.5 * ((F[i * pp + j] + U[i * pp + j]) + (F[j * pp + i] + U[j * pp + i]));
        mul(n, ns, pp, Ts, Ws, TW);
        mul(n, pp, pp, TW, ZWMt, X);
        for (I i = 0; i < n * pp; i++) K[i] += X[i];
    }
    free(mem);
    return t;
}
