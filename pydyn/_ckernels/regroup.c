/* This file is part of pydyn.
 *
 * Kernels of the default mode that take the same sums and products as the code they replace in a faster order (pydyn.reflapack.regroup()):
 * a port of matlab/kalman/likelihood/kalman_filter.m and missing_observations_kalman_filter.m from Dynare 7.2
 * (Copyright (C) 2004-2026 Dynare Team, https://www.dynare.org), modified in 2026.
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the
 * GNU General Public License as published by the Free Software Foundation, either version 3 of the
 * License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
 * GNU General Public License (file LICENSE) for details.
 *
 * NOT bit for bit with the Python code (the other files are): products run over the state variables only (a column of T that is zero
 * takes part in none), one triangle of a symmetric result is computed, F is inverted by Cholesky's method, and multiply-adds are fused
 * where the processor can.  The results differ from the definition in kalman.py by rounding; every test and decision (kalman_tol,
 * riccati_tol, info codes) is the definition's, and whatever is unusual is handed back to it.  tests/test_regroup_kalman.py compares.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__GNUC__) && defined(__x86_64__)
#include <immintrin.h>
#define RG_X86 1
#endif

typedef int64_t bint;

/* ---------------------------------------------------------------------------------------------------------------------
 * C = S + s * A * B for s = 1 or -1 (S = NULL: zero): C, S m x p with rows ldc, lds apart; A m x n, element (i, k) at A[i * am + k * an];
 * B n x p with rows ldb apart.  Every element is one running sum over k.  upper: only the elements on and above the diagonal are wanted
 * (others may be written too).  A tile of 4 rows stays in registers while k runs.  C must not overlap A or B; C = S is allowed. */
typedef void (*core_t)(bint m, bint n, bint p, double s, const double *A, bint am, bint an, const double *B, bint ldb, const double *S,
                       bint lds, double *C, bint ldc, int upper);

static void core_c(bint m, bint n, bint p, double s, const double *A, bint am, bint an, const double *B, bint ldb, const double *S,
                   bint lds, double *C, bint ldc, int upper)
{
    for (bint i = 0; i < m; i++) {
        double *c = C + i * ldc;
        for (bint j = upper ? i : 0; j < p; j++) c[j] = S ? S[i * lds + j] : 0.0;
        for (bint k = 0; k < n; k++) {
            const double x = s * A[i * am + k * an], *b = B + k * ldb;
            for (bint j = upper ? i : 0; j < p; j++) c[j] += x * b[j];
        }
    }
}

#ifdef RG_X86
#define T512 __attribute__((target("avx512f")))
#define T256 __attribute__((target("avx2,fma")))

/* columns j .. j+8nv-1 (the last vector under mask) of the rows i .. i+R-1 */
#define TILE512(R, NV)                                                                                                             \
    do {                                                                                                                           \
        __m512d c[4][2];                                                                                                           \
        for (int r = 0; r < R; r++) for (int u = 0; u < NV; u++)                                                                   \
            c[r][u] = S ? _mm512_maskz_loadu_pd(u == NV - 1 ? mk : 0xff, S + (i + r) * lds + j + 8 * u) : _mm512_setzero_pd();     \
        const double *a = A + i * am, *b = B + j;                                                                                  \
        for (bint k = 0; k < n; k++, a += an, b += ldb) {                                                                          \
            __m512d y[2];                                                                                                          \
            for (int u = 0; u < NV; u++) y[u] = u == NV - 1 ? _mm512_maskz_loadu_pd(mk, b + 8 * u) : _mm512_loadu_pd(b + 8 * u);   \
            for (int r = 0; r < R; r++) {                                                                                          \
                const __m512d x = _mm512_set1_pd(a[r * am]);                                                                       \
                for (int u = 0; u < NV; u++)                                                                                       \
                    c[r][u] = neg ? _mm512_fnmadd_pd(x, y[u], c[r][u]) : _mm512_fmadd_pd(x, y[u], c[r][u]);                        \
            }                                                                                                                      \
        }                                                                                                                          \
        for (int r = 0; r < R; r++) for (int u = 0; u < NV; u++)                                                                   \
            _mm512_mask_storeu_pd(C + (i + r) * ldc + j + 8 * u, u == NV - 1 ? mk : 0xff, c[r][u]);                                \
    } while (0)

#define ROWS512(R)                                                                                                                 \
    do {                                                                                                                           \
        bint j = upper ? i & ~(bint)7 : 0;                                                                                         \
        while (j < p) {                                                                                                            \
            const bint left = p - j;                                                                                               \
            if (left > 8) {                                                                                                        \
                const __mmask8 mk = left >= 16 ? 0xff : (__mmask8)((1u << (left - 8)) - 1);                                        \
                TILE512(R, 2);                                                                                                     \
                j += 16;                                                                                                           \
            } else {                                                                                                               \
                const __mmask8 mk = left == 8 ? 0xff : (__mmask8)((1u << left) - 1);                                               \
                TILE512(R, 1);                                                                                                     \
                j += 8;                                                                                                            \
            }                                                                                                                      \
        }                                                                                                                          \
    } while (0)

T512 __attribute__((optimize("O3"))) static void core_512(bint m, bint n, bint p, double s, const double *A, bint am, bint an, const double *B, bint ldb, const double *S,
                          bint lds, double *C, bint ldc, int upper)
{
    const int neg = s < 0;
    bint i = 0;
    for (; i + 4 <= m; i += 4) ROWS512(4);
    switch (m - i) {                            /* a constant number of rows in each call: the loops over them unroll */
    case 3: ROWS512(3); break;
    case 2: ROWS512(2); break;
    case 1: ROWS512(1); break;
    }
}

#define TILE256(R, NV)                                                                                                             \
    do {                                                                                                                           \
        __m256d c[4][2];                                                                                                           \
        for (int r = 0; r < R; r++) for (int u = 0; u < NV; u++)                                                                   \
            c[r][u] = S ? _mm256_loadu_pd(S + (i + r) * lds + j + 4 * u) : _mm256_setzero_pd();                                    \
        const double *a = A + i * am, *b = B + j;                                                                                  \
        for (bint k = 0; k < n; k++, a += an, b += ldb)                                                                            \
            for (int r = 0; r < R; r++) {                                                                                          \
                const __m256d x = _mm256_broadcast_sd(a + r * am);                                                                 \
                for (int u = 0; u < NV; u++) {                                                                                     \
                    const __m256d y = _mm256_loadu_pd(b + 4 * u);                                                                  \
                    c[r][u] = neg ? _mm256_fnmadd_pd(x, y, c[r][u]) : _mm256_fmadd_pd(x, y, c[r][u]);                              \
                }                                                                                                                  \
            }                                                                                                                      \
        for (int r = 0; r < R; r++) for (int u = 0; u < NV; u++) _mm256_storeu_pd(C + (i + r) * ldc + j + 4 * u, c[r][u]);         \
    } while (0)

#define ROWS256(R)                                                                                                                 \
    do {                                                                                                                           \
        bint j = upper ? i & ~(bint)3 : 0;                                                                                         \
        for (; j + 8 <= p; j += 8) TILE256(R, 2);                                                                                  \
        for (; j + 4 <= p; j += 4) TILE256(R, 1);                                                                                  \
        for (; j < p; j++)                                                                                                         \
            for (int r = 0; r < R; r++) {                                                                                          \
                double c = S ? S[(i + r) * lds + j] : 0.0;                                                                         \
                const double *a = A + (i + r) * am;                                                                                \
                for (bint k = 0; k < n; k++) c = __builtin_fma(neg ? -a[k * an] : a[k * an], B[k * ldb + j], c);                   \
                C[(i + r) * ldc + j] = c;                                                                                          \
            }                                                                                                                      \
    } while (0)

T256 __attribute__((optimize("O3"))) static void core_256(bint m, bint n, bint p, double s, const double *A, bint am, bint an, const double *B, bint ldb, const double *S,
                          bint lds, double *C, bint ldc, int upper)
{
    const int neg = s < 0;
    bint i = 0;
    for (; i + 4 <= m; i += 4) ROWS256(4);
    switch (m - i) {                            /* a constant number of rows in each call: the loops over them unroll */
    case 3: ROWS256(3); break;
    case 2: ROWS256(2); break;
    case 1: ROWS256(1); break;
    }
}
#endif

static int rg_level = -1;                       /* 2: AVX-512, 1: AVX2 with FMA, 0: plain C */

static core_t rg_core(void)
{
#ifdef RG_X86
    if (rg_level < 0) {
        __builtin_cpu_init();
        rg_level = __builtin_cpu_supports("avx512f") ? 2 : (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
    }
    return rg_level == 2 ? core_512 : rg_level == 1 ? core_256 : core_c;
#else
    return core_c;
#endif
}

/* the level in use; most >= 0 (tests): use at most this level from now on, -2: what the processor has */
int pydyn_rg_level(int most)
{
    if (most != -1) rg_level = -1;
    rg_core();
    if (rg_level < 0) rg_level = 0;
    if (most >= 0 && most < rg_level) rg_level = most;
    return rg_level;
}

/* for the tests */
void pydyn_rg_matmul(bint m, bint n, bint p, double s, const double *A, bint am, bint an, const double *B, bint ldb, const double *S,
                     bint lds, double *C, bint ldc, int upper)
{
    rg_core()(m, n, p, s, A, am, an, B, ldb, S, lds, C, ldc, upper);
}

/* The inverse (both triangles, rows ld apart) and the determinant of a positive definite F (k x k, C order, lower triangle read) by Cholesky's method;
 * L: the inverse of the lower triangular factor, rows ld apart, zeros above the diagonal.  1 when the reciprocal condition number (1-norm, from the inverse itself, hence at most LAPACK's estimate) is at
 * least tol; 0 otherwise, and for anything that is not positive definite, finite and of moderate determinant: the caller then decides as
 * Dynare does. */
static int chol_inverse(bint k, const double *F, double tol, double *det, double *iF, bint ld, double *L)
{
    double d = 1.0, na = 0.0, nb = 0.0;
    for (bint j = 0; j < k; j++) {
        double s = F[j * k + j];
        for (bint q = 0; q < j; q++) s -= L[j * ld + q] * L[j * ld + q];
        if (!(s > 0 && s < INFINITY)) return 0;
        d *= s;
        const double c = sqrt(s);
        L[j * ld + j] = c;
        for (bint i = j + 1; i < k; i++) L[j * ld + i] = 0.0;
        for (bint i = j + 1; i < k; i++) {
            double t = F[i * k + j];
            for (bint q = 0; q < j; q++) t -= L[i * ld + q] * L[j * ld + q];
            L[i * ld + j] = t / c;
        }
    }
    if (!(d > 1e-290 && d < 1e290)) return 0;
    for (bint j = 0; j < k; j++) {                          /* L = inv(L) */
        L[j * ld + j] = 1.0 / L[j * ld + j];
        for (bint i = j + 1; i < k; i++) {
            double t = 0.0;
            for (bint q = j; q < i; q++) t -= L[i * ld + q] * L[q * ld + j];
            L[i * ld + j] = t / L[i * ld + i];
        }
    }
    for (bint i = 0; i < k; i++)                            /* L' L */
        for (bint j = i; j < k; j++) {
            double t = 0.0;
            for (bint q = j; q < k; q++) t += L[q * ld + i] * L[q * ld + j];
            iF[i * ld + j] = iF[j * ld + i] = t;
        }
    for (bint j = 0; j < k; j++) {
        double sa = 0.0, sb = 0.0;
        for (bint i = 0; i < k; i++) { sa += fabs(i >= j ? F[i * k + j] : F[j * k + i]); sb += fabs(iF[j * ld + i]); }
        if (sa > na) na = sa;
        if (sb > nb) nb = sb;
    }
    *det = d;
    return 1.0 / (na * nb) >= tol;
}

/* The second attempt of kalman_filter.m when the condition number of F is too large: the same on the correlation matrix F ./ (sig * sig'), if no
 * variance is below tol.  Fs: work, k x k.  (Where Dynare's estimate for F itself still passes, its result and this one are the same number.) */
static int scaled_inverse(bint k, const double *F, double tol, double *det, double *iF, bint ld, double *L, double *Fs)
{
    double d = 1.0;
    for (bint i = 0; i < k; i++) {
        const double f = F[i * k + i];
        if (!(f >= tol && f < INFINITY)) return 0;
        d *= f;
    }
    for (bint i = 0; i < k; i++) for (bint j = 0; j <= i; j++) Fs[i * k + j] = F[i * k + j] / (sqrt(F[i * k + i]) * sqrt(F[j * k + j]));
    if (!chol_inverse(k, Fs, tol, det, iF, ld, L)) return 0;
    *det *= d;
    if (!(*det > 1e-290 && *det < 1e290)) return 0;
    for (bint i = 0; i < k; i++) for (bint j = 0; j < k; j++) {
        const double sj = sqrt(F[j * k + j]);
        L[i * ld + j] /= sj;
        iF[i * ld + j] /= sqrt(F[i * k + i]) * sj;
    }
    return 1;
}

/* u = L v (L lower triangular); u' u */
static double whiten(bint k, const double *L, bint ld, const double *v, double *u)
{
    double q = 0.0;
    for (bint i = 0; i < k; i++) {
        double t = 0.0;
        for (bint j = 0; j <= i; j++) t += L[i * ld + j] * v[j];
        u[i] = t;
        q += t * t;
    }
    return q;
}

/* kalman.py kalman_filter without rescale: the arguments, the outputs and the return values 0 and 2 of pydyn_kalman_filter (kalman.c)
 * except that a forecast-error variance that needs the Python code gives 3 without more: the caller runs pydyn_kalman_filter.
 * The state vector is reordered: first the ns variables with a non-zero column in T, then the others.  With Ts these columns of T, L L' = F,
 * W = inv(L) P(z, :), u = inv(L) v, the products K P(z, :) = W' W, K v = W' u and v' inv(F) v = u' u:
 *   P(t+1) = Ts (P - W' W)(s, s) Ts' + QQ,   a(t+1) = Ts (a + W' u)(s);
 * the gain K itself is needed for the riccati_tol test only.  (One triangle of P - K P(z, :) alone would be two to three times less accurate than
 * the full product when F is badly conditioned; W' W is ten times more accurate.)
 * P holds its upper triangle only (F, K and the block (s, s) are read from it). */
int pydyn_rg_kalman_filter(int pp, int smpl, int n_, const double *Y, const double *a0, const double *P0, const double *T, const double *QQ0,
                           const double *H, const int64_t *z, const unsigned char *obs, int no_more_missing, double kalman_tol,
                           double riccati_tol, double *det, double *q, int64_t *kk, int *t_steady, const double *QQpath, int steady_from)
{
    const core_t core = rg_core();
    const bint n = n_, nn = n * n, pq = pp > 0 ? pp : 1, ld = (n + 7) & ~(bint)7, lp = (pq + 7) & ~(bint)7;
    char *mem = (char *)malloc(sizeof(double) * (size_t)(6 * n * ld + 4 * pq * ld + 2 * pq * pq + 2 * pq * lp + 2 * n + 2 * pq + 16)
                               + sizeof(bint) * (size_t)(2 * n + 3 * pq + 4) + 64);
    if (!mem) return 3;
    double *P = (double *)(((uintptr_t)mem + 63) & ~(uintptr_t)63), *X = P + n * ld, *Ts = X + n * ld, *TsT = Ts + n * ld;
    double *Y1 = TsT + n * ld, *Q = Y1 + n * ld, *Pr = Q + n * ld, *Wm = Pr + pq * ld, *Kt = Wm + pq * ld, *oldK = Kt + pq * ld;
    double *iF = oldK + pq * ld, *L = iF + pq * lp, *F = L + pq * lp;
    double *a = F + 2 * pq * pq, *as = a + n, *v = as + n, *u = v + pq;
    bint *pos = (bint *)(u + pq), *ord = pos + n, *zo = ord + n, *di = zo + pq, *zt = di + pq;
    int notsteady = 1, F_singular = 1, first = 1, status = 0, t = 0;
    bint ns = 0, k = pp;
    for (bint j = 0; j < n; j++) {
        int nz = 0;
        for (bint i = 0; i < n && !nz; i++) nz = T[i * n + j] != 0.0;
        pos[j] = nz ? ns : -1;
        if (nz) ord[ns++] = j;
    }
    for (bint j = 0, e = ns; j < n; j++) if (pos[j] < 0) { pos[j] = e; ord[e++] = j; }
    for (bint i = 0; i < pp; i++) { zo[i] = pos[z[i]]; di[i] = i; zt[i] = zo[i]; }
    for (bint i = 0; i < n; i++) {
        a[i] = a0[ord[i]];
        for (bint j = 0; j < n; j++) {
            const bint r = ord[i], c = ord[j];
            P[i * ld + j] = obs ? (r >= c ? P0[r * n + c] : P0[c * n + r]) : 0.5 * (P0[r * n + c] + P0[c * n + r]);
        }
        for (bint j = 0; j < ns; j++) TsT[j * ld + i] = Ts[i * ld + j] = T[ord[i] * n + ord[j]];
    }
    for (int s = 0; s < smpl; s++) { det[s] = 0.0; q[s] = 0.0; kk[s] = 0; }
    *t_steady = smpl;
    while (notsteady && t < smpl) {
        if (t == 0 || QQpath) {
            const double *QQ = QQpath ? QQpath + (size_t)(t + 1) * nn : QQ0;
            for (bint i = 0; i < n; i++) for (bint j = 0; j < n; j++) {
                const bint r = ord[i], c = ord[j];
                Q[i * ld + j] = 0.5 * (QQ[r * n + c] + QQ[c * n + r]);
            }
        }
        if (obs) {
            k = 0;
            for (bint i = 0; i < pp; i++) if (obs[(bint)t * pp + i]) { di[k] = i; zt[k] = zo[i]; k++; }
        }
        for (bint i = 0; i < ns; i++) as[i] = a[i];
        if (k) {
            for (bint i = 0; i < k; i++) {
                const bint c = zt[i];
                double *r = Pr + i * ld;                               /* P(z, :) */
                for (bint j = 0; j < c; j++) r[j] = P[j * ld + c];
                for (bint j = c; j < n; j++) r[j] = P[c * ld + j];
                v[i] = Y[di[i] * smpl + t] - a[c];
                for (bint j = 0; j <= i; j++) F[i * k + j] = r[zt[j]] + H[di[i] * pp + di[j]];
            }
            if (!chol_inverse(k, F, kalman_tol, &det[t], iF, lp, L) && !scaled_inverse(k, F, kalman_tol, &det[t], iF, lp, L, F + pq * pq)) {
                status = 3;
                goto done;
            }
            F_singular = 0;
            kk[t] = k;
            q[t] = whiten(k, L, lp, v, u);
            core(k, k, n, 1.0, L, lp, 1, Pr, ld, NULL, 0, Wm, ld, 0);                     /* W = inv(L) P(z, :) */
            core(ns, k, ns, -1.0, Wm, 1, ld, Wm, ld, P, ld, X, ld, 1);                    /* (P - W' W)(s, s) */
            core(1, k, ns, 1.0, u, 0, 1, Wm, ld, as, 0, as, 0, 0);
        } else
            for (bint i = 0; i < ns; i++) for (bint j = i; j < ns; j++) X[i * ld + j] = P[i * ld + j];
        for (bint i = 1; i < ns; i++) for (bint j = 0; j < i; j++) X[i * ld + j] = X[j * ld + i];
        core(n, ns, ns, 1.0, Ts, ld, 1, X, ld, NULL, 0, Y1, ld, 0);
        core(n, ns, n, 1.0, Y1, ld, 1, TsT, ld, Q, ld, P, ld, 1);
        core(1, ns, n, 1.0, as, 0, 1, TsT, ld, NULL, 0, a, 0, 0);
        if (k && (!obs || t >= no_more_missing) && t >= steady_from) {      /* notsteady = max |K - oldK| > riccati_tol */
            core(k, k, n, 1.0, iF, lp, 1, Pr, ld, NULL, 0, Kt, ld, 0);                    /* K' = inv(F) P(z, :) */
            if (!first) {
                double mx = 0.0;
                int nan = 0;
                for (bint i = 0; i < k; i++) for (bint j = 0; j < n; j++) {
                    const double d = fabs(Kt[i * ld + j] - oldK[i * ld + j]);
                    if (d > mx) mx = d;
                    nan |= d != d;
                }
                notsteady = !nan && mx > riccati_tol;
            }
            double *x = oldK; oldK = Kt; Kt = x;
            first = 0;
        }
        t++;
    }
    if (F_singular) { status = 2; goto done; }
    *t_steady = t;
    for (int s = t; s < smpl; s++) {                                        /* steady-state gain */
        for (bint i = 0; i < pp; i++) v[i] = Y[i * smpl + s] - a[zo[i]];
        q[s] = whiten(pp, L, lp, v, u);
        core(1, pp, ns, 1.0, u, 0, 1, Wm, ld, a, 0, as, 0, 0);
        core(1, ns, n, 1.0, as, 0, 1, TsT, ld, NULL, 0, a, 0, 0);
    }
done:
    free(mem);
    return status;
}

/* Gaussian elimination with partial pivoting of A x = b (k x k, k <= 4, A[i][j]); x in b.  0 when a pivot is zero or not finite. */
static int small_solve(int k, double A[4][4], double *b)
{
    for (int j = 0; j < k; j++) {
        int p = j;
        for (int i = j + 1; i < k; i++) if (fabs(A[i][j]) > fabs(A[p][j])) p = i;
        if (!(fabs(A[p][j]) > 0 && fabs(A[p][j]) < INFINITY)) return 0;
        if (p != j) {
            for (int q = j; q < k; q++) { const double t = A[j][q]; A[j][q] = A[p][q]; A[p][q] = t; }
            const double t = b[j]; b[j] = b[p]; b[p] = t;
        }
        for (int i = j + 1; i < k; i++) {
            const double l = A[i][j] / A[j][j];
            for (int q = j + 1; q < k; q++) A[i][q] -= l * A[j][q];
            b[i] -= l * b[j];
        }
    }
    for (int i = k - 1; i >= 0; i--) {
        for (int q = i + 1; q < k; q++) b[i] -= A[i][q] * b[q];
        b[i] /= A[i][i];
    }
    return 1;
}

/* kalman._lyap_backsub: X = S X S' + B, S (m x m, column-major) quasi upper triangular, B symmetric (C order, row i read up to column i);
 * X: m x m, C order.  The same backward substitution over the columns; the linear systems of a column, (I - s S) x = b, are quasi upper triangular
 * too and are solved as such, block by block, where the Python code factorises them as full matrices.  w: work, 4 m.  0, or 1 when a
 * system is singular (the Python code decides). */
static int lyap_solve(core_t core, bint m, const double *S, const double *B, double *X, int exact_zero, double cthr, double *w)
{
#define SS(i_, j_) S[(j_) * m + (i_)]
    double *w1 = w + m, *f = w1 + m, *g = f + m;
    memset(X, 0, sizeof(double) * (size_t)(m * m));
    bint i = m - 1;
    while (i >= 0) {
        const double sub = i > 0 ? SS(i, i - 1) : 0.0;
        const int two = i > 0 && !(exact_zero ? sub == 0 : fabs(sub) < cthr);
        const bint nr = m - i - 1, r = i + 1, i1 = i - 1;
        const double sa = SS(i, i), sb = two ? sub : 0.0, sc = two ? SS(i1, i) : 0.0, sd = two ? SS(i1, i1) : 0.0;
        for (bint j = 0; j < r; j++) f[j] = B[(j > i ? j : i) * m + (j > i ? i : j)];
        if (two) for (bint j = 0; j < r; j++) g[j] = B[(j > i1 ? j : i1) * m + (j > i1 ? i1 : j)];
        if (nr) {
            /* f += S(r, :) * (X(:, i+1:) * S(i, i+1:)') + S(r, i+1:) * (sa * X(i+1:, i) + sb * X(i+1:, i-1)) */
            const double *Xi = X + i * m, *Xj = two ? X + i1 * m : X;
            core(1, nr, m, 1.0, &SS(i, r), 0, m, X + r * m, m, NULL, 0, w, 0, 0);
            for (bint j = r; j < m; j++) w[j] += two ? sa * Xi[j] + sb * Xj[j] : sa * Xi[j];
            core(1, m, r, 1.0, w, 0, 1, S, m, f, 0, f, 0, 0);
            if (two) {
                core(1, nr, m, 1.0, &SS(i1, r), 0, m, X + r * m, m, NULL, 0, w1, 0, 0);
                for (bint j = r; j < m; j++) w1[j] += sd * Xj[j] + sc * Xi[j];
                core(1, m, r, 1.0, w1, 0, 1, S, m, g, 0, g, 0, 0);
            }
        }
        for (bint e = i; e >= 0;) {                       /* backward over the diagonal blocks b..e of S */
            const bint b = e > 0 && SS(e, e - 1) != 0 ? e - 1 : e;
            const int s = (int)(e - b + 1), k = two ? 2 * s : s;
            double A[4][4], x[4], v[4];
            for (int p = 0; p < s; p++) for (int q = 0; q < s; q++) {
                const double sv = SS(b + p, b + q), one = p == q ? 1.0 : 0.0;
                A[p][q] = one - sv * sa;
                if (two) { A[p][s + q] = -(sv * sb); A[s + p][q] = -(sv * sc); A[s + p][s + q] = one - sv * sd; }
            }
            for (int p = 0; p < s; p++) { x[p] = f[b + p]; if (two) x[s + p] = g[b + p]; }
            if (!small_solve(k, A, x)) return 1;
            for (int p = 0; p < s; p++) { f[b + p] = x[p]; if (two) g[b + p] = x[s + p]; }
            if (b) {
                for (int p = 0; p < s; p++) v[p] = two ? sa * x[p] + sb * x[s + p] : sa * x[p];
                core(1, s, b, 1.0, v, 0, 1, S + b * m, m, f, 0, f, 0, 0);
                if (two) {
                    for (int p = 0; p < s; p++) v[p] = sc * x[p] + sd * x[s + p];
                    core(1, s, b, 1.0, v, 0, 1, S + b * m, m, g, 0, g, 0, 0);
                }
            }
            e = b - 1;
        }
        for (bint j = 0; j <= i; j++) X[i * m + j] = X[j * m + i] = f[j];
        if (two) for (bint j = 0; j <= i1; j++) X[i1 * m + j] = X[j * m + i1] = g[j];
        i -= two ? 2 : 1;
    }
    return 0;
#undef SS
}

/* a symmetric up to rounding? */
static int symmetric(bint n, const double *b, bint b0, bint b1)
{
    double mx = 0.0, d = 0.0;
    for (bint i = 0; i < n; i++) for (bint j = 0; j <= i; j++) {
        const double x = b[i * b0 + j * b1], y = b[j * b0 + i * b1], e = fabs(x - y);
        if (fabs(x) > mx) mx = fabs(x);
        if (!(e <= d)) d = e;
    }
    return d <= 1e-12 * mx;                     /* (false with a NaN) */
}

/* kalman._lyap_backsub(ST, B, nk): strides in elements; X (n x n, C order) is zero outside the trailing block */
int pydyn_rg_lyap_backsub(int n_, int nk_, const double *ST, int64_t s0, int64_t s1, const double *Bm, int64_t b0, int64_t b1, double *X,
                          int exact_zero, double cthr)
{
    const bint n = n_, nk = nk_, m = n - nk;
    if (!symmetric(m, Bm + nk * (b0 + b1), b0, b1)) return 1;
    double *w = (double *)malloc(sizeof(double) * (size_t)(3 * m * m + 4 * m + 1)), *S = w + 4 * m, *B = S + m * m, *x = B + m * m;
    if (!w) return 1;
    for (bint i = 0; i < m; i++) for (bint j = 0; j < m; j++) {
        S[j * m + i] = ST[(nk + i) * s0 + (nk + j) * s1];
        B[i * m + j] = 0.5 * (Bm[(nk + i) * b0 + (nk + j) * b1] + Bm[(nk + j) * b0 + (nk + i) * b1]);
    }
    const int st = lyap_solve(rg_core(), m, S, B, x, exact_zero, cthr, w);
    if (!st) {
        memset(X, 0, sizeof(double) * (size_t)(n * n));
        for (bint i = 0; i < m; i++) memcpy(X + (nk + i) * n + nk, x + i * m, sizeof(double) * (size_t)m);
    }
    free(w);
    return st;
}

/* kalman.lyapunov_symm for n >= 2, given its Schur step (U, T column-major, k roots left out): x (n x n, C order) = U2 X U2'; b symmetric, strides in
 * elements.  0, or 1 when the Python code has to run. */
int pydyn_rg_lyapunov(int n_, int k_, const double *U, const double *T, const double *b, int64_t b0, int64_t b1, double cthr, double *x)
{
    const core_t core = rg_core();
    const bint n = n_, k = k_, m = n - k;
    if (m == 0) { memset(x, 0, sizeof(double) * (size_t)(n * n)); return 0; }
    if (!symmetric(n, b, b0, b1)) return 1;
    double *w = (double *)malloc(sizeof(double) * (size_t)(2 * m * m + 2 * n * m + n * n + m * m + 4 * m));
    if (!w) return 1;
    double *S = w + 4 * m, *B = S + m * m, *X = B + m * m, *t = X + m * m, *Ut = t + n * m, *b_ = Ut + n * m;
    const double *U2 = U + k * n;                                               /* rows of U2' */
    for (bint j = 0; j < m; j++) for (bint i = 0; i < m; i++) S[j * m + i] = T[(k + j) * n + k + i];
    for (bint i = 0; i < n; i++) for (bint j = 0; j < m; j++) Ut[i * m + j] = U2[j * n + i];         /* rows of U2 */
    for (bint i = 0; i < n; i++) for (bint j = 0; j < n; j++) b_[i * n + j] = 0.5 * (b[i * b0 + j * b1] + b[j * b0 + i * b1]);
    core(m, n, n, 1.0, U2, n, 1, b_, n, NULL, 0, t, n, 0);                       /* U2' b, m x n */
    core(m, n, m, 1.0, t, n, 1, Ut, m, NULL, 0, B, m, 0);                        /* (U2' b) U2 */
    const int st = lyap_solve(core, m, S, B, X, 0, cthr, w);
    if (!st) {
        core(n, m, m, 1.0, Ut, m, 1, X, m, NULL, 0, t, m, 0);                    /* U2 X, n x m */
        core(n, m, n, 1.0, t, m, 1, U2, n, NULL, 0, x, n, 1);
        for (bint i = 1; i < n; i++) for (bint j = 0; j < i; j++) x[i * n + j] = x[j * n + i];
    }
    free(w);
    return st;
}

int pydyn_rg_pinf_pstar(int np, int k, int pp, int ncol, const int64_t *mf, const double *T, const double *R, const double *Q, const int64_t *col,
                        double threshold, double *Pstar, double *Pinf);
int pydyn_rg_diffuse_stage(int uni, int n, int pp, int smpl, const double *Y, double *a, double *Pinf, double *Pstar, const double *T,
                           const double *QQ, const double *H, const int64_t *z, const unsigned char *obs, double kalman_tol, double dtol,
                           double log2pi, double *dlik, int *s);

/* perturbation.c and kalman.c */
int pydyn_schur_sorted(int n, const double *a, int64_t s0, int64_t s1, double threshold, double *U, double *T, int *k);
int pydyn_kalman_lik(int pp, int smpl, int ts, int start, const double *det, const double *q, const int64_t *kk, double log2pi, double *lik,
                     double *LIK);

/* The plain case of Estimation._minus_loglik (dsge_likelihood.m) after the first-order solution y = G y(-1) + H u (ng variables, nu shocks, C order):
 * T = G(r, r), R = H(r, :), QQ = R Q R', P0 = lyapunov_symm(T, QQ) (harvey > 0: harvey * I, lik_init = 2), the data minus the steady state of the
 * observed variables (od; its log with loglinear), the filter from a = 0 (a0r NULL) or a = T a0r, the densities and minus their sum after the presample.
 * data: smpl x pp.  keep: the Schur step of the last call (2 + 3 n^2 numbers, keep[0] = 0 at first), used again for the same T.
 * dp not NULL: lik_init = 3 with kalman_algo 0 or 3: compute_Pinf_Pstar for the ncol states col, the diffuse stage (observation by observation when the
 * multivariate one meets a singular variance), then the filter; *dp: its periods, dtol: diffuse_kalman_tol.
 * Returns 0; 1 when the Python code has to run (whatever is not finite, a singular variance, ...), 2 when a variance that is zero but for rounding
 * decides (the evaluation is then made with the definition): nothing is decided here. */
int pydyn_rg_lik(int ng_, int nu_, int n_, int pp_, int smpl, const double *G, const double *Hs, const int64_t *r, const int64_t *z,
                 const int64_t *od, const double *ys, int loglinear, const double *Q, const double *H, const double *data,
                 const unsigned char *obs, int no_more_missing, double kalman_tol, double riccati_tol, double threshold, double cthr,
                 double harvey, int presample, double log2pi, double *keep, double *lik, double *LIK, const double *a0r,
                 int *dp, int ncol, const int64_t *col, double dtol)
{
    const core_t core = rg_core();
    const bint ng = ng_, nu = nu_, n = n_, pp = pp_, nn = n * n;
    int st = 1, ts = 0, d = 0;
    double *w = (double *)malloc(sizeof(double) * (size_t)((dp ? 6 : 3) * nn + n + 3 * n * nu + n + (pp + 3) * (bint)smpl + 8));
    if (!w) return 1;
    double *T = w, *QQ = T + nn, *P = QQ + nn, *R = P + nn, *Rt = R + n * nu, *RQ = Rt + n * nu, *a = RQ + n * nu, *Y = a + n;
    double *det = Y + pp * smpl, *q = det + smpl;
    int64_t *kk = (int64_t *)(q + smpl);
    double *Pinf = (double *)(kk + smpl), *P0 = Pinf + nn, *Pi0 = P0 + nn, *as = Pi0 + nn;
    for (bint i = 0; i < n; i++) {
        const double *g = G + r[i] * ng, *h = Hs + r[i] * nu;
        a[i] = 0.0;
        for (bint j = 0; j < n; j++) { const double x = g[r[j]]; if (!isfinite(x)) goto done; T[i * n + j] = x; }
        for (bint j = 0; j < nu; j++) { const double x = h[j]; if (!isfinite(x)) goto done; Rt[j * n + i] = R[i * nu + j] = x; }
    }
    core(n, nu, nu, 1.0, R, nu, 1, Q, nu, NULL, 0, RQ, nu, 0);
    core(n, nu, n, 1.0, RQ, nu, 1, Rt, n, NULL, 0, QQ, n, 1);
    for (bint i = 1; i < n; i++) for (bint j = 0; j < i; j++) QQ[i * n + j] = QQ[j * n + i];
    if (dp) {
        if (pydyn_rg_pinf_pstar(n_, nu_, pp_, ncol, z, T, R, Q, col, threshold, P, Pinf)) goto done;
    } else if (harvey > 0) {
        for (bint i = 0; i < nn; i++) P[i] = 0.0;
        for (bint i = 0; i < n; i++) P[i * n + i] = harvey;
    } else {
        double *Tk = keep + 2, *U = Tk + nn, *S = U + nn;
        if (n < 2) goto done;
        if (keep[0] != 1.0 || memcmp(Tk, T, sizeof(double) * (size_t)nn)) {
            int k = 0;
            keep[0] = 0.0;
            if (pydyn_schur_sorted(n_, T, n, 1, threshold, U, S, &k)) goto done;
            memcpy(Tk, T, sizeof(double) * (size_t)nn);
            keep[1] = k; keep[0] = 1.0;
        }
        if (pydyn_rg_lyapunov(n_, (int)keep[1], U, S, QQ, n, 1, cthr, P)) goto done;
        for (bint i = 0; i < nn; i++) if (!isfinite(P[i])) goto done;
    }
    for (bint i = 0; i < pp; i++) {
        double c = ys[od[i]];
        if (loglinear) { if (!(c > 0)) goto done; c = log(c); }
        for (bint t = 0; t < smpl; t++) Y[i * smpl + t] = data[t * pp + i] - c;
    }
    if (a0r) for (bint i = 0; i < n; i++) for (bint j = 0; j < n; j++) a[i] += T[i * n + j] * a0r[j];
    if (dp) {
        memcpy(P0, P, sizeof(double) * (size_t)nn); memcpy(Pi0, Pinf, sizeof(double) * (size_t)nn); memcpy(as, a, sizeof(double) * (size_t)n);
        int r1 = pydyn_rg_diffuse_stage(0, n_, pp_, smpl, Y, a, Pinf, P, T, QQ, H, z, obs, kalman_tol, dtol, log2pi, lik, &d);
        if (r1 == 1) {
            for (bint i = 0; i < pp; i++) for (bint j = 0; j < pp; j++) if (i != j && fabs(H[i * pp + j]) >= 1e-14) goto done;
            memcpy(P, P0, sizeof(double) * (size_t)nn); memcpy(Pinf, Pi0, sizeof(double) * (size_t)nn); memcpy(a, as, sizeof(double) * (size_t)n);
            r1 = pydyn_rg_diffuse_stage(1, n_, pp_, smpl, Y, a, Pinf, P, T, QQ, H, z, obs, kalman_tol, dtol, log2pi, lik, &d);
        }
        if (r1) { st = r1 == 2 ? 2 : 1; goto done; }
        *dp = d;
        if (d) {                                                                /* the periods after the diffuse stage */
            const bint m = smpl - d;
            for (bint i = 0; i < pp; i++) memmove(Y + i * m, Y + i * smpl + d, sizeof(double) * (size_t)m);
            if (obs) obs += (bint)d * pp;
            no_more_missing = no_more_missing > d ? no_more_missing - d : 0;
        }
    }
    const int rest = smpl - d;
    if (pydyn_rg_kalman_filter(pp_, rest, n_, Y, a, P, T, QQ, H, z, obs, no_more_missing, kalman_tol, riccati_tol, det, q, kk, &ts, NULL, 0))
        goto done;
    if (pydyn_kalman_lik(pp_, rest, ts, presample > d ? presample - d : 0, det, q, kk, log2pi, lik + d, LIK)) goto done;
    {
        double s = 0.0;
        for (int i = presample; i < d; i++) s += lik[i];
        if (d) *LIK += s;
    }
    st = !isfinite(*LIK);
done:
    free(w);
    return st;
}

/* ---------------------------------------------------------------------------------------------------------------------
 * dgges's ordering of the eigenvalues (LAPACK's dtgsen with ijob = 0, wantq false) after dgges without ordering: the selected eigenvalues are moved to
 * the top one after the other by swaps of neighbours, with the steps of LAPACK's dtgexc and dtgex2 (van Dooren's method for two 1 x 1 blocks,
 * Kagstrom's with the coupled Sylvester equation otherwise; the weak and the strong stability test with their bounds), the products and rotations of these
 * 2 x 2 to 4 x 4 problems written out instead of BLAS calls.  S, T, Z: n x n, column-major. */
static void (*l_lagv2)(double *, int *, double *, int *, double *, double *, double *, double *, double *, double *, double *);
static void (*l_lag2)(double *, int *, double *, int *, double *, double *, double *, double *, double *, double *);

void pydyn_set_scipy_lapack2(void *lagv2, void *lag2)
{
    *(void **)&l_lagv2 = lagv2; *(void **)&l_lag2 = lag2;
}

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__linux__)
#define ROT_CLONES __attribute__((target_clones("avx2", "default")))
#else
#define ROT_CLONES
#endif
#if defined(__GNUC__)
typedef double v4d __attribute__((vector_size(32), aligned(8), may_alias));
#endif

/* drot for contiguous vectors */
ROT_CLONES
static void rot(bint n, double *x, double *y, double c, double s)
{
    bint i = 0;
#if defined(__GNUC__)
    for (; i + 4 <= n; i += 4) {
        const v4d a = *(v4d *)(x + i), b = *(v4d *)(y + i);
        *(v4d *)(x + i) = c * a + s * b;
        *(v4d *)(y + i) = c * b - s * a;
    }
#endif
    for (; i < n; i++) { const double a = x[i], b = y[i]; x[i] = c * a + s * b; y[i] = c * b - s * a; }
}

/* the rotation (c, s; -s, c) (f, g)' = (r, 0)'; 0 when f or g is so large or small that dlartg would scale */
static int givens(double f, double g, double *c, double *s)
{
    const double f1 = fabs(f), g1 = fabs(g);
    if (g == 0) { *c = 1; *s = 0; return isfinite(f); }
    if (f == 0) { *c = 0; *s = 1; return isfinite(g); }
    if (!(f1 > 1e-140 && f1 < 1e140 && g1 > 1e-140 && g1 < 1e140)) return 0;
    const double r = copysign(sqrt(f * f + g * g), f);
    *c = f / r; *s = g / r;
    return 1;
}

static void rot2(double *a, double *b, double c, double s) { const double x = *a, y = *b; *a = c * x + s * y; *b = c * y - s * x; }

/* swap the eigenvalues in positions j and j + 1 (from 0); 0: rejected, nothing changed */
static int swap11(bint n, double *A, double *B, double *Z, bint j)
{
    const double eps = 1.1102230246251565e-16 * 2.0, small = 2.2250738585072014e-308 / eps;
    double *a0 = A + j * n, *a1 = a0 + n, *b0 = B + j * n, *b1 = b0 + n;
    const double A11 = a0[j], A21 = a0[j + 1], A12 = a1[j], A22 = a1[j + 1], B11 = b0[j], B21 = b0[j + 1], B12 = b1[j], B22 = b1[j + 1];
    double s11 = A11, s21 = A21, s12 = A12, s22 = A22, t11 = B11, t21 = B21, t12 = B12, t22 = B22, cr, sr, cl, sl;
    const double ta = fmax(20 * eps * sqrt(s11 * s11 + s21 * s21 + s12 * s12 + s22 * s22), small);
    const double tb = fmax(20 * eps * sqrt(t11 * t11 + t21 * t21 + t12 * t12 + t22 * t22), small);
    const double f = s22 * t11 - t22 * s11, g = s22 * t12 - t22 * s12, sa = fabs(s22) * fabs(t11), sb = fabs(s11) * fabs(t22);
    double x, y;
    if (!givens(f, g, &x, &y)) return 0;                              /* x = c, y = s: ir(1,2) = x, ir(1,1) = y, ir(2,1) = -x, ir(2,2) = y */
    cr = y; sr = -x;
    rot2(&s11, &s12, cr, sr); rot2(&s21, &s22, cr, sr);
    rot2(&t11, &t12, cr, sr); rot2(&t21, &t22, cr, sr);
    if (!(sa >= sb ? givens(s11, s21, &cl, &sl) : givens(t11, t21, &cl, &sl))) return 0;
    rot2(&s11, &s21, cl, sl); rot2(&s12, &s22, cl, sl);
    rot2(&t11, &t21, cl, sl); rot2(&t12, &t22, cl, sl);
    if (!(fabs(s21) <= ta && fabs(t21) <= tb)) return 0;              /* weak test */
    /* strong test: the Frobenius norms of A - LI S IR' and B - LI T IR' */
#define BACK(e11, e21, e12, e22, S11, S21, S12, S22, tol_) do { \
        double p11 = S11, p21 = S21, p12 = S12, p22 = S22, d; \
        rot2(&p11, &p21, cl, -sl); rot2(&p12, &p22, cl, -sl); rot2(&p11, &p12, cr, -sr); rot2(&p21, &p22, cr, -sr); \
        d = sqrt((e11 - p11) * (e11 - p11) + (e21 - p21) * (e21 - p21) + (e12 - p12) * (e12 - p12) + (e22 - p22) * (e22 - p22)); \
        if (!(d <= tol_)) return 0; } while (0)
    BACK(A11, A21, A12, A22, s11, s21, s12, s22, ta);
    BACK(B11, B21, B12, B22, t11, t21, t12, t22, tb);
#undef BACK
    rot(j + 2, a0, a1, cr, sr);
    rot(j + 2, b0, b1, cr, sr);
    for (bint q = j; q < n; q++) { rot2(&A[q * n + j], &A[q * n + j + 1], cl, sl); rot2(&B[q * n + j], &B[q * n + j + 1], cl, sl); }
    a0[j + 1] = 0.0; b0[j + 1] = 0.0;
    rot(n, Z + j * n, Z + (j + 1) * n, cr, sr);
    return 1;
}

/* ---- blocks of sizes n1, n2 (not both 1): 4 x 4 work matrices M[row][column] ---- */
typedef double m4[4][4];

static void mul4(int m, const m4 A, const m4 B, int ta, int tb, m4 C)            /* C = op(A) op(B) */
{
    m4 R;
    for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) {
        double t = 0.0;
        for (int k = 0; k < m; k++) t += (ta ? A[k][i] : A[i][k]) * (tb ? B[j][k] : B[k][j]);
        R[i][j] = t;
    }
    memcpy(C, R, sizeof(m4));
}

/* Householder QR of the first k columns of A (m x k): A = Q R; Q m x m, A is overwritten by R (zeros below the diagonal) */
static void qr4(int m, int k, m4 A, m4 Q)
{
    for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) Q[i][j] = i == j;
    for (int c = 0; c < k && c < m - 1; c++) {
        double v[4], s = 0.0;
        for (int i = c + 1; i < m; i++) s += A[i][c] * A[i][c];
        if (s == 0) continue;
        const double a = A[c][c], r = -copysign(sqrt(a * a + s), a), u = a - r, tau = -u / r;           /* H = I - tau v v', v(c) = 1 */
        v[c] = 1.0;
        for (int i = c + 1; i < m; i++) v[i] = A[i][c] / u;
        for (int j = c + 1; j < k; j++) {
            double t = 0.0;
            for (int i = c; i < m; i++) t += v[i] * A[i][j];
            for (int i = c; i < m; i++) A[i][j] -= tau * t * v[i];
        }
        A[c][c] = r;
        for (int i = c + 1; i < m; i++) A[i][c] = 0.0;
        for (int i = 0; i < m; i++) {
            double t = 0.0;
            for (int j = c; j < m; j++) t += Q[i][j] * v[j];
            for (int j = c; j < m; j++) Q[i][j] -= tau * t * v[j];
        }
    }
}

/* A x = b by elimination with complete pivoting (dgetc2, dgesc2); 0 where dgetc2 would perturb a pivot */
static int solve8(int n, double A[8][8], double *b)
{
    int cp[8];
    double smin = 0.0;
    for (int i = 0; i < n; i++) {
        int p = i, q = i;
        double x = 0.0;
        for (int r = i; r < n; r++) for (int c = i; c < n; c++) if (fabs(A[r][c]) >= x) { x = fabs(A[r][c]); p = r; q = c; }
        if (i == 0) smin = fmax(2.220446049250313e-16 * x, 2.2250738585072014e-308 / 2.220446049250313e-16);
        if (!(x >= smin && x < INFINITY)) return 0;
        for (int c = 0; c < n; c++) { const double t = A[i][c]; A[i][c] = A[p][c]; A[p][c] = t; }
        { const double t = b[i]; b[i] = b[p]; b[p] = t; }
        for (int r = 0; r < n; r++) { const double t = A[r][i]; A[r][i] = A[r][q]; A[r][q] = t; }
        cp[i] = q;
        for (int r = i + 1; r < n; r++) {
            const double l = A[r][i] / A[i][i];
            for (int c = i + 1; c < n; c++) A[r][c] -= l * A[i][c];
            b[r] -= l * b[i];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        for (int c = i + 1; c < n; c++) b[i] -= A[i][c] * b[c];
        b[i] /= A[i][i];
    }
    for (int i = n - 1; i >= 0; i--) { const double t = b[i]; b[i] = b[cp[i]]; b[cp[i]] = t; }
    return 1;
}

static double frob(int r0, int r1, int c0, int c1, const m4 A)
{
    double t = 0.0;
    for (int i = r0; i < r1; i++) for (int j = c0; j < c1; j++) t += A[i][j] * A[i][j];
    return sqrt(t);
}

/* columns x[0..m-1] of length n := (x[0], ..., x[m-1]) IR' */
ROT_CLONES
static void right4(bint n, int m, double *x, bint ld, const m4 IR)
{
    bint i = 0;
#if defined(__GNUC__)
    for (; i + 4 <= n; i += 4) {
        v4d t[4];
        for (int c = 0; c < m; c++) {
            t[c] = IR[c][0] * *(v4d *)(x + i);
            for (int r = 1; r < m; r++) t[c] = t[c] + IR[c][r] * *(v4d *)(x + r * ld + i);
        }
        for (int c = 0; c < m; c++) *(v4d *)(x + c * ld + i) = t[c];
    }
#endif
    for (; i < n; i++) {
        double t[4];
        for (int c = 0; c < m; c++) { t[c] = 0.0; for (int r = 0; r < m; r++) t[c] += IR[c][r] * x[r * ld + i]; }
        for (int c = 0; c < m; c++) x[c * ld + i] = t[c];
    }
}

/* swap the blocks (n1 x n1) at j and (n2 x n2) at j + n1; 0: rejected, nothing changed */
static int swapmn(bint n, double *A, double *B, double *Z, bint j, int n1, int n2)
{
    const double eps = 2.220446049250313e-16, small = 2.2250738585072014e-308 / eps;
    const int m = n1 + n2, nk = 2 * n1 * n2, h = n1 * n2;
    m4 S0, T0, S, T, LI, IR, Q, W;
    double K[8][8], b[8];
    for (int r = 0; r < m; r++) for (int c = 0; c < m; c++) { S0[r][c] = A[(j + c) * n + j + r]; T0[r][c] = B[(j + c) * n + j + r]; }
    const double ta = fmax(20 * eps * frob(0, m, 0, m, S0), small), tb = fmax(20 * eps * frob(0, m, 0, m, T0), small);
    /* S11 R - L S22 = S12, T11 R - L T22 = T12 */
    memset(K, 0, sizeof(K));
    for (int r = 0; r < n1; r++) for (int c = 0; c < n2; c++) {
        const int e = r * n2 + c;
        for (int q = 0; q < n1; q++) { K[e][q * n2 + c] += S0[r][q]; K[h + e][q * n2 + c] += T0[r][q]; }
        for (int q = 0; q < n2; q++) { K[e][h + r * n2 + q] -= S0[n1 + q][n1 + c]; K[h + e][h + r * n2 + q] -= T0[n1 + q][n1 + c]; }
        b[e] = S0[r][n1 + c]; b[h + e] = T0[r][n1 + c];
    }
    if (!solve8(nk, K, b)) return 0;
    memset(W, 0, sizeof(W));                                                      /* LI: orthogonal, first n2 columns span (-L; I) */
    for (int c = 0; c < n2; c++) { for (int r = 0; r < n1; r++) W[r][c] = -b[h + r * n2 + c]; W[n1 + c][c] = 1.0; }
    qr4(m, n2, W, LI);
    memset(W, 0, sizeof(W));                                                      /* IR: orthogonal, last n1 rows span (I, R) */
    for (int c = 0; c < n1; c++) { W[c][c] = 1.0; for (int q = 0; q < n2; q++) W[n1 + q][c] = b[c * n2 + q]; }
    qr4(m, n1, W, Q);
    for (int r = 0; r < m; r++) for (int c = 0; c < m; c++) IR[(c + n2) % m][r] = Q[r][c];
    mul4(m, LI, S0, 1, 0, W); mul4(m, W, IR, 0, 1, S);
    mul4(m, LI, T0, 1, 0, W); mul4(m, W, IR, 0, 1, T);
    /* triangularise T by RQ or by QR, whichever leaves the smaller block below in S */
    {
        m4 X, Q1, SR, TR, SQ, TQ, V;
        for (int r = 0; r < m; r++) for (int c = 0; c < m; c++) X[r][c] = T[m - 1 - c][m - 1 - r];
        qr4(m, m, X, V);                                                          /* T = TR Q1 */
        for (int r = 0; r < m; r++) for (int c = 0; c < m; c++) { Q1[r][c] = V[m - 1 - c][m - 1 - r]; TR[r][c] = X[m - 1 - c][m - 1 - r]; }
        mul4(m, S, Q1, 0, 1, SR);
        memcpy(TQ, T, sizeof(m4));
        qr4(m, m, TQ, V);                                                         /* T = V TQ */
        mul4(m, V, S, 1, 0, SQ);
        const double nr = frob(n2, m, 0, n2, SR), nq = frob(n2, m, 0, n2, SQ);
        if (nq <= nr && nq <= ta) {
            memcpy(S, SQ, sizeof(m4)); memcpy(T, TQ, sizeof(m4));
            mul4(m, LI, V, 0, 0, LI);
        } else if (nr < ta) {
            memcpy(S, SR, sizeof(m4)); memcpy(T, TR, sizeof(m4));
            mul4(m, Q1, IR, 0, 0, IR);
        } else return 0;
    }
    /* strong test */
    mul4(m, LI, S, 0, 0, W); mul4(m, W, IR, 0, 0, W);
    for (int r = 0; r < m; r++) for (int c = 0; c < m; c++) W[r][c] = S0[r][c] - W[r][c];
    if (!(frob(0, m, 0, m, W) <= ta)) return 0;
    mul4(m, LI, T, 0, 0, W); mul4(m, W, IR, 0, 0, W);
    for (int r = 0; r < m; r++) for (int c = 0; c < m; c++) W[r][c] = T0[r][c] - W[r][c];
    if (!(frob(0, m, 0, m, W) <= tb)) return 0;
    for (int r = n2; r < m; r++) for (int c = 0; c < n2; c++) S[r][c] = 0.0;
    /* standard form of the 2 x 2 blocks: diagonal T */
    for (int o = 0; o < m; o += n2) {
        const int sz = o == 0 ? n2 : n1;
        if (sz == 2) {
            double a[4] = {S[o][o], S[o + 1][o], S[o][o + 1], S[o + 1][o + 1]}, t[4] = {T[o][o], T[o + 1][o], T[o][o + 1], T[o + 1][o + 1]};
            double r_[2], i_[2], e_[2], csl, snl, csr, snr;
            int two = 2;
            l_lagv2(a, &two, t, &two, r_, i_, e_, &csl, &snl, &csr, &snr);
            for (int c = 0; c < m; c++) { rot2(&S[o][c], &S[o + 1][c], csl, snl); rot2(&T[o][c], &T[o + 1][c], csl, snl); }
            for (int r = 0; r < m; r++) {
                rot2(&S[r][o], &S[r][o + 1], csr, snr); rot2(&T[r][o], &T[r][o + 1], csr, snr);
                rot2(&LI[r][o], &LI[r][o + 1], csl, snl);
            }
            for (int c = 0; c < m; c++) rot2(&IR[o][c], &IR[o + 1][c], csr, snr);
            S[o][o] = a[0]; S[o + 1][o] = a[1]; S[o][o + 1] = a[2]; S[o + 1][o + 1] = a[3];
            T[o][o] = t[0]; T[o + 1][o] = t[1]; T[o][o + 1] = t[2]; T[o + 1][o + 1] = t[3];
        }
        if (o) break;
    }
    for (bint q = j + m; q < n; q++) {                                            /* the rest of the block rows: LI' * */
        double *x = A + q * n + j, *y = B + q * n + j, p[4], w[4];
        for (int c = 0; c < m; c++) { p[c] = w[c] = 0.0; for (int r = 0; r < m; r++) { p[c] += LI[r][c] * x[r]; w[c] += LI[r][c] * y[r]; } }
        for (int c = 0; c < m; c++) { x[c] = p[c]; y[c] = w[c]; }
    }
    right4(j, m, A + j * n, n, IR);
    right4(j, m, B + j * n, n, IR);
    right4(n, m, Z + j * n, n, IR);
    for (int r = 0; r < m; r++) for (int c = 0; c < m; c++) { A[(j + c) * n + j + r] = S[r][c]; B[(j + c) * n + j + r] = r > c ? 0.0 : T[r][c]; }
    return 1;
}

/* sel(ar, ai, be) = ar^2 + ai^2 < c2 be^2, as perturbation.c's.  ar, ai, be: those of dgges without ordering on entry, of the ordered pencil on
 * return; *sdim: the number selected.  1: done; 0: dgges with ordering has to decide (a swap rejected, eigenvalues no longer in order). */
int pydyn_rg_reorder(int n_, double *S, double *T, double *Z, double c2, double *ar, double *ai, double *be, int *sdim)
{
    const bint n = n_;
    int m = 0, ok = 0;
    if (!l_lagv2 || !l_lag2 || n < 1) return 0;
#define SEL(k_) (ar[k_] * ar[k_] + ai[k_] * ai[k_] < c2 * be[k_] * be[k_])
    bint ks = 0;
    for (bint k = 0; k < n; k++) {
        const int pair = k + 1 < n && S[k * n + k + 1] != 0;
        if (SEL(k) || (pair && SEL(k + 1))) {
            bint here = k;
            const int nb = 1 + pair;
            while (here > ks) {
                const int na = here >= 2 && S[(here - 2) * n + here - 1] != 0 ? 2 : 1;
                if (na == 1 && nb == 1) { if (!swap11(n, S, T, Z, here - 1)) goto done; }
                else if (!swapmn(n, S, T, Z, here - na, na, nb)) goto done;
                here -= na;
                if (nb == 2 && S[here * n + here + 1] == 0) goto done;               /* the pair became two real eigenvalues */
            }
            ks += 1 + pair;
        }
        k += pair;
    }
    for (bint k = 0; k < n; k++) {
        if (k + 1 < n && S[k * n + k + 1] != 0) {
            double a[4] = {S[k * n + k], S[k * n + k + 1], S[(k + 1) * n + k], S[(k + 1) * n + k + 1]};
            double b[4] = {T[k * n + k], T[k * n + k + 1], T[(k + 1) * n + k], T[(k + 1) * n + k + 1]};
            double safe = 2.2250738585072014e-308;
            int two = 2;
            l_lag2(a, &two, b, &two, &safe, be + k, be + k + 1, ar + k, ar + k + 1, ai + k);
            ai[k + 1] = -ai[k];
            k++;
        } else {
            if (signbit(T[k * n + k])) for (bint j = k; j < n; j++) { S[j * n + k] = -S[j * n + k]; T[j * n + k] = -T[j * n + k]; }
            ar[k] = S[k * n + k]; ai[k] = 0.0; be[k] = T[k * n + k];
        }
    }
    ok = 1;
    for (bint k = 0; k < n; k++) {                                    /* still in order? (dgges: info = n + 2) */
        const int s = SEL(k);
        if (s != (k < ks)) ok = 0;
        m += s;
    }
    *sdim = m;
#undef SEL
done:
    return ok;
}

/* perturbation.c */
int pydyn_first_order(int n, int k, const double *fm, int64_t m0, int64_t m1, const double *f0, int64_t c0, int64_t c1, const double *fp,
                      int64_t p0, int64_t p1, const double *fu, int64_t u0, int64_t u1, const unsigned char *lag, const unsigned char *lead,
                      double qz, double zt, double *G, double *H, double *gx, double *eig, int *cnt, double *rcond, int regroup);

/* perturbation._balanced_equations: rows whose largest elements differ by more than UNBALANCED times are divided by the power of two next to
 * their largest element (w: n numbers of workspace); 1: it was done */
#define UNBALANCED 1e3
static int balance(double *J, bint n, bint nc, double *w)
{
    double lo = INFINITY, hi = 0.0;
    for (bint i = 0; i < n; i++) {
        double m = 0.0;
        for (bint j = 0; j < nc; j++) { const double v = fabs(J[i * nc + j]); if (!isfinite(v)) return 0; if (v > m) m = v; }
        w[i] = m;
        if (m < lo) lo = m;
        if (m > hi) hi = m;
    }
    if (!(lo > 0.0) || !(hi > UNBALANCED * lo)) return 0;
    for (bint i = 0; i < n; i++) {
        int e;
        frexp(w[i], &e);
        const double d = ldexp(1.0, 1 - e);
        for (bint j = 0; j < nc; j++) J[i * nc + j] *= d;
    }
    return 1;
}

/* Estimation._solve_from_steady_state in one call: the dynamic Jacobian from its nnz non-zeros (positions pos in the n x (3 n + k) matrix), the
 * first-order solution, the columns of G that are no states (ist) set to zero, and with loglinear (ys not NULL) the scaling by ys (1 where logd is
 * 0): the same operations in the same order.  0: G, H are set; 1: the Python code has to run; 2, 3, 5: no solution, with eig, cnt and rcond as
 * pydyn_first_order gives them. */
int pydyn_rg_solution(int n_, int k_, int nnz, const double *vals, const int64_t *pos, double qz, double zt, const unsigned char *ist,
                      const double *ys, const unsigned char *logd, double *G, double *H, double *eig, int *cnt, double *rcond)
{
    const bint n = n_, k = k_, nc = 3 * n + k;
    double *J = (double *)malloc(sizeof(double) * (size_t)(n * nc + n * n + 2 * n + 1));
    int st;
    if (!J) return 1;
    double *gx = J + n * nc, *sc = gx + n * n, *inv = sc + n;
    for (int scaled = 1; ; scaled = 0) {                  /* no solution of the scaled equations: the equations as they are decide */
        memset(J, 0, sizeof(double) * (size_t)(n * nc));
        for (int i = 0; i < nnz; i++) J[pos[i]] = vals[i];
        if (scaled) scaled = balance(J, n, nc, sc);
        st = pydyn_first_order(n_, k_, J, nc, 1, J + n, nc, 1, J + 2 * n, nc, 1, J + 3 * n, nc, 1, NULL, NULL, qz, zt, G, H, gx, eig, cnt, rcond, 1);
        if (!st || !scaled) break;
    }
    if (!st) {
        for (bint i = 0; i < n; i++) for (bint j = 0; j < n; j++) if (!ist[j]) G[i * n + j] = 0.0;
        if (ys) {
            for (bint i = 0; i < n; i++) { sc[i] = logd[i] ? ys[i] : 1.0; inv[i] = 1.0 / sc[i]; }
            for (bint i = 0; i < n; i++) {
                for (bint j = 0; j < n; j++) G[i * n + j] = (inv[i] * G[i * n + j]) * sc[j];
                for (bint j = 0; j < k; j++) H[i * k + j] = inv[i] * H[i * k + j];
            }
        }
    }
    free(J);
    return st;
}

/* ---------------------------------------------------------------------------------------------------------------------
 * The stationary phase of smoother._smoother_multivariate (missing_DiffuseKalmanSmootherH1_Z.m) for a selection matrix Z = I(z, :) and
 * constant Q or, with QQpath ((smpl + 1) x n x n), a path (period t predicts with QQpath[t + 1]): arguments and arrays as pydyn_smoother_fwd (kalman.c), z in place of Z.  The recursion for P is the one of pydyn_rg_kalman_filter;
 * the tests are those of the definition on the correlation matrix of the forecast errors.  L (T - T K Z) is filled when it is not NULL.
 * Returns 0, 422 (a variance below kalman_tol) or 3 (pydyn_smoother_fwd has to decide). */
int pydyn_rg_smoother_fwd(int n_, int pp_, int smpl, int d, int nk, const double *T, const int64_t *z, const double *QQ, const double *QQpath, const double *H,
                          const double *Y, const unsigned char *obs, double kalman_tol, double *a, double *P, double *atilde, double *v,
                          double *iF, double *L, double *aK, double *PK)
{
    const core_t core = rg_core();
    const bint n = n_, nn = n * n, pp = pp_, pq = pp > 0 ? pp : 1, ld = (n + 7) & ~(bint)7, lp = (pq + 7) & ~(bint)7, S = smpl + nk;
    char *mem = (char *)malloc(sizeof(double) * (size_t)(8 * n * ld + 3 * pq * ld + pq * pq + 2 * pq * lp + 5 * n + 3 * pq + 16)
                               + sizeof(bint) * (size_t)(2 * n + 3 * pq + 4) + 64);
    if (!mem) return 3;
    double *C = (double *)(((uintptr_t)mem + 63) & ~(uintptr_t)63), *X = C + n * ld, *Ts = X + n * ld, *TsT = Ts + n * ld, *Y1 = TsT + n * ld;
    double *Q = Y1 + n * ld, *Pf = Q + n * ld, *Pg = Pf + n * ld, *Pr = Pg + n * ld, *W = Pr + pq * ld, *Kt = W + pq * ld;
    double *Li = Kt + pq * ld, *Fi = Li + pq * lp, *F = Fi + pq * lp, *x = F + pq * pq, *y = x + n, *b = y + n, *g = b + n;
    double *vt = g + 2 * n, *u = vt + pq, *sig = u + pq;
    bint *pos = (bint *)(sig + pq), *ord = pos + n, *di = ord + n, *zt = di + pq;
    bint ns = 0;
    int status = 0;
    for (bint j = 0; j < n; j++) {
        int nz = 0;
        for (bint i = 0; i < n && !nz; i++) nz = T[i * n + j] != 0.0;
        pos[j] = nz ? ns : -1;
        if (nz) ord[ns++] = j;
    }
    for (bint j = 0, e = ns; j < n; j++) if (pos[j] < 0) { pos[j] = e; ord[e++] = j; }
    for (bint i = 0; i < n; i++) {
        for (bint j = 0; j < ns; j++) TsT[j * ld + i] = Ts[i * ld + j] = T[ord[i] * n + ord[j]];
        for (bint j = 0; j < n; j++) {
            const bint r = ord[i], c = ord[j];
            Q[i * ld + j] = 0.5 * (QQ[r * n + c] + QQ[c * n + r]);
            C[i * ld + j] = r >= c ? P[d * nn + r * n + c] : P[d * nn + c * n + r];
        }
        x[i] = a[(bint)d * n + ord[i]];
    }
    for (bint i = 1; i < n; i++) for (bint j = 0; j < i; j++) P[d * nn + j * n + i] = P[d * nn + i * n + j];
    for (int t = d; t < smpl; t++) {
        if (QQpath) {
            const double *Qp = QQpath + (bint)(t + 1) * nn;
            for (bint i = 0; i < n; i++) for (bint j = 0; j < n; j++) Q[i * ld + j] = 0.5 * (Qp[ord[i] * n + ord[j]] + Qp[ord[j] * n + ord[i]]);
        }
        bint k = 0;
        for (bint i = 0; i < pp; i++) if (obs[(bint)t * pp + i]) { di[k] = i; zt[k] = pos[z[i]]; k++; }
        memcpy(y, x, sizeof(double) * (size_t)n);                                             /* y: atilde */
        if (k) {
            for (bint i = 0; i < k; i++) {
                const bint c = zt[i];
                double *r = Pr + i * ld;
                for (bint j = 0; j < c; j++) r[j] = C[j * ld + c];
                for (bint j = c; j < n; j++) r[j] = C[c * ld + j];
                vt[i] = Y[(bint)t * pp + di[i]] - x[c];
                v[(bint)t * pp + di[i]] = vt[i];
            }
            for (bint i = 0; i < k; i++) {
                const double f = Pr[i * ld + zt[i]] + H[di[i] * pp + di[i]];
                if (f < kalman_tol) { status = 422; goto done; }
                sig[i] = sqrt(f);
            }
            for (bint i = 0; i < k; i++) for (bint j = 0; j <= i; j++)
                F[i * k + j] = (Pr[i * ld + zt[j]] + H[di[i] * pp + di[j]]) / (sig[i] * sig[j]);
            double det;
            if (!chol_inverse(k, F, kalman_tol, &det, Fi, lp, Li)) { status = 3; goto done; }
            for (bint i = 0; i < k; i++) for (bint j = 0; j < k; j++) {
                Li[i * lp + j] /= sig[j];                                                     /* inverse of the factor of F */
                Fi[i * lp + j] /= sig[i] * sig[j];
                iF[(bint)t * pp * pp + di[i] * pp + di[j]] = Fi[i * lp + j];
            }
            whiten(k, Li, lp, vt, u);
            core(k, k, n, 1.0, Li, lp, 1, Pr, ld, NULL, 0, W, ld, 0);
            core(1, k, n, 1.0, u, 0, 1, W, ld, x, 0, y, 0, 0);                                /* atilde = a + K v */
            core(ns, k, ns, -1.0, W, 1, ld, W, ld, C, ld, X, ld, 1);
        } else
            for (bint i = 0; i < ns; i++) for (bint j = i; j < ns; j++) X[i * ld + j] = C[i * ld + j];
        for (bint i = 1; i < ns; i++) for (bint j = 0; j < i; j++) X[i * ld + j] = X[j * ld + i];
        for (bint i = 0; i < n; i++) atilde[(bint)t * n + ord[i]] = y[i];
        if (L) {                                                                              /* T - T K Z */
            double *Lt = L + t * nn;
            memcpy(Lt, T, sizeof(double) * (size_t)nn);
            if (k) {
                core(k, k, n, 1.0, Fi, lp, 1, Pr, ld, NULL, 0, Kt, ld, 0);
                for (bint i = 0; i < n; i++) for (bint q = 0; q < k; q++) {
                    double s = 0.0;
                    for (bint j = 0; j < ns; j++) s += Ts[i * ld + j] * Kt[q * ld + j];
                    Lt[ord[i] * n + ord[zt[q]]] -= s;
                }
            }
        }
        core(n, ns, ns, 1.0, Ts, ld, 1, X, ld, NULL, 0, Y1, ld, 0);
        core(n, ns, n, 1.0, Y1, ld, 1, TsT, ld, Q, ld, C, ld, 1);
        core(1, ns, n, 1.0, y, 0, 1, TsT, ld, NULL, 0, x, 0, 0);
        double *Pn = P + (bint)(t + 1) * nn, *an = a + (bint)(t + 1) * n;
        for (bint i = 0; i < n; i++) {
            const bint r = ord[i];
            an[r] = x[i];
            Pn[r * n + r] = C[i * ld + i];
            for (bint j = i + 1; j < n; j++) { const bint c = ord[j]; Pn[r * n + c] = Pn[c * n + r] = C[i * ld + j]; }
        }
        memcpy(b, x, sizeof(double) * (size_t)n);
        for (bint j = 0; j < nk; j++) {                                                       /* forecasts 1 .. nk periods ahead */
            if (j) { core(1, ns, n, 1.0, b, 0, 1, TsT, ld, NULL, 0, g, 0, 0); memcpy(b, g, sizeof(double) * (size_t)n); }
            for (bint i = 0; i < n; i++) aK[(j * n + ord[i]) * S + t + 1 + j] = b[i];
            if (PK) {
                const double *Ps = C;
                if (j) {
                    const double *Po = j == 1 ? C : Pf;
                    for (bint i = 0; i < ns; i++) for (bint q = i; q < ns; q++) X[i * ld + q] = X[q * ld + i] = Po[i * ld + q];
                    core(n, ns, ns, 1.0, Ts, ld, 1, X, ld, NULL, 0, Y1, ld, 0);
                    core(n, ns, n, 1.0, Y1, ld, 1, TsT, ld, Q, ld, Pf, ld, 1);
                    Ps = Pf;
                }
                double *K0 = PK + j * nn * S + t + 1 + j;
                for (bint i = 0; i < n; i++) for (bint q = i; q < n; q++) {
                    const bint r = ord[i], c = ord[q];
                    K0[(r * n + c) * S] = K0[(c * n + r) * S] = Ps[i * ld + q];
                }
            }
        }
    }
done:
    free(mem);
    return status;
}

/* The backward pass without the smoothed state uncertainty: with m = T' r(t+1), r(t) = m + Z' inv(F) (v - (P m)(z)), alphahat = a + P r,
 * etahat = QRt r (ne x n): L is not needed.  Z = I(z, :). */
int pydyn_rg_smoother_bwd(int n_, int pp_, int ne_, int smpl, int d, const double *T, const int64_t *z, const unsigned char *obs, const double *iF,
                          const double *v, const double *a, const double *P, const double *QRt, double *r, double *alphahat, double *etahat)
{
    const core_t core = rg_core();
    const bint n = n_, pp = pp_, ne = ne_;
    double *w = (double *)malloc(sizeof(double) * (size_t)(n + 2 * pp + ne * n + 1)), *m = w, *e = m + n, *Qt = e + 2 * pp;
    if (!w) return 1;
    for (bint i = 0; i < ne; i++) for (bint j = 0; j < n; j++) Qt[j * ne + i] = QRt[i * n + j];
    for (int t = smpl - 1; t >= d; t--) {
        const double *Pt = P + (bint)t * n * n, *Ft = iF + (bint)t * pp * pp, *vt = v + (bint)t * pp;
        double *rt = r + (bint)t * n;
        const unsigned char *ob = obs + (bint)t * pp;
        core(1, n, n, 1.0, r + (bint)(t + 1) * n, 0, 1, T, n, NULL, 0, m, 0, 0);
        memcpy(rt, m, sizeof(double) * (size_t)n);
        for (bint i = 0; i < pp; i++) {
            e[i] = 0.0;
            if (!ob[i]) continue;
            double s = 0.0;
            for (bint j = 0; j < n; j++) s += Pt[z[i] * n + j] * m[j];
            e[i] = vt[i] - s;
        }
        for (bint i = 0; i < pp; i++) if (ob[i]) {
            double s = 0.0;
            for (bint j = 0; j < pp; j++) if (ob[j]) s += Ft[i * pp + j] * e[j];
            rt[z[i]] += s;
        }
        core(1, n, n, 1.0, rt, 0, 1, Pt, n, a + (bint)t * n, 0, alphahat + (bint)t * n, 0, 0);    /* (P symmetric) */
        core(1, n, ne, 1.0, rt, 0, 1, Qt, ne, NULL, 0, etahat + (bint)t * ne, 0, 0);
    }
    free(w);
    return 0;
}

/* ---------------------------------------------------------------------------------------------------------------------
 * kalman.py univariate_kalman_filter: the arguments and results of pydyn_univariate_filter (kalman.c; T in C order).  The updates
 * P - (P Z') (P Z')' / F run over the upper triangle, the prediction T P T' + QQ over the states with a non-zero column in T, products with a row of
 * Z over its non-zeros.  0, or 2 where pydyn_univariate_filter has to run: a variance that is not above
 * kalman_tol.  (In a stochastically singular model it is zero but for rounding, and its sign, which is chance, decides between leaving the
 * observation out and info code 45: the decision stays with the definition.) */
int pydyn_rg_univariate_filter(int pp_, int smpl_, int n_, const double *Y, const double *a0, const double *P0, const double *T,
                               const double *QQ0, const double *QQpath, const double *Hd, const double *Z, const unsigned char *obs,
                               int no_more_missing, double kalman_tol, double riccati_tol, double log2pi, double *lik)
{
    const core_t core = rg_core();
    const bint pp = pp_, smpl = smpl_, n = n_, nn = n * n, ld = (n + 7) & ~(bint)7;
    char *mem = (char *)malloc(sizeof(double) * (size_t)(6 * n * ld + 3 * n * (pp + 1) + 4 * n + 2 * pp + pp * n + 8)
                               + sizeof(bint) * (size_t)(2 * n + pp * (n + 1) + 1) + (size_t)pp + 64);
    if (!mem) return 2;
    double *P = (double *)(((uintptr_t)mem + 63) & ~(uintptr_t)63), *X = P + n * ld, *Ts = X + n * ld, *TsT = Ts + n * ld, *Y1 = TsT + n * ld;
    double *Q = Y1 + n * ld, *K = Q + n * ld, *oldK = K + n * (pp + 1), *Kss = oldK + n * (pp + 1), *a = Kss + n * (pp + 1), *PZ = a + n;
    double *g = PZ + n, *Fss = g + 2 * n, *lss = Fss + pp, *zv = lss + pp;                 /* zv: values of the non-zeros of the rows of Z */
    bint *pos = (bint *)(zv + pp * n), *ord = pos + n, *zp = ord + n;                      /* zp: their number, then their positions */
    unsigned char *use = (unsigned char *)(zp + pp * (n + 1) + 1);
    int notsteady = 1, first = 1, status = 0;
    bint ns = 0, t = 0;
    for (bint j = 0; j < n; j++) {
        int nz = 0;
        for (bint i = 0; i < n && !nz; i++) nz = T[i * n + j] != 0.0;
        pos[j] = nz ? ns : -1;
        if (nz) ord[ns++] = j;
    }
    for (bint j = 0, e = ns; j < n; j++) if (pos[j] < 0) { pos[j] = e; ord[e++] = j; }
    for (bint i = 0; i < pp; i++) {
        bint c = 0;
        for (bint j = 0; j < n; j++) if (Z[i * n + j] != 0.0) { zv[i * n + c] = Z[i * n + j]; zp[i * (n + 1) + ++c] = pos[j]; }
        zp[i * (n + 1)] = c;
    }
    for (bint i = 0; i < n; i++) {
        a[i] = a0[ord[i]];
        for (bint j = 0; j < n; j++) P[i * ld + j] = 0.5 * (P0[ord[i] * n + ord[j]] + P0[ord[j] * n + ord[i]]);
        for (bint j = 0; j < ns; j++) TsT[j * ld + i] = Ts[i * ld + j] = T[ord[i] * n + ord[j]];
    }
    for (bint i = 0; i < n * pp; i++) K[i] = NAN;
/* PZ = P Z(i, :)' from the upper triangle; za = Z(i, :) a; F = Z(i, :) PZ + Hd */
#define OBSERVE(i_) \
    const bint nz = zp[(i_) * (n + 1)], *zi = zp + (i_) * (n + 1) + 1; \
    const double *zz = zv + (i_) * n; \
    double za = 0.0, F = Hd[i_]; \
    for (bint r = 0; r < n; r++) PZ[r] = 0.0; \
    for (bint q = 0; q < nz; q++) { \
        const bint c = zi[q]; \
        const double x = zz[q], *R = P + c * ld; \
        za += x * a[c]; \
        for (bint r = 0; r < c; r++) PZ[r] += x * P[r * ld + c]; \
        for (bint r = c; r < n; r++) PZ[r] += x * R[r]; \
    } \
    for (bint q = 0; q < nz; q++) F += zz[q] * PZ[zi[q]]
    while (notsteady && t < smpl) {
        if (t == 0 || QQpath) {
            const double *QQ = QQpath ? QQpath + (size_t)(t + 1) * nn : QQ0;
            for (bint i = 0; i < n; i++) for (bint j = 0; j < n; j++) Q[i * ld + j] = 0.5 * (QQ[ord[i] * n + ord[j]] + QQ[ord[j] * n + ord[i]]);
        }
        for (bint di = 0, i = -1; di < pp; di++) {
            if (obs && !obs[t * pp + di]) continue;
            i++;
            OBSERVE(di);
            const double err = Y[di * smpl + t] - za;
            if (F > kalman_tol) {
                double *k = K + i * n;
                if (t < no_more_missing) k = g;
                for (bint r = 0; r < n; r++) k[r] = PZ[r] / F;
                lik[t * pp + i] = (log(F) + err * err / F) + log2pi;
                for (bint r = 0; r < n; r++) a[r] = a[r] + k[r] * err;
                core(n, 1, n, -1.0, PZ, 1, 0, k, 0, P, ld, P, ld, 1);
            } else { status = 2; goto done; }
        }
        for (bint i = 0; i < ns; i++) for (bint j = i; j < ns; j++) X[i * ld + j] = X[j * ld + i] = P[i * ld + j];
        core(n, ns, ns, 1.0, Ts, ld, 1, X, ld, NULL, 0, Y1, ld, 0);
        core(n, ns, n, 1.0, Y1, ld, 1, TsT, ld, Q, ld, P, ld, 1);
        core(1, ns, n, 1.0, a, 0, 1, TsT, ld, NULL, 0, g + n, 0, 0);
        memcpy(a, g + n, sizeof(double) * (size_t)n);
        if (t >= no_more_missing && !QQpath) {
            double mx = -INFINITY;
            int any = 0;                                                                   /* nanmax |K - oldK|; all NaN: steady */
            for (bint i = 0; i < n * pp; i++) {
                const double d = first ? fabs(K[i] - INFINITY) : fabs(K[i] - oldK[i]);
                if (!isnan(d)) { any = 1; if (d > mx) mx = d; }
            }
            notsteady = any && mx > riccati_tol;
            memcpy(oldK, K, sizeof(double) * (size_t)(n * pp));
            first = 0;
        }
        t++;
    }
    if (t < smpl) {
        for (bint i = 0; i < pp; i++) {
            OBSERVE(i);
            (void)za;
            Fss[i] = F;
            use[i] = F > kalman_tol;
            if (!use[i]) { status = 2; goto done; }
            {
                double *k = Kss + i * n;
                lss[i] = log(F);
                for (bint r = 0; r < n; r++) k[r] = PZ[r] / F;
                core(n, 1, n, -1.0, PZ, 1, 0, k, 0, P, ld, P, ld, 1);
            }
        }
        for (; t < smpl; t++) {
            for (bint i = 0; i < pp; i++) if (use[i]) {
                const bint nz = zp[i * (n + 1)], *zi = zp + i * (n + 1) + 1;
                double za = 0.0;
                for (bint q = 0; q < nz; q++) za += zv[i * n + q] * a[zi[q]];
                const double err = Y[i * smpl + t] - za, *k = Kss + i * n;
                for (bint r = 0; r < n; r++) a[r] = a[r] + k[r] * err;
                lik[t * pp + i] = (lss[i] + err * err / Fss[i]) + log2pi;
            }
            core(1, ns, n, 1.0, a, 0, 1, TsT, ld, NULL, 0, g + n, 0, 0);
            memcpy(a, g + n, sizeof(double) * (size_t)n);
        }
    }
#undef OBSERVE
done:
    free(mem);
    return status;
}

/* =====================================================================================================================
 * The diffuse initialisation and the diffuse stage of the filters (kalman.py compute_Pinf_Pstar, kalman_filter_d and
 * univariate_kalman_filter_d; matlab/kalman/likelihood/compute_Pinf_Pstar.m, kalman_filter_d.m, missing_observations_kalman_filter_d.m and
 * univariate_kalman_filter_d.m of Dynare 7.2), with the tests and tolerances of the Python code.  Matrices n x n in C order, rows n apart. */

/* A = [A | B] elimination with partial pivoting: X = inv(A) B for A (k x k), B (k x r), both overwritten, X in B; det(A).  0: a zero pivot */
static int solve_dense(bint k, bint r, double *A, double *B, double *det)
{
    double d = 1.0;
    for (bint j = 0; j < k; j++) {
        bint p = j;
        for (bint i = j + 1; i < k; i++) if (fabs(A[i * k + j]) > fabs(A[p * k + j])) p = i;
        if (!(fabs(A[p * k + j]) > 0) || !isfinite(A[p * k + j])) return 0;
        if (p != j) {
            for (bint c = 0; c < k; c++) { const double t = A[j * k + c]; A[j * k + c] = A[p * k + c]; A[p * k + c] = t; }
            for (bint c = 0; c < r; c++) { const double t = B[j * r + c]; B[j * r + c] = B[p * r + c]; B[p * r + c] = t; }
            d = -d;
        }
        d *= A[j * k + j];
        for (bint i = j + 1; i < k; i++) {
            const double l = A[i * k + j] / A[j * k + j];
            for (bint c = j + 1; c < k; c++) A[i * k + c] -= l * A[j * k + c];
            for (bint c = 0; c < r; c++) B[i * r + c] -= l * B[j * r + c];
        }
    }
    for (bint i = k - 1; i >= 0; i--) for (bint c = 0; c < r; c++) {
        double t = B[i * r + c];
        for (bint q = i + 1; q < k; q++) t -= A[i * k + q] * B[q * r + c];
        B[i * r + c] = t / A[i * k + i];
    }
    if (det) *det = d;
    return 1;
}

/* kalman._rcond with the inverse and the determinant: 1 / (|F|_1 |inv(F)|_1), 0 for a singular or non-finite F.  w: k * k */
static double inverse_rcond(bint k, const double *F, double *iF, double *det, double *w)
{
    double a = 0.0, b = 0.0;
    for (bint i = 0; i < k * k; i++) if (!isfinite(F[i])) return 0.0;
    memcpy(w, F, sizeof(double) * (size_t)(k * k));
    for (bint i = 0; i < k; i++) for (bint j = 0; j < k; j++) iF[i * k + j] = i == j;
    if (!solve_dense(k, k, w, iF, det)) return 0.0;
    for (bint j = 0; j < k; j++) {
        double x = 0.0, y = 0.0;
        for (bint i = 0; i < k; i++) { x += fabs(F[i * k + j]); y += fabs(iF[i * k + j]); }
        if (!isfinite(y)) return 0.0;
        if (x > a) a = x;
        if (y > b) b = y;
    }
    return 1.0 / (a * b);
}

/* Is a singular value of M(q, q) above tol (q NULL: of M)?  1, 0, or -1 when the bounds max |m| <= sigma_1 <= |M|_F do not tell */
static int any_sv_above(bint n, const double *M, bint k, const int64_t *q, double tol)
{
    double mx = 0.0, f = 0.0;
    if (!q) k = n;
    for (bint i = 0; i < k; i++) for (bint j = 0; j < k; j++) {
        const double x = fabs(M[(q ? q[i] : i) * n + (q ? q[j] : j)]);
        if (!isfinite(x)) return -1;
        if (x > mx) mx = x;
        f += x * x;
    }
    return mx > tol ? 1 : sqrt(f) <= tol ? 0 : -1;
}

/* X = A S A' + Q (Q NULL: 0) for symmetric S; A m x n, At its transpose; w: m n */
static void sandwich(core_t core, bint m, bint n, const double *A, const double *At, const double *S, const double *Q, double *X, double *w)
{
    core(m, n, n, 1.0, A, n, 1, S, n, NULL, 0, w, n, 0);
    core(m, n, m, 1.0, w, n, 1, At, m, Q, m, X, m, 1);
    for (bint i = 1; i < m; i++) for (bint j = 0; j < i; j++) X[i * m + j] = X[j * m + i];
}

static void transpose(bint m, bint n, const double *A, double *At)
{
    for (bint i = 0; i < m; i++) for (bint j = 0; j < n; j++) At[j * m + i] = A[i * n + j];
}

/* kalman.compute_Pinf_Pstar.  T (np x np), R (np x k), Q (k x k); mf: pp positions; col: the states with a column in T, increasing.  0; 1: the
 * Python code has to run. */
int pydyn_rg_pinf_pstar(int np_, int k_, int pp_, int ncol, const int64_t *mf, const double *T, const double *R, const double *Q,
                        const int64_t *col, double threshold, double *Pstar, double *Pinf)
{
    const core_t core = rg_core();
    const bint np = np_, k = k_, pp = pp_, n = ncol, n0 = np - n, nn = np * np;
    int nk_ = 0, st = 1;
    if (n < 2) return 1;
    int any = 0;
    for (bint i = 0; i < k * k; i++) any |= Q[i] != 0;
    if (!any) return 1;
    double *w = (double *)malloc(sizeof(double) * (size_t)(12 * nn + 5 * np * k + 4 * np + 8) + sizeof(bint) * (size_t)(2 * np + 1));
    if (!w) return 1;
    double *Tr = w, *U = Tr + nn, *S = U + nn, *QT = S + nn, *ST = QT + nn, *B = ST + nn, *X = B + nn, *S0 = X + nn, *W1 = S0 + nn, *W2 = W1 + nn;
    double *V = W2 + nn, *Vt = V + nn, *R1 = Vt + nn, *R0 = R1 + np * k, *Rt = R0 + np * k, *RQ = Rt + np * k, *G = RQ + np * k, *wk = G + np * k;
    bint *ord = (bint *)(wk + 4 * np), *isobs = ord + np;                      /* order = [indx0; indx] */
    {
        bint c = 0, q = 0;
        for (bint i = 0; i < np; i++) { if (c < n && col[c] == i) c++; else { if (q >= n0) goto done; ord[q++] = i; } }
        if (c != n || q != n0) goto done;
        for (bint i = 0; i < n; i++) ord[n0 + i] = col[i];
    }
    for (bint i = 0; i < np; i++) { isobs[i] = 0; for (bint j = 0; j < pp; j++) isobs[i] |= ord[i] == mf[j]; }
    for (bint i = 0; i < n; i++) for (bint j = 0; j < n; j++) Tr[i * n + j] = T[col[i] * np + col[j]];
    if (pydyn_schur_sorted((int)n, Tr, n, 1, threshold, U, S, &nk_)) goto done;
    const bint nk = nk_, o = n0 + nk;
    /* QT = blkdiag(I, U); R1 = [R0; U' R]; ST = [0, [T0 U; S]] (np x np) */
    memset(QT, 0, sizeof(double) * (size_t)nn);
    memset(ST, 0, sizeof(double) * (size_t)nn);
    for (bint i = 0; i < n0; i++) QT[i * np + i] = 1.0;
    for (bint i = 0; i < n; i++) for (bint j = 0; j < n; j++) { QT[(n0 + i) * np + n0 + j] = U[j * n + i]; ST[(n0 + i) * np + n0 + j] = S[j * n + i]; }
    for (bint i = 0; i < n0; i++) for (bint j = 0; j < n; j++) {
        double s = 0.0;
        for (bint q = 0; q < n; q++) s += T[ord[i] * np + col[q]] * U[j * n + q];
        ST[i * np + n0 + j] = s;
    }
    for (bint i = 0; i < np; i++) for (bint j = 0; j < k; j++) {
        double s = 0.0;
        if (i < n0) s = R[ord[i] * k + j];
        else for (bint q = 0; q < n; q++) s += U[(i - n0) * n + q] * R[col[q] * k + j];
        R1[i * k + j] = s;
    }
    /* Pstar of the stationary block: X = S X S' + R1 Q R1' */
    core(np, k, k, 1.0, R1, k, 1, Q, k, NULL, 0, RQ, k, 0);
    transpose(np, k, R1, Rt);
    core(n, k, n, 1.0, RQ + n0 * k, k, 1, Rt + n0, np, NULL, 0, B, n, 1);
    for (bint i = 1; i < n; i++) for (bint j = 0; j < i; j++) B[i * n + j] = B[j * n + i];
    memset(X, 0, sizeof(double) * (size_t)nn);
    if (nk < n) {
        if (pydyn_rg_lyap_backsub((int)n, nk_, S, 1, n, B, n, 1, W1, 1, 0.0)) goto done;
        for (bint i = 0; i < n; i++) for (bint j = 0; j < n; j++) X[(n0 + i) * np + n0 + j] = W1[i * n + j];
    }
    /* D: the diffuse directions; those without an effect on an observed variable are left out */
    double *D = wk, *STinf0 = W2;                                             /* STinf0: n0 x nk */
    for (bint q = 0; q < nk; q++) D[q] = 1.0;
    if (n0) {
        double *M = Vt;                                                        /* big = inv(ST(inf, inf)) [ST(inf, stationary), R1(inf, :), STinf - I] */
        const bint c1 = n - nk, r = c1 + k + nk;
        double *big = (double *)malloc(sizeof(double) * (size_t)(nk * r + 1));
        if (!big) goto done;
        for (bint i = 0; i < nk; i++) {
            for (bint j = 0; j < nk; j++) M[i * nk + j] = ST[(n0 + i) * np + n0 + j];
            for (bint j = 0; j < c1; j++) big[i * r + j] = ST[(n0 + i) * np + o + j];
            for (bint j = 0; j < k; j++) big[i * r + c1 + j] = R1[(n0 + i) * k + j];
            for (bint j = 0; j < nk; j++) big[i * r + c1 + k + j] = ST[(n0 + i) * np + n0 + j] - (i == j);
        }
        if (nk && !solve_dense(nk, r, M, big, NULL)) { free(big); goto done; }
        memcpy(S0, ST, sizeof(double) * (size_t)nn);
        for (bint i = 0; i < np; i++) for (bint j = 0; j < o; j++) S0[i * np + j] = 0.0;
        memcpy(R0, R1, sizeof(double) * (size_t)(np * k));
        for (bint i = 0; i < n0; i++) {
            const double *s0 = ST + i * np + n0;
            for (bint j = 0; j < c1; j++) { double s = 0.0; for (bint q = 0; q < nk; q++) s += s0[q] * big[q * r + j]; S0[i * np + o + j] = ST[i * np + o + j] - s; }
            for (bint j = 0; j < k; j++) { double s = 0.0; for (bint q = 0; q < nk; q++) s += s0[q] * big[q * r + c1 + j]; R0[i * k + j] = R1[i * k + j] - s; }
            for (bint j = 0; j < nk; j++) {
                double s = 0.0;
                for (bint q = 0; q < nk; q++) s += s0[q] * ((q == j) - big[q * r + c1 + k + j]);
                STinf0[i * nk + j] = s;
            }
        }
        free(big);
        for (bint i = n0; i < o; i++) { for (bint j = 0; j < np; j++) S0[i * np + j] = 0.0; for (bint j = 0; j < k; j++) R0[i * k + j] = 0.0; }
        core(np, k, k, 1.0, R0, k, 1, Q, k, NULL, 0, RQ, k, 0);
        transpose(np, k, R0, Rt);
        core(np, k, np, 1.0, RQ, k, 1, Rt, np, NULL, 0, B, np, 1);
        transpose(np, np, S0, Vt);
        sandwich(core, np, np, S0, Vt, X, B, W1, V);
        memcpy(X, W1, sizeof(double) * (size_t)nn);
        for (bint q = 0; q < nk; q++) {
            double f = 0.0;
            for (bint i = 0; i < np; i++) if (isobs[i]) {                       /* sic: a mask over [indx0; indx] on rows in the original order */
                double s = 0.0;
                bint e = 0;                                                    /* row i of QTinf: the element of order that is i */
                while (ord[e] != i) e++;
                for (bint j = 0; j < np; j++) {
                    const double x = e < n0 && j >= n0 && j < o ? STinf0[e * nk + j - n0] : QT[e * np + j];
                    s += x * ST[ord[j] * np + n0 + q];
                }
                f += s * s;
            }
            if (sqrt(f) < 1e-8) D[q] = 0.0;
        }
    } else
        for (bint q = 0; q < nk; q++) {
            double f = 0.0;
            for (bint i = 0; i < pp; i++) {
                double s = 0.0;
                for (bint j = 0; j < np; j++) s += QT[mf[i] * np + j] * ST[j * np + q];
                f += s * s;
            }
            if (sqrt(f) < 1e-8) D[q] = 0.0;
        }
    /* rows of QT in the original order; Pstar = QT X QT', Pinf = F D F' with F = QT [STinf0; I; 0] */
    for (bint e = 0; e < np; e++) memcpy(V + ord[e] * np, QT + e * np, sizeof(double) * (size_t)np);
    transpose(np, np, V, Vt);
    sandwich(core, np, np, V, Vt, X, NULL, Pstar, W1);
    double *F = S0;
    for (bint i = 0; i < np; i++) for (bint q = 0; q < nk; q++) {
        double s = V[i * np + n0 + q];
        for (bint e = 0; e < n0; e++) s += V[i * np + e] * STinf0[e * nk + q];
        F[i * nk + q] = s;
    }
    for (bint i = 0; i < np; i++) for (bint j = i; j < np; j++) {
        double s = 0.0;
        for (bint q = 0; q < nk; q++) s += F[i * nk + q] * D[q] * F[j * nk + q];
        Pinf[i * np + j] = Pinf[j * np + i] = s;
    }
    st = 0;
    for (bint i = 0; i < nn; i++) if (!isfinite(Pstar[i]) || !isfinite(Pinf[i])) st = 1;
done:
    free(w);
    return st;
}

/* The diffuse stage with Z = I(z, :): kalman_filter_d (uni = 0) or univariate_kalman_filter_d (uni = 1; the variances of H).  a, Pinf, Pstar are updated;
 * dlik (smpl, halved) and *s: the periods of the stage.  Y: pp x smpl.
 * 0: done; 1: a singular forecast-error variance (kalman_filter_d gives inf); 2: a variance that is not positive in the univariate stage, whose sign
 * decides; 3: the Python code has to run (a rank too close to the tolerance, a stage that does not end, ...). */
int pydyn_rg_diffuse_stage(int uni, int n_, int pp_, int smpl, const double *Y, double *a, double *Pinf, double *Pstar, const double *T,
                           const double *QQ, const double *H, const int64_t *z, const unsigned char *obs, double kalman_tol, double dtol,
                           double log2pi, double *dlik, int *s)
{
    const core_t core = rg_core();
    const bint n = n_, pp = pp_, nn = n * n;
    double *w = (double *)malloc(sizeof(double) * (size_t)(4 * nn + 5 * n * pp + 5 * pp * pp + 2 * n + 2 * pp + 1) + sizeof(bint) * (size_t)(2 * pp + 1));
    if (!w) return 3;
    double *Tt = w, *X = Tt + nn, *X2 = X + nn, *Pz = X2 + 2 * nn, *Iz = Pz + n * pp, *Ki = Iz + n * pp, *Ks = Ki + n * pp;
    double *G = Ks + n * pp, *F = G + n * pp, *Fs = F + pp * pp, *iF = Fs + pp * pp, *W = iF + pp * pp, *x = W + 2 * pp * pp, *y = x + n, *v = y + n;
    bint *zt = (bint *)(v + 2 * pp), *di = zt + pp;
    double *ws = X2 + nn;                                                    /* work of sandwich */
    int t = 0, st = 3;
    *s = 0;
    transpose(n, n, T, Tt);
    int rk = any_sv_above(n, Pinf, pp, uni || obs ? NULL : z, dtol);
    while (rk == 1 && t < smpl) {
        bint k = 0;
        for (bint i = 0; i < pp; i++) if (!obs || obs[(bint)t * pp + i]) { di[k] = i; zt[k] = z[i]; k++; }
        dlik[t] = 0.0;
        if (uni) {
            for (bint i = 0; i < k; i++) {
                const bint c = zt[i];
                const double err = Y[di[i] * smpl + t] - a[c], fs = Pstar[c * n + c] + H[di[i] * pp + di[i]], fi = Pinf[c * n + c];
                for (bint r = 0; r < n; r++) { x[r] = Pstar[c * n + r]; y[r] = Pinf[c * n + r]; }
                if (fi > dtol) {
                    for (bint r = 0; r < n; r++) a[r] += y[r] / fi * err;
                    for (bint r = 0; r < n; r++) for (bint q = r; q < n; q++) {
                        const double kr = y[r] / fi, kq = y[q] / fi;
                        Pstar[q * n + r] = Pstar[r * n + q] = ((Pstar[r * n + q] + y[r] * kq * (fs / fi)) - x[r] * kq) - kr * x[q];
                        Pinf[q * n + r] = Pinf[r * n + q] = Pinf[r * n + q] - y[r] * kq;
                    }
                    dlik[t] += log(fi) + log2pi;
                } else if (fs > kalman_tol) {
                    dlik[t] += log(fs) + err * err / fs + log2pi;
                    for (bint r = 0; r < n; r++) a[r] += x[r] * (err / fs);
                    for (bint r = 0; r < n; r++) for (bint q = r; q < n; q++) Pstar[q * n + r] = Pstar[r * n + q] = Pstar[r * n + q] - x[r] * x[q] / fs;
                } else { st = 2; goto done; }
            }
        } else if (k) {
            double det, dets;
            int zero = 1;
            for (bint i = 0; i < k; i++) {
                v[i] = Y[di[i] * smpl + t] - a[zt[i]];
                for (bint j = 0; j < k; j++) {
                    F[i * k + j] = Pinf[zt[i] * n + zt[j]];
                    Fs[i * k + j] = Pstar[zt[i] * n + zt[j]] + H[di[i] * pp + di[j]];
                    zero &= fabs(F[i * k + j]) < dtol;
                }
                for (bint r = 0; r < n; r++) { Pz[r * k + i] = Pstar[r * n + zt[i]]; Iz[r * k + i] = Pinf[r * n + zt[i]]; }
            }
            if (inverse_rcond(k, F, iF, &det, W) < dtol) {
                if (!zero) { st = 1; goto done; }
                if (inverse_rcond(k, Fs, iF, &dets, W) < kalman_tol) { st = 1; goto done; }
                if (!(dets > 0)) goto done;
                double q = 0.0;
                for (bint i = 0; i < k; i++) for (bint j = 0; j < k; j++) q += v[i] * iF[i * k + j] * v[j];
                dlik[t] = log(dets) + q + (double)k * log2pi;
                core(n, k, k, 1.0, Pz, k, 1, iF, k, NULL, 0, Ks, k, 0);
                for (bint r = 0; r < n; r++) for (bint i = 0; i < k; i++) a[r] += Ks[r * k + i] * v[i];
                for (bint r = 0; r < n; r++) for (bint q2 = r; q2 < n; q2++) {
                    double e = 0.0;
                    for (bint i = 0; i < k; i++) e += 0.5 * (Pz[r * k + i] * Ks[q2 * k + i] + Pz[q2 * k + i] * Ks[r * k + i]);
                    Pstar[q2 * n + r] = Pstar[r * n + q2] = Pstar[r * n + q2] - e;
                }
            } else {
                if (!(det > 0)) goto done;
                dlik[t] = log(det) + (double)k * log2pi;
                core(n, k, k, 1.0, Iz, k, 1, iF, k, NULL, 0, Ki, k, 0);                 /* Kinf */
                core(n, k, k, -1.0, Ki, k, 1, Fs, k, Pz, k, G, k, 0);                   /* (Pstar(:, z) - Kinf Fstar) inv(Finf) */
                core(n, k, k, 1.0, G, k, 1, iF, k, NULL, 0, Ks, k, 0);
                for (bint r = 0; r < n; r++) for (bint i = 0; i < k; i++) a[r] += Ki[r * k + i] * v[i];
                for (bint r = 0; r < n; r++) for (bint q2 = r; q2 < n; q2++) {
                    double e = 0.0, f = 0.0;
                    for (bint i = 0; i < k; i++) {
                        e += 0.5 * (Pz[r * k + i] * Ki[q2 * k + i] + Pz[q2 * k + i] * Ki[r * k + i]);
                        e += 0.5 * (Iz[r * k + i] * Ks[q2 * k + i] + Iz[q2 * k + i] * Ks[r * k + i]);
                        f += 0.5 * (Iz[r * k + i] * Ki[q2 * k + i] + Iz[q2 * k + i] * Ki[r * k + i]);
                    }
                    Pstar[q2 * n + r] = Pstar[r * n + q2] = Pstar[r * n + q2] - e;
                    Pinf[q2 * n + r] = Pinf[r * n + q2] = Pinf[r * n + q2] - f;
                }
            }
        }
        sandwich(core, n, n, T, Tt, Pstar, QQ, X, ws);
        memcpy(Pstar, X, sizeof(double) * (size_t)nn);
        sandwich(core, n, n, T, Tt, Pinf, NULL, X, ws);
        memcpy(Pinf, X, sizeof(double) * (size_t)nn);
        core(1, n, n, 1.0, a, 0, 1, Tt, n, NULL, 0, x, 0, 0);
        memcpy(a, x, sizeof(double) * (size_t)n);
        t++;
        rk = any_sv_above(n, Pinf, pp, !uni && obs ? NULL : z, dtol);
    }
    if (rk < 0 || t >= smpl) goto done;
    for (int i = 0; i < t; i++) dlik[i] *= 0.5;
    *s = t;
    st = 0;
done:
    free(w);
    return st;
}

/* ---------------------------------------------------------------------------------------------------------------------
 * The univariate filter with analytic derivatives for Z = I(z, :) and no missing data: analytic_hessian.univariate_filter_full (full: DLIK, Hess) and
 * analytic_derivation.univariate_filter (DLIK, dlik: smpl x k, halved), i.e. univariate_kalman_filter.m, univariate_kalman_filter_ss.m,
 * univariate_computeDLIK.m and univariate_computeDstate.m.  Parameters first: DT, DOm, DP0 k x n x n; DYss k x n; DH pp x k; second derivatives by pair c =
 * (i <= j), j outer: D2T, D2Om, D2P0 nc x n x n; D2Yss n x k x k; D2H pp x k x k.  The formulas are those of the Python code; T X T' + ... of a pair of terms
 * that are transposes of each other is formed once.
 * 0; 2: a variance not above kalman_tol (the Python code decides); 3: no memory; 4: ss_all is -1 and matters (steady-state periods before the end
 * of the presample). */
static void add_outer(bint n, double s, const double *x, const double *y, double *M)          /* M += s x y' */
{
    for (bint i = 0; i < n; i++) { const double t = s * x[i]; if (t != 0) for (bint j = 0; j < n; j++) M[i * n + j] += t * y[j]; }
}

int pydyn_rg_ad_univariate(int full, int k_, int n_, int pp_, int smpl, int presample, int ss_all, double kalman_tol, double riccati_tol,
                           const double *Y, const double *a0, const double *P0, const double *T, const double *QQ, const double *Hd,
                           const int64_t *z, const double *DT, const double *DYss, const double *DOm, const double *DH, const double *DP0,
                           const double *D2T, const double *D2Yss, const double *D2Om, const double *D2H, const double *D2P0, double *DLIK,
                           double *Hess, double *dlik)
{
    const core_t core = rg_core();
    const bint k = k_, n = n_, pp = pp_, nn = n * n, nc = full ? k * (k + 1) / 2 : 0;
    double *buf = (double *)malloc(sizeof(double) * (size_t)(n + 9 * nn + k * (2 * n + nn) + pp * k * (n + 1) + nc * (2 * n + nn) + pp * nc * (n + 1)
                                                             + 2 * n * pp + 3 * n + 3 * k + k * k + 8 + nn * (3 * k + 1)));
    if (!buf) return 3;
    double *a = buf, *P = a + n, *PP = P + nn, *Tt = PP + nn, *W = Tt + nn, *X = W + nn, *S = X + nn, *V = S + nn, *PT = V + nn;     /* + 1 nn spare */
    double *Da = PT + 2 * nn, *Dn = Da + k * n, *DP = Dn + k * n, *DDK = DP + k * nn, *DDF = DDK + pp * k * n, *D2a = DDF + pp * k;
    double *D2n = D2a + nc * n, *D2P = D2n + nc * n, *DD2K = D2P + nc * nn, *DD2F = DD2K + pp * nc * n, *K = DD2F + pp * nc, *oldK = K + n * pp;
    double *PZ = oldK + n * pp, *Ki = PZ + n, *an = Ki + n, *Dv = an + n, *D2v = Dv + 3 * k, *TDP = D2v + k * k;      /* TDP: k matrices DP_j T' */
    double *DTt = TDP + k * nn, *DTP = DTt + k * nn;                                                     /* DT_j' and DT_j P */
    int notsteady = 1, first = 1, st = 0, t = 0;
    memcpy(a, a0, sizeof(double) * (size_t)n);
    memcpy(P, P0, sizeof(double) * (size_t)nn);
    memcpy(DP, DP0, sizeof(double) * (size_t)(k * nn));
    if (full) memcpy(D2P, D2P0, sizeof(double) * (size_t)(nc * nn));
    for (bint i = 0; i < k * n; i++) Da[i] = 0.0;
    for (bint i = 0; i < nc * n; i++) D2a[i] = 0.0;
    for (bint i = 0; i < n * pp; i++) K[i] = NAN;
    for (bint i = 0; i < k; i++) DLIK[i] = 0.0;
    for (bint i = 0; full && i < k * k; i++) Hess[i] = 0.0;
    transpose(n, n, T, Tt);
    for (bint j = 0; j < k; j++) transpose(n, n, DT + j * nn, DTt + j * nn);
    for (; t < smpl; t++) {
        const int ss = !notsteady, count = t >= presample || (ss && ss_all);
        if (ss && t < presample && ss_all < 0) { st = 4; goto done; }
        double *M = P;
        if (ss) { memcpy(PP, P, sizeof(double) * (size_t)nn); M = PP; }
        else for (bint i = 0; i < n; i++) for (bint j = 0; j < i; j++) P[i * n + j] = P[j * n + i] = (P[i * n + j] + P[j * n + i]) / 2;
        if (dlik) for (bint j = 0; j < k; j++) dlik[(bint)t * k + j] = 0.0;
        for (bint i = 0; i < pp; i++) {
            const bint c = z[i];
            const double v = Y[i * smpl + t] - a[c], F = M[c * n + c] + Hd[i];
            if (!(F > kalman_tol)) { st = 2; goto done; }
            for (bint r = 0; r < n; r++) { PZ[r] = M[r * n + c]; Ki[r] = PZ[r] / F; }
            double *DK = DDK + i * k * n, *DF = DDF + i * k, *D2K = DD2K + i * nc * n, *D2F = DD2F + i * nc;
            for (bint j = 0; j < k; j++) Dv[j] = -Da[j * n + c] - DYss[j * n + c];
            if (!ss) {
                for (bint r = 0; r < n; r++) K[i * n + r] = Ki[r];
                for (bint j = 0; j < k; j++) {
                    const double *D = DP + j * nn;
                    DF[j] = D[c * n + c] + DH[i * k + j];
                    for (bint r = 0; r < n; r++) DK[j * n + r] = D[r * n + c] / F - PZ[r] * DF[j] / (F * F);
                }
            }
            for (bint j = 0, q = 0; full && j < k; j++) for (bint l = 0; l <= j; l++, q++) {
                if (!ss) {
                    const double *U = D2P + q * nn, *Dj = DP + j * nn, *Dl = DP + l * nn;
                    const double f = U[c * n + c] + D2H[(i * k + j) * k + l];
                    D2F[q] = f;
                    for (bint r = 0; r < n; r++)
                        D2K[q * n + r] = U[r * n + c] / F - PZ[r] * f / (F * F) - Dl[r * n + c] * DF[j] / (F * F) - Dj[r * n + c] * DF[l] / (F * F)
                                         + 2 / (F * F * F) * PZ[r] * DF[l] * DF[j];
                }
                D2v[j * k + l] = -D2a[q * n + c] - D2Yss[(c * k + j) * k + l];
                D2v[l * k + j] = -D2a[q * n + c] - D2Yss[(c * k + l) * k + j];
            }
            for (bint j = 0; j < k; j++) {
                const double x = DF[j] / F + 2 * Dv[j] / F * v - v * v / (F * F) * DF[j];
                if (dlik) dlik[(bint)t * k + j] += x;
                if (count) DLIK[j] += x;
            }
            if (full && count)
                for (bint j = 0, q = 0; j < k; j++) for (bint l = 0; l <= j; l++, q++) for (int s = 0; s < (l == j ? 1 : 2); s++) {
                    const bint r = s ? l : j, m = s ? j : l;                     /* both (j, l) and (l, j) */
                    Hess[r * k + m] += D2F[q] / F - DF[r] * DF[m] / (F * F) + 2 * D2v[r * k + m] / F * v + 2 * Dv[r] * Dv[m] / F
                                       - 2 * DF[r] * Dv[m] * v / (F * F) - v * v / (F * F) * D2F[q] - 2 * v / (F * F) * Dv[r] * DF[m]
                                       + 2 * v * v / (F * F * F) * DF[r] * DF[m];
                }
            for (bint j = 0, q = 0; full && j < k; j++) for (bint l = 0; l <= j; l++, q++)
                for (bint r = 0; r < n; r++)
                    D2a[q * n + r] += D2K[q * n + r] * v + DK[l * n + r] * Dv[j] + DK[j * n + r] * Dv[l] + Ki[r] * D2v[j * k + l];
            for (bint j = 0; j < k; j++) for (bint r = 0; r < n; r++) Da[j * n + r] += DK[j * n + r] * v + Ki[r] * Dv[j];
            if (!ss) {
                for (bint j = 0, q = 0; full && j < k; j++) for (bint l = 0; l <= j; l++, q++) {
                    double *U = D2P + q * nn;
                    const double *Dj = DP + j * nn, *Dl = DP + l * nn;
                    for (bint r = 0; r < n; r++) {                              /* the upper triangle; row r with column c of the symmetric matrices */
                        const double u = r <= c ? U[r * n + c] : W[r];
                        if (r <= c) W[r] = u;
                        if (r == c) for (bint e = c + 1; e < n; e++) W[e] = U[c * n + e];
                        for (bint e = r; e < n; e++)
                            U[r * n + e] = U[r * n + e] - u * Ki[e] - Dj[r * n + c] * DK[l * n + e] - Dl[r * n + c] * DK[j * n + e] - PZ[r] * D2K[q * n + e];
                    }
                    for (bint r = 1; r < n; r++) for (bint e = 0; e < r; e++) U[r * n + e] = U[e * n + r];
                }
                for (bint j = 0; j < k; j++) {
                    double *D = DP + j * nn;
                    for (bint r = 0; r < n; r++) W[r] = D[r * n + c];
                    add_outer(n, -1.0, W, Ki, D);
                    add_outer(n, -1.0, PZ, DK + j * n, D);
                }
            }
            for (bint r = 0; r < n; r++) a[r] += Ki[r] * v;
            for (bint r = 0; r < n; r++) for (bint e = r; e < n; e++) M[r * n + e] -= PZ[r] * Ki[e];
            for (bint r = 1; r < n; r++) for (bint e = 0; e < r; e++) M[r * n + e] = M[e * n + r];
        }
        /* univariate_computeDstate */
        if (!ss) {
            core(n, n, n, 1.0, P, n, 1, Tt, n, NULL, 0, PT, n, 0);                                 /* P T' */
            for (bint j = 0; j < k; j++) {
                core(n, n, n, 1.0, DP + j * nn, n, 1, Tt, n, NULL, 0, TDP + j * nn, n, 0);          /* DP_j T' */
                core(n, n, n, 1.0, DT + j * nn, n, 1, P, n, NULL, 0, DTP + j * nn, n, 0);           /* DT_j P */
            }
        }
        for (bint j = 0, q = 0; full && j < k; j++) for (bint l = 0; l <= j; l++, q++) {
            double *d = D2n + q * n;
            core(1, n, n, 1.0, Da + j * n, 0, 1, DTt + l * nn, n, NULL, 0, d, 0, 0);
            core(1, n, n, 1.0, Da + l * n, 0, 1, DTt + j * nn, n, d, 0, d, 0, 0);
            core(1, n, n, 1.0, D2a + q * n, 0, 1, Tt, n, d, 0, d, 0, 0);
            for (bint r = 0; r < n; r++) { double s = 0.0; const double *x = D2T + q * nn + r * n; for (bint e = 0; e < n; e++) s += x[e] * a[e]; d[r] += s; }
            if (!ss) {
                double *U = D2P + q * nn;
                /* S = DT_l DP_j T' + DT_j DP_l T' + D2T P T' + DT_j P DT_l'; the new U = T U T' + S + S' + D2Om */
                core(n, n, n, 1.0, DT + l * nn, n, 1, TDP + j * nn, n, NULL, 0, S, n, 0);
                core(n, n, n, 1.0, DT + j * nn, n, 1, TDP + l * nn, n, S, n, S, n, 0);
                core(n, n, n, 1.0, D2T + q * nn, n, 1, PT, n, S, n, S, n, 0);
                core(n, n, n, 1.0, DTP + j * nn, n, 1, DTt + l * nn, n, S, n, S, n, 0);
                sandwich(core, n, n, T, Tt, U, D2Om + q * nn, X, V);
                for (bint r = 0; r < n; r++) for (bint e = r; e < n; e++) U[r * n + e] = U[e * n + r] = X[r * n + e] + (S[r * n + e] + S[e * n + r]);
            }
        }
        for (bint j = 0; j < k; j++) {
            double *d = Dn + j * n;
            core(1, n, n, 1.0, Da + j * n, 0, 1, Tt, n, NULL, 0, d, 0, 0);
            core(1, n, n, 1.0, a, 0, 1, DTt + j * nn, n, d, 0, d, 0, 0);
            if (!ss) {                                                                             /* T DP T' + DT P T' + (DT P T')' + DOm */
                core(n, n, n, 1.0, DT + j * nn, n, 1, PT, n, NULL, 0, S, n, 0);
                core(n, n, n, 1.0, T, n, 1, TDP + j * nn, n, DOm + j * nn, n, X, n, 0);
                for (bint r = 0; r < n; r++) for (bint e = 0; e < n; e++) DP[j * nn + r * n + e] = X[r * n + e] + (S[r * n + e] + S[e * n + r]);
            }
        }
        memcpy(Da, Dn, sizeof(double) * (size_t)(k * n));
        if (full) memcpy(D2a, D2n, sizeof(double) * (size_t)(nc * n));
        core(1, n, n, 1.0, a, 0, 1, Tt, n, NULL, 0, an, 0, 0);
        memcpy(a, an, sizeof(double) * (size_t)n);
        if (!ss) {
            sandwich(core, n, n, T, Tt, P, QQ, X, V);
            memcpy(P, X, sizeof(double) * (size_t)nn);
            double mx = -INFINITY;
            int any = 0;
            for (bint i = 0; i < n * pp; i++) {
                const double d = first ? fabs(K[i] - INFINITY) : fabs(K[i] - oldK[i]);
                if (!isnan(d)) { any = 1; if (d > mx) mx = d; }
            }
            notsteady = any && mx > riccati_tol;
            memcpy(oldK, K, sizeof(double) * (size_t)(n * pp));
            first = 0;
        }
    }
    for (bint j = 0; j < k; j++) DLIK[j] /= 2;
    for (bint j = 0; full && j < k * k; j++) Hess[j] = -Hess[j] / 2;
    for (bint j = 0; dlik && j < k * (bint)smpl; j++) dlik[j] /= 2;
done:
    free(buf);
    return st;
}
