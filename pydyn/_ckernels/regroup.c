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

/* perturbation.c and kalman.c */
int pydyn_schur_sorted(int n, const double *a, int64_t s0, int64_t s1, double threshold, double *U, double *T, int *k);
int pydyn_kalman_lik(int pp, int smpl, int ts, int start, const double *det, const double *q, const int64_t *kk, double log2pi, double *lik,
                     double *LIK);

/* The plain case of Estimation._minus_loglik (dsge_likelihood.m) after the first-order solution y = G y(-1) + H u (ng variables, nu shocks, C order):
 * T = G(r, r), R = H(r, :), QQ = R Q R', P0 = lyapunov_symm(T, QQ) (harvey > 0: harvey * I, lik_init = 2), the data minus the steady state of the
 * observed variables (od; its log with loglinear), the filter from a = 0 (a0r NULL) or a = T a0r, the densities and minus their sum after the presample.
 * data: smpl x pp.  keep: the Schur step of the last call (2 + 3 n^2 numbers, keep[0] = 0 at first), used again for the same T.
 * Returns 0, or 1 when the Python code has to run (whatever is not finite, a singular variance, ...): nothing is decided here. */
int pydyn_rg_lik(int ng_, int nu_, int n_, int pp_, int smpl, const double *G, const double *Hs, const int64_t *r, const int64_t *z,
                 const int64_t *od, const double *ys, int loglinear, const double *Q, const double *H, const double *data,
                 const unsigned char *obs, int no_more_missing, double kalman_tol, double riccati_tol, double threshold, double cthr,
                 double harvey, int presample, double log2pi, double *keep, double *lik, double *LIK, const double *a0r)
{
    const core_t core = rg_core();
    const bint ng = ng_, nu = nu_, n = n_, pp = pp_, nn = n * n;
    int st = 1, ts = 0;
    double *w = (double *)malloc(sizeof(double) * (size_t)(3 * nn + 3 * n * nu + n + (pp + 3) * (bint)smpl + 8));
    if (!w) return 1;
    double *T = w, *QQ = T + nn, *P = QQ + nn, *R = P + nn, *Rt = R + n * nu, *RQ = Rt + n * nu, *a = RQ + n * nu, *Y = a + n;
    double *det = Y + pp * smpl, *q = det + smpl;
    int64_t *kk = (int64_t *)(q + smpl);
    for (bint i = 0; i < n; i++) {
        const double *g = G + r[i] * ng, *h = Hs + r[i] * nu;
        a[i] = 0.0;
        for (bint j = 0; j < n; j++) { const double x = g[r[j]]; if (!isfinite(x)) goto done; T[i * n + j] = x; }
        for (bint j = 0; j < nu; j++) { const double x = h[j]; if (!isfinite(x)) goto done; Rt[j * n + i] = R[i * nu + j] = x; }
    }
    core(n, nu, nu, 1.0, R, nu, 1, Q, nu, NULL, 0, RQ, nu, 0);
    core(n, nu, n, 1.0, RQ, nu, 1, Rt, n, NULL, 0, QQ, n, 1);
    for (bint i = 1; i < n; i++) for (bint j = 0; j < i; j++) QQ[i * n + j] = QQ[j * n + i];
    if (harvey > 0) {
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
    if (pydyn_rg_kalman_filter(pp_, smpl, n_, Y, a, P, T, QQ, H, z, obs, no_more_missing, kalman_tol, riccati_tol, det, q, kk, &ts, NULL, 0))
        goto done;
    if (pydyn_kalman_lik(pp_, smpl, ts, presample, det, q, kk, log2pi, lik, LIK)) goto done;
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

/* Estimation._solve_from_steady_state in one call: the dynamic Jacobian from its nnz non-zeros (positions pos in the n x (3 n + k) matrix), the
 * first-order solution, the columns of G that are no states (ist) set to zero, and with loglinear (ys not NULL) the scaling by ys (1 where logd is
 * 0): the same operations in the same order.  0: G, H are set; 1: the Python code has to run. */
int pydyn_rg_solution(int n_, int k_, int nnz, const double *vals, const int64_t *pos, double qz, double zt, const unsigned char *ist,
                      const double *ys, const unsigned char *logd, double *G, double *H)
{
    const bint n = n_, k = k_, nc = 3 * n + k;
    double *J = (double *)malloc(sizeof(double) * (size_t)(n * nc + n * n + 6 * n + 1)), rc = 0.0;
    int cnt[6], st;
    if (!J) return 1;
    double *gx = J + n * nc, *eig = gx + n * n, *sc = eig + 4 * n, *inv = sc + n;
    memset(J, 0, sizeof(double) * (size_t)(n * nc));
    for (int i = 0; i < nnz; i++) J[pos[i]] = vals[i];
    st = pydyn_first_order(n_, k_, J, nc, 1, J + n, nc, 1, J + 2 * n, nc, 1, J + 3 * n, nc, 1, NULL, NULL, qz, zt, G, H, gx, eig, cnt, &rc, 1);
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
    return st != 0;
}

/* ---------------------------------------------------------------------------------------------------------------------
 * The stationary phase of smoother._smoother_multivariate (missing_DiffuseKalmanSmootherH1_Z.m) for a selection matrix Z = I(z, :) and
 * constant Q: arguments and arrays as pydyn_smoother_fwd (kalman.c), z in place of Z.  The recursion for P is the one of pydyn_rg_kalman_filter;
 * the tests are those of the definition on the correlation matrix of the forecast errors.  L (T - T K Z) is filled when it is not NULL.
 * Returns 0, 422 (a variance below kalman_tol) or 3 (pydyn_smoother_fwd has to decide). */
int pydyn_rg_smoother_fwd(int n_, int pp_, int smpl, int d, int nk, const double *T, const int64_t *z, const double *QQ, const double *H,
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
