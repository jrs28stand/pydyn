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

int pydyn_forecast_error_inverse(bint k, const double *F, double tol, double *det, double *iF);        /* kalman.c */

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
 * L: work, k x k.  1 when the reciprocal condition number (1-norm, from the inverse itself, hence at most LAPACK's estimate) is at
 * least tol; 0 otherwise, and for anything that is not positive definite, finite and of moderate determinant: the caller then decides as
 * Dynare does. */
static int chol_inverse(bint k, const double *F, double tol, double *det, double *iF, bint ld, double *L)
{
    double d = 1.0, na = 0.0, nb = 0.0;
    for (bint j = 0; j < k; j++) {
        double s = F[j * k + j];
        for (bint q = 0; q < j; q++) s -= L[j * k + q] * L[j * k + q];
        if (!(s > 0 && s < INFINITY)) return 0;
        d *= s;
        const double c = sqrt(s);
        L[j * k + j] = c;
        for (bint i = j + 1; i < k; i++) {
            double t = F[i * k + j];
            for (bint q = 0; q < j; q++) t -= L[i * k + q] * L[j * k + q];
            L[i * k + j] = t / c;
        }
    }
    if (!(d > 1e-290 && d < 1e290)) return 0;
    for (bint j = 0; j < k; j++) {                          /* L = inv(L) */
        L[j * k + j] = 1.0 / L[j * k + j];
        for (bint i = j + 1; i < k; i++) {
            double t = 0.0;
            for (bint q = j; q < i; q++) t -= L[i * k + q] * L[q * k + j];
            L[i * k + j] = t / L[i * k + i];
        }
    }
    for (bint i = 0; i < k; i++)                            /* L' L */
        for (bint j = i; j < k; j++) {
            double t = 0.0;
            for (bint q = j; q < k; q++) t += L[q * k + i] * L[q * k + j];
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

/* kalman.py kalman_filter without rescale: the arguments, the outputs and the return values 0 and 2 of pydyn_kalman_filter (kalman.c)
 * except that a forecast-error variance that needs the Python code gives 3 without more: the caller runs pydyn_kalman_filter.
 * The state vector is reordered: first the ns variables with a non-zero column in T, then the others.  With Ts these columns,
 *   P(t+1) = Ts (P - K P(z, :))(s, s) Ts' + QQ,   a(t+1) = Ts (a + K v)(s);
 * P holds its upper triangle only (F, K and the block (s, s) are read from it). */
int pydyn_rg_kalman_filter(int pp, int smpl, int n_, const double *Y, const double *a0, const double *P0, const double *T, const double *QQ0,
                           const double *H, const int64_t *z, const unsigned char *obs, int no_more_missing, double kalman_tol,
                           double riccati_tol, double *det, double *q, int64_t *kk, int *t_steady, const double *QQpath, int steady_from)
{
    const core_t core = rg_core();
    const bint n = n_, nn = n * n, pq = pp > 0 ? pp : 1, ld = (n + 7) & ~(bint)7, lp = (pq + 7) & ~(bint)7;
    char *mem = (char *)malloc(sizeof(double) * (size_t)(6 * n * ld + 3 * pq * ld + 3 * pq * pq + pq * lp + 2 * n + 2 * pq + 16)
                               + sizeof(bint) * (size_t)(2 * n + 3 * pq + 4) + 64);
    if (!mem) return 3;
    double *P = (double *)(((uintptr_t)mem + 63) & ~(uintptr_t)63), *X = P + n * ld, *Ts = X + n * ld, *TsT = Ts + n * ld;
    double *Y1 = TsT + n * ld, *Q = Y1 + n * ld, *Pr = Q + n * ld, *Kt = Pr + pq * ld, *oldK = Kt + pq * ld;
    double *iF = oldK + pq * ld, *F = iF + pq * lp, *L = F + pq * pq, *iFc = L + pq * pq;
    double *a = iFc + pq * pq, *as = a + n, *v = as + n, *w = v + pq;
    bint *pos = (bint *)(w + pq), *ord = pos + n, *zo = ord + n, *di = zo + pq, *zt = di + pq;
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
            if (!chol_inverse(k, F, kalman_tol, &det[t], iF, lp, L)) {
                for (bint i = 0; i < k; i++) for (bint j = 0; j < k; j++) F[i * k + j] = Pr[i * ld + zt[j]] + H[di[i] * pp + di[j]];
                if (pydyn_forecast_error_inverse(k, F, kalman_tol, &det[t], iFc) != 1) { status = 3; goto done; }
                for (bint i = 0; i < k; i++) for (bint j = 0; j < k; j++) iF[i * lp + j] = iFc[i * k + j];
            }
            F_singular = 0;
            kk[t] = k;
            double qt = 0.0;
            for (bint j = 0; j < k; j++) {
                double s = 0.0;
                for (bint i = 0; i < k; i++) s += v[i] * iF[i * lp + j];
                qt += s * v[j];
            }
            q[t] = qt;
            core(k, k, n, 1.0, iF, lp, 1, Pr, ld, NULL, 0, Kt, ld, 0);                    /* K' = iF P(z, :) */
            core(ns, k, ns, -1.0, Kt, 1, ld, Pr, ld, P, ld, X, ld, 1);                    /* (P - K P(z, :))(s, s) */
            core(1, k, ns, 1.0, v, 0, 1, Kt, ld, as, 0, as, 0, 0);
        } else
            for (bint i = 0; i < ns; i++) for (bint j = i; j < ns; j++) X[i * ld + j] = P[i * ld + j];
        for (bint i = 1; i < ns; i++) for (bint j = 0; j < i; j++) X[i * ld + j] = X[j * ld + i];
        core(n, ns, ns, 1.0, Ts, ld, 1, X, ld, NULL, 0, Y1, ld, 0);
        core(n, ns, n, 1.0, Y1, ld, 1, TsT, ld, Q, ld, P, ld, 1);
        core(1, ns, n, 1.0, as, 0, 1, TsT, ld, NULL, 0, a, 0, 0);
        if (k && (!obs || t >= no_more_missing) && t >= steady_from) {      /* notsteady = max |K - oldK| > riccati_tol */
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
    for (int s = t; s < smpl; s++) {                                        /* steady-state gain (in oldK) */
        double qt = 0.0;
        for (bint i = 0; i < pp; i++) v[i] = Y[i * smpl + s] - a[zo[i]];
        for (bint j = 0; j < pp; j++) {
            double x = 0.0;
            for (bint i = 0; i < pp; i++) x += v[i] * iF[i * lp + j];
            qt += x * v[j];
        }
        q[s] = qt;
        core(1, pp, ns, 1.0, v, 0, 1, oldK, ld, a, 0, as, 0, 0);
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
