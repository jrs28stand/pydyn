/* This file is part of pydyn.
 *
 * Compiled inner loops of pydyn.kalman.kalman_filter and of the stationary phase of
 * pydyn.smoother._smoother_multivariate, ports of matlab/kalman/likelihood/kalman_filter.m,
 * missing_observations_kalman_filter.m and missing_DiffuseKalmanSmootherH1_Z.m from Dynare 7.2
 * (Copyright (C) 2004-2026 Dynare Team, https://www.dynare.org), modified in 2026.
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the
 * GNU General Public License as published by the Free Software Foundation, either version 3 of the
 * License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
 * GNU General Public License (file LICENSE) for details.
 *
 * BIT FOR BIT WITH THE PYTHON CODE. Every matrix product is evaluated the way numpy's matmul
 * evaluates the corresponding Python expression: same dispatch (dot / plain loop / gemv / gemm),
 * same CBLAS arguments, with the BLAS and LAPACK functions of numpy's own OpenBLAS (pointers set by
 * pydyn_set_blas). inv and det follow numpy.linalg (gesv against the identity; getrf, then
 * sign * exp(sum log|u_ii|)). Logarithms that numpy would take are left to Python (numpy's log is
 * not glibc's), so the filter returns determinants. Compiled with -ffp-contract=off (no fused
 * multiply-adds). In Octave mode (pydyn_set_ref_matmul) every product is instead the sequential sum of the reference
 * BLAS Octave links, as the Python code computes it with pydyn.reflapack.mtimes. Cases the Python code handles on its correlation-matrix branch are reported back
 * (status 3) and rerun in Python. tests/test_ckernels.py checks exact equality.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int64_t bint;                                   /* ILP64 OpenBLAS of numpy */
enum { RowMajor = 101, ColMajor = 102, NoTrans = 111, Trans = 112 };
typedef void (*gemm_t)(int, int, int, bint, bint, bint, double, const double *, bint, const double *, bint,
                       double, double *, bint);
typedef void (*gemv_t)(int, int, bint, bint, double, const double *, bint, const double *, bint, double,
                       double *, bint);
typedef double (*dot_t)(bint, const double *, bint, const double *, bint);
typedef void (*getrf_t)(bint *, bint *, double *, bint *, bint *, bint *);
typedef void (*gesv_t)(bint *, bint *, double *, bint *, bint *, double *, bint *, bint *);

static gemm_t c_gemm;
static gemv_t c_gemv;
static dot_t c_dot;
static getrf_t f_getrf;
static gesv_t f_gesv;

void pydyn_set_blas(void *gemm, void *gemv, void *dot, void *getrf, void *gesv)
{
    c_gemm = (gemm_t)gemm; c_gemv = (gemv_t)gemv; c_dot = (dot_t)dot;
    f_getrf = (getrf_t)getrf; f_gesv = (gesv_t)gesv;
}

/* numpy's dgemm for the other files (matrices by columns; only where another order of the sums is allowed) */
void pydyn_blas_gemm(int ta, int tb, int m, int n, int k, double al, const double *A, int lda, const double *B, int ldb, double be, double *C, int ldc)
{
    c_gemm(ColMajor, ta ? Trans : NoTrans, tb ? Trans : NoTrans, m, n, k, al, A, lda, B, ldb, be, C, ldc);
}

/* Octave mode (pydyn.reflapack.exact()): every product is the sequential sum of the reference BLAS that Octave links
 * (dgemm/dgemv/ddot of netlib: c_ij = ((0 + a_i1 b_1j) + a_i2 b_2j) + ..., no FMA), instead of numpy's dispatch to
 * OpenBLAS.  Set by the caller around one call. */
static int ref_mm = 0;

void pydyn_set_ref_matmul(int on)
{
    ref_mm = on;
}

/* Octave's op(A) * op(B) (reflapack.mtimes): a 1 x 1 operand is a scalar (elementwise product), otherwise every element is the sum
 * from 0 over k = 1..n in that order (dgemm, dgemv and ddot of the reference BLAS).  ref_rows (B with contiguous rows) keeps a tile of
 * 4 x 8 elements in registers while k runs: each element still accumulates its products one after the other, so the bits depend neither
 * on the tiling nor on the vector length.  A k whose column of A is zero is left out when that row of B is finite (adding a zero
 * to a sum that starts from +0 changes nothing); likewise a zero row of B.  B with contiguous columns is copied first. */
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__linux__)
#define REF_CLONES __attribute__((target_clones("avx2", "default")))
#else
#define REF_CLONES
#endif
#if defined(__GNUC__)
typedef double v4d __attribute__((vector_size(32), aligned(8), may_alias));
#define LD4(p_) (*(const v4d *)(p_))
#define ST4(p_, v_) (*(v4d *)(p_) = (v_))

REF_CLONES
static void ref_core(bint m, bint nk, bint p, const double *A, bint am, const bint *ao, const double *B, const bint *bo, double *C)
{
    const v4d z = {0.0, 0.0, 0.0, 0.0};
    bint i = 0;
    for (; i + 4 <= m; i += 4) {
        const double *a = A + i * am;
        double *c = C + i * p;
        bint j = 0;
        for (; j + 8 <= p; j += 8) {
            v4d c00 = z, c01 = z, c10 = z, c11 = z, c20 = z, c21 = z, c30 = z, c31 = z;
            for (bint q = 0; q < nk; q++) {
                const double *x = a + ao[q], *b = B + bo[q] + j;
                const v4d b0 = LD4(b), b1 = LD4(b + 4);
                const double x0 = x[0], x1 = x[am], x2 = x[2 * am], x3 = x[3 * am];
                c00 = c00 + x0 * b0; c01 = c01 + x0 * b1;
                c10 = c10 + x1 * b0; c11 = c11 + x1 * b1;
                c20 = c20 + x2 * b0; c21 = c21 + x2 * b1;
                c30 = c30 + x3 * b0; c31 = c31 + x3 * b1;
            }
            ST4(c + j, c00); ST4(c + j + 4, c01);
            ST4(c + p + j, c10); ST4(c + p + j + 4, c11);
            ST4(c + 2 * p + j, c20); ST4(c + 2 * p + j + 4, c21);
            ST4(c + 3 * p + j, c30); ST4(c + 3 * p + j + 4, c31);
        }
        for (; j + 4 <= p; j += 4) {
            v4d c0 = z, c1 = z, c2 = z, c3 = z;
            for (bint q = 0; q < nk; q++) {
                const double *x = a + ao[q];
                const v4d b0 = LD4(B + bo[q] + j);
                c0 = c0 + x[0] * b0; c1 = c1 + x[am] * b0; c2 = c2 + x[2 * am] * b0; c3 = c3 + x[3 * am] * b0;
            }
            ST4(c + j, c0); ST4(c + p + j, c1); ST4(c + 2 * p + j, c2); ST4(c + 3 * p + j, c3);
        }
        for (; j < p; j++) {
            double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
            for (bint q = 0; q < nk; q++) {
                const double *x = a + ao[q], b0 = B[bo[q] + j];
                c0 = c0 + x[0] * b0; c1 = c1 + x[am] * b0; c2 = c2 + x[2 * am] * b0; c3 = c3 + x[3 * am] * b0;
            }
            c[j] = c0; c[p + j] = c1; c[2 * p + j] = c2; c[3 * p + j] = c3;
        }
    }
    for (; i < m; i++) {
        const double *a = A + i * am;
        double *c = C + i * p;
        bint j = 0;
        for (; j + 8 <= p; j += 8) {
            v4d c0 = z, c1 = z;
            for (bint q = 0; q < nk; q++) {
                const double x0 = a[ao[q]], *b = B + bo[q] + j;
                c0 = c0 + x0 * LD4(b); c1 = c1 + x0 * LD4(b + 4);
            }
            ST4(c + j, c0); ST4(c + j + 4, c1);
        }
        for (; j < p; j++) {
            double c0 = 0.0;
            for (bint q = 0; q < nk; q++) c0 = c0 + a[ao[q]] * B[bo[q] + j];
            c[j] = c0;
        }
    }
}
#else
static void ref_core(bint m, bint nk, bint p, const double *A, bint am, const bint *ao, const double *B, const bint *bo, double *C)
{
    for (bint i = 0; i < m; i++) {
        double *c = C + i * p;
        for (bint j = 0; j < p; j++) c[j] = 0.0;
        for (bint q = 0; q < nk; q++) {
            const double x = A[i * am + ao[q]], *b = B + bo[q];
            for (bint j = 0; j < p; j++) c[j] = c[j] + x * b[j];
        }
    }
}
#endif

/* is x (n elements, stride s) all zero, and y (m elements, stride r) finite? */
static int zero_term(bint n, const double *x, bint s, bint m, const double *y, bint r)
{
    for (bint i = 0; i < n; i++) if (x[i * s] != 0.0) return 0;          /* (NaN != 0) */
    for (bint i = 0; i < m; i++) if (!isfinite(y[i * r])) return 0;
    return 1;
}

static void ref_rows(bint m, bint n, bint p, const double *A, bint am, bint an, const double *B, bint bn, double *C)
{
    bint st[256], *o = n <= 128 ? st : (bint *)malloc(sizeof(bint) * 2 * (size_t)n), nk = 0;
    if (!o) abort();
    for (bint k = 0; k < n; k++) {
        const double *a = A + k * an, *b = B + k * bn;
        if ((a[0] == 0.0 && zero_term(m, a, am, p, b, 1)) || (b[0] == 0.0 && zero_term(p, b, 1, m, a, am))) continue;
        o[nk] = k * an; o[n + nk] = k * bn; nk++;
    }
    ref_core(m, nk, p, A, am, o, B, o + n, C);
    if (o != st) free(o);
}

static void ref_matmul(bint m, bint n, bint p, const double *A, bint am, bint an, const double *B, bint bn, bint bp, double *C)
{
    if (n == 1 && (m == 1 || p == 1)) {
        for (bint i = 0; i < m; i++) for (bint j = 0; j < p; j++) C[i * p + j] = A[i * am] * B[j * bp];
        return;
    }
    if (p > 1 && bp == 1) { ref_rows(m, n, p, A, am, an, B, bn, C); return; }
    if (p > 1 && m > 2) {
        double st[256], *t = n * p <= 256 ? st : (double *)malloc(sizeof(double) * (size_t)(n * p));
        if (t) {
            for (bint k = 0; k < n; k++) for (bint j = 0; j < p; j++) t[k * p + j] = B[k * bn + j * bp];
            ref_rows(m, n, p, A, am, an, t, p, C);
            if (t != st) free(t);
            return;
        }
    }
    for (bint i = 0; i < m; i++)
        for (bint j = 0; j < p; j++) {
            double s = 0.0;
            for (bint k = 0; k < n; k++) s += A[i * am + k * an] * B[k * bn + j * bp];
            C[i * p + j] = s;
        }
}

/* numpy's is_blasable2d with strides in elements */
static int blasable(bint s1, bint s2, bint d2)
{
    return s2 == 1 && s1 >= d2 && s1 > 0;
}

/* numpy's DOUBLE_dot */
static double np_dot(bint n, const double *x, bint sx, const double *y, bint sy)
{
    if (sx > 0 && sy > 0 && !ref_mm) return 0.0 + c_dot(n, x, sx, y, sy);
    if (ref_mm && n == 1) return x[0] * y[0];                      /* 1 x 1 times 1 x 1 */
    double s = 0.0;
    for (bint i = 0; i < n; i++) s += x[i * sx] * y[i * sy];
    return s;
}

/* numpy's gemv helper: y = A x for A (m x n) with strides (s1m, s1n) */
static void np_gemv(const double *A, bint s1m, bint s1n, const double *x, bint sx, double *y, bint sy,
                    bint m, bint n)
{
    int order; bint lda;
    if (blasable(s1m, s1n, n)) { order = ColMajor; lda = s1m; }
    else { order = RowMajor; lda = s1n; }
    c_gemv(order, Trans, n, m, 1.0, A, lda, x, sx, 0.0, y, sy);
}

/* C (m x p, C-contiguous) = A (m x n, strides am, an) @ B (n x p, strides bn, bp), as numpy's matmul.
 * A 1-D left operand is m = 1 with am = 0; a 1-D right operand is p = 1 with bp = 0. */
static void np_matmul(bint m, bint n, bint p, const double *A, bint am, bint an, const double *B, bint bn,
                      bint bp, double *C)
{
    bint om = p, op = 1;
    if (m == 0 || n == 0 || p == 0) goto noblas;
    if (ref_mm) { ref_matmul(m, n, p, A, am, an, B, bn, bp, C); return; }
    int i1c = blasable(am, an, n), i1f = blasable(an, am, m);
    int i2c = blasable(bn, bp, p), i2f = blasable(bp, bn, n);
    int i1b = i1c || i1f, i2b = i2c || i2f;
    if (m == 1 || n == 1 || p == 1) {
        if (m == 1 && p == 1) { C[0] = np_dot(n, A, an, B, bn); return; }
        if (n == 1 && (p == 1 || m == 1)) goto noblas;
        if (m == 1 && i2b && blasable(an, 1, 1)) {              /* vector @ matrix */
            np_gemv(B, bp, bn, A, an, C, op, p, n);
            return;
        }
        if (p == 1 && i1b && blasable(bn, 1, 1)) {              /* matrix @ vector */
            np_gemv(A, am, an, B, bn, C, om, m, n);
            return;
        }
        goto noblas;
    }
    if (!(i1b && i2b)) {
        /* numpy copies an operand without contiguous rows or columns (a page A[:, :, i], say): by rows, or by columns when the stride
         * along the first axis is the smaller one */
        double *w = (double *)malloc(sizeof(double) * (size_t)((i1b ? 0 : m * n) + (i2b ? 0 : n * p)));
        if (!w) abort();
        if (!i1b) {
            int f = llabs(am) < llabs(an);
            for (bint i = 0; i < m; i++) for (bint k = 0; k < n; k++) w[f ? k * m + i : i * n + k] = A[i * am + k * an];
            A = w; am = f ? 1 : n; an = f ? m : 1;
        }
        if (!i2b) {
            double *x = w + (i1b ? 0 : m * n);
            int f = llabs(bn) < llabs(bp);
            for (bint k = 0; k < n; k++) for (bint j = 0; j < p; j++) x[f ? j * n + k : k * p + j] = B[k * bn + j * bp];
            B = x; bn = f ? 1 : p; bp = f ? n : 1;
        }
        np_matmul(m, n, p, A, am, an, B, bn, bp, C);
        free(w);
        return;
    }
    {
        int t1 = i1c ? NoTrans : Trans, t2 = i2c ? NoTrans : Trans;
        bint lda = i1c ? am : an, ldb = i2c ? bn : bp;
        if (A == B && m == p && am == bp && an == bn && t1 != t2) abort();     /* numpy would use syrk */
        c_gemm(RowMajor, t1, t2, m, p, n, 1.0, A, lda, B, ldb, 0.0, C, om);
        return;
    }
noblas:
    for (bint i = 0; i < m; i++)
        for (bint j = 0; j < p; j++) {
            double s = 0.0;
            for (bint k = 0; k < n; k++) s += A[i * am + k * an] * B[k * bn + j * bp];
            C[i * om + j * op] = s;
        }
}

/* perturbation.FirstOrderSolution.irf: out[t] = y, y = G @ y (out: periods x n, C order; y0 = H @ shock) */
void pydyn_irf(int n_, int periods, const double *G, int64_t g0, int64_t g1, const double *y0, double *out)
{
    bint n = n_;
    if (periods > 0) memcpy(out, y0, sizeof(double) * (size_t)n);
    for (bint t = 1; t < periods; t++) np_matmul(n, n, 1, G, g0, g1, out + (t - 1) * n, 1, 0, out + t * n);
}

/* the same for the other files */
void pydyn_c_matmul(bint m, bint n, bint p, const double *A, bint am, bint an, const double *B, bint bn, bint bp, double *C)
{
    np_matmul(m, n, p, A, am, an, B, bn, bp, C);
}

/* Shorthands for C-contiguous operands: */
#define MM(m, n, p, A, B, C) np_matmul(m, n, p, A, n, 1, B, p, 1, C)       /* A @ B */
#define MMT(m, n, p, A, B, C) np_matmul(m, n, p, A, n, 1, B, 1, n, C)      /* A @ B.T, B stored p x n */
#define MTM(m, n, p, A, B, C) np_matmul(m, n, p, A, 1, m, B, p, 1, C)      /* A.T @ B, A stored n x m */
#define MV(m, n, A, x, C) np_matmul(m, n, 1, A, n, 1, x, 1, 0, C)          /* A @ x */
#define MTV(m, n, A, x, C) np_matmul(m, n, 1, A, 1, m, x, 1, 0, C)         /* A.T @ x, A stored n x m */
#define VM(n, p, x, B, C) np_matmul(1, n, p, x, 0, 1, B, p, 1, C)          /* x @ B */

/* numpy.linalg.inv: gesv of the column-major copy against the identity. 0 if singular. work: 2 k^2 */
static int np_inv(bint k, const double *F, double *iF, double *work, bint *piv)
{
    double *a = work, *b = work + k * k;
    for (bint i = 0; i < k; i++)
        for (bint j = 0; j < k; j++) { a[j * k + i] = F[i * k + j]; b[j * k + i] = (i == j) ? 1.0 : 0.0; }
    bint n = k, nrhs = k, lda = k, ldb = k, info = 0;
    f_gesv(&n, &nrhs, a, &lda, piv, b, &ldb, &info);
    if (info != 0) return 0;
    for (bint i = 0; i < k; i++) for (bint j = 0; j < k; j++) iF[i * k + j] = b[j * k + i];
    return 1;
}

/* numpy.linalg.det. work: k^2 */
static double np_det(bint k, const double *F, double *work, bint *piv)
{
    for (bint i = 0; i < k; i++) for (bint j = 0; j < k; j++) work[j * k + i] = F[i * k + j];
    bint n = k, lda = k, info = 0;
    f_getrf(&n, &n, work, &lda, piv, &info);
    if (info > 0) return 0.0;
    double sign = 1.0, logdet = 0.0;
    for (bint i = 0; i < k; i++) if (piv[i] != i + 1) sign = -sign;
    for (bint i = 0; i < k; i++) {
        double d = work[i * k + i];
        if (d < 0) { sign = -sign; d = -d; }
        logdet += log(d);
    }
    return sign * exp(logdet);
}

/* np.abs(A).sum(axis=0).max() (also numpy.linalg.norm(A, 1)) */
static double norm1(bint k, const double *A)
{
    double r = 0.0;
    for (bint j = 0; j < k; j++) {
        double s = fabs(A[j]);
        for (bint i = 1; i < k; i++) s += fabs(A[i * k + j]);
        if (isnan(s)) return s;
        if (j == 0 || s > r) r = s;
    }
    return r;
}

static int all_finite(bint len, const double *x)
{
    for (bint i = 0; i < len; i++) if (!isfinite(x[i])) return 0;
    return 1;
}

static void sym_tril(bint n, double *P)                  /* P = np.tril(P) + np.tril(P, -1).T */
{
    for (bint i = 0; i < n; i++)
        for (bint j = 0; j < n; j++) P[i * n + j] = (j > i) ? 0.0 + P[j * n + i] : P[i * n + j] + 0.0;
}

/* kalman.py _forecast_error_inverse without rescale: 1 = (det, iF) set; 3 = the correlation-matrix
 * branch is needed (the caller reruns in Python). k = 1: 1/f; k >= 2: rcond, det and inv of Octave
 * (octave_la.c, the three functions applied to one variable F: shared matrix type). F is row-major. */
int pydyn_ola_inv_det_rcond(int n, const double *F, int want_inv, int shared_type, double *rc_out, double *det_out, double *iF);

static int forecast_error_inverse(bint k, const double *F, double tol, double *det, double *iF, double *work,
                                  bint *piv)
{
    (void)work; (void)piv;
    if (k == 1) {
        double f = F[0];
        if (f != 0 && isfinite(f)) { *det = f; iF[0] = 1.0 / f; return 1; }
    } else if (k <= 32 && all_finite(k * k, F)) {
        double Fc[32 * 32], X[32 * 32], rc, dt;
        for (bint i = 0; i < k; i++) for (bint j = 0; j < k; j++) Fc[i + j * k] = F[i * k + j];
        if (pydyn_ola_inv_det_rcond((int)k, Fc, 1, 1, &rc, &dt, X) && rc >= tol) {
            *det = dt;
            for (bint i = 0; i < k; i++) for (bint j = 0; j < k; j++) iF[i * k + j] = X[i + j * k];
            return 1;
        }
    }
    return 3;
}

int pydyn_forecast_error_inverse(bint k, const double *F, double tol, double *det, double *iF)       /* for analytic_derivation.c */
{
    return forecast_error_inverse(k, F, tol, det, iF, NULL, NULL);
}

/* Kalman filter recursion (kalman.py kalman_filter without rescale, constant QQ).
 *   Y: pp x smpl; a0: n; P0: n x n (copied); T, QQ: n x n; H: pp x pp; z: pp state indices;
 *   obs: smpl x pp (1 if observed) or NULL; no_more_missing as in Python.
 * Per period: det (the determinant whose log enters the likelihood), q (v @ iF @ v), kk (number of
 * observed series, 0 if none). *t_steady: the period at which the filter switched to the steady-state
 * gain; q is then filled for the remaining periods.
 * zorder: the covariance update K(:, zt) * P(zt, :) sums over the observed states in increasing order (kalman_filter.m with Zflag
 * in Octave mode: K*Z*P), not in the order of the observations.
 * QQpath: (smpl+1) x n x n covariance path (heteroskedastic_filter) or NULL; steady_from: first period at which the
 * switch to the steady-state gain may happen (0 with a constant QQ; smpl to never switch).
 * Returns 0, 2 (singular until the end of the sample) or 3 (needs the Python code: *t_steady is then the period, kk its number of
 * observed series and Fout (pp x pp) its forecast-error variance, kk x kk). */
int pydyn_kalman_filter(int pp, int smpl, int n, const double *Y, const double *a0, const double *P0,
                        const double *T, const double *QQ0, const double *H, const int64_t *z,
                        const unsigned char *obs, int no_more_missing, double kalman_tol, double riccati_tol,
                        double *det, double *q, int64_t *kk, int *t_steady, const double *QQpath, int steady_from,
                        int zorder, double *Fout)
{
    bint N = n, nn = N * N, pq = pp > 0 ? pp : 1;
    double *buf = (double *)malloc(sizeof(double) * (5 * pq * pq + 4 * N * pq + 4 * nn + 3 * N + 3 * pq + 4));
    double *a = buf, *P = a + N, *F = P + nn, *iF = F + pq * pq, *work = iF + pq * pq;  /* work: 3 pq^2 */
    double *K = work + 3 * pq * pq, *oldK = K + N * pq, *Pzc = oldK + N * pq, *Pzr = Pzc + N * pq;
    double *W = Pzr + N * pq, *M = W + nn, *v = M + nn, *w = v + pq, *t1 = w + pq, *t2 = t1 + N;
    bint *piv = (bint *)malloc(sizeof(bint) * pq);
    int64_t *di = (int64_t *)malloc(sizeof(int64_t) * 3 * pq), *zt = di + pq, *so = zt + pq;
    double *Kz = zorder ? (double *)malloc(sizeof(double) * (size_t)(2 * N * pq)) : NULL;
    int notsteady = 1, F_singular = 1, t = 0, status = 0, first_check = 1;
    bint k = pp;
    (void)t2;
    memcpy(a, a0, sizeof(double) * N);
    memcpy(P, P0, sizeof(double) * nn);
    for (int s = 0; s < smpl; s++) { det[s] = 0.0; q[s] = 0.0; kk[s] = 0; }
    for (bint i = 0; i < pp; i++) { di[i] = i; zt[i] = z[i]; }
    if (obs) sym_tril(N, P);
    *t_steady = smpl;

    while (notsteady && t < smpl) {
        /* heteroskedastic_filter: period t uses QQpath[t + 1] ((smpl + 1) x n x n) */
        const double *QQ = QQpath ? QQpath + (size_t)(t + 1) * nn : QQ0;
        if (obs) {
            k = 0;
            for (bint i = 0; i < pp; i++) if (obs[(bint)t * pp + i]) { di[k] = i; zt[k] = z[i]; k++; }
            if (k == 0) {                              /* a = T @ a ; P = T @ P @ Tt + QQ */
                MV(N, N, T, a, t1); memcpy(a, t1, sizeof(double) * N);
                MM(N, N, N, T, P, M);
                MMT(N, N, N, M, T, W);
                for (bint i = 0; i < nn; i++) P[i] = W[i] + QQ[i];
                t++;
                continue;
            }
        }
        for (bint i = 0; i < k; i++) v[i] = Y[di[i] * smpl + t] - a[zt[i]];
        for (bint i = 0; i < k; i++)
            for (bint j = 0; j < k; j++) F[i * k + j] = P[zt[i] * N + zt[j]] + H[di[i] * pp + di[j]];
        if (forecast_error_inverse(k, F, kalman_tol, &det[t], iF, work, piv) != 1) {
            memcpy(Fout, F, sizeof(double) * k * k);
            kk[t] = k; *t_steady = t; status = 3;
            goto done;
        }
        F_singular = 0;
        VM(k, k, v, iF, w);                            /* v @ iF @ v */
        q[t] = np_dot(k, w, 1, v, 1);
        kk[t] = k;
        for (bint i = 0; i < N; i++) for (bint j = 0; j < k; j++) Pzc[i * k + j] = P[i * N + zt[j]];   /* P[:, zt] */
        for (bint i = 0; i < k; i++) memcpy(Pzr + i * N, P + zt[i] * N, sizeof(double) * N);           /* P[zt, :] */
        MM(N, k, k, Pzc, iF, K);                       /* K = P[:, zt] @ iF */
        if (zorder) {
            for (bint i = 0; i < k; i++) {             /* so = argsort(zt), stable */
                bint j = i;
                for (; j > 0 && zt[so[j - 1]] > zt[i]; j--) so[j] = so[j - 1];
                so[j] = i;
            }
            double *Ps = Kz + N * pq;
            for (bint i = 0; i < N; i++) for (bint j = 0; j < k; j++) Kz[i * k + j] = K[i * k + so[j]];
            for (bint j = 0; j < k; j++) memcpy(Ps + j * N, P + zt[so[j]] * N, sizeof(double) * N);
            MM(N, k, N, Kz, Ps, W);
        } else
        MM(N, k, N, K, Pzr, W);                        /* P = T @ (P - K @ P[zt, :]) @ Tt + QQ */
        for (bint i = 0; i < nn; i++) W[i] = P[i] - W[i];
        MM(N, N, N, T, W, M);
        MMT(N, N, N, M, T, W);
        for (bint i = 0; i < nn; i++) P[i] = W[i] + QQ[i];
        MV(N, k, K, v, t1);                            /* a = T @ (a + K @ v) */
        for (bint i = 0; i < N; i++) t1[i] = a[i] + t1[i];
        MV(N, N, T, t1, a);
        if ((!obs || t >= no_more_missing) && t >= steady_from) {   /* notsteady = max |K - oldK| > riccati_tol */
            double mx = -INFINITY; int anynan = 0;
            for (bint i = 0; i < N * k; i++) {
                double d = first_check ? fabs(K[i] - INFINITY) : fabs(K[i] - oldK[i]);
                if (isnan(d)) anynan = 1; else if (d > mx) mx = d;
            }
            notsteady = !anynan && mx > riccati_tol;
            memcpy(oldK, K, sizeof(double) * N * k);
            first_check = 0;
        }
        t++;
    }
    if (F_singular) { status = 2; goto done; }
    *t_steady = t;
    for (int s = t; s < smpl; s++) {                   /* steady-state filter */
        for (bint i = 0; i < pp; i++) v[i] = Y[i * smpl + s] - a[z[i]];
        VM(pp, pp, v, iF, w);
        q[s] = np_dot(pp, w, 1, v, 1);
        MV(N, pp, K, v, t1);
        for (bint i = 0; i < N; i++) t1[i] = a[i] + t1[i];
        MV(N, N, T, t1, a);
    }
done:
    free(buf); free(piv); free(di); free(Kz);
    return status;
}

/* The densities and minus the log likelihood from the output of pydyn_kalman_filter (status 0), as kalman.py kalman_filter adds them up:
 * lik per period, *LIK their sum from period start, left to right.  1 when a determinant is not positive (the Python code goes on). */
int pydyn_kalman_lik(int pp, int smpl, int ts, int start, const double *det, const double *q, const int64_t *kk, double log2pi,
                     double *lik, double *LIK)
{
    for (int t = 0; t < ts; t++) {
        lik[t] = 0.0;
        if (!kk[t]) continue;
        if (!(det[t] > 0)) return 1;
        lik[t] = (log(det[t]) + q[t] + (double)kk[t] * log2pi) * 0.5;
    }
    if (ts < smpl) {
        if (ts < 1 || !(det[ts - 1] > 0)) return 1;
        const double ld = log(det[ts - 1]), c = (double)pp * log2pi;
        for (int t = ts; t < smpl; t++) lik[t] = 0.5 * (q[t] + ld + c);
    }
    double s = start < smpl ? lik[start] : 0.0;
    for (int t = start + 1; t < smpl; t++) s += lik[t];
    *LIK = s;
    return 0;
}

int pydyn_ola_idr(int n, const double *F, int want_inv, int shared_type, double *rc, double *det, double *iF);

/* May the compiled rcond and inv replace reflapack.rcond and reflapack.inv for this matrix?  Finite, non-zero 1 x 1, and not a lower
 * triangular matrix (reflapack.rcond uses dtrcon there, octave_la the LU route). */
static int oct_order(bint k, const double *F)
{
    if (!all_finite(k * k, F)) return 0;
    if (k == 1) return F[0] != 0;
    if (k > 32) return 0;
    int lower = 1, upper = 1;
    for (bint i = 0; i < k; i++) for (bint j = i + 1; j < k; j++) {
        lower = lower && F[i * k + j] == 0;
        upper = upper && F[j * k + i] == 0;
    }
    return !lower || upper;
}

/* ---------------------------------------------------------------------------------------------
 * Stationary phase of smoother.py _smoother_multivariate (missing_DiffuseKalmanSmootherH1_Z.m), constant Q.
 * Time-first stacked arrays, as in Python: a (smpl+1 x mm), P (smpl+1 x mm x mm), atilde (smpl x mm),
 * v (smpl x pp), iF (smpl x pp x pp), L (smpl x mm x mm), aK (nk x mm x smpl+nk),
 * PK (nk x mm x mm x smpl+nk, if want_PK). Y and obs are smpl x pp.
 * In Octave mode (pydyn_set_ref_matmul) this is smoother.py _smoother_stationary_exact: the products are Octave's, and so are rcond
 * and inv of F ./ (sig*sig') (octave_la.c, applied to two temporaries).
 * Returns 0, 422 when the forecast-error variance is singular (*t_fail: the period), or (Octave mode only) 3 when the Python code has
 * to run (non-finite values, more than 32 observables, a triangular matrix Octave treats apart). */
int pydyn_smoother_fwd(int mm_, int pp_, int smpl, int d, int nk, int want_PK, const double *T, const double *Z,
                       const double *QQ, const double *H, const double *Y, const unsigned char *obs, double kalman_tol,
                       double *a, double *P, double *atilde, double *v, double *iF, double *L, double *aK, double *PK,
                       int *t_fail)
{
    bint mm = mm_, pp = pp_, nn = mm * mm, pq = pp > 0 ? pp : 1, S = smpl + nk;
    double *buf = (double *)malloc(sizeof(double) * (8 * pq * pq + 6 * mm * pq + 4 * nn + 2 * mm + 3 * pq + 4));
    double *F = buf, *Fs = F + pq * pq, *ss = Fs + pq * pq, *iFs = ss + pq * pq, *iFt = iFs + pq * pq;
    double *work = iFt + pq * pq;                                       /* 3 pq^2 */
    double *ZZ = work + 3 * pq * pq, *X = ZZ + mm * pq, *Y1 = X + mm * pq, *PZI = Y1 + mm * pq;
    double *Y2 = PZI + mm * pq, *M = Y2 + mm * pq, *W = M + nn, *Pfb = W + nn, *Y3 = Pfb + nn;
    double *tm = Y3 + nn, *tk = tm + mm, *vt = tk + pq, *sig = vt + pq;
    (void)work;
    bint *piv = (bint *)malloc(sizeof(bint) * pq);
    int64_t *di = (int64_t *)malloc(sizeof(int64_t) * pq);
    int status = 0;
    for (int t = d; t < smpl; t++) {
        double *Pt = P + t * nn, *Pn = P + (bint)(t + 1) * nn, *Lt = L + t * nn;
        double *at = a + (bint)t * mm, *an = a + (bint)(t + 1) * mm, *att = atilde + (bint)t * mm;
        sym_tril(mm, Pt);
        bint k = 0;
        for (bint i = 0; i < pp; i++) if (obs[(bint)t * pp + i]) di[k++] = i;
        if (k == 0) {
            memcpy(att, at, sizeof(double) * mm);
            memcpy(Lt, T, sizeof(double) * nn);
            MM(mm, mm, mm, T, Pt, M);
            MMT(mm, mm, mm, M, T, W);
            for (bint i = 0; i < nn; i++) Pn[i] = W[i] + QQ[i];
        } else {
            for (bint r = 0; r < k; r++) memcpy(ZZ + r * mm, Z + di[r] * mm, sizeof(double) * mm);
            MV(k, mm, ZZ, at, tk);                                       /* vt = Y[di, t] - ZZ @ a[t] */
            for (bint r = 0; r < k; r++) { vt[r] = Y[(bint)t * pp + di[r]] - tk[r]; v[(bint)t * pp + di[r]] = vt[r]; }
            MM(k, mm, mm, ZZ, Pt, X);                                    /* F = ZZ @ P[t] @ ZZ.T + H[di, di] */
            MMT(k, mm, k, X, ZZ, F);
            for (bint r = 0; r < k; r++) for (bint c = 0; c < k; c++) F[r * k + c] = F[r * k + c] + H[di[r] * pp + di[c]];
            for (bint r = 0; r < k; r++) if (F[r * k + r] < kalman_tol) { status = 422; *t_fail = t; goto done; }
            for (bint r = 0; r < k; r++) sig[r] = sqrt(F[r * k + r]);
            for (bint r = 0; r < k; r++) for (bint c = 0; c < k; c++) ss[r * k + c] = sig[r] * sig[c];
            for (bint i = 0; i < k * k; i++) Fs[i] = F[i] / ss[i];
            /* smoother.py _rcond(F / ss) */
            double rc = 0.0;
            if (ref_mm) {
                double dt = 0.0;
                if (!oct_order(k, Fs)) { status = 3; goto done; }
                if (k == 1) { rc = 1.0; iFs[0] = 1.0 / Fs[0]; }
                else {
                    int r = pydyn_ola_idr((int)k, Fs, 1, 0, &rc, &dt, iFs);
                    if (r == 0) { status = 3; goto done; }
                }
                if (rc < kalman_tol) { status = 422; *t_fail = t; goto done; }
                for (bint i = 0; i < k * k; i++) iFt[i] = iFs[i] / ss[i];
                goto have_inverse;
            }
            if (all_finite(k * k, Fs)) {
                double n1 = norm1(k, Fs);
                if (n1 != 0.0 && np_inv(k, Fs, iFs, work, piv) && all_finite(k * k, iFs))
                    rc = 1.0 / (n1 * norm1(k, iFs));
            }
            if (rc < kalman_tol || isnan(rc)) { status = 422; *t_fail = t; goto done; }
            np_inv(k, Fs, iFt, work, piv);                               /* iFt = inv(F / ss) / ss */
            for (bint i = 0; i < k * k; i++) iFt[i] = iFt[i] / ss[i];
have_inverse:
            for (bint r = 0; r < k; r++) for (bint c = 0; c < k; c++) iF[(bint)t * pp * pp + di[r] * pp + di[c]] = iFt[r * k + c];
            MMT(mm, mm, k, Pt, ZZ, Y1);                                  /* PZI = P[t] @ ZZ.T @ iFt */
            MM(mm, k, k, Y1, iFt, PZI);
            MV(mm, k, PZI, vt, tm);                                      /* atilde[t] = a[t] + PZI @ vt */
            for (bint i = 0; i < mm; i++) att[i] = at[i] + tm[i];
            MM(mm, mm, k, T, PZI, Y2);                                   /* L[t] = T - T @ PZI @ ZZ */
            MM(mm, k, mm, Y2, ZZ, Y3);
            for (bint i = 0; i < nn; i++) Lt[i] = T[i] - Y3[i];
            MM(mm, mm, mm, T, Pt, M);                                    /* P[t+1] = T @ P[t] @ L[t].T + QQ */
            MMT(mm, mm, mm, M, Lt, W);
            for (bint i = 0; i < nn; i++) Pn[i] = W[i] + QQ[i];
        }
        MV(mm, mm, T, att, an);                                          /* a[t+1] = T @ atilde[t] */
        for (bint i = 0; i < mm; i++) aK[i * S + t + 1] = an[i];         /* aK[0, :, t+1] = a[t+1] */
        const double *Pf = Pn;
        for (int j = 0; j < nk; j++) {
            if (want_PK) {
                if (j > 0) {                                             /* Pf = T @ Pf @ Tt + QQ */
                    MM(mm, mm, mm, T, Pf, M);
                    MMT(mm, mm, mm, M, T, W);
                    for (bint i = 0; i < nn; i++) Pfb[i] = W[i] + QQ[i];
                    Pf = Pfb;
                }
                for (bint i = 0; i < nn; i++) PK[((bint)j * nn + i) * S + t + 1 + j] = Pf[i];
            }
            if (j > 0) {                                                 /* aK[j, :, t+1+j] = T @ aK[j-1, :, t+j] */
                np_matmul(mm, mm, 1, T, mm, 1, aK + (bint)(j - 1) * mm * S + t + j, S, 0, tm);
                for (bint i = 0; i < mm; i++) aK[((bint)j * mm + i) * S + t + 1 + j] = tm[i];
            }
        }
    }
done:
    free(buf); free(piv); free(di);
    return status;
}

/* Backward pass of _smoother_multivariate for t = smpl-1 .. d (r[smpl], N[smpl] given): r, N (if want_V),
 * alphahat, etahat (QRt: ne x mm) and V (if want_V). */
void pydyn_smoother_bwd(int mm_, int pp_, int ne_, int smpl, int d, int want_V, const double *Z,
                        const unsigned char *obs, const double *iF, const double *v, const double *L, const double *a,
                        const double *P, const double *QRt, double *r, double *N, double *alphahat, double *etahat,
                        double *V)
{
    bint mm = mm_, pp = pp_, ne = ne_, nn = mm * mm, pq = pp > 0 ? pp : 1;
    double *buf = (double *)malloc(sizeof(double) * (pq * pq + 2 * mm * pq + 3 * nn + 3 * mm + pq + 4));
    double *iFt = buf, *ZZ = iFt + pq * pq, *X1 = ZZ + mm * pq, *Z1 = X1 + mm * pq;
    double *X = Z1 + nn, *Z2 = X + nn, *y1 = Z2 + nn, *y2 = y1 + mm, *y3 = y2 + mm, *vd = y3 + mm;
    int64_t *di = (int64_t *)malloc(sizeof(int64_t) * pq);
    for (int t = smpl - 1; t >= d; t--) {
        const double *Lt = L + t * nn, *Pt = P + t * nn, *at = a + (bint)t * mm;
        const double *rn = r + (bint)(t + 1) * mm;
        double *rt = r + (bint)t * mm;
        double *Nt = want_V ? N + t * nn : NULL;
        const double *Nn = want_V ? N + (bint)(t + 1) * nn : NULL;
        bint k = 0;
        for (bint i = 0; i < pp; i++) if (obs[(bint)t * pp + i]) di[k++] = i;
        if (k == 0) {
            MTV(mm, mm, Lt, rn, y2);                                    /* r[t] = L[t].T @ r[t+1] */
            memcpy(rt, y2, sizeof(double) * mm);
            if (want_V) {                                               /* N[t] = L[t].T @ N[t+1] @ L[t] */
                MTM(mm, mm, mm, Lt, Nn, X);
                MM(mm, mm, mm, X, Lt, Z2);
                memcpy(Nt, Z2, sizeof(double) * nn);
            }
        } else {
            for (bint i = 0; i < k; i++) memcpy(ZZ + i * mm, Z + di[i] * mm, sizeof(double) * mm);
            for (bint i = 0; i < k; i++) {
                vd[i] = v[(bint)t * pp + di[i]];
                for (bint j = 0; j < k; j++) iFt[i * k + j] = iF[(bint)t * pp * pp + di[i] * pp + di[j]];
            }
            MTM(mm, k, k, ZZ, iFt, X1);                                 /* r[t] = ZZ.T @ iFt @ v + L.T @ r[t+1] */
            MV(mm, k, X1, vd, y1);
            MTV(mm, mm, Lt, rn, y2);
            for (bint i = 0; i < mm; i++) rt[i] = y1[i] + y2[i];
            if (want_V) {                                               /* N[t] = ZZ.T @ iFt @ ZZ + L.T @ N[t+1] @ L */
                MM(mm, k, mm, X1, ZZ, Z1);
                MTM(mm, mm, mm, Lt, Nn, X);
                MM(mm, mm, mm, X, Lt, Z2);
                for (bint i = 0; i < nn; i++) Nt[i] = Z1[i] + Z2[i];
            }
        }
        MV(mm, mm, Pt, rt, y3);                                         /* alphahat[t] = a[t] + P[t] @ r[t] */
        for (bint i = 0; i < mm; i++) alphahat[(bint)t * mm + i] = at[i] + y3[i];
        MV(ne, mm, QRt, rt, etahat + (bint)t * ne);                     /* etahat[t] = QRt @ r[t] */
        if (want_V) {                                                   /* V[t] = P[t] - P[t] @ N[t] @ P[t] */
            MM(mm, mm, mm, Pt, Nt, X);
            MM(mm, mm, mm, X, Pt, Z2);
            for (bint i = 0; i < nn; i++) V[t * nn + i] = Pt[i] - Z2[i];
        }
    }
    free(buf); free(di);
}

/* ---------------------------------------------------------------------------------------------
 * Simulation from perturbation rules (simulate.py simulate_batch), orders 1 and 2, R paths at once. The rule matrices
 * are passed as the views numpy multiplies by (ghx.T etc.: pointer and strides in elements, any layout), so every
 * product is numpy's. Order 1:
 *   out[:, t, ov] = ys[ov] + (x @ ghx.T + shocks[:, t] @ ghu.T);  x = out[:, t, sv] - ys[sv]
 * Order 2 (cst = ys[ov] + 0.5 * ghs2):
 *   quad = 0.5 * (kr(xq, xq) @ ghxx.T) + 0.5 * (kr(u, u) @ ghuu.T) + kr(xq, u) @ ghxu.T   (xq = x1 if pruning else x)
 *   out[:, t, ov] = cst + x @ ghx.T + u @ ghu.T + quad;  pruning: x1 = (x1 @ ghx.T + u @ ghu.T)[:, ipred]
 * shocks: R x T x ne (C-contiguous); x0: R x nx; out: R x T x n. */
typedef struct { const double *p; bint s0, s1; } view;

static void kr(bint R, bint na, const double *a, bint sa, bint nb, const double *b, bint sb, double *out)
{   /* row-wise Kronecker product: out[r, i*nb + j] = a[r, i] * b[r, j] */
    for (bint r = 0; r < R; r++)
        for (bint i = 0; i < na; i++)
            for (bint j = 0; j < nb; j++) out[(r * na + i) * nb + j] = a[r * sa + i] * b[r * sb + j];
}

void pydyn_simulate(int order, int pruning, int R_, int T_, int n_, int nx_, int ne_, const double *ys_ov,
                    const double *ys_sv, const double *cst, const int64_t *ov, const int64_t *sv, const int64_t *ipred,
                    const double *gx, int64_t gx0, int64_t gx1, const double *gu, int64_t gu0, int64_t gu1,
                    const double *gxx, int64_t gxx0, int64_t gxx1, const double *guu, int64_t guu0, int64_t guu1,
                    const double *gxu, int64_t gxu0, int64_t gxu1, const double *shocks, const double *x0, double *out)
{
    bint R = R_, T = T_, n = n_, nx = nx_, ne = ne_;
    bint big = R * (nx * nx + ne * ne + nx * ne + 1);
    double *buf = (double *)malloc(sizeof(double) * (2 * R * nx + 7 * R * n + big + 1));
    double *x = buf, *x1 = x + R * nx, *X = x1 + R * nx, *U = X + R * n, *Q1 = U + R * n, *Q2 = Q1 + R * n;
    double *Q3 = Q2 + R * n, *X1 = Q3 + R * n, *S = X1 + R * n, *K = S + R * n;
    memcpy(x, x0, sizeof(double) * R * nx);
    memcpy(x1, x0, sizeof(double) * R * nx);
    for (bint t = 0; t < T; t++) {
        const double *u = shocks + t * ne;                     /* rows: stride T*ne */
        bint su = T * ne;
        np_matmul(R, nx, n, x, nx, 1, gx, gx0, gx1, X);
        np_matmul(R, ne, n, u, su, 1, gu, gu0, gu1, U);
        if (order == 1) {
            for (bint i = 0; i < R * n; i++) S[i] = X[i] + U[i];
            for (bint r = 0; r < R; r++) {
                double *o = out + (r * T + t) * n;
                for (bint j = 0; j < n; j++) o[ov[j]] = ys_ov[j] + S[r * n + j];
            }
        } else {
            const double *xq = pruning ? x1 : x;
            kr(R, nx, xq, nx, nx, xq, nx, K);
            np_matmul(R, nx * nx, n, K, nx * nx, 1, gxx, gxx0, gxx1, Q1);
            kr(R, ne, u, su, ne, u, su, K);
            np_matmul(R, ne * ne, n, K, ne * ne, 1, guu, guu0, guu1, Q2);
            kr(R, nx, xq, nx, ne, u, su, K);
            np_matmul(R, nx * ne, n, K, nx * ne, 1, gxu, gxu0, gxu1, Q3);
            for (bint r = 0; r < R; r++) {
                double *o = out + (r * T + t) * n;
                for (bint j = 0; j < n; j++) {
                    bint i = r * n + j;
                    double quad = (0.5 * Q1[i] + 0.5 * Q2[i]) + Q3[i];
                    o[ov[j]] = ((cst[j] + X[i]) + U[i]) + quad;
                }
            }
            if (pruning) {
                np_matmul(R, nx, n, x1, nx, 1, gx, gx0, gx1, X1);
                for (bint r = 0; r < R; r++)
                    for (bint i = 0; i < nx; i++) x1[r * nx + i] = X1[r * n + ipred[i]] + U[r * n + ipred[i]];
            }
        }
        for (bint r = 0; r < R; r++) {
            const double *o = out + (r * T + t) * n;
            for (bint i = 0; i < nx; i++) x[r * nx + i] = o[sv[i]] - ys_sv[i];
        }
    }
    free(buf);
}

/* moments.py baxter_king_filter: out[t - K] = w @ y[t - K:t + K + 1] for t = K .. T-K-1; y: T x nv,
 * w: 2K+1, out: (T - 2K) x nv. */
void pydyn_bk_filter(int T_, int nv_, int K_, const double *w, const double *y, double *out)
{
    bint T = T_, nv = nv_, K = K_, L = 2 * K + 1;
    for (bint t = K; t < T - K; t++)
        np_matmul(1, L, nv, w, 0, 1, y + (t - K) * nv, nv, 1, out + (t - K) * nv);
}

/* moments.py hp_filter in Octave mode: trend = D \ y (sample_hp_filter.m).  Octave takes the sparse matrix as banded and symmetric positive
 * definite: DPBTRF('L') with two subdiagonals (unblocked: DPBTF2) and DPBTRS.  d: the lower band of D, d[3*j + k] = D(j+k, j), overwritten;
 * y: T x n, C order, overwritten with the trend.  Returns 0, or 1 when a pivot is not positive. */
int pydyn_hp_ref(int T_, int n_, double *d, double *y)
{
    bint T = T_, n = n_;
    for (bint j = 0; j < T; j++) {
        double a = d[3 * j];
        if (!(a > 0.0)) return 1;
        a = sqrt(a);
        d[3 * j] = a;
        bint kn = T - 1 - j < 2 ? T - 1 - j : 2;
        double r = 1.0 / a;
        for (bint k = 1; k <= kn; k++) d[3 * j + k] = r * d[3 * j + k];
        for (bint c = 1; c <= kn; c++) {                    /* DSYR, lower */
            double x = d[3 * j + c];
            if (x == 0.0) continue;
            double t = -1.0 * x;
            for (bint i = c; i <= kn; i++) d[3 * (j + c) + i - c] = d[3 * (j + c) + i - c] + d[3 * j + i] * t;
        }
    }
    for (bint c = 0; c < n; c++) {
        double *x = y + c;
        for (bint j = 0; j < T; j++) {                      /* DTBSV, lower */
            if (x[j * n] == 0.0) continue;
            double t = x[j * n] = x[j * n] / d[3 * j];
            for (bint i = 1; i <= 2 && j + i < T; i++) x[(j + i) * n] = x[(j + i) * n] - t * d[3 * j + i];
        }
        for (bint j = T - 1; j >= 0; j--) {                 /* DTBSV, lower, transposed */
            double t = x[j * n];
            for (bint i = T - 1 - j < 2 ? T - 1 - j : 2; i >= 1; i--) t = t - d[3 * j + i] * x[(j + i) * n];
            x[j * n] = t / d[3 * j];
        }
    }
    return 0;
}

/* moments.py one_sided_hp_filter: the state recursions with the gains K (T x 2).  y: T x n, C order;
 * trend: T x n. */
void pydyn_hp1_filter(int T_, int n_, const double *K, const double *y, double *trend)
{
    bint T = T_, n = n_;
    for (bint c = 0; c < n; c++) {
        double a = 2 * y[c] - y[n + c], b = 3 * y[c] - 2 * y[n + c];
        for (bint t = 0; t < T; t++) {
            double e = y[t * n + c] - a, u = 2 * a + -1 * b, v = a;
            a = u + K[2 * t] * e;
            b = v + K[2 * t + 1] * e;
            trend[t * n + c] = b;
        }
    }
}

/* estimation.py _conditional_minus_loglik (dsge_conditional_likelihood_1.m), the loop over periods:
 *   eps = Ytild[:, t] - Ttild @ S;  S = T @ S + R @ eps;  if t >= pre: u = iQc @ eps; llik[t] = cst - 0.5 * (u @ u)
 * Ytild: pp x smpl; Ttild: pp x n; T: n x n; R: n x pp; Lq: rr x rr C-contiguous with iQc = Lq.T (rr = pp);
 * llik: smpl (written for t >= pre, left as given otherwise). */
void pydyn_conditional_lik(int pp_, int n_, int smpl_, int pre, const double *Ytild, const double *Ttild,
                           const double *T, const double *R, const double *Lq, double cst, double *llik)
{
    bint pp = pp_, n = n_, smpl = smpl_;
    double *buf = (double *)malloc(sizeof(double) * (3 * n + 3 * pp + 2));
    double *S = buf, *tS = S + n, *Re = tS + n, *tp = Re + n, *eps = tp + pp, *u = eps + pp;
    for (bint i = 0; i < n; i++) S[i] = 0.0;
    for (bint t = 0; t < smpl; t++) {
        MV(pp, n, Ttild, S, tp);
        for (bint i = 0; i < pp; i++) eps[i] = Ytild[i * smpl + t] - tp[i];
        MV(n, n, T, S, tS);
        MV(n, pp, R, eps, Re);
        for (bint i = 0; i < n; i++) S[i] = tS[i] + Re[i];
        if (t >= pre) {
            MTV(pp, pp, Lq, eps, u);
            llik[t] = cst - 0.5 * np_dot(pp, u, 1, u, 1);
        }
    }
    free(buf);
}

/* For the tests: numpy's A @ B through np_matmul (strides in elements). */
void pydyn_test_matmul(int64_t m, int64_t n, int64_t p, const double *A, int64_t am, int64_t an, const double *B,
                       int64_t bn, int64_t bp, double *C)
{
    np_matmul(m, n, p, A, am, an, B, bn, bp, C);
}

/* ---------------------------------------------------------------------------------------------
 * Dynare's local_state_space_iteration_2 MEX (mex/sources/local_state_space_iterations/local_state_space_iteration_2.cc,
 * Copyright (C) 2010-2025 Dynare Team, GPL-3.0-or-later), loops of the build without USE_BLAS_AT_FIRST_ORDER, in the same
 * order: y = constant + ghx yhat + ghu eps + 1/2 ghxx (yh1 (x) yh1) + 1/2 ghuu (eps (x) eps) + ghxu (yh1 (x) eps), the
 * quadratic forms over the upper triangle (i <= j) only; with yhat1 (pruning) also y1 = ss + ghx yhat1 + ghu eps
 * (the first q columns of ghx and ghu interleaved, as the MEX does).  All arrays column-major: yhat2, yhat1 n x s,
 * eps q x s, ghx m x n, ghu m x q, ghxx m x n^2, ghuu m x q^2, ghxu m x nq, y2 and y1 m x s.  yhat1 = NULL: no pruning
 * (the quadratic terms use yhat2). */
void pydyn_lssi2(int m, int n, int q, int s, const double *yhat2, const double *yhat1, const double *eps,
                 const double *ghx, const double *ghu, const double *constant, const double *ghxx, const double *ghuu,
                 const double *ghxu, const double *ss, double *y2, double *y1)
{
    int nn = n * (n + 1) / 2, qq = q * (q + 1) / 2;
    int *ii = (int *)malloc(sizeof(int) * 3 * (nn + qq + 2)), *jj = ii + 3 * (nn + 1);
    for (int i = 0, index = 0, jndex = 0; i < n; i++) {
        jndex += i;
        for (int j = i; j < n; j++, index++, jndex++) { ii[3 * index] = i; ii[3 * index + 1] = j; ii[3 * index + 2] = jndex * m; }
    }
    for (int i = 0, index = 0, jndex = 0; i < q; i++) {
        jndex += i;
        for (int j = i; j < q; j++, index++, jndex++) { jj[3 * index] = i; jj[3 * index + 1] = j; jj[3 * index + 2] = jndex * m; }
    }
    const double *yq = yhat1 ? yhat1 : yhat2;
    for (int particle = 0; particle < s; particle++) {
        int p_ = particle * m, p__ = particle * n, p___ = particle * q;
        for (int k = 0; k < m; k++) y2[p_ + k] = constant[k];
        if (yhat1) for (int k = 0; k < m; k++) y1[p_ + k] = ss[k];
        for (int variable = 0; variable < m; variable++) {
            int v_ = variable + p_;
            for (int column = 0, column_ = 0; column < n; column++, column_ += m)
                y2[v_] += ghx[variable + column_] * yhat2[column + p__];
            for (int column = 0, column_ = 0; column < q; column++, column_ += m)
                y2[v_] += ghu[variable + column_] * eps[column + p___];
            for (int i = 0; i < nn; i++) {
                int i1 = p__ + ii[3 * i], i2 = p__ + ii[3 * i + 1];
                if (i1 == i2) y2[v_] += .5 * ghxx[variable + ii[3 * i + 2]] * yq[i1] * yq[i1];
                else y2[v_] += ghxx[variable + ii[3 * i + 2]] * yq[i1] * yq[i2];
            }
            for (int j = 0; j < qq; j++) {
                int j1 = p___ + jj[3 * j], j2 = p___ + jj[3 * j + 1];
                if (j1 == j2) y2[v_] += .5 * ghuu[variable + jj[3 * j + 2]] * eps[j1] * eps[j1];
                else y2[v_] += ghuu[variable + jj[3 * j + 2]] * eps[j1] * eps[j2];
            }
            for (int v = p__, i = 0; v < p__ + n; v++)
                for (int e = p___; e < p___ + q; e++, i += m)
                    y2[v_] += ghxu[variable + i] * eps[e] * yq[v];
            if (yhat1) {
                for (int column = 0, column_ = 0; column < q; column++, column_ += m) {
                    int i1 = variable + column_, i2 = column + p__, i3 = column + p___;
                    y1[v_] += ghx[i1] * yhat1[i2];
                    y1[v_] += ghu[i1] * eps[i3];
                }
                for (int column = q, column_ = q * m; column < n; column++, column_ += m)
                    y1[v_] += ghx[variable + column_] * yhat1[column + p__];
            }
        }
    }
    free(ii);
}

/* ---------------------------------------------------------------------------------------------
 * simult_.m at order 2 (Dynare 7.2; pruned or not) for the state variables only (their rows do not depend on the other
 * variables), with Octave's operators: ghx*yhat and ghu*eps as dgemv (sums from 0 in column order), the three
 * A_times_B_kronecker_C terms as that MEX computes them (one dgemm per element of B, alpha = B(i), beta = 1: for i, for
 * l, D += (B(i)*C(l))*A(:, i*mC + l)), the sum constant + ghx*yhat2 + ghu*eps + abc1 + abc2 + abc3 left to right; then
 * cov of the periods first..last (0-based columns of the path, column 0 = y0): center by mean (column sums in order
 * divided by the count), x'*x (dsyrk: sums from 0 in order) divided by count - 1.  Column-major inputs: ghx ns x ns,
 * ghu ns x q, hghxx ns x ns^2 (already .5*ghxx), hghuu ns x q^2 (.5*ghuu), ghxu ns x ns*q, ex periods x q (the shocks
 * of simult.m), ys/cst/y0 ns.  Output: cov ns x ns (column-major) and the path y (ns x (periods+1)) for the NaN/Inf
 * checks. */
static void akc(int m, int nb, int nc, const double *A, const double *B, const double *C, double *D)
{
    for (int r = 0; r < m; r++) D[r] = 0.0;
    for (int i = 0; i < nb; i++) {
        double alpha = B[i];
        if (alpha == 0.0) continue;                 /* dgemm's quick return (alpha = 0, beta = 1) */
        for (int l = 0; l < nc; l++) {
            double temp = alpha * C[l];
            const double *a = A + (size_t)(i * nc + l) * m;
            for (int r = 0; r < m; r++) D[r] = D[r] + temp * a[r];
        }
    }
}

void pydyn_simult2_cov(int ns, int q, int periods, int pruning, const double *ghx, const double *ghu,
                       const double *hghxx, const double *hghuu, const double *ghxu, const double *cst,
                       const double *ys, const double *y0, const double *ex, int first, int last, double *cov,
                       double *y)
{
    double *y1 = (double *)malloc(sizeof(double) * (7 * (size_t)ns + 2 * (size_t)q + 4));
    double *yh1 = y1 + ns, *yh2 = yh1 + ns, *a1 = yh2 + ns, *a2 = a1 + ns, *a3 = a2 + ns, *t = a3 + ns, *e = t + ns;
    for (int k = 0; k < ns; k++) { y[k] = y0[k]; y1[k] = y0[k]; }
    for (int i = 1; i <= periods; i++) {
        const double *yp = y + (size_t)(i - 1) * ns;
        double *yc = y + (size_t)i * ns;
        for (int k = 0; k < q; k++) e[k] = ex[(i - 1) + (size_t)k * periods];
        for (int k = 0; k < ns; k++) { yh2[k] = yp[k] - ys[k]; yh1[k] = pruning ? y1[k] - ys[k] : yh2[k]; }
        akc(ns, ns, ns, hghxx, yh1, yh1, a1);
        akc(ns, q, q, hghuu, e, e, a2);
        akc(ns, ns, q, ghxu, yh1, e, a3);
        for (int r = 0; r < ns; r++) {
            double gx = 0.0, gu = 0.0;
            for (int c = 0; c < ns; c++) gx = gx + yh2[c] * ghx[r + (size_t)c * ns];
            for (int c = 0; c < q; c++) gu = gu + e[c] * ghu[r + (size_t)c * ns];
            yc[r] = ((((cst[r] + gx) + gu) + a1[r]) + a2[r]) + a3[r];
        }
        if (pruning)
            for (int r = 0; r < ns; r++) {
                double gx = 0.0, gu = 0.0;
                for (int c = 0; c < ns; c++) gx = gx + yh1[c] * ghx[r + (size_t)c * ns];
                for (int c = 0; c < q; c++) gu = gu + e[c] * ghu[r + (size_t)c * ns];
                t[r] = (ys[r] + gx) + gu;
            }
        if (pruning) for (int r = 0; r < ns; r++) y1[r] = t[r];
    }
    /* cov(y(:, first:last)') */
    int cnt = last - first + 1;
    double *mu = (double *)malloc(sizeof(double) * (size_t)ns), *xc = (double *)malloc(sizeof(double) * (size_t)ns * cnt);
    for (int r = 0; r < ns; r++) {
        double s = 0.0;
        for (int c = first; c <= last; c++) s = s + y[r + (size_t)c * ns];
        mu[r] = s / cnt;
        for (int c = first; c <= last; c++) xc[(c - first) + (size_t)r * cnt] = y[r + (size_t)c * ns] - mu[r];
    }
    for (int j = 0; j < ns; j++)
        for (int i = 0; i <= j; i++) {
            double s = 0.0;
            for (int l = 0; l < cnt; l++) s = s + xc[l + (size_t)i * cnt] * xc[l + (size_t)j * cnt];
            cov[i + (size_t)j * ns] = s;
        }
    for (int j = 0; j < ns; j++) for (int i = j + 1; i < ns; i++) cov[i + (size_t)j * ns] = cov[j + (size_t)i * ns];
    for (size_t k = 0; k < (size_t)ns * ns; k++) cov[k] = cov[k] / (cnt - 1);
    free(y1); free(mu); free(xc);
}

/* ---------------------------------------------------------------------------------------------------------------------
 * pydyn.kalman._lyap_backsub on numpy's arithmetic: X = S X S' + B on the trailing block of the quasi-triangular ST (rows and
 * columns nk:), by backward substitution, the Python function statement for statement: every product is np_matmul with the
 * strides of the numpy view it replaces (ST is a view of a Schur factor, so its strides are the caller's), every linear
 * solve is numpy.linalg.solve (dgesv of the column-major copy), the elementwise operations are evaluated in the same order
 * (no fused multiply-add: -ffp-contract=off).  Returns 0, or 1 when a solve is singular (the caller reruns the Python
 * function, which raises numpy's error).  X (n x n, C order, zero on entry) is the result.
 * tests/test_ckernels.py compares it with the Python function bit for bit on random matrices of several layouts.
 * ------------------------------------------------------------------------------------------------------------------ */
#define STE(a, b) ST[(a) * s0 + (b) * s1]
#define BE(a, b) Bm[(a) * bs0 + (b) * bs1]

static int np_solve_vec(bint k, const double *Q, double *rhs, double *work, bint *piv)
{
    double *a = work;                                  /* column-major copy of the C-order Q */
    for (bint i = 0; i < k; i++)
        for (bint j = 0; j < k; j++) a[j * k + i] = Q[i * k + j];
    bint n = k, nrhs = 1, lda = k, ldb = k, info = 0;
    f_gesv(&n, &nrhs, a, &lda, piv, rhs, &ldb, &info);
    return info == 0;
}

int pydyn_lyap_backsub_np(int n_, int nk_, const double *ST, int64_t s0, int64_t s1, const double *Bm, int64_t bs0,
                          int64_t bs1, double *X, int exact_zero, double cthr)
{
    bint n = n_, nk = nk_;
    int status = 0;
    double *buf = (double *)malloc(sizeof(double) * (size_t)(12 * n + 12 * n * n + 16));
    bint *piv = (bint *)malloc(sizeof(bint) * (size_t)(2 * n + 2));
    if (!buf || !piv) { free(buf); free(piv); return 1; }
    double *t1 = buf, *t2 = t1 + n, *t3 = t2 + n, *c = t3 + n, *c1 = c + n, *rhs = c1 + n, *q = rhs + 2 * n;
    double *work = q + 4 * n * n;
    bint i = n - 1;
    bint one_stride = 1;
    (void)one_stride;
    while (i >= nk + 1) {
        double sub = STE(i, i - 1);
        int real_block = exact_zero ? (sub == 0) : (fabs(sub) < cthr);
        bint m = i + 1 - nk, nr = n - i - 1;
        if (real_block) {
            if (i == n - 1) {
                for (bint a = 0; a < m; a++) c[a] = 0.0;
            } else {
                /* ST[r, :] @ (X[:, i+1:] @ ST[i, i+1:]) + ST[i, i] * (ST[r, i+1:] @ X[i+1:, i]) */
                np_matmul(n, nr, 1, X + (i + 1), n, 1, &STE(i, i + 1), s1, 0, t1);
                np_matmul(m, n, 1, &STE(nk, 0), s0, s1, t1, 1, 0, t2);
                np_matmul(m, nr, 1, &STE(nk, i + 1), s0, s1, X + (i + 1) * n + i, n, 0, t3);
                for (bint a = 0; a < m; a++) c[a] = t2[a] + STE(i, i) * t3[a];
            }
            for (bint a = 0; a < m; a++)
                for (bint b = 0; b < m; b++) q[a * m + b] = (a == b ? 1.0 : 0.0) - STE(nk + a, nk + b) * STE(i, i);
            for (bint a = 0; a < m; a++) rhs[a] = BE(nk + a, i) + c[a];
            if (!np_solve_vec(m, q, rhs, work, piv)) { status = 1; break; }
            for (bint a = 0; a < m; a++) X[(nk + a) * n + i] = rhs[a];
            for (bint a = 0; a < i - nk; a++) X[i * n + nk + a] = X[(nk + a) * n + i];
            i -= 1;
        } else {
            if (i == n - 1) {
                for (bint a = 0; a < m; a++) { c[a] = 0.0; c1[a] = 0.0; }
            } else {
                /* c = ST[r,:] @ (X[:, i+1:] @ ST[i, i+1:]) + ST[i,i] * (ST[r,i+1:] @ X[i+1:, i]) + ST[i,i-1] * (ST[r,i+1:] @ X[i+1:, i-1]) */
                np_matmul(n, nr, 1, X + (i + 1), n, 1, &STE(i, i + 1), s1, 0, t1);
                np_matmul(m, n, 1, &STE(nk, 0), s0, s1, t1, 1, 0, t2);
                np_matmul(m, nr, 1, &STE(nk, i + 1), s0, s1, X + (i + 1) * n + i, n, 0, t3);
                for (bint a = 0; a < m; a++) c[a] = t2[a] + STE(i, i) * t3[a];
                np_matmul(m, nr, 1, &STE(nk, i + 1), s0, s1, X + (i + 1) * n + (i - 1), n, 0, t3);
                for (bint a = 0; a < m; a++) c[a] = c[a] + STE(i, i - 1) * t3[a];
                /* c1 = ST[r,:] @ (X[:, i+1:] @ ST[i-1, i+1:]) + ST[i-1,i-1] * (ST[r,i+1:] @ X[i+1:, i-1]) + ST[i-1,i] * (ST[r,i+1:] @ X[i+1:, i]) */
                np_matmul(n, nr, 1, X + (i + 1), n, 1, &STE(i - 1, i + 1), s1, 0, t1);
                np_matmul(m, n, 1, &STE(nk, 0), s0, s1, t1, 1, 0, t2);
                np_matmul(m, nr, 1, &STE(nk, i + 1), s0, s1, X + (i + 1) * n + (i - 1), n, 0, t3);
                for (bint a = 0; a < m; a++) c1[a] = t2[a] + STE(i - 1, i - 1) * t3[a];
                np_matmul(m, nr, 1, &STE(nk, i + 1), s0, s1, X + (i + 1) * n + i, n, 0, t3);
                for (bint a = 0; a < m; a++) c1[a] = c1[a] + STE(i - 1, i) * t3[a];
            }
            bint mm2 = 2 * m;
            for (bint a = 0; a < m; a++)
                for (bint b = 0; b < m; b++) {
                    double r = STE(nk + a, nk + b);
                    q[a * mm2 + b] = (a == b ? 1.0 : 0.0) - r * STE(i, i);
                    q[a * mm2 + m + b] = (-r) * STE(i, i - 1);
                    q[(m + a) * mm2 + b] = (-r) * STE(i - 1, i);
                    q[(m + a) * mm2 + m + b] = (a == b ? 1.0 : 0.0) - r * STE(i - 1, i - 1);
                }
            for (bint a = 0; a < m; a++) { rhs[a] = BE(nk + a, i) + c[a]; rhs[m + a] = BE(nk + a, i - 1) + c1[a]; }
            if (!np_solve_vec(mm2, q, rhs, work, piv)) { status = 1; break; }
            for (bint a = 0; a < m; a++) { X[(nk + a) * n + i] = rhs[a]; X[(nk + a) * n + i - 1] = rhs[m + a]; }
            for (bint a = 0; a < i - nk; a++) X[i * n + nk + a] = X[(nk + a) * n + i];
            for (bint a = 0; a < i - 1 - nk; a++) X[(i - 1) * n + nk + a] = X[(nk + a) * n + i - 1];
            i -= 2;
        }
    }
    if (status == 0 && i == nk) {
        np_matmul(n, n - nk - 1, 1, X + (nk + 1), n, 1, &STE(nk, nk + 1), s1, 0, t1);
        double a1, a2;
        np_matmul(1, n, 1, &STE(nk, 0), 0, s1, t1, 1, 0, &a1);
        np_matmul(1, n - nk - 1, 1, &STE(nk, nk + 1), 0, s1, X + (nk + 1) * n + nk, n, 0, &a2);
        double cc = a1 + STE(nk, nk) * a2;
        X[nk * n + nk] = (BE(nk, nk) + cc) / (1 - STE(nk, nk) * STE(nk, nk));
    }
    free(buf); free(piv);
    return status;
}

/* Octave's elementwise log of a real array (pydyn.reflapack.log): the C library's log of every positive element, -Inf at 0 and
 * NaN elsewhere (negative arguments and NaN; callers check the domain) */
void pydyn_log_vec(int64_t n, const double *x, double *out)
{
    for (int64_t i = 0; i < n; i++) {
        double v = x[i];
        out[i] = v > 0 ? log(v) : (v == 0 ? -INFINITY : NAN);
    }
}

/* MT19937 init_by_array (Matsumoto and Nishimura's reference code; integer arithmetic, so exact), as
 * pydyn.octave_rng.init_by_array: the 624-word state with mt[0] = 0x80000000 */
void pydyn_mt_init_by_array(int nkey, const uint32_t *key, uint32_t *mt)
{
    int i, j, k;
    mt[0] = 19650218u;
    for (i = 1; i < 624; i++) mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + (uint32_t)i;
    i = 1; j = 0;
    for (k = (624 > nkey ? 624 : nkey); k; k--) {
        mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525u)) + key[j] + (uint32_t)j;
        i++; j++;
        if (i >= 624) { mt[0] = mt[623]; i = 1; }
        if (j >= nkey) j = 0;
    }
    for (k = 623; k; k--) {
        mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941u)) - (uint32_t)i;
        i++;
        if (i >= 624) { mt[0] = mt[623]; i = 1; }
    }
    mt[0] = 0x80000000u;
}

/* numpy.linalg.solve(A, B) for a square A (n x n) and B (n x nrhs), arbitrary element strides: dgesv of the column-major copies,
 * as numpy's gufunc does.  X: C-order n x nrhs.  0 on success, 1 when dgesv reports a singular matrix (numpy raises LinAlgError). */
int pydyn_np_solve(int n_, int nrhs_, const double *A, int64_t sa0, int64_t sa1, const double *B, int64_t sb0,
                   int64_t sb1, double *X)
{
    bint n = n_, nrhs = nrhs_;
    double *w = (double *)malloc(sizeof(double) * (size_t)(n * n + n * nrhs + 1));
    bint *piv = (bint *)malloc(sizeof(bint) * (size_t)(n + 1));
    if (!w || !piv) { free(w); free(piv); return 1; }
    double *a = w, *b = w + n * n;
    for (bint i = 0; i < n; i++)
        for (bint j = 0; j < n; j++) a[j * n + i] = A[i * sa0 + j * sa1];
    for (bint i = 0; i < n; i++)
        for (bint j = 0; j < nrhs; j++) b[j * n + i] = B[i * sb0 + j * sb1];
    bint lda = n, ldb = n, info = 0;
    f_gesv(&n, &nrhs, a, &lda, piv, b, &ldb, &info);
    int st = info != 0;
    if (!st)
        for (bint i = 0; i < n; i++)
            for (bint j = 0; j < nrhs; j++) X[i * nrhs + j] = b[j * n + i];
    free(w); free(piv);
    return st;
}

/* reflapack.mtimes for Python: C (m x p) = A (m x n) * B (n x p) in the reference BLAS's order of operations; strides in bytes (multiples
 * of 8).  C in Fortran order (as the BLAS writes it; computed as C' = B' * A': the same products added in the same order), a row or
 * column vector is contiguous either way. */
void pydyn_mtimes(int64_t m, int64_t n, int64_t p, const double *A, int64_t a0, int64_t a1, const double *B, int64_t b0,
                  int64_t b1, double *C)
{
    if (p == 1) ref_matmul(m, n, 1, A, a0 / 8, a1 / 8, B, b0 / 8, 0, C);
    else ref_matmul(p, n, m, B, b1 / 8, b0 / 8, A, a1 / 8, a0 / 8, C);
}

/* analytic_derivation_octave._sq: C[b] = A[b] * B[b] (m x n by n x p) for a stack of q products, every element the sum from 0 in the
 * order of the inner index; strides in bytes (0 along a broadcast stack axis).  C: q x m x p, C order. */
void pydyn_sq(int64_t q, int64_t m, int64_t n, int64_t p, const double *A, int64_t aq, int64_t a0, int64_t a1, const double *B,
              int64_t bq, int64_t b0, int64_t b1, double *C)
{
    double st[256], *t = n * p <= 256 ? st : (double *)malloc(sizeof(double) * (size_t)(n * p));
    aq /= 8; a0 /= 8; a1 /= 8; bq /= 8; b0 /= 8; b1 /= 8;
    for (bint b = 0; b < q; b++) {
        const double *Bb = B + b * bq;
        double *Cb = C + b * m * p;
        if (p == 1) {
            for (bint i = 0; i < m; i++) {
                const double *a = A + b * aq + i * a0;
                double s = 0.0;
                for (bint k = 0; k < n; k++) s = s + a[k * a1] * Bb[k * b0];
                Cb[i] = s;
            }
        } else if (b1 == 1 || !t) {
            if (b1 == 1) ref_rows(m, n, p, A + b * aq, a0, a1, Bb, b0, Cb);
            else for (bint i = 0; i < m; i++) for (bint j = 0; j < p; j++) {
                double s = 0.0;
                for (bint k = 0; k < n; k++) s = s + A[b * aq + i * a0 + k * a1] * Bb[k * b0 + j * b1];
                Cb[i * p + j] = s;
            }
        } else {
            if (b == 0 || bq != 0)
                for (bint k = 0; k < n; k++) for (bint j = 0; j < p; j++) t[k * p + j] = Bb[k * b0 + j * b1];
            ref_rows(m, n, p, A + b * aq, a0, a1, t, p, Cb);
        }
    }
    if (t != st) free(t);
}

/* simulate.py simulate_batch at order 1 in Octave mode (simult_.m), one path: yd(ov, t+1) = ghx * yd(sv, t) + eps(:, t), the steady state
 * added at the end.  ghx: n x nx, column-major; eps: n x T, column-major; yd0: the initial deviations; out: T x n, C order. */
void pydyn_simult1_ref(int n_, int nx_, int T_, const double *ghx, const double *eps, const int64_t *ov, const int64_t *sv,
                       const double *yd0, const double *ys, double *out)
{
    bint n = n_, nx = nx_, T = T_;
    double *d = (double *)malloc(sizeof(double) * (size_t)(2 * n + nx + 1)), *g = d + n, *yh = g + n;
    memcpy(d, yd0, sizeof(double) * n);
    for (bint t = 0; t < T; t++) {
        for (bint i = 0; i < nx; i++) yh[i] = d[sv[i]];
        ref_matmul(1, nx, n, yh, 0, 1, ghx, n, 1, g);
        for (bint i = 0; i < n; i++) d[ov[i]] = g[i] + eps[t * n + i];
        for (bint i = 0; i < n; i++) out[t * n + i] = d[i] + ys[i];
    }
    free(d);
}

/* A_times_B_kronecker_C.mex with vectors b (nb), c (nc): d = A (b (x) c), A n x nb*nc column-major: for every i a DGEMM call
 * with alpha = b(i) (reference BLAS: d = d + (alpha*c(l)) * A(:, l), column by column). */
static void ref_kronvec(bint n, const double *A, bint nb, const double *b, bint nc, const double *c, double *d)
{
    for (bint i = 0; i < n; i++) d[i] = 0.0;
    for (bint i = 0; i < nb; i++) {
        double alpha = b[i];
        if (alpha == 0.0) { A += n * nc; continue; }
        for (bint l = 0; l < nc; l++, A += n) {
            double t = alpha * c[l];
            for (bint k = 0; k < n; k++) d[k] += t * A[k];
        }
    }
}

/* simulate.py simulate_batch in Octave mode, one path: simult_.m at order 2 (with and without pruning) and at order 3 with pruning,
 * statement for statement.  R: the rules, column-major with n rows (ghx, ghu, ghxx, ghuu, ghxu, ghs2 and at order 3 ghxxx, ghxxu, ghxuu,
 * ghuuu, ghxss, ghuss), decision-rule order; at order 2 ghxx and ghuu already halved.  ex: T x nu, C order; ipred: the rows of the states;
 * y0, ys: levels in declaration order; out: T x n.  Returns 1 without memory. */
int pydyn_simult23_ref(int order, int pruning, int n_, int nx_, int nu_, int T_, const double **R, const int64_t *ov, const int64_t *sv,
                       const int64_t *ipred, const double *ex, const double *y0, const double *ys, double *out)
{
    bint n = n_, nx = nx_, nu = nu_, T = T_, m = nx > nu ? nx : nu;
    double *w = (double *)malloc(sizeof(double) * (size_t)(18 * n + 3 * nx + 3 * m * m + 1));
    if (!w) return 1;
    double *a = w, *b = a + n, *k1 = b + n, *k2 = k1 + n, *k3 = k2 + n, *c = k3 + n, *Y1 = c + n, *Y2 = Y1 + n, *Y3 = Y2 + n, *g = Y3 + n;
    double *x1 = g + 8 * n, *x2 = x1 + nx, *x3 = x2 + nx, *xx = x3 + nx, *uu = xx + m * m, *xu = uu + m * m;
#define MV(A, p, v, r) ref_matmul(1, p, n, v, 0, 1, A, n, 1, r)
    if (order == 2) {
        const double *y = y0;
        for (bint i = 0; i < n; i++) c[i] = ys[ov[i]] + .5 * R[5][i];
        for (bint i = 0; i < nx; i++) x1[i] = y0[sv[i]] - ys[sv[i]];
        for (bint t = 0; t < T; t++) {
            const double *u = ex + t * nu;
            for (bint i = 0; i < nx; i++) x2[i] = y[sv[i]] - ys[sv[i]];
            if (!pruning) memcpy(x1, x2, sizeof(double) * nx);
            ref_kronvec(n, R[2], nx, x1, nx, x1, k1);
            ref_kronvec(n, R[3], nu, u, nu, u, k2);
            ref_kronvec(n, R[4], nx, x1, nu, u, k3);
            MV(R[0], nx, x2, a);
            MV(R[1], nu, u, b);
            for (bint i = 0; i < n; i++) out[ov[i]] = c[i] + a[i] + b[i] + k1[i] + k2[i] + k3[i];
            if (pruning) {
                MV(R[0], nx, x1, a);
                /* y__ is kept in levels: the state is (ys + ...) - ys */
                for (bint i = 0; i < nx; i++) {
                    bint r = ipred[i];
                    double s = ys[sv[i]];
                    x1[i] = (s + a[r] + b[r]) - s;
                }
            }
            y = out;
            out += n;
        }
    } else {
        for (bint i = 0; i < nx; i++) { x1[i] = y0[sv[i]] - ys[sv[i]]; x2[i] = x3[i] = 0.0; }
        double *gyy = g, *guu = g + n, *gyu = g + 2 * n, *gyy12 = g + 3 * n, *gy2u = g + 4 * n, *gyyy = g + 5 * n, *guuu = g + 6 * n,
               *gyyu = g + 7 * n, *gyuu = k1;
        for (bint t = 0; t < T; t++) {
            const double *u = ex + t * nu;
            ref_kronvec(n, R[2], nx, x1, nx, x1, gyy);
            ref_kronvec(n, R[3], nu, u, nu, u, guu);
            ref_kronvec(n, R[4], nx, x1, nu, u, gyu);
            ref_kronvec(n, R[2], nx, x1, nx, x2, gyy12);
            ref_kronvec(n, R[4], nx, x2, nu, u, gy2u);
            for (bint i = 0; i < nx; i++) for (bint j = 0; j < nx; j++) xx[i * nx + j] = x1[i] * x1[j];
            for (bint i = 0; i < nu; i++) for (bint j = 0; j < nu; j++) uu[i * nu + j] = u[i] * u[j];
            for (bint i = 0; i < nx; i++) for (bint j = 0; j < nu; j++) xu[i * nu + j] = x1[i] * u[j];
            ref_kronvec(n, R[6], nx * nx, xx, nx, x1, gyyy);
            ref_kronvec(n, R[9], nu * nu, uu, nu, u, guuu);
            ref_kronvec(n, R[7], nx, x1, nx * nu, xu, gyyu);
            ref_kronvec(n, R[8], nx * nu, xu, nu, u, gyuu);
            MV(R[0], nx, x3, a);
            MV(R[10], nx, x1, b);
            MV(R[11], nu, u, k2);
            for (bint i = 0; i < n; i++)
                Y3[i] = a[i] + gyy12[i] + gy2u[i] + 1. / 6. * (gyyy[i] + guuu[i] + 3 * (gyyu[i] + gyuu[i] + b[i] + k2[i]));
            MV(R[0], nx, x2, a);
            for (bint i = 0; i < n; i++) Y2[i] = a[i] + .5 * (gyy[i] + guu[i] + 2 * gyu[i] + R[5][i]);
            MV(R[0], nx, x1, a);
            MV(R[1], nu, u, b);
            for (bint i = 0; i < n; i++) Y1[i] = a[i] + b[i];
            for (bint i = 0; i < n; i++) out[ov[i]] = ys[ov[i]] + Y1[i] + Y2[i] + Y3[i];
            for (bint i = 0; i < nx; i++) { x1[i] = Y1[ipred[i]]; x2[i] = Y2[ipred[i]]; x3[i] = Y3[ipred[i]]; }
            out += n;
        }
    }
#undef MV
    free(w);
    return 0;
}

/* ---------------------------------------------------------------------------------------------------------------------
 * analytic_hessian.py multivariate_filter_full in Octave mode (kalman_filter.m with analytic_Hessian = 'full': computeDKalman,
 * computeD2Kalman, computeDLIK, then kalman_filter_ss.m), statement for statement; every product is ref_matmul's.  Parameters first
 * (the pages of the Python arrays): DT, DOm, DP k x mm x mm; DYss k x mm; DH k x pp x pp; D2T nc x mm x mm; D2Om, D2P nc x mm x mm (the
 * dyn_vech columns unpacked); D2Yss k x k x mm and D2H k x k x pp x pp indexed [jj][ii]; nc = k (k + 1) / 2, pairs in the order for ii, for
 * jj <= ii.  T, QQ mm x mm, H pp x pp, Y pp x smpl.  P0, a0, DP and D2P are inputs only.
 * full = 0: the score only (analytic_derivation_octave.py multivariate_filter); the D2 arrays and Hess are then not used (NULL).
 * dlik (smpl x k, or NULL): the scores of the periods, halved.
 * ss_all: the steady-state periods before the presample's end count too (Dynare's bug); -1: undecided.
 * Returns 0; 3 when the forecast-error variance needs the Python code; 4 when ss_all is -1 and matters. */
#define RM(m, n, p, A, B, C) ref_matmul(m, n, p, A, n, 1, B, p, 1, C)
#define RMT(m, n, p, A, B, C) ref_matmul(m, n, p, A, n, 1, B, 1, n, C)
typedef struct { bint k, mm, pp; double *w; } adw;

static double tr2(bint n, const double *A)
{
    double s = 0.0;
    for (bint i = 0; i < n; i++) s = s + A[i * n + i];
    return s;
}

static double quad(bint n, const double *u, const double *M, const double *v, double *w)       /* (u'*M)*v */
{
    double r;
    ref_matmul(1, n, n, u, 0, 1, M, n, 1, w);
    ref_matmul(1, n, 1, w, 0, 1, v, 1, 0, &r);
    return r;
}

/* (s*A*D)*B for n x n matrices, s = 1 or -1 */
static void tri(bint n, int neg, const double *A, const double *D, const double *B, double *w, double *out)
{
    double *An = w, *AD = w + n * n;
    for (bint i = 0; i < n * n; i++) An[i] = neg ? -A[i] : A[i];
    RM(n, n, n, An, D, AD);
    RM(n, n, n, AD, B, out);
}

/* X = (A*M)*B' */
static void sandwich(bint n, const double *A, const double *M, const double *B, double *w, double *X)
{
    RM(n, n, n, A, M, w);
    RMT(n, n, n, w, B, X);
}

/* d2iF = (-diFi*dFj)*iF - (iF*d2Fij)*iF - (iF*dFj)*diFi */
static void d2inv(bint pp, const double *iF, const double *diFi, const double *dFj, const double *d2Fij, double *w, double *out)
{
    bint q = pp * pp;
    double *a = w, *b = w + q, *c = w + 2 * q, *ww = w + 3 * q;
    tri(pp, 1, diFi, dFj, iF, ww, a);
    tri(pp, 0, iF, d2Fij, iF, ww, b);
    tri(pp, 0, iF, dFj, diFi, ww, c);
    for (bint i = 0; i < q; i++) out[i] = (a[i] - b[i]) - c[i];
}

static void cols(bint mm, bint pp, const double *P, const int64_t *z, double *out)          /* P(:, z) */
{
    for (bint i = 0; i < mm; i++) for (bint j = 0; j < pp; j++) out[i * pp + j] = P[i * mm + z[j]];
}

static void rows(bint mm, bint pp, const double *P, const int64_t *z, double *out)          /* P(z, :) */
{
    for (bint j = 0; j < pp; j++) memcpy(out + j * mm, P + z[j] * mm, sizeof(double) * mm);
}

int pydyn_ad_full(int full, int k_, int mm_, int pp_, int smpl, int presample, int ss_all, double kalman_tol, double riccati_tol,
                  const double *Y, const double *a0, const double *P0, const double *T, const double *QQ, const double *H,
                  const int64_t *z, const double *DT, const double *DYss, const double *DOm, const double *DH, const double *DP0,
                  const double *D2T, const double *D2Yss, const double *D2Om, const double *D2H, const double *D2P0,
                  double *DLIK, double *Hess, double *dlik)
{
    bint k = k_, mm = mm_, pp = pp_, nn = mm * mm, qq = pp * pp, np = mm * pp, nc = full ? k * (k + 1) / 2 : 0, kk = full ? k * k : 0;
    size_t len = (size_t)(3 * mm + 5 * nn + k * (3 * mm + pp + nn + np + 2 * qq + nn) + kk * (mm + np + qq) + nc * nn
                          + 14 * nn + 12 * np + 12 * qq + 8 * mm + 8 * pp + 4 * k + 2 * k * k + 64);
    double *buf = (double *)malloc(sizeof(double) * len), *q = buf;
    if (!buf) return 3;
#define TAKE(name, count) double *name = q; q += (count)
    TAKE(a, mm); TAKE(tmp, mm); TAKE(P, nn); TAKE(PmKP, nn); TAKE(Pn, nn);
    TAKE(Da, k * mm); TAKE(dtmp, k * mm); TAKE(Dv, k * pp); TAKE(DP, k * nn); TAKE(DPn, k * nn);
    TAKE(DK, k * np); TAKE(DF, k * qq); TAKE(DiF, k * qq);
    TAKE(D2a, kk * mm); TAKE(D2K, kk * np); TAKE(D2F, kk * qq); TAKE(D2P, nc * nn);
    TAKE(X1, nn); TAKE(X2, nn); TAKE(X3, nn); TAKE(X4, nn); TAKE(X5, nn); TAKE(W, nn); TAKE(d2tmp, nn);
    TAKE(dtmpi, nn); TAKE(dtmpj, nn);
    TAKE(K, np); TAKE(oldK, np); TAKE(Pz, np); TAKE(Pzr, np); TAKE(c1, np); TAKE(c2, np); TAKE(c3, np); TAKE(c4, np); TAKE(cw, np);
    TAKE(rw, np);
    TAKE(F, qq); TAKE(iF, qq); TAKE(d2iF, qq); TAKE(q1, qq); TAKE(q2, qq); TAKE(qw, 6 * qq);
    TAKE(m1, mm); TAKE(m2, mm); TAKE(m3, mm); TAKE(m4, mm); TAKE(d2t, mm);
    TAKE(v, pp); TAKE(p1, pp); TAKE(d2v, pp);
    TAKE(DLt, k); TAKE(DL2, k); TAKE(Hs, k * k); TAKE(H2, k * k);
#undef TAKE
    int notsteady = 1, first = 1, status = 0;
    memcpy(a, a0, sizeof(double) * mm); memcpy(P, P0, sizeof(double) * nn);
    memcpy(DP, DP0, sizeof(double) * k * nn); if (full) memcpy(D2P, D2P0, sizeof(double) * nc * nn);
    for (bint i = 0; i < k * mm; i++) Da[i] = 0.0;
    for (bint i = 0; i < kk * mm; i++) D2a[i] = 0.0;
    for (bint i = 0; i < k; i++) { DLIK[i] = 0.0; DL2[i] = 0.0; }
    for (bint i = 0; i < kk; i++) { Hess[i] = 0.0; H2[i] = 0.0; Hs[i] = 0.0; }
    int ss = 0;
    for (int t = 0; t < smpl; t++) {
        for (bint i = 0; i < pp; i++) v[i] = Y[i * smpl + t] - a[z[i]];
        if (!ss && !notsteady) ss = 1;
        if (ss && t < presample && ss_all < 0) { status = 4; goto done; }
        if (!ss) {
            for (bint i = 0; i < pp; i++) for (bint j = 0; j < pp; j++) F[i * pp + j] = P[z[i] * mm + z[j]] + H[i * pp + j];
            double det;
            if (forecast_error_inverse(pp, F, kalman_tol, &det, iF, NULL, NULL) != 1) { status = 3; goto done; }
            cols(mm, pp, P, z, Pz); rows(mm, pp, P, z, Pzr);
            RM(mm, pp, pp, Pz, iF, K);
            RM(mm, pp, mm, K, Pzr, W);
            for (bint i = 0; i < nn; i++) PmKP[i] = P[i] - W[i];
            sandwich(mm, T, PmKP, T, W, Pn);
            for (bint i = 0; i < nn; i++) Pn[i] = Pn[i] + QQ[i];
        }
        RM(mm, pp, 1, K, v, m1);
        for (bint i = 0; i < mm; i++) tmp[i] = a[i] + m1[i];
        if (!ss) {
            /* computeDKalman */
            for (bint ii = 0; ii < k; ii++) {
                const double *dP = DP + ii * nn, *dT = DT + ii * nn;
                double *dF = DF + ii * qq, *dK = DK + ii * np;
                for (bint i = 0; i < pp; i++) for (bint j = 0; j < pp; j++)
                    dF[i * pp + j] = dP[z[i] * mm + z[j]] + DH[ii * qq + i * pp + j];
                tri(pp, 1, iF, dF, iF, qw, DiF + ii * qq);
                cols(mm, pp, dP, z, cw);
                RM(mm, pp, pp, cw, iF, c1);
                RM(mm, pp, pp, Pz, DiF + ii * qq, c2);
                for (bint i = 0; i < np; i++) dK[i] = c1[i] + c2[i];
                RM(mm, pp, mm, dK, Pzr, X1);
                rows(mm, pp, dP, z, rw);
                RM(mm, pp, mm, K, rw, X2);
                for (bint i = 0; i < nn; i++) d2tmp[i] = (dP[i] - X1[i]) - X2[i];
                sandwich(mm, dT, PmKP, T, W, X1);
                sandwich(mm, T, d2tmp, T, W, X2);
                sandwich(mm, T, PmKP, dT, W, X3);
                for (bint i = 0; i < nn; i++) DPn[ii * nn + i] = ((X1[i] + X2[i]) + X3[i]) + DOm[ii * nn + i];
            }
            /* computeD2Kalman (P, DP before the update) */
            bint c = 0;
            for (bint ii = 0; full && ii < k; ii++) {
                const double *dPi = DP + ii * nn, *dAi = DT + ii * nn, *dKi = DK + ii * np, *diFi = DiF + ii * qq;
                RM(mm, pp, mm, dKi, Pzr, X1);
                rows(mm, pp, dPi, z, rw);
                RM(mm, pp, mm, K, rw, X2);
                for (bint i = 0; i < nn; i++) dtmpi[i] = (dPi[i] - X1[i]) - X2[i];
                for (bint jj = 0; jj <= ii; jj++, c++) {
                    const double *dPj = DP + jj * nn, *dAj = DT + jj * nn, *dKj = DK + jj * np, *diFj = DiF + jj * qq;
                    const double *d2A = D2T + c * nn;
                    double *d2P = D2P + c * nn, *d2F = D2F + (ii * k + jj) * qq, *d2K = D2K + (ii * k + jj) * np;
                    for (bint i = 0; i < pp; i++) for (bint j = 0; j < pp; j++)
                        d2F[i * pp + j] = d2P[z[i] * mm + z[j]] + D2H[(jj * k + ii) * qq + i * pp + j];
                    d2inv(pp, iF, diFi, DF + jj * qq, d2F, qw, d2iF);
                    cols(mm, pp, d2P, z, cw); RM(mm, pp, pp, cw, iF, c1);
                    RM(mm, pp, pp, Pz, d2iF, c2);
                    cols(mm, pp, dPj, z, cw); RM(mm, pp, pp, cw, diFi, c3);
                    cols(mm, pp, dPi, z, cw); RM(mm, pp, pp, cw, diFj, c4);
                    for (bint i = 0; i < np; i++) d2K[i] = ((c1[i] + c2[i]) + c3[i]) + c4[i];
                    /* d2KCP */
                    RM(mm, pp, mm, d2K, Pzr, X1);
                    rows(mm, pp, d2P, z, rw); RM(mm, pp, mm, K, rw, X2);
                    rows(mm, pp, dPj, z, rw); RM(mm, pp, mm, dKi, rw, X3);
                    rows(mm, pp, dPi, z, rw); RM(mm, pp, mm, dKj, rw, X4);
                    for (bint i = 0; i < nn; i++) d2tmp[i] = d2P[i] - (((X1[i] + X2[i]) + X3[i]) + X4[i]);
                    RM(mm, pp, mm, dKj, Pzr, X1);
                    rows(mm, pp, dPj, z, rw); RM(mm, pp, mm, K, rw, X2);
                    for (bint i = 0; i < nn; i++) dtmpj[i] = (dPj[i] - X1[i]) - X2[i];
                    double *S = X5;
                    sandwich(mm, d2A, PmKP, T, W, S);
#define ADDS(A_, M_, B_) sandwich(mm, A_, M_, B_, W, X1); for (bint i = 0; i < nn; i++) S[i] = S[i] + X1[i]
                    ADDS(T, d2tmp, T); ADDS(T, PmKP, d2A); ADDS(dAi, dtmpj, T); ADDS(dAj, dtmpi, T);
                    ADDS(T, dtmpj, dAi); ADDS(T, dtmpi, dAj); ADDS(dAi, PmKP, dAj); ADDS(dAj, PmKP, dAi);
#undef ADDS
                    /* dyn_vech: the upper triangle; dyn_unvech mirrors it */
                    for (bint r = 0; r < mm; r++) for (bint s = r; s < mm; s++) {
                        double x = S[r * mm + s] + D2Om[c * nn + r * mm + s];
                        d2P[r * mm + s] = x; d2P[s * mm + r] = x;
                    }
                }
            }
            memcpy(DP, DPn, sizeof(double) * k * nn);
        }
        /* computeDLIK */
        for (bint ii = 0; ii < k; ii++)
            for (bint i = 0; i < pp; i++) Dv[ii * pp + i] = -Da[ii * mm + z[i]] - DYss[ii * mm + z[i]];
        bint c = 0;
        for (bint ii = 0; ii < k; ii++) {
            const double *dKi = DK + ii * np, *dFi = DF + ii * qq, *dvi = Dv + ii * pp, *diFi = DiF + ii * qq;
            double *dti = dtmp + ii * mm;
            RM(mm, pp, 1, dKi, v, m1);
            RM(mm, pp, 1, K, dvi, m2);
            for (bint i = 0; i < mm; i++) dti[i] = (Da[ii * mm + i] + m1[i]) + m2[i];
            for (bint jj = 0; full && jj <= ii; jj++, c++) {
                const double *dFj = DF + jj * qq, *diFj = DiF + jj * qq, *dKj = DK + jj * np, *dvj = Dv + jj * pp;
                const double *d2K = D2K + (ii * k + jj) * np, *d2F = D2F + (ii * k + jj) * qq;
                double *d2a = D2a + (ii * k + jj) * mm;
                d2inv(pp, iF, diFi, dFj, d2F, qw, d2iF);
                for (bint i = 0; i < pp; i++) d2v[i] = -D2Yss[(jj * k + ii) * mm + z[i]] - d2a[z[i]];
                RM(mm, pp, 1, d2K, v, m1);
                RM(mm, pp, 1, dKj, dvi, m2);
                RM(mm, pp, 1, dKi, dvj, m3);
                RM(mm, pp, 1, K, d2v, m4);
                for (bint i = 0; i < mm; i++) d2t[i] = (((d2a[i] + m1[i]) + m2[i]) + m3[i]) + m4[i];
                RM(mm, mm, 1, D2T + c * nn, tmp, m1);
                RM(mm, mm, 1, DT + jj * nn, dti, m2);
                RM(mm, mm, 1, DT + ii * nn, dtmp + jj * mm, m3);
                RM(mm, mm, 1, T, d2t, m4);
                for (bint i = 0; i < mm; i++) d2a[i] = ((m1[i] + m2[i]) + m3[i]) + m4[i];
                /* getHesst_ij */
                RM(pp, pp, pp, diFi, dFj, q1);
                RM(pp, pp, pp, iF, d2F, q2);
                for (bint i = 0; i < qq; i++) q1[i] = q1[i] + q2[i];
                double ha = tr2(pp, q1) + quad(pp, v, d2iF, v, p1);
                double hb = quad(pp, dvi, diFj, v, p1) + quad(pp, dvi, iF, dvj, p1);
                hb = hb + quad(pp, v, diFi, dvj, p1);
                hb = hb + quad(pp, v, iF, d2v, p1);
                Hs[ii * k + jj] = ha + 2 * hb;
            }
            RM(mm, mm, 1, DT + ii * nn, tmp, m1);
            RM(mm, mm, 1, T, dti, m2);
            for (bint i = 0; i < mm; i++) Da[ii * mm + i] = m1[i] + m2[i];
            RM(pp, pp, pp, iF, dFi, q1);
            double t1 = tr2(pp, q1), t2;
            for (bint i = 0; i < pp; i++) d2v[i] = 2 * dvi[i];
            t2 = quad(pp, d2v, iF, v, p1);
            RM(pp, pp, pp, q1, iF, q2);
            DLt[ii] = (t1 + t2) - quad(pp, v, q2, v, p1);
            if (dlik) dlik[(bint)t * k + ii] = DLt[ii] / 2;
        }
        if (!ss) {
            if (t >= presample) {
                for (bint i = 0; i < k; i++) DLIK[i] = DLIK[i] + DLt[i];
                for (bint i = 0; i < kk; i++) Hess[i] = Hess[i] + Hs[i];
            }
            memcpy(P, Pn, sizeof(double) * nn);
            double mx = -INFINITY; int anynan = 0;
            for (bint i = 0; i < np; i++) {
                double d = first ? fabs(K[i] - INFINITY) : fabs(K[i] - oldK[i]);
                if (isnan(d)) anynan = 1; else if (d > mx) mx = d;
            }
            notsteady = !anynan && mx > riccati_tol;
            memcpy(oldK, K, sizeof(double) * np);
            first = 0;
        } else if (t >= presample || ss_all) {
            for (bint i = 0; i < k; i++) DL2[i] = DL2[i] + DLt[i];
            for (bint i = 0; i < kk; i++) H2[i] = H2[i] + Hs[i];
        }
        RM(mm, mm, 1, T, tmp, a);
    }
    /* Hess + tril(Hess, -1)', minus half */
    for (bint i = 0; i < k; i++) DLIK[i] = DLIK[i] / 2;
    for (bint i = 0; full && i < k; i++) for (bint j = i + 1; j < k; j++) { Hess[i * k + j] = Hess[i * k + j] + Hess[j * k + i]; H2[i * k + j] = H2[i * k + j] + H2[j * k + i]; }
    for (bint i = 0; full && i < k; i++) for (bint j = 0; j <= i; j++) { Hess[i * k + j] = Hess[i * k + j] + 0.0; H2[i * k + j] = H2[i * k + j] + 0.0; }
    for (bint i = 0; i < kk; i++) Hess[i] = -Hess[i] / 2;
    if (ss) {
        for (bint i = 0; i < k; i++) DLIK[i] = DLIK[i] + DL2[i] / 2;
        for (bint i = 0; i < kk; i++) Hess[i] = Hess[i] + (-H2[i] / 2);
    }
done:
    free(buf);
    return status;
}

/* ---------------------------------------------------------------------------------------------------------------------
 * kalman.py univariate_kalman_filter (univariate_kalman_filter.m, then univariate_kalman_filter_ss.m), both arithmetic modes: the
 * products with a row of Z are numpy's in both, T*a and T*P*T' are Octave's when octave is set.  T: strides t0, t1 of the numpy array;
 * the other arrays C order; Y pp x smpl; obs smpl x pp or NULL; QQpath as in pydyn_kalman_filter (then never steady).  f_order: the
 * covariance the steady-state phase starts from is stored in Fortran order in Python (it decides how numpy multiplies by it).  lik (smpl x
 * pp, zero on entry): log(F) + err^2/F + log(2 pi).  In the steady-state phase the gains are the same in every period: computed once.
 * Returns 0, 1 when a variance is negative (NaN in Python). */
int pydyn_univariate_filter(int pp_, int smpl_, int mm_, int octave, int f_order, const double *Y, const double *a0, const double *P0,
                            const double *T, int64_t t0, int64_t t1, const double *QQ0, const double *QQpath, const double *Hd,
                            const double *Z, const unsigned char *obs, int no_more_missing, double kalman_tol,
                            double riccati_tol, double log2pi, double *lik)
{
    bint pp = pp_, smpl = smpl_, mm = mm_, nn = mm * mm;
    double *buf = (double *)malloc(sizeof(double) * (size_t)(4 * nn + 4 * mm + 3 * mm * pp + 2 * pp + 8));
    unsigned char *use = (unsigned char *)malloc((size_t)pp + 1);
    if (!buf || !use) abort();
    double *P = buf, *M = P + nn, *W = M + nn, *PF = W + nn, *a = PF + nn, *PZ = a + mm, *Ki = PZ + mm, *ta = Ki + mm;
    double *K = ta + mm, *oldK = K + mm * pp, *Kss = oldK + mm * pp, *Fss = Kss + mm * pp, *lss = Fss + pp;
    int notsteady = 1, first = 1, status = 0;
    bint t = 0;
    memcpy(a, a0, sizeof(double) * mm); memcpy(P, P0, sizeof(double) * nn);
    for (bint i = 0; i < mm * pp; i++) K[i] = NAN;
    ref_mm = 0;
#define SYMP for (bint r = 0; r < mm; r++) for (bint s = 0; s <= r; s++) { double x = (P[r * mm + s] + P[s * mm + r]) / 2; P[r * mm + s] = x; P[s * mm + r] = x; }
    while (notsteady && t < smpl) {
        const double *QQ = QQpath ? QQpath + (size_t)(t + 1) * nn : QQ0;
        SYMP
        for (bint di = 0, i = -1; di < pp; di++) {
            if (obs && !obs[t * pp + di]) continue;
            i++;
            const double *Zi = Z + di * mm;
            double za, zpz;
            np_matmul(1, mm, 1, Zi, 0, 1, a, 1, 0, &za);
            double err = Y[di * smpl + t] - za;
            np_matmul(mm, mm, 1, P, mm, 1, Zi, 1, 0, PZ);
            np_matmul(1, mm, 1, Zi, 0, 1, PZ, 1, 0, &zpz);
            double Fi = zpz + Hd[di];
            if (Fi > kalman_tol) {
                for (bint r = 0; r < mm; r++) Ki[r] = PZ[r] / Fi;
                if (t >= no_more_missing) for (bint r = 0; r < mm; r++) K[r * pp + i] = Ki[r];
                lik[t * pp + i] = (log(Fi) + err * err / Fi) + log2pi;
                for (bint r = 0; r < mm; r++) a[r] = a[r] + Ki[r] * err;
                for (bint r = 0; r < mm; r++) for (bint s = 0; s < mm; s++) P[r * mm + s] = P[r * mm + s] - PZ[r] * Ki[s];
                SYMP
            } else if (Fi < 0) { status = 1; goto done; }
        }
        ref_mm = octave;
        np_matmul(mm, mm, 1, T, t0, t1, a, 1, 0, ta);
        np_matmul(mm, mm, mm, T, t0, t1, P, mm, 1, M);
        np_matmul(mm, mm, mm, M, mm, 1, T, t1, t0, W);
        ref_mm = 0;
        memcpy(a, ta, sizeof(double) * mm);
        for (bint i = 0; i < nn; i++) P[i] = W[i] + QQ[i];
        if (t >= no_more_missing && !QQpath) {
            double mx = -INFINITY; int any = 0;                      /* nanmax |K - oldK|; all NaN: steady */
            for (bint i = 0; i < mm * pp; i++) {
                double d = first ? fabs(K[i] - INFINITY) : fabs(K[i] - oldK[i]);
                if (!isnan(d)) { any = 1; if (d > mx) mx = d; }
            }
            notsteady = any && mx > riccati_tol;
            memcpy(oldK, K, sizeof(double) * mm * pp);
            first = 0;
        }
        t++;
    }
    if (t < smpl) {
        for (bint i = 0; i < pp; i++) {
            const double *Zi = Z + i * mm;
            double zpz, *k = Kss + i * mm;
            if (i == 0 && f_order) {
                for (bint r = 0; r < mm; r++) for (bint s = 0; s < mm; s++) PF[s * mm + r] = P[r * mm + s];
                np_matmul(mm, mm, 1, PF, 1, mm, Zi, 1, 0, PZ);
            } else np_matmul(mm, mm, 1, P, mm, 1, Zi, 1, 0, PZ);
            np_matmul(1, mm, 1, Zi, 0, 1, PZ, 1, 0, &zpz);
            Fss[i] = zpz + Hd[i];
            use[i] = Fss[i] > kalman_tol;
            if (use[i]) {
                lss[i] = log(Fss[i]);
                for (bint r = 0; r < mm; r++) k[r] = PZ[r] / Fss[i];
                for (bint r = 0; r < mm; r++) for (bint s = 0; s < mm; s++) P[r * mm + s] = P[r * mm + s] - PZ[r] * k[s];
            }
        }
        for (; t < smpl; t++) {
            for (bint i = 0; i < pp; i++) if (use[i]) {
                double za;
                np_matmul(1, mm, 1, Z + i * mm, 0, 1, a, 1, 0, &za);
                double err = Y[i * smpl + t] - za;
                const double *k = Kss + i * mm;
                for (bint r = 0; r < mm; r++) a[r] = a[r] + k[r] * err;
                lik[t * pp + i] = (lss[i] + err * err / Fss[i]) + log2pi;
            }
            ref_mm = octave;
            np_matmul(mm, mm, 1, T, t0, t1, a, 1, 0, ta);
            ref_mm = 0;
            memcpy(a, ta, sizeof(double) * mm);
        }
    }
done:
#undef SYMP
    ref_mm = 0;
    free(buf); free(use);
    return status;
}

/* optimal_policy.py _sylvester_doubling in Octave mode (SylvesterDoubling of discretionary_policy_engine.m): v = d + g*v*h by doubling.  d, v:
 * n x m, g: n x n, h: m x m (g and h are overwritten), C order; v is the result. */
static double col_norm1(bint n, bint m, const double *A)     /* reflapack.norm1: the first non-finite column sum, else the largest */
{
    double r = 0.0;
    for (bint j = 0; j < m; j++) {
        double s = 0.0;
        for (bint i = 0; i < n; i++) s += fabs(A[i * m + j]);
        if (!isfinite(s)) return s;
        if (s > r) r = s;
    }
    return r;
}

void pydyn_sylvester_doubling(int n_, int m_, const double *d, double *g, double *h, double tol, int maxit, double *v)
{
    bint n = n_, m = m_, big = n > m ? n : m;
    double *t = (double *)malloc(sizeof(double) * (size_t)(2 * big * big + 1)), *add = t + big * big;
    if (!t) abort();
    memcpy(v, d, sizeof(double) * n * m);
    for (int it = 0; it < maxit; it++) {
        RM(n, n, m, g, v, t);
        RM(n, m, m, t, h, add);
        for (bint i = 0; i < n * m; i++) v[i] = v[i] + add[i];
        if (col_norm1(n, m, add) <= tol * col_norm1(n, m, v)) break;
        RM(n, n, n, g, g, t); memcpy(g, t, sizeof(double) * n * n);
        RM(m, m, m, h, h, t); memcpy(h, t, sizeof(double) * m * m);
    }
    free(t);
}

/* varexo_det.py _simulate_py (simult_varexo_det.m), R paths of T periods.  n variables, ns states (from position n0 of the decision-rule
 * order), nu shocks, nd deterministic exogenous variables, L = exo_det_length.  M: the matrices as (pointer, row stride, column stride)
 * triples: ghx, ghu, 0.5 is left out of ghxx and ghuu, ghxu, then for j = 0..L-1 ghud, ghxud, ghuud, 0.5*ghudud(j,j), then
 * ghudud(k,j) for j = 0..L-1, k < j.  hs2 = ghs2/2.  ex: R x T x nu; ud: (T+1) x nd deviations; out: R x (T+1) x n, the first row of each path
 * given, all in decision-rule order.  Products as numpy evaluates them. */
void pydyn_varexo_det_sim(int64_t R, int64_t T, int64_t n, int64_t n0, int64_t ns, int64_t nu, int64_t nd, int64_t L, int order,
                          const int64_t *M, const double *yss, const double *hs2, const double *ex, const double *ud, double *out)
{
    bint big = ns > nu ? ns : nu;
    if (nd > big) big = nd;
    double *w = (double *)malloc(sizeof(double) * (size_t)(3 * n + big * big + ns + 1)), *a = w + n, *b = a + n, *kr = b + n, *x = kr + big * big;
    if (!w) abort();
#define XM(h) (const double *)(intptr_t)M[3 * (h)], M[3 * (h) + 1], M[3 * (h) + 2]
#define PROD(h, m, v, r) np_matmul(n, m, 1, XM(h), v, 1, 0, r)
#define KRON(u, nu1, v, nv1) do { for (bint i_ = 0; i_ < (nu1); i_++) for (bint j_ = 0; j_ < (nv1); j_++) kr[i_ * (nv1) + j_] = (u)[i_] * (v)[j_]; } while (0)
#define ADD(r) do { for (bint i_ = 0; i_ < n; i_++) y[i_] = y[i_] + (r)[i_]; } while (0)
    for (bint r = 0; r < R; r++) for (bint t = 1; t <= T; t++) {
        const double *yl = out + (r * (T + 1) + t - 1) * n, *u = ex + (r * T + t - 1) * nu;
        double *y = out + (r * (T + 1) + t) * n;
        for (bint i = 0; i < ns; i++) x[i] = yl[n0 + i] - yss[n0 + i];
        PROD(0, ns, x, a);
        PROD(1, nu, u, b);
        for (bint i = 0; i < n; i++) y[i] = (yss[i] + a[i]) + b[i];
        if (order == 2) {
            KRON(x, ns, x, ns); PROD(2, ns * ns, kr, a);
            KRON(u, nu, u, nu); PROD(3, nu * nu, kr, b);
            for (bint i = 0; i < n; i++) y[i] = (y[i] + hs2[i]) + 0.5 * (a[i] + b[i]);
            KRON(x, ns, u, nu); PROD(4, ns * nu, kr, a); ADD(a);
        }
        bint J = L + 1 - t < L ? L + 1 - t : L, h = 5 + 4 * L;
        for (bint j = 0; j < J; j++) {
            const double *d = ud + (t + j) * nd;
            PROD(5 + 4 * j, nd, d, a); ADD(a);
            if (order != 2) continue;
            KRON(x, ns, d, nd); PROD(6 + 4 * j, ns * nd, kr, a); ADD(a);
            KRON(u, nu, d, nd); PROD(7 + 4 * j, nu * nd, kr, a); ADD(a);
            KRON(d, nd, d, nd); PROD(8 + 4 * j, nd * nd, kr, a); ADD(a);
            for (bint k = 0; k < j; k++) {
                const double *dk = ud + (t + k) * nd;
                KRON(dk, nd, d, nd); PROD(h + j * (j - 1) / 2 + k, nd * nd, kr, a); ADD(a);
            }
        }
    }
#undef XM
#undef PROD
#undef KRON
#undef ADD
    free(w);
}

/* octave_rng.py MTStream.normals / uniforms: k numbers from the 32-bit words w[0..nw) of the Mersenne Twister (one per 64-bit element).
 * Returns the number of words used, or -1 when they run out (nothing is then lost: the caller refills and starts again).  ki, wi, fi: the
 * ziggurat tables. */
static inline int rng_u53(const uint64_t *w, int64_t nw, int64_t *p, double *u)
{
    for (;;) {
        if (*p + 2 > nw) return 0;
        uint64_t a = w[*p] >> 5, b = w[*p + 1] >> 6;
        *p += 2;
        if (a || b) { *u = ((double)a * 67108864.0 + (double)b) / 9007199254740992.0; return 1; }
    }
}

int64_t pydyn_rng_uniforms(const uint64_t *w, int64_t nw, int64_t k, double *out)
{
    int64_t p = 0, i = 0;
    for (; i < k && p + 2 <= nw; i++, p += 2) {
        uint64_t a = w[p] >> 5, b = w[p + 1] >> 6;
        if (!(a | b)) break;                                    /* (drawn again below) */
        out[i] = ((double)(int64_t)a * 67108864.0 + (double)(int64_t)b) * (1.0 / 9007199254740992.0);       /* a power of 2: as / 2^53 */
    }
    for (; i < k; i++) if (!rng_u53(w, nw, &p, out + i)) return -1;
    return p;
}

int64_t pydyn_rng_normals(const uint64_t *w, int64_t nw, int64_t k, const int64_t *ki, const double *wi, const double *fi, double *out)
{
    const double R = 3.6541528853610088, INV_R = 0.27366123732975828;
    int64_t p = 0;
    double u, v;
    for (int64_t i = 0; i < k; i++) for (;;) {
        if (p + 2 > nw) return -1;
        uint64_t r = ((w[p + 1] & 0x3FFFFFu) << 32) | w[p];
        p += 2;
        int64_t rabs = (int64_t)(r >> 1);
        int idx = (int)(rabs & 0xFF);
        int64_t sg = -(int64_t)(r & 1);                         /* (without a branch: the sign is random) */
        double x = (double)((rabs ^ sg) - sg) * wi[idx];
        if (rabs < ki[idx]) { out[i] = x; break; }
        if (idx == 0) {
            double xx, yy;
            do {
                if (!rng_u53(w, nw, &p, &u) || !rng_u53(w, nw, &p, &v)) return -1;
                xx = -INV_R * log(u);
                yy = -log(v);
            } while (!(yy + yy > xx * xx));
            out[i] = (rabs & 0x100) ? (-R - xx) : (R + xx);
            break;
        }
        if (!rng_u53(w, nw, &p, &u)) return -1;
        if ((fi[idx - 1] - fi[idx]) * u + fi[idx] < exp(-0.5 * x * x)) { out[i] = x; break; }
    }
    return p;
}

/* nonlinear_estimation.py _state_path (simult_.m at order 2 for the state variables only), numpy's products: M holds (pointer, row stride,
 * column stride) of ghx, ghu, 0.5*ghxx, 0.5*ghuu, ghxu; ex: T x q; out: (T+1) x ns, the first row given. */
void pydyn_state_path2(int64_t ns, int64_t q, int64_t T, int pruning, const int64_t *M, const double *cst, const double *yss,
                       const double *ex, double *out)
{
    bint big = ns > q ? ns : q;
    double *w = (double *)malloc(sizeof(double) * (size_t)(9 * ns + big * big + 1));
    if (!w) abort();
    double *y1 = w, *yh1 = y1 + ns, *yh2 = yh1 + ns, *a = yh2 + ns, *b = a + ns, *c = b + ns, *d = c + ns, *e = d + ns, *f = e + ns, *kr = f + ns;
#define XM(h) (const double *)(intptr_t)M[3 * (h)], M[3 * (h) + 1], M[3 * (h) + 2]
#define KRON(u, nu1, v, nv1) do { for (bint i_ = 0; i_ < (nu1); i_++) for (bint j_ = 0; j_ < (nv1); j_++) kr[i_ * (nv1) + j_] = (u)[i_] * (v)[j_]; } while (0)
    memcpy(y1, out, sizeof(double) * ns);
    for (bint t = 1; t <= T; t++) {
        const double *u = ex + (t - 1) * q, *yl = out + (t - 1) * ns;
        double *y = out + t * ns;
        for (bint i = 0; i < ns; i++) yh2[i] = yl[i] - yss[i];
        for (bint i = 0; i < ns; i++) yh1[i] = pruning ? y1[i] - yss[i] : yh2[i];
        np_matmul(ns, ns, 1, XM(0), yh2, 1, 0, a);
        np_matmul(ns, q, 1, XM(1), u, 1, 0, b);
        KRON(yh1, ns, yh1, ns); np_matmul(ns, ns * ns, 1, XM(2), kr, 1, 0, c);
        KRON(u, q, u, q); np_matmul(ns, q * q, 1, XM(3), kr, 1, 0, d);
        KRON(yh1, ns, u, q); np_matmul(ns, ns * q, 1, XM(4), kr, 1, 0, e);
        for (bint i = 0; i < ns; i++) y[i] = (((((cst[i] + a[i]) + b[i]) + c[i]) + d[i]) + e[i]);
        if (pruning) {
            np_matmul(ns, ns, 1, XM(0), yh1, 1, 0, f);
            for (bint i = 0; i < ns; i++) y1[i] = (yss[i] + f[i]) + b[i];
        }
    }
#undef XM
#undef KRON
    free(w);
}
