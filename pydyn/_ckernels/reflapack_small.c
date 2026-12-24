/* This file is part of pydyn. Copyright (C) 2026; GPL-3.0-or-later (see LICENSE).
 *
 * The loops of refblas.py, fmincon.py and lapack_ref.py in C: the reference BLAS and LAPACK routines (netlib, version 3.12; LAPACK is Copyright (C)
 * 1992-2023 The University of Tennessee and others, modified-BSD licence) that Octave's optimisers call on small matrices, operation
 * by operation in the order of the Python code, which stays the definition: the same bits (tests/test_reflapack_small.py; compiled without fused
 * multiply-adds).  Strides s0, s1 are in elements.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int64_t bint;
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__linux__)
#define CLONES __attribute__((target_clones("avx2", "default"), optimize("O3")))
#else
#define CLONES
#endif

/* Python's x ** 2 is the C library's pow; the compiler must not make it x * x */
static double (*volatile c_pow)(double, double) = pow;

/* y = y + a * x */
CLONES
static void axpy(bint n, double a, const double *restrict x, double *restrict y)
{
    for (bint i = 0; i < n; i++) y[i] = y[i] + a * x[i];
}

/* refblas.gemm: C (m x p, C order) = A (m x n) * B (n x p), the sum over the inner index from 0 */
void pydyn_rb_gemm(bint m, bint n, bint p, const double *A, bint a0, bint a1, const double *B, bint b0, bint b1, double *C)
{
    double *b = (double *)malloc(sizeof(double) * (size_t)(p * n + 1));
    if (!b) abort();
    for (bint l = 0; l < n; l++) for (bint j = 0; j < p; j++) b[l * p + j] = B[l * b0 + j * b1];
    for (bint i = 0; i < m; i++) {
        for (bint j = 0; j < p; j++) C[i * p + j] = 0.0;
        for (bint l = 0; l < n; l++) axpy(p, A[i * a0 + l * a1], b + l * p, C + i * p);
    }
    free(b);
}

/* refblas.gemv_n (y = A x, columns added one after the other), refblas.gemv_t (y = A' x); both are sums from left to right */
void pydyn_rb_gemv(bint m, bint n, const double *A, bint a0, bint a1, const double *x, int zero, double *y)
{
    for (bint i = 0; i < m; i++) {
        double s = zero ? 0.0 : (n ? A[i * a0] * x[0] : 0.0);
        for (bint j = zero ? 0 : 1; j < n; j++) s = s + A[i * a0 + j * a1] * x[j];
        y[i] = s;
    }
}

/* ---- column-major matrices of order n from here on ---- */
#define A_(i_, j_) a[(j_) * lda + (i_)]

static double dot(bint n, const double *x, const double *y)
{
    double s = 0.0;
    for (bint i = 0; i < n; i++) s += x[i] * y[i];
    return s;
}

/* fmincon._potrf2_upper */
int pydyn_rl_potrf2(bint n, double *a, bint lda)
{
    if (n == 1) {
        if (a[0] <= 0 || a[0] != a[0]) return 1;
        a[0] = sqrt(a[0]);
        return 0;
    }
    const bint n1 = n / 2, n2 = n - n1;
    int info = pydyn_rl_potrf2(n1, a, lda);
    if (info) return info;
    for (bint j = 0; j < n2; j++) for (bint i = 0; i < n1; i++) {
        double t = A_(i, n1 + j);
        for (bint k = 0; k < i; k++) t = t - A_(k, i) * A_(k, n1 + j);
        A_(i, n1 + j) = t / A_(i, i);
    }
    for (bint j = 0; j < n2; j++) for (bint i = 0; i <= j; i++)
        A_(n1 + i, n1 + j) = -1.0 * dot(n1, &A_(0, n1 + i), &A_(0, n1 + j)) + 1.0 * A_(n1 + i, n1 + j);
    info = pydyn_rl_potrf2(n2, &A_(n1, n1), lda);
    return info ? info + (int)n1 : 0;
}

/* fmincon._chol2inv (dtrti2, dlauu2, both upper; the lower triangle copied) on the upper triangle in a; w: n.  1: a zero on the diagonal */
int pydyn_rl_chol2inv(bint n, double *a, double *y)
{
    const bint lda = n;
    for (bint j = 0; j < n; j++) if (A_(j, j) == 0) return 1;
    for (bint j = 0; j < n; j++) {
        A_(j, j) = 1.0 / A_(j, j);
        const double ajj = -A_(j, j);
        double *x = &A_(0, j);
        for (bint jj = 0; jj < j; jj++) if (x[jj] != 0.0) {
            const double t = x[jj];
            axpy(jj, t, &A_(0, jj), x);
            x[jj] = x[jj] * A_(jj, jj);
        }
        for (bint i = 0; i < j; i++) x[i] = x[i] * ajj;
    }
    for (bint i = 0; i < n; i++) {
        const double aii = A_(i, i);
        if (i < n - 1) {
            double t = 0.0;
            for (bint k = i; k < n; k++) t += A_(i, k) * A_(i, k);
            A_(i, i) = t;
            for (bint r = 0; r < i; r++) y[r] = A_(r, i) * aii;
            for (bint jj = i + 1; jj < n; jj++) axpy(i, A_(i, jj), &A_(0, jj), y);
            for (bint r = 0; r < i; r++) A_(r, i) = y[r];
        } else
            for (bint r = 0; r <= i; r++) A_(r, i) = A_(r, i) * aii;
    }
    for (bint j = 0; j < n; j++) for (bint i = j + 1; i < n; i++) A_(i, j) = A_(j, i);
    return 0;
}

/* lapack_ref._dlarfg on x (stride inc); *bad = 1 where the vector would be rescaled (left to Python) */
static double larfg(bint n, double alpha, double *x, bint inc, double *tau, int *bad)
{
    *tau = 0.0;
    if (n == 0) return alpha;
    double s = 0.0;
    for (bint i = 0; i < n; i++) s = i ? s + x[i * inc] * x[i * inc] : x[0] * x[0];
    const double xn = sqrt(s);
    if (xn == 0.0) return alpha;
    const double f = fabs(alpha), w = xn > f ? xn : f, z = xn < f ? xn : f;           /* _dlapy2(alpha, xnorm) */
    const double r = z == 0.0 || w > 1.7976931348623157e308 ? w : w * sqrt(1.0 + c_pow(z / w, 2.0));
    const double beta = -copysign(fabs(r), alpha);
    if (!(fabs(beta) >= 2.2250738585072014e-308 / 1.1102230246251565e-16)) { *bad = 1; return beta; }
    *tau = (beta - alpha) / beta;
    const double sc = 1.0 / (alpha - beta);
    for (bint i = 0; i < n; i++) x[i * inc] *= sc;
    return beta;
}

/* fmincon._dlarf_right: C = C - tau (C v) v' for the rows r0..r1-1 and columns c0..n-1 of a; v[0..n-c0-1]; w: work */
static void larf_right(const double *v, double tau, double *a, bint lda, bint r0, bint r1, bint c0, bint n, double *w)
{
    const bint m = r1 - r0;
    if (tau == 0.0 || m <= 0) return;
    for (bint i = 0; i < m; i++) w[i] = 0.0;
    for (bint j = c0; j < n; j++) axpy(m, v[j - c0], &A_(r0, j), w);
    for (bint j = c0; j < n; j++) axpy(m, -tau * v[j - c0], w, &A_(r0, j));
}

/* fmincon._null_rows_ref: a (m x n, column-major, overwritten; m < n), vt (n x n, column-major): its rows m .. n-1 are the result;
 * w: 2 n + 3 m + 2.  0; 1: the Python code has to run */
int pydyn_rl_null_rows(bint m, bint n, double *a, double *vt, double *w)
{
    double *v = w, *u = v + n, *tau = u + n, *t2 = tau + m;
    int bad = 0;
    bint lda = m;
    const int lq = n >= (bint)(int)(1.6 * (double)m);
    for (bint i = 0; i < m; i++) {
        const double d = larfg(n - i - 1, A_(i, i), i + 1 < n ? &A_(i, i + 1) : a, lda, &tau[i], &bad);
        if (bad) return 1;
        A_(i, i) = d;
        if (i < m - 1) {
            v[0] = 1.0;
            for (bint j = i + 1; j < n; j++) v[j - i] = A_(i, j);
            larf_right(v, tau[i], a, lda, i + 1, m, i, n, u);
            if (!lq) {
                const double e = larfg(m - i - 2, A_(i + 1, i), i + 2 < m ? &A_(i + 2, i) : a, 1, t2, &bad);
                if (bad) return 1;
                if (*t2 != 0.0 && n - i - 1 > 0) {                         /* _dlarf_left */
                    v[0] = 1.0;
                    for (bint r = i + 2; r < m; r++) v[r - i - 1] = A_(r, i);
                    const bint q = m - i - 1;
                    for (bint j = i + 1; j < n; j++) {
                        double s = 0.0;
                        for (bint r = 0; r < q; r++) s = r ? s + A_(i + 1 + r, j) * v[r] : A_(i + 1, j) * v[0];
                        u[j] = s;
                    }
                    for (bint j = i + 1; j < n; j++) axpy(q, -*t2 * u[j], v, &A_(i + 1, j));
                }
                A_(i + 1, i) = e;
            }
        }
    }
    for (bint j = 0; j < n; j++) for (bint i = 0; i < n; i++) vt[j * n + i] = i < m && i <= j ? A_(i, j) : 0.0;
    /* _dorgl2(vt, n, n, m, tau) */
    a = vt; lda = n;
    for (bint j = m; j < n; j++) A_(j, j) = 1.0;                           /* (the rows m .. n-1 are zero already) */
    for (bint i = m - 1; i >= 0; i--) {
        if (i < n - 1) {
            A_(i, i) = 1.0;
            for (bint j = i; j < n; j++) v[j - i] = A_(i, j);
            larf_right(v, tau[i], a, lda, i + 1, n, i, n, u);
            for (bint j = i + 1; j < n; j++) A_(i, j) = -tau[i] * A_(i, j);
        }
        A_(i, i) = 1.0 - tau[i];
        for (bint j = 0; j < i; j++) A_(i, j) = 0.0;
    }
    return 0;
}

/* lapack_ref._dsytd2_upper: a (n x n, column-major) overwritten; d (n), e, tau (n - 1); w: 2 n.  0; 1: the Python code has to run */
int pydyn_rl_sytd2(bint n, double *a, double *d, double *e, double *tau, double *w)
{
    const bint lda = n;
    double *v = w, *y = w + n;
    int bad = 0;
    for (bint i = n - 2; i >= 0; i--) {
        double ti;
        const double beta = larfg(i, A_(i, i + 1), &A_(0, i + 1), 1, &ti, &bad);
        if (bad) return 1;
        A_(i, i + 1) = beta;
        e[i] = beta;
        if (ti != 0.0) {
            const bint m = i + 1;
            A_(i, i + 1) = 1.0;
            memcpy(v, &A_(0, i + 1), sizeof(double) * (size_t)m);
            for (bint j = 0; j < m; j++) y[j] = 0.0;
            for (bint j = 0; j < m; j++) {
                const double t1 = ti * v[j];
                double t2 = 0.0;
                for (bint r = 0; r < j; r++) { y[r] = y[r] + t1 * A_(r, j); t2 = t2 + A_(r, j) * v[r]; }
                y[j] = y[j] + t1 * A_(j, j) + ti * t2;
            }
            double s = 0.0;
            for (bint r = 0; r < m; r++) s = r ? s + y[r] * v[r] : y[0] * v[0];
            const double al = -0.5 * ti * s;
            for (bint r = 0; r < m; r++) y[r] = y[r] + al * v[r];
            for (bint j = 0; j < m; j++) if (v[j] != 0.0 || y[j] != 0.0) {
                const double t1 = -1.0 * y[j], t2 = -1.0 * v[j];
                for (bint r = 0; r <= j; r++) A_(r, j) = A_(r, j) + v[r] * t1 + y[r] * t2;
            }
            A_(i, i + 1) = e[i];
        }
        d[i + 1] = A_(i + 1, i + 1);
        tau[i] = ti;
    }
    d[0] = A_(0, 0);
    return 0;
}

/* lapack_ref._dlasr_rv: k rotations of neighbouring columns of z (rows m; strides z0 by row, z1 by column) from column col0 */
void pydyn_rl_lasr(int forward, bint m, bint k, double *z, bint z0, bint z1, bint col0, const double *c, const double *s)
{
    for (bint q = 0; q < k; q++) {
        const bint j = forward ? q : k - 1 - q;
        const double ct = c[j], st = s[j];
        double *x = z + (col0 + j) * z1, *y = x + z1;
        if (ct == 1.0 && st == 0.0) continue;
        for (bint i = 0; i < m; i++) {
            const double p = x[i * z0], r = y[i * z0];
            y[i * z0] = ct * r - st * p;
            x[i * z0] = st * r + ct * p;
        }
    }
}
