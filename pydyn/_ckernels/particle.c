/* This file is part of pydyn.
 *
 * Compiled steps of the nonlinear filters (pydyn/nonlinear_filters.py, pydyn/nonlinear_filters_corrected.py), ports of
 * matlab/nonlinear-filters and of mex/sources/local_state_space_iterations/local_state_space_iteration_2.cc of Dynare 7.2
 * (Copyright (C) 2009-2025 Dynare Team, https://www.dynare.org), modified in 2026.
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the
 * GNU General Public License as published by the Free Software Foundation, either version 3 of the
 * License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see the
 * GNU General Public License (file LICENSE) for details.
 *
 * Bit for bit with the Python code, as kalman.c (see its header).  Default mode: every product is numpy's (np_matmul: the same BLAS
 * call on operands of the same memory layout), elementwise operations in the order of the Python expression; numpy's own exp and log
 * and its pairwise sums over the particles are left to numpy.  Octave mode: the loops of the MEX file and the sums in order; there the
 * order of the operations on ONE particle matters, not the order in which the particles are treated, so 16 of them are treated at
 * a time.  Whatever is not covered (NaN, a singular matrix, a warning to give) is reported back and Python repeats the step.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int64_t bint;

/* kalman.c, octave_la.c */
void pydyn_c_matmul(bint m, bint n, bint p, const double *A, bint am, bint an, const double *B, bint bn, bint bp, double *C);
int pydyn_np_solve(int n, int nrhs, const double *A, int64_t sa0, int64_t sa1, const double *B, int64_t sb0, int64_t sb1, double *X);
void pydyn_mtimes(int64_t m, int64_t n, int64_t p, const double *A, int64_t a0, int64_t a1, const double *B, int64_t b0, int64_t b1, double *C);
int pydyn_oct_solve(int n, int nrhs, const char *A, int64_t a0, int64_t a1, int trans, int typ, double *X, double *rc);

/* perturbation.c */
void pydyn_scipy_trtrs(char *uplo, char *trans, int n, int nrhs, double *A, double *B, int *info);

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__linux__)
#define CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define CLONES
#endif
#if defined(__GNUC__) && !defined(__clang__)
#define FAST __attribute__((optimize("O3")))
#else
#define FAST
#endif

/* The numbers of a model and a filter that do not change from period to period (int64 each; _ckernel.py, _pf_context) */
typedef struct {
    bint m, n, q, N;                                    /* rows of the rules, states, shocks, particles */
    const double *M[5]; bint s0[5], s1[5];              /* ghx, ghu, ghxx, ghuu, ghxu with their strides */
    const double *cst, *ss;                             /* constant; steady state (pruning) */
    bint kf[3];                                         /* layout numpy gives kron(y, y), kron(e, e), kron(y, e): 1 = by columns */
    double *work;
} ctx_t;

/* ------------------------------------------------------------------------------------------------ Octave mode */
#if defined(__GNUC__)
#define BLK 16
typedef double vd __attribute__((vector_size(32), aligned(8), may_alias));
#define L_(p_, i_) (((const vd *)(p_))[i_])

/* pydyn_lssi2 of kalman.c (column-major arrays), BLK particles at a time.  terms: (first factor, second factor, column) */
CLONES
void pydyn_lssi2_vec(int m, int n, int q, int s, const double *yhat2, const double *yhat1, const double *eps, const double *ghx,
                     const double *ghu, const double *constant, const double *ghxx, const double *ghuu, const double *ghxu,
                     const double *ss, double *y2, double *y1)
{
    const double *yq = yhat1 ? yhat1 : yhat2;
    double *w = (double *)malloc(sizeof(double) * BLK * (size_t)(2 * n + q + 1));
    if (!w) abort();
    double *Y = w, *E = Y + (size_t)n * BLK, *Q = yhat1 ? E + (size_t)q * BLK : Y;
    for (int p0 = 0; p0 < s; p0 += BLK) {
        int k = s - p0 < BLK ? s - p0 : BLK;
        const double *a = yhat2 + (size_t)p0 * n, *b = yq + (size_t)p0 * n, *c = eps + (size_t)p0 * q;
        for (int i = 0; i < n; i++) for (int l = 0; l < BLK; l++) Y[i * BLK + l] = l < k ? a[l * n + i] : 0.0;
        if (yhat1) for (int i = 0; i < n; i++) for (int l = 0; l < BLK; l++) Q[i * BLK + l] = l < k ? b[l * n + i] : 0.0;
        for (int i = 0; i < q; i++) for (int l = 0; l < BLK; l++) E[i * BLK + l] = l < k ? c[l * q + i] : 0.0;
        for (int v = 0; v < m; v++) {
            const vd z = {0.0};
            vd a0 = z + constant[v], a1 = a0, a2 = a0, a3 = a0;
            double r[BLK];
#define ADD1(g_, x_) { const double g = g_; const double *x = x_; \
            a0 = a0 + g * L_(x, 0); a1 = a1 + g * L_(x, 1); a2 = a2 + g * L_(x, 2); a3 = a3 + g * L_(x, 3); }
#define ADD2(g_, x_, y_) { const double g = g_; const double *x = x_, *y = y_; \
            a0 = a0 + (g * L_(x, 0)) * L_(y, 0); a1 = a1 + (g * L_(x, 1)) * L_(y, 1); \
            a2 = a2 + (g * L_(x, 2)) * L_(y, 2); a3 = a3 + (g * L_(x, 3)) * L_(y, 3); }
            for (int j = 0; j < n; j++) ADD1(ghx[v + (size_t)j * m], Y + j * BLK)
            for (int j = 0; j < q; j++) ADD1(ghu[v + (size_t)j * m], E + j * BLK)
            for (int i = 0; i < n; i++) {
                const double *g_ = ghxx + v + (size_t)i * n * m;
                ADD2(.5 * g_[(size_t)i * m], Q + i * BLK, Q + i * BLK)
                for (int j = i + 1; j < n; j++) ADD2(g_[(size_t)j * m], Q + i * BLK, Q + j * BLK)
            }
            for (int i = 0; i < q; i++) {
                const double *g_ = ghuu + v + (size_t)i * q * m;
                ADD2(.5 * g_[(size_t)i * m], E + i * BLK, E + i * BLK)
                for (int j = i + 1; j < q; j++) ADD2(g_[(size_t)j * m], E + i * BLK, E + j * BLK)
            }
            for (int i = 0; i < n; i++)
                for (int j = 0; j < q; j++) ADD2(ghxu[v + ((size_t)i * q + j) * m], E + j * BLK, Q + i * BLK)
            ((vd *)r)[0] = a0; ((vd *)r)[1] = a1; ((vd *)r)[2] = a2; ((vd *)r)[3] = a3;
            for (int l = 0; l < k; l++) y2[v + (size_t)(p0 + l) * m] = r[l];
            if (!yhat1) continue;
            a0 = z + ss[v]; a1 = a0; a2 = a0; a3 = a0;
            for (int j = 0; j < q; j++) {
                ADD1(ghx[v + (size_t)j * m], Q + j * BLK)
                ADD1(ghu[v + (size_t)j * m], E + j * BLK)
            }
            for (int j = q; j < n; j++) ADD1(ghx[v + (size_t)j * m], Q + j * BLK)
            ((vd *)r)[0] = a0; ((vd *)r)[1] = a1; ((vd *)r)[2] = a2; ((vd *)r)[3] = a3;
            for (int l = 0; l < k; l++) y1[v + (size_t)(p0 + l) * m] = r[l];
        }
    }
    free(w);
}
#else
void pydyn_lssi2(int m, int n, int q, int s, const double *yhat2, const double *yhat1, const double *eps, const double *ghx,
                 const double *ghu, const double *constant, const double *ghxx, const double *ghuu, const double *ghxu,
                 const double *ss, double *y2, double *y1);
void pydyn_lssi2_vec(int m, int n, int q, int s, const double *yhat2, const double *yhat1, const double *eps, const double *ghx,
                     const double *ghu, const double *constant, const double *ghxx, const double *ghuu, const double *ghxu,
                     const double *ss, double *y2, double *y1)
{
    pydyn_lssi2(m, n, q, s, yhat2, yhat1, eps, ghx, ghu, constant, ghxx, ghuu, ghxu, ss, y2, y1);
}
#endif

/* ------------------------------------------------------------------------------------------------ default mode */
/* nonlinear_filters._kron_cols(a, b): na nb x N, by columns (f) or by rows.  t: room for (na + nb) N */
CLONES FAST
static void kron_cols(bint na, bint nb, bint N, const double *restrict a, bint a0, bint a1, const double *restrict b, bint b0, bint b1,
                      int f, double *restrict t, double *restrict out)
{
    if (f) {
        for (bint j = 0; j < N; j++)
            for (bint i = 0; i < na; i++) {
                const double x = a[i * a0 + j * a1];
                double *restrict o = out + (j * na + i) * nb;
                if (b0 == 1) for (bint k = 0; k < nb; k++) o[k] = x * b[j * b1 + k];
                else for (bint k = 0; k < nb; k++) o[k] = x * b[j * b1 + k * b0];
            }
        return;
    }
    if (a1 != 1) { for (bint i = 0; i < na; i++) for (bint j = 0; j < N; j++) t[i * N + j] = a[i * a0 + j * a1]; a = t; a0 = N; }
    if (b1 != 1) {
        double *restrict u = t + na * N;
        for (bint i = 0; i < nb; i++) for (bint j = 0; j < N; j++) u[i * N + j] = b[i * b0 + j * b1];
        b = u; b0 = N;
    }
    for (bint i = 0; i < na; i++)
        for (bint k = 0; k < nb; k++) {
            const double *restrict x = a + i * a0, *restrict y = b + k * b0;
            double *restrict o = out + (i * nb + k) * N;
            for (bint j = 0; j < N; j++) o[j] = x[j] * y[j];
        }
}

/* y = c[:, None] + y;  y = y + x;  y = y + 0.5 * x */
CLONES FAST
static void add_const(bint m, bint N, const double *restrict c, double *restrict y)
{
    for (bint i = 0; i < m; i++) { const double x = c[i]; for (bint j = 0; j < N; j++) y[i * N + j] = x + y[i * N + j]; }
}
CLONES FAST
static void add(bint k, const double *restrict x, double *restrict y) { for (bint j = 0; j < k; j++) y[j] = y[j] + x[j]; }
CLONES FAST
static void add_half(bint k, const double *restrict x, double *restrict y) { for (bint j = 0; j < k; j++) y[j] = y[j] + 0.5 * x[j]; }

/* The second-order transition of local_state_space_iteration_2: y (m x N, by rows) and, with yh1 (the pruned state), y1.
 * c->work: max(n n, q q, n q) N + (m + n + max(n, q) + 1) N */
void pydyn_lssi2_np(const ctx_t *c, const double *yh, bint h0, bint h1, const double *yh1, bint g0, bint g1, const double *e, bint e0,
                    bint e1, double *y, double *y1)
{
    bint m = c->m, n = c->n, q = c->q, N = c->N, big = n * n > q * q ? n * n : q * q;
    double *K = c->work, *T = K + big * N, *t = T + m * N;
    const double *yq = yh1 ? yh1 : yh;
    bint q0 = yh1 ? g0 : h0, q1 = yh1 ? g1 : h1;
#define MUL(i_, r_, B_, b0_, b1_, C_) pydyn_c_matmul(m, r_, N, c->M[i_], c->s0[i_], c->s1[i_], B_, b0_, b1_, C_)
#define MULK(i_, r_, f_) MUL(i_, r_, K, ((f_) ? 1 : N), ((f_) ? (r_) : 1), T)
    MUL(0, n, yh, h0, h1, y);
    add_const(m, N, c->cst, y);
    MUL(1, q, e, e0, e1, T);
    if (yh1) {
        MUL(0, n, yh1, g0, g1, y1);
        add(m * N, T, y1);
        add_const(m, N, c->ss, y1);
    }
    add(m * N, T, y);
    kron_cols(n, n, N, yq, q0, q1, yq, q0, q1, (int)c->kf[0], t, K);
    MULK(2, n * n, c->kf[0]);
    add_half(m * N, T, y);
    kron_cols(q, q, N, e, e0, e1, e, e0, e1, (int)c->kf[1], t, K);
    MULK(3, q * q, c->kf[1]);
    add_half(m * N, T, y);
    kron_cols(n, q, N, yq, q0, q1, e, e0, e1, (int)c->kf[2], t, K);
    MULK(4, n * q, c->kf[2]);
    add(m * N, T, y);
}

/* ------------------------------------------------------------------------------------------------ one period of a particle filter */
/* x = X - ss[:, None], the result in the layout of X (byrow: rows contiguous, else columns contiguous; X contiguous) */
CLONES FAST
static void minus_ss(bint n, bint N, const double *X, const double *ss, int byrow, double *restrict x)
{
    if (byrow) for (bint i = 0; i < n; i++) for (bint j = 0; j < N; j++) x[i * N + j] = X[i * N + j] - ss[i];
    else for (bint j = 0; j < N; j++) for (bint i = 0; i < n; i++) x[j * n + i] = X[j * n + i] - ss[i];
}

/* eps = Qc @ z; iterate_law_of_motion at order 2.  X (and X1 with pruning): n x N contiguous, by rows or by columns.  After the
 * room of pydyn_lssi2_np, c->work holds (2 n + q) N for this function.  octave: M and the outputs by columns. */
void pydyn_pf_move(const ctx_t *c, int octave, const double *Qc, bint c0, bint c1, const double *z, bint z0, bint z1, const double *ssv,
                   const double *X, const double *X1, int byrow, double *y, double *y1)
{
    bint m = c->m, n = c->n, q = c->q, N = c->N, big = n * n > q * q ? n * n : q * q;
    double *yh = c->work + (big + m + 2 * (n > q ? n : q) + 1) * N, *yh1 = yh + n * N, *e = yh1 + n * N;
    if (octave) {
        pydyn_mtimes(q, q, N, Qc, 8 * c0, 8 * c1, z, 8 * z0, 8 * z1, e);
        for (int k = 0; k < (X1 ? 2 : 1); k++) {
            const double *s = k ? X1 : X;
            double *d = k ? yh1 : yh;
            for (bint j = 0; j < N; j++) for (bint i = 0; i < n; i++) d[j * n + i] = (byrow ? s[i * N + j] : s[j * n + i]) - ssv[i];
        }
        pydyn_lssi2_vec((int)m, (int)n, (int)q, (int)N, yh, X1 ? yh1 : NULL, e, c->M[0], c->M[1], c->cst, c->M[2], c->M[3], c->M[4],
                        c->ss, y, y1);
        return;
    }
    pydyn_c_matmul(q, q, N, Qc, c0, c1, z, z0, z1, e);
    minus_ss(n, N, X, ssv, byrow, yh);
    if (X1) minus_ss(n, N, X1, ssv, byrow, yh1);
    bint s0 = byrow ? N : 1, s1 = byrow ? 1 : n;
    pydyn_lssi2_np(c, yh, s0, s1, X1 ? yh1 : NULL, s0, s1, e, N, 1, y, y1);
}

/* PE = Y[rows] - y[mf1]; lnw = -0.5 * (cst + sum(PE * (H \ PE))).  H: p x p, strides in elements.  *dfac = max(lnw).
 * 0: done; 1: NaN, a singular matrix or a warning of the condition number (Python repeats the step).  work: 2 p N */
CLONES FAST
static double finish_lnw(bint p, bint N, double cst, const double *restrict S, double *restrict lnw)
{
    for (bint j = 0; j < N; j++) lnw[j] = S[j];
    for (bint i = 1; i < p; i++) for (bint j = 0; j < N; j++) lnw[j] = lnw[j] + S[i * N + j];
    for (bint j = 0; j < N; j++) lnw[j] = -0.5 * (cst + lnw[j]);
    double top = lnw[0];
    int nan = 0;
    for (bint j = 0; j < N; j++) { nan |= lnw[j] != lnw[j]; top = lnw[j] > top ? lnw[j] : top; }
    return nan ? NAN : top;
}

int pydyn_pf_weigh(int octave, bint p, bint N, const double *Y, const double *y, bint y0, bint y1, const int64_t *mf1, const double *H,
                   bint h0, bint h1, double cst, double *work, double *lnw, double *dfac)
{
    double *PE = work, *S = work + p * N, rc[2];
    if (p < 1 || N < 2) return 1;
    for (bint i = 0; i < p; i++) {
        const double *r = y + mf1[i] * y0;
        for (bint j = 0; j < N; j++) PE[i * N + j] = Y[i] - r[j * y1];
    }
    if (p == 1) {
        const double h = H[0];
        for (bint j = 0; j < N; j++) S[j] = PE[j] * (PE[j] / h);
    } else if (octave) {
        double *X = (double *)malloc(sizeof(double) * (size_t)(p * N));
        if (!X) return 1;
        for (bint i = 0; i < p; i++) for (bint j = 0; j < N; j++) X[j * p + i] = PE[i * N + j];
        int k = pydyn_oct_solve((int)p, (int)N, (const char *)H, 8 * h0, 8 * h1, 0, -1, X, rc);
        if (k == 0) for (bint i = 0; i < p; i++) for (bint j = 0; j < N; j++) S[i * N + j] = PE[i * N + j] * X[j * p + i];
        free(X);
        if (k) return 1;
    } else {
        if (pydyn_np_solve((int)p, (int)N, H, h0, h1, PE, N, 1, S)) return 1;
        for (bint j = 0; j < p * N; j++) S[j] = PE[j] * S[j];
    }
    *dfac = finish_lnw(p, N, cst, S, lnw);
    return isfinite(*dfac) ? 0 : 1;
}

/* Octave mode: wtilde = w * exp(lnw - dfac) with the C library's exp; the sum in order; w = wtilde / sum (out).  Returns the sum. */
double pydyn_pf_weights(bint N, const double *w, const double *lnw, double dfac, double *out)
{
    double s = 0.0;
    for (bint j = 0; j < N; j++) out[j] = w[j] * exp(lnw[j] - dfac);
    for (bint j = 0; j < N; j++) s = j ? s + out[j] : out[0];
    for (bint j = 0; j < N; j++) out[j] = out[j] / s;
    return s;
}

/* Kitagawa's resampling: idx[i] = the first j with (i + u) / N <= w[0] + ... + w[j] (0-based).  1: a negative weight, a NaN or an index
 * out of bound (Python repeats the step and gives the error). */
int pydyn_pf_kitagawa(bint N, const double *w, double u, int64_t *idx)
{
    if (N < 1 || !(u >= 0.0) || !(w[0] >= 0.0)) return 1;
    double c = w[0], d = (double)N;
    bint j = 0;
    for (bint i = 0; i < N; i++) {
        const double r = ((double)i + u) / d;
        while (!(c >= r)) {
            if (++j >= N || !(w[j] >= 0.0)) return 1;
            c = c + w[j];
        }
        idx[i] = j;
    }
    for (j++; j < N; j++) if (!(w[j] >= 0.0)) return 1;
    return 0;
}

/* X (n x N, by columns) = y[rows][:, idx]  (y: strides y0, y1) */
void pydyn_pf_gather(bint n, bint N, const double *y, bint y0, bint y1, const int64_t *rows, const int64_t *idx, double *X)
{
    for (bint j = 0; j < N; j++) {
        const double *s = y + idx[j] * y1;
        for (bint i = 0; i < n; i++) X[j * n + i] = s[rows[i] * y0];
    }
}

/* ------------------------------------------------------------------------------------------------ random numbers */
/* n words of the Mersenne Twister MT19937 (key[624], *pos: numpy's state), as numpy's MT19937.random_raw(n); the state moves on.  out NULL: only
 * the state */
CLONES FAST
static void mt_next(uint32_t *restrict k)
{
#define MT_(a_, b_) ((((a_) & 0x80000000u) | ((b_) & 0x7fffffffu)) >> 1) ^ (-((b_) & 1u) & 0x9908b0dfu)
    for (int i = 0; i < 227; i++) k[i] = k[i + 397] ^ MT_(k[i], k[i + 1]);
    for (int i = 227; i < 454; i++) k[i] = k[i - 227] ^ MT_(k[i], k[i + 1]);
    for (int i = 454; i < 623; i++) k[i] = k[i - 227] ^ MT_(k[i], k[i + 1]);
    k[623] = k[396] ^ MT_(k[623], k[0]);
}

CLONES FAST
static void mt_temper(int n, const uint32_t *restrict k, uint64_t *restrict out)
{
    for (int i = 0; i < n; i++) {
        uint32_t y = k[i];
        y ^= y >> 11; y ^= (y << 7) & 0x9d2c5680u; y ^= (y << 15) & 0xefc60000u; y ^= y >> 18;
        out[i] = y;
    }
}

void pydyn_mt_words(uint32_t *key, int64_t *pos, int64_t n, uint64_t *out)
{
    while (n > 0) {
        if (*pos >= 624) { mt_next(key); *pos = 0; }
        int k = (int)(624 - *pos < n ? 624 - *pos : n);
        if (out) { mt_temper(k, key + *pos, out); out += k; }
        *pos += k; n -= k;
    }
}

/* ------------------------------------------------------------------------------------------------ triangular systems and square roots */
/* scipy.linalg.solve_triangular(A, B, lower=..) for A n x n with strides in elements, f: A.flags.f_contiguous (scipy then hands A itself to
 * dtrtrs, else its transpose).  B: n x nrhs by columns, overwritten.  a: room for n n.  Returns dtrtrs's info */
static int sp_trtrs(int n, int nrhs, const double *A, bint a0, bint a1, int f, int lower, double *B, double *a)
{
    int info = 0;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) a[f ? j * n + i : i * n + j] = A[i * a0 + j * a1];
    pydyn_scipy_trtrs(lower == f ? "L" : "U", f ? "N" : "T", n, nrhs, a, B, &info);
    return info;
}

/* The solutions of S[k] x = B[k] (S: K x n x n with strides in elements, lower triangles; B, X: K x n by rows), one dtrtrs each.
 * 1: a singular matrix (Python repeats the step and gives the error) */
int pydyn_trtrs_stack(bint K, int n, const double *S, bint sk, bint s0, bint s1, int f, const double *B, double *X)
{
    double *a = (double *)malloc(sizeof(double) * (size_t)(n * n + 1));
    int bad = !a;
    memcpy(X, B, sizeof(double) * (size_t)(K * n));
    for (bint k = 0; k < K && !bad; k++) bad = sp_trtrs(n, 1, S + k * sk, s0, s1, f, 1, X + k * n, a) != 0;
    free(a);
    return bad;
}

/* numpy's pairwise sum of n contiguous numbers */
static double np_pairwise(bint n, const double *a)
{
    if (n < 8) {
        double r = -0.0;
        for (bint i = 0; i < n; i++) r += a[i];
        return r;
    }
    if (n <= 128) {
        double r[8];
        bint i;
        for (i = 0; i < 8; i++) r[i] = a[i];
        for (i = 8; i < n - (n % 8); i += 8) for (int j = 0; j < 8; j++) r[j] += a[i + j];
        double s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) s += a[i];
        return s;
    }
    bint n2 = n / 2;
    n2 -= n2 % 8;
    return np_pairwise(n2, a) + np_pairwise(n - n2, a + n2);
}

/* nonlinear_filters._gm_likelihood: out[k, j] = sum(foo ** 2) with foo = S[:, :, k] \ (X[:, j] - mu[:, k]) (_mldivide) for the M components
 * and the nov columns of X; n > 1.  Strides in elements.  1: a matrix that is not triangular (or has a NaN) or is singular */
int pydyn_gm_quad(bint M, int n, bint nov, const double *S, bint s0, bint s1, bint sk, int f, const double *mu, bint m0, bint mk,
                  const double *X, bint x0, bint x1, double *out)
{
    double *a = (double *)malloc(sizeof(double) * ((size_t)n * (size_t)n + (size_t)n * (size_t)nov + 1)), *B = a + (size_t)n * n;
    int bad = !a;
    for (bint k = 0; k < M && !bad; k++) {
        const double *s = S + k * sk;
        int lo = 1, up = 1;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                const double v = s[i * s0 + j * s1];
                if (v != v) bad = 1;
                if (v != 0.0) { if (j > i) lo = 0; else if (j < i) up = 0; }
            }
        if (bad || !(lo || up)) { bad = 1; break; }
        for (bint j = 0; j < nov; j++) for (int i = 0; i < n; i++) B[j * n + i] = X[i * x0 + j * x1] - mu[i * m0 + k * mk];
        if (sp_trtrs(n, (int)nov, s, s0, s1, f, lo, B, a)) { bad = 1; break; }
        for (bint j = 0; j < nov; j++) {
            double *b = B + j * n;
            for (int i = 0; i < n; i++) b[i] = b[i] * b[i];
            out[k * nov + j] = 0.0 + np_pairwise(n, b);
        }
    }
    free(a);
    return bad;
}

/* nonlinear_filters_corrected._triangular_factor of one matrix A (k x m, k >= m): R = numpy.linalg.qr(A, mode="r") (dgeqrf of the
 * column-major copy, the work space LAPACK asks for), R * where(diag(R) < 0, -1, 1)[:, None].  R: m x m by rows. */
typedef void (*geqrf_t)(bint *, bint *, double *, bint *, double *, double *, bint *, bint *);
static geqrf_t f_geqrf;
void pydyn_set_geqrf(void *f) { f_geqrf = (geqrf_t)f; }

int pydyn_np_qr_factor(bint k, bint m, const double *A, bint a0, bint a1, double *R)
{
    if (k < m || m < 1) return 1;
    double q, *a = NULL, *w;
    bint lw = -1, info = 0;
    f_geqrf(&k, &m, &q, &k, &q, &q, &lw, &info);
    lw = (bint)q > m ? (bint)q : m;
    if (info || !(a = (double *)malloc(sizeof(double) * (size_t)(k * m + m + lw)))) return 1;
    w = a + k * m;
    for (bint j = 0; j < m; j++) for (bint i = 0; i < k; i++) a[j * k + i] = A[i * a0 + j * a1];
    f_geqrf(&k, &m, a, &k, w, w + m, &lw, &info);
    for (bint i = 0; i < m && !info; i++) {
        const double s = a[i * k + i] < 0 ? -1.0 : 1.0;
        for (bint j = 0; j < m; j++) R[i * m + j] = (j < i ? 0.0 : a[j * k + i]) * s;
    }
    free(a);
    return info != 0;
}

/* ------------------------------------------------------------------------------------------------ Gaussian filters (default mode) */
static int finite_all(bint k, const double *x) { for (bint i = 0; i < k; i++) if (!isfinite(x[i])) return 0; return 1; }

/* nonlinear_filters_corrected._joint_update for wc >= 0, r + p <= K + p: dO (p x K) and dZ (K x r or r x K, strides z0 along the
 * components, z1 along the nodes), L lower triangular with L L' = Hi.  Rq ((p + r) x (p + r), by rows): the triangular factor, whose
 * transpose holds F, C and S; cu (r) = C @ u; *uu = u @ u.  1: Python repeats the step.  work: (K + p)(p + r) + p p + p */
static int joint_update(bint p, bint r, bint K, const double *dO, const double *dZ, bint z0, bint z1, const double *wc, const double *L,
                        bint l0, bint l1, const double *err, double *Rq, double *cu, double *uu, double *work)
{
    bint c = p + r;
    double *big = work, *a = big + (K + p) * c, *u = a + p * p;
    if (K < r || !finite_all(p * K, dO) || !finite_all(p, err)) return 1;
    for (bint k = 0; k < K; k++) {
        if (!(wc[k] >= 0)) return 1;
        const double sw = sqrt(wc[k]);
        for (bint i = 0; i < p; i++) big[k * c + i] = dO[i * K + k] * sw;
        for (bint i = 0; i < r; i++) {
            const double z = dZ[i * z0 + k * z1];
            if (!isfinite(z)) return 1;
            big[k * c + p + i] = z * sw;
        }
    }
    for (bint i = 0; i < p; i++) for (bint j = 0; j < c; j++) big[(K + i) * c + j] = j < p ? L[j * l0 + i * l1] : 0.0;
    if (pydyn_np_qr_factor(K + p, c, big, c, 1, Rq) || !finite_all(c * c, Rq)) return 1;
    for (bint i = 0; i < p; i++) if (!(Rq[i * c + i] > 0)) return 1;
    memcpy(u, err, sizeof(double) * (size_t)p);
    if (sp_trtrs((int)p, 1, Rq, 1, c, p == 1, 1, u, a)) return 1;                    /* F = Rq[:p, :p]' */
    pydyn_c_matmul(r, p, 1, Rq + p, 1, c, u, 1, 0, cu);
    pydyn_c_matmul(1, p, 1, u, 0, 1, u, 1, 0, uu);
    return 0;
}

int pydyn_joint_update(bint p, bint r, bint K, const double *dO, const double *dZ, bint z0, bint z1, const double *wc, const double *L,
                       bint l0, bint l1, const double *err, double *Rq, double *cu, double *uu)
{
    double *w = (double *)malloc(sizeof(double) * (size_t)((K + p) * (p + r) + p * p + p));
    int st = w ? joint_update(p, r, K, dO, dZ, z0, z1, wc, L, l0, l1, err, Rq, cu, uu, w) : 1;
    free(w);
    return st;
}

/* what one period of _gaussian_step takes (_ckernel.py, GaussianStep) */
typedef struct {
    const ctx_t *c;                                     /* N = K nodes; the layouts are those of arrays by rows */
    const double *ssv, *Lq; bint q0, q1;
    const int64_t *mf0;
} gs_t;

/* y (m x K) = the law of motion at the states mean + S @ z[:n] and the shocks Lq @ z[n:] (z: r x K, strides z0, z1).  t: (n + q) K */
static void gs_law(const gs_t *g, const double *mean, const double *S, bint s0, bint s1, const double *z, bint z0, bint z1, double *y, double *t)
{
    bint n = g->c->n, q = g->c->q, K = g->c->N;
    double *e = t + n * K;
    pydyn_c_matmul(n, n, K, S, s0, s1, z, z0, z1, t);
    for (bint i = 0; i < n; i++) for (bint k = 0; k < K; k++) t[i * K + k] = (mean[i] + t[i * K + k]) - g->ssv[i];
    pydyn_c_matmul(q, q, K, g->Lq, g->q0, g->q1, z + n * z0, z0, z1, e);
    pydyn_lssi2_np(g->c, t, K, 1, NULL, 0, 0, e, K, 1, y, NULL);
}

/* The proposal: x (r x K) the nodes, w, wc their weights; Y (p) and rows (p) the observed series.  mu (r); Rq as in joint_update */
int pydyn_gs_propose(const gs_t *g, const double *mean, const double *S, bint s0, bint s1, const double *x, bint x0, bint x1,
                     const double *w, const double *wc, bint p, const double *Y, const int64_t *rows, const double *L, bint l0, bint l1,
                     double *mu, double *Rq)
{
    bint n = g->c->n, q = g->c->q, K = g->c->N, m = g->c->m, r = n + q;
    double *b = (double *)malloc(sizeof(double) * (size_t)((m + r + p + r) * K + 2 * p + 2 * r + (K + p) * (p + r) + p * p + p));
    if (!b) return 1;
    double *y = b, *t = y + m * K, *O = t + r * K, *dZ = O + p * K, *om = dZ + r * K, *err = om + p, *zm = err + p, *cu = zm + r, *work = cu + r, uu;
    gs_law(g, mean, S, s0, s1, x, x0, x1, y, t);
    for (bint i = 0; i < p; i++) memcpy(O + i * K, y + rows[i] * K, sizeof(double) * (size_t)K);
    pydyn_c_matmul(r, K, 1, x, x0, x1, w, 1, 0, zm);
    pydyn_c_matmul(p, K, 1, O, K, 1, w, 1, 0, om);
    for (bint i = 0; i < p; i++) { err[i] = Y[i] - om[i]; for (bint k = 0; k < K; k++) O[i * K + k] -= om[i]; }
    for (bint i = 0; i < r; i++) for (bint k = 0; k < K; k++) dZ[i * K + k] = x[i * x0 + k * x1] - zm[i];
    int st = joint_update(p, r, K, O, dZ, K, 1, wc, L, l0, l1, err, Rq, cu, &uu, work);
    for (bint i = 0; i < r && !st; i++) {
        mu[i] = zm[i] + cu[i];
        if (!(Rq[(p + i) * (p + r) + p + i] > 0)) st = 1;
    }
    free(b);
    return st;
}

/* The weights: z = mu + R @ x with R = Rq[p:, p:]'; lw = -0.5 (sum(u u) + sum(z z) - sum(x x) + cst) + ld with u = L \ (Y - y[rows]),
 * *top its largest element; X (n x K) = the states */
int pydyn_gs_weigh(const gs_t *g, const double *mean, const double *S, bint s0, bint s1, const double *x, bint x0, bint x1,
                   const double *mu, const double *Rq, bint p, const double *Y, const int64_t *rows, const double *L, bint l0, bint l1, int lf,
                   double cst, double ld, double *lw, double *top, double *X)
{
    bint n = g->c->n, q = g->c->q, K = g->c->N, m = g->c->m, r = n + q;
    double *b = (double *)malloc(sizeof(double) * (size_t)((m + 2 * r + p) * K + p * p + r));
    if (!b) return 1;
    double *y = b, *t = y + m * K, *z = t + r * K, *u = z + r * K, *a = u + p * K, *c = a + p * p;
    pydyn_c_matmul(r, r, K, Rq + p * (p + r) + p, 1, p + r, x, x0, x1, z);
    for (bint i = 0; i < r; i++) for (bint k = 0; k < K; k++) z[i * K + k] = mu[i] + z[i * K + k];
    gs_law(g, mean, S, s0, s1, z, K, 1, y, t);
    for (bint k = 0; k < K; k++) for (bint i = 0; i < p; i++) u[k * p + i] = Y[i] - y[rows[i] * K + k];
    int st = sp_trtrs((int)p, (int)K, L, l0, l1, lf, 1, u, a) != 0;
    for (bint k = 0; k < K && !st; k++) {
        double zz = 0.0, uu, xx;
        for (bint i = 0; i < r; i++) zz += z[i * K + k] * z[i * K + k];
        for (bint i = 0; i < p; i++) u[k * p + i] *= u[k * p + i];
        uu = 0.0 + np_pairwise(p, u + k * p);
        for (bint i = 0; i < r; i++) c[i] = x[i * x0 + k * x1] * x[i * x0 + k * x1];
        xx = 0.0 + np_pairwise(r, c);
        lw[k] = -0.5 * (((uu + zz) - xx) + cst) + ld;
        if (lw[k] != lw[k]) st = 1;
        *top = k == 0 || lw[k] > *top ? lw[k] : *top;
    }
    if (!st && !isfinite(*top)) st = 1;
    for (bint i = 0; i < n && !st; i++) memcpy(X + i * K, y + g->mf0[i] * K, sizeof(double) * (size_t)K);
    free(b);
    return st;
}

/* _moments of X (n x K by rows) with weights w >= 0: mean (n) and the transposed root Rq (n x n by rows) */
int pydyn_gs_moments(bint n, bint K, const double *X, const double *w, double *mean, double *Rq)
{
    double *b = K < n ? NULL : (double *)malloc(sizeof(double) * (size_t)(n * K));
    if (!b) return 1;
    int st = 0;
    pydyn_c_matmul(n, K, 1, X, K, 1, w, 1, 0, mean);
    for (bint k = 0; k < K && !st; k++) {
        const double s = sqrt(w[k]);
        if (!(w[k] >= 0)) st = 1;
        for (bint i = 0; i < n; i++) {
            const double d = X[i * K + k] - mean[i];
            if (!isfinite(d)) st = 1;
            b[k * n + i] = d * s;
        }
    }
    if (!st) st = pydyn_np_qr_factor(K, n, b, n, 1, Rq);
    free(b);
    return st;
}
