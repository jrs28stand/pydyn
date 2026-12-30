/* This file is part of pydyn.
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published
 * by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed WITHOUT ANY
 * WARRANTY; see the GNU General Public License (file LICENSE) for details.
 *
 * One period of the law of motion at order 3 and above for all the particles, where reflapack.regroup() allows another order of the same
 * sums (pydyn/_pfold.py makes the tables; Dynare's local_state_space_iteration_3 and _k, which it replaces, take one particle at a time).
 * B particles at a time; Z has one row per term (a state, a shock, a product of them), its B values side by side.  A product is made
 * from two terms made before.  The terms nothing else is made from are not kept: they come in groups of LEAF, each followed by its
 * matrix product.  The memory needed does not depend on the number of particles. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef void (*pfo_gemm_t)(int, int, int, int64_t, int64_t, int64_t, double, const double *, int64_t, const double *, int64_t, double,
                           double *, int64_t);

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__linux__)
#define CLONES __attribute__((target_clones("avx512f", "avx2", "default"), optimize("O3")))
#else
#define CLONES
#endif

#define LEAF 64

/* rows lo..hi-1 of the terms: t[0] t[1], or t[0] t[1] + t[2] t[3] */
CLONES static void make(int64_t lo, int64_t hi, int64_t nin, const int64_t *terms, int64_t B, int64_t b, const double *Z, double *out)
{
    for (int64_t r = lo; r < hi; r++, out += B) {
        const int64_t *t = terms + 4 * (r - nin);
        const double *restrict p = Z + t[0] * B, *restrict q = Z + t[1] * B;
        double *restrict o = out;
        if (t[2] < 0)
            for (int64_t i = 0; i < b; i++) o[i] = p[i] * q[i];
        else {
            const double *restrict c = Z + t[2] * B, *restrict d = Z + t[3] * B;
            for (int64_t i = 0; i < b; i++) o[i] = p[i] * q[i] + c[i] * d[i];
        }
    }
}

/* y = ss + (d1 + d2 + d3), then ss added to d1, d2 and d3 */
CLONES static void add_up(int64_t b, double ss, double *restrict y, double *restrict d1, double *restrict d2, double *restrict d3)
{
    for (int64_t i = 0; i < b; i++) {
        y[i] = ss + (d1[i] + d2[i] + d3[i]);
        d1[i] += ss;
        d2[i] += ss;
        d3[i] += ss;
    }
}

/* 0 if all are finite, NaN otherwise */
CLONES static double check(int64_t b, const double *x)
{
    double s = 0.0;
    int64_t i = 0;
    double v[8] = {0.0};
    for (; i + 8 <= b; i += 8)
        for (int k = 0; k < 8; k++) v[k] += 0.0 * x[i + k];
    for (; i < b; i++) s += 0.0 * x[i];
    for (int k = 0; k < 8; k++) s += v[k];
    return s;
}

/* X (n x N) and E (q x N): the states, from which ``shift`` is taken, and the shocks, element (i, p) at
 * X[i * x0 + p * x1].  nz terms: X, E, then those of ``terms``; the
 * first ``kept`` ones are used in others.  njobs products: job k adds G[k] (m x len, by rows) times the len = job[3 k + 2] terms
 * from job[3 k + 1] on to the block of m rows number job[3 k] of the result (m x N by rows, ``out``), which starts
 * at cst.  pruned: out has the blocks d1, d2, d3 and y (m x N) is made from them.  Returns 1; 0 without memory or when a number is not
 * finite. */
int pydyn_pfold(void *gemm_, int64_t N, int64_t B, int64_t m, int64_t n, const double *X, int64_t x0, int64_t x1, const double *shift,
                int64_t q, const double *E, int64_t e0, int64_t e1, int64_t nz, int64_t kept, const int64_t *terms, int64_t njobs, const int64_t *job,
                const double *const *G, int64_t blocks, const double *cst, const double *ss, double *out, double *y)
{
    pfo_gemm_t gemm = (pfo_gemm_t)gemm_;
    int64_t nin = n + q;
    double *Z = (double *)malloc(sizeof(double) * ((kept + LEAF) * B + 1));
    if (!Z) return 0;
    double *leaf = Z + kept * B, bad = 0.0;
    for (int64_t lo = 0; lo < N && bad == 0.0; lo += B) {
        int64_t b = N - lo < B ? N - lo : B;
        for (int64_t i = 0; i < n; i++)
            for (int64_t p = 0; p < b; p++) Z[i * B + p] = X[i * x0 + (lo + p) * x1] - shift[i];
        for (int64_t i = 0; i < q; i++)
            for (int64_t p = 0; p < b; p++) Z[(n + i) * B + p] = E[i * e0 + (lo + p) * e1];
        for (int64_t i = 0; i < nin; i++) bad += check(b, Z + i * B);
        make(nin, kept, nin, terms, B, b, Z, Z + nin * B);
        for (int64_t i = 0; i < blocks * m; i++)
            for (int64_t p = 0; p < b; p++) out[i * N + lo + p] = cst[i];
        for (int64_t a = 0; a < nz; ) {                        /* the kept terms, then the others in groups */
            int64_t e = a == 0 ? kept : a + LEAF < nz ? a + LEAF : nz;
            const double *z = a == 0 ? Z : leaf;
            if (a) make(a, e, nin, terms, B, b, Z, leaf);
            for (int64_t k = 0; k < njobs; k++) {
                int64_t s = job[3 * k + 1], len = job[3 * k + 2], f = s > a ? s : a, l = s + len < e ? s + len : e;
                if (f < l)
                    gemm(102, 111, 111, b, m, l - f, 1.0, z + (f - a) * B, B, G[k] + (f - s), len, 1.0, out + job[3 * k] * m * N + lo, N);
            }
            a = e;
        }
        if (y)
            for (int64_t i = 0; i < m; i++) {
                double *d = out + i * N + lo;
                add_up(b, ss[i], y + i * N + lo, d, d + m * N, d + 2 * m * N);
            }
        for (int64_t i = 0; i < m; i++) bad += check(b, (y ? y : out) + i * N + lo);
    }
    free(Z);
    return bad == 0.0;
}

/* lower Cholesky factor of the n x n matrix A (lower triangle, by rows) in place; 0 if it is not positive definite */
static int chol(int64_t n, double *A)
{
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j <= i; j++) {
            double s = A[i * n + j];
            for (int64_t k = 0; k < j; k++) s -= A[i * n + k] * A[j * n + k];
            if (j < i) A[i * n + j] = s / A[j * n + j];
            else {
                if (!(s > 0.0) || s * 0.0 != 0.0) return 0;
                A[i * n + i] = sqrt(s);
            }
        }
    }
    return 1;
}

/* nonlinear_filters_corrected._propose for N particles with K nodes each: the Gaussian approximation of the q innovations given p
 * observables.  O (p x N K): element (a, j K + k) at O[a * o0 + (j K + k) * o1]; x (q x K x (stacks: N or 1)): element (b, k, j) at
 * x[b * x0 + k * x1 + j * x2]; Hi (p x p): the covariance of the measurement errors; cst = p log(2 pi).  mu (q x N by rows), R (N x q x q, lower triangular), ld (N).  Returns 0, or 1 if a
 * covariance matrix is not positive definite or a number is not finite: Python then does all of it. */
CLONES int pydyn_cpf_propose(int64_t p, int64_t q, int64_t K, int64_t N, const double *O, int64_t o0, int64_t o1, const double *x, int64_t x0,
                             int64_t x1, int64_t x2, int64_t stacks, const double *w, const double *wc, const double *y, const double *Hi, double cst,
                             double *mu, double *R, double *ld)
{
    double *buf = (double *)malloc(sizeof(double) * ((size_t)(p + q) * K + (p + 1) * K + p + q + p * p + p * q + p + q * q + 1));
    if (!buf) return 1;
    double *dO = buf, *dZ = dO + p * K, *wO = dZ + q * K, *tmp = wO + p * K, *om = tmp + K, *zm = om + p, *F = zm + q, *A = F + p * p;
    double *u = A + p * q, *W0 = u + p;
    int bad = 0;
    for (int64_t j = 0; j < N && !bad; j++) {
        if (j == 0 || stacks > 1) {
            for (int64_t b = 0; b < q; b++) {
                const double *z = x + b * x0 + (stacks > 1 ? j : 0) * x2;
                double s = 0.0;
                for (int64_t k = 0; k < K; k++) s += w[k] * z[k * x1];
                zm[b] = s;
                for (int64_t k = 0; k < K; k++) dZ[b * K + k] = z[k * x1] - s;
            }
            for (int64_t b = 0; b < q; b++) {
                for (int64_t k = 0; k < K; k++) tmp[k] = dZ[b * K + k] * wc[k];
                for (int64_t c = 0; c <= b; c++) {
                    double s = 0.0;
                    for (int64_t k = 0; k < K; k++) s += tmp[k] * dZ[c * K + k];
                    W0[b * q + c] = s;
                }
            }
        }
        for (int64_t a = 0; a < p; a++) {
            const double *o = O + a * o0 + j * K * o1;
            double s = 0.0;
            for (int64_t k = 0; k < K; k++) s += w[k] * o[k * o1];
            om[a] = s;
            for (int64_t k = 0; k < K; k++) {
                dO[a * K + k] = o[k * o1] - s;
                wO[a * K + k] = dO[a * K + k] * wc[k];
            }
        }
        for (int64_t a = 0; a < p; a++) {
            for (int64_t c = 0; c <= a; c++) {
                double s = 0.0;
                for (int64_t k = 0; k < K; k++) s += wO[a * K + k] * dO[c * K + k];
                F[a * p + c] = s + Hi[a * p + c];
            }
            for (int64_t b = 0; b < q; b++) {
                double s = 0.0;
                for (int64_t k = 0; k < K; k++) s += wO[a * K + k] * dZ[b * K + k];
                A[a * q + b] = s;
            }
        }
        if (!chol(p, F)) { bad = 1; break; }
        double uu = 0.0, sl = 0.0;
        for (int64_t a = 0; a < p; a++) {                                            /* A = F \ A, u = F \ (y - om) */
            double e = y[a] - om[a], d = F[a * p + a];
            for (int64_t c = 0; c < a; c++) {
                double f = F[a * p + c];
                e -= f * u[c];
                for (int64_t b = 0; b < q; b++) A[a * q + b] -= f * A[c * q + b];
            }
            u[a] = e / d;
            for (int64_t b = 0; b < q; b++) A[a * q + b] /= d;
            uu += u[a] * u[a];
            sl += log(d);
        }
        double *Rj = R + j * q * q;
        for (int64_t b = 0; b < q; b++) {
            double s = zm[b];
            for (int64_t a = 0; a < p; a++) s += A[a * q + b] * u[a];
            mu[b * N + j] = s;
            if (s * 0.0 != 0.0) bad = 1;
            for (int64_t c = 0; c < q; c++) {
                double v = 0.0;
                if (c <= b) {
                    v = W0[b * q + c];
                    for (int64_t a = 0; a < p; a++) v -= A[a * q + b] * A[a * q + c];
                }
                Rj[b * q + c] = v;
            }
        }
        if (!chol(q, Rj)) bad = 1;
        ld[j] = -0.5 * (cst + uu) - sl;
        if (ld[j] * 0.0 != 0.0) bad = 1;
    }
    free(buf);
    return bad;
}

/* pydyn.third_order._Contraction: the entries of a sparse symmetric tensor times one matrix per index, last index first.
 * first:  t[row[e], :] += v[src[e]] z[col[e], :]                 (t: rows x m, zero before)
 * step:   out[pos[l] w + a, :] += z[col[l], a] t[l, :]           (t: count x m, out: groups w x m, zero before) */
void pydyn_contract_first(int64_t count, const int64_t *row, const int64_t *col, const int64_t *src, const double *v, const double *z, int64_t m,
                          double *restrict t)
{
    for (int64_t e = 0; e < count; e++) {
        const double x = v[src[e]], *b = z + col[e] * m;
        double *restrict o = t + row[e] * m;
        if (x != 0.0) for (int64_t j = 0; j < m; j++) o[j] += x * b[j];
    }
}

void pydyn_contract_step(int64_t count, const int64_t *pos, const int64_t *col, const double *z, int64_t w, const double *t, int64_t m, double *restrict out)
{
    for (int64_t l = 0; l < count; l++) {
        const double *b = z + col[l] * w, *x = t + l * m;
        double *restrict o = out + pos[l] * w * m;
        for (int64_t a = 0; a < w; a++, o += m) {
            const double y = b[a];
            if (y != 0.0) for (int64_t j = 0; j < m; j++) o[j] += y * x[j];
        }
    }
}
