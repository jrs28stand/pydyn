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
