/* This file is part of pydyn.
 *
 * Compiled loops of the news-shock method for occasionally binding constraints: pydyn.obc.solve_active_set_batch (the linear
 * complementarity problem of many simulated states), pydyn.obc_regime_ho.HigherOrderRegime._guess_verify_many (regime formulation) and
 * the search for likely shocks of the particle filter (pydyn.obc_pf._sides).
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as
 * published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is
 * distributed WITHOUT ANY WARRANTY; see the GNU General Public License (file LICENSE) for details.
 *
 * Used where reflapack.regroup() allows another order of the same sums: the iterations, their starts, tolerances and limits are those of
 * the Python code, which stays as definition and fall-back; the last digits are not. */
#include <math.h>
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__linux__)
#include <immintrin.h>
#define BITS_AVX2 1
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize ("O3")
#if defined(__x86_64__) && defined(__linux__)
#define CLONES __attribute__((target_clones("avx2", "default")))
#endif
#endif
#ifndef CLONES
#define CLONES
#endif

#define SQRT1_2 0.70710678118654752440
typedef int64_t bint;
typedef void (*gesv_t)(bint *, bint *, double *, bint *, bint *, double *, bint *, bint *);
static gesv_t f_gesv;
void pydyn_obc_set(void *gesv) { f_gesv = (gesv_t)gesv; }

static void *xmalloc(size_t k) { void *p = malloc(k ? k : 1); if (!p) abort(); return p; }

#define PIVOT_RTOL 1e-10
#define COND_MAX 1e4
enum { WORDS = 4, SEEN = 64 };
typedef struct { uint64_t w[WORDS]; } key_t_;

/* the factor of a guessed set: kind 0 singular, 1 the operator -A^-1 (by columns), 2 A itself (ill-conditioned: solved afresh) */
struct piece;
typedef struct { key_t_ key; int used, kind, n; int *ix; double *op; struct piece *piece; } fac_t;      /* piece: see the particle filter's search */

/* M: nr x ns by columns (LCP: gap rows, wedges).  Regime formulation: M holds [R; Wcv], occ/cond the test of OccBin */
typedef struct {
    int nr, ns, T, N, nb, k, regime;                     /* regime: T, N periods, nb wedge blocks, k condition variables */
    double *M, scale;
    fac_t *tab; int cap, n; size_t bytes;
    void *occ; int *cvmap;                               /* pydyn_occ_new object and its columns among the k variables */
    double *ys;                                          /* steady state of the k condition variables */
    double *w1, *w2, *w3; bint *piv;
    /* regime formulation with conditions that are affine in the variables: function f of the path is f0[f] + the sum over v of cf[f k + v] x_v
     * (x in deviations); constraint j binds (relaxes) where sb[j] (sr[j]) times function fb[j] (fr[j]) is negative; fr = -1: where it does not bind.
     * MD: the wedges' effect on the functions (nf N x ns, by columns); tie: values closer to zero are left to the conditions as written */
    int nc, nf, fb[3], fr[3]; double sb[3], sr[3], *cf, *f0, *tie, *MD, *d;
    struct piece *piece0; uint64_t tag; int hold;        /* the piece of the empty set, what the pieces belong to; hold: the table must not be emptied */
} lcp_t;

int pydyn_occ_conditions(void *o, int L, const double *z, int ldz, const int *map, uint8_t *bind, uint8_t *rel, double *eb, double *er);

lcp_t *pydyn_obc_new(int nr, int ns, const double *M, double scale, int regime, int T, int N, int nb, int k, void *occ, const int *cvmap,
                     const double *ys, int ncv)
{
    lcp_t *o = (lcp_t *)calloc(1, sizeof(lcp_t));
    if (!o) abort();
    o->nr = nr; o->ns = ns; o->scale = scale; o->regime = regime; o->T = T; o->N = N; o->nb = nb; o->k = k; o->occ = occ;
    o->M = (double *)xmalloc(sizeof(double) * (size_t)nr * (size_t)ns);
    for (int i = 0; i < nr; i++) for (int j = 0; j < ns; j++) o->M[(size_t)j * (size_t)nr + (size_t)i] = M[(size_t)i * (size_t)ns + (size_t)j];
    o->cap = 1024;
    o->tab = (fac_t *)calloc((size_t)o->cap, sizeof(fac_t));
    if (!o->tab) abort();
    size_t s = (size_t)ns;
    o->w1 = (double *)xmalloc(sizeof(double) * (2 * s * s + 2 * s + 2 * (size_t)nr + (size_t)(N * (k + 2)) + 16));
    o->w2 = o->w1 + s * s; o->w3 = o->w2 + s * s;
    o->piv = (bint *)xmalloc(sizeof(bint) * (s + 1));
    if (regime) {
        o->cvmap = (int *)xmalloc(sizeof(int) * (size_t)ncv); memcpy(o->cvmap, cvmap, sizeof(int) * (size_t)ncv);
        o->ys = (double *)xmalloc(sizeof(double) * (size_t)k); memcpy(o->ys, ys, sizeof(double) * (size_t)k);
    }
    return o;
}

static void forget_pieces(lcp_t *o)
{
    for (int i = 0; i < o->cap; i++) if (o->tab[i].used) { free(o->tab[i].piece); o->tab[i].piece = NULL; }
    free(o->piece0); o->piece0 = NULL; o->tag = 0;
}

static void clear(lcp_t *o)
{
    forget_pieces(o);
    for (int i = 0; i < o->cap; i++) if (o->tab[i].used) { free(o->tab[i].ix); free(o->tab[i].op); }
    memset(o->tab, 0, sizeof(fac_t) * (size_t)o->cap);
    o->n = 0; o->bytes = 0;
}

void pydyn_obc_free(lcp_t *o)
{
    if (!o) return;
    clear(o);
    free(o->tab); free(o->M); free(o->w1); free(o->piv); free(o->cvmap); free(o->ys); free(o->cf); free(o->MD); free(o);
}

void pydyn_obc_affine(lcp_t *o, int nc, int nf, const double *cf, const double *f0, const int *fb, const int *fr, const double *sb, const double *sr)
{
    const size_t R = (size_t)(nf * o->N);
    o->cf = (double *)xmalloc(sizeof(double) * (size_t)(nf * (o->k + 2)));
    o->f0 = o->cf + nf * o->k; o->tie = o->f0 + nf;
    memcpy(o->cf, cf, sizeof(double) * (size_t)(nf * o->k)); memcpy(o->f0, f0, sizeof(double) * (size_t)nf);
    for (int f = 0; f < nf; f++) o->tie[f] = 1e-10 * fabs(f0[f]);
    for (int j = 0; j < nc; j++) { o->fb[j] = fb[j]; o->fr[j] = fr[j]; o->sb[j] = sb[j]; o->sr[j] = sr[j]; }
    o->MD = (double *)xmalloc(sizeof(double) * (R * (size_t)(o->ns + 2) + 1)); o->d = o->MD + R * (size_t)o->ns;
    for (int i = 0; i < o->ns; i++) for (int f = 0; f < nf; f++) for (int t = 0; t < o->N; t++) {
        double x = 0.0;
        for (int v = 0; v < o->k; v++) x += cf[f * o->k + v] * o->M[(size_t)i * (size_t)o->nr + (size_t)(o->ns + t * o->k + v)];
        o->MD[(size_t)i * R + (size_t)(f * o->N + t)] = x;
    }
    o->nc = nc; o->nf = nf;
}

static size_t hash(const key_t_ *k)
{
    uint64_t h = 0;
    for (int i = 0; i < WORDS; i++) { h ^= k->w[i]; h *= 0x9E3779B97F4A7C15ull; h ^= h >> 29; }
    return (size_t)h;
}

/* a = -A^-1 b for the block of a set; the block is factorised once.  NULL: singular (or a pivot of at most 1e-10 times the largest entry of M) */
static const fac_t *factor(lcp_t *o, const key_t_ *key, int n, const int *ix)
{
    if (!o->hold && (o->n > 20000 || o->bytes > 256000000u)) clear(o);
    if (2 * o->n > o->cap) {
        fac_t *old = o->tab; int c = o->cap;
        o->cap *= 2;
        o->tab = (fac_t *)calloc((size_t)o->cap, sizeof(fac_t));
        if (!o->tab) abort();
        for (int i = 0; i < c; i++) if (old[i].used) {
            size_t h = hash(&old[i].key) & (size_t)(o->cap - 1);
            while (o->tab[h].used) h = (h + 1) & (size_t)(o->cap - 1);
            o->tab[h] = old[i];
        }
        free(old);
    }
    size_t h = hash(key) & (size_t)(o->cap - 1);
    while (o->tab[h].used) { if (!memcmp(&o->tab[h].key, key, sizeof *key)) return o->tab + h; h = (h + 1) & (size_t)(o->cap - 1); }
    fac_t *f = o->tab + h;
    f->key = *key; f->used = 1; f->n = n;
    f->ix = (int *)xmalloc(sizeof(int) * (size_t)(n + 1)); memcpy(f->ix, ix, sizeof(int) * (size_t)n);
    f->op = (double *)xmalloc(sizeof(double) * (size_t)(n * n + 1));
    o->n++; o->bytes += sizeof(double) * (size_t)(n * n);
    double *a = o->w1;
    bint N = n, info = 0;
    double na = 0.0, nx = 0.0;
    for (int j = 0; j < n; j++) {
        double s = 0.0;
        for (int i = 0; i < n; i++) { a[j * n + i] = o->M[(size_t)ix[j] * (size_t)o->nr + (size_t)ix[i]]; f->op[j * n + i] = i == j ? -1.0 : 0.0; s += fabs(a[j * n + i]); }
        if (s > na) na = s;
    }
    f_gesv(&N, &N, a, &N, o->piv, f->op, &N, &info);
    int bad = info != 0;
    for (int i = 0; i < n && !bad; i++) bad = !(fabs(a[i * n + i]) > PIVOT_RTOL * o->scale);
    if (bad) { f->kind = 0; return f; }
    for (int j = 0; j < n; j++) { double s = 0.0; for (int i = 0; i < n; i++) s += fabs(f->op[j * n + i]); if (s > nx) nx = s; }
    f->kind = 1;
    if (na * nx > COND_MAX) {
        f->kind = 2;
        for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) f->op[j * n + i] = o->M[(size_t)ix[j] * (size_t)o->nr + (size_t)ix[i]];
    }
    return f;
}

/* x = -A^-1 b (nrhs columns of n) */
CLONES
static void apply(lcp_t *o, const fac_t *f, int nrhs, const double *b, double *x)
{
    const int n = f->n;
    if (f->kind == 1) {
        for (int r = 0; r < nrhs; r++, b += n, x += n) {
            for (int i = 0; i < n; i++) x[i] = 0.0;
            for (int j = 0; j < n; j++) { const double t = b[j], *a = f->op + j * n; for (int i = 0; i < n; i++) x[i] += a[i] * t; }
        }
        return;
    }
    bint N = n, m = nrhs, info = 0;
    memcpy(o->w1, f->op, sizeof(double) * (size_t)(n * n));
    for (int i = 0; i < n * nrhs; i++) x[i] = -b[i];
    f_gesv(&N, &m, o->w1, &N, o->piv, x, &N, &info);
}

/* g = q + the sum of n columns c[j] times y[j] (m rows), four columns at a time */
CLONES
static void combine(int m, int n, const double *const *c, const double *y, const double *q, double *restrict g)
{
    int j = 0;
    for (int i = 0; i < m; i++) g[i] = q[i];
    for (; j + 4 <= n; j += 4) {
        const double *a = c[j], *b = c[j + 1], *d = c[j + 2], *e = c[j + 3], s = y[j], t = y[j + 1], u = y[j + 2], v = y[j + 3];
        for (int i = 0; i < m; i++) g[i] += (a[i] * s + b[i] * t) + (d[i] * u + e[i] * v);
    }
    if (n - j == 3) { const double *a = c[j], *b = c[j + 1], *d = c[j + 2], s = y[j], t = y[j + 1], u = y[j + 2]; for (int i = 0; i < m; i++) g[i] += (a[i] * s + b[i] * t) + d[i] * u; }
    else if (n - j == 2) { const double *a = c[j], *b = c[j + 1], s = y[j], t = y[j + 1]; for (int i = 0; i < m; i++) g[i] += a[i] * s + b[i] * t; }
    else if (n - j == 1) { const double *a = c[j], s = y[j]; for (int i = 0; i < m; i++) g[i] += a[i] * s; }
}

/* g = q + M(:, ix) y for the first m rows */
static void gap(int m, int nr, const double *M, int n, const int *ix, const double *y, const double *q, double *restrict g)
{
    const double *c[64 * WORDS];
    for (int j = 0; j < n; j++) c[j] = M + (size_t)ix[j] * (size_t)nr;
    combine(m, n, c, y, q, g);
}

/* the largest |x| (NaN: NaN) and the smallest x */
CLONES
static double absmax(int n, const double *x) { double m = 0.0; for (int i = 0; i < n; i++) { double a = fabs(x[i]); m = a > m ? a : m; } return m; }
CLONES
static double lowest(int n, const double *x) { double m = 1e300; for (int i = 0; i < n; i++) m = x[i] < m ? x[i] : m; return m; }

CLONES
static int has_nan(int n, const double *x) { int k = 0; for (int i = 0; i < n; i++) k |= x[i] != x[i]; return k; }

/* bits of x < c into b; returns whether some |x| is at most tie or x is not a number (tie < 0: not looked at but for that) */
static int below_1(int n, const double *x, double c, double tie, uint64_t *b)
{
    int near = 0;
    for (int i = 0; i < n; i += 64) {
        uint64_t w = 0;
        for (int j = 0; j < 64 && i + j < n; j++) { w |= (uint64_t)(x[i + j] < c) << j; near |= !(fabs(x[i + j]) > tie); }
        b[i >> 6] = w;
    }
    return near;
}
#ifdef BITS_AVX2
__attribute__((target("avx2")))
static int below_4(int n, const double *x, double c, double tie, uint64_t *b)
{
    const __m256d C = _mm256_set1_pd(c), E = _mm256_set1_pd(tie), S = _mm256_set1_pd(-0.0);
    __m256d near = _mm256_setzero_pd();
    int i = 0, rest = 0;
    uint64_t w = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d a = _mm256_loadu_pd(x + i);
        w |= (uint64_t)(unsigned)_mm256_movemask_pd(_mm256_cmp_pd(a, C, _CMP_LT_OQ)) << (i & 63);
        near = _mm256_or_pd(near, _mm256_cmp_pd(_mm256_andnot_pd(S, a), E, _CMP_NGT_UQ));
        if ((i & 63) == 60) { b[i >> 6] = w; w = 0; }
    }
    for (; i < n; i++) { w |= (uint64_t)(x[i] < c) << (i & 63); rest |= !(fabs(x[i]) > tie); }
    if (n & 63) b[(n - 1) >> 6] = w;
    return _mm256_movemask_pd(near) != 0 || rest;
}
static int have_avx2 = -1;
#endif
static int below(int n, const double *x, double c, double tie, uint64_t *b)
{
#ifdef BITS_AVX2
    if (have_avx2 < 0) have_avx2 = __builtin_cpu_supports("avx2") != 0;
    if (have_avx2) return below_4(n, x, c, tie, b);
#endif
    return below_1(n, x, c, tie, b);
}

/* obc.solve_active_set for one column: 1 if solved, w (ns) the wedges; *f_ the factor of the final set (NULL: no wedges) */
static int lcp_solve(lcp_t *o, const double *q, int maxit, double *w, const fac_t **f_)
{
    const double tol = 1e-8;
    const int nr = o->nr, ns = o->ns, nk = (ns + 63) >> 6;
    const double am = absmax(nr, q), sc = (1.0 > am ? 1.0 : am) * tol;
    *f_ = NULL;
    memset(w, 0, sizeof(double) * (size_t)ns);
    if (has_nan(nr, q)) return 0;
    if (lowest(nr, q) >= -sc) return 1;
    key_t_ seen[SEEN], K = {{0}};
    int ix[64 * WORDS], n;
    double b[64 * WORDS], x[64 * WORDS], *g = o->w3;
    below(ns, q, -tol, -1.0, K.w);
    for (int it = 0; it < maxit; it++) {
        for (int h = 0; h < it; h++) if (!memcmp(seen + h, &K, sizeof K)) return 0;
        seen[it] = K;
        n = 0;
        for (int j = 0; j < nk; j++) for (uint64_t m = K.w[j]; m; m &= m - 1) ix[n++] = 64 * j + __builtin_ctzll(m);
        const fac_t *f = NULL;
        if (n) {
            f = factor(o, &K, n, ix);
            if (!f->kind) return 0;
            for (int i = 0; i < n; i++) b[i] = q[ix[i]];
            apply(o, f, 1, b, x);
        }
        gap(ns, nr, o->M, n, ix, x, q, g);
        key_t_ D = {{0}}, A = {{0}};
        uint64_t any = 0;
        for (int i = 0; i < n; i++) if (x[i] < -tol) { D.w[ix[i] >> 6] |= 1ull << (ix[i] & 63); any = 1; }
        below(ns, g, -tol, -1.0, A.w);
        for (int j = 0; j < nk; j++) { A.w[j] &= ~K.w[j]; any |= A.w[j]; }
        if (!any) {                                      /* verify_lcp; what the two tests above have shown is not looked at again (tol <= sc) */
            int ok = 1;
            for (int i = 0; i < n; i++) {
                const double a = fabs(x[i]), c = g[ix[i]], e = fabs(c);
                w[ix[i]] = x[i];
                ok &= x[i] >= -sc && c >= -sc && (a < e ? a : e) <= sc;
            }
            ok &= !has_nan(ns, g);
            if (ok && nr > ns) {
                gap(nr - ns, nr, o->M + ns, n, ix, x, q + ns, g);
                ok = lowest(nr - ns, g) >= -sc;
            }
            for (int i = 0; i < n && ok; i++) ok = !isnan(x[i]);
            if (!ok) memset(w, 0, sizeof(double) * (size_t)ns);
            *f_ = ok ? f : NULL;
            return ok;
        }
        for (int j = 0; j < nk; j++) K.w[j] = (K.w[j] & ~D.w[j]) | A.w[j];
    }
    return 0;
}

/* HigherOrderRegime._guess_verify_many for one point and one or more constraints (at most 8): q = (pa (nb T), condition variables (N k)).
 * jb: the constraint of every block.  z: NULL, or the inputs of the wedge equations are not in q yet and are computed there when a guess needs them */
/* row i: c[i] + G(i, :) x, G by rows (nz columns): the first m of them, and all in the current period's rows (multiples of T) */
typedef struct { const double *G, *c, *x; int m, nz, T; const void *s; key_t_ have; } lazy_t;      /* s: a srch_t, whose inputs at x are meant instead */
static double input_row(const void *s, const double *z, int row);

CLONES
static double dotp(int n, const double *a, const double *b)
{
    double s[8] = {0.0}, t = 0.0;
    int i = 0;
    for (; i + 8 <= n; i += 8) for (int j = 0; j < 8; j++) s[j] += a[i + j] * b[i + j];
    for (; i < n; i++) t += a[i] * b[i];
    return ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7])) + t;
}

static void need(lazy_t *z, double *q, int n, const int *ix)
{
    for (int j = 0; j < n; j++) {
        const int i = ix[j];
        if (z->have.w[i >> 6] >> (i & 63) & 1) continue;
        z->have.w[i >> 6] |= 1ull << (i & 63);
        if (z->s) q[i] = input_row(z->s, z->x, i);
        else q[i] = z->c[i] + dotp(i % z->T ? z->m : z->nz, z->G + (size_t)i * (size_t)z->nz, z->x);
    }
}

/* regime_solve for affine conditions, a guess held as bits: d (nf N) the functions of the path without wedges.  The wedges of the solution are
 * those of f_'s set, in x (in w as well unless w is NULL).  -2: a value too close to a tie */
enum { PW = 8 };
static int regime_fast(lcp_t *o, const int *jb, const double *d, double *q, lazy_t *lz, int maxit, double *w, double *x, const fac_t **f_)
{
    const int T = o->T, N = o->N, nb = o->nb, nc = o->nc, nf = o->nf, W = (N + 63) >> 6;
    const uint64_t last = N & 63 ? (1ull << (N & 63)) - 1 : ~0ull;
    const size_t size = sizeof(uint64_t) * (size_t)(nc * W);
    uint64_t seen[64][3 * PW], Z[3 * PW] = {0}, S[3 * 2 * PW];
    double b[64 * WORDS];
    int ix[64 * WORDS];
    *f_ = NULL;
    if (w) memset(w, 0, sizeof(double) * (size_t)o->ns);
    for (int it = 0; it < maxit; it++) {
        int n = 0;
        const fac_t *f = NULL;
        const double *g = d;
        if (it) {
            key_t_ K = {{0}};
            for (int j = 0; j < nc; j++) for (int l = T >> 6; l < W; l++) if (l == T >> 6 ? Z[j * W + l] >> (T & 63) : Z[j * W + l]) return -1;
            for (int j = 0; j < nb; j++) for (int l = 0; l < W; l++) for (uint64_t m = Z[jb[j] * W + l]; m; m &= m - 1) {
                const int i = j * T + 64 * l + __builtin_ctzll(m);
                ix[n++] = i; K.w[i >> 6] |= 1ull << (i & 63);
            }
            if (n) {
                const double *c[64 * WORDS];
                f = factor(o, &K, n, ix);
                if (!f->kind) return 0;
                if (lz) need(lz, q, n, ix);
                for (int i = 0; i < n; i++) b[i] = q[ix[i]];
                apply(o, f, 1, b, x);
                for (int j = 0; j < n; j++) c[j] = o->MD + (size_t)ix[j] * (size_t)(nf * N);
                combine(nf * N, n, c, x, d, o->d);
                g = o->d;
            }
        }
        for (int v = 0; v < nf; v++) if (below(N, g + v * N, 0.0, o->tie[v], S + v * W)) return -2;
        uint64_t any = 0, Y[3 * PW];
        for (int j = 0; j < nc; j++) for (int l = 0; l < W; l++) {
            const uint64_t all = l == W - 1 ? last : ~0ull, u = S[o->fb[j] * W + l], z = Z[j * W + l];
            const uint64_t B = o->sb[j] > 0 ? u : ~u & all;
            uint64_t R = ~B;
            if (o->fr[j] >= 0) { const uint64_t v = S[o->fr[j] * W + l]; R = o->sr[j] > 0 ? v : ~v & all; }
            const uint64_t in = B & ~z, out = R & z;
            any |= in | out;
            Y[j * W + l] = (z & ~out) | in;
        }
        if (!any) {
            if (w) for (int i = 0; i < n; i++) w[ix[i]] = x[i];
            *f_ = f;
            return 1;
        }
        for (int h = 0; h < it; h++) if (!memcmp(seen[h], Z, size)) return 0;
        memcpy(seen[it], Z, size);
        memcpy(Z, Y, size);
    }
    return 0;
}

static int regime_solve_(lcp_t *o, const int *jb, double *q, lazy_t *lz, int maxit, double *w, const fac_t **f_)
{
    const int T = o->T, N = o->N, nb = o->nb, k = o->k, ns = o->ns;
    uint8_t Z[4 * 64 * WORDS + 1], bi[4 * 64 * WORDS + 1], re[4 * 64 * WORDS + 1];
    uint8_t (*seen)[512] = NULL;
    double *g = o->w3, *z = g + o->nr, x[64 * WORDS], b[64 * WORDS];
    int ix[64 * WORDS], ok = 0, ncons = 0;
    for (int j = 0; j < nb; j++) if (jb[j] >= ncons) ncons = jb[j] + 1;
    *f_ = NULL;
    for (int i = 0; i < ns; i++) w[i] = 0.0;
    memset(Z, 0, (size_t)N);
    for (int it = 0; it < maxit; it++) {
        for (int t = T; t < N; t++) if (Z[t]) { ok = -1; goto end; }
        key_t_ K = {{0}};
        int n = 0;
        for (int j = 0; j < nb; j++) for (int t = 0; t < T; t++) if (Z[t] >> jb[j] & 1) { int i = j * T + t; ix[n++] = i; K.w[i >> 6] |= 1ull << (i & 63); }
        const fac_t *f = NULL;
        if (n) {
            f = factor(o, &K, n, ix);
            if (!f->kind) goto end;
            if (lz) need(lz, q, n, ix);
            for (int i = 0; i < n; i++) b[i] = q[ix[i]];
            apply(o, f, 1, b, x);
        }
        gap(N * k, o->nr, o->M + ns, n, ix, x, q + ns, g);
        for (int j = 0; j < k; j++) for (int t = 0; t < N; t++) z[j * N + t] = g[t * k + j] + o->ys[j];
        pydyn_occ_conditions(o->occ, N, z, N, o->cvmap, bi, re, NULL, NULL);
        int any = 0;
        for (int t = 0; t < N; t++) { bi[t] = (uint8_t)(bi[t] & ~Z[t]); re[t] = (uint8_t)(re[t] & Z[t]); any |= bi[t] | re[t]; }
        if (!any) {
            for (int i = 0; i < n; i++) w[ix[i]] = x[i];
            *f_ = f; ok = 1;
            goto end;
        }
        if (!seen) { seen = (uint8_t (*)[512])xmalloc((size_t)(maxit + 1) * 512); }
        for (int h = 0; h < it; h++) if (!memcmp(seen[h], Z, (size_t)N)) goto end;
        memcpy(seen[it], Z, (size_t)N);
        for (int t = 0; t < N; t++) Z[t] = (uint8_t)((Z[t] & ~re[t]) | bi[t]);
    }
end:
    free(seen);
    return ok;
}

static int regime_solve(lcp_t *o, const int *jb, const double *q, int maxit, double *w, const fac_t **f_)
{
    if (o->nf) {
        const int N = o->N, k = o->k, nf = o->nf;
        double *d = o->d + nf * N;
        for (int f = 0; f < nf; f++) for (int t = 0; t < N; t++) {
            double a = o->f0[f];
            for (int v = 0; v < k; v++) a += o->cf[f * k + v] * q[o->ns + t * k + v];
            d[f * N + t] = a;
        }
        double x[64 * WORDS];
        const int r = regime_fast(o, jb, d, (double *)q, NULL, maxit, w, x, f_);
        if (r != -2) return r;
    }
    return regime_solve_(o, jb, (double *)q, NULL, maxit, w, f_);
}

/* the wedges of R columns: Q (nr x R, by rows), W (ns x R, by rows), ok (R): 1 solved, 0 not, 2 a regime change beyond the horizon is asked for.  jb: NULL for the LCP */
int pydyn_obc_solve(lcp_t *o, int R, const double *Q, const int *jb, double *W, uint8_t *ok)
{
    enum { B = 32 };
    const int nr = o->nr, ns = o->ns;
    double *q = (double *)xmalloc(sizeof(double) * (size_t)B * (size_t)(nr + ns)), *w = q + B * nr;
    int all = 1;
    for (int r0 = 0; r0 < R; r0 += B) {
        const int m = R - r0 < B ? R - r0 : B;
        for (int i = 0; i < nr; i++) for (int r = 0; r < m; r++) q[r * nr + i] = Q[(size_t)i * (size_t)R + (size_t)(r0 + r)];
        for (int r = 0; r < m; r++) {
            const fac_t *f;
            const int s = jb ? regime_solve(o, jb, q + r * nr, 60, w + r * ns, &f) : lcp_solve(o, q + r * nr, 60, w + r * ns, &f);
            ok[r0 + r] = (uint8_t)(s < 0 ? 2 : s);
            all &= s == 1;
        }
        for (int i = 0; i < ns; i++) for (int r = 0; r < m; r++) W[(size_t)i * (size_t)R + (size_t)(r0 + r)] = w[r * ns + i];
    }
    free(q);
    return all;
}

enum { Row = 101, NoT = 111, Tr = 112 };
typedef void (*gemm_t)(int, int, int, bint, bint, bint, double, const double *, bint, const double *, bint, double, double *, bint);
static gemm_t c_gemm;
static void mul(int ta, int tb, int m, int n, int k, double al, const double *A, int lda, const double *B, int ldb, double be, double *C, int ldc)
{
    if (m && n && k) c_gemm(Row, ta ? Tr : NoT, tb ? Tr : NoT, m, n, k, al, A, lda, B, ldb, be, C, ldc);
    else if (be == 0.0) for (int i = 0; i < m; i++) for (int j = 0; j < n; j++) C[(size_t)i * (size_t)ldc + (size_t)j] = 0.0;
}

/* ================================================================================================= the particle filter's search */
enum { KM = 32, PM = 32 };
/* what belongs to a regime (order 1) or to a point (order 2): whitened Jacobian J (p x k), A = J' J + 1 with its Cholesky factor L, inverse S and half
 * log determinant ld, gradients b of the margin on either side, S b, sqrt(b' S b) */
typedef struct piece { double *J, *A, *L, *S, *gf, *b[2], *Sb[2], s[2], ld; int has_L, has_S, has_b[2]; } piece_t;
/* one evaluation: phi, side, margin c, whitened residual r */
typedef struct { double phi, c, r[PM]; piece_t *P, own; int fl; } ev_t;

/* the solver's inputs of N particles: q(z) = q0 + G Zu + (row0: add0) + QL z + z' H z / 2 with QL = lin + x' K.  The same for the functions of the path when
 * the conditions are affine (nd > 0), and then the inputs row by row where they are needed */
typedef struct {
    int nu, ns, n0, nd;                                  /* columns of Zu, of x, rows with an addition, functions */
    const double *Zu, *add0, *x;                         /* N x nu, N x n0, N x ns (order 2) */
    const double *G, *Gt, *q0, *lin, *K, *KT;            /* nr x nu, nu x nr, nr, k x nr, ns x (k nr), (k nr) x ns */
    const double *Gft, *d0, *linf, *Kf, *Hf;             /* nu x nd, nd, k x nd, ns x (k nd), k x k x nd */
    const int *row0;
} inp_t;

typedef struct {
    int p, k, order, nr, nd;                             /* nd: length of the path's functions, 0 if the conditions are not affine */
    const double *H;                                     /* nr x k x k (by k, k, nr): second derivatives of the solver's inputs */
    const double *OQ;                                    /* p x k x k: of the observables without the bound */
    const double *V0o;                                   /* p x ns */
    const double *Li, *y;                                /* p x p, p (all by rows) */
    const int *jb;
    /* one particle (order 1: QL, OL, DL are the same for all).  With nd > 0 qc and QL are filled by want() */
    const double *qc, *QL, *oc, *OL;                     /* nr; k x nr; p; p x k */
    const double *dc, *DL, *Hf;                          /* the functions of the path: nd; k x nd; k x k x nd */
    const inp_t *in; int i; double *block, *qw, *Qw; uint64_t *have;      /* the particles' inputs, i: this one; work */
    double *q, *w, *d;                                   /* work: nr, ns, nd */
    /* the solution at the last point */
    const fac_t *f; double x[64 * WORDS]; int fast;      /* the set and its wedges; fast: found by regime_fast */
    int64_t solves;
} srch_t;

static void *piece_new(int p, int k, int nf, int head)   /* head: bytes in front (0: the arrays only, piece filled by the caller) */
{
    return xmalloc((size_t)head + sizeof(double) * (size_t)(p * k + 3 * k * k + 4 * k + (nf + 2) * k));
}
static void piece_set(piece_t *P, double *a, int p, int k)
{
    P->J = a; a += p * k; P->A = a; a += k * k; P->L = a; a += k * k; P->S = a; a += k * k;
    P->b[0] = a; P->b[1] = a + k; P->Sb[0] = a + 2 * k; P->Sb[1] = a + 3 * k; P->gf = a + 4 * k;
    P->has_L = P->has_S = P->has_b[0] = P->has_b[1] = 0;
}

static void with_L(piece_t *P, int p, int k)
{
    if (P->has_L) return;
    double *A = P->A, *L = P->L;
    for (int i = 0; i < k * k; i++) A[i] = 0.0;
    for (int l = 0; l < p; l++) { const double *j = P->J + l * k; for (int a = 0; a < k; a++) { const double t = j[a]; for (int b = 0; b <= a; b++) A[a * k + b] += t * j[b]; } }
    for (int a = 0; a < k; a++) { A[a * k + a] += 1.0; for (int b = 0; b < a; b++) A[b * k + a] = A[a * k + b]; }
    P->ld = 0.0;
    for (int i = 0; i < k; i++) {
        for (int j = 0; j <= i; j++) {
            double t = A[i * k + j];
            for (int l = 0; l < j; l++) t -= L[i * k + l] * L[j * k + l];
            L[i * k + j] = i == j ? sqrt(t) : t / L[j * k + j];
        }
        P->ld += log(L[i * k + i]);
    }
    P->has_L = 1;
}

/* x = A^-1 g */
static void solve_A(const piece_t *P, int k, const double *g, double *x)
{
    const double *L = P->L;
    if (P->has_S) { for (int i = 0; i < k; i++) { double t = 0.0; for (int j = 0; j < k; j++) t += P->S[i * k + j] * g[j]; x[i] = t; } return; }
    for (int i = 0; i < k; i++) { double t = g[i]; for (int j = 0; j < i; j++) t -= L[i * k + j] * x[j]; x[i] = t / L[i * k + i]; }
    for (int i = k - 1; i >= 0; i--) { double t = x[i]; for (int j = i + 1; j < k; j++) t -= L[j * k + i] * x[j]; x[i] = t / L[i * k + i]; }
}

static void with_S(piece_t *P, int p, int k)
{
    if (P->has_S) return;
    with_L(P, p, k);
    double I[KM * KM];
    const double *L = P->L;
    for (int j = 0; j < k; j++) {
        I[j * k + j] = 1.0 / L[j * k + j];
        for (int i = j + 1; i < k; i++) { double t = 0.0; for (int l = j; l < i; l++) t -= L[i * k + l] * I[l * k + j]; I[i * k + j] = t / L[i * k + i]; }
    }
    for (int i = 0; i < k * k; i++) P->S[i] = 0.0;
    for (int l = 0; l < k; l++) for (int i = 0; i <= l; i++) { const double t = I[l * k + i]; for (int j = 0; j <= i; j++) P->S[i * k + j] += t * I[l * k + j]; }
    for (int i = 0; i < k; i++) for (int j = 0; j < i; j++) P->S[j * k + i] = P->S[i * k + j];
    P->has_S = 1;
}

static void with_b(piece_t *P, int k, int fl)
{
    if (P->has_b[fl]) return;
    double t = 0.0;
    solve_A(P, k, P->b[fl], P->Sb[fl]);
    for (int i = 0; i < k; i++) t += P->Sb[fl][i] * P->b[fl][i];
    P->s[fl] = sqrt(t > 1e-300 || isnan(t) ? t : 1e-300);
    P->has_b[fl] = 1;
}

/* obc_pf._gauss: gradient g, step d and the margin at its end */
static double gauss(const srch_t *s, const double *z, const ev_t *e, double *g, double *d)
{
    const int p = s->p, k = s->k;
    piece_t *P = e->P;
    double c = e->c;
    with_L(P, p, k); with_b(P, k, e->fl);
    for (int i = 0; i < k; i++) g[i] = z[i];
    for (int l = 0; l < p; l++) { const double r = e->r[l], *j = P->J + l * k; for (int i = 0; i < k; i++) g[i] -= j[i] * r; }
    solve_A(P, k, g, d);
    for (int i = 0; i < k; i++) { d[i] = -d[i]; c += P->b[e->fl][i] * d[i]; }
    return c;
}

/* J = Li R for a lower triangular Li */
static void whiten_J(const srch_t *s, const double *R, double *J)
{
    const int p = s->p, k = s->k;
    for (int i = 0; i < p; i++) {
        for (int j = 0; j < k; j++) J[i * k + j] = 0.0;
        for (int l = 0; l <= i; l++) { const double t = s->Li[i * p + l]; if (t != 0.0) for (int j = 0; j < k; j++) J[i * k + j] += t * R[l * k + j]; }
    }
}

/* the observables without the bound (_Local.base_obs) and their derivatives (J: NULL or p x k) */
static void smooth(const srch_t *s, const double *z, double *h, double *J)
{
    const int p = s->p, k = s->k;
    for (int i = 0; i < p; i++) {
        double t = s->oc[i];
        for (int j = 0; j < k; j++) {
            double a = 0.0;
            if (s->order == 2) for (int l = 0; l < k; l++) a += s->OQ[(i * k + j) * k + l] * z[l];
            t += (s->OL[i * k + j] + 0.5 * a) * z[j];
            if (J) J[i * k + j] = s->OL[i * k + j] + a;
        }
        h[i] = t;
    }
}

static void residual(const srch_t *s, const double *h, double *r)
{
    for (int i = 0; i < s->p; i++) { double t = 0.0; for (int l = 0; l <= i; l++) t += s->Li[i * s->p + l] * (s->y[l] - h[l]); r[i] = t; }
}

/* out = c + L' z + z' H z / 2 for n outputs: L k x n, H k x k x n */
static void quadratic(const srch_t *s, const double *z, int n, const double *c0, const double *L, const double *H, double *out)
{
    const int k = s->k;
    const double *c[KM + KM * (KM + 1) / 2];
    double t[KM + KM * (KM + 1) / 2];
    int m = 0;
    for (int j = 0; j < k; j++) { t[m] = z[j]; c[m++] = L + (size_t)j * (size_t)n; }
    if (s->order == 2) for (int j = 0; j < k; j++) for (int l = 0; l <= j; l++) { t[m] = (l == j ? 0.5 : 1.0) * z[j] * z[l]; c[m++] = H + (size_t)(j * k + l) * (size_t)n; }
    combine(n, m, c, t, c0, out);
}

/* the derivative of output `row` of such a function with respect to z_j */
static double slope(const srch_t *s, const double *z, int n, const double *L, const double *H, int row, int j)
{
    double t = L[(size_t)j * (size_t)n + (size_t)row];
    if (s->order == 2) for (int l = 0; l < s->k; l++) t += H[(size_t)(j * s->k + l) * (size_t)n + (size_t)row] * z[l];
    return t;
}

static void want(const srch_t *s, int row)
{
    const inp_t *a = s->in;
    const int k = s->k;
    if (!s->nd || s->have[row >> 6] >> (row & 63) & 1) return;
    s->have[row >> 6] |= 1ull << (row & 63);
    double t = a->q0[row] + dotp(a->nu, a->G + (size_t)row * (size_t)a->nu, a->Zu + (size_t)s->i * (size_t)a->nu);
    for (int c = 0; c < a->n0; c++) if (a->row0[c] == row) t += a->add0[s->i * a->n0 + c];
    s->qw[row] = t;
    if (s->order == 2) for (int j = 0; j < k; j++) {
        const size_t r = (size_t)j * (size_t)s->nr + (size_t)row;
        s->Qw[r] = a->lin[r] + dotp(a->ns, a->KT + r * (size_t)a->ns, a->x + (size_t)s->i * (size_t)a->ns);
    }
}

static double input_row(const void *s_, const double *z, int row)
{
    const srch_t *s = (const srch_t *)s_;
    const int k = s->k;
    want(s, row);
    double t = s->qc[row];
    for (int j = 0; j < k; j++) {
        double a = 0.0;
        if (s->order == 2) for (int l = 0; l < k; l++) a += s->H[(size_t)(j * k + l) * (size_t)s->nr + (size_t)row] * z[l];
        t += (s->QL[(size_t)j * (size_t)s->nr + (size_t)row] + 0.5 * a) * z[j];
    }
    return t;
}

/* _Local._condition: signed distance of the condition variables c (k) of the current period to the other side */
static double distance(lcp_t *o, const double *c, int fl)
{
    double z[64], eb, er;
    uint8_t b, r;
    for (int j = 0; j < o->k; j++) z[j] = c[j] + o->ys[j];
    const int own = pydyn_occ_conditions(o->occ, 1, z, 1, o->cvmap, &b, &r, &eb, &er);        /* 1: a relax condition is given */
    eb = fabs(eb); er = fabs(er);
    const double nb = b ? -eb : eb;
    if (!own) return fl ? -nb : nb;
    return fl ? (r ? -er : er) : nb;
}

/* the solution at z: s->f, s->x; 1 if there is one */
static int solve_at(lcp_t *o, srch_t *s, const double *z)
{
    int ok = -2;
    s->fast = 0;
    s->f = NULL;
    if (s->nd) {
        lazy_t lz = {NULL, NULL, z, 0, 0, o->T, s, {{0}}};
        quadratic(s, z, s->nd, s->dc, s->DL, s->Hf, s->d);
        ok = regime_fast(o, s->jb, s->d, s->q, &lz, 60, NULL, s->x, &s->f);
        s->fast = ok != -2;
    }
    if (ok == -2) {
        for (int r = 0; s->nd && r < s->nr; r++) want(s, r);
        quadratic(s, z, s->nr, s->qc, s->QL, s->H, s->q);
        ok = o->regime ? regime_solve_(o, s->jb, s->q, NULL, 60, s->w, &s->f) : lcp_solve(o, s->q, 60, s->w, &s->f);
        if (s->f) for (int i = 0; i < s->f->n; i++) s->x[i] = s->w[s->f->ix[i]];
    }
    return ok == 1;
}

static void add_wedges(const lcp_t *o, const srch_t *s, double *h)
{
    if (s->f) for (int i = 0; i < s->p; i++) { const double *V = s->V0o + i * o->ns; double t = 0.0; for (int l = 0; l < s->f->n; l++) t += V[s->f->ix[l]] * s->x[l]; h[i] += t; }
}

/* the sides' margin is this times function *v of the path (regime_fast) */
static double side_function(const lcp_t *o, int fl, int *v)
{
    *v = fl && o->fr[0] >= 0 ? o->fr[0] : o->fb[0];
    return !fl ? o->sb[0] : o->fr[0] >= 0 ? o->sr[0] : -o->sb[0];
}

/* the piece of the last solution (solve_at) at z; c: its margin */
static void fill(lcp_t *o, srch_t *s, const double *z, int fl, piece_t *P)
{
    const int p = s->p, k = s->k, ns = o->ns, nr = s->nr, n = s->f ? s->f->n : 0;
    double h[PM], *R = (double *)xmalloc(sizeof(double) * (size_t)(p * k + 2 * n * k + 1)), *rhs = R + p * k, *dw = rhs + n * k;
    const int *ix = n ? s->f->ix : NULL;
    smooth(s, z, h, R);
    if (n) {
        for (int j = 0; j < k; j++) for (int i = 0; i < n; i++) rhs[j * n + i] = slope(s, z, nr, s->QL, s->H, ix[i], j);
        apply(o, s->f, k, rhs, dw);
        for (int i = 0; i < p; i++) { const double *V = s->V0o + i * ns; for (int j = 0; j < k; j++) { double u = 0.0; for (int l = 0; l < n; l++) u += V[ix[l]] * dw[j * n + l]; R[i * k + j] += u; } }
    }
    whiten_J(s, R, P->J);
    P->has_L = P->has_S = P->has_b[0] = P->has_b[1] = 0;
    if (s->fast) {
        for (int v = 0; v < o->nf; v++) for (int j = 0; j < k; j++) {
            double u = slope(s, z, s->nd, s->DL, s->Hf, v * o->N, j);
            for (int l = 0; l < n; l++) u += o->MD[(size_t)ix[l] * (size_t)s->nd + (size_t)(v * o->N)] * dw[j * n + l];
            P->gf[v * k + j] = u;
        }
        for (int side = 0; side < 2; side++) { int v; const double a = side_function(o, side, &v); for (int j = 0; j < k; j++) P->b[side][j] = a * P->gf[v * k + j]; }
    } else if (o->regime) {                              /* conditions as written: numerical derivatives of the distance */
        double c[64], dc[64], g[64 * KM];
        const int kk = o->k;
        for (int v = 0; v < kk; v++) {
            const int row = ns + v;                      /* period 0, variable v */
            double t = s->q[row];
            for (int l = 0; l < n; l++) t += o->M[(size_t)ix[l] * (size_t)nr + (size_t)row] * s->x[l];
            c[v] = t;
            for (int j = 0; j < k; j++) {
                double u = slope(s, z, nr, s->QL, s->H, row, j);
                for (int l = 0; l < n; l++) u += o->M[(size_t)ix[l] * (size_t)nr + (size_t)row] * dw[j * n + l];
                g[v * k + j] = u;
            }
        }
        for (int v = 0; v < kk; v++) {
            const double c0 = c[v];
            c[v] = c0 + 1e-6; const double a = distance(o, c, fl);
            c[v] = c0 - 1e-6; const double b = distance(o, c, fl);
            c[v] = c0; dc[v] = (a - b) / 2e-6;
        }
        for (int j = 0; j < k; j++) { double u = 0.0; for (int v = 0; v < kk; v++) u += dc[v] * g[v * k + j]; P->b[fl][j] = u; }
    } else {
        for (int j = 0; j < k; j++) {
            double u = slope(s, z, nr, s->QL, s->H, 0, j);
            for (int l = 0; l < n; l++) u += o->M[(size_t)ix[l] * (size_t)nr] * dw[j * n + l];
            P->b[0][j] = u;
            P->b[1][j] = n && ix[0] == 0 ? dw[j * n] : 0.0;
        }
    }
    free(R);
}

/* obc_pf._sides' ev at one point: 1 if the model has a solution there.  The derivatives: complete(), before the next evaluation */
static int evaluate(lcp_t *o, srch_t *s, const double *z, ev_t *e)
{
    const int p = s->p, k = s->k, nr = s->nr;
    double h[PM], phi = 0.0, pz = 0.0;
    s->solves++;
    e->phi = INFINITY; e->fl = 0; e->c = 0.0;
    if (!solve_at(o, s, z)) return 0;
    const int n = s->f ? s->f->n : 0, *ix = n ? s->f->ix : NULL;
    smooth(s, z, h, NULL);
    add_wedges(o, s, h);
    residual(s, h, e->r);
    for (int i = 0; i < p; i++) phi += e->r[i] * e->r[i];
    for (int j = 0; j < k; j++) pz += z[j] * z[j];
    phi = 0.5 * phi + 0.5 * pz;
    if (!isfinite(phi)) return 0;
    e->phi = phi;
    if (n) {
        const double m = absmax(n, s->x), wm = m > 1.0 ? m : 1.0;
        if (o->regime) { for (int i = 0; i < n; i++) if (ix[i] % o->T == 0) e->fl |= fabs(s->x[i]) > 1e-9 * wm; }
        else e->fl = ix[0] == 0 && s->x[0] > 1e-9 * wm;
    }
    /* the margin to the bound in the current period */
    if (s->fast) {
        int v;
        const double a = side_function(o, e->fl, &v);
        e->c = a * (n ? o->d : s->d)[v * o->N];
    } else if (o->regime) {
        double c[64];
        for (int v = 0; v < o->k; v++) {
            double t = s->q[o->ns + v];
            for (int l = 0; l < n; l++) t += o->M[(size_t)ix[l] * (size_t)nr + (size_t)(o->ns + v)] * s->x[l];
            c[v] = t;
        }
        e->c = distance(o, c, e->fl);
    } else if (e->fl) e->c = s->x[0];
    else {
        double t = s->q[0];
        for (int l = 0; l < n; l++) t += o->M[(size_t)ix[l] * (size_t)nr] * s->x[l];
        e->c = t;
    }
    return 1;
}

/* the derivatives at the point just evaluated; at order 1 those of a regime are the same everywhere and kept with its factor */
static void complete_ev(lcp_t *o, srch_t *s, const double *z, ev_t *e)
{
    if (s->order == 1 && (s->fast || !o->regime)) {
        piece_t **at = s->f ? &((fac_t *)s->f)->piece : &o->piece0;
        if (!*at) {
            piece_t *P = (piece_t *)piece_new(s->p, s->k, o->nf, (int)sizeof(piece_t));
            piece_set(P, (double *)(P + 1), s->p, s->k);
            fill(o, s, z, e->fl, P);
            with_S(P, s->p, s->k);
            *at = P;
        }
        e->P = *at;
        return;
    }
    e->P = &e->own;
    fill(o, s, z, e->fl, &e->own);
}

/* log of the normal distribution function */
static double log_ndtr(double x)
{
    if (x > 0) return log1p(-0.5 * erfc(x * SQRT1_2));
    if (x > -30) return log(0.5 * erfc(-x * SQRT1_2));
    const double y = 1.0 / (x * x);
    double t = 1.0, s = 1.0;
    for (int i = 1; i < 12; i++) { t *= -(2 * i - 1) * y; s += t; }
    return -0.5 * x * x - log(-x) - 0.91893853320467274178 + log(s);
}

static int finite_k(int k, const double *x) { int ok = 1; for (int i = 0; i < k; i++) ok &= isfinite(x[i]) != 0; return ok; }

static uint64_t mix(uint64_t h, size_t n, const double *x)
{
    for (size_t i = 0; i < n; i++) { uint64_t u; memcpy(&u, x + i, 8); h = (h ^ u) * 0x9E3779B97F4A7C15ull; h ^= h >> 32; }
    return h;
}

enum { BLOCK = 32 };
/* the work arrays and what is the same for all particles */
static void search_begin(lcp_t *o, srch_t *s, const inp_t *in)
{
    const int k = s->k, nr = s->nr, nd = s->nd = in->nd, m = nd ? nd : nr;
    const size_t two = s->order == 2, kr = (size_t)k * (size_t)nr;
    s->in = in;
    s->q = (double *)xmalloc(sizeof(double) * ((size_t)(2 * nr + o->ns + nd + nr / 64 + 1) + two * kr + (size_t)BLOCK * (size_t)m * (1 + two * (size_t)k)));
    s->w = s->q + nr; s->d = s->w + o->ns; s->qw = s->d + nd; s->have = (uint64_t *)(s->qw + nr); s->Qw = s->qw + nr + nr / 64 + 1; s->block = s->Qw + two * kr;
    s->QL = in->lin; s->DL = in->linf; s->Hf = in->Hf;
    if (nd) { s->qc = s->qw; if (two) s->QL = s->Qw; }
}
/* particle i of N */
static void search_particle(srch_t *s, int i, int N)
{
    const inp_t *a = s->in;
    const int j = i % BLOCK, m = s->nd ? s->nd : s->nr, k = s->k, two = s->order == 2;
    double *q = s->block, *Q = q + BLOCK * m;
    s->i = i;
    if (!j) {
        const int B = N - i < BLOCK ? N - i : BLOCK;
        const double *c = s->nd ? a->d0 : a->q0, *l = s->nd ? a->linf : a->lin;
        mul(0, 0, B, m, a->nu, 1.0, a->Zu + (size_t)i * (size_t)a->nu, a->nu, s->nd ? a->Gft : a->Gt, m, 0.0, q, m);
        for (int b = 0; b < B; b++) {
            double *x = q + b * m;
            for (int r = 0; r < m; r++) x[r] += c[r];
            if (!s->nd) for (int r = 0; r < a->n0; r++) x[a->row0[r]] += a->add0[(i + b) * a->n0 + r];
        }
        if (two) {
            mul(0, 0, B, k * m, a->ns, 1.0, a->x + (size_t)i * (size_t)a->ns, a->ns, s->nd ? a->Kf : a->K, k * m, 0.0, Q, k * m);
            for (int b = 0; b < B; b++) { double *x = Q + b * k * m; for (int r = 0; r < k * m; r++) x[r] += l[r]; }
        }
    }
    if (s->nd) { memset(s->have, 0, sizeof(uint64_t) * (size_t)(s->nr / 64 + 1)); s->dc = q + j * m; if (two) s->DL = Q + j * k * m; }
    else { s->qc = q + j * m; if (two) s->QL = Q + j * k * m; }
}

/* obc_pf._sides: for N particles and the two sides the log evidence (N x 2, -inf where nothing was found), mean (N x 2 x k), covariance
 * (N x 2 x k x k).  Per particle: oc (p), and at order 2 OL (p x k), which at order 1 is given once.  cst: the constant of the density.  Returns the solves. */
int64_t pydyn_obc_sides(lcp_t *o, int N, int p, int k, int order, int iterations, const inp_t *in, const double *H, const double *oc,
                        const double *OL, const double *OQ, const double *V0o, const double *Li, const double *y, const int *jb, double cst,
                        double *logZ, double *mean, double *cov)
{
    static const double push[4] = {0.1, 0.5, 2.0, 5.0}, fracs[3] = {0.5, 0.25, 0.0};
    const int nr = o->nr, kk = k * k;
    const size_t each = order == 2;
    srch_t s;
    memset(&s, 0, sizeof s);
    s.p = p; s.k = k; s.order = order; s.nr = nr; s.H = H; s.OQ = OQ; s.V0o = V0o; s.Li = Li; s.y = y; s.jb = jb; s.OL = OL;
    search_begin(o, &s, in);
    if (order == 1) {                                    /* the pieces kept with the factors: for these observables only */
        uint64_t h = mix(mix(mix(mix((uint64_t)(p * 64 + k), (size_t)(p * p), Li), (size_t)(p * o->ns), V0o), (size_t)(p * k), OL), (size_t)k * (size_t)nr, in->lin);
        if (h != o->tag) { forget_pieces(o); o->tag = h; }
    }
    ev_t *ev = (ev_t *)xmalloc(sizeof(ev_t) * 4);
    double *mem[4];
    for (int i = 0; i < 4; i++) { mem[i] = (double *)piece_new(p, k, o->nf, 0); piece_set(&ev[i].own, mem[i], p, k); }
    for (int i = 0; i < N; i++) {
        s.oc = oc + (size_t)i * (size_t)p; s.OL = OL + each * (size_t)i * (size_t)(p * k);
        search_particle(&s, i, N);
        if (o->n > 10000 || o->bytes > 128000000u) clear(o);
        o->hold = 1;                                     /* (the evaluations below point into the table of factors) */
        double z0[KM] = {0.0}, zt[KM], zc[KM], g[KM], d[KM], h[PM], R[PM * KM];
        ev_t *E0 = ev, *Et = ev + 1, *spare = ev + 2, *E;
        for (int r = 0; r < (order == 2 ? 3 : 1); r++) { /* the mode without the bound */
            smooth(&s, z0, h, R);
            residual(&s, h, Et->r);
            whiten_J(&s, R, Et->own.J);
            Et->own.has_L = Et->own.has_S = 0; Et->own.has_b[0] = 1;
            for (int j = 0; j < k; j++) Et->own.b[0][j] = 0.0;
            Et->P = &Et->own; Et->fl = 0; Et->c = 0.0;
            gauss(&s, z0, Et, g, d);
            for (int j = 0; j < k; j++) z0[j] += d[j];
        }
        int found = evaluate(o, &s, z0, E0);
        for (int f = 0; f < 3 && !found; f++) {
            for (int j = 0; j < k; j++) zt[j] = z0[j] * fracs[f];
            if ((found = evaluate(o, &s, zt, E0))) memcpy(z0, zt, sizeof zt);
        }
        if (!found) continue;
        complete_ev(o, &s, z0, E0);
        double best = E0->phi;
        for (int side = 0; side < 2; side++) {
            memcpy(zc, z0, sizeof zc);
            E = E0; Et = ev + 1; spare = ev + 2;
            int have = E->fl == side, todo = !have;
            if (todo) {
                double nb = 0.0;
                const double *b = E->P->b[E->fl];
                for (int j = 0; j < k; j++) nb += b[j] * b[j];
                nb = sqrt(nb);
                const double dist = fabs(E->c) / (nb > 1e-300 ? nb : 1e-300);
                todo = 0.5 * dist * dist < best + 20;
            }
#define ACCEPT(z_) do { ev_t *t_ = E; complete_ev(o, &s, z_, Et); memcpy(zc, z_, sizeof zc); E = Et; Et = t_ == E0 ? spare : t_; } while (0)
            for (int q = 0; q < 4 && todo; q++) {
                piece_t *P = E->P;
                with_L(P, p, k); with_b(P, k, E->fl);
                const double a = (E->c / P->s[E->fl] + push[q]) / P->s[E->fl], *Sb = P->Sb[E->fl];
                int bad = 0;
                for (int j = 0; j < k; j++) { zt[j] = zc[j] - Sb[j] * a; bad |= !(fabs(zt[j]) <= 40); }
                if (bad) break;
                if (!evaluate(o, &s, zt, Et)) break;
                ACCEPT(zt);
                if (E->fl == side) { have = 1; todo = 0; }
            }
            if (!have) continue;
            double alpha = 1.0;
            int conv = 0;
            for (int it = 0; it < iterations; it++) {
                const double cm = gauss(&s, zc, E, g, d), sd = E->P->s[E->fl], up = 0.02 * sd - cm, *Sb = E->P->Sb[E->fl], *A = E->P->A;
                double len2 = 0.0;
                for (int j = 0; j < k; j++) d[j] += Sb[j] * ((up > 0.0 ? up : 0.0) / (sd * sd));
                for (int j = 0; j < k; j++) { double t = 0.0; for (int l = 0; l < k; l++) t += A[j * k + l] * d[l]; len2 += d[j] * t; }
                if (len2 < 0.02) conv = 1;
                if (!(len2 >= 0.02 && alpha > 0.02)) break;
                for (int j = 0; j < k; j++) zt[j] = zc[j] + alpha * d[j];
                evaluate(o, &s, zt, Et);
                if (Et->phi < E->phi && Et->fl == side) { ACCEPT(zt); alpha = 2 * alpha < 1.0 ? 2 * alpha : 1.0; }
                else alpha *= 0.35;
            }
            if (E->phi < best) best = E->phi;
            with_S(E->P, p, k);
            const double cm = gauss(&s, zc, E, g, d), sd = E->P->s[E->fl], *Sb = E->P->Sb[E->fl], *S = E->P->S;
            const double delta = cm / sd, lPhi = log_ndtr(delta), lam = exp(-0.5 * delta * delta - 0.91893853320467274178 - lPhi);
            double gain = 0.0, *mu = mean + (size_t)(2 * i + side) * (size_t)k, *C = cov + (size_t)(2 * i + side) * (size_t)kk, shr = lam * (lam + delta), m1[KM];
            for (int j = 0; j < k; j++) gain -= g[j] * d[j];
            const double lz = -E->phi + (conv ? 0.5 * gain + lPhi : 0.0) - E->P->ld;
            shr = shr < 0.0 ? 0.0 : shr > 0.999 ? 0.999 : shr;
            for (int j = 0; j < k; j++) m1[j] = conv ? zc[j] + d[j] + Sb[j] * (lam / sd) : zc[j];
            if (!isfinite(lz) || !finite_k(k, m1)) continue;
            logZ[2 * i + side] = lz + cst;
            memcpy(mu, m1, sizeof(double) * (size_t)k);
            for (int j = 0; j < k; j++) { const double a = conv ? Sb[j] * (shr / (sd * sd)) : 0.0; for (int l = 0; l < k; l++) C[j * k + l] = S[j * k + l] - a * Sb[l]; }
        }
    }
#undef ACCEPT
    o->hold = 0;
    for (int i = 0; i < 4; i++) free(mem[i]);
    free(ev); free(s.q);
    return s.solves;
}

/* The draws of one period of obc_pf.regime_particle_filter from the mixture of the two sides (Student, `dof`; infinite: Gaussian) and the shocks'
 * own law: for particle i with ancestor anc[i] and component comp[i] the shocks z (k x N, by rows), their log density lp and the log density of
 * the mixture lq.  mix: N x 3 probabilities (of the ancestors, before the choice); eta: k x N; cst: the constant of the component's density. */
void pydyn_obc_draw(int N, int k, const int64_t *anc, const int64_t *comp, const double *mean, const double *cov, const double *mix, double scale,
                    double dof, double cst, const double *eta, const double *chi, double *z, double *lp, double *lq)
{
    const double l2pi = 0.5 * k * 1.8378770664093454836;
    double L[2][KM * KM], ld[2];
    for (int i = 0; i < N; i++) {
        const int64_t a = anc[i];
        double x[KM], v[3], zz = 0.0, mx = -INFINITY, s = 0.0;
        if (!i || a != anc[i - 1]) for (int c = 0; c < 2; c++) {
            const double *C = cov + (size_t)(2 * a + c) * (size_t)(k * k);
            double *l = L[c];
            ld[c] = 0.0;
            for (int j = 0; j < k; j++) {
                double d = C[j * k + j] * scale * scale;
                for (int q = 0; q < j; q++) d -= l[j * k + q] * l[j * k + q];
                d = sqrt(d); l[j * k + j] = d; ld[c] += log(d);
                for (int h = j + 1; h < k; h++) {
                    double t = C[h * k + j] * scale * scale;
                    for (int q = 0; q < j; q++) t -= l[h * k + q] * l[j * k + q];
                    l[h * k + j] = t / d;
                }
            }
        }
        const int c = (int)comp[i];
        if (c == 2) for (int j = 0; j < k; j++) x[j] = eta[j * N + i];
        else {
            const double *m = mean + (size_t)(2 * a + c) * (size_t)k, r = 1.0 / sqrt(chi[i]);
            for (int j = 0; j < k; j++) { double t = 0.0; for (int q = 0; q <= j; q++) t += L[c][j * k + q] * (eta[q * N + i] * r); x[j] = m[j] + t; }
        }
        for (int j = 0; j < k; j++) { z[j * N + i] = x[j]; zz += x[j] * x[j]; }
        lp[i] = -0.5 * zz - l2pi;
        v[2] = log(mix[3 * a + 2]) + lp[i];
        for (int q = 0; q < 2; q++) {
            const double *m = mean + (size_t)(2 * a + q) * (size_t)k;
            double e[KM], e2 = 0.0;
            for (int j = 0; j < k; j++) { double t = x[j] - m[j]; for (int h = 0; h < j; h++) t -= L[q][j * k + h] * e[h]; e[j] = t / L[q][j * k + j]; e2 += e[j] * e[j]; }
            v[q] = log(mix[3 * a + q]) + cst - ld[q] - (isfinite(dof) ? 0.5 * (dof + k) * log1p(e2 / dof) : 0.5 * e2);
        }
        for (int q = 0; q < 3; q++) if (v[q] > mx) mx = v[q];
        for (int q = 0; q < 3; q++) s += exp(v[q] - mx);
        lq[i] = mx + log(s);
    }
}

/* The observables (p x N, by rows) of N members at the shocks z (k x N, by rows): enkf._guided's obs.  ok: 0 where the solver found nothing */
void pydyn_obc_observe(lcp_t *o, int N, int p, int k, int order, const inp_t *in, const double *H, const double *oc, const double *OL,
                       const double *OQ, const double *V0o, const int *jb, const double *z, double *out, uint8_t *ok)
{
    const size_t each = order == 2;
    srch_t s;
    memset(&s, 0, sizeof s);
    s.p = p; s.k = k; s.order = order; s.nr = o->nr; s.H = H; s.OQ = OQ; s.V0o = V0o; s.jb = jb; s.OL = OL;
    search_begin(o, &s, in);
    for (int i = 0; i < N; i++) {
        double x[KM], h[PM];
        for (int j = 0; j < k; j++) x[j] = z[j * N + i];
        s.oc = oc + (size_t)i * (size_t)p; s.OL = OL + each * (size_t)i * (size_t)(p * k);
        search_particle(&s, i, N);
        ok[i] = (uint8_t)solve_at(o, &s, x);
        smooth(&s, x, h, NULL);
        add_wedges(o, &s, h);
        for (int l = 0; l < p; l++) out[l * N + i] = h[l];
    }
    free(s.q);
}

/* y += A x (A: m x n by columns) */
CLONES
static void addmv(int m, int n, const double *A, const double *x, double *restrict y)
{
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        const double *a = A + (size_t)j * (size_t)m, *b = a + m, *c = b + m, *d = c + m, s = x[j], t = x[j + 1], u = x[j + 2], v = x[j + 3];
        for (int i = 0; i < m; i++) y[i] += (a[i] * s + b[i] * t) + (c[i] * u + d[i] * v);
    }
    for (; j < n; j++) { const double *a = A + (size_t)j * (size_t)m, s = x[j]; for (int i = 0; i < m; i++) y[i] += a[i] * s; }
}

/* Matrices of HigherOrderNews by columns: ghx (n x ns), ghu (n x nx), quad (n x (ni + nx nx + ns nx): the folded ghxx, ghuu, 2 ghxu), ghs2 (n);
 * P (n x np: columns pc); G (nr x ng: columns gc of the map of the gaps), q0 (nr); aC (nc x n), aJ (nc x nx) by rows for the gap rows row0;
 * V0 (n x ns wedges) */
typedef struct {
    int n, ns, nx, order, np, ng, nc, ni, n3, n3c;       /* order 3: n3 distinct products of three states, n3c columns of cub */
    const double *cub;                                   /* n x n3c: x1 x2', x2 u', x1 x1 x1, u u u, x1 x1 u, x1 u u, x1, u (Order3.step3) */
    const double *ghx, *ghu, *quad, *ghs2, *P, *G, *q0, *aC, *aJ, *V0, *ys;
    const int *ist, *ov, *pc, *gc, *row0;
} ho_t;

/* HigherOrderNews.simulate (jb: HigherOrderRegime.simulate; active: S x wedges, 1 in the alternative regime) at orders 1 to 3 without cubature, periods t0 .. S-1 from the state y1, y2 (n, decision-rule order), o, prev
 * (declaration order), updated in place.  Returns the period whose problem the active-set iteration left open (its state is the one before the
 * period), or S. */
int pydyn_obc_simulate(lcp_t *l, const ho_t *h, int t0, int S, const double *shocks, double *y1, double *y2, double *y3, double *o, double *prev, double *with_b,
                       double *without_b, double *wedges, const int *jb, uint8_t *active)
{
    const int n = h->n, ns = h->ns, nx = h->nx, nr = l->nr, nw = l->ns, nq = h->order >= 2 ? h->ni + nx * nx + ns * nx : 0;
    double *w0 = (double *)xmalloc(sizeof(double) * (size_t)(2 * ns + nq + 4 * n + n + h->ni + h->np + h->ng + nr + n + 8));
    double *c3 = (double *)xmalloc(sizeof(double) * (size_t)(n + ns + h->n3c + 2 * n + ns + h->ni + ns * ns + h->n3 + 8)), *x3 = c3 + n, *z3 = x3 + ns, *f3 = z3 + h->n3c;
    double *x1 = w0, *x2 = x1 + ns, *z = x2 + ns, *a = z + nq, *b = a + n, *op = b + n, *base = op + n, *full = base + n, *g = full + n + h->ni + n, *q = g + h->ng,
           *p = q + nr;
    int t = t0;
    for (; t < S; t++) {
        const double *u = shocks + (size_t)t * (size_t)nx;
        double *w = wedges + (size_t)t * (size_t)nw;
        for (int i = 0; i < ns; i++) { x1[i] = y1[h->ist[i]]; x2[i] = y2[h->ist[i]]; }
        for (int i = 0; i < n; i++) { a[i] = 0.0; b[i] = 0.0; op[i] = 0.0; }
        for (int i = 0; i < n; i++) c3[i] = 0.0;
        if (h->order == 3) {
            int c = 0;
            for (int i = 0; i < ns; i++) x3[i] = y3[h->ist[i]];
            for (int i = 0; i < ns; i++) for (int j = 0; j < ns; j++) z3[c++] = x1[i] * x2[j];
            for (int i = 0; i < ns; i++) for (int j = 0; j < nx; j++) z3[c++] = x2[i] * u[j];
            for (int i = 0; i < ns; i++) for (int j = i; j < ns; j++) for (int m = j; m < ns; m++) z3[c++] = x1[i] * x1[j] * x1[m];
            for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) for (int m = 0; m < nx; m++) z3[c++] = u[i] * u[j] * u[m];
            for (int i = 0; i < ns; i++) for (int j = 0; j < ns; j++) for (int m = 0; m < nx; m++) z3[c++] = x1[i] * x1[j] * u[m];
            for (int i = 0; i < ns; i++) for (int j = 0; j < nx; j++) for (int m = 0; m < nx; m++) z3[c++] = x1[i] * u[j] * u[m];
            for (int i = 0; i < ns; i++) z3[c++] = x1[i];
            for (int i = 0; i < nx; i++) z3[c++] = u[i];
            addmv(n, ns, h->ghx, x3, c3);
            addmv(n, h->n3c, h->cub, z3, c3);
        }
        if (h->order >= 2) {
            int c = 0;
            for (int i = 0; i < ns; i++) for (int j = i; j < ns; j++) z[c++] = x1[i] * x1[j];
            for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) z[c++] = u[i] * u[j];
            for (int i = 0; i < ns; i++) for (int j = 0; j < nx; j++) z[c++] = x1[i] * u[j];
            for (int i = 0; i < n; i++) b[i] = h->ghs2[i];
            addmv(n, nq, h->quad, z, b);
            for (int i = 0; i < n; i++) b[i] *= 0.5;
            addmv(n, ns, h->ghx, x2, b);
        }
        addmv(n, ns, h->ghx, x1, a);
        addmv(n, nx, h->ghu, u, a);
        for (int i = 0; i < h->np; i++) p[i] = o[h->pc[i]];
        addmv(n, h->np, h->P, p, op);
        for (int i = 0; i < n; i++) full[i] = a[i] + b[i];
        if (h->order == 2) {
            int c = n;
            for (int i = 0; i < ns; i++) for (int j = i; j < ns; j++) full[c++] = a[h->ist[i]] * a[h->ist[j]];
            for (int i = 0; i < n; i++) full[c++] = op[i];
        } else for (int i = 0; i < n; i++) full[n + i] = op[i];
        const double *zz = full;
        if (h->order == 3) {
            int c = n;
            const int *s = h->ist;
            for (int i = 0; i < n; i++) f3[i] = full[i] + c3[i];
            for (int i = 0; i < ns; i++) f3[c++] = a[s[i]];
            for (int i = 0; i < ns; i++) for (int j = i; j < ns; j++) f3[c++] = a[s[i]] * a[s[j]];
            for (int i = 0; i < ns; i++) for (int j = 0; j < ns; j++) f3[c++] = b[s[i]] * a[s[j]];
            for (int i = 0; i < ns; i++) for (int j = i; j < ns; j++) for (int m = j; m < ns; m++) f3[c++] = a[s[i]] * a[s[j]] * a[s[m]];
            for (int i = 0; i < n; i++) f3[c++] = op[i];
            zz = f3;
        }
        for (int i = 0; i < h->ng; i++) g[i] = zz[h->gc[i]];
        for (int i = 0; i < nr; i++) q[i] = h->q0[i];
        addmv(nr, h->ng, h->G, g, q);
        for (int c = 0; c < h->nc; c++) {
            double s = 0.0, v = 0.0;
            for (int i = 0; i < n; i++) s += h->aC[c * n + i] * prev[i];
            for (int i = 0; i < nx; i++) v += h->aJ[c * nx + i] * u[i];
            q[h->row0[c]] += s + v;
        }
        const fac_t *f;
        if ((jb ? regime_solve(l, jb, q, 60, w, &f) : lcp_solve(l, q, 60, w, &f)) != 1) break;
        for (int j = 0; f && active && j < f->n; j++) active[(size_t)t * (size_t)nw + (size_t)f->ix[j]] = 1;
        if (f) for (int j = 0; j < f->n; j++) { const double s = w[f->ix[j]], *v = h->V0 + (size_t)f->ix[j] * (size_t)n; for (int i = 0; i < n; i++) op[i] += v[i] * s; }
        for (int i = 0; i < n; i++) base[h->ov[i]] = a[i] + b[i] + c3[i];
        for (int i = 0; i < n; i++) {
            y1[i] = a[i]; y2[i] = b[i]; o[i] = op[i]; y3[i] = c3[i]; prev[i] = base[i] + op[i];
            without_b[(size_t)t * (size_t)n + (size_t)i] = h->ys[i] + base[i];
            with_b[(size_t)t * (size_t)n + (size_t)i] = h->ys[i] + base[i] + op[i];
        }
    }
    free(w0); free(c3);
    return t;
}

/* One state for the inversion filter (occbin.c): wedges at the inputs q, and their derivatives with respect to k directions of the inputs (Qu: nr x k by
 * columns).  1 if solved; n, ix: the active wedges, x their values, dx (n x k by columns); on: the periods and blocks that count as binding */
int pydyn_obc_point(void *l_, const int *jb, const double *q, const double *Qu, int k, int *n, int *ix, double *x, double *dx, uint8_t *on)
{
    lcp_t *l = (lcp_t *)l_;
    const int ns = l->ns, nr = l->nr;
    double w[64 * WORDS], b[64 * WORDS * KM];
    const fac_t *f;
    if (k > KM) return 0;
    if ((jb ? regime_solve(l, jb, q, 60, w, &f) : lcp_solve(l, q, 60, w, &f)) != 1) return 0;
    memset(on, 0, (size_t)ns);
    *n = f ? f->n : 0;
    if (!f) return 1;
    const double m = absmax(ns, w), tol = 1e-9 * (m > 1.0 ? m : 1.0);
    for (int i = 0; i < f->n; i++) { ix[i] = f->ix[i]; x[i] = w[ix[i]]; on[ix[i]] = jb ? 1 : x[i] > tol; }
    for (int j = 0; j < k; j++) for (int i = 0; i < f->n; i++) b[j * f->n + i] = Qu[(size_t)j * (size_t)nr + (size_t)ix[i]];
    apply(l, f, k, b, dx);
    return 1;
}

/* The shock periods of NewsOBC.simulate and RegimeOBC.simulate (jb): y = P y(-1) + Q u + V0 w with the wedges w that solve the problem at the inputs
 * q0 + Qx [state; shocks].  B (n x (m + nx): columns st of P, then Q), Qx (nr x (m + nx)), V0 (n x wedges) by columns.  Y (S x n), wedges, active
 * (S x wedges) are filled from period t0 on; the period before t0 is y0.  Returns the period the iteration leaves open, or S. */
int pydyn_obc_first_order(lcp_t *l, int n, int m, int nx, const int *st, const double *B, const double *Qx, const double *q0, const double *V0,
                          const int *jb, int t0, int S, const double *shocks, const double *y0, double *Y, double *wedges, uint8_t *active)
{
    const int nr = l->nr, nw = l->ns;
    double *x = (double *)xmalloc(sizeof(double) * (size_t)(m + nx + nr)), *q = x + m + nx;
    int t = t0;
    for (; t < S; t++) {
        double *y = Y + (size_t)t * (size_t)n, *w = wedges + (size_t)t * (size_t)nw;
        for (int j = 0; j < m; j++) x[j] = y0[st[j]];
        for (int j = 0; j < nx; j++) x[m + j] = shocks[(size_t)t * (size_t)nx + (size_t)j];
        memcpy(q, q0, sizeof(double) * (size_t)nr);
        addmv(nr, m + nx, Qx, x, q);
        const fac_t *f;
        if ((jb ? regime_solve(l, jb, q, 60, w, &f) : lcp_solve(l, q, 60, w, &f)) != 1) break;
        for (int i = 0; i < n; i++) y[i] = 0.0;
        addmv(n, m + nx, B, x, y);
        if (f) for (int j = 0; j < f->n; j++) {
            const double s = w[f->ix[j]], *v = V0 + (size_t)f->ix[j] * (size_t)n;
            active[(size_t)t * (size_t)nw + (size_t)f->ix[j]] = 1;
            for (int i = 0; i < n; i++) y[i] += v[i] * s;
        }
        y0 = y;
    }
    free(x);
    return t;
}

/* ================================================================================================= the ensemble filter
 * enkf.enkf_filter for an EngineTransition of order 1 or 2 without cubature, square-root update, Gaussian density.  Carried: the state variables s of
 * the total (ns x N, by rows), at order 2 also those of the first-order component x1; the rows of the result (all blocks of all variables) only
 * when asked for.  Every matrix by rows. */
typedef void (*syevd_t)(const char *, const char *, bint *, double *, bint *, double *, double *, bint *, bint *, bint *, bint *);
typedef void (*gesdd_t)(const char *, bint *, bint *, double *, bint *, double *, double *, bint *, double *, bint *, double *, bint *, bint *, bint *);
static syevd_t f_syevd;
static gesdd_t f_gesdd;
void pydyn_enkf_set(void *gemm, void *syevd, void *gesdd) { c_gemm = (gemm_t)gemm; f_syevd = (syevd_t)syevd; f_gesdd = (gesdd_t)gesdd; }

/* eigenvalues w (ascending) and vectors of the symmetric A (n x n), vectors in the ROWS of A */
static int eigh(int n, double *A, double *w)
{
    bint N = n, lw = 1 + 6 * (bint)n + 2 * (bint)n * n, li = 3 + 5 * (bint)n, info = 0;
    double *wk = (double *)xmalloc(sizeof(double) * (size_t)lw);
    bint *iw = (bint *)xmalloc(sizeof(bint) * (size_t)li);
    f_syevd("V", "L", &N, A, &N, w, wk, &lw, iw, &li, &info);
    free(wk); free(iw);
    return (int)info;
}

typedef struct {
    int N, T, p, ns, nx, nt, order, nq, ngt, nxx, nws, nc, nb, len, orth, n, dim, npc;
    const double *Z;                                     /* T x nx x N: the standard normals */
    const double *rootQ, *H, *Y;                         /* nx x nx, p x p, T x p (NaN: missing) */
    const double *B, *Qd, *c2;                           /* total before the wedges, rows nt (first the ns states, then the p series): B [s; u] + Qd z2 + c2 */
    const double *Fs;                                    /* order 2: x1 = Fs [x1; u] */
    const int *qa, *qb;                                  /* z2: products of two rows of [x1; u] */
    const int *gt, *xa, *xb;                             /* the solver's inputs: rows of the total before the wedges, products of the new x1, then s and u */
    const double *G, *Gt, *q0;                           /* nr x nz (nz = ngt + nxx + ns + nx); Gt: its transpose */
    const double *Gf, *q0f;                              /* nz x nf N, nf N: of the functions of affine conditions (NULL: none) */
    const double *V0t;                                   /* nws x nt */
    const int *jb, *row0;
    double *s, *x1, *U, *Uz;                             /* ns x N, ns x N, nx x N; x1 of the period before (ns x N) */
    double *lik;                                         /* T: minus the log density */
    double *share;                                       /* T x nc */
    double *stats;                                       /* T x 2: smallest eigenvalue (NaN: nothing observed), v' S^-1 v / number observed */
    /* members without a solution of the fast solver, handed over */
    int *open; double *wopen; uint8_t *fopen_, *failed, *flags;      /* N; N x nws; N x nc; N; NULL or N x nc: the binding constraints */
    int nopen, t, phase, spare, where;
    double info;
    /* everything of the result (dim > 0): X (dim x N) = y1, [y2], o, total */
    double *X;
    const double *ghx, *ghu, *Qf, *c2f, *P, *V0;         /* n x ns, n x nx, n x nq, n, n x npc, nws x n */
    const int *ist, *ov, *pc;
    double *predicted, *filtered;                        /* T x dim */
    double *prior, *post, *shp, *shs;                    /* NULL or T x dim x N, T x nx x N */
    void *work;
} enkf_t;

typedef struct { double *tp, *z2, *Zq, *Q, *W, *su, *mean, *A, *K, *R, *ZL, *C, *D, *z, *q; } wk_t;

/* sums of rows */
CLONES
static double rowsum(int n, const double *x) { double s[4] = {0.0}, t = 0.0; int i = 0; for (; i + 4 <= n; i += 4) for (int j = 0; j < 4; j++) s[j] += x[i + j]; for (; i < n; i++) t += x[i]; return (s[0] + s[1]) + (s[2] + s[3]) + t; }
CLONES
static void shift(int n, double *restrict x, double c) { for (int i = 0; i < n; i++) x[i] += c; }
CLONES
static void times(int n, const double *a, const double *b, double *restrict c) { for (int i = 0; i < n; i++) c[i] = a[i] * b[i]; }
CLONES
static void scaled(int n, double f, const double *a, double m, double *restrict c) { for (int i = 0; i < n; i++) c[i] = (a[i] - m) * f; }

/* x = K^-1 x for the Cholesky factor L (r x r, by rows) and m right-hand sides (r x m by rows) */
static void chsolve(int r, const double *L, int m, double *x)
{
    for (int i = 0; i < r; i++) {
        double *a = x + i * m;
        for (int j = 0; j < i; j++) { const double t = L[i * r + j], *b = x + j * m; for (int c = 0; c < m; c++) a[c] -= t * b[c]; }
        for (int c = 0; c < m; c++) a[c] /= L[i * r + i];
    }
    for (int i = r - 1; i >= 0; i--) {
        double *a = x + i * m;
        for (int j = i + 1; j < r; j++) { const double t = L[j * r + i], *b = x + j * m; for (int c = 0; c < m; c++) a[c] -= t * b[c]; }
        for (int c = 0; c < m; c++) a[c] /= L[i * r + i];
    }
}

/* enkf._basis and the projections of enkf._orthogonalise: z (k x N, centred rows) without the directions of A (m x N, centred rows, overwritten).
 * A direction of relative variance w (largest: w0) keeps the share (c^2 / (w^2 + c^2))^2 with c = 1e-7 w0.  Where every direction is either well
 * determined (w > 1e-5 w0) or an exact linear combination of the others, that is the projection on the complement plus c^4 (A'A)^-4 z, from the
 * normal equations applied twice; else by the singular value decomposition as in Python.  Returns the number of directions, -1: LAPACK failed */
static int project(int m, int k, int N, double *A, double *z, int k_left)
{
    double *sd = (double *)xmalloc(sizeof(double) * (size_t)(m + 1)), mx = 0.0;
    int m1 = 0, r = 0, out = 0;
    for (int i = 0; i < m; i++) { const double *a = A + (size_t)i * (size_t)N; sd[i] = sqrt(dotp(N, a, a)); if (sd[i] > mx) mx = sd[i]; }
    for (int i = 0; i < m; i++) if (sd[i] > 1e-12 * (mx > 1.0 ? mx : 1.0)) {
        scaled(N, 1.0 / sd[i], A + (size_t)i * (size_t)N, 0.0, A + (size_t)m1 * (size_t)N); m1++;
    }
    free(sd);
    if (!m1) return 0;
    m = m1;
    const size_t mm = (size_t)m * (size_t)m;
    double *K = (double *)xmalloc(sizeof(double) * (8 * mm + (size_t)(6 * m + 1) + 4 * (size_t)m * (size_t)(m + k) + (size_t)(2 * m + k) * (size_t)N));
    double *L = K + mm, *d = L + mm, *Kr = d + 2 * m, *Ki = Kr + mm, *Tm = Ki + mm, *LT = Tm + mm, *Cf = LT + mm, *v = Cf + 2 * mm, *u = v + m, *y = u + m,
           *y2 = y + (size_t)m * (size_t)(m + k), *Ar = y2 + (size_t)m * (size_t)(m + k), *zz = Ar + (size_t)m * (size_t)N;
    int *pv = (int *)xmalloc(sizeof(int) * (size_t)m), good;
    mul(0, 1, m, m, N, 1.0, A, N, A, N, 0.0, K, m);
    /* pivoted Cholesky factorisation: the directions that are not combinations of the others */
    for (int i = 0; i < m; i++) { pv[i] = i; d[i] = K[i * m + i]; }
    memset(L, 0, sizeof(double) * mm);
    for (; r < m; r++) {
        int b = r;
        for (int i = r + 1; i < m; i++) if (d[pv[i]] > d[pv[b]]) b = i;
        if (!(d[pv[b]] > 1e-12)) break;
        int t = pv[b]; pv[b] = pv[r]; pv[r] = t;
        const double q = sqrt(d[t]);
        L[t * m + r] = q;
        for (int i = r + 1; i < m; i++) {
            const int a = pv[i];
            double e = K[a * m + t];
            for (int j = 0; j < r; j++) e -= L[a * m + j] * L[t * m + j];
            L[a * m + r] = e / q; d[a] -= L[a * m + r] * L[a * m + r];
        }
    }
    const int e = m - r;                                  /* rows to be checked: combinations of the others */
    double nrm = 0.0, w0 = 0.0;
    for (int i = 0; i < r; i++) for (int j = 0; j < r; j++) { Kr[i * r + j] = j <= i ? L[pv[i] * m + j] : 0.0; Ki[i * r + j] = i == j; }
    chsolve(r, Kr, r, Ki);
    for (int i = 0; i < r * r; i++) nrm += Ki[i] * Ki[i];
    nrm = sqrt(nrm);                                      /* 1 / nrm: a lower bound of the smallest relative variance */
    for (int i = 0; i < m; i++) w0 += K[i * m + i];       /* (an upper bound of the largest) */
    good = isfinite(nrm) != 0;
    if (good && nrm * w0 > 3e3) {                         /* the largest one by the power method */
        double old = 0.0;
        for (int i = 0; i < m; i++) v[i] = 1.0 + 0.01 * i;
        for (int it = 0; it < 100; it++) {
            double t = 0.0, l = 0.0;
            for (int i = 0; i < m; i++) { u[i] = dotp(m, K + i * m, v); t += u[i] * u[i]; }
            t = sqrt(t);
            for (int i = 0; i < m; i++) { l += u[i] * v[i]; v[i] = u[i] / t; }
            if (it) w0 = l;
            if (it > 3 && fabs(l - old) < 1e-7 * l) break;
            old = l;
        }
        good = nrm * w0 < 1e5;
    }
    if (good) {
        for (int i = 0; i < r; i++) memcpy(Ar + (size_t)i * (size_t)N, A + (size_t)pv[i] * (size_t)N, sizeof(double) * (size_t)N);
        memcpy(zz, z, sizeof(double) * (size_t)k * (size_t)N);
        for (int i = 0; i < e; i++) memcpy(zz + (size_t)(k + i) * (size_t)N, A + (size_t)pv[r + i] * (size_t)N, sizeof(double) * (size_t)N);
        const int c = k + e;
        for (int it = 0; it < 2; it++) {
            double *yy = it ? y2 : y;
            mul(0, 1, r, c, N, 1.0, Ar, N, zz, N, 0.0, yy, c);
            chsolve(r, Kr, c, yy);
            mul(1, 0, c, N, r, -1.0, yy, c, Ar, N, 1.0, zz, N);
        }
        for (int i = 0; i < e && good; i++) { const double *a = zz + (size_t)(k + i) * (size_t)N; good = dotp(N, a, a) < 1e-26; }
        const double c4 = pow(1e-7 * w0 * nrm, 4.0);
        if (good && c4 > 1e-14) {                         /* what the damping leaves of the weakest directions */
            /* A = [1; Cf'] Ar, so A'A = Ar' T Ar with T = 1 + Cf Cf'; its inverse on the span: coefficients y -> Kr^-1 T^-1 y */
            for (int i = 0; i < r; i++) for (int j = 0; j <= i; j++) {
                double t = i == j ? 1.0 : 0.0;
                for (int l = 0; l < e; l++) t += (y[i * c + k + l] + y2[i * c + k + l]) * (y[j * c + k + l] + y2[j * c + k + l]);
                Tm[i * r + j] = t;
            }
            for (int j = 0; j < r; j++) for (int i = j; i < r; i++) {
                double t = Tm[i * r + j];
                for (int l = 0; l < j; l++) t -= LT[i * r + l] * LT[j * r + l];
                LT[i * r + j] = i == j ? sqrt(t) : t / LT[j * r + j];
            }
            for (int i = 0; i < r; i++) for (int j = 0; j < k; j++) y2[i * k + j] = (y[i * c + j] + y2[i * c + j]) * pow(1e-7 * w0, 4.0);
            for (int it = 0; it < 4; it++) { chsolve(r, LT, k, y2); chsolve(r, Kr, k, y2); }
            mul(1, 0, k, N, r, 1.0, y2, k, Ar, N, 1.0, zz, N);
        }
        if (good && N > k_left + r + 1) memcpy(z, zz, sizeof(double) * (size_t)k * (size_t)N);
        out = r;
    }
    free(pv); free(K);
    if (good) return out;
    /* numpy.linalg.svd of A */
    bint M = N, n = m, lw = -1, info = 0;
    double q;
    double *s = (double *)xmalloc(sizeof(double) * (mm + (size_t)m + (size_t)m * (size_t)k * 2 + (size_t)m * (size_t)N)), *Vt = s + m, *c1 = Vt + mm, *Un = c1 + 2 * m * k;
    bint *iw = (bint *)xmalloc(sizeof(bint) * 8 * (size_t)m);
    f_gesdd("S", &M, &n, A, &M, s, Un, &M, Vt, &n, &q, &lw, iw, &info);
    lw = (bint)q;
    double *w = (double *)xmalloc(sizeof(double) * (size_t)lw);
    f_gesdd("S", &M, &n, A, &M, s, Un, &M, Vt, &n, w, &lw, iw, &info);
    out = 0;
    for (int i = 0; i < m && !info; i++) {
        const double a = s[i] * s[i], c = 1e-7 * s[0] * s[0], f = a * a / (a * a + c * c);
        if (!(f > 1e-12)) continue;
        if (out != i) memcpy(Un + (size_t)out * (size_t)N, Un + (size_t)i * (size_t)N, sizeof(double) * (size_t)N);
        for (int j = 0; j < N; j++) Un[(size_t)out * (size_t)N + (size_t)j] *= sqrt(f);
        out++;
    }
    if (!info && N > k_left + out + 1) for (int it = 0; it < 2; it++) {
        mul(0, 1, k, out, N, 1.0, z, N, Un, N, 0.0, c1, out);
        mul(0, 0, k, N, out, -1.0, c1, out, Un, N, 1.0, z, N);
    }
    free(w); free(iw); free(s);
    return info ? -1 : out;
}

/* the period's shocks U = rootQ z, with z orthogonal to the state variables and to last period's shocks */
static int shocks_of(enkf_t *h, wk_t *k, int t)
{
    const int N = h->N, nx = h->nx, ns = h->ns, m = ns + nx;
    const double *Z = h->Z + (size_t)t * (size_t)nx * (size_t)N, *st = h->order == 2 ? h->x1 : h->s;
    double *z = k->z;
    const size_t nn = (size_t)N;
    if (!h->orth || !nx || N <= nx + 1) { mul(0, 0, nx, N, nx, 1.0, h->rootQ, nx, Z, N, 0.0, h->U, N); return 0; }
    for (int i = 0; i < m; i++) { const double *a = i < ns ? st + (size_t)i * nn : h->U + (size_t)(i - ns) * nn; scaled(N, 1.0, a, rowsum(N, a) / N, k->A + (size_t)i * nn); }
    for (int i = 0; i < nx; i++) { const double *a = Z + (size_t)i * nn; scaled(N, 1.0, a, rowsum(N, a) / N, z + (size_t)i * nn); }
    const int r = project(m, nx, N, k->A, z, nx);
    if (r < 0) return -1;
    if (N <= nx + r + 1) { mul(0, 0, nx, N, nx, 1.0, h->rootQ, nx, Z, N, 0.0, h->U, N); return 0; }
    double *S = k->K, *w = S + nx * nx, *R = w + nx, *R2 = R + nx * nx;
    mul(0, 1, nx, nx, N, 1.0 / (N - 1), z, N, z, N, 0.0, S, nx);
    if (eigh(nx, S, w)) return -1;
    if (w[0] <= 1e-10 * w[nx - 1]) { mul(0, 0, nx, N, nx, 1.0, h->rootQ, nx, z, N, 0.0, h->U, N); return 0; }
    for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) { double a = 0.0; for (int l = 0; l < nx; l++) a += S[l * nx + i] * S[l * nx + j] / sqrt(w[l]); R[i * nx + j] = a; }
    mul(0, 0, nx, nx, nx, 1.0, h->rootQ, nx, R, nx, 0.0, R2, nx);
    mul(0, 0, nx, N, nx, 1.0, R2, nx, z, N, 0.0, h->U, N);
    return 0;
}

static void products(int N, int nq, const int *a, const int *b, const double *x1, int ns, const double *u, double *out)
{
    const size_t nn = (size_t)N;
    for (int i = 0; i < nq; i++)
        times(N, a[i] < ns ? x1 + (size_t)a[i] * nn : u + (size_t)(a[i] - ns) * nn, b[i] < ns ? x1 + (size_t)b[i] * nn : u + (size_t)(b[i] - ns) * nn, out + (size_t)i * nn);
}

/* the members' next period up to the wedges, and the wedges */
static void transition(lcp_t *l, enkf_t *h, wk_t *k, int t)
{
    const int N = h->N, ns = h->ns, nx = h->nx, nt = h->nt, nz = h->ngt + h->nxx + ns + nx, m1 = h->ngt + h->nxx, nw = h->nws, nr = l->nr, lo = l->regime ? nw : 0;
    const size_t nn = (size_t)N;
    /* [s; u] and, at order 2, [x1; u] */
    memcpy(k->su, h->s, sizeof(double) * (size_t)ns * nn); memcpy(k->su + (size_t)ns * nn, h->U, sizeof(double) * (size_t)nx * nn);
    mul(0, 0, nt, N, ns + nx, 1.0, h->B, ns + nx, k->su, N, 0.0, k->tp, N);
    if (h->order == 2) {
        if (h->nq) {
            products(N, h->nq, h->qa, h->qb, h->x1, ns, h->U, k->z2);
            mul(0, 0, nt, N, h->nq, 1.0, h->Qd, h->nq, k->z2, N, 1.0, k->tp, N);
        }
        for (int i = 0; i < nt; i++) if (h->c2[i] != 0.0) shift(N, k->tp + (size_t)i * nn, h->c2[i]);
        memcpy(k->R, h->x1, sizeof(double) * (size_t)ns * nn); memcpy(k->R + (size_t)ns * nn, h->U, sizeof(double) * (size_t)nx * nn);
        mul(0, 0, ns, N, ns + nx, 1.0, h->Fs, ns + nx, k->R, N, 0.0, h->x1, N);
    }
    /* the solver's inputs, one member after the other */
    for (int j = 0; j < h->ngt; j++) { const double *a = k->tp + (size_t)h->gt[j] * nn; for (int i = 0; i < N; i++) k->Zq[(size_t)i * (size_t)nz + (size_t)j] = a[i]; }
    for (int j = 0; j < h->nxx; j++) {
        const double *a = h->x1 + (size_t)h->xa[j] * nn, *b = h->x1 + (size_t)h->xb[j] * nn;
        for (int i = 0; i < N; i++) k->Zq[(size_t)i * (size_t)nz + (size_t)(h->ngt + j)] = a[i] * b[i];
    }
    for (int j = 0; j < ns + nx; j++) { const double *a = k->su + (size_t)j * nn; for (int i = 0; i < N; i++) k->Zq[(size_t)i * (size_t)nz + (size_t)(m1 + j)] = a[i]; }
    const int nd = l->nf && h->Gf ? l->nf * l->N : 0;
    if (nd) mul(0, 0, N, nd, m1, 1.0, k->Zq, nz, h->Gf, nd, 0.0, k->Q, nr);          /* (nd at most nr - lo) */
    else mul(0, 0, N, nr - lo, m1, 1.0, k->Zq, nz, h->Gt + lo, nr, 0.0, k->Q + lo, nr);
    h->nopen = 0;
    memset(h->failed, 0, nn);
    double *sh = h->share + (size_t)t * (size_t)h->nc;
    for (int c = 0; c < h->nc; c++) sh[c] = 0.0;
    double *w = k->D, *dv = w + nw, xs[64 * WORDS];
    if (h->dim) memset(k->W, 0, sizeof(double) * nn * (size_t)nw);
    for (int i = 0; i < N; i++) {
        double *q = k->Q + (size_t)i * (size_t)nr;
        const double *x = k->Zq + (size_t)i * (size_t)nz;
        const fac_t *f;
        int ok, have = 0;                                /* have: the wedges are in xs already */
        lazy_t z = {h->G, h->q0, x, m1, nz, l->T, NULL, {{0}}};
        if (nd) {
            for (int j = 0; j < nd; j++) q[j] += h->q0f[j];
            ok = regime_fast(l, h->jb, q, k->q, &z, 60, NULL, xs, &f);
            have = 1;
            if (ok == -2) {
                for (int j = lo; j < nr; j++) k->q[j] = h->q0[j] + dotp(m1, h->G + (size_t)j * (size_t)nz, x);
                ok = regime_solve_(l, h->jb, k->q, &z, 60, w, &f);
                have = 0;
            }
        } else if (l->regime) {
            for (int j = lo; j < nr; j++) q[j] += h->q0[j];
            ok = regime_solve_(l, h->jb, q, &z, 60, w, &f);
        } else {
            for (int j = 0; j < nr; j++) q[j] += h->q0[j];
            for (int c = 0; c < h->nc; c++) q[h->row0[c]] += dotp(ns + nx, h->G + (size_t)h->row0[c] * (size_t)nz + m1, x + m1);
            ok = lcp_solve(l, q, 60, w, &f);
        }
        if (ok != 1) { h->failed[i] = ok < 0; h->open[h->nopen++] = i; continue; }       /* (marked: a regime change beyond the horizon) */
        if (!f) continue;
        if (!have) for (int j = 0; j < f->n; j++) xs[j] = w[f->ix[j]];
        const double wm = absmax(f->n, xs), tol = 1e-9 * (wm > 1.0 ? wm : 1.0);
        unsigned on = 0;
        for (int j = 0; j < f->n; j++) if (f->ix[j] % h->len == 0 && (l->regime ? fabs(xs[j]) > tol : xs[j] > tol)) on |= 1u << h->jb[f->ix[j] / h->len];
        for (int c = 0; c < h->nc; c++) sh[c] += on >> c & 1;
        if (h->flags) for (int c = 0; c < h->nc; c++) h->flags[i * h->nc + c] = on >> c & 1;
        const double *c[64 * WORDS];
        for (int j = 0; j < f->n; j++) c[j] = h->V0t + (size_t)f->ix[j] * (size_t)nt;
        for (int j = 0; j < nt; j++) dv[j] = 0.0;
        combine(nt, f->n, c, xs, dv, dv + nt);
        for (int j = 0; j < nt; j++) k->tp[(size_t)j * nn + (size_t)i] += dv[nt + j];
        if (h->dim) for (int j = 0; j < f->n; j++) k->W[(size_t)i * (size_t)nw + (size_t)f->ix[j]] = xs[j];
    }
}

/* the solutions of the members that were handed over; members without one are replaced by others */
static void settle(enkf_t *h, wk_t *k, int t)
{
    const int N = h->N, nt = h->nt, nw = h->nws;
    const size_t nn = (size_t)N;
    double *sh = h->share + (size_t)t * (size_t)h->nc;
    for (int i = 0; i < h->nopen; i++) {
        const int m = h->open[i];
        const double *w = h->wopen + (size_t)i * (size_t)nw;
        if (h->failed[m]) continue;
        for (int c = 0; c < h->nc; c++) sh[c] += h->fopen_[(size_t)i * (size_t)h->nc + (size_t)c] != 0;
        if (h->flags) memcpy(h->flags + m * h->nc, h->fopen_ + i * h->nc, (size_t)h->nc);
        for (int j = 0; j < nw; j++) if (w[j] != 0.0) { const double *v = h->V0t + (size_t)j * (size_t)nt; for (int c = 0; c < nt; c++) k->tp[(size_t)c * nn + (size_t)m] += v[c] * w[j]; }
        if (h->dim) memcpy(k->W + (size_t)m * (size_t)nw, w, sizeof(double) * (size_t)nw);
    }
    for (int c = 0; c < h->nc; c++) sh[c] /= N;
}

static void replace(int N, const uint8_t *failed, int rows, double *X)
{
    int g = -1;
    for (int b = 0; b < N; b++) {
        if (!failed[b]) continue;
        do g = (g + 1) % N; while (failed[g]);            /* the members with a solution in turn */
        for (int i = 0; i < rows; i++) X[(size_t)i * (size_t)N + (size_t)b] = X[(size_t)i * (size_t)N + (size_t)g];
    }
}

/* all rows of the result before the update */
static void complete(enkf_t *h, wk_t *k, const double *x1_old)
{
    const int N = h->N, n = h->n, ns = h->ns, nx = h->nx, bl = h->dim / n;
    const size_t nn = (size_t)N, b = (size_t)n * nn;
    double *X = h->X, *y1 = X, *y2 = X + b, *o = X + (size_t)(bl - 2) * b, *tot = o + b, *t = k->R;
    if (h->order == 1) for (int i = 0; i < ns; i++) memcpy(t + (size_t)i * nn, y1 + (size_t)h->ist[i] * nn, sizeof(double) * nn);
    else memcpy(t, x1_old, sizeof(double) * (size_t)ns * nn);
    if (h->order == 2) {
        double *v = t + (size_t)ns * nn;
        for (int i = 0; i < ns; i++) memcpy(v + (size_t)i * nn, y2 + (size_t)h->ist[i] * nn, sizeof(double) * nn);
        mul(0, 0, n, N, ns, 1.0, h->ghx, ns, v, N, 0.0, y2, N);
        if (h->nq) mul(0, 0, n, N, h->nq, 1.0, h->Qf, h->nq, k->z2, N, 1.0, y2, N);
        for (int i = 0; i < n; i++) shift(N, y2 + (size_t)i * nn, h->c2f[i]);
    }
    mul(0, 0, n, N, ns, 1.0, h->ghx, ns, t, N, 0.0, y1, N);
    mul(0, 0, n, N, nx, 1.0, h->ghu, nx, h->U, N, 1.0, y1, N);
    for (int i = 0; i < h->npc; i++) memcpy(t + (size_t)i * nn, o + (size_t)h->pc[i] * nn, sizeof(double) * nn);
    mul(0, 0, n, N, h->npc, 1.0, h->P, h->npc, t, N, 0.0, o, N);
    mul(1, 1, n, N, h->nws, 1.0, h->V0, n, k->W, h->nws, 1.0, o, N);
    for (int i = 0; i < n; i++) {
        double *a = tot + (size_t)h->ov[i] * nn;
        const double *c = o + (size_t)h->ov[i] * nn, *d = y1 + (size_t)i * nn, *e = y2 + (size_t)i * nn;
        if (h->order == 2) for (int j = 0; j < N; j++) a[j] = d[j] + e[j] + c[j];
        else for (int j = 0; j < N; j++) a[j] = d[j] + c[j];
    }
}

/* X (rows x N) -> mean + X' (ZL' a / (N - 1)) + X' + X' ZL' K ZL / (N - 1), X' the deviations from the mean: the square-root update */
static void update(enkf_t *h, wk_t *k, int rows, double *X, int q, const double *K, const double *a, double *mean_out)
{
    const int N = h->N;
    const size_t nn = (size_t)N;
    double *mean = k->mean, *C = k->C, *D = C + (size_t)rows * (size_t)q;
    for (int i = 0; i < rows; i++) { double *x = X + (size_t)i * nn; mean[i] = rowsum(N, x) / N; shift(N, x, -mean[i]); }
    mul(0, 1, rows, q, N, 1.0 / (N - 1), X, N, k->ZL, N, 0.0, C, q);
    mul(0, 0, rows, q, q, 1.0, C, q, K, q, 0.0, D, q);
    mul(0, 0, rows, N, q, 1.0, D, q, k->ZL, N, 1.0, X, N);
    for (int i = 0; i < rows; i++) { const double m = mean[i] + dotp(q, C + (size_t)i * (size_t)q, a); shift(N, X + (size_t)i * nn, m); if (mean_out) mean_out[i] = m; }
}

/* likelihood and update with the period's data */
static int observe(enkf_t *h, wk_t *k, int t)
{
    const int N = h->N, p = h->p, ns = h->ns, nx = h->nx;
    const size_t nn = (size_t)N;
    const double *y = h->Y + (size_t)t * (size_t)p;
    int *o = (int *)xmalloc(sizeof(int) * (size_t)(p + 1)), q = 0, code = 0;
    for (int i = 0; i < p; i++) if (isfinite(y[i])) o[q++] = i;
    const size_t qq = (size_t)q * (size_t)q;
    double *b = (double *)xmalloc(sizeof(double) * (6 * qq + 6 * (size_t)q + 1)), *S = b, *Li = S + qq, *LH = Li + qq, *E = LH + qq, *K = E + qq, *Ho = K + qq, *ym = Ho + qq,
           *v = ym + q, *d = v + q, *w = d + q, *a = w + q, *e = a + q, *Z = k->A;
    if (!q) goto end;
    for (int i = 0; i < q; i++) {
        const double *x = k->tp + (size_t)(ns + o[i]) * nn;
        ym[i] = rowsum(N, x) / N; v[i] = y[o[i]] - ym[i];
        scaled(N, 1.0, x, ym[i], Z + (size_t)i * nn);
        for (int j = 0; j < q; j++) Ho[i * q + j] = h->H[o[i] * p + o[j]];
    }
    mul(0, 1, q, q, N, 1.0 / (N - 1), Z, N, Z, N, 0.0, S, q);
    double low = INFINITY;
    for (int i = 0; i < (int)qq; i++) S[i] += Ho[i];
    for (int i = 0; i < q; i++) {
        d[i] = sqrt(S[i * q + i]);
        const double r = d[i] / (fabs(ym[i]) > 1.0 ? fabs(ym[i]) : 1.0);
        if (r < low) { low = r; h->where = o[i] + 1; }
    }
    if (low <= 1e-13) { code = 2; goto end; }
    for (int i = 0; i < q; i++) for (int j = 0; j < q; j++) S[i * q + j] /= d[i] * d[j];
    if (eigh(q, S, w)) { code = 9; goto end; }
    h->stats[2 * t] = w[0];
    if (!(w[0] >= 1e-13)) { code = 3; h->info = w[0]; goto end; }
    double maha = 0.0, ld = 0.0;
    for (int i = 0; i < q; i++) { a[i] = 0.0; for (int j = 0; j < q; j++) { Li[i * q + j] = S[i * q + j] / sqrt(w[i]) / d[j]; a[i] += Li[i * q + j] * v[j]; } }
    for (int i = 0; i < q; i++) { maha += a[i] * a[i]; ld += log(w[i]) + 2.0 * log(d[i]); }
    h->stats[2 * t + 1] = maha / q;
    h->lik[t] = 0.5 * (q * 1.8378770664093454836 + ld + maha);
    /* the variance of the whitened anomalies is 1 - Li H Li': their square root of what the data leave, c / s^2 = -1 / (1 + sqrt(1 - s^2)) */
    mul(0, 0, q, q, q, 1.0, Li, q, Ho, q, 0.0, LH, q);
    mul(0, 1, q, q, q, 1.0, LH, q, Li, q, 0.0, E, q);
    if (eigh(q, E, e)) { code = 9; goto end; }
    for (int i = 0; i < q; i++) for (int j = 0; j < q; j++) {
        double s = 0.0;
        for (int l = 0; l < q; l++) s -= E[l * q + i] * E[l * q + j] / (e[l] < 1e-12 ? 1.0 - e[l] : 1.0 + sqrt(e[l]));
        K[i * q + j] = s;
    }
    mul(0, 0, q, N, q, 1.0, Li, q, Z, N, 0.0, k->ZL, N);
    update(h, k, ns, h->s, q, K, a, NULL);
    if (h->order == 2) update(h, k, ns, h->x1, q, K, a, NULL);
    update(h, k, nx, h->U, q, K, a, NULL);
    if (h->dim) update(h, k, h->dim, h->X, q, K, a, h->filtered + (size_t)t * (size_t)h->dim);
end:
    if (!q && h->dim) memcpy(h->filtered + (size_t)t * (size_t)h->dim, h->predicted + (size_t)t * (size_t)h->dim, sizeof(double) * (size_t)h->dim);
    free(o); free(b);
    return code;
}

static wk_t *prepare(const lcp_t *l, enkf_t *h)
{
    const int nx = h->nx, m = h->ns + nx, p = h->p, dim = h->dim;
    const size_t nn = (size_t)h->N, nz = (size_t)(h->ngt + h->nxx + m), rows = (size_t)(dim > m ? dim : m);
    if (!h->work) {
        wk_t *k = (wk_t *)xmalloc(sizeof(wk_t));
        const size_t a = (size_t)(m > p ? m : p) * nn;
        k->tp = (double *)xmalloc(sizeof(double) * (size_t)h->nt * nn);
        k->z2 = (double *)xmalloc(sizeof(double) * (size_t)h->nq * nn);
        k->Zq = (double *)xmalloc(sizeof(double) * nz * nn);
        k->Q = (double *)xmalloc(sizeof(double) * (size_t)l->nr * nn);
        k->W = (double *)xmalloc(sizeof(double) * (dim ? (size_t)h->nws * nn : 1));
        k->su = (double *)xmalloc(sizeof(double) * (size_t)m * nn);
        k->mean = (double *)xmalloc(sizeof(double) * rows);
        k->A = (double *)xmalloc(sizeof(double) * a);
        k->K = (double *)xmalloc(sizeof(double) * (size_t)(3 * nx * nx + nx + 1));
        k->R = (double *)xmalloc(sizeof(double) * (size_t)(2 * m + h->npc) * nn);
        k->ZL = (double *)xmalloc(sizeof(double) * (size_t)p * nn);
        k->C = (double *)xmalloc(sizeof(double) * 2 * rows * (size_t)p);
        k->D = (double *)xmalloc(sizeof(double) * (size_t)(h->nws + 2 * h->nt));
        k->z = (double *)xmalloc(sizeof(double) * (size_t)nx * nn);
        k->q = (double *)xmalloc(sizeof(double) * (size_t)l->nr);
        h->work = k;
    }
    return (wk_t *)h->work;
}

/* Periods from h->t on.  0: done; 1: members h->open[0 .. nopen-1] of period t need the complete search (their wedges into wopen, binding constraints
 * into fopen_, failed, which is 1 on return where a regime change beyond the horizon was asked for), then call again; 2: a series without spread (h->where); 3: singular forecast covariance (h->info); 4: not finite; 9: LAPACK */
int pydyn_enkf_run(lcp_t *l, enkf_t *h)
{
    const int N = h->N, ns = h->ns, nx = h->nx, dim = h->dim;
    const size_t nn = (size_t)N;
    wk_t *k = prepare(l, h);
    for (; h->t < h->T; h->t++) {
        const int t = h->t;
        if (!h->phase) {
            if (shocks_of(h, k, t)) return 9;
            if (h->shp) memcpy(h->shp + (size_t)t * (size_t)nx * nn, h->U, sizeof(double) * (size_t)nx * nn);
            if (h->order == 2) memcpy(h->Uz, h->x1, sizeof(double) * (size_t)ns * nn);
            transition(l, h, k, t);
            h->phase = 1;
            if (h->nopen) return 1;
        }
        settle(h, k, t);
        if (dim) complete(h, k, h->Uz);
        int bad = 0;
        for (int i = 0; i < N; i++) bad |= h->failed[i];
        if (bad) {
            replace(N, h->failed, h->nt, k->tp);
            if (h->order == 2) replace(N, h->failed, ns, h->x1);
            if (dim) replace(N, h->failed, dim, h->X);
        }
        memcpy(h->s, k->tp, sizeof(double) * (size_t)ns * nn);
        for (int i = 0; i < h->nt; i++) if (!isfinite(rowsum(N, k->tp + (size_t)i * nn))) return 4;
        if (dim) {
            double *a = h->predicted + (size_t)t * (size_t)dim;
            for (int i = 0; i < dim; i++) { a[i] = rowsum(N, h->X + (size_t)i * nn) / N; if (!isfinite(a[i])) return 4; }
            if (h->prior) memcpy(h->prior + (size_t)t * (size_t)dim * nn, h->X, sizeof(double) * (size_t)dim * nn);
        }
        const int code = observe(h, k, t);
        if (code) return code;
        if (h->post) {
            memcpy(h->post + (size_t)t * (size_t)dim * nn, h->X, sizeof(double) * (size_t)dim * nn);
            memcpy(h->shs + (size_t)t * (size_t)nx * nn, h->U, sizeof(double) * (size_t)nx * nn);
        }
        h->phase = 0;
    }
    return 0;
}

/* One period of the members X at the shocks U, without data (enkf.EngineTransition.step): 1 and 0 as in pydyn_enkf_run */
int pydyn_enkf_step(lcp_t *l, enkf_t *h)
{
    wk_t *k = prepare(l, h);
    if (!h->phase) {
        if (h->order == 2) memcpy(h->Uz, h->x1, sizeof(double) * (size_t)h->ns * (size_t)h->N);
        transition(l, h, k, 0);
        h->phase = 1;
        if (h->nopen) return 1;
    }
    settle(h, k, 0);
    complete(h, k, h->Uz);
    return 0;
}

void pydyn_enkf_free(enkf_t *h)
{
    wk_t *k = (wk_t *)h->work;
    if (!k) return;
    double *a[] = {k->tp, k->z2, k->Zq, k->Q, k->W, k->su, k->mean, k->A, k->K, k->R, k->ZL, k->C, k->D, k->z, k->q};
    for (size_t i = 0; i < sizeof a / sizeof *a; i++) free(a[i]);
    free(k);
    h->work = NULL;
}

/* Periods of the pruned second-order recursion for N members: x1 (ns x N) -> Fs [x1; u], x2 -> F x2 + (Q z2 + c on the rows qr), u = R z[t]; z2 as in
 * enkf_t (nq products of the rows of [x1; u]).  Every matrix by rows. */
void pydyn_enkf_burnin(int N, int periods, int ns, int nx, int nq, int nr, const double *Fs, const double *F, const double *Q, const double *c, const int *qr,
                       const int *qa, const int *qb, const double *R, const double *const *z, double *x1, double *x2)
{
    const size_t nn = (size_t)N, a = (size_t)ns * nn, b = (size_t)nx * nn;
    double *v = (double *)xmalloc(sizeof(double) * (a + b + a + (size_t)(nq + nr) * nn + 1)), *u = v + a, *y = u + b, *z2 = y + a, *g = z2 + (size_t)nq * nn;
    for (int t = 0; t < periods; t++) {
        memcpy(v, x1, sizeof(double) * a);
        mul(0, 0, nx, N, nx, 1.0, R, nx, z[t], N, 0.0, u, N);
        mul(0, 0, ns, N, ns, 1.0, F, ns, x2, N, 0.0, y, N);
        if (nr) {
            products(N, nq, qa, qb, v, ns, u, z2);
            mul(0, 0, nr, N, nq, 1.0, Q, nq, z2, N, 0.0, g, N);
            for (int i = 0; i < nr; i++) { double *x = y + (size_t)qr[i] * nn; const double *w = g + (size_t)i * nn; for (int j = 0; j < N; j++) x[j] += w[j]; }
        }
        for (int i = 0; i < ns; i++) if (c[i] != 0.0) shift(N, y + (size_t)i * nn, c[i]);
        memcpy(x2, y, sizeof(double) * a);
        mul(0, 0, ns, N, ns + nx, 1.0, Fs, ns + nx, v, N, 0.0, x1, N);
    }
    free(v);
}
