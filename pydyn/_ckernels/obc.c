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
typedef struct { key_t_ key; int used, kind, n; int *ix; double *op; } fac_t;

/* M: nr x ns by columns (LCP: gap rows, wedges).  Regime formulation: M holds [R; Wcv], occ/cond the test of OccBin */
typedef struct {
    int nr, ns, T, N, nb, k, regime;                     /* regime: T, N periods, nb wedge blocks, k condition variables */
    double *M, scale;
    fac_t *tab; int cap, n; size_t bytes;
    void *occ; int *cvmap;                               /* pydyn_occ_new object and its columns among the k variables */
    double *ys;                                          /* steady state of the k condition variables */
    double *w1, *w2, *w3; bint *piv;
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

static void clear(lcp_t *o)
{
    for (int i = 0; i < o->cap; i++) if (o->tab[i].used) { free(o->tab[i].ix); free(o->tab[i].op); }
    memset(o->tab, 0, sizeof(fac_t) * (size_t)o->cap);
    o->n = 0; o->bytes = 0;
}

void pydyn_obc_free(lcp_t *o)
{
    if (!o) return;
    clear(o);
    free(o->tab); free(o->M); free(o->w1); free(o->piv); free(o->cvmap); free(o->ys); free(o);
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
    if (o->n > 20000 || o->bytes > 256000000u) clear(o);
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

/* obc.solve_active_set for one column: 1 if solved, w (ns) the wedges; *f_ the factor of the final set (NULL: no wedges) */
CLONES
static int lcp_solve(lcp_t *o, const double *q, int maxit, double *w, const fac_t **f_)
{
    const double tol = 1e-8;
    const int nr = o->nr, ns = o->ns;
    const double sc = (1.0 > absmax(nr, q) ? 1.0 : absmax(nr, q)) * tol;
    *f_ = NULL;
    for (int i = 0; i < ns; i++) w[i] = 0.0;
    if (has_nan(nr, q)) return 0;
    if (lowest(nr, q) >= -sc) return 1;
    key_t_ seen[SEEN], K = {{0}};
    int ix[64 * WORDS], n;
    double b[64 * WORDS], x[64 * WORDS], *g = o->w3;
    for (int i = 0; i < ns; i++) if (q[i] < -tol) K.w[i >> 6] |= 1ull << (i & 63);
    for (int it = 0; it < maxit; it++) {
        for (int h = 0; h < it; h++) if (!memcmp(seen + h, &K, sizeof K)) return 0;
        seen[it] = K;
        n = 0;
        for (int j = 0; j < WORDS; j++) for (uint64_t m = K.w[j]; m; m &= m - 1) ix[n++] = 64 * j + __builtin_ctzll(m);
        const fac_t *f = NULL;
        if (n) {
            f = factor(o, &K, n, ix);
            if (!f->kind) return 0;
            for (int i = 0; i < n; i++) b[i] = q[ix[i]];
            apply(o, f, 1, b, x);
        }
        gap(ns, nr, o->M, n, ix, x, q, g);
        key_t_ D = {{0}}, A = {{0}};
        int any = 0;
        for (int i = 0; i < n; i++) if (x[i] < -tol) { D.w[ix[i] >> 6] |= 1ull << (ix[i] & 63); any = 1; }
        for (int i = 0; i < ns; i++) if (g[i] < -tol && !(K.w[i >> 6] >> (i & 63) & 1)) { A.w[i >> 6] |= 1ull << (i & 63); any = 1; }
        if (!any) {                                      /* verify_lcp */
            int ok = 1;
            for (int i = 0; i < n; i++) { ok &= x[i] >= -sc; w[ix[i]] = x[i]; }
            for (int i = 0; i < ns; i++) { const double a = fabs(w[i]), e = fabs(g[i]); ok &= g[i] >= -sc && (a < e ? a : e) <= sc; }
            if (ok && nr > ns) {
                gap(nr - ns, nr, o->M + ns, n, ix, x, q + ns, g);
                ok = lowest(nr - ns, g) >= -sc;
            }
            for (int i = 0; i < n && ok; i++) ok = !isnan(x[i]);
            if (!ok) for (int i = 0; i < ns; i++) w[i] = 0.0;
            *f_ = ok ? f : NULL;
            return ok;
        }
        for (int j = 0; j < WORDS; j++) K.w[j] = (K.w[j] & ~D.w[j]) | A.w[j];
    }
    return 0;
}

/* HigherOrderRegime._guess_verify_many for one point and one or more constraints (at most 8): q = (pa (nb T), condition variables (N k)).
 * jb: the constraint of every block */
static int regime_solve(lcp_t *o, const int *jb, const double *q, int maxit, double *w, const fac_t **f_)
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
        for (int t = T; t < N; t++) if (Z[t]) goto end;
        key_t_ K = {{0}};
        int n = 0;
        for (int j = 0; j < nb; j++) for (int t = 0; t < T; t++) if (Z[t] >> jb[j] & 1) { int i = j * T + t; ix[n++] = i; K.w[i >> 6] |= 1ull << (i & 63); }
        const fac_t *f = NULL;
        if (n) {
            f = factor(o, &K, n, ix);
            if (!f->kind) goto end;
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

/* the wedges of R columns: Q (nr x R, by rows), W (ns x R, by rows), ok (R).  jb: NULL for the LCP */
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
            ok[r0 + r] = (uint8_t)(jb ? regime_solve(o, jb, q + r * nr, 60, w + r * ns, &f) : lcp_solve(o, q + r * nr, 60, w + r * ns, &f));
            all &= ok[r0 + r];
        }
        for (int i = 0; i < ns; i++) for (int r = 0; r < m; r++) W[(size_t)i * (size_t)R + (size_t)(r0 + r)] = w[r * ns + i];
    }
    free(q);
    return all;
}

/* ================================================================================================= the particle filter's search */
enum { KM = 8, PM = 8 };
/* one evaluation: phi, whitened residual r (p), whitened Jacobian J (p x k), side, margin c, its gradient b (k) */
typedef struct { double phi, c, r[PM], J[PM * KM], b[KM]; int fl; } ev_t;

typedef struct {
    int p, k, order, nr;
    const double *H;                                     /* nr x k x k (by k, k, nr): second derivatives of the solver's inputs */
    const double *OQ;                                    /* p x k x k: of the observables without the bound */
    const double *V0o;                                   /* p x ns */
    const double *Li, *y;                                /* p x p, p (all by rows) */
    const int *jb;
    /* one particle */
    const double *qc, *QL, *oc, *OL;                     /* nr; k x nr; p; p x k */
    double *q, *w, *dw;                                  /* work */
    int64_t solves;
} srch_t;

/* A = J' J + 1, its Cholesky factor's inverse gives S; g, d, S b, s, cm: obc_pf._gauss */
typedef struct { double A[KM * KM], S[KM * KM], g[KM], d[KM], Sb[KM], s, cm, ld; } gs_t;

static void gauss(int p, int k, const double *z, const ev_t *e, const double *bb, double c, gs_t *o)
{
    double L[KM * KM], I[KM * KM];
    for (int i = 0; i < k; i++) for (int j = 0; j <= i; j++) {
        double t = i == j ? 1.0 : 0.0;
        for (int l = 0; l < p; l++) t += e->J[l * k + i] * e->J[l * k + j];
        o->A[i * k + j] = o->A[j * k + i] = t;
    }
    o->ld = 0.0;
    for (int j = 0; j < k; j++) {
        double d = o->A[j * k + j];
        for (int l = 0; l < j; l++) d -= L[j * k + l] * L[j * k + l];
        d = sqrt(d);
        L[j * k + j] = d; o->ld += log(d);
        for (int i = j + 1; i < k; i++) {
            double t = o->A[i * k + j];
            for (int l = 0; l < j; l++) t -= L[i * k + l] * L[j * k + l];
            L[i * k + j] = t / d;
        }
    }
    for (int j = 0; j < k; j++) {
        I[j * k + j] = 1.0 / L[j * k + j];
        for (int i = j + 1; i < k; i++) { double t = 0.0; for (int l = j; l < i; l++) t -= L[i * k + l] * I[l * k + j]; I[i * k + j] = t / L[i * k + i]; }
    }
    for (int i = 0; i < k; i++) for (int j = 0; j <= i; j++) {
        double t = 0.0;
        for (int l = i; l < k; l++) t += I[l * k + i] * I[l * k + j];
        o->S[i * k + j] = o->S[j * k + i] = t;
    }
    for (int i = 0; i < k; i++) { double t = z[i]; for (int l = 0; l < p; l++) t -= e->J[l * k + i] * e->r[l]; o->g[i] = t; }
    double sb = 0.0, bd = 0.0;
    for (int i = 0; i < k; i++) {
        double t = 0.0, u = 0.0;
        for (int j = 0; j < k; j++) { t += o->S[i * k + j] * o->g[j]; if (bb) u += o->S[i * k + j] * bb[j]; }
        o->d[i] = -t; o->Sb[i] = u;
    }
    if (bb) for (int i = 0; i < k; i++) { sb += o->Sb[i] * bb[i]; bd += bb[i] * o->d[i]; }
    o->s = sqrt(sb > 1e-300 || isnan(sb) ? sb : 1e-300);
    o->cm = c + bd;
}

/* residual and Jacobian in the metric of the measurement errors */
static void whiten(const srch_t *s, const double *h, const double *J, ev_t *e)
{
    const int p = s->p, k = s->k;
    for (int i = 0; i < p; i++) {
        double t = 0.0;
        for (int l = 0; l <= i; l++) t += s->Li[i * p + l] * (s->y[l] - h[l]);
        e->r[i] = t;
        for (int j = 0; j < k; j++) { double u = 0.0; for (int l = 0; l <= i; l++) u += s->Li[i * p + l] * J[l * k + j]; e->J[i * k + j] = u; }
    }
}

/* the observables without the bound and their derivatives (_Local.base_obs) */
static void smooth(const srch_t *s, const double *z, double *h, double *J)
{
    const int p = s->p, k = s->k;
    for (int i = 0; i < p; i++) {
        double t = s->oc[i];
        for (int j = 0; j < k; j++) {
            double a = 0.0;
            if (s->order == 2) for (int l = 0; l < k; l++) a += s->OQ[(i * k + j) * k + l] * z[l];
            t += (s->OL[i * k + j] + 0.5 * a) * z[j];
            J[i * k + j] = s->OL[i * k + j] + a;
        }
        h[i] = t;
    }
}

static void inputs(const srch_t *s, const double *z)
{
    const int nr = s->nr, k = s->k;
    const double *c[KM + KM * (KM + 1) / 2];
    double t[KM + KM * (KM + 1) / 2];
    int n = 0;
    for (int j = 0; j < k; j++) { t[n] = z[j]; c[n++] = s->QL + j * nr; }
    if (s->order == 2) for (int j = 0; j < k; j++) for (int l = 0; l <= j; l++) {
        t[n] = (l == j ? 0.5 : 1.0) * z[j] * z[l]; c[n++] = s->H + (size_t)(j * k + l) * (size_t)nr;
    }
    combine(nr, n, c, t, s->qc, s->q);
}

static double dinput(const srch_t *s, const double *z, int row, int j)
{
    double t = s->QL[j * s->nr + row];
    if (s->order == 2) for (int l = 0; l < s->k; l++) t += s->H[(size_t)(j * s->k + l) * (size_t)s->nr + (size_t)row] * z[l];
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

/* obc_pf._sides' ev at one point: 1 if the model has a solution there */
static int evaluate(lcp_t *o, srch_t *s, const double *z, ev_t *e)
{
    const int p = s->p, k = s->k, ns = o->ns, nr = s->nr, T = o->T;
    double h[PM], J[PM * KM];
    const fac_t *f = NULL;
    s->solves++;
    inputs(s, z);
    int ok = o->regime ? regime_solve(o, s->jb, s->q, 60, s->w, &f) : lcp_solve(o, s->q, 60, s->w, &f);
    const double *w = s->w;
    smooth(s, z, h, J);
    const int n = f ? f->n : 0;
    double wm = 1.0;
    if (n) wm = absmax(ns, w) > 1.0 ? absmax(ns, w) : 1.0;
    e->fl = 0;
    if (n) {
        if (o->regime) { for (int b = 0; b < o->nb; b++) e->fl |= fabs(w[b * T]) > 1e-9 * wm; }
        else e->fl = w[0] > 1e-9 * wm;
        double b[64 * WORDS * KM];
        double *rhs = n * k <= 64 * WORDS * KM ? b : (double *)xmalloc(sizeof(double) * (size_t)(n * k));
        for (int j = 0; j < k; j++) for (int i = 0; i < n; i++) rhs[j * n + i] = dinput(s, z, f->ix[i], j);
        apply(o, f, k, rhs, s->dw);
        if (rhs != b) free(rhs);
        for (int i = 0; i < p; i++) {
            const double *V = s->V0o + i * ns;
            double t = 0.0;
            for (int l = 0; l < n; l++) t += V[f->ix[l]] * w[f->ix[l]];
            h[i] += t;
            for (int j = 0; j < k; j++) { double u = 0.0; for (int l = 0; l < n; l++) u += V[f->ix[l]] * s->dw[j * n + l]; J[i * k + j] += u; }
        }
    }
    whiten(s, h, J, e);
    double phi = 0.0, pz = 0.0;
    for (int i = 0; i < p; i++) phi += e->r[i] * e->r[i];
    for (int j = 0; j < k; j++) pz += z[j] * z[j];
    e->phi = 0.5 * phi + 0.5 * pz;
    if (!ok || !isfinite(e->phi)) e->phi = INFINITY;
    /* the margin to the bound in the current period and its gradient */
    if (o->regime) {
        double c[64] = {0.0}, dc[64], g[64 * KM];
        const int kk = o->k;
        for (int v = 0; v < kk; v++) {
            const int row = ns + v;                      /* period 0, variable v */
            double t = s->q[row];
            for (int l = 0; l < n; l++) t += o->M[(size_t)f->ix[l] * (size_t)nr + (size_t)row] * w[f->ix[l]];
            c[v] = t;
            for (int j = 0; j < k; j++) {
                double u = dinput(s, z, row, j);
                for (int l = 0; l < n; l++) u += o->M[(size_t)f->ix[l] * (size_t)nr + (size_t)row] * s->dw[j * n + l];
                g[v * k + j] = u;
            }
        }
        e->c = distance(o, c, e->fl);
        for (int v = 0; v < kk; v++) {
            const double c0 = c[v];
            c[v] = c0 + 1e-6; const double a = distance(o, c, e->fl);
            c[v] = c0 - 1e-6; const double b = distance(o, c, e->fl);
            c[v] = c0; dc[v] = (a - b) / 2e-6;
        }
        for (int j = 0; j < k; j++) { double u = 0.0; for (int v = 0; v < kk; v++) u += dc[v] * g[v * k + j]; e->b[j] = u; }
    } else if (e->fl) {
        e->c = w[0];
        int at = 0;
        while (f->ix[at] != 0) at++;
        for (int j = 0; j < k; j++) e->b[j] = s->dw[j * n + at];
    } else {
        double t = s->q[0];
        for (int l = 0; l < n; l++) t += o->M[(size_t)f->ix[l] * (size_t)nr] * w[f->ix[l]];
        e->c = t;
        for (int j = 0; j < k; j++) {
            double u = dinput(s, z, 0, j);
            for (int l = 0; l < n; l++) u += o->M[(size_t)f->ix[l] * (size_t)nr] * s->dw[j * n + l];
            e->b[j] = u;
        }
    }
    return isfinite(e->phi);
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

/* obc_pf._sides: for N particles and the two sides the log evidence (N x 2, -inf where nothing was found), mean (N x 2 x k), covariance
 * (N x 2 x k x k).  Per particle: qc (nr), QL (k x nr), oc (p), OL (p x k).  cst: the constant of the density.  Returns the solves. */
int64_t pydyn_obc_sides(lcp_t *o, int N, int p, int k, int order, int iterations, const double *qc, const double *QL, const double *H, const double *oc,
                        const double *OL, const double *OQ, const double *V0o, const double *Li, const double *y, const int *jb, double cst,
                        double *logZ, double *mean, double *cov)
{
    static const double push[4] = {0.1, 0.5, 2.0, 5.0}, fracs[3] = {0.5, 0.25, 0.0};
    const int nr = o->nr, ns = o->ns;
    srch_t s;
    memset(&s, 0, sizeof s);
    s.p = p; s.k = k; s.order = order; s.nr = nr; s.H = H; s.OQ = OQ; s.V0o = V0o; s.Li = Li; s.y = y; s.jb = jb;
    s.q = (double *)xmalloc(sizeof(double) * (size_t)(nr + ns + ns * k + 1)); s.w = s.q + nr; s.dw = s.w + ns;
    for (int i = 0; i < N; i++) {
        s.qc = qc + (size_t)i * (size_t)nr; s.QL = QL + (size_t)i * (size_t)(k * nr); s.oc = oc + (size_t)i * (size_t)p; s.OL = OL + (size_t)i * (size_t)(p * k);
        double z0[KM] = {0.0}, zt[KM], h[PM], J[PM * KM];
        ev_t E0, E, Et;
        gs_t G;
        for (int r = 0; r < (order == 2 ? 3 : 1); r++) { /* the mode without the bound */
            smooth(&s, z0, h, J);
            whiten(&s, h, J, &Et);
            gauss(p, k, z0, &Et, NULL, 0.0, &G);
            for (int j = 0; j < k; j++) z0[j] += G.d[j];
        }
        if (!evaluate(o, &s, z0, &E0)) for (int f = 0; f < 3; f++) {
            for (int j = 0; j < k; j++) zt[j] = z0[j] * fracs[f];
            if (evaluate(o, &s, zt, &Et)) { memcpy(z0, zt, sizeof zt); E0 = Et; break; }
        }
        double best = E0.phi;
        for (int side = 0; side < 2; side++) {
            double zc[KM];
            memcpy(zc, z0, sizeof zc);
            E = E0;
            int have = E.fl == side && isfinite(E.phi), todo = !have && isfinite(E.phi);
            if (todo) {
                double nb = 0.0;
                for (int j = 0; j < k; j++) nb += E.b[j] * E.b[j];
                nb = sqrt(nb);
                const double dist = fabs(E.c) / (nb > 1e-300 ? nb : 1e-300);
                todo = 0.5 * dist * dist < best + 20;
            }
            for (int q = 0; q < 4 && todo; q++) {
                gauss(p, k, zc, &E, E.b, E.c, &G);
                const double a = (E.c / G.s + push[q]) / G.s;
                int bad = 0;
                for (int j = 0; j < k; j++) { zt[j] = zc[j] - G.Sb[j] * a; bad |= !(fabs(zt[j]) <= 40); }
                if (bad) break;
                if (!evaluate(o, &s, zt, &Et)) break;
                memcpy(zc, zt, sizeof zc); E = Et;
                if (Et.fl == side) { have = 1; todo = 0; }
            }
            if (!have) continue;
            double alpha = 1.0;
            int conv = 0;
            for (int it = 0; it < iterations; it++) {
                gauss(p, k, zc, &E, E.b, E.c, &G);
                const double up = 0.02 * G.s - G.cm;
                double d[KM], len2 = 0.0;
                for (int j = 0; j < k; j++) d[j] = G.d[j] + G.Sb[j] * ((up > 0.0 ? up : 0.0) / (G.s * G.s));
                for (int j = 0; j < k; j++) for (int l = 0; l < k; l++) len2 += d[j] * G.A[j * k + l] * d[l];
                if (len2 < 0.02) conv = 1;
                if (!(len2 >= 0.02 && alpha > 0.02)) break;
                for (int j = 0; j < k; j++) zt[j] = zc[j] + alpha * d[j];
                evaluate(o, &s, zt, &Et);
                if (Et.phi < E.phi && Et.fl == side) { memcpy(zc, zt, sizeof zc); E = Et; alpha = 2 * alpha < 1.0 ? 2 * alpha : 1.0; }
                else alpha *= 0.35;
            }
            if (E.phi < best) best = E.phi;
            gauss(p, k, zc, &E, E.b, E.c, &G);
            const double delta = G.cm / G.s, lPhi = log_ndtr(delta), lam = exp(-0.5 * delta * delta - 0.91893853320467274178 - lPhi);
            double gain = 0.0, mu[KM], C[KM * KM], shr = lam * (lam + delta);
            for (int j = 0; j < k; j++) gain -= G.g[j] * G.d[j];
            const double lz = -E.phi + (conv ? 0.5 * gain + lPhi : 0.0) - G.ld;
            shr = shr < 0.0 ? 0.0 : shr > 0.999 ? 0.999 : shr;
            for (int j = 0; j < k; j++) mu[j] = conv ? zc[j] + G.d[j] + G.Sb[j] * (lam / G.s) : zc[j];
            for (int j = 0; j < k; j++) for (int l = 0; l < k; l++) C[j * k + l] = conv ? G.S[j * k + l] - G.Sb[j] * G.Sb[l] * (shr / (G.s * G.s)) : G.S[j * k + l];
            if (!isfinite(lz) || !finite_k(k, mu)) continue;
            logZ[2 * i + side] = lz + cst;
            memcpy(mean + (size_t)(2 * i + side) * (size_t)k, mu, sizeof(double) * (size_t)k);
            memcpy(cov + (size_t)(2 * i + side) * (size_t)(k * k), C, sizeof(double) * (size_t)(k * k));
        }
    }
    free(s.q);
    return s.solves;
}

/* The draws of one period of obc_pf.regime_particle_filter from the mixture of the two sides (Student, `dof`; infinite: Gaussian) and the shocks'
 * own law: for particle i with ancestor anc[i] and component comp[i] the shocks z (k x N, by rows), their log density lp and the log density of
 * the mixture lq.  mix: N x 3 probabilities (of the ancestors, before the choice); eta: k x N; cst: the constant of the component's density. */
void pydyn_obc_draw(int N, int k, const int64_t *anc, const int64_t *comp, const double *mean, const double *cov, const double *mix, double scale,
                    double dof, double cst, const double *eta, const double *chi, double *z, double *lp, double *lq)
{
    const double l2pi = 0.5 * k * 1.8378770664093454836;
    for (int i = 0; i < N; i++) {
        const int64_t a = anc[i];
        double L[2][KM * KM], ld[2], x[KM], v[3], zz = 0.0, mx = -INFINITY, s = 0.0;
        for (int c = 0; c < 2; c++) {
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
void pydyn_obc_observe(lcp_t *o, int N, int p, int k, int order, const double *qc, const double *QL, const double *H, const double *oc, const double *OL,
                       const double *OQ, const double *V0o, const int *jb, const double *z, double *out, uint8_t *ok)
{
    const int nr = o->nr, ns = o->ns;
    srch_t s;
    memset(&s, 0, sizeof s);
    s.p = p; s.k = k; s.order = order; s.nr = nr; s.H = H; s.OQ = OQ; s.V0o = V0o; s.jb = jb;
    s.q = (double *)xmalloc(sizeof(double) * (size_t)(nr + ns)); s.w = s.q + nr;
    for (int i = 0; i < N; i++) {
        double x[KM], h[PM], J[PM * KM];
        const fac_t *f = NULL;
        for (int j = 0; j < k; j++) x[j] = z[j * N + i];
        s.qc = qc + (size_t)i * (size_t)nr; s.QL = QL + (size_t)i * (size_t)(k * nr); s.oc = oc + (size_t)i * (size_t)p; s.OL = OL + (size_t)i * (size_t)(p * k);
        inputs(&s, x);
        ok[i] = (uint8_t)(o->regime ? regime_solve(o, jb, s.q, 60, s.w, &f) : lcp_solve(o, s.q, 60, s.w, &f));
        smooth(&s, x, h, J);
        for (int l = 0; l < p; l++) {
            double t = h[l];
            if (f) for (int j = 0; j < f->n; j++) t += V0o[l * ns + f->ix[j]] * s.w[f->ix[j]];
            out[l * N + i] = t;
        }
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
        if (!(jb ? regime_solve(l, jb, q, 60, w, &f) : lcp_solve(l, q, 60, w, &f))) break;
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
    if (!(jb ? regime_solve(l, jb, q, 60, w, &f) : lcp_solve(l, q, 60, w, &f))) return 0;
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
        if (!(jb ? regime_solve(l, jb, q, 60, w, &f) : lcp_solve(l, q, 60, w, &f))) break;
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
