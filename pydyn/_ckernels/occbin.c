/* This file is part of pydyn.
 *
 * Compiled loops of pydyn.occbin.Occbin.simulate (matlab/+occbin/solve_one_constraint.m, solve_two_constraints.m), of the
 * piecewise Kalman filter pydyn.occbin_filter._pkf_forward (missing_observations_kalman_filter.m, kalman_update_engine.m,
 * kalman_update_algo_1.m) and of the inversion filter (IVF_core.m, csolve.m), ports of Dynare 7.2 files (see the headers of
 * those Python modules for authors and licences), modified in 2026.
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as
 * published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is
 * distributed WITHOUT ANY WARRANTY; see the GNU General Public License (file LICENSE) for details.
 *
 * TWO ARITHMETICS.  exact = 1: every product, inverse and determinant as numpy evaluates the Python code (pydyn_c_matmul of
 * kalman.c, gesv and getrf of numpy's OpenBLAS), so the results are those of the Python code bit for bit.  exact = 0
 * (reflapack.regroup()): products with columns of the decision rule that are exactly zero are left out, and the constraints beyond
 * the last binding period are read from one matrix product (rows of the powers of the reference rule) instead of 200 of them.
 *
 * REGIMES ARE NODES.  The rule of a period depends on the regimes from that period to the last binding one, so the guesses form a
 * trie keyed from the end; the node of a guess is also its regime (map_regime.m), and the regime one period later is the
 * parent.  Everything unusual (a regime matrix not yet known, a singular rule, an error of the solver inside the filter, extra regime
 * guesses) goes back to Python, which keeps the definition. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize ("O3")                               /* (no option that changes floating-point results) */
#if defined(__x86_64__) && defined(__linux__)
#define CLONES __attribute__((target_clones("avx2", "default")))
#endif
#define IVDEP _Pragma("GCC ivdep")
#endif
#ifndef CLONES
#define CLONES
#endif
#ifndef IVDEP
#define IVDEP
#endif

typedef int64_t bint;
void pydyn_c_matmul(bint m, bint n, bint p, const double *A, bint am, bint an, const double *B, bint bn, bint bp, double *C);
#define MUL pydyn_c_matmul

typedef void (*gesv_t)(bint *, bint *, double *, bint *, bint *, double *, bint *, bint *);
typedef void (*getrf_t)(bint *, bint *, double *, bint *, bint *, bint *);
typedef void (*call_t)(int what, double *x);             /* numpy's log (what = 0, x[0]) and _engine's combination of two likelihoods (1) */
static gesv_t f_gesv;
static getrf_t f_getrf;
void pydyn_occ_set(void *gesv, void *getrf) { f_gesv = (gesv_t)gesv; f_getrf = (getrf_t)getrf; }

enum { NEED_REG = -1, NEED_RULE = -2, GIVE_UP = -3 };
enum { KMAX = 3 };

/* a regime's matrices; exact = 0: also Bc (B by columns), Ac (the nf non-zero columns f of A), Cc (columns s of C) */
typedef struct { const double *C, *B, *A, *J, *D; bint cs[2], bs[2], as[2], js[2]; int known, nf; int *f; double *Bc, *Ac, *Cc; } reg_t;
/* the rule of a period: T (n x m; by rows if exact, else by columns), R (by rows), c; Tq, cq: rows q of T (by columns) and c */
typedef struct { double *T, *R, *c, *Tq, *cq; int parent, code, len; int child[1 << KMAX]; } node_t;

/* one side of a condition in postfix form: op 0 push column a, 1 push constant b, 2..5 + - * /, 6 negate, 7 abs */
typedef struct { int nop, *op, *a; double *b; } prog_t;
typedef struct { prog_t bl, br, rl, rr, eb, er; int bop, rop; } con_t;    /* op: 0 none, 1 <, 2 >, 3 <=, 4 >= */

typedef struct {
    int n, nx, k, exact;
    int m, *s, *sidx;                        /* columns kept of the rules (exact: all) and their inverse */
    int ncv, *cv;                            /* variables of the constraints */
    int nq, *q;                              /* exact = 0: rows s, then cv */
    double *ys, *P, *Q, *Pq;
    double *W; int nW, capW;                 /* exact = 0: rows cv of P^(j+1) (columns s), j = 0.. */
    double *wlast;
    reg_t reg[1 << KMAX];
    con_t con[KMAX];
    node_t *nd; int nn, capn;
    int64_t bytes, budget;
    int need_node, need_code;
    double *work, *x; int capx;              /* x: (ncv + 6 k + 8 + stack) columns of capx rows */
    int depth;
    bint *piv;
    call_t cb;
} occ_t;

static void *xmalloc(size_t k) { void *p = malloc(k ? k : 1); if (!p) abort(); return p; }
static int *icopy(int k, const int *x) { int *p = (int *)xmalloc(sizeof(int) * (size_t)k); memcpy(p, x, sizeof(int) * (size_t)k); return p; }

void pydyn_occ_free(occ_t *o)
{
    if (!o) return;
    for (int i = 0; i < o->nn; i++) free(o->nd[i].T);
    for (int i = 0; i < 1 << KMAX; i++) { free(o->reg[i].f); free(o->reg[i].Bc); }
    for (int j = 0; j < o->k; j++) {
        prog_t *p = &o->con[j].bl;
        for (int i = 0; i < 6; i++) { free(p[i].op); free(p[i].a); free(p[i].b); }
    }
    free(o->nd); free(o->s); free(o->sidx); free(o->cv); free(o->q); free(o->ys); free(o->P); free(o->Q); free(o->Pq); free(o->W);
    free(o->wlast); free(o->work); free(o->x); free(o->piv); free(o);
}

static void compact(const occ_t *o, node_t *v)           /* rows q of T (columns s) and of c */
{
    if (o->exact) return;
    for (int j = 0; j < o->m; j++) for (int i = 0; i < o->nq; i++) v->Tq[j * o->nq + i] = v->T[j * o->n + o->q[i]];
    for (int i = 0; i < o->nq; i++) v->cq[i] = v->c[o->q[i]];
}

/* memory of a rule: T (n x m), R (n x nx), c (n), Tq (nq x m), cq (nq) */
static node_t *new_node(occ_t *o, int parent, int code)
{
    if (o->nn == o->capn) {
        o->capn = o->capn ? 2 * o->capn : 64;
        o->nd = (node_t *)realloc(o->nd, sizeof(node_t) * (size_t)o->capn);
        if (!o->nd) abort();
    }
    node_t *v = o->nd + o->nn;
    size_t n = (size_t)o->n, m = (size_t)o->m, nq = (size_t)o->nq;
    v->T = (double *)xmalloc(sizeof(double) * (n * m + n * (size_t)o->nx + n + nq * m + nq));
    v->R = v->T + n * m; v->c = v->R + n * (size_t)o->nx; v->Tq = v->c + n; v->cq = v->Tq + nq * m;
    v->parent = parent; v->code = code; v->len = parent < 0 ? 0 : o->nd[parent].len + 1;
    memset(v->child, 0, sizeof v->child);
    return v;
}

static void grow_x(occ_t *o, int L)
{
    if (L <= o->capx) return;
    o->capx = L + 64;
    free(o->x);
    o->x = (double *)xmalloc(sizeof(double) * (size_t)o->capx * (size_t)(o->ncv + 4 + o->depth));
}

/* P, Q: C order.  s: the m columns of P and of the regimes' C that can be non-zero.  prog: for every constraint six programs (bind lhs, rhs,
 * relax lhs, rhs, error_bind, error_relax), each as nop, then nop triples (op, a, index of a constant); ops: 2 per constraint */
occ_t *pydyn_occ_new(int n, int nx, int k, int exact, int m, const int *s, int ncv, const int *cv, const double *P, const double *Q,
                     const double *ys, const int *prog, const double *cst, const int *ops, int64_t budget, void *cb)
{
    occ_t *o = (occ_t *)calloc(1, sizeof(occ_t));
    if (!o) abort();
    o->n = n; o->nx = nx; o->k = k; o->exact = exact; o->budget = budget; o->cb = (call_t)cb; o->ncv = ncv;
    o->cv = icopy(ncv, cv);
    o->sidx = (int *)xmalloc(sizeof(int) * (size_t)n);
    o->m = exact ? n : m;
    o->s = (int *)xmalloc(sizeof(int) * (size_t)n);
    for (int i = 0; i < n; i++) o->sidx[i] = -1;
    for (int i = 0; i < o->m; i++) { o->s[i] = exact ? i : s[i]; o->sidx[o->s[i]] = i; }
    o->nq = exact ? 0 : m + ncv;
    o->q = (int *)xmalloc(sizeof(int) * (size_t)(o->nq + 1));
    for (int i = 0; i < o->nq; i++) o->q[i] = i < m ? s[i] : cv[i - m];
    o->ys = (double *)xmalloc(sizeof(double) * (size_t)n); memcpy(o->ys, ys, sizeof(double) * (size_t)n);
    o->P = (double *)xmalloc(sizeof(double) * (size_t)n * (size_t)n); memcpy(o->P, P, sizeof(double) * (size_t)n * (size_t)n);
    o->Q = (double *)xmalloc(sizeof(double) * (size_t)n * (size_t)nx); memcpy(o->Q, Q, sizeof(double) * (size_t)n * (size_t)nx);
    o->depth = 1;
    for (int j = 0; j < k; j++) {
        prog_t *p = &o->con[j].bl;
        for (int i = 0; i < 6; i++) {
            int nop = *prog++;
            p[i].nop = nop;
            p[i].op = (int *)xmalloc(sizeof(int) * (size_t)nop); p[i].a = (int *)xmalloc(sizeof(int) * (size_t)nop);
            p[i].b = (double *)xmalloc(sizeof(double) * (size_t)nop);
            int d = 0;
            for (int l = 0; l < nop; l++, prog += 3) {
                p[i].op[l] = prog[0]; p[i].a[l] = prog[1]; p[i].b[l] = prog[0] == 1 ? cst[prog[2]] : 0.0;
                if (prog[0] < 2 && ++d > o->depth) o->depth = d;
                if (prog[0] >= 2 && prog[0] <= 5) d--;
            }
        }
        o->con[j].bop = ops[2 * j]; o->con[j].rop = ops[2 * j + 1];
    }
    o->depth *= 2;
    size_t N = (size_t)n, X = N + (size_t)nx + 1;
    o->work = (double *)xmalloc(sizeof(double) * (6 * N * N + 4 * N * X + 8 * N + 64));
    o->piv = (bint *)xmalloc(sizeof(bint) * (N + 1));
    node_t *v = new_node(o, -1, 0);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < o->m; j++) v->T[exact ? i * n + j : j * n + i] = P[i * n + o->s[j]];
        v->c[i] = 0.0;
    }
    memcpy(v->R, Q, sizeof(double) * N * (size_t)nx);
    compact(o, v);
    o->nn = 1;
    if (!exact) {
        o->Pq = (double *)xmalloc(sizeof(double) * (size_t)(m * m + 1));
        for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) o->Pq[i * m + j] = P[s[i] * n + s[j]];
        o->wlast = (double *)xmalloc(sizeof(double) * (size_t)(ncv * m + 1));
        for (int i = 0; i < ncv; i++) for (int j = 0; j < m; j++) o->wlast[i * m + j] = P[cv[i] * n + s[j]];
    }
    return o;
}

/* rows cv of P^1 .. P^H: W[(j * m + l) * capW + t] is the response of variable cv[j] after t + 1 periods to state l */
static void horizon(occ_t *o, int H)
{
    const int m = o->m, c = o->ncv;
    if (H <= o->nW) return;
    if (H > o->capW) {
        int cap = H + 64;
        double *W = (double *)xmalloc(sizeof(double) * (size_t)(cap * c * m + 1));
        for (int j = 0; j < c * m; j++) if (o->nW) memcpy(W + j * cap, o->W + j * o->capW, sizeof(double) * (size_t)o->nW);
        free(o->W);
        o->W = W; o->capW = cap;
    }
    const int cap = o->capW;
    double *w = o->wlast;                                /* the row after the last one stored */
    for (; o->nW < H; o->nW++) {
        for (int j = 0; j < c; j++) {
            double *row = w + j * m, *u = o->work;
            for (int l = 0; l < m; l++) { o->W[(j * m + l) * cap + o->nW] = row[l]; u[l] = 0.0; }
            for (int i = 0; i < m; i++) for (int l = 0; l < m; l++) u[l] += row[i] * o->Pq[i * m + l];
            memcpy(row, u, sizeof(double) * (size_t)m);
        }
    }
}

int pydyn_occ_regime(occ_t *o, int code, const void **p, const int64_t *st)
{
    reg_t *r = o->reg + code;
    int n = o->n;
    r->C = (const double *)p[0]; r->B = (const double *)p[1]; r->A = (const double *)p[2]; r->J = (const double *)p[3]; r->D = (const double *)p[4];
    for (int i = 0; i < 2; i++) { r->cs[i] = st[i]; r->bs[i] = st[2 + i]; r->as[i] = st[4 + i]; r->js[i] = st[6 + i]; }
    free(r->f);
    r->f = (int *)xmalloc(sizeof(int) * (size_t)n); r->nf = 0;
    for (int j = 0; j < n; j++) {
        int a = 0, c = 0;
        for (int i = 0; i < n; i++) { a |= !(r->A[i * r->as[0] + j * r->as[1]] == 0.0); c |= !(r->C[i * r->cs[0] + j * r->cs[1]] == 0.0); }
        if (a) r->f[r->nf++] = j;
        if (c && o->sidx[j] < 0) return 1;               /* a lagged variable the caller did not name */
    }
    if (!o->exact) {
        const int m = o->m;
        free(r->Bc);
        r->Bc = (double *)xmalloc(sizeof(double) * (size_t)(n * (n + r->nf + m)));
        r->Ac = r->Bc + n * n; r->Cc = r->Ac + n * r->nf;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) r->Bc[j * n + i] = r->B[i * r->bs[0] + j * r->bs[1]];
            for (int j = 0; j < r->nf; j++) r->Ac[j * n + i] = r->A[i * r->as[0] + r->f[j] * r->as[1]];
            for (int j = 0; j < m; j++) r->Cc[j * n + i] = r->C[i * r->cs[0] + o->s[j] * r->cs[1]];
        }
    }
    r->known = 1;
    return 0;
}

/* y += A x[f] for the nf columns of A */
CLONES
static void add_columns(int n, int nf, const double *A, const double *x, const int *f, double *restrict y)
{
    for (int l = 0; l < nf; l++) {
        const double b = x[f[l]], *a = A + l * n;
        for (int i = 0; i < n; i++) y[i] += a[i] * b;
    }
}

/* the recursion step of Occbin.rules: T = -(B + A T_next) \ C, ... */
static int make_rule(occ_t *o, int parent, int code)
{
    const int n = o->n, nx = o->nx, m = o->m;
    const reg_t *g = o->reg + code;
    if (!g->known) { o->need_node = parent; o->need_code = code; return NEED_REG; }
    int64_t size = 8 * ((int64_t)n * n + (int64_t)n * nx + n);
    if (o->bytes + size > o->budget) return GIVE_UP;
    node_t *v = new_node(o, parent, code);
    const node_t *u = o->nd + parent;
    double *M = o->work, *X = M + n * n, *w = X + n * (n + nx + 1), *y = w + n * n;
    bint N = n, nr = m + nx + 1, info = 0;
    /* column-major copies of -(B + A T_next) and of [C, J, A c_next + D] */
    if (o->exact) {
        MUL(n, n, n, g->A, g->as[0], g->as[1], u->T, n, 1, w);
        MUL(n, n, 1, g->A, g->as[0], g->as[1], u->c, 1, 0, y);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) M[j * n + i] = -(g->B[i * g->bs[0] + j * g->bs[1]] + w[i * n + j]);
            for (int j = 0; j < m; j++) X[j * n + i] = g->C[i * g->cs[0] + j * g->cs[1]];
        }
    } else {
        memcpy(M, g->Bc, sizeof(double) * (size_t)(n * n));
        for (int j = 0; j < m; j++) add_columns(n, g->nf, g->Ac, u->T + j * n, g->f, M + o->s[j] * n);
        for (int i = 0; i < n * n; i++) M[i] = -M[i];
        memcpy(X, g->Cc, sizeof(double) * (size_t)(n * m));
        for (int i = 0; i < n; i++) y[i] = 0.0;
        add_columns(n, g->nf, g->Ac, u->c, g->f, y);
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < nx; j++) X[(m + j) * n + i] = g->J[i * g->js[0] + j * g->js[1]];
        X[(m + nx) * n + i] = y[i] + g->D[i];
    }
    f_gesv(&N, &nr, M, &N, o->piv, X, &N, &info);
    int bad = info != 0;
    if (!bad) {
        double mx = 0.0; int nan = 0;
        for (bint i = 0; i < n * nr; i++) { double a = fabs(X[i]); if (a > mx) mx = a; if (isnan(a)) nan = 1; }
        bad = !nan && mx > 1e10;
    }
    if (bad) { free(v->T); o->need_node = parent; o->need_code = code; return NEED_RULE; }        /* occbin._regime_solve */
    for (int i = 0; i < n; i++) {
        if (o->exact) for (int j = 0; j < m; j++) v->T[i * m + j] = X[j * n + i];
        for (int j = 0; j < nx; j++) v->R[i * nx + j] = X[(m + j) * n + i];
        v->c[i] = X[(m + nx) * n + i];
    }
    if (!o->exact) memcpy(v->T, X, sizeof(double) * (size_t)(n * m));
    compact(o, v);
    o->bytes += size;
    o->nd[parent].child[code] = o->nn;
    return o->nn++;
}

/* a rule computed by Python (T: n x n) */
int pydyn_occ_put(occ_t *o, int parent, int code, const double *T, const double *R, const double *c)
{
    int64_t size = 8 * ((int64_t)o->n * o->n + (int64_t)o->n * o->nx + o->n);
    if (o->bytes + size > o->budget) return GIVE_UP;
    node_t *v = new_node(o, parent, code);
    for (int i = 0; i < o->n; i++) for (int j = 0; j < o->m; j++) v->T[o->exact ? i * o->m + j : j * o->n + i] = T[i * o->n + o->s[j]];
    memcpy(v->R, R, sizeof(double) * (size_t)(o->n * o->nx));
    memcpy(v->c, c, sizeof(double) * (size_t)o->n);
    compact(o, v);
    o->bytes += size;
    o->nd[parent].child[code] = o->nn;
    return o->nn++;
}

void pydyn_occ_need(const occ_t *o, int *out) { out[0] = o->need_node; out[1] = o->need_code; }
int pydyn_occ_nodes(const occ_t *o) { return o->nn; }

/* parent, code and length of a node */
void pydyn_occ_node(const occ_t *o, int i, int *out) { out[0] = o->nd[i].parent; out[1] = o->nd[i].code; out[2] = o->nd[i].len; }

void pydyn_occ_get(const occ_t *o, int i, double *T, double *R, double *c)
{
    const node_t *v = o->nd + i;
    memset(T, 0, sizeof(double) * (size_t)(o->n * o->n));
    for (int a = 0; a < o->n; a++) for (int j = 0; j < o->m; j++) T[a * o->n + o->s[j]] = v->T[o->exact ? a * o->m + j : j * o->n + a];
    memcpy(R, v->R, sizeof(double) * (size_t)(o->n * o->nx));
    memcpy(c, v->c, sizeof(double) * (size_t)o->n);
}

/* Occbin.tmax: the last row at which the guess changes, plus one */
static int tmax(const uint8_t *b, int L)
{
    for (int i = L - 1; i > 0; i--) if (b[i] != b[i - 1]) return i;
    return 0;
}

/* the node of a guess (its rules are made on the way); a negative status otherwise */
static int find(occ_t *o, const uint8_t *b, int L)
{
    int T = tmax(b, L), node = 0;
    for (int i = T - 1; i >= 0; i--) {
        int c = b[i];
        if (i == T - 1) c = o->k == 1 ? 1 : (c ? c : 2);
        int ch = o->nd[node].child[c];
        if (!ch) { ch = make_rule(o, node, c); if (ch < 0) return ch; }
        node = ch;
    }
    return node;
}

int pydyn_occ_find(occ_t *o, const uint8_t *b, int L) { return find(o, b, L); }

/* y = c + T x for T by columns */
CLONES
static void affine(int n, int m, const double *T, const double *c, const double *x, double *restrict y)
{
    for (int i = 0; i < n; i++) y[i] = c[i];
    for (int j = 0; j < m; j++) { const double b = x[j], *t = T + j * n; for (int i = 0; i < n; i++) y[i] += t[i] * b; }
}

/* y = T x + c (+ R u): the first period of a rule, all variables */
static void first_period(const occ_t *o, const node_t *v, const double *x, const double *u, double *y)
{
    const int n = o->n, m = o->m, nx = o->nx;
    if (o->exact) {
        double *w = o->work;
        MUL(n, n, 1, v->T, n, 1, x, 1, 0, y);
        if (v->parent >= 0) for (int i = 0; i < n; i++) y[i] += v->c[i];
        if (u) { MUL(n, nx, 1, v->R, nx, 1, u, 1, 0, w); for (int i = 0; i < n; i++) y[i] += w[i]; }
        return;
    }
    double a[256];
    for (int j = 0; j < m; j++) a[j] = x[o->s[j]];
    affine(n, m, v->T, v->c, a, y);
    if (u) for (int j = 0; j < nx; j++) if (u[j] != 0.0) for (int i = 0; i < n; i++) y[i] += v->R[i * nx + j] * u[j];
}

/* p[t] = sum_l W[l * cap + t] a[l] + y */
CLONES
static void beyond(int H, int m, const double *W, int cap, const double *a, double y, double *restrict p)
{
    for (int i = 0; i < H; i++) p[i] = 0.0;
    for (int l = 0; l < m; l++) { const double b = a[l], *w = W + l * cap; for (int i = 0; i < H; i++) p[i] += w[i] * b; }
    for (int i = 0; i < H; i++) p[i] = p[i] + y;
}

/* the constraints' variables over L periods (levels), columns of capx rows in o->x */
static void path(occ_t *o, int node, const double *x, const double *u, int L)
{
    const int n = o->n, m = o->m, c = o->ncv, cap = o->capx;
    double *out = o->x;
    if (o->exact) {
        double *z = o->work + 6 * n * n, *y = z + n;
        for (int t = 0; t < L; t++) {
            const node_t *v = o->nd + node;
            first_period(o, v, t ? y : x, t ? NULL : u, z);
            for (int j = 0; j < c; j++) out[j * cap + t] = z[o->cv[j]] + o->ys[o->cv[j]];
            if (v->parent >= 0) node = v->parent;
            double *w = z; z = y; y = w;
        }
        return;
    }
    double a[256], b[2 * 256];
    const int nx = o->nx, nq = o->nq;
    for (int j = 0; j < m; j++) a[j] = x[o->s[j]];
    int t = 0;
    for (; t < L; t++) {
        const node_t *v = o->nd + node;
        if (t && v->parent < 0) break;
        affine(nq, m, v->Tq, v->cq, a, b);
        if (!t) for (int j = 0; j < nx; j++) if (u[j] != 0.0) for (int i = 0; i < nq; i++) b[i] += v->R[o->q[i] * nx + j] * u[j];
        for (int i = 0; i < c; i++) out[i * cap + t] = b[m + i] + o->ys[o->cv[i]];
        memcpy(a, b, sizeof(double) * (size_t)m);
        if (v->parent >= 0) node = v->parent;
    }
    if (t < L) {
        horizon(o, L - t);
        for (int j = 0; j < c; j++) {
            double *p = out + j * cap + t;
            beyond(L - t, m, o->W + j * m * o->capW, o->capW, a, o->ys[o->cv[j]], p);
        }
    }
}

/* a program over L periods: the values (in one of the stack's columns, or the variable's own column) */
CLONES
static const double *eval(occ_t *o, const prog_t *p, int L, int slot)
{
    double *base = o->x + (size_t)o->capx * (size_t)(o->ncv + 4 + slot * (o->depth / 2));
    const double *st[64];
    int d = 0;
    for (int l = 0; l < p->nop; l++) {
        int op = p->op[l];
        double *r = base + (size_t)o->capx * (size_t)(op < 2 ? d : op < 6 ? d - 2 : d - 1);
        if (op == 0) { st[d++] = o->x + (size_t)o->capx * (size_t)p->a[l]; continue; }
        if (op == 1) { const double b = p->b[l]; for (int i = 0; i < L; i++) r[i] = b; st[d++] = r; continue; }
        const double *y = st[d - 1];
        if (op == 6) { IVDEP for (int i = 0; i < L; i++) r[i] = -y[i]; st[d - 1] = r; continue; }
        if (op == 7) { IVDEP for (int i = 0; i < L; i++) r[i] = fabs(y[i]); st[d - 1] = r; continue; }
        const double *x = st[d - 2];
        if (op == 2) IVDEP for (int i = 0; i < L; i++) r[i] = x[i] + y[i];
        else if (op == 3) IVDEP for (int i = 0; i < L; i++) r[i] = x[i] - y[i];
        else if (op == 4) IVDEP for (int i = 0; i < L; i++) r[i] = x[i] * y[i];
        else IVDEP for (int i = 0; i < L; i++) r[i] = x[i] / y[i];
        d--; st[d - 1] = r;
    }
    return st[0];
}

CLONES
static void compare(int op, int L, const double *a, const double *b, int bit, uint8_t *restrict out)
{
    if (op == 1) for (int i = 0; i < L; i++) out[i] |= (uint8_t)((a[i] < b[i]) << bit);
    else if (op == 2) for (int i = 0; i < L; i++) out[i] |= (uint8_t)((a[i] > b[i]) << bit);
    else if (op == 3) for (int i = 0; i < L; i++) out[i] |= (uint8_t)((a[i] <= b[i]) << bit);
    else for (int i = 0; i < L; i++) out[i] |= (uint8_t)((a[i] >= b[i]) << bit);
}

/* options of occbin.solver */
typedef struct {
    int maxit, check_ahead, has_max, max_check, curb, periodic, threshold, strict, reset_ahead, reset_regime, truncation, pad;
} opt_t;

/* the state of a run over shock periods */
typedef struct {
    uint8_t *bi, *hist, *bind, *rel, *nw; int L, cap, maxit, *hL, n0;
    double *err, *nviol; uint8_t *viol;
    int node, it, is_periodic, chosen, selected;         /* results of the last period: node of the guess whose path was kept */
} run_t;

static void run_init(run_t *r, int maxit, int cap)
{
    memset(r, 0, sizeof *r);
    r->maxit = maxit; r->cap = cap;
    size_t c = (size_t)cap;
    r->bi = (uint8_t *)xmalloc(c * 4 + c * (size_t)maxit); r->bind = r->bi + c; r->rel = r->bind + c; r->nw = r->rel + c; r->hist = r->nw + c;
    r->hL = (int *)xmalloc(sizeof(int) * (size_t)(maxit + 1));
    r->err = (double *)xmalloc(sizeof(double) * 2 * (size_t)(maxit + 1)); r->nviol = r->err + maxit + 1;
    r->viol = (uint8_t *)xmalloc((size_t)(maxit + 1));
}
static void run_free(run_t *r) { free(r->bi); free(r->hL); free(r->err); free(r->viol); }

static int run_grow(run_t *r, int need)                  /* more rows than the buffers hold */
{
    if (need <= r->cap) return 0;
    int cap = 2 * need, old = r->cap;
    uint8_t *b = (uint8_t *)xmalloc((size_t)cap * (size_t)(4 + r->maxit));
    for (int i = 0; i < 4 + r->maxit; i++) memcpy(b + (size_t)i * (size_t)cap, r->bi + (size_t)i * (size_t)old, (size_t)old);
    free(r->bi);
    size_t c = (size_t)cap;
    r->bi = b; r->bind = b + c; r->rel = b + 2 * c; r->nw = b + 3 * c; r->hist = b + 4 * c; r->cap = cap;
    return 1;
}
#define HIST(r_, i_) ((r_)->hist + (size_t)(i_) * (size_t)(r_)->cap)

static void rows_of(const occ_t *o, int node, uint8_t *b) { for (int i = 0; o->nd[node].parent >= 0; node = o->nd[node].parent) b[i++] = (uint8_t)o->nd[node].code; }

/* One period of Occbin.simulate with a shock (or the first one): the iteration on the regime guess in r->bi (r->L rows).  guess >= 0: init_regime.
 * 0, Dynare's code 310-313, or a negative status. */
static int solve_period(occ_t *o, run_t *r, const opt_t *op, int guess, int n_reset, const double *y0, const double *u, int first)
{
    const int k = o->k, full = (1 << k) - 1;
    int changed = 1, increased = 0, is_loop = 0, it = 0, node = 0, used = 0;
    r->is_periodic = 0; r->chosen = 0; r->selected = 0;
    (void)first;
    while (changed && it < op->maxit && !r->is_periodic && !is_loop) {
        it++;
        if (r->bi[r->L - 1] && !(op->has_max && r->n0 >= op->max_check)) {
            run_grow(r, r->L + 1);
            r->bi[r->L++] = 0; r->n0++; increased = 1;
        } else if (op->has_max && r->n0 >= op->max_check) {
            if (r->L > op->max_check + 1) r->L = op->max_check + 1;
            r->bi[r->L - 1] = 0;
        }
        if (r->L < r->n0 + 1) { run_grow(r, r->n0 + 1); memset(r->bi + r->L, 0, (size_t)(r->n0 + 1 - r->L)); r->L = r->n0 + 1; }
        if (it == 1 && guess >= 0) {                     /* _apply_regime_guess: the last regime does not bind */
            int len = o->nd[guess].len;
            if (len > r->L) { run_grow(r, len); r->L = len; }
            memset(r->bi, 0, (size_t)r->L);
            rows_of(o, guess, r->bi);
            r->n0 = r->L - 1;
        }
        if (it == 1 && op->reset_regime) {
            if (op->reset_ahead) { r->n0 = n_reset; run_grow(r, r->n0 + 1); r->L = r->n0 + 1; }
            memset(r->bi, 0, (size_t)r->L);
        }
        int L = r->L;
        used = it - 1;
        memcpy(HIST(r, used), r->bi, (size_t)L); r->hL[used] = L;
        node = find(o, r->bi, L);
        if (node < 0) return node;
        grow_x(o, L);
        path(o, node, y0, u, L);
        /* Occbin.check */
        const int E = op->has_max && op->max_check < L ? op->max_check : L;
        const double *a[KMAX], *b[KMAX], *c[KMAX], *d[KMAX];
        int viol = 0, rell = 0;
        memset(r->bind, 0, (size_t)L); memset(r->rel, 0, (size_t)L);
        for (int j = 0; j < k; j++) {
            const con_t *q = o->con + j;
            a[j] = eval(o, &q->bl, L, 0); b[j] = eval(o, &q->br, L, 1);
            compare(q->bop, L, a[j], b[j], j, r->bind);
            if (q->rop) { c[j] = eval(o, &q->rl, L, 0); d[j] = eval(o, &q->rr, L, 1); compare(q->rop, L, c[j], d[j], j, r->rel); }
            else for (int i = 0; i < L; i++) r->rel[i] |= (uint8_t)((~r->bind[i]) & (1 << j));
        }
        for (int i = E; i < L; i++) { r->bind[i] = 0; r->rel[i] = (uint8_t)full; }
        for (int i = 0; i < E; i++) { viol |= r->bind[i] & ~r->bi[i]; rell |= r->rel[i] & r->bi[i]; }
        r->viol[it - 1] = 0;
        changed = viol || rell;
        double mx = 0.0;
        if (changed) {
            int nan = 0;
            r->viol[it - 1] = viol != 0;
            for (int j = 0; j < k; j++) {
                const con_t *q = o->con + j;
                const double *eb = q->eb.nop ? eval(o, &q->eb, L, 0) : NULL, *er = q->er.nop ? eval(o, &q->er, L, 1) : NULL;
                double *w1 = o->x + (size_t)o->capx * (size_t)o->ncv, *w2 = w1 + o->capx;
                if (!eb) {
                    const double *x = eval(o, &q->bl, L, 0); memcpy(w1, x, sizeof(double) * (size_t)L);
                    x = eval(o, &q->br, L, 0);
                    for (int i = 0; i < L; i++) w1[i] = fabs(w1[i] - x[i]);
                    eb = w1;
                }
                if (!er) {
                    const double *x = eval(o, q->rop ? &q->rl : &q->bl, L, 1); memcpy(w2, x, sizeof(double) * (size_t)L);
                    x = eval(o, q->rop ? &q->rr : &q->br, L, 1);
                    for (int i = 0; i < L; i++) w2[i] = fabs(w2[i] - x[i]);
                    er = w2;
                }
                for (int i = 0; i < E; i++) {
                    if ((r->bind[i] & ~r->bi[i]) >> j & 1) { double e = fabs(eb[i]); if (isnan(e)) nan = 1; else if (e > mx) mx = e; }
                    if ((r->rel[i] & r->bi[i]) >> j & 1) { double e = fabs(er[i]); if (isnan(e)) nan = 1; else if (e > mx) mx = e; }
                }
            }
            if (nan) mx = NAN;
        }
        r->err[it - 1] = mx;
        int nv = 0;
        if (k == 1) for (int i = 0; i < L; i++) nv += r->bi[i] - ((r->bi[i] | r->bind[i]) & ~(r->bi[i] & r->rel[i]));
        else for (int j = 0; j < k; j++) {
            int s = 0;
            for (int i = 0; i < L; i++) s += (~r->bi[i] & r->bind[i]) >> j & 1;
            if (j == 0 || s > nv) nv = s;
        }
        r->nviol[it - 1] = nv;
        if (op->curb) {
            memset(r->nw, 0, (size_t)L);
            for (int j = 0; j < k; j++) {
                int rb = -1, ra = -1, ba = -1;
                for (int i = 0; i < E; i++) {
                    int x = r->rel[i] >> j & 1, y = r->bi[i] >> j & 1;
                    if (x) ra = i;
                    if (y) ba = i;
                    if (x && y) rb = i;
                }
                if (rb >= 0 && ra >= ba) r->nw[rb] |= (uint8_t)(1 << j);
            }
            for (int i = 0; i < L; i++) r->bi[i] = (uint8_t)((r->bi[i] | r->bind[i]) & ~r->nw[i]);
        } else for (int i = 0; i < L; i++) r->bi[i] = (uint8_t)((r->bi[i] | r->bind[i]) & ~(r->bi[i] & r->rel[i]));
        if (it > 1 && changed && !increased) {
            for (int h = 0; h < it - 1 && !is_loop; h++) is_loop = r->hL[h] == L && !memcmp(HIST(r, h), r->bi, (size_t)L);
            int same = r->hL[it - 2] == L && !memcmp(HIST(r, it - 2), r->bi, (size_t)L), small = 1;
            const uint8_t *us = HIST(r, it - 1);
            for (int j = 0; j < k; j++) {
                int s = 0;
                for (int i = 0; i < L; i++) s += (us[i] >> j & 1) - (r->bi[i] >> j & 1);
                small &= s <= op->threshold;
            }
            r->is_periodic = same && small;
            int from = r->is_periodic ? it - 2 : 0, strict = r->is_periodic;       /* argmax of is_per_all */
            if (is_loop && !r->is_periodic && !op->strict) {
                int ok = 0;
                for (int h = 0; h < it; h++) if (!r->viol[h]) ok |= k == 1 ? r->nviol[h] <= op->threshold : r->nviol[h] < op->threshold;
                if (ok) { r->is_periodic = 1; from = 0; }
            }
            if (r->is_periodic && op->periodic) {
                int any = 0, best = -1;
                for (int h = from; h < it; h++) any |= !r->viol[h];
                const double *v = strict || !any ? r->err : r->nviol;
                for (int h = from; h < it; h++) {
                    if (any && r->viol[h]) continue;
                    if (!isnan(v[h]) && (best < 0 || v[h] < v[best])) best = h;
                }
                if (best < 0) return GIVE_UP;
                run_grow(r, r->hL[best]);
                r->L = r->hL[best];
                memcpy(r->bi, HIST(r, best), (size_t)r->L);
                r->chosen = 1; r->selected = best + 1;
                if (best < it - 1) { used = best; node = find(o, r->bi, r->L); if (node < 0) return node; }
            }
        }
    }
    r->it = it; r->node = node;
    if (changed) {
        if (op->maxit > op->truncation) {
            if (r->is_periodic) { if (!op->periodic) return 310; }
            else return is_loop ? 313 : 311;
        } else { r->L = r->hL[it - 1]; memcpy(r->bi, HIST(r, it - 1), (size_t)r->L); }
    }
    if (HIST(r, used)[r->hL[used] - 1]) return 312;
    r->hL[r->maxit] = used;
    return 0;
}

static void shift(run_t *r) { memmove(r->bi, r->bi + 1, (size_t)(r->L - 1)); r->bi[r->L - 1] = 0; }

/* Occbin.simulate (obc_method = 'occbin').  guess[sp]: node of init_regime for the leading n_guess periods.  bi0: the first period's guess (L0 rows).
 * Outputs per shock period: node of the regimes, node of the rule, iterations, periodic flag, selected guess, err / nviol / viol (maxit columns);
 * piecewise (n_periods x n, deviations).  Returns 0, an error code (period in fail[0]) or a negative status. */
int pydyn_occ_simulate(occ_t *o, const opt_t *op, int S, const double *shocks, const double *init, int n_periods, int n_guess,
                       const int *guess, const uint8_t *bi0, int L0, int *hist, int *rule, int *iters, uint8_t *periodic, int *selected,
                       double *err, double *nviol, uint8_t *viol, double *piecewise, int *fail)
{
    const int n = o->n;
    int n0 = op->check_ahead > n_periods - S ? op->check_ahead : n_periods - S, n_reset = n0, st = 0, last = 0, cur = 0;
    if (L0 > n0 + 1) return GIVE_UP;
    run_t R, *r = &R;
    run_init(r, op->maxit, n0 + op->maxit + 8);
    memset(r->bi, 0, (size_t)n0 + 1);
    memcpy(r->bi, bi0, (size_t)L0);
    r->L = n0 + 1; r->n0 = n0;
    double *y0 = (double *)xmalloc(sizeof(double) * (size_t)n);
    memcpy(y0, init, sizeof(double) * (size_t)n);
    for (int sp = 0; sp < S; sp++) {
        const double *u = shocks + sp * o->nx;
        int here = sp == 0;
        for (int j = 0; j < o->nx; j++) here |= u[j] != 0.0;
        fail[0] = sp + 1;
        int g = sp < n_guess ? guess[sp] : -1;
        if (here) {
            st = solve_period(o, r, op, g, n_reset, y0, u, sp == 0);
            if (st) goto done;
            int us = r->hL[r->maxit];
            int nd = find(o, HIST(r, us), r->hL[us]);
            if (nd < 0) { st = nd; goto done; }
            hist[sp] = nd; cur = r->node; last = sp;
            iters[sp] = r->it; periodic[sp] = (uint8_t)r->chosen; selected[sp] = r->chosen ? r->selected : 0;
            for (int i = 0; i < r->it; i++) { err[sp * op->maxit + i] = r->err[i]; nviol[sp * op->maxit + i] = r->nviol[i]; viol[sp * op->maxit + i] = r->viol[i]; }
            first_period(o, o->nd + r->node, y0, u, piecewise + sp * n);
        } else {                                         /* no new shock: the next period of the last path */
            if (r->bi[r->L - 1] && !(op->has_max && r->n0 >= op->max_check)) { run_grow(r, r->L + 1); r->bi[r->L++] = 0; r->n0++; }
            else if (op->has_max && r->n0 >= op->max_check) {
                if (r->L > op->max_check + 1) r->L = op->max_check + 1;
                r->bi[r->L - 1] = 0;
            }
            if (r->L < r->n0 + 1) { run_grow(r, r->n0 + 1); memset(r->bi + r->L, 0, (size_t)(r->n0 + 1 - r->L)); r->L = r->n0 + 1; }
            if (g >= 0) {
                int len = o->nd[g].len;
                if (len > r->L) { run_grow(r, len); r->L = len; }
                memset(r->bi, 0, (size_t)r->L); rows_of(o, g, r->bi); r->n0 = r->L - 1;
            }
            if (r->bi[r->L - 1]) { st = 312; goto done; }
            int nd = find(o, r->bi, r->L);
            if (nd < 0) { st = nd; goto done; }
            hist[sp] = nd;
            cur = o->nd[cur].parent >= 0 ? o->nd[cur].parent : 0;
            iters[sp] = 1; periodic[sp] = 0; selected[sp] = 0;
            err[sp * op->maxit] = NAN; nviol[sp * op->maxit] = 0.0; viol[sp * op->maxit] = 0;
            first_period(o, o->nd + cur, y0, NULL, piecewise + sp * n);
        }
        rule[sp] = cur;
        memcpy(y0, piecewise + sp * n, sizeof(double) * (size_t)n);
        shift(r);
    }
    for (int t = S; t < n_periods; t++) {
        cur = o->nd[cur].parent >= 0 ? o->nd[cur].parent : 0;
        first_period(o, o->nd + cur, piecewise + (t - 1) * n, NULL, piecewise + t * n);
    }
    (void)last;
done:
    free(y0); run_free(r);
    return st;
}

/* The path without the constraints: y = P y + Q u for t < S, then y = P y */
void pydyn_occ_linear(const occ_t *o, int S, const double *shocks, const double *init, int n_periods, double *out)
{
    const int n = o->n;
    node_t v = o->nd[0];
    for (int t = 0; t < n_periods; t++) first_period(o, &v, t ? out + (t - 1) * n : init, t < S ? shocks + t * o->nx : NULL, out + t * n);
}
