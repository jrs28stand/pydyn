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
 * parent.
 *
 * MEMORY.  A node (parent, code, children) stays for the life of the object, so its number stays valid; the matrices of its rule are only a
 * store.  With exact = 0 a rule has two parts: the few rows that the recursion and the paths read (Tq, cq), and the full matrices, which
 * only the first period of a path needs.  When the store takes more than `budget` bytes, trim() frees the full matrices, and all of it if
 * the rest alone is too large, at a point where nothing points to them (before a guess is tried).  find() and ensure() compute again
 * what is asked for: the same numbers, since a rule depends on its node only.  The rules that Python had to compute are kept until the
 * period (or call) is done: a call that comes back for one of them starts its period again.
 *
 * Everything unusual (a regime matrix not yet known, a singular rule, an error of the solver inside the filter, extra regime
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
typedef void (*call_t)(int what, double *x);             /* numpy's log (what = 0, x[0]) and _engine's combination of `what` likelihoods */
static gesv_t f_gesv;
static getrf_t f_getrf;
typedef void (*trsm_t)(const char *, const char *, const char *, const char *, bint *, bint *, const double *, const double *, bint *, double *, bint *,
                       size_t, size_t, size_t, size_t);
static trsm_t f_trsm;
void pydyn_occ_set(void *gesv, void *getrf, void *trsm) { f_gesv = (gesv_t)gesv; f_getrf = (getrf_t)getrf; f_trsm = (trsm_t)trsm; }
void pydyn_blas_gemm(int ta, int tb, int m, int n, int k, double al, const double *A, int lda, const double *B, int ldb, double be, double *C, int ldc);
enum { BIG = 20 };                                       /* states from which on numpy's dgemm pays */

enum { NEED_REG = -1, NEED_RULE = -2, GIVE_UP = -3, EXPLODED = -4 };   /* EXPLODED: the rule of a guess is too large (options max_rule_size) */
enum { TOO_LARGE = 314 };                               /* the error code of a period whose regime guess has such a rule (pydyn's own) */
#define OBS 32                                   /* observed series that the fast update takes; more: Python */
enum { KMAX = 3 };

/* a regime's matrices; exact = 0: also Bc (B by columns), Ac (the nf non-zero columns f of A), Cc (columns s of C) */
typedef struct { const double *C, *B, *A, *J, *D; bint cs[2], bs[2], as[2], js[2]; int known, nf; int *f, *fq; double *Bc, *Ac, *Cc;
                 int qr; double *Rq, *Gq, *Aq, *Cq, *Jq, *Dq; } reg_t;    /* exact = 0: see reduce() */
/* the rule of a period: T (n x m; by rows if exact, else by columns), R (by rows), c; Tq, cq: rows q of T (by columns) and c */
/* T (Tq) == NULL: not in the store at present; pin: computed by Python */
typedef struct { double *T, *R, *c, *Tq, *cq; int parent, code, len, pin; int child[1 << KMAX]; } node_t;

/* one side of a condition in postfix form: op 0 push column a, 1 push constant b, 2..5 + - * /, 6 negate, 7 abs */
typedef struct { int nop, *op, *a; double *b; } prog_t;
typedef struct { prog_t bl, br, rl, rr, eb, er; int bop, rop; } con_t;    /* op: 0 none, 1 <, 2 >, 3 <=, 4 >= */

typedef struct {
    int n, nx, k, exact;
    int m, *s, *sidx;                        /* columns kept of the rules (exact: all) and their inverse */
    int ncv, *cv;                            /* variables of the constraints */
    int nq, *q;                              /* exact = 0: rows s, then cv (the first np of them: the paths), then the other variables with leads */
    int np, *qidx;                           /* the place of a variable in q, or -1 */
    double *ys, *P, *Q, *Pq;
    double *W; int nW, capW;                 /* exact = 0: rows cv of P^(j+1) (columns s), j = 0.. */
    double *wlast;
    reg_t reg[1 << KMAX];
    con_t con[KMAX];
    node_t *nd; int nn, capn;
    int64_t bytes, pinned, budget, most;     /* of the rules in the store: all, those computed by Python; the limit; the largest number so far */
    int64_t trims;
    int *live, nlive, caplive;               /* the nodes whose rules are in the store (without node 0) */
    int need_node, need_code;
    double largest;                          /* a rule with a larger entry is Python's to compute (occbin.Occbin.solve_rule) */
    double *red;                             /* exact = 0: work space of solve_reduced() */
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
    for (int i = 0; i < o->nn; i++) { free(o->nd[i].T); free(o->nd[i].Tq); }
    for (int i = 0; i < 1 << KMAX; i++) { free(o->reg[i].f); free(o->reg[i].fq); free(o->reg[i].Bc); free(o->reg[i].Rq); }
    for (int j = 0; j < o->k; j++) {
        prog_t *p = &o->con[j].bl;
        for (int i = 0; i < 6; i++) { free(p[i].op); free(p[i].a); free(p[i].b); }
    }
    free(o->nd); free(o->live); free(o->s); free(o->sidx); free(o->cv); free(o->q); free(o->qidx); free(o->ys); free(o->P); free(o->Q); free(o->Pq); free(o->W);
    free(o->wlast); free(o->red); free(o->work); free(o->x); free(o->piv); free(o);
}

static void compact(const occ_t *o, node_t *v)           /* rows q of T (columns s) and of c */
{
    if (o->exact) return;
    for (int j = 0; j < o->m; j++) for (int i = 0; i < o->nq; i++) v->Tq[j * o->nq + i] = v->T[j * o->n + o->q[i]];
    for (int i = 0; i < o->nq; i++) v->cq[i] = v->c[o->q[i]];
}

/* bytes of the two parts of a rule: T (n x m), R (n x nx), c (n); Tq (nq x m), cq (nq) */
static size_t full_size(const occ_t *o) { return sizeof(double) * (size_t)o->n * (size_t)(o->m + o->nx + 1); }
static size_t rows_size(const occ_t *o) { return sizeof(double) * (size_t)o->nq * (size_t)(o->m + 1); }
/* what the recursion and the paths read is there */
static int has_rows(const occ_t *o, const node_t *v) { return (o->exact ? v->T : v->Tq) != NULL; }

/* the child of a node for a regime, with memory for both parts of its rule: a new one (number o->nn, not yet counted) or one that has lost them */
static node_t *new_node(occ_t *o, int parent, int code)
{
    const int old = parent < 0 ? 0 : o->nd[parent].child[code];      /* (never -1: make_rule) */
    if (!old && o->nn == o->capn) {
        o->capn = o->capn ? 2 * o->capn : 64;
        o->nd = (node_t *)realloc(o->nd, sizeof(node_t) * (size_t)o->capn);
        if (!o->nd) abort();
    }
    node_t *v = o->nd + (old ? old : o->nn);
    if (!old) {
        v->T = v->Tq = NULL; v->pin = 0;
        v->parent = parent; v->code = code; v->len = parent < 0 ? 0 : o->nd[parent].len + 1;
        memset(v->child, 0, sizeof v->child);
    }
    if (!v->T) { v->T = (double *)xmalloc(full_size(o)); v->R = v->T + (size_t)o->n * (size_t)o->m; v->c = v->R + (size_t)o->n * (size_t)o->nx; }
    else o->bytes -= (int64_t)full_size(o);              /* (stored() counts both) */
    if (!o->exact) {
        if (!v->Tq) { v->Tq = (double *)xmalloc(rows_size(o)); v->cq = v->Tq + (size_t)o->nq * (size_t)o->m; }
        else { o->bytes -= (int64_t)rows_size(o); v->pin |= 2; }          /* 2: in the list of the store already */
    }
    return v;
}

/* the rule of v = new_node(...) is complete: the number of the node */
static int stored(occ_t *o, node_t *v, int pin)
{
    const int i = (int)(v - o->nd);
    if (i == o->nn) { o->nd[v->parent].child[v->code] = i; o->nn++; }
    if (!(v->pin & 2)) {
        if (o->nlive == o->caplive) {
            o->caplive = o->caplive ? 2 * o->caplive : 64;
            o->live = (int *)realloc(o->live, sizeof(int) * (size_t)o->caplive);
            if (!o->live) abort();
        }
        o->live[o->nlive++] = i;
    }
    v->pin = pin;
    o->bytes += (int64_t)(full_size(o) + rows_size(o));
    if (pin) o->pinned += (int64_t)(full_size(o) + rows_size(o));
    if (o->bytes > o->most) o->most = o->bytes;
    return i;
}

/* over the limit: free the full matrices, or everything where that leaves too little room; the rules of Python only if `all` */
static void trim(occ_t *o, int all)
{
    if (o->bytes - (all ? 0 : o->pinned) <= o->budget) return;
    const int64_t f = (int64_t)full_size(o), q = (int64_t)rows_size(o);
    const int rows = !o->exact && o->nlive * q <= o->budget / 4 * 3;      /* these stay */
    int keep = 0;
    o->bytes = o->pinned = 0;
    for (int l = 0; l < o->nlive; l++) {
        node_t *v = o->nd + o->live[l];
        if (v->pin && !all) { o->live[keep++] = o->live[l]; o->bytes += f + q; o->pinned += f + q; continue; }
        free(v->T); v->T = NULL; v->pin = 0;
        if (rows) { o->live[keep++] = o->live[l]; o->bytes += q; }
        else { free(v->Tq); v->Tq = NULL; }
    }
    o->nlive = keep; o->trims++;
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
occ_t *pydyn_occ_new(int n, int nx, int k, int exact, int m, const int *s, int ncv, const int *cv, int nl, const int *leads, const double *P, const double *Q,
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
    o->q = (int *)xmalloc(sizeof(int) * (size_t)(m + ncv + nl + 1));
    o->qidx = (int *)xmalloc(sizeof(int) * (size_t)n);
    for (int i = 0; i < n; i++) o->qidx[i] = -1;
    if (!exact) {
        for (int i = 0; i < m + ncv; i++) { o->q[i] = i < m ? s[i] : cv[i - m]; if (o->qidx[o->q[i]] < 0) o->qidx[o->q[i]] = i; }
        o->nq = o->np = m + ncv;
        for (int i = 0; i < nl; i++) if (o->qidx[leads[i]] < 0) { o->q[o->nq] = leads[i]; o->qidx[leads[i]] = o->nq++; }
    }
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
    o->red = (double *)xmalloc(sizeof(double) * (2 * N * N + 2 * N * X + N));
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
    o->largest = 1e10;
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

/* exact = 0.  The rule of a period solves (B + A T_next) T = -C, ..., and T_next is non-zero only in the columns s (the states), so the
 * other n - m columns of the matrix are those of B in every period of the regime.  One QR factorisation of them per regime, Q' B_ns =
 * [Rq; 0], leaves each rule a system of the size of the states (the lower m rows) and a back substitution.  Kept: Rq, and Q' times
 * B's columns s (Gq), A's columns f (Aq), C's columns s (Cq), J (Jq) and D (Dq).  qr = 0 (B_ns short of full rank, or no columns to
 * remove): the rule solves the n x n system */
static void reduce(occ_t *o, reg_t *r)
{
    const int n = o->n, m = o->m, ns = n - m, nx = o->nx, nf = r->nf, nc = m + nf + m + nx + 1;
    r->qr = 0;
    free(r->Rq); r->Rq = NULL;
    /* worth it, and used, only where most variables are not states: small models keep the n x n solve and its rounding, which decides
     * the regimes of periods far out in a long spell, where a constraint holds with equality to the last digits */
    if (ns < 20 || ns < m) return;
    r->Rq = (double *)xmalloc(sizeof(double) * ((size_t)n * (size_t)ns + (size_t)n * (size_t)nc + (size_t)n));
    double *F = r->Rq, *W = F + (size_t)n * (size_t)ns, *v = W + (size_t)n * (size_t)nc;
    r->Gq = W; r->Aq = r->Gq + n * m; r->Cq = r->Aq + n * nf; r->Jq = r->Cq + n * m; r->Dq = r->Jq + n * nx;
    for (int j = 0, k = 0; j < n; j++)
        if (o->sidx[j] < 0) { memcpy(F + k * n, r->Bc + j * n, sizeof(double) * (size_t)n); k++; }
    for (int j = 0; j < m; j++) memcpy(r->Gq + j * n, r->Bc + o->s[j] * n, sizeof(double) * (size_t)n);
    memcpy(r->Aq, r->Ac, sizeof(double) * (size_t)(n * nf));
    memcpy(r->Cq, r->Cc, sizeof(double) * (size_t)(n * m));
    for (int j = 0; j < nx; j++) for (int i = 0; i < n; i++) r->Jq[j * n + i] = r->J[i * r->js[0] + j * r->js[1]];
    memcpy(r->Dq, r->D, sizeof(double) * (size_t)n);
    double big = 0.0, small = INFINITY;
    for (int k = 0; k < ns; k++) {                       /* Householder reflections, applied to the rest of F and to W */
        double *a = F + k * n, norm = 0.0;
        for (int i = k; i < n; i++) norm += a[i] * a[i];
        norm = sqrt(norm);
        if (!(norm > 0.0) || !isfinite(norm)) return;
        const double alpha = a[k] > 0.0 ? -norm : norm, beta = 1.0 / (norm * (norm + fabs(a[k])));
        for (int i = k; i < n; i++) v[i] = a[i];
        v[k] -= alpha;
        a[k] = alpha;
        for (int i = k + 1; i < n; i++) a[i] = 0.0;
        for (int j = k + 1; j < ns + nc; j++) {
            double *b = F + (size_t)j * n, d = 0.0;      /* (W follows F) */
            for (int i = k; i < n; i++) d += v[i] * b[i];
            d *= beta;
            if (d != 0.0) for (int i = k; i < n; i++) b[i] -= d * v[i];
        }
        if (norm > big) big = norm;
        if (norm < small) small = norm;
    }
    r->qr = small > 1e-10 * big;
}

/* y -= G x for the m columns of G (leading dimension n), the first k rows */
CLONES
static void subtract_columns(int k, int n, int m, const double *G, const double *x, double *restrict y)
{
    for (int l = 0; l < m; l++) {
        const double b = x[l], *a = G + l * n;
        if (b != 0.0) for (int i = 0; i < k; i++) y[i] -= a[i] * b;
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
        if (a && !o->exact && o->qidx[j] < 0) return 1;  /* a variable with a lead that it did not name */
    }
    free(r->fq);
    r->fq = (int *)xmalloc(sizeof(int) * (size_t)n);
    for (int l = 0; l < r->nf; l++) r->fq[l] = o->qidx[r->f[l]];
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
        reduce(o, r);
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

/* (B + A T_next) X = [C, J, A c_next + D] through reduce()'s factorisation; X (n x (m + nx + 1), by columns) gets the solution,
 * which the caller takes with the sign changed.  0: the system of the states is singular */
CLONES
static int solve_reduced(occ_t *o, const reg_t *g, const node_t *u, double *X)
{
    const int n = o->n, nx = o->nx, m = o->m, ns = n - m;
    bint M = m, nr = m + nx + 1, info = 0;
    double *G = o->red, *S = G + n * m, *xs = S + m * m, *h = xs + (size_t)m * (size_t)(m + nx + 1);
    const int big = m >= BIG, nf = g->nf;
    memcpy(G, g->Gq, sizeof(double) * (size_t)(n * m));
    if (big && nf) {                                     /* G += Aq T_next(f, :) */
        double *restrict F = h + n;
        for (int j = 0; j < m; j++) { const double *t = u->Tq + j * o->nq; for (int l = 0; l < nf; l++) F[j * nf + l] = t[g->fq[l]]; }
        pydyn_blas_gemm(0, 0, n, m, nf, 1.0, g->Aq, n, F, nf, 1.0, G, n);
    } else for (int j = 0; j < m; j++) add_columns(n, nf, g->Aq, u->Tq + j * o->nq, g->fq, G + j * n);
    memcpy(X, g->Cq, sizeof(double) * (size_t)(n * m));
    memcpy(X + n * m, g->Jq, sizeof(double) * (size_t)(n * nx));
    double *d = X + n * (m + nx);
    memcpy(d, g->Dq, sizeof(double) * (size_t)n);
    add_columns(n, g->nf, g->Aq, u->cq, g->fq, d);
    for (int j = 0; j < m; j++) memcpy(S + j * m, G + j * n + ns, sizeof(double) * (size_t)m);      /* the lower rows: m x m */
    for (int j = 0; j < nr; j++) memcpy(xs + j * m, X + j * n + ns, sizeof(double) * (size_t)m);
    f_gesv(&M, &nr, S, &M, o->piv, xs, &M, &info);
    if (info != 0) return 0;
    if (big && ns && f_trsm) {                           /* the same for all columns together */
        const double one = 1.0;
        bint N = n, NS = ns;
        pydyn_blas_gemm(0, 0, ns, (int)nr, m, -1.0, G, n, xs, m, 1.0, X, n);
        f_trsm("L", "U", "N", "N", &NS, &nr, &one, g->Rq, &N, X, &N, 1, 1, 1, 1);
        for (int j = 0; j < nr; j++) {
            double *x = X + j * n;
            const double *z = xs + j * m;
            memcpy(h, x, sizeof(double) * (size_t)ns);
            for (int i = 0, k = 0; i < n; i++) x[i] = o->sidx[i] < 0 ? h[k++] : z[o->sidx[i]];
        }
        return 1;
    }
    for (int j = 0; j < nr; j++) {                       /* Rq x_other = upper rows - G x_states */
        double *x = X + j * n;
        const double *z = xs + j * m;
        memcpy(h, x, sizeof(double) * (size_t)ns);
        subtract_columns(ns, n, m, G, z, h);
        for (int k = ns - 1; k >= 0; k--) {
            const double *col = g->Rq + k * n, b = h[k] / col[k];
            h[k] = b;
            if (b != 0.0) for (int i = 0; i < k; i++) h[i] -= col[i] * b;
        }
        for (int i = 0, k = 0; i < n; i++) x[i] = o->sidx[i] < 0 ? h[k++] : z[o->sidx[i]];
    }
    return 1;
}

/* the recursion step of Occbin.rules: T = -(B + A T_next) \ C, ... */
static int make_rule(occ_t *o, int parent, int code)
{
    const int n = o->n, nx = o->nx, m = o->m;
    const reg_t *g = o->reg + code;
    if (!g->known) { o->need_node = parent; o->need_code = code; return NEED_REG; }
    if (o->nd[parent].child[code] < 0) return EXPLODED;
    node_t *v = new_node(o, parent, code);
    const node_t *u = o->nd + parent;
    double *M = o->work, *X = M + n * n, *w = X + n * (n + nx + 1), *y = w + n * n;
    bint N = n, nr = m + nx + 1, info = 0;
    int bad = 0;
    if (!o->exact && g->qr) {
        bad = !solve_reduced(o, g, u, X);
        if (!bad) for (bint i = 0; i < n * nr; i++) X[i] = -X[i];
        goto solved;
    }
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
        for (int j = 0; j < m; j++) add_columns(n, g->nf, g->Ac, u->Tq + j * o->nq, g->fq, M + o->s[j] * n);
        for (int i = 0; i < n * n; i++) M[i] = -M[i];
        memcpy(X, g->Cc, sizeof(double) * (size_t)(n * m));
        for (int i = 0; i < n; i++) y[i] = 0.0;
        add_columns(n, g->nf, g->Ac, u->cq, g->fq, y);
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < nx; j++) X[(m + j) * n + i] = g->J[i * g->js[0] + j * g->js[1]];
        X[(m + nx) * n + i] = y[i] + g->D[i];
    }
    f_gesv(&N, &nr, M, &N, o->piv, X, &N, &info);
    bad = info != 0;
solved:
    if (!bad) {
        double mx = 0.0; int nan = 0;
        for (bint i = 0; i < n * nr; i++) { double a = fabs(X[i]); if (a > mx) mx = a; if (isnan(a)) nan = 1; }
        bad = !nan && mx > o->largest;
    }
    if (bad) {                                           /* (as it was before) */
        free(v->T); v->T = NULL;
        if (v->pin & 2) { v->pin = 0; o->bytes += (int64_t)rows_size(o); }
        else { free(v->Tq); v->Tq = NULL; }
        o->need_node = parent; o->need_code = code;
        return NEED_RULE;                                /* occbin._regime_solve */
    }
    for (int i = 0; i < n; i++) {
        if (o->exact) for (int j = 0; j < m; j++) v->T[i * m + j] = X[j * n + i];
        for (int j = 0; j < nx; j++) v->R[i * nx + j] = X[(m + j) * n + i];
        v->c[i] = X[(m + nx) * n + i];
    }
    if (!o->exact) memcpy(v->T, X, sizeof(double) * (size_t)(n * m));
    compact(o, v);
    return stored(o, v, 0);
}

/* the rows of a node's rule, or all of it, are in the store afterwards: its number, or a negative status */
static int ensure_rows(occ_t *o, int node)
{
    if (has_rows(o, o->nd + node)) return node;
    int st = ensure_rows(o, o->nd[node].parent);
    return st < 0 ? st : make_rule(o, o->nd[node].parent, o->nd[node].code);
}
static int ensure(occ_t *o, int node)
{
    if (o->nd[node].T) return node;
    int st = ensure_rows(o, o->nd[node].parent);
    return st < 0 ? st : make_rule(o, o->nd[node].parent, o->nd[node].code);
}

/* a rule computed by Python (T: n x n) */
int pydyn_occ_put(occ_t *o, int parent, int code, const double *T, const double *R, const double *c)
{
    if (o->nd[parent].child[code] > 0 && o->nd[o->nd[parent].child[code]].T) return o->nd[parent].child[code];
    node_t *v = new_node(o, parent, code);
    for (int i = 0; i < o->n; i++) for (int j = 0; j < o->m; j++) v->T[o->exact ? i * o->m + j : j * o->n + i] = T[i * o->n + o->s[j]];
    memcpy(v->R, R, sizeof(double) * (size_t)(o->n * o->nx));
    memcpy(v->c, c, sizeof(double) * (size_t)o->n);
    compact(o, v);
    return stored(o, v, 1);
}

/* Occbin.max_rule_size: above `largest` Python looks at the rule; the rule of this child is too large */
void pydyn_occ_largest(occ_t *o, double largest) { o->largest = largest; }
void pydyn_occ_exploded(occ_t *o, int parent, int code) { o->nd[parent].child[code] = -1; }

int pydyn_occ_ensure(occ_t *o, int node) { return ensure(o, node); }
/* a new limit; nothing of an earlier call is needed any more */
void pydyn_occ_limit(occ_t *o, int64_t budget) { o->budget = budget; trim(o, 1); }
/* nodes, trims; bytes of the rules now, at most */
void pydyn_occ_store(const occ_t *o, int64_t *out) { out[0] = o->nn; out[1] = o->trims; out[2] = o->bytes; out[3] = o->most; }

void pydyn_occ_need(const occ_t *o, int *out) { out[0] = o->need_node; out[1] = o->need_code; }
int pydyn_occ_nodes(const occ_t *o) { return o->nn; }

/* the regimes of a node, constraint by constraint (map_regime.m): number of regimes, then pairs (binds, first period); out: k (2 len + 3) ints.
 * Returns the length of out used */
int pydyn_occ_map(const occ_t *o, int i, int *out)
{
    int n = 0;
    for (int j = 0; j < o->k; j++) {
        int at = n++, was = -1, t = 1;
        for (int v = i; ; v = o->nd[v].parent, t++) {
            const int b = o->nd[v].parent < 0 ? 0 : o->nd[v].code >> j & 1;
            if (b != was) { out[n++] = b; out[n++] = t; was = b; }
            if (o->nd[v].parent < 0) break;
        }
        out[at] = (n - at - 1) / 2;
    }
    return n;
}

int pydyn_occ_len(const occ_t *o, int i) { return o->nd[i].len; }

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

/* the node of a guess; its rule is in the store, and the rows of the rules on the way.  A negative status otherwise */
static int find(occ_t *o, const uint8_t *b, int L)
{
    int T = tmax(b, L), node = 0;
    for (int i = T - 1; i >= 0; i--) {
        int c = b[i];
        if (i == T - 1) c = o->k == 1 ? 1 : (c ? c : 2);
        int ch = o->nd[node].child[c];
        if (ch <= 0 || !(i ? has_rows(o, o->nd + ch) : o->nd[ch].T != NULL)) { ch = make_rule(o, node, c); if (ch < 0) return ch; }
        node = ch;
    }
    return node;
}

int pydyn_occ_find(occ_t *o, const uint8_t *b, int L) { trim(o, 0); return find(o, b, L); }

/* y = c + T x for T by columns (leading dimension ld) */
CLONES
static void affine(int n, int ld, int m, const double *T, const double *c, const double *x, double *restrict y)
{
    for (int i = 0; i < n; i++) y[i] = c[i];
    for (int j = 0; j < m; j++) { const double b = x[j], *t = T + j * ld; for (int i = 0; i < n; i++) y[i] += t[i] * b; }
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
    affine(n, n, m, v->T, v->c, a, y);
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
    const int nx = o->nx, nq = o->np;
    for (int j = 0; j < m; j++) a[j] = x[o->s[j]];
    int t = 0;
    for (; t < L; t++) {
        const node_t *v = o->nd + node;
        if (t && v->parent < 0) break;
        affine(nq, o->nq, m, v->Tq, v->cq, a, b);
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
    int maxit, check_ahead, has_max, max_check, curb, periodic, threshold, strict, reset_ahead, reset_regime, truncation, flags;
} opt_t;
enum { KEEP_AT_TIE = 1, WHOLE_GUESS = 2 };               /* flags: see Occbin.simulate, _keep_at_tie and _whole_guess */
#define TIE_BOUND 1e-10                                  /* occbin.TIE_BOUND */

/* curb: 1 the corrected rule, 2 Dynare's (occbin-curb-retrench-rounding); set to 1 where the two release different periods */
int pydyn_occ_curb_hit = 0;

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
        trim(o, 0);                                      /* (nobody holds a pointer to a rule here, only nodes) */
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
            if (op->flags & WHOLE_GUESS && !op->has_max && len + 1 > r->L) { run_grow(r, len + 1); r->L = len + 1; }   /* its exit too */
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
        if (node < 0) return node == EXPLODED ? TOO_LARGE : node;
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
            if (op->flags & KEEP_AT_TIE && !q->rop)          /* relax is the opposite of bind: at equality the guess decides both */
                for (int i = 0; i < L; i++) if (fabs(a[j][i] - b[j][i]) <= TIE_BOUND)
                    r->bind[i] = (uint8_t)((r->bind[i] & ~(1 << j)) | (r->bi[i] & (1 << j)));
            if (op->flags & KEEP_AT_TIE && q->rop)
                for (int i = 0; i < L; i++) if (!(r->bi[i] >> j & 1) && fabs(a[j][i] - b[j][i]) <= TIE_BOUND) r->bind[i] &= (uint8_t)~(1 << j);
            if (q->rop) { c[j] = eval(o, &q->rl, L, 0); d[j] = eval(o, &q->rr, L, 1); compare(q->rop, L, c[j], d[j], j, r->rel);
                if (op->flags & KEEP_AT_TIE)
                    for (int i = 0; i < L; i++) if (r->bi[i] >> j & 1 && fabs(c[j][i] - d[j][i]) <= TIE_BOUND) r->rel[i] &= (uint8_t)~(1 << j); }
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
                if (rb >= 0 && ra < ba) pydyn_occ_curb_hit = 1;
                if (rb >= 0 && (ra >= ba || op->curb != 2)) r->nw[rb] |= (uint8_t)(1 << j);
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
                if (best < it - 1) { used = best; node = find(o, r->bi, r->L); if (node < 0) return node == EXPLODED ? TOO_LARGE : node; }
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
            if (nd < 0) { st = nd == EXPLODED ? TOO_LARGE : nd; goto done; }
            hist[sp] = nd;
            cur = o->nd[cur].parent >= 0 ? o->nd[cur].parent : 0;
            if ((nd = ensure(o, cur)) < 0) { st = nd; goto done; }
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
        const int nd = ensure(o, cur);
        if (nd < 0) { st = nd; goto done; }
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

/* ====================================================================================================== piecewise Kalman filter */
#define EPS 2.220446049250313e-16

typedef struct {
    int mm, pp, last, periods, maxiter, first_binding, n_extra, brute, brute_extra, periodic, uni, check_inf, rescale, one_state;
    opt_t sim;
    const int *r, *z, *nd, *di;                          /* states, state of every series, number and list (last x pp) of observed series */
    const double *Z, *H, *Q, *Y, *T0, *R0, *ainit, *Pinit;
    double *lik, *a0, *a1, *aK, *P0, *P1, *vv, *TT, *RR, *CC;       /* as in _pkf_forward */
    double *Fi, *Ki;                                     /* uni: pp x last, last x mm x pp */
    int *reg, *trip;                                     /* trip (or NULL): last x 4, the regimes of t, t+1, t+2 after the update and the rule of t+1 */
    int *cyc;                                            /* 1 in the periods whose accepted regime search cycled */
    double log2pi, tol, tie;                             /* tie: occbin_filter._lower */
    int guess, relax, relax_tol, predicted;              /* filter.guess_regime, use_relaxation, its tolerance; 1: likelihood.use_updated_regime = 0 */
} pkf_t;

/* a < b by more than the tolerance (occbin_filter._lower) */
static int lower(double a, double b, double tie)
{
    if (!(a < b)) return 0;
    return tie == 0.0 || !isfinite(b) || b - a > tie * (fabs(b) > 1.0 ? fabs(b) : 1.0);
}

/* what one update needs (occbin_filter._Step) */
typedef struct {
    int n1, n2, sp, s1, sv;                              /* observed series of the two periods, strides of a_prev, a1_1, v1 */
    const int *d1, *d2;
    const double *ap, *a11, *Pp, *P11, *v1;
    double *iF1, *L1, *b1;                               /* b1 (exact = 0): iF1 v1 */
    const double *F1, *K1;                               /* uni: F (stride sv) and K (mm x pp) of the first period */
} step_t;

/* the result of one update */
typedef struct { double *a1, *P1, *P, *v, *eta, *alpha, *F, *K, lik; } upd_t;

typedef struct { double *a, *y1, *y2; upd_t up; double *P_hold; int node, regs[3]; double lik; int cycled;
    double lik0; int reached; } algo_t;                  /* of the first update; the last regime found, also when the search fails */

typedef struct { double *w; int *rs; } fast_t;

/* numpy.linalg.inv, .det of k x k matrices in C order; w: 2 k^2 */
static int inv(int k_, const double *F, double *iF, double *w, bint *piv)
{
    bint k = k_, info = 0;
    double *a = w, *b = w + k * k;
    for (bint i = 0; i < k; i++) for (bint j = 0; j < k; j++) { a[j * k + i] = F[i * k + j]; b[j * k + i] = i == j; }
    f_gesv(&k, &k, a, &k, piv, b, &k, &info);
    if (info) return 1;
    for (bint i = 0; i < k; i++) for (bint j = 0; j < k; j++) iF[i * k + j] = b[j * k + i];
    return 0;
}

static double det(int k_, const double *F, double *w, bint *piv)
{
    bint k = k_, info = 0;
    for (bint i = 0; i < k; i++) for (bint j = 0; j < k; j++) w[j * k + i] = F[i * k + j];
    f_getrf(&k, &k, w, &k, piv, &info);
    if (info > 0) return 0.0;
    double sign = 1.0, l = 0.0;
    for (bint i = 0; i < k; i++) if (piv[i] != i + 1) sign = -sign;
    for (bint i = 0; i < k; i++) {
        double d = w[i * k + i];
        if (d < 0) { sign = -sign; d = -d; }
        l += log(d);
    }
    return sign * exp(l);
}

/* numpy.sum of at most 128 numbers next to each other */
static double np_sum(int n, const double *x)
{
    double s = 0.0, r[8];
    int i = 0;
    if (n < 8) { for (; i < n; i++) s += x[i]; return s; }
    for (; i < 8; i++) r[i] = x[i];
    for (; i < n - n % 8; i += 8) for (int j = 0; j < 8; j++) r[j] += x[i + j];
    s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) s += x[i];
    return s;
}
static double frob(int n, const double *x) { double s = 0.0; for (int i = 0; i < n; i++) s += x[i] * x[i]; return sqrt(s); }

/* certainly of full rank by numpy.linalg.matrix_rank's rule (smallest singular value > largest * k * eps); NaN: no */
static int full_rank(int k, const double *F, const double *iF) { return frob(k * k, F) * frob(k * k, iF) * k * EPS < 1e-3; }

static void rows_z(const pkf_t *c, int k, const int *d, double *ZZ)
{
    for (int i = 0; i < k; i++) memcpy(ZZ + i * c->mm, c->Z + d[i] * c->mm, sizeof(double) * (size_t)c->mm);
}

/* _Step.__init__ (numpy's products); 0, or 1: Python */
static int step_exact(const occ_t *o, const pkf_t *c, step_t *s, double *w, bint *piv)
{
    const int mm = c->mm, k = s->n1, pp = c->pp;
    if (!k) { for (int i = 0; i < mm * mm; i++) s->L1[i] = i % (mm + 1) == 0; return 0; }
    double *ZZ = w, *W = ZZ + k * mm, *F = W + mm * mm, *G = F + k * k, *sg = G + k * k, *ww = sg + k;
    rows_z(c, k, s->d1, ZZ);
    MUL(k, mm, mm, ZZ, mm, 1, s->P11, mm, 1, W);
    MUL(k, mm, k, W, mm, 1, ZZ, 1, mm, F);
    for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) { F[i * k + j] += c->H[s->d1[i] * pp + s->d1[j]]; if (isnan(F[i * k + j])) return 1; }
    for (int i = 0; i < k; i++) sg[i] = sqrt(F[i * k + i]);
    for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) G[i * k + j] = F[i * k + j] / (sg[i] * sg[j]);
    if (inv(k, G, s->iF1, ww, piv)) return 1;
    for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) s->iF1[i * k + j] /= sg[i] * sg[j];
    if (!full_rank(k, F, s->iF1)) return 1;
    MUL(mm, mm, k, s->P11, mm, 1, ZZ, 1, mm, W);
    MUL(mm, k, k, W, k, 1, s->iF1, k, 1, F);             /* (F is no longer needed; mm x k fits: see the size of w) */
    MUL(mm, k, mm, F, k, 1, ZZ, mm, 1, s->L1);
    for (int i = 0; i < mm; i++) for (int j = 0; j < mm; j++) s->L1[i * mm + j] = (i == j) - s->L1[i * mm + j];
    (void)o;
    return 0;
}

/* _Step._update_multi (numpy's products); 0, or 1: Python */
static int update_exact(const occ_t *o, const pkf_t *c, const step_t *s, int i, const double *T, const double *R, const double *C,
                        upd_t *u, double *w, bint *piv)
{
    const int mm = c->mm, k = s->n2, k1 = s->n1, pp = c->pp, nx = o->nx;
    double *W = w, *V = W + mm * mm, *ZZ = V + mm * mm, *F = ZZ + pp * mm, *iF = F + pp * pp, *K = iF + pp * pp, *v = K + mm * pp,
           *r2 = v + pp, *g = r2 + mm, *r1 = g + mm, *t = r1 + mm, *ww = t + mm + nx * mm + mm * nx;
    MUL(mm, nx, nx, R, nx, 1, c->Q, nx, 1, W);
    MUL(mm, nx, mm, W, nx, 1, R, 1, nx, V);
    MUL(mm, mm, 1, T, mm, 1, s->ap, s->sp, 0, u->a1);
    for (int j = 0; j < mm; j++) u->a1[j] += C[j];
    MUL(mm, mm, mm, T, mm, 1, s->Pp, mm, 1, W);
    MUL(mm, mm, mm, W, mm, 1, T, 1, mm, u->P1);
    for (int j = 0; j < mm * mm; j++) u->P1[j] += V[j];
    if (!k) {
        u->lik = 0.0;
        memcpy(u->P, u->P1, sizeof(double) * (size_t)(mm * mm));
        for (int j = 0; j < mm; j++) r2[j] = 0.0;
    } else {
        rows_z(c, k, s->d2, ZZ);
        MUL(k, mm, 1, ZZ, mm, 1, u->a1, 1, 0, v);
        for (int j = 0; j < k; j++) v[j] = c->Y[s->d2[j] * c->last + i] - v[j];
        MUL(k, mm, mm, ZZ, mm, 1, u->P1, mm, 1, W);
        MUL(k, mm, k, W, mm, 1, ZZ, 1, mm, F);
        for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) { F[a * k + b] += c->H[s->d2[a] * pp + s->d2[b]]; if (isnan(F[a * k + b])) return 1; }
        double sg[OBS], lg[OBS], sl = 0.0, *G = K;                 /* rescale_prediction_error_covariance: det and inverse of the correlations */
        if (c->rescale) {
            if (k > OBS || k > mm) return 1;
            for (int j = 0; j < k; j++) sg[j] = sqrt(F[j * k + j]);
            for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) G[a * k + b] = F[a * k + b] / (sg[a] * sg[b]);
        } else G = F;
        double x[2] = {det(k, G, ww, piv), 0.0};
        if (inv(k, G, iF, ww, piv)) return 1;
        if (c->rescale) for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) iF[a * k + b] /= sg[a] * sg[b];
        if (!full_rank(k, F, iF) || !(x[0] > 0.0)) return 1;
        o->cb(0, x);
        if (c->rescale) {
            for (int j = 0; j < k; j++) { double y[2] = {sg[j], 0.0}; o->cb(0, y); lg[j] = y[0]; }
            sl = np_sum(k, lg);
            x[0] = x[0] + 2 * sl;
        }
        double q;
        MUL(1, k, k, v, 0, 1, iF, k, 1, t);
        MUL(1, k, 1, t, 0, 1, v, 1, 0, &q);
        u->lik = x[0] + q + k * c->log2pi;
        MUL(mm, mm, k, u->P1, mm, 1, ZZ, 1, mm, W);
        MUL(mm, k, k, W, k, 1, iF, k, 1, K);
        MUL(mm, k, mm, K, k, 1, ZZ, mm, 1, W);
        MUL(mm, mm, mm, W, mm, 1, u->P1, mm, 1, V);
        for (int j = 0; j < mm * mm; j++) u->P[j] = u->P1[j] - V[j];
        MUL(mm, k, k, ZZ, 1, mm, iF, k, 1, W);
        MUL(mm, k, 1, W, k, 1, v, 1, 0, r2);
        for (int j = 0; j < k; j++) u->v[j] = v[j];
    }
    MUL(nx, nx, mm, c->Q, nx, 1, R, 1, nx, t);
    MUL(nx, mm, 1, t, mm, 1, r2, 1, 0, u->eta);
    MUL(mm, mm, 1, T, 1, mm, r2, 1, 0, g);
    MUL(mm, mm, 1, s->L1, 1, mm, g, 1, 0, r1);
    if (k1) {
        double *Z1 = ZZ, *v1 = v;
        rows_z(c, k1, s->d1, Z1);                        /* (ZZ, W, v hold pp rows) */
        for (int j = 0; j < k1; j++) v1[j] = s->v1[s->d1[j] * s->sv];
        MUL(mm, k1, k1, Z1, 1, mm, s->iF1, k1, 1, W);
        MUL(mm, k1, 1, W, k1, 1, v1, 1, 0, g);
        for (int j = 0; j < mm; j++) r1[j] += g[j];
    }
    MUL(mm, mm, 1, s->P11, mm, 1, r1, 1, 0, u->alpha);
    for (int j = 0; j < mm; j++) u->alpha[j] = s->a11[j * s->s1] + u->alpha[j];
    return 0;
}

/* r = z v / f + r - z (K' r) / f (one observation of the backward recursion of the univariate filter; K: stride sk) */
static void back_one(int mm, const double *z, double v, double f, const double *K, int sk, double *r)
{
    double q;
    MUL(1, mm, 1, K, 0, sk, r, 1, 0, &q);
    for (int j = 0; j < mm; j++) r[j] = (z[j] * v / f + r[j]) - z[j] * q / f;
}

/* _Step._update_uni (kalman_update_algo_3.m), numpy's products */
static int update_uni(const occ_t *o, const pkf_t *c, const step_t *s, int i, const double *T, const double *R, const double *C,
                      upd_t *u, double *w, bint *piv)
{
    const int mm = c->mm, k = s->n2, pp = c->pp, nx = o->nx, last = c->last;
    double *W = w, *V = W + mm * mm, *ZZ = V + mm * mm, *F = ZZ + pp * mm, *iF = F + pp * pp, *sg = iF + pp * pp, *v = sg + pp, *r = v + pp,
           *a = r + mm, *t = a + mm, *ww = t + mm + nx * mm + pp;
    MUL(mm, nx, nx, R, nx, 1, c->Q, nx, 1, W);
    MUL(mm, nx, mm, W, nx, 1, R, 1, nx, V);
    MUL(mm, mm, 1, T, mm, 1, s->ap, s->sp, 0, u->a1);
    for (int j = 0; j < mm; j++) a[j] = u->a1[j] = u->a1[j] + C[j];
    MUL(mm, mm, mm, T, mm, 1, s->Pp, mm, 1, W);
    MUL(mm, mm, mm, W, mm, 1, T, 1, mm, u->P1);
    for (int j = 0; j < mm * mm; j++) u->P[j] = u->P1[j] = u->P1[j] + V[j];
    for (int j = 0; j < mm; j++) r[j] = 0.0;
    memset(u->K, 0, sizeof(double) * (size_t)(mm * pp));
    u->lik = 0.0;
    if (k) {
        rows_z(c, k, s->d2, ZZ);
        MUL(k, mm, 1, ZZ, mm, 1, a, 1, 0, v);
        for (int j = 0; j < k; j++) v[j] = c->Y[s->d2[j] * last + i] - v[j];
        MUL(k, mm, mm, ZZ, mm, 1, u->P, mm, 1, W);
        MUL(k, mm, k, W, mm, 1, ZZ, 1, mm, F);
        for (int j = 0; j < k; j++) F[j * k + j] += c->H[s->d2[j] * pp + s->d2[j]];
        for (int j = 0; j < k; j++) sg[j] = sqrt(F[j * k + j]);
    }
    for (int q = 0; q < k; q++) {
        const int d = s->d2[q];
        const double *z = c->Z + d * mm, *yy = c->Y + d * last + i;
        double x;
        MUL(1, mm, 1, z, 0, 1, a, 1, 0, &x);
        u->v[q] = *yy - x;
        MUL(1, mm, mm, z, 0, 1, u->P, mm, 1, W);
        MUL(1, mm, 1, W, 0, 1, z, 1, 0, &x);
        u->F[q] = x + c->H[d * pp + d];
        MUL(mm, mm, 1, u->P, mm, 1, z, 1, 0, W);
        for (int j = 0; j < mm; j++) u->K[j * pp + d] = W[j];
        if (u->F[q] > c->tol) {
            const double f = u->F[q], e = u->v[q];
            for (int j = 0; j < mm; j++) a[j] = a[j] + W[j] * e / f;
            for (int j = 0; j < mm; j++) { const double b = W[j]; double *restrict p = u->P + j * mm; for (int l = 0; l < mm; l++) p[l] = p[l] - b * W[l] / f; }
        }
    }
    if (k) {
        double x[2], q, sl, lg[OBS];
        for (int a_ = 0; a_ < k; a_++) for (int b = 0; b < k; b++) { F[a_ * k + b] /= sg[a_] * sg[b]; if (!isfinite(F[a_ * k + b])) return 1; }
        x[0] = det(k, F, ww, piv);
        if (inv(k, F, iF, ww, piv) || !(x[0] > 0.0)) return 1;
        for (int a_ = 0; a_ < k; a_++) for (int b = 0; b < k; b++) iF[a_ * k + b] /= sg[a_] * sg[b];
        o->cb(0, x);
        for (int j = 0; j < k; j++) { double y[2] = {sg[j], 0.0}; o->cb(0, y); lg[j] = y[0]; }
        sl = np_sum(k, lg);
        MUL(1, k, k, v, 0, 1, iF, k, 1, t);
        MUL(1, k, 1, t, 0, 1, v, 1, 0, &q);
        u->lik = (x[0] + 2 * sl) + q + k * c->log2pi;
    }
    for (int q = k - 1; q >= 0; q--) if (u->F[q] > c->tol) back_one(mm, c->Z + s->d2[q] * mm, u->v[q], u->F[q], u->K + s->d2[q], pp, r);
    MUL(nx, nx, mm, c->Q, nx, 1, R, 1, nx, t);
    MUL(nx, mm, 1, t, mm, 1, r, 1, 0, u->eta);
    MUL(mm, mm, 1, T, 1, mm, r, 1, 0, a);
    for (int q = s->n1 - 1; q >= 0; q--) {
        const int d = s->d1[q];
        if (s->F1[d * s->sv] > c->tol) back_one(mm, c->Z + d * mm, s->v1[d * s->sv], s->F1[d * s->sv], s->K1 + d, pp, a);
    }
    MUL(mm, mm, 1, s->P11, mm, 1, a, 1, 0, u->alpha);
    for (int j = 0; j < mm; j++) u->alpha[j] = s->a11[j * s->s1] + u->alpha[j];
    return 0;
}

/* _tv_forward from its second period on (index t0 = 1) with an, Pn the prediction for t0 (arrays as in Python; Tn, Rn: (T + 1) x mm x mm / nx) */
void pydyn_occ_uni_fwd(int mm_, int pp, int nx, int T, const double *Y, const double *Z, const double *H, const double *Q, double tol, const int *nd,
                       const int *di, const double *TT, const double *RR, const double *CC, double *an, double *Pn, double *a, double *a1,
                       double *P1, double *v, double *Fi, double *Ki)
{
    const bint mm = mm_;
    const size_t A = (size_t)(mm * mm);
    double *W = (double *)xmalloc(sizeof(double) * (3 * A + (size_t)(mm * nx + 2 * mm))), *V = W + A, *X = V + A, *at = X + A, *U = at + mm;
    for (int t = 0; t < T; t++) {
        for (bint j = 0; j < mm; j++) { a1[j * (T + 1) + t] = an[j]; at[j] = an[j]; }
        memcpy(P1 + (size_t)t * A, Pn, sizeof(double) * A);
        for (int q = 0; q < nd[t]; q++) {
            const int i = di[t * pp + q];
            const double *z = Z + i * mm;
            double x, *K = Ki + (size_t)t * (size_t)(mm * pp) + i;
            MUL(1, mm, 1, z, 0, 1, at, 1, 0, &x);
            const double e = v[i * T + t] = Y[i * T + t] - x;
            MUL(1, mm, mm, z, 0, 1, Pn, mm, 1, W);
            MUL(1, mm, 1, W, 0, 1, z, 1, 0, &x);
            const double f = Fi[i * T + t] = x + H[i * pp + i];
            MUL(mm, mm, 1, Pn, mm, 1, z, 1, 0, W);
            for (bint j = 0; j < mm; j++) K[j * pp] = W[j];
            if (f > tol) {
                for (bint j = 0; j < mm; j++) at[j] = at[j] + W[j] * e / f;
                for (bint j = 0; j < mm; j++) { const double b = W[j]; double *restrict p = Pn + j * mm; for (bint l = 0; l < mm; l++) p[l] = p[l] - b * W[l] / f; }
                for (bint j = 0; j < mm; j++) for (bint l = 0; l <= j; l++) Pn[j * mm + l] = Pn[l * mm + j] = (Pn[j * mm + l] + Pn[l * mm + j]) / 2;
            }
        }
        for (bint j = 0; j < mm; j++) a[j * T + t] = at[j];
        const double *Tn = TT + (size_t)(t + 1) * A, *Rn = RR + (t + 1) * mm * nx, *Cn = CC + (t + 1) * mm;
        MUL(mm, mm, 1, Tn, mm, 1, at, 1, 0, an);
        for (bint j = 0; j < mm; j++) an[j] += Cn[j];
        MUL(mm, mm, mm, Tn, mm, 1, Pn, mm, 1, W);
        MUL(mm, mm, mm, W, mm, 1, Tn, 1, mm, V);
        MUL(mm, nx, nx, Rn, nx, 1, Q, nx, 1, U);
        MUL(mm, nx, mm, U, nx, 1, Rn, 1, nx, X);
        for (size_t j = 0; j < A; j++) V[j] += X[j];
        for (bint j = 0; j < mm; j++) for (bint l = 0; l < mm; l++) Pn[j * mm + l] = (V[j * mm + l] + V[l * mm + j]) / 2;
    }
    for (bint j = 0; j < mm; j++) a1[j * (T + 1) + T] = an[j];
    free(W);
}

/* _univariate_backward without the smoothed uncertainty; r: mm zeros in, r_0 out */
void pydyn_occ_uni_bwd(int mm_, int pp, int nx, int T, const double *Z, const double *Q, double tol, const int *nd, const int *di, const double *a1,
                       int n1, const double *P1, const double *v, const double *Fi, const double *Ki, const double *TT, const double *RR,
                       double *alphahat, double *etahat, double *r)
{
    const bint mm = mm_;
    double *w = (double *)xmalloc(sizeof(double) * (size_t)(mm * nx + mm + nx));
    double *x = w + mm * nx, *e = x + mm;
    for (int t = T - 1; t >= 0; t--) {
        for (int q = nd[t] - 1; q >= 0; q--) {
            const int i = di[t * pp + q];
            if (Fi[i * T + t] > tol) back_one(mm_, Z + i * mm, v[i * T + t], Fi[i * T + t], Ki + (size_t)t * (size_t)(mm * pp) + i, pp, r);
        }
        MUL(mm, mm, 1, P1 + (size_t)t * (size_t)(mm * mm), mm, 1, r, 1, 0, x);
        for (bint j = 0; j < mm; j++) alphahat[j * T + t] = a1[j * n1 + t] + x[j];
        MUL(nx, nx, mm, Q, nx, 1, RR + t * mm * nx, 1, nx, w);
        MUL(nx, mm, 1, w, mm, 1, r, 1, 0, e);
        for (int j = 0; j < nx; j++) etahat[j * T + t] = e[j];
        MUL(mm, mm, 1, TT + (size_t)t * (size_t)(mm * mm), 1, mm, r, 1, 0, x);
        memcpy(r, x, sizeof(double) * (size_t)mm);
    }
    free(w);
}

/* exact = 0: Cholesky factor of F (lower, C order) and its inverse; 1: not safely positive definite, Python decides */
static int chol_inv(int k, const double *F, double *Li, double *logdet)
{
    double L[OBS * OBS];
    *logdet = 0.0;
    for (int j = 0; j < k; j++) {
        double d = F[j * k + j];
        for (int l = 0; l < j; l++) d -= L[j * k + l] * L[j * k + l];
        if (!(d > 0.0)) return 1;
        d = sqrt(d);
        L[j * k + j] = d;
        *logdet += log(d);
        for (int i = j + 1; i < k; i++) {
            double t = F[i * k + j];
            for (int l = 0; l < j; l++) t -= L[i * k + l] * L[j * k + l];
            L[i * k + j] = t / d;
        }
    }
    *logdet *= 2.0;
    for (int j = 0; j < k; j++) {
        for (int i = 0; i < j; i++) Li[i * k + j] = 0.0;
        Li[j * k + j] = 1.0 / L[j * k + j];
        for (int i = j + 1; i < k; i++) {
            double t = 0.0;
            for (int l = j; l < i; l++) t -= L[i * k + l] * Li[l * k + j];
            Li[i * k + j] = t / L[i * k + i];
        }
    }
    const double f = frob(k * k, Li);
    return !(frob(k * k, F) * f * f * k * EPS < 1e-6);
}

/* x = Li' Li y */
static void chol_solve(int k, const double *Li, const double *y, double *x)
{
    double t[OBS];
    for (int i = 0; i < k; i++) { t[i] = 0.0; for (int j = 0; j <= i; j++) t[i] += Li[i * k + j] * y[j]; }
    for (int i = 0; i < k; i++) { x[i] = 0.0; for (int j = i; j < k; j++) x[i] += Li[j * k + i] * t[j]; }
}

/* S = A B' for matrices by columns (n x m) of which the product is known to be symmetric: lower part computed, S full */
CLONES
static void sym_product(int n, int m, const double *A, const double *B, double *restrict S)
{
    for (int j = 0; j < n; j++) for (int i = j; i < n; i++) S[j * n + i] = 0.0;
    for (int l = 0; l < m; l++) for (int j = 0; j < n; j++) {
        const double b = B[l * n + j], *a = A + l * n;
        double *s = S + j * n;
        for (int i = j; i < n; i++) s[i] += a[i] * b;
    }
}
static void mirror(int n, double *S) { for (int j = 0; j < n; j++) for (int i = j + 1; i < n; i++) S[i * n + j] = S[j * n + i]; }

static int step_fast(const pkf_t *c, step_t *s)
{
    const int k = s->n1, mm = c->mm, pp = c->pp;
    double F[OBS * OBS], y[OBS], ld;
    if (!k) return 0;
    for (int i = 0; i < k; i++) {
        const int zi = c->z[s->d1[i]];
        for (int j = 0; j < k; j++) F[i * k + j] = s->P11[zi * mm + c->z[s->d1[j]]] + c->H[s->d1[i] * pp + s->d1[j]];
        y[i] = s->v1[s->d1[i] * s->sv];
    }
    if (chol_inv(k, F, s->iF1, &ld)) return 1;
    chol_solve(k, s->iF1, y, s->b1);
    return 0;
}


/* The update with the rule of a node: Tc (mm x m, by columns: states s), R (mm x nx, by columns), C */
CLONES
static int update_fast(const occ_t *o, const pkf_t *c, const fast_t *f, const step_t *s, int i, const double *Tc, const double *R, const double *C,
                       upd_t *u)
{
    const int mm = c->mm, m = o->m, k = s->n2, k1 = s->n1, pp = c->pp, nx = o->nx;
    const int *rs = f->rs;
    double *U = f->w, *V = U + mm * m, *x = V + mm * (nx > pp ? nx > 8 ? nx : 8 : pp > 8 ? pp : 8), *g = x + mm + m;
    for (int j = 0; j < mm; j++) u->a1[j] = C[j];
    for (int l = 0; l < m; l++) { const double b = s->ap[rs[l] * s->sp], *t = Tc + l * mm; for (int j = 0; j < mm; j++) u->a1[j] += t[j] * b; }
    if (m >= BIG) {
        double *S = x + 2 * (mm + m) + 64;                /* P_prev(s, s) */
        for (int l = 0; l < m; l++) for (int h = 0; h < m; h++) S[l * m + h] = s->Pp[rs[h] * mm + rs[l]];
        pydyn_blas_gemm(0, 0, mm, m, m, 1.0, Tc, mm, S, m, 0.0, U, mm);
        pydyn_blas_gemm(0, 1, mm, mm, m, 1.0, U, mm, Tc, mm, 0.0, u->P1, mm);
    } else {
    for (int l = 0; l < m; l++) {                        /* U = T P_prev(s, s) */
        double *restrict q = U + l * mm;
        for (int j = 0; j < mm; j++) q[j] = 0.0;
        for (int h = 0; h < m; h++) { const double b = s->Pp[rs[h] * mm + rs[l]], *t = Tc + h * mm; for (int j = 0; j < mm; j++) q[j] += t[j] * b; }
    }
    sym_product(mm, m, U, Tc, u->P1);
    }
    for (int l = 0; l < nx; l++) {
        double *restrict q = V + l * mm;
        for (int j = 0; j < mm; j++) q[j] = 0.0;
        for (int h = 0; h < nx; h++) { const double b = c->Q[h * nx + l], *t = R + h * mm; if (b != 0.0) for (int j = 0; j < mm; j++) q[j] += t[j] * b; }
    }
    for (int l = 0; l < nx; l++) for (int j = 0; j < mm; j++) {
        const double b = R[l * mm + j], *a = V + l * mm; double *restrict q = u->P1 + j * mm;
        for (int h = j; h < mm; h++) q[h] += a[h] * b;
    }
    mirror(mm, u->P1);
    double y[OBS] = {0.0}, b2[OBS];
    for (int l = 0; l < m; l++) g[l] = 0.0;
    for (int l = 0; l < nx; l++) u->eta[l] = 0.0;
    memcpy(u->P, u->P1, sizeof(double) * (size_t)(mm * mm));
    if (!k) u->lik = 0.0;
    else {
        double F[OBS * OBS], Li[OBS * OBS], ld, q = 0.0;
        int zz[OBS];
        for (int a = 0; a < k; a++) { zz[a] = c->z[s->d2[a]]; y[a] = c->Y[s->d2[a] * c->last + i] - u->a1[zz[a]]; u->v[a] = y[a]; }
        for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) F[a * k + b] = u->P1[zz[a] * mm + zz[b]] + c->H[s->d2[a] * pp + s->d2[b]];
        if (chol_inv(k, F, Li, &ld)) return 1;
        for (int a = 0; a < k; a++) {                    /* V = P1(:, z) L^-T, the squared scaled errors */
            double e = 0.0, *restrict h = V + a * mm;
            for (int j = 0; j < mm; j++) h[j] = 0.0;
            for (int b = 0; b <= a; b++) {
                const double l = Li[a * k + b], *p = u->P1 + zz[b] * mm;
                e += l * y[b];
                for (int j = 0; j < mm; j++) h[j] += p[j] * l;
            }
            q += e * e;
        }
        u->lik = ld + q + k * c->log2pi;
        if (m >= BIG) pydyn_blas_gemm(0, 1, mm, mm, k, -1.0, V, mm, V, mm, 1.0, u->P, mm);
        else for (int a = 0; a < k; a++) for (int j = 0; j < mm; j++) {
            const double b = V[a * mm + j], *h = V + a * mm; double *restrict p = u->P + j * mm;
            for (int l = j; l < mm; l++) p[l] -= h[l] * b;
        }
        mirror(mm, u->P);
        chol_solve(k, Li, y, b2);
        for (int l = 0; l < m; l++) for (int a = 0; a < k; a++) g[l] += Tc[l * mm + zz[a]] * b2[a];
        double e[64];
        for (int l = 0; l < nx; l++) { e[l] = 0.0; for (int a = 0; a < k; a++) e[l] += R[l * mm + zz[a]] * b2[a]; }
        for (int l = 0; l < nx; l++) for (int h = 0; h < nx; h++) u->eta[l] += c->Q[l * nx + h] * e[h];
    }
    /* alpha1 = a1_1 + P1_1 (L1' T2' r2 + Z1' iF1 v1) */
    for (int j = 0; j < mm; j++) x[j] = 0.0;
    for (int l = 0; l < m; l++) { const double b = g[l], *p = s->P11 + rs[l] * mm; for (int j = 0; j < mm; j++) x[j] += p[j] * b; }
    if (k1) {
        double h[OBS];
        for (int a = 0; a < k1; a++) y[a] = x[c->z[s->d1[a]]];
        chol_solve(k1, s->iF1, y, h);
        for (int a = 0; a < k1; a++) { const double b = s->b1[a] - h[a], *p = s->P11 + c->z[s->d1[a]] * mm; for (int j = 0; j < mm; j++) x[j] += p[j] * b; }
    }
    for (int j = 0; j < mm; j++) u->alpha[j] = s->a11[j * s->s1] + x[j];
    return 0;
}

/* T, R, C of a node on the filter's states (C order), as _PKFContext.rule */
static void restricted(const occ_t *o, const pkf_t *c, int node, double *T, double *R, double *C)
{
    const node_t *v = o->nd + node;
    const int mm = c->mm, n = o->n, nx = o->nx;
    if (T) memset(T, 0, sizeof(double) * (size_t)(mm * mm));
    for (int i = 0; i < mm; i++) {
        const int q = c->r[i];
        if (T) for (int j = 0; j < mm; j++) { const int h = o->sidx[c->r[j]]; if (h >= 0) T[i * mm + j] = v->T[o->exact ? q * n + h : h * n + q]; }
        memcpy(R + i * nx, v->R + q * nx, sizeof(double) * (size_t)nx);
        C[i] = v->c[q];
    }
}

static void restricted_fast(const occ_t *o, const pkf_t *c, int node, double *Tc, double *R, double *C)
{
    const node_t *v = o->nd + node;
    const int mm = c->mm, n = o->n, nx = o->nx;
    for (int l = 0; l < o->m; l++) for (int i = 0; i < mm; i++) Tc[l * mm + i] = v->T[l * n + c->r[i]];
    for (int i = 0; i < mm; i++) { for (int l = 0; l < nx; l++) R[l * mm + i] = v->R[c->r[i] * nx + l]; C[i] = v->c[c->r[i]]; }
}

enum { PYTHON = 1 };

/* One solution of the piecewise-linear model from the state `alpha` (filter states) and the shock `eta`; g: init_regime (ng nodes, one per
 * period; ng = 0: none).  Regimes of the three periods in q->regs (a given regime of a period without shock is kept as it is), the rule's
 * node in q->node.  0, Dynare's error code, PYTHON or a negative status. */
static int solve_from(occ_t *o, const pkf_t *c, run_t *r, const double *alpha, const double *eta, int ng, const int *g, int periods, int maxit,
                      double *y0, algo_t *q)
{
    int n0 = c->sim.check_ahead > periods - 3 ? c->sim.check_ahead : periods - 3;
    opt_t op = c->sim;
    op.maxit = maxit;
    /* max_check_ahead_periods: no guess of its own reaches beyond it, so the next period's regime is the shifted one; a given regime may */
    if (op.has_max) for (int j = 0; j < ng; j++) if (o->nd[g[j]].len >= op.max_check) return PYTHON;
    for (int j = 0; j < o->n; j++) y0[j] = 0.0;
    for (int j = 0; j < c->mm; j++) { if (!isfinite(alpha[j])) return PYTHON; y0[c->r[j]] = alpha[j]; }
    for (int j = 0; j < o->nx; j++) if (!isfinite(eta[j])) return PYTHON;
    run_grow(r, n0 + c->sim.maxit + 8);
    memset(r->bi, 0, (size_t)n0 + 1); r->L = n0 + 1; r->n0 = n0;
    int st = solve_period(o, r, &op, ng ? g[0] : -1, n0, y0, eta, 1);
    if (st) return st;
    int us = r->hL[r->maxit];
    q->regs[0] = find(o, HIST(r, us), r->hL[us]);
    if (q->regs[0] < 0) return q->regs[0];
    /* the regime of the next period is that of the updated guess */
    if (r->chosen) { q->regs[1] = o->nd[q->regs[0]].parent; if (q->regs[1] < 0) q->regs[1] = 0; }
    else {
        if (r->bi[r->L - 1]) return PYTHON;
        q->regs[1] = find(o, r->bi + 1, r->L - 1);
        if (q->regs[1] < 0) return q->regs[1] == EXPLODED ? TOO_LARGE : q->regs[1];
    }
    if (ng > 1) q->regs[1] = g[1];
    q->regs[2] = ng > 2 ? g[2] : o->nd[q->regs[1]].parent < 0 ? 0 : o->nd[q->regs[1]].parent;
    q->node = r->node;
    return 0;
}

/* the update from a known state (particle filter, exact = 0): everything that depends on the regime only, kept per node */
typedef struct { int ok; double ld, *Tz, *cz, *Li, *Ge; } point_t;
typedef struct { int cap; point_t **at; } points_t;

typedef struct { occ_t *o; const pkf_t *c; run_t *r; step_t s; fast_t f; int i; double *y0, *Tw, *Rw, *Cw, *w, *lh; int *hist; points_t *pt; } alg_t;

static const point_t *point_of(const alg_t *z, int node)
{
    points_t *pt = z->pt;
    const occ_t *o = z->o; const pkf_t *c = z->c;
    const int k = z->s.n2, m = o->m, nx = o->nx, n = o->n, pp = c->pp;
    if (node >= pt->cap) {
        int cap = 2 * node + 16;
        pt->at = (point_t **)realloc(pt->at, sizeof(point_t *) * (size_t)cap);
        if (!pt->at) abort();
        for (int i = pt->cap; i < cap; i++) pt->at[i] = NULL;
        pt->cap = cap;
    }
    if (pt->at[node]) return pt->at[node];
    point_t *q = (point_t *)xmalloc(sizeof(point_t) + sizeof(double) * (size_t)(k * m + k + k * k + nx * k));
    q->Tz = (double *)(q + 1); q->cz = q->Tz + k * m; q->Li = q->cz + k; q->Ge = q->Li + k * k; q->ld = 0.0;
    const node_t *v = o->nd + node;
    double F[OBS * OBS], G[OBS * 64], Rz[OBS * 64], iF[OBS * OBS];
    for (int a = 0; a < k; a++) {
        const int row = c->r[c->z[z->s.d2[a]]];
        for (int l = 0; l < m; l++) q->Tz[a * m + l] = v->T[l * n + row];
        for (int l = 0; l < nx; l++) Rz[a * nx + l] = v->R[row * nx + l];
        q->cz[a] = v->c[row];
    }
    for (int a = 0; a < k; a++) for (int l = 0; l < nx; l++) { double s = 0.0; for (int h = 0; h < nx; h++) s += Rz[a * nx + h] * c->Q[h * nx + l]; G[a * nx + l] = s; }
    for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) {
        double s = c->H[z->s.d2[a] * pp + z->s.d2[b]];
        for (int l = 0; l < nx; l++) s += G[a * nx + l] * Rz[b * nx + l];
        F[a * k + b] = s;
    }
    q->ok = !k || !chol_inv(k, F, q->Li, &q->ld);
    if (q->ok) {
        for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) { double s = 0.0; for (int h = a > b ? a : b; h < k; h++) s += q->Li[h * k + a] * q->Li[h * k + b]; iF[a * k + b] = s; }
        for (int l = 0; l < nx; l++) for (int b = 0; b < k; b++) { double s = 0.0; for (int a = 0; a < k; a++) s += G[a * nx + l] * iF[a * k + b]; q->Ge[l * k + b] = s; }
    }
    return pt->at[node] = q;
}

static int update_point(const alg_t *z, int node, upd_t *u)
{
    const point_t *q = point_of(z, node);
    const int k = z->s.n2, m = z->o->m, nx = z->o->nx;
    const double *yhat = z->s.ap;
    if (!q->ok) return 1;
    double e2 = 0.0;
    for (int a = 0; a < k; a++) {
        double s = q->cz[a];
        for (int l = 0; l < m; l++) s += q->Tz[a * m + l] * yhat[z->f.rs[l]];
        u->v[a] = z->c->Y[z->s.d2[a] * z->c->last + z->i] - s;
    }
    for (int a = 0; a < k; a++) { double s = 0.0; for (int b = 0; b <= a; b++) s += q->Li[a * k + b] * u->v[b]; e2 += s * s; }
    u->lik = k ? q->ld + e2 + k * z->c->log2pi : 0.0;
    for (int l = 0; l < nx; l++) { double s = 0.0; for (int a = 0; a < k; a++) s += q->Ge[l * k + a] * u->v[a]; u->eta[l] = s; }
    for (int j = 0; j < z->c->mm; j++) u->alpha[j] = yhat[j];
    return 0;
}

static int upd(const alg_t *z, const double *T, const double *R, const double *C, upd_t *u)
{
    if (z->c->uni) return update_uni(z->o, z->c, &z->s, z->i, T, R, C, u, z->w, z->o->piv);
    return z->o->exact ? update_exact(z->o, z->c, &z->s, z->i, T, R, C, u, z->w, z->o->piv) : update_fast(z->o, z->c, &z->f, &z->s, z->i, T, R, C, u);
}
static int upd_rule(const alg_t *z, int node, upd_t *u)
{
    if (z->pt) return update_point(z, node, u);
    if (z->o->exact || z->c->uni) restricted(z->o, z->c, node, z->Tw, z->Rw, z->Cw); else restricted_fast(z->o, z->c, node, z->Tw, z->Rw, z->Cw);
    return upd(z, z->Tw, z->Rw, z->Cw, u);
}
static int next_node(const occ_t *o, int node) { return o->nd[node].parent < 0 ? 0 : o->nd[node].parent; }

/* kalman_update_algo_1.m (occbin_filter._algo): ng = 0: from the linear model (T2 = NULL).  Otherwise regimes0 = g: from the matrices T2, R2,
 * C2, or (T2 = NULL, guess_regime) from the rule of g[0].  given: the regimes0 (ng = 0: the linear model's) are the solver's first guess.  0: q filled; Dynare's error code; PYTHON or a negative status */
static int algo(const alg_t *z, int ng, const int *g, const double *T2, const double *R2, const double *C2, int given, algo_t *q)
{
    occ_t *o = z->o; const pkf_t *c = z->c; run_t *r = z->r;
    const int M = c->sim.maxit;
    int st, periods = c->periods, niter = 1, was, gg[3] = {0, 0, 0};
    double *y0 = z->y0;
    q->lik = INFINITY; q->reached = 0;
    if (ng && !T2) {
        gg[0] = g[0]; gg[1] = next_node(o, gg[0]); gg[2] = next_node(o, gg[1]);
        if ((st = ensure(o, gg[0])) < 0) return st;
        if (upd_rule(z, gg[0], &q->up)) return PYTHON;
        st = solve_from(o, c, r, q->up.alpha, q->up.eta, 3, gg, periods, M, y0, q);
        if (st > PYTHON) st = solve_from(o, c, r, q->up.alpha, q->up.eta, 0, NULL, periods, M, y0, q);
    } else {
        if (ng) { gg[0] = g[0]; gg[1] = g[1]; }
        if (upd(z, T2, R2, C2, &q->up)) return PYTHON;
        q->lik0 = q->up.lik;
        st = given ? solve_from(o, c, r, q->up.alpha, q->up.eta, 3, gg, periods, M, y0, q) : solve_from(o, c, r, q->up.alpha, q->up.eta, 0, NULL, periods, M, y0, q);
        if (st > PYTHON) st = given ? solve_from(o, c, r, q->up.alpha, q->up.eta, 0, NULL, periods, M, y0, q) : solve_from(o, c, r, q->up.alpha, q->up.eta, ng ? 2 : 3, gg, periods, M, y0, q);
    }
    if (st) return st;
    q->reached = q->regs[0];
    was = gg[0];
    z->hist[0] = was; z->lh[0] = q->up.lik;
    int again = 0;
    while (q->regs[0] != was && niter <= c->maxiter) {
        niter++;
        z->hist[niter - 1] = q->regs[0];
        if (upd_rule(z, q->node, &q->up)) return PYTHON;
        z->lh[niter - 1] = q->up.lik;
        for (int j = 0; j < 3; j++) if (o->nd[q->regs[j]].len + 1 > periods) periods = o->nd[q->regs[j]].len + 1;         /* _max_start */
        int before[3] = {q->regs[0], q->regs[1], q->regs[2]};
        st = solve_from(o, c, r, q->up.alpha, q->up.eta, 1, before, periods, M, y0, q);
        if (st > PYTHON && !c->uni) st = solve_from(o, c, r, q->up.alpha, q->up.eta, 0, NULL, periods, M, y0, q);
        if (st) return st;
        q->reached = q->regs[0];
        was = before[0];
        int hit = -1;
        for (int h = 0; h < niter - 1 && hit < 0; h++) if (z->hist[h] == q->regs[0]) hit = h;
        if (hit >= 0) {                                  /* is_periodic: the regime with the best likelihood in the cycle */
            if (!c->periodic) return 330;
            int im = hit;
            for (int h = hit; h < niter; h++) { if (isnan(z->lh[h])) return PYTHON; if (z->lh[h] < z->lh[im]) im = h; }
            if (c->tie != 0.0 && isfinite(z->lh[im])) for (int h = hit; h < im; h++) if (!lower(z->lh[im], z->lh[h], c->tie)) { im = h; break; }
            for (int j = 0; j < 3; j++) if (o->nd[before[j]].len + 1 > periods) periods = o->nd[before[j]].len + 1;
            st = solve_from(o, c, r, q->up.alpha, q->up.eta, 1, z->hist + im, periods, 1, y0, q);
            if (st) return st;
            again = 1;
            break;
        }
    }
    if ((st = ensure(o, next_node(o, q->node))) < 0) return st;
    first_period(o, o->nd + q->node, y0, q->up.eta, q->y1);
    first_period(o, o->nd + next_node(o, q->node), q->y1, NULL, q->y2);
    if (again) {
        if (upd_rule(z, q->node, &q->up)) return PYTHON;
        if (c->one_state) {                              /* (occbin_filter: filter.periodic_solution_state = 'last_update') */
            for (int j = 0; j < c->mm; j++) y0[c->r[j]] = q->up.alpha[j];
            first_period(o, o->nd + q->node, y0, q->up.eta, q->y1);
            first_period(o, o->nd + next_node(o, q->node), q->y1, NULL, q->y2);
        }
    }
    if (niter > c->maxiter && q->regs[0] != was) return 331;
    q->lik = q->up.lik;
    q->cycled = again;
    return 0;
}

/* the node of the regime (0 1 0 / 1 5 5+4k) (kind 1) or (1 0 / 1 1+4k) of constraint j, beside those already in b */
static void mark(uint8_t *b, int kind, int k, int j)
{
    for (int i = kind == 1 ? 4 : 0; i < (kind == 1 ? 4 : 0) + 4 * k; i++) b[i] |= (uint8_t)(1 << j);
}

enum { FOUND = 256 };
typedef struct { int n; double lik[FOUND]; int reg[FOUND]; } found_t;
static void add(found_t *f, double lik, int reg) { if (f->n < FOUND) { f->lik[f->n] = lik; f->reg[f->n++] = reg; } }
static int among(const found_t *f, int reg) { for (int j = 0; j < f->n; j++) if (f->reg[j] == reg) return 1; return 0; }
/* the start of the last regime of constraint j (map_regime.m): 1 plus the last period in which it binds */
static int last_start(const occ_t *o, int node, int j)
{
    int s = 1;
    for (int t = 1; o->nd[node].parent >= 0; node = o->nd[node].parent, t++) if (o->nd[node].code >> j & 1) s = t + 1;
    return s;
}
static int same_regs(const algo_t *a, const algo_t *b) { return !memcmp(a->regs, b->regs, sizeof a->regs); }

/* kalman_update_engine.m (occbin_filter._engine) without the loss function; b: 4 records.  0: *best_ and *lik; Dynare's error
 * code, PYTHON or a negative status */
static int engine(const alg_t *z, int t, const double *T0, const double *R0, const double *C0, const double *T2, const double *R2,
                  const double *C2, algo_t **b, algo_t **best_, double *lik, double *predicted)
{
    occ_t *o = z->o; const pkf_t *c = z->c;
    const int g[2] = {c->reg[z->i], c->reg[z->i + 1]}, base = !g[0] && !g[1];
    algo_t *best = b[0], *alt = b[1], *use = NULL, *w;
    found_t f;
    f.n = 0;
    int info0, info1, info2 = 1;
#define PAIR(q_) (c->guess ? algo(z, 1, g, NULL, NULL, NULL, 1, q_) : algo(z, 2, g, T2, R2, C2, 0, q_))       /* from the predicted regimes */
#define TRY(call_) do { st = (call_); if (st < 0 || st == PYTHON) return st; } while (0)
    int st;
    TRY(algo(z, 0, NULL, T0, R0, C0, c->guess, best));
    *predicted = best->lik0;
    int flag = info0 = info1 = st;
    if (!st) add(&f, best->lik, best->regs[0]);
    if (info0) {
        if (!base) { TRY(PAIR(best)); if (!c->guess) *predicted = best->lik0; flag = info1 = st; if (!st) add(&f, best->lik, best->regs[0]); }
    } else if (!base) {
        TRY(PAIR(alt));
        if (!c->guess) *predicted = alt->lik0;
        info1 = st;
        if (!st && !same_regs(alt, best)) add(&f, alt->lik, alt->regs[0]);
        if (!st && lower(alt->lik, best->lik, c->tie)) { w = best; best = alt; alt = w; }
    } else if (t <= c->n_extra) return PYTHON;
    if (t >= c->first_binding) {
        int relaxed = 0, which = 0, diff = 0;
        if (c->relax && !flag && f.n == 1) for (int j = 0; j < o->k; j++) {
            const int d = last_start(o, best->regs[0], j) - last_start(o, g[0], j);
            if (!j || d > diff) { diff = d; which = j; }
        }
        if (c->relax && diff > c->relax_tol) {           /* filter.use_relaxation: shorter and shorter spells as long as the guess is confirmed */
            algo_t *q = b[2];
            int now = best->regs[0], same = 1;
            relaxed = 1;
            while (same) {
                const int s = last_start(o, now, which), L = o->nd[now].len + 1, bit = 1 << which;
                if (s <= 1) break;
                uint8_t *buf = (uint8_t *)xmalloc((size_t)L);
                memset(buf, 0, (size_t)L);
                rows_of(o, now, buf);
                buf[s - 2] &= (uint8_t)~bit;             /* the last period of the spell; one of a single period moves forward */
                int merged = 0;
                if (s > 2 && !(buf[s - 3] & bit)) { buf[s - 3] |= (uint8_t)bit; merged = s == 3 || buf[s - 4] & bit; }
                int nd = find(o, buf, L);
                free(buf);
                double l = INFINITY;
                st = TOO_LARGE; q->reached = 0;
                if (nd >= 0) TRY(algo(z, 1, &nd, NULL, NULL, NULL, 1, q));
                else if (nd != EXPLODED) return nd;
                if (!st) l = q->lik;
                if (f.n == FOUND) return PYTHON;
                now = q->reached;
                if (!among(&f, now)) add(&f, l, now);
                same = nd == now && !merged;
                if (!st && lower(l, best->lik, c->tie)) { w = best; best = q; q = w; }
            }
        }
        if ((c->brute && !relaxed && info0 && info1) || (c->brute_extra && (info0 || info1))) {
            uint8_t buf[32];
            algo_t *q = NULL, *q2 = NULL;                /* two records that are free */
            for (int j = 3; j >= 0; j--) if (b[j] != best) { if (!q2) q2 = b[j]; else if (!q) q = b[j]; }
#define GUESS(q_) do { int nd_ = find(o, buf, 32); if (nd_ == EXPLODED) { info2 = TOO_LARGE; break; } if (nd_ < 0) return nd_; TRY(algo(z, 1, &nd_, NULL, NULL, NULL, 1, q_)); info2 = st; } while (0)
            if (o->k == 1) {
                for (int kk = 1; kk < 6; kk++) {
                    memset(buf, 0, 32); mark(buf, 1, kk, 0);
                    GUESS(q);
                    if (!info2) { use = q; w = q; q = q2; q2 = w; if (!(!flag && same_regs(use, best))) break; }
                    memset(buf, 0, 32); mark(buf, 2, kk, 0);
                    GUESS(q);
                    if (!info2) use = q;
                    if (use) { info2 = 0; break; }
                }
            } else {
                for (int jk = 0; jk < 2 && !use; jk++) for (int kk = 1; kk < 6 && !use; kk++) {
                    int out = 0;
                    for (int jr = 0; jr < 2 && !out; jr++) for (int kind = 1; kind < 3 && !out; kind++) {
                        for (int kj = 1; kj < 2 + (jk > 0); kj++) {
                            memset(buf, 0, 32); mark(buf, kind, kk, jr);
                            if (jk) mark(buf, kj == 1 ? 2 : 1, jk, 1 - jr);
                            GUESS(q);
                            if (!info2) { use = q; w = q; q = q2; q2 = w; if (!(!flag && same_regs(use, best))) { out = 1; break; } }
                        }
                    }
                    if (use) info2 = 0;
                }
            }
            if (!info2 && use) {
                if (!among(&f, use->regs[0])) add(&f, use->lik, use->regs[0]);
                if (lower(use->lik, flag ? INFINITY : best->lik, c->tie)) { best = use; flag = 0; }
            }
        }
    }
    *best_ = best;
    if (flag) return flag;
    *lik = best->lik;
    if (t >= c->first_binding && f.n > 1) {
        for (int j = 0; j < f.n; j++) if (isnan(f.lik[j])) return PYTHON;
        if (o->exact) { o->cb(f.n, f.lik); *lik = f.lik[0]; }
        else {
            double mn = f.lik[0], sum = 0.0;
            for (int j = 1; j < f.n; j++) if (f.lik[j] < mn) mn = f.lik[j];
            for (int j = 0; j < f.n; j++) sum += exp(-(f.lik[j] - mn) / 2.0);
            *lik = -2.0 * log(sum) + mn;
        }
    }
    return 0;
#undef TRY
#undef PAIR
#undef GUESS
}

static void algo_mem(algo_t *q, int n, int mm, int pp, int nx, double **p)
{
    q->y1 = *p; *p += n; q->y2 = *p; *p += n;
    q->up.a1 = *p; *p += mm; q->up.P1 = *p; *p += mm * mm; q->up.P = *p; *p += mm * mm; q->up.v = *p; *p += pp;
    q->up.eta = *p; *p += nx; q->up.alpha = *p; *p += mm; q->up.F = *p; *p += pp; q->up.K = *p; *p += mm * pp;
}

/* The loop of _pkf_forward from period t (1-based) on.  Returns the period that needs Python (last + 1: none left), or a negative status (*at:
 * the period to resume from), or the period that failed with its error code in *code. */
int pydyn_occ_pkf(occ_t *o, const pkf_t *c, int t, int *at, int *code)
{
    const int mm = c->mm, pp = c->pp, last = c->last, nx = o->nx, n = o->n, m = o->m;
    const int fast = !o->exact && !c->uni;
    if ((fast && (pp > OBS || nx > 64)) || (c->uni && pp > OBS)) return GIVE_UP;
    size_t A = (size_t)mm * (size_t)mm, B = 2 * (size_t)n + 2 * A + 2 * (size_t)mm + 2 * (size_t)pp + (size_t)nx + (size_t)(mm * pp);
    size_t W = 4 * A + 8 * (size_t)(mm + nx) * (size_t)(pp + nx + 8) + 8 * (size_t)pp * (size_t)pp + 64;
    double *mem = (double *)xmalloc(sizeof(double) * (4 * B + 6 * A + (size_t)(4 * mm * nx + 6 * mm + n) + 2 * (size_t)(pp * pp) + (size_t)(pp + c->maxiter + 2) + W)), *p = mem;
    int *hist = (int *)xmalloc(sizeof(int) * (size_t)(c->maxiter + 2 + m)), *rs = hist + c->maxiter + 2, ret = 0;
    algo_t X[4], *xs[4], *best = NULL;
    for (int j = 0; j < 4; j++) { algo_mem(X + j, n, mm, pp, nx, &p); xs[j] = X + j; }
    alg_t z;
    step_t s;
    memset(&z, 0, sizeof z);
    memset(&s, 0, sizeof s);
    *code = 0;
    s.L1 = p; p += A; s.iF1 = p; p += pp * pp; s.b1 = p; p += pp;
    double *Tw = p; p += A;
    double *Rw = p; p += mm * nx;
    double *Cw = p; p += mm;
    double *Tb = p; p += A;
    double *Rb = p; p += mm * nx;
    double *Cb = p; p += mm;
    double *Tg = p; p += A;
    double *Rg = p; p += mm * nx;
    double *y0 = p; p += n;
    z.lh = p; p += c->maxiter + 2;
    double *w = p;
    if (fast) for (int j = 0; j < m; j++) {
        rs[j] = -1;
        for (int i = 0; i < mm; i++) if (c->r[i] == o->s[j]) rs[j] = i;
        if (rs[j] < 0) { free(mem); free(hist); return GIVE_UP; }        /* a state that the filter does not have */
    }
    const double *T0 = c->T0, *R0 = c->R0;
    for (int j = 0; j < mm; j++) Cb[j] = 0.0;
    if (fast) { restricted_fast(o, c, 0, Tb, Rb, Cb); T0 = Tb; R0 = Rb; }
    run_t R, *r = &R;
    run_init(r, c->sim.maxit, c->sim.check_ahead + c->sim.maxit + 64);
    const int from = t;
    z.o = o; z.c = c; z.r = r; z.f.w = w; z.f.rs = rs; z.y0 = y0; z.Tw = Tw; z.Rw = Rw; z.Cw = Cw; z.w = w; z.hist = hist;
    for (; t <= last; t++) {
        const int i = t - 1;
        *at = t;
        if (t > from) trim(o, 1);
        const int *di = c->di + i * pp;
        s.d2 = di; s.n2 = c->nd[i];
        if (i == 0) {
            s.ap = s.a11 = c->ainit; s.sp = s.s1 = 1; s.Pp = s.P11 = c->Pinit; s.n1 = 0; s.d1 = di; s.v1 = c->vv; s.sv = last;
        } else {
            s.ap = c->a0 + i - 1; s.sp = last; s.a11 = c->a1 + i - 1; s.s1 = last + 1; s.Pp = c->P0 + (size_t)(i - 1) * A;
            s.P11 = c->P1 + (size_t)(i - 1) * A; s.n1 = c->nd[i - 1]; s.d1 = di - pp; s.v1 = c->vv + i - 1; s.sv = last;
        }
        if (c->uni) { s.F1 = c->Fi + (i ? i - 1 : 0); s.K1 = c->Ki + (size_t)(i ? i - 1 : 0) * (size_t)(mm * pp); }
        else if (o->exact ? step_exact(o, c, &s, w, o->piv) : step_fast(c, &s)) { ret = t; break; }
        const double *T2 = c->TT + (size_t)i * A, *R2 = c->RR + i * mm * nx, *C2 = c->CC + i * mm;
        double lik = 0.0, predicted = 0.0;
        if (c->predicted && (!fast || i == 0)) { ret = t; break; }       /* (the first period: the given covariance is that of the period before) */
        if (fast && (c->reg[i] || c->reg[i + 1])) {
            for (int l = 0; l < m; l++) for (int j = 0; j < mm; j++) Tg[l * mm + j] = T2[j * mm + rs[l]];
            for (int l = 0; l < nx; l++) for (int j = 0; j < mm; j++) Rg[l * mm + j] = R2[j * nx + l];
            T2 = Tg; R2 = Rg;
        }
        z.i = i; z.s = s;
        ret = engine(&z, t, T0, R0, Cb, T2, R2, C2, xs, &best, &lik, &predicted);
        if (ret < 0) break;
        if (ret == PYTHON) { ret = t; break; }
        if (ret) { *code = ret; ret = t; break; }
        if (isnan(lik)) { ret = t; break; }
        if (!c->uni && t < c->first_binding && best->regs[0]) lik = INFINITY;
        if (c->check_inf && isinf(lik)) { *code = 320; ret = t; break; }
        int bad = 0;
        const int up = i + 1;
        for (int j = 0; j < mm; j++) {
            const int q = c->r[j];
            double a = best->y1[q], b = best->y2[q];
            if (o->exact) { a = (a + o->ys[q]) - o->ys[q]; b = (b + o->ys[q]) - o->ys[q]; }
            bad |= isnan(a) || isnan(b);
            c->a0[j * last + i] = a; c->aK[j * (last + 1) + up] = b; c->a1[j * (last + 1) + i] = best->up.a1[j]; c->a1[j * (last + 1) + up] = b;
        }
        if (bad) { ret = t; break; }
        c->lik[i] = c->predicted ? predicted : lik;
        c->cyc[i] = best->cycled;
        for (int j = 0; j < 3; j++) c->reg[i + j] = best->regs[j];
        if (c->trip) { for (int j = 0; j < 3; j++) c->trip[4 * i + j] = best->regs[j]; c->trip[4 * i + 3] = next_node(o, best->node); }
        for (int j = 0; j < s.n2; j++) c->vv[di[j] * last + i] = best->up.v[j];
        if (c->uni) for (int j = 0; j < s.n2; j++) {
            c->Fi[di[j] * last + i] = best->up.F[j];
            for (int l = 0; l < mm; l++) c->Ki[((size_t)i * (size_t)mm + (size_t)l) * (size_t)pp + (size_t)di[j]] = best->up.K[l * pp + di[j]];
        }
        int have = ensure(o, best->node);
        if (have >= 0) have = ensure(o, next_node(o, best->node));
        if (have < 0) { ret = have; break; }
        restricted(o, c, best->node, c->TT + (size_t)i * A, c->RR + i * mm * nx, c->CC + i * mm);
        restricted(o, c, next_node(o, best->node), c->TT + (size_t)up * A, c->RR + up * mm * nx, c->CC + up * mm);
        memcpy(c->P0 + (size_t)i * A, best->up.P, sizeof(double) * A);
        memcpy(c->P1 + (size_t)i * A, best->up.P1, sizeof(double) * A);
    }
    run_free(r); free(mem); free(hist);
    return ret ? ret : last + 1;
}

/* ====================================================================================================== particle filter (+occbin/+ppf) */
typedef struct {
    int guess, g0, g1, i;                                /* the PKF's regime of the period, the two predicted regimes, the period (0-based) */
    const double *T2, *R2, *C2;                          /* the predicted rule (filter states, C order) */
} part_t;

typedef struct {
    double *mem; int *hist, reg[3];
    algo_t X[4], *xs[4];
    alg_t z; run_t R; pkf_t c; points_t pt;
    double *Tb, *Rb, *Cb, *Tg, *Rg;
    const double *T0, *R0, *T2, *R2;
} work_t;

static void work_close(work_t *q)
{
    for (int i = 0; i < q->pt.cap; i++) free(q->pt.at[i]);
    free(q->pt.at); run_free(&q->R); free(q->mem); free(q->hist); free(q);
}

static work_t *work_open(occ_t *o, const pkf_t *c, const part_t *a)
{
    const int mm = c->mm, pp = c->pp, nx = o->nx, n = o->n, m = o->m, fast = !o->exact;
    if (fast && (pp > OBS || nx > 64)) return NULL;
    size_t A = (size_t)mm * (size_t)mm, B = 2 * (size_t)n + 2 * A + 2 * (size_t)mm + 2 * (size_t)pp + (size_t)nx + (size_t)(mm * pp);
    size_t W = 4 * A + 8 * (size_t)(mm + nx) * (size_t)(pp + nx + 8) + 8 * (size_t)pp * (size_t)pp + 64;
    work_t *q = (work_t *)xmalloc(sizeof(work_t));
    memset(q, 0, sizeof(work_t));
    q->mem = (double *)xmalloc(sizeof(double) * (4 * B + 6 * A + (size_t)(4 * mm * nx + 6 * mm + n) + 2 * (size_t)(pp * pp) + (size_t)(pp + c->maxiter + 2) + W));
    q->hist = (int *)xmalloc(sizeof(int) * (size_t)(c->maxiter + 2 + m));
    double *p = q->mem;
    int *rs = q->hist + c->maxiter + 2;
    for (int j = 0; j < 4; j++) { algo_mem(q->X + j, n, mm, pp, nx, &p); q->xs[j] = q->X + j; }
    alg_t *z = &q->z;
    step_t *s = &z->s;
    s->L1 = p; p += A; s->iF1 = p; p += pp * pp; s->b1 = p; p += pp;
    z->Tw = p; p += A; z->Rw = p; p += mm * nx; z->Cw = p; p += mm;
    q->Tb = p; p += A; q->Rb = p; p += mm * nx; q->Cb = p; p += mm;
    q->Tg = p; p += A; q->Rg = p; p += mm * nx;
    z->y0 = p; p += n;
    z->lh = p; p += c->maxiter + 2;
    double *zero = p; p += A;                            /* the covariance matrix of a known state */
    for (size_t j = 0; j < A; j++) { zero[j] = 0.0; s->L1[j] = j % (size_t)(mm + 1) == 0; }
    z->w = p; z->f.w = p; z->f.rs = rs;
    run_init(&q->R, c->sim.maxit, c->sim.check_ahead + c->sim.maxit + 64);
    q->c = *c;
    q->reg[0] = a->g0; q->reg[1] = a->g1;
    q->c.reg = q->reg - a->i;                            /* engine() reads the predicted regimes at i and i + 1 */
    z->o = o; z->c = &q->c; z->r = &q->R; z->hist = q->hist; z->i = a->i;
    if (fast) for (int j = 0; j < m; j++) {
        rs[j] = -1;
        for (int i = 0; i < mm; i++) if (c->r[i] == o->s[j]) rs[j] = i;
        if (rs[j] < 0) { work_close(q); return NULL; }
    }
    s->Pp = s->P11 = zero; s->sp = s->s1 = 1; s->n1 = 0; s->n2 = c->nd[a->i]; s->d2 = s->d1 = c->di + a->i * pp; s->v1 = c->vv; s->sv = c->last;
    for (int j = 0; j < mm; j++) q->Cb[j] = 0.0;
    q->T0 = c->T0; q->R0 = c->R0; q->T2 = a->T2; q->R2 = a->R2;
    if (fast) {
        restricted_fast(o, c, 0, q->Tb, q->Rb, q->Cb); q->T0 = q->Tb; q->R0 = q->Rb;
        for (int l = 0; l < m; l++) for (int j = 0; j < mm; j++) q->Tg[l * mm + j] = a->T2[j * mm + rs[l]];
        for (int l = 0; l < nx; l++) for (int j = 0; j < mm; j++) q->Rg[l * mm + j] = a->R2[j * nx + l];
        q->T2 = q->Tg; q->R2 = q->Rg;
        z->pt = &q->pt;
    }
    return q;
}

/* conditional_data_density.m: the update of the state yhat.  0, Dynare's error code, PYTHON or a negative status */
static int particle(work_t *q, const part_t *a, const double *yhat, algo_t **best, double *lik)
{
    alg_t *z = &q->z;
    z->s.ap = z->s.a11 = yhat;
    double unused;
    int st = algo(z, 1, &a->guess, NULL, NULL, NULL, 1, q->xs[0]);
    if (!st) { *best = q->xs[0]; *lik = q->xs[0]->lik; }
    else if (st > PYTHON) st = engine(z, a->i + 1, q->T0, q->R0, q->Cb, q->T2, q->R2, a->C2, q->xs, best, lik, &unused);
    if (!st && isnan(*lik)) return PYTHON;
    if (!st && (*best)->cycled) q->c.cyc[a->i]++;        /* (work_open: q->c is a copy, cyc the shared array) */
    return st;
}

/* N particles (yhat: N x mm) from *at on: likelihood terms, regime (node) of the period, updated states (N x mm), shocks (N x nx); info: 0, an error
 * code, or -1 (Python does this one).  0 or a negative status */
int pydyn_occ_particles(occ_t *o, const pkf_t *c, const part_t *a, int N, const double *yhat, double *lik, int *reg, double *y11, double *eta,
                        int *info, int *at)
{
    work_t *q = work_open(o, c, a);
    if (!q) return GIVE_UP;
    const int mm = c->mm, nx = o->nx;
    int st = 0;
    for (int k = *at; k < N; k++) {
        algo_t *b = NULL;
        *at = k;
        st = particle(q, a, yhat + (size_t)k * (size_t)mm, &b, lik + k);
        if (st < 0) break;
        info[k] = st == PYTHON ? -1 : st;
        if (st) { st = 0; continue; }
        reg[k] = b->regs[0];
        int bad = 0;
        for (int j = 0; j < mm; j++) {
            double v = b->y1[c->r[j]];
            if (o->exact) v = (v + o->ys[c->r[j]]) - o->ys[c->r[j]];
            y11[(size_t)k * (size_t)mm + (size_t)j] = v; bad |= isnan(v);
        }
        memcpy(eta + (size_t)k * (size_t)nx, b->up.eta, sizeof(double) * (size_t)nx);
        if (bad) info[k] = -1;
    }
    work_close(q);
    return st;
}

/* what the slice sampler needs besides (mcmc_draws.m, joint_density.m): yhat = B x + mean; the prior density of yhat: ld, iS, UR (mm x ns), UN (mm x nn) */
typedef struct {
    int ns, nn, n, nu;
    const double *B, *mean, *iS, *UR, *UN, *lb, *ub, *W, *u;       /* u: nu uniform numbers */
    double ld, tol;
    double *x, *f;                                       /* n x ns, n */
} slice_t;

static int density(work_t *q, const part_t *a, const slice_t *s, const double *x, double *y, double *out)
{
    const int mm = q->z.c->mm, ns = s->ns;
    for (int i = 0; i < mm; i++) { double v = 0.0; for (int j = 0; j < ns; j++) v += s->B[i * ns + j] * x[j]; y[i] = v + s->mean[i]; }
    algo_t *b = NULL;
    double lik = 0.0;
    int st = particle(q, a, y, &b, &lik);
    if (st < 0 || st == PYTHON) return st;
    if (st) { *out = -1.0e8; return 0; }
    double e = 0.0, p;
    int off = 0;
    for (int j = 0; j < ns; j++) { double v = 0.0; for (int i = 0; i < mm; i++) v += s->UR[i * ns + j] * (y[i] - s->mean[i]); e += v * s->iS[j] * v; }
    for (int j = 0; j < s->nn; j++) { double v = 0.0; for (int i = 0; i < mm; i++) v += s->UN[i * s->nn + j] * (y[i] - s->mean[i]); off |= v * v > 3 * s->tol; }
    p = s->ld + e + ns * q->z.c->log2pi;
    if (off) p += 100;
    *out = -(lik / 2 + p / 2);
    return 0;
}

/* slice_sampler.m for every dimension of the state, n iterations from x0 on.  Returns the number of iterations done (all, or up to one that
 * needs Python or more uniform numbers); *used: the uniform numbers they took; *need: a negative status that stopped it */
int pydyn_occ_slice(occ_t *o, const pkf_t *c, const part_t *a, const slice_t *s, const double *x0, int from, int *used, int *need)
{
    work_t *q = work_open(o, c, a);
    *need = 0;
    if (!q) { *need = GIVE_UP; return from; }
    const int ns = s->ns;
    double *th = (double *)xmalloc(sizeof(double) * (size_t)(ns + c->mm)), *y = th + ns;
    int k = from, at = *used, st = 0;
    memcpy(th, x0, sizeof(double) * (size_t)ns);
#define DENS(v_) do { st = density(q, a, s, th, y, &(v_)); if (st) goto out; if (!isfinite(v_)) { st = PYTHON; goto out; } } while (0)
#define UNIF(v_) do { if (at >= s->nu) { st = PYTHON; goto out; } v_ = s->u[at++]; } while (0)
    for (; k < s->n; k++) {
        double fx = 0.0;
        for (int d = 0; d < ns; d++) {
            const double old = th[d], w = s->W[d], lo = s->lb[d], hi = s->ub[d];
            double f0, u, Z, L, R, v;
            int nev = 1, n1;
            DENS(f0);
            UNIF(u); Z = f0 + log(u);
            UNIF(u); L = old - w * u; if (lo > L) L = lo;
            R = L + w; if (hi < R) R = hi;
            while (L > lo) {
                th[d] = L; DENS(v); nev++;
                if (v <= Z) break;
                L -= w; if (lo > L) L = lo;
                if (nev > 30) { st = PYTHON; goto out; }
            }
            n1 = nev;
            while (R < hi) {
                th[d] = R; DENS(v); nev++;
                if (v <= Z) break;
                R += w; if (hi < R) R = hi;
                if (nev > n1 + 30) { st = PYTHON; goto out; }
            }
            for (;;) {
                UNIF(u);
                double xs = L + u * (R - L);
                th[d] = xs; DENS(fx);
                if (xs > old) R = xs; else L = xs;
                if (!(fx < Z)) break;
                if (R - L < 1.0e-6) { st = PYTHON; goto out; }
            }
        }
        memcpy(s->x + (size_t)k * (size_t)ns, th, sizeof(double) * (size_t)ns);
        s->f[k] = fx;
        *used = at;
    }
out:
    if (st < 0) *need = st;
    free(th); work_close(q);
    return k;
}

/* ====================================================================================================== inversion filter */
typedef struct {
    int T, nobs, periods, itmax;
    opt_t sim;
    const double *data;
    const int *oi, *ei;                                  /* observed variables, shocks */
    double tolf;
    double *errs, *resids, *Emat, *state;                /* T x nobs, T x nobs, T x n x nobs, T x n */
    int *reg;
    /* the news-shock solver instead of OccBin's (obc.c): inputs q = q0 + Qm [state (columns s); shocks] (nr rows, by columns), V0 (n x nw by
     * columns), on: T x nw */
    void *news; const int *jb; const double *q0, *Qm, *V0; uint8_t *on; int nr, nw;
} ivf_t;
int pydyn_obc_point(void *l, const int *jb, const double *q, const double *Qu, int k, int *n, int *ix, double *x, double *dx, uint8_t *on);

/* y = q + A x (A: m x n by columns), accumulated in y */
CLONES
static void addmv(int m, int n, const double *A, const double *x, double *restrict y)
{
    for (int j = 0; j < n; j++) { const double b = x[j], *a = A + (size_t)j * (size_t)m; if (b != 0.0) for (int i = 0; i < m; i++) y[i] += a[i] * b; }
}

enum { MEMO = 256 };
typedef struct {
    occ_t *o; const ivf_t *c; run_t *r; const double *init, *cur; int k; const int *oi, *ep;
    int n, *flag, *node; double *x, *f, *y, *u; int status;
    double *G, *w; uint8_t *on; int *ix;                 /* news: response to the shocks (n x k) per evaluation; work space */
} match_t;

/* the news-shock solution at the shocks u: y (n), G (n x k by rows); 0 if the solver leaves it open */
static int news_point(match_t *q, int i, const double *x)
{
    const ivf_t *c = q->c; const occ_t *o = q->o;
    const int n = o->n, m = o->m, k = q->k, nr = c->nr, nw = c->nw;
    double *v = q->w, *Qu = v + nr, *wx = Qu + nr * (k + 1), *dx = wx + nw, *st = dx + nw * (k + 1), *y = q->y + (size_t)i * (size_t)n, *G = q->G + (size_t)i * (size_t)(n * k);
    int na;
    for (int j = 0; j < m; j++) st[j] = q->init[o->s[j]];
    memcpy(v, c->q0, sizeof(double) * (size_t)nr);
    addmv(nr, m, c->Qm, st, v);
    for (int j = 0; j < k; j++) memcpy(Qu + j * nr, c->Qm + (size_t)(m + q->ep[j]) * (size_t)nr, sizeof(double) * (size_t)nr);
    addmv(nr, k, Qu, x, v);
    if (!pydyn_obc_point(c->news, c->jb, v, Qu, k, &na, q->ix, wx, dx, q->on + (size_t)i * (size_t)nw)) return 0;
    first_period(o, o->nd, q->init, q->u, y);
    for (int a = 0; a < n; a++) for (int j = 0; j < k; j++) G[a * k + j] = o->Q[a * o->nx + q->ep[j]];
    for (int l = 0; l < na; l++) {
        const double *V = c->V0 + (size_t)q->ix[l] * (size_t)n;
        for (int a = 0; a < n; a++) { y[a] += V[a] * wx[l]; for (int j = 0; j < k; j++) G[a * k + j] += V[a] * dx[j * na + l]; }
    }
    return 1;
}


/* inversion_filter's match(err): the index of the evaluation, or -1 (status: why) */
static int match(match_t *q, const double *x)
{
    occ_t *o = q->o;
    const int k = q->k, n = o->n;
    for (int i = 0; i < q->n; i++) {
        int same = 1;
        for (int j = 0; j < k; j++) same &= q->x[i * k + j] == x[j];
        if (same) return i;
    }
    if (q->n == MEMO) { q->status = PYTHON; return -1; }
    const opt_t *op = &q->c->sim;
    const int i = q->n, n0 = op->check_ahead > q->c->periods - 1 ? op->check_ahead : q->c->periods - 1;
    for (int j = 0; j < o->nx; j++) q->u[j] = 0.0;
    for (int j = 0; j < k; j++) { if (!isfinite(x[j])) { q->status = PYTHON; return -1; } q->u[q->ep[j]] = x[j]; q->x[i * k + j] = x[j]; }
    if (q->c->news) {
        if (!news_point(q, i, x)) { q->status = PYTHON; return -1; }     /* its other checks, and the reasons of a failure */
        q->flag[i] = 0;
        for (int j = 0; j < k; j++) q->f[i * k + j] = (q->y[(size_t)i * (size_t)n + (size_t)q->oi[j]] + o->ys[q->oi[j]]) - q->cur[j];
        return q->n++;
    }
    run_t *r = q->r;
    run_grow(r, n0 + op->maxit + 8);
    memset(r->bi, 0, (size_t)n0 + 1); r->L = n0 + 1; r->n0 = n0;
    int st = solve_period(o, r, op, -1, n0, q->init, q->u, 1);
    if (st < 0) { q->status = st; return -1; }
    q->flag[i] = st;
    double *f = q->f + i * k, *y = q->y + (size_t)i * (size_t)n;
    if (st) for (int j = 0; j < k; j++) f[j] = 100.0;
    else {
        if (r->chosen) { int us = r->hL[r->maxit]; if (find(o, HIST(r, us), r->hL[us]) != r->node) { q->status = PYTHON; return -1; } }
        q->node[i] = r->node;
        first_period(o, o->nd + r->node, q->init, q->u, y);
        for (int j = 0; j < k; j++) f[j] = (y[q->oi[j]] + o->ys[q->oi[j]]) - q->cur[j];
    }
    q->n++;
    return i;
}

static double sum_abs(int k, const double *f) { double a[OBS]; for (int i = 0; i < k; i++) a[i] = fabs(f[i]); return np_sum(k, a); }

static double inv_norm1(int k, const double *g, double *w, bint *piv)       /* 1 / numpy.linalg.cond(g, 1) as csolve uses it (0: not finite) */
{
    double *gi = w + 2 * k * k, a = 0.0, b = 0.0;
    if (inv(k, g, gi, w, piv)) return 0.0;
    for (int j = 0; j < k; j++) {
        double s = 0.0, t = 0.0;
        for (int i = 0; i < k; i++) { s += fabs(g[i * k + j]); t += fabs(gi[i * k + j]); }
        if (!(s <= a)) a = s;
        if (!(t <= b)) b = t;
        if (isnan(s) || isnan(t)) return 0.0;
    }
    return 1.0 / (a * b);
}

/* occbin_filter.csolve; the return code, or -1 (q->status).  x: k numbers in and out; w: work */
static int csolve(match_t *q, double *x, double crit, int itmax, double *w, bint *piv)
{
    const double delta = 1e-6, alpha = 1e-3;
    const int k = q->k, nx = q->o->nx;
    double *f0 = w, *dx0 = f0 + k, *xt = dx0 + k, *xmin = xt + k, *fmin = xmin + k, *g = fmin + k, *ww = g + k * k;
    int i = match(q, x), itct = 0, rc = 0;
    if (i < 0) return -1;
    memcpy(f0, q->f + i * k, sizeof(double) * (size_t)k);
    double af0 = sum_abs(k, f0), af00 = af0;
    for (;;) {
        if (itct > 3 && af00 - af0 < crit * (af0 > 1.0 ? af0 : 1.0) && itct % 2 == 1) { q->status = PYTHON; return -1; }      /* the random search */
        if ((i = match(q, x)) < 0) return -1;
        memcpy(f0, q->f + i * k, sizeof(double) * (size_t)k);
        int finite = !q->flag[i];
        if (finite && !q->c->news && (q->status = ensure(q->o, q->node[i])) < 0) return -1;
        q->status = 0;
        if (finite) {
            const double *R = q->c->news ? q->G + (size_t)i * (size_t)(q->o->n * k) : q->o->nd[q->node[i]].R;
            for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) { g[a * k + b] = q->c->news ? R[q->oi[a] * k + b] : R[q->oi[a] * nx + q->ep[b]]; finite &= isfinite(g[a * k + b]) != 0; }
        }
        if (!finite) for (int a = 0; a < k; a++) dx0[a] = NAN;
        else {
            const double rc_ = inv_norm1(k, g, ww, piv);
            if (!isfinite(rc_) || rc_ < 1e-12) for (int a = 0; a < k; a++) g[a * k + a] += delta;
            bint K = k, one = 1, info = 0;
            for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) ww[b * k + a] = g[a * k + b];
            memcpy(dx0, f0, sizeof(double) * (size_t)k);
            f_gesv(&K, &one, ww, &K, piv, dx0, &K, &info);
            if (info) { q->status = PYTHON; return -1; }
            for (int a = 0; a < k; a++) dx0[a] = -dx0[a];
        }
        double lam = 1.0, afmin = af0, dxsize, factor = 0.6;
        memcpy(fmin, f0, sizeof(double) * (size_t)k); memcpy(xmin, x, sizeof(double) * (size_t)k);
        MUL(1, k, 1, dx0, 0, 1, dx0, 1, 0, &dxsize);
        dxsize = sqrt(dxsize);
        if (!isfinite(dxsize)) { q->status = PYTHON; return -1; }
        int shrink = 1, done = 0;
        while (!done) {
            for (int a = 0; a < k; a++) xt[a] = x[a] + lam * dx0[a];
            if ((i = match(q, xt)) < 0) return -1;
            const double *f = q->f + i * k, af = sum_abs(k, f);
            if (af < afmin) { afmin = af; memcpy(fmin, f, sizeof(double) * (size_t)k); memcpy(xmin, xt, sizeof(double) * (size_t)k); }
            if ((lam > 0 && af0 - af < alpha * lam * af0) || (lam < 0 && af0 - af < 0)) {
                if (!shrink) { factor = pow(factor, 0.6); shrink = 1; }
                if (fabs(lam * (1 - factor)) * dxsize > 0.1 * delta) lam = factor * lam;
                else if (lam > 0 && factor == 0.6) lam = -0.3;
                else { done = 1; rc = lam > 0 ? (factor == 0.6 ? 2 : 1) : 3; }
            } else if (lam > 0 && af - af0 > (1 - alpha) * lam * af0) {
                if (shrink) { factor = pow(factor, 0.6); shrink = 0; }
                lam = lam / factor;
            } else { done = 1; rc = 0; }
            if (!isfinite(lam)) { done = 1; rc = 3; }
        }
        itct++;
        memcpy(x, xmin, sizeof(double) * (size_t)k); memcpy(f0, fmin, sizeof(double) * (size_t)k);
        af00 = af0; af0 = afmin;
        (void)rc;
        if (itct >= itmax) return 4;
        if (af0 < crit) return 0;
    }
}

/* The loop of inversion_filter from period t (0-based), state `init`.  Returns the period that needs Python (0-based; T: none left), or a
 * negative status with *at the period to resume from; *code: Dynare's error code of period *at (then T is returned). */
int pydyn_occ_ivf(occ_t *o, const ivf_t *c, int t, const double *init, int *at, int *code)
{
    const int n = o->n, no = c->nobs;
    int ret = c->T;
    *code = 0;
    run_t R;
    run_init(&R, c->sim.maxit, c->sim.check_ahead + c->sim.maxit + 64);
    match_t q;
    memset(&q, 0, sizeof q);
    q.o = o; q.c = c; q.r = &R;
    size_t N = (size_t)no;
    int *im = (int *)xmalloc(sizeof(int) * (2 * MEMO + 3 * N));
    double *mem = (double *)xmalloc(sizeof(double) * (MEMO * (2 * N + (size_t)n) + (size_t)(o->nx + n) + 8 * N + 8 * N * N + 16)), *w;
    bint *piv = (bint *)xmalloc(sizeof(bint) * (N + 1));
    q.flag = im; q.node = im + MEMO;
    int *oi = q.node + MEMO, *ep = oi + no, *ix = ep + no;
    q.x = mem; q.f = q.x + MEMO * no; q.y = q.f + MEMO * no; q.u = q.y + MEMO * (size_t)n;
    double *cur = q.u + o->nx, *x = cur + no;
    w = x + no;
    q.oi = oi; q.ep = ep; q.cur = cur;
    if (c->news) {
        q.G = (double *)xmalloc(sizeof(double) * (size_t)((MEMO * n * no) + (c->nr + c->nw) * (no + 2) + o->m + 8)); q.w = q.G + MEMO * n * no;
        q.on = (uint8_t *)xmalloc((size_t)MEMO * (size_t)c->nw); q.ix = (int *)xmalloc(sizeof(int) * (size_t)(c->nw + 1));
    }
    for (const int from = t; t < c->T; t++) {
        int k = 0;
        *at = t;
        if (t > from) trim(o, 1);
        for (int j = 0; j < no; j++) { double v = c->data[t * no + j]; if (!isnan(v)) { cur[k] = v; oi[k] = c->oi[j]; ep[k] = c->ei[j]; ix[k++] = j; } }
        q.k = k; q.n = 0; q.init = init; q.status = 0;
        for (int j = 0; j < k; j++) x[j] = 0.0;
        int i = match(&q, x), rc = 0;
        if (i >= 0) {
            int small = 1;
            for (int j = 0; j < k; j++) small &= fabs(q.f[i * k + j]) < c->tolf;
            if (!small) rc = csolve(&q, x, c->tolf, c->itmax, w, piv);
        }
        if (q.status) { ret = q.status == PYTHON ? t : q.status; break; }
        if (rc && c->news) { ret = t; break; }           /* (with the reasons its solver gives) */
        if (rc) { *code = 304; break; }
        for (int j = 0; j < k; j++) c->errs[t * no + ix[j]] = x[j];
        i = match(&q, x);
        if (i < 0) { ret = q.status == PYTHON ? t : q.status; break; }
        if (q.flag[i]) { *code = 304; break; }
        if (!c->news && (rc = ensure(o, q.node[i])) < 0) { ret = rc; break; }
        const double *y = q.y + (size_t)i * (size_t)n, *G = c->news ? q.G + (size_t)i * (size_t)(n * k) : o->nd[q.node[i]].R;
        double *st = c->state + (size_t)t * (size_t)n, *E = c->Emat + (size_t)t * (size_t)(n * no), mx = 0.0, mr = 0.0;
        for (int j = 0; j < k; j++) {
            c->resids[t * no + ix[j]] = q.f[i * k + j];
            if (fabs(x[j]) > mx) mx = fabs(x[j]);
            if (fabs(q.f[i * k + j]) > mr) mr = fabs(q.f[i * k + j]);
            for (int l = 0; l < n; l++) E[l * no + ix[j]] = c->news ? G[l * k + j] : G[l * o->nx + ep[j]];
        }
        for (int l = 0; l < n; l++) st[l] = o->exact ? (y[l] + o->ys[l]) - o->ys[l] : y[l];
        if (c->news) memcpy(c->on + (size_t)t * (size_t)c->nw, q.on + (size_t)i * (size_t)c->nw, (size_t)c->nw);
        else c->reg[t] = q.node[i];
        init = st;
        if (mx > 1e8) { *code = 306; break; }
        if (mr > 1e-3) { *code = 303; break; }
    }
    run_free(&R); free(im); free(mem); free(piv); free(q.G); free(q.on); free(q.ix);
    return ret;
}

/* The conditions of the model at L points for the news-shock methods: z (levels; variable v in z[v * ldz + t]); map: the variable of every
 * column of the programs.  bind, rel: bit j for constraint j.  eb, er: the errors of the first constraint, or NULL.  Returns whether the first
 * constraint has its own relax condition. */
int pydyn_occ_conditions(void *o_, int L, const double *z, int ldz, const int *map, uint8_t *bind, uint8_t *rel, double *eb, double *er)
{
    occ_t *o = (occ_t *)o_;
    grow_x(o, L);
    for (int j = 0; j < o->ncv; j++) memcpy(o->x + (size_t)j * (size_t)o->capx, z + (size_t)map[j] * (size_t)ldz, sizeof(double) * (size_t)L);
    memset(bind, 0, (size_t)L); memset(rel, 0, (size_t)L);
    for (int j = 0; j < o->k; j++) {
        const con_t *q = o->con + j;
        const double *a = eval(o, &q->bl, L, 0), *b = eval(o, &q->br, L, 1);
        compare(q->bop, L, a, b, j, bind);
        if (eb && !j) for (int i = 0; i < L; i++) er[i] = eb[i] = fabs(a[i] - b[i]);
        if (q->rop) {
            a = eval(o, &q->rl, L, 0); b = eval(o, &q->rr, L, 1);
            compare(q->rop, L, a, b, j, rel);
            if (eb && !j) for (int i = 0; i < L; i++) er[i] = fabs(a[i] - b[i]);
        } else for (int i = 0; i < L; i++) rel[i] |= (uint8_t)((~bind[i]) & (1 << j));
        if (eb && !j) {
            if (q->eb.nop) { a = eval(o, &q->eb, L, 0); for (int i = 0; i < L; i++) eb[i] = a[i]; }
            if (q->er.nop) { a = eval(o, &q->er, L, 0); for (int i = 0; i < L; i++) er[i] = a[i]; }
        }
    }
    return o->con[0].rop != 0;
}

/* HigherOrderRegime._viol_many: P paths of k condition variables (pcv: P x N x k, deviations; ys: k), the guesses Z (P x N x n_c, 0/1; NULL:
 * the reference regime) -> vb = binds & ~z, vr = relaxes & z.  The conditions are evaluated operation by operation as in Python. */
void pydyn_occ_violations(occ_t *o, int P, int N, int k, const double *pcv, const double *ys, const int *map, const uint8_t *Z, uint8_t *vb, uint8_t *vr)
{
    const int nc = o->k;
    double *z = (double *)xmalloc(sizeof(double) * (size_t)(N * k));
    uint8_t *b = (uint8_t *)xmalloc(2 * (size_t)N), *r = b + N;
    for (int p = 0; p < P; p++) {
        const size_t at = (size_t)p * (size_t)N;
        const double *x = pcv + at * (size_t)k;
        for (int j = 0; j < k; j++) for (int t = 0; t < N; t++) z[j * N + t] = x[t * k + j] + ys[j];
        pydyn_occ_conditions(o, N, z, N, map, b, r, NULL, NULL);
        for (int t = 0; t < N; t++) for (int j = 0; j < nc; j++) {
            const size_t i = (at + (size_t)t) * (size_t)nc + (size_t)j;
            const uint8_t g = Z ? Z[i] : 0;
            vb[i] = (uint8_t)((b[t] >> j & 1) & !g); vr[i] = (uint8_t)((r[t] >> j & 1) & g);
        }
    }
    free(z); free(b);
}
